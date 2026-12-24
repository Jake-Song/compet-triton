"""Live profiler workloads and loopback HTTP protocol, without opening a port."""

from io import BytesIO
import json
from types import SimpleNamespace

import pytest

from minitriton.profiler import ProfilerHandler, simulate


MATRIX = dict(kind="matrix", m=64, n=128, k=64, dim=16, cores=2, tile="32x32x16",
              flow="output_stationary", channels=2, bandwidth=64, stages=2,
              tune=False, xor=True)
VECTOR = dict(kind="vector", size=1003, chunk=128, channels=2, bandwidth=64)


def request(path, data=None, *, origin="http://127.0.0.1:8787", mime="application/json"):
    method = "GET" if data is None else "POST"
    body = b"" if data is None else json.dumps(data).encode()
    stream = BytesIO((
        f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:8787\r\nOrigin: {origin}\r\n"
        f"Content-Type: {mime}\r\nContent-Length: {len(body)}\r\n\r\n"
    ).encode() + body)
    reply = BytesIO()
    connection = SimpleNamespace(makefile=lambda *args: stream, sendall=reply.write)
    ProfilerHandler(connection, ("127.0.0.1", 12345), SimpleNamespace(server_port=8787))
    header, payload = reply.getvalue().split(b"\r\n\r\n", 1)
    return int(header.split()[1]), payload.decode()


def test_local_profiler():
    status, html = request("/")
    assert status == 200
    assert '<script type="application/json" id="data">null</script>' in html
    assert "__NPU_" not in html
    assert "function renderReport" in html
    assert '<select name="sram_access_model"><option value="cycle">' in html
    assert request("/README.md")[0] == 404
    assert request("/api/run", VECTOR, origin="https://example.org")[0] == 403
    assert request("/api/run", VECTOR, mime="text/plain")[0] == 415
    assert request("/api/run", {"oversize": "x" * 2048})[0] == 413

    status, body = request("/api/run", VECTOR)
    assert status == 200
    data = json.loads(body)
    assert data["config"] == VECTOR
    assert not data["matrix"] and data["blocks"] == 2
    assert data["profile"]["hbm_bytes_read"] == 2 * 1003 * 4
    assert data["profile"]["hbm_bytes_written"] == 1003 * 4
    assert {"HBM", "DMA_LD", "DMA_LD.1", "DMA_ST", "VPU"} == {e["resource"] for e in data["events"]}


@pytest.mark.parametrize("config", [
    [], {}, dict(MATRIX, m=257), dict(MATRIX, k=0), dict(MATRIX, cores=True),
    dict(MATRIX, flow="invalid"), dict(MATRIX, tune=1), dict(VECTOR, size=2.5),
    dict(VECTOR, chunk=0), dict(VECTOR, extra=True),
])
def test_reject_invalid_simulation(config):
    status, body = request("/api/run", config)
    assert status == 400 and json.loads(body)["error"]


def test_profiler_comparable_matrix_runs():
    two = simulate(MATRIX)
    four = simulate(dict(MATRIX, cores=4))
    assert 0 < four["profile"]["total_cycles"] < two["profile"]["total_cycles"]
    assert two["profile"]["hbm_bytes_read"] == four["profile"]["hbm_bytes_read"]
    # The old web switch disabled both queues. Explicit run flags take precedence.
    legacy = simulate(dict(MATRIX, fabric=False))
    assert legacy["hbmWait"] == legacy["linkWait"] == 0
    assert legacy["fabric"] == two["fabric"]
    assert legacy["profile"]["total_cycles"] < two["profile"]["total_cycles"]
    for data in (two, four):
        assert data["sramAccessModel"] == data["mxuInputModel"] == data["dmaAccessModel"] == "cycle"
        assert len(data["contention"]) == 4 and all(data["contention"].values())
        assert data["profile"]["pe"]["executed_macs"] == 64 * 128 * 64
        assert len(data["profile"]["cores"]) == data["config"]["cores"]
        assert sum(r["operations"] for r in data["profile"]["resources"]) == len(data["events"])
        assert any(e["pe_shape"] for e in data["events"])
        assert "trials" not in data

    tuned = simulate(dict(MATRIX, m=65, n=33, k=19, tune=True, fabric=True, flow="weight_stationary"))
    assert tuned["trials"][0]["measured"] == tuned["profile"]["total_cycles"]
    assert tuned["flow"] == "weight_stationary"
    assert any(e["resource"] == "HBM" for e in tuned["events"])


def test_mesh_bandwidth_controls_are_independent():
    config = dict(MATRIX, cores=8, fabric=True, hbm=64, link=128, cols=2, home=0, hop=2)
    slow = simulate(config)
    fast = simulate(dict(config, hbm=128))
    assert slow["dmaBandwidth"] == fast["dmaBandwidth"] == 64
    assert slow["fabric"]["link_bytes_per_cycle"] == fast["fabric"]["link_bytes_per_cycle"] == 128
    assert fast["profile"]["total_cycles"] < slow["profile"]["total_cycles"]
    assert fast["hbmWait"] < slow["hbmWait"]
    assert fast["linkWait"] > slow["linkWait"]
    assert request("/api/run", dict(config, home=8))[0] == 400
    assert request("/api/run", dict(config, hbm=0))[0] == 400


@pytest.mark.parametrize("workload", [MATRIX, VECTOR])
def test_port_pressure_in_web_reports(workload):
    config = dict(workload, sram_access_model="interval", contention=True, banks=32, reads=1, writes=1, queue=3)
    report = simulate(config)
    wide = simulate(dict(config, writes=4, reads=4))
    p = report["profile"]
    assert p["port_stall_cycles"] > wide["profile"]["port_stall_cycles"] == 0
    assert p["total_cycles"] > wide["profile"]["total_cycles"]
    assert p["port_stall_cycles"] == sum(r["port_stall_cycles"] for r in p["resources"])
    assert sum(s["end_cycle"] - s["start_cycle"] for s in p["critical_path"]) == p["total_cycles"]
    assert any(e["stall_reason"] == "sram_port" for e in report["events"])
    assert request("/api/run", dict(config, reads=0))[0] == 400
    assert request("/api/run", dict(config, contention=1))[0] == 400


def test_vector_and_matrix_share_device_controls():
    options = dict(cores=2, fabric=True, home=1, hbm=128, queue=2)
    matrix, vector = [simulate(dict(workload, **options)) for workload in (MATRIX, VECTOR)]
    for key in ("dmaStartup", "dmaBandwidth", "dmaChannels", "capacity", "queueDepth", "sram", "fabric"):
        assert matrix[key] == vector[key]
    assert len(vector["profile"]["cores"]) == 2
    assert any(e["resource"] == "HBM" for e in vector["events"])
    assert request("/api/run", dict(VECTOR, **options, startup=7))[0] == 200


@pytest.mark.parametrize("workload", [MATRIX, VECTOR])
def test_web_contention_controls_and_hardware_are_separate(workload):
    settings = dict(workload, cores=4, banks=8, hbm=128, link=32, fabric=False)
    flags = dict(hbm_contention=False, noc_contention=True, sram_bank_conflicts=False, sram_port_contention=True)
    data = simulate(dict(settings, **flags))
    assert data["contention"] == flags
    assert data["hbmWait"] == data["profile"]["bank_read_stall_cycles"] == 0
    assert data["linkWait"] > 0
    assert data["fabric"]["hbm_bytes_per_cycle"] == 128
    assert data["sram"]["banks"] == 8 and "port_contention" not in data["sram"]
    for field in flags:
        assert request("/api/run", dict(settings, **{field: 1}))[0] == 400


def test_vector_pipeline_comparison():
    workload = dict(VECTOR, parallel_math=True, reads=2, writes=2)
    data = simulate(dict(workload, vpu_issue_width=2))
    assert data["vpuPipelining"] is True
    assert data["control"]["vpu_issue_width"] == 2
    assert data["vpuCoissued"] > 0 and data["vpuOverlap"] > 0
    for config in (dict(workload, vpu_pipelining=False), dict(workload, vpu_issue_width=1)):
        other = simulate(config)
        assert other["vpuCoissued"] == 0
        if other["vpuPipelining"]:
            # A width of one still allows overlap across consecutive issue cycles.
            assert 0 < other["vpuOverlap"] < data["vpuOverlap"]
        else:
            assert other["vpuOverlap"] == 0
        assert data["contention"] == other["contention"]
        assert data["profile"]["hbm_bytes_read"] == other["profile"]["hbm_bytes_read"]
