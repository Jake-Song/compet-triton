"""Run the local MiniTriton web profiler with python -m minitriton.profiler."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Lock

import numpy as np

import minitriton as mt
from mininpu.options import CONTENTION_FIELDS
from minitriton.npu.profile import timeline_data, timeline_html


@mt.jit
def _add(x, y, out, n, BLOCK_SIZE: mt.constexpr):
    i = mt.program_id(0) * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
    a = mt.load(x + i, mask=i < n)
    b = mt.load(y + i, mask=i < n)
    mt.store(out + i, a + b, mask=i < n)


@mt.jit
def _parallel_math(x, y, out, n, BLOCK_SIZE: mt.constexpr):
    i = mt.program_id(0) * BLOCK_SIZE + mt.arange(0, BLOCK_SIZE)
    a = mt.load(x + i, mask=i < n)
    b = mt.load(y + i, mask=i < n)
    mt.store(out + i, mt.exp(a) + mt.abs(b), mask=i < n)


# Keep browser jobs bounded even when requests bypass the form.
_COMMON = dict(channels=(1, 2, 4), bandwidth=(16, 32, 64, 128, 256))
_DEVICE = dict(cores=(1, 2, 4, 8))
_MATRIX = _DEVICE | dict(m=range(1, 257), n=range(1, 257), k=range(1, 257),
               tile=("16x16x16", "32x32x16", "32x32x32", "64x32x16"),
               stages=(1, 2, 3), dim=(4, 8, 16),
               flow=("throughput", "output_stationary", "weight_stationary"),
               xor=(False, True), tune=(False, True))
_MEMORY = dict(queue=range(0, 17), startup=range(0, 1025), banks=(8, 16, 32, 64, 128),
               reads=(1, 2, 4, 8), writes=(1, 2, 4, 8), contention=(False, True))
_MESH = dict(hbm=(16, 32, 64, 128, 256, 512), link=(16, 32, 64, 128, 256, 512),
             hop=range(0, 33), cols=(1, 2, 4, 8), home=range(8))
_VECTOR = dict(size=range(1, 32769), chunk=(64, 128, 256, 512))


def simulate(config: dict) -> dict:
    """Compile a fixed workload and return metadata only after a numerical check."""
    if not isinstance(config, dict) or config.get("kind") not in ("matrix", "vector"):
        raise ValueError("행렬곱 또는 벡터 연산을 선택하세요.")
    matrix = config["kind"] == "matrix"
    fields = _COMMON | (_MATRIX if matrix else _VECTOR)
    optional = _MEMORY | _MESH | dict(fabric=(False, True)) | (dict(outputs=(1, 2, 3)) if matrix else _DEVICE)
    optional.update(sram_access_model=("interval", "cycle"), port_width_bytes=(4, 8, 16),
                    read_latency=range(1, 17), write_latency=range(1, 17),
                    dma_access_model=("inherit", "interval", "cycle"), dma_fifo_depth=range(1, 17))
    if matrix:
        optional.update(mxu_input_model=("inherit", "interval", "cycle"), a_fifo_depth=range(1, 17),
                        b_fifo_depth=range(1, 17))
    else:
        optional.update(vector_forwarding=(False, True), vpu_out_of_order=(False, True),
                        vector_registers=range(65), vpu_queue_depth=range(1, 33), scoreboard_entries=range(1, 33))
        optional.update(vpu_issue_width=(1, 2, 4), vpu_pipelining=(False, True), parallel_math=(False, True))
    optional.update({name: (False, True) for name in CONTENTION_FIELDS})
    fields.update({k: v for k, v in optional.items() if k in config})
    if config.keys() != fields.keys() | {"kind"}:
        raise ValueError("실행 설정 항목을 확인하세요.")
    for key, options in fields.items():
        if type(config[key]) is not type(options[0]) or config[key] not in options:
            raise ValueError(f"{key} 설정값을 확인하세요.")

    rng = np.random.default_rng(37)
    cores = config.get("cores", 1)
    if config.get("home", 0) >= cores:
        raise ValueError("메모리 노드 번호는 코어 수보다 작아야 합니다.")
    fabric = mt.NPUFabricConfig(
        hbm=mt.HBMConfig(memory_node=config.get("home", 0), bytes_per_cycle=config.get("hbm", 64)),
        noc=mt.NoCConfig(mesh_cols=config.get("cols", 2), link_bytes_per_cycle=config.get("link", 128),
                         hop_cycles=config.get("hop", 2)),
    )
    # Older reports had one switch for the fabric and one for SRAM ports.
    def model(name):
        value = config.get(name)
        return None if value == "inherit" else value

    simulation = mt.NPUSimulationOptions(
        mxu_input_model=model("mxu_input_model"),
        dma_access_model=model("dma_access_model"),
        vector_forwarding=config.get("vector_forwarding", False),
        vpu_out_of_order=config.get("vpu_out_of_order", False),
        trace=True,
        sram_access_model=config.get("sram_access_model", mt.NPUSimulationOptions.sram_access_model),
        vpu_pipelining=config.get("vpu_pipelining", True),
        hbm_contention=config.get("hbm_contention", config.get("fabric", True)),
        noc_contention=config.get("noc_contention", config.get("fabric", True)),
        sram_bank_conflicts=config.get("sram_bank_conflicts", True),
        sram_port_contention=config.get("sram_port_contention", config.get("contention", True)),
    )
    dma = mt.DMAConfig(fifo_depth=config.get("dma_fifo_depth", 2), channels=config["channels"], bytes_per_cycle=config["bandwidth"],
                       queue_depth=config.get("queue", 3), startup_cycles=config.get("startup", mt.DMAConfig.startup_cycles))
    layout = mt.NPUSRAMConfig(banks=config.get("banks", 32), read_ports=config.get("reads", 1),
                              write_ports=config.get("writes", 1), port_width_bytes=config.get("port_width_bytes", 4),
                              read_latency=config.get("read_latency", 1), write_latency=config.get("write_latency", 1))
    mxu = mt.MXUConfig(dim=config["dim"], dataflow=config["flow"], a_fifo_depth=config.get("a_fifo_depth", 2),
                       b_fifo_depth=config.get("b_fifo_depth", 2)) if matrix else mt.MXUConfig()
    control = mt.ControlUnitConfig(vpu_issue_width=config.get("vpu_issue_width", 2),
                                   vpu_queue_depth=config.get("vpu_queue_depth", 8),
                                   scoreboard_entries=config.get("scoreboard_entries", 16))
    registers = mt.RegisterFileConfig(vector_registers=config.get("vector_registers", 8))
    core = mt.NPUCoreConfig(dma=dma, vmem=mt.VMEMConfig(layout=layout), mxu=mxu, control=control,
                            register_file=registers)
    hw = mt.NPUHardwareSpec(num_cores=cores, core=core, fabric=fabric)
    if matrix:
        m, n, k = config["m"], config["n"], config["k"]
        bm, bn, bk = map(int, config["tile"].split("x"))
        kernel = mt.compile_npu_matmul(
            m, n, k, hw=hw, block_m=bm, block_n=bn, block_k=bk, split_k=1,
            num_stages=config["stages"], output_stages=config.get("outputs", 1),
            swizzle=config["xor"], tail_policy="shrink",
            input_reuse="auto" if config["tune"] else "none",
            autotune_top_k=3 if config["tune"] else None,
            epilogue=mt.MatMulEpilogue(activation="relu"),
        )
        a, b = (rng.standard_normal(shape, dtype=np.float32) for shape in ((m, k), (k, n)))
        out = np.full((m, n), np.nan, dtype=np.float32)
        kernel.run(a, b, out, simulation=simulation)
        np.testing.assert_allclose(out, np.maximum(a @ b, 0), rtol=1e-4, atol=1e-4)
    else:
        n = config["size"]
        x, y = (rng.standard_normal(n, dtype=np.float32) for _ in range(2))
        out = np.full_like(x, np.nan)
        parallel = config.get("parallel_math", False)
        op = _parallel_math if parallel else _add
        kernel = op.compile(x, y, out, n, BLOCK_SIZE=512, target="npu", npu_config=hw, tile_elems=config["chunk"])
        kernel.launch((n + 511) // 512, [x, y, out, n], simulation=simulation)
        if parallel:
            np.testing.assert_allclose(out, np.exp(x) + np.abs(y), rtol=1e-5)
        else:
            np.testing.assert_array_equal(out, x + y)
    return dict(timeline_data(kernel), config=config)


class ProfilerHandler(BaseHTTPRequestHandler):
    # The compiler and simulator share process state. Serialize simulation jobs.
    _lock = Lock()

    def _respond(self, status, data):
        html = isinstance(data, str)
        body = (data if html else json.dumps(data, allow_nan=False, separators=(",", ":"))).encode()
        self.send_response(status)
        self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self._respond(200, timeline_html(None))
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/run":
            return self.send_error(404)
        port = self.server.server_port
        host = self.headers.get("Host")
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}") or (
            "Origin" in self.headers and self.headers["Origin"] != f"http://{host}"
        ):
            return self.send_error(403)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 2048:
                return self.send_error(413)
            config = json.loads(self.rfile.read(length))
            with self._lock:
                result = simulate(config)
        except (ValueError, RuntimeError, RecursionError) as exc:
            return self._respond(400, {"error": str(exc)})
        except AssertionError:
            return self._respond(500, {"error": "시뮬레이터 결과가 NumPy 기준값과 다릅니다."})
        self._respond(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8787)
    with ThreadingHTTPServer(("127.0.0.1", parser.parse_args().port), ProfilerHandler) as server:
        print(f"MiniTriton NPU Profiler  http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
