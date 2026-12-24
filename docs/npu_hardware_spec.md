# MiniNPU v1 하드웨어 명세

2026-12-24 · [컴파일러 정책 명세](npu_compiler_policy_spec.md) · [시뮬레이션 옵션 명세](npu_simulation_options_spec.md) · [구현 현황](npu_implementation_status.md) · [최적화 계층](npu_optimization_layers.md) · [로드맵](npu_implementation_roadmap.md)

[NPUHardwareSpec](../mininpu/hardware.py) 하나가 칩 전체를 정의한다. 코어는 동일한 구성을 복제하며, 코어 수를 늘려도 칩 공용 자원의 용량과 대역폭은 그대로다.
Transformer 추론을 목표로 한다. 아래 기본값은 현재 시뮬레이터의 가상 사이클 기준이다. 물리 클록, 전력, 면적은 미정이다.

## 1. 칩 구성

```text
NPUHardwareSpec
├── core × num_cores                각 코어가 독립적으로 소유
│   ├── mxu                         행렬 연산기와 PE 배열
│   ├── vpu                         벡터 연산기
│   ├── vmem                        로컬 SRAM
│   │   └── layout                  뱅크와 포트
│   └── dma                         입력 채널, 대기열, 출력 전송
├── shared_sram                     코어 공용 패널 저장 공간
├── interconnect                    코어 간 전송 비용
└── fabric                          공유 메모리와 네트워크
    ├── hbm                         공유 메모리 포트
    └── noc                         방향별 메시 링크
```

| 범위 | 구성요소 | 기본값 | 코드 |
|---|---|---|---|
| 칩 | `name`, `num_cores` | `minitpu-mxu-v1`, 1코어 | [NPUHardwareSpec](../mininpu/hardware.py) |
| 코어 | `core.mxu` | 16×16, 처리량 모드 | [MXUConfig](../mininpu/hardware.py) |
| 코어 | `core.vpu` | 128레인, 추가 지연 0사이클 | [VPUConfig](../mininpu/hardware.py) |
| 코어 | `core.vmem` | 64 KiB, 뱅크 충돌당 4사이클 | [VMEMConfig](../mininpu/hardware.py) |
| 코어 | `core.vmem.layout` | 32뱅크, 읽기·쓰기 각 1포트, 16레인 | [NPUSRAMConfig](../mininpu/sram.py) |
| 코어 | `core.dma` | 입력 1채널, 64 B/사이클, 시작 지연 100사이클 | [DMAConfig](../mininpu/hardware.py) |
| 칩 공용 | `shared_sram` | 용량 0 B, 활성화 시 256 B/사이클 | [SharedSRAMConfig](../mininpu/hardware.py) |
| 코어 간 | `interconnect` | 128 B/사이클, 시작 지연 20사이클 | [InterconnectConfig](../mininpu/hardware.py) |
| 칩 공용 | `fabric` | HBM 64 B/사이클, NoC 128 B/사이클, 2열 메시 | [NPUFabricConfig](../mininpu/fabric.py) |

예를 들어 4코어에 기본 VMEM을 사용하면 로컬 메모리는 총 256 KiB다. 한 코어가 쓰는 타일과 중간값은 해당 코어의 64 KiB 안에 들어가야 한다.

## 2. 코어 내부

### 2.1 MXU와 PE 배열

`core.mxu.dim`은 정사각 PE 배열의 한 변이다. 기본 이론 처리량은 코어당 256 MAC/사이클이다.
`core.mxu.dataflow`가 [배열의 실행 방식](../mininpu/native/PEArray.h)을 정한다.

| 설정 | 데이터 이동과 누산 | 기본 연산 사이클 |
|---|---|---|
| `throughput` | MAC 수를 배열의 처리량으로 나눈다. | `ceil(M × N × K / dim²)` |
| `output_stationary` | 각 PE가 부분합을 유지한다. A는 오른쪽, B는 아래로 이동한다. | 조각마다 `K + r + c - 2` |
| `weight_stationary` | B를 먼저 적재한 뒤 부분합을 아래로 전달한다. | 조각마다 `r + M + r + c - 2` |

r과 c는 현재 조각에서 사용하는 행과 열 수다. 출력 고정은 M과 N, 가중치 고정은 K와 N을 분할한다.
각 조각은 순차 실행한다. 표의 시간에는 메모리 대기가 포함되지 않는다.

`core.mxu.mac="mul_add"`는 곱셈과 덧셈을 따로 반올림한다. `"fma"`는 한 번 반올림한다.
표준 GEMM은 K 타일마다 FP32 부분합을 계산해 기존 누산기에 더한다.
Split-K는 코어별 부분합을 첫 코어에 모아 합산하고 후처리와 저장을 한 번 수행한다.

### 2.2 VPU

`core.vpu.width`는 한 번에 처리하는 원소 수다. `core.vpu.op_latency`는 명령당 고정 추가 시간이다.
원소별 기본 시간은 `op_latency + ceil(원소 수 / width)`다. 축약 트리와 뱅크 지연은 별도로 더할 수 있다.
GEMM 후처리와 Split-K 합산도 같은 폭과 추가 지연을 사용한다. 초월함수마다 별도 파이프라인을 모델링하지 않는다.
[연산기](../mininpu/native/Units.h) · [비용 계산](../mininpu/native/MatrixEngine.h)

### 2.3 VMEM, 뱅크와 포트

`core.vmem.size_bytes`는 소프트웨어가 배치할 수 있는 로컬 메모리의 한도다.
머신은 바이트 오프셋의 4바이트 정렬과 범위를 검사한다. 벡터와 명시적 타일 할당기는 64바이트 경계를 사용한다.
`core.vmem.bank_conflict_penalty`는 명령 내부에서 추가 서비스 라운드마다 부과하는 지연이다.

모든 코어에 `core.vmem.layout`이 있다. 기본값은 `NPUSRAMConfig()`다.

| 필드 | 기본값 | 의미 |
|---|---:|---|
| `banks` | 32 | 뱅크 번호는 `(바이트 주소 // 4) % banks` |
| `read_ports`, `write_ports` | 각각 1 | 뱅크별 읽기·쓰기 포트 수 |
| `lanes` | 16 | 동시 접근을 계산하는 그룹 폭 |

정수 필드는 1~256이다. GEMM과 벡터는 같은 배치를 사용한다. GEMM은 A와 B를 함께 읽는 표본으로, 벡터는 연속 접근 그룹으로 [뱅크 충돌](../mininpu/native/BankLayout.h)을 계산한다.
서로 다른 명령의 [포트 예약](../mininpu/native/Ports.h)은 별도로 계산한다. 두 계산은 [실행 옵션](npu_simulation_options_spec.md)에서 독립적으로 선택한다.

[명시적 타일의 자료형](../mininpu/native/Lanes.h)에 따라 HBM 전송량과 VMEM 점유량이 다르다.

| 자료형 | HBM 바이트/원소 | VMEM 바이트/원소 |
|---|---:|---:|
| i1 | 1 | 4 |
| f16, bf16 | 2 | 4 |
| f32, i32 | 4 | 4 |
| i64 | 8 | 8 |

FP16/BF16 입력은 VMEM에서 확장된다. 전송량 절감만으로 VMEM 사용량이 절반이 되거나 MXU 처리량이 두 배가 된다고 가정할 수 없다.

### 2.4 DMA 컨트롤러

| 필드 | 기본값 | 적용 범위 |
|---|---:|---|
| `core.dma.channels` | 1 | 입력 채널 1~256개. 출력 전송 자원은 별도 |
| `core.dma.queue_depth` | 0 | 코어당 미완료 비동기 입력 요청 한도. 0이면 무제한 |
| `core.dma.bytes_per_cycle` | 64 | 로컬 전송 채널 대역폭 |
| `core.dma.startup_cycles` | 100 | 시작 지연 |

[일반 DMA](../mininpu/native/Memory.h)는 0보다 큰 전송에 `startup_cycles + ceil(바이트 / bytes_per_cycle)`을 기본으로 쓴다.
GEMM의 A/B 비동기 입력에 HBM 직접 전송이 포함되면 시작 지연은 요청 수락부터 결과 준비까지의 하한이다.
결과 준비 전에 채널이 비면 다음 전송을 시작할 수 있다. 벡터는 유효 원소만, 패딩한 GEMM은 패딩을 포함한 타일 크기로 계산한다.

## 3. 칩 공용 자원과 코어 간 전송

### 3.1 공유 SRAM

`shared_sram.size_bytes=0`이면 비활성이다. 활성화하면 A, B 또는 양쪽의 전체 K축 패널을 여러 타일이 공유한다.
`shared_sram.bytes_per_cycle`은 공유 패널의 전송 대역폭이다. 패널이 한도를 넘으면 컴파일러는 직접 전송을 선택하거나 강제한 설정을 거부한다.

### 3.2 코어 간 연결

`interconnect.startup_cycles`와 `interconnect.bytes_per_cycle`은 코어 간 부분합 전송 등의 기본 비용을 정한다.
코어 간 전송은 메시를 경유한다. 링크 경합을 끄더라도 각 홉의 전송 시간은 유지된다.

### 3.3 HBM 포트와 NoC

`fabric.hbm`과 `fabric.noc`는 항상 정의한다. [이벤트 엔진](../mininpu/native/Timing.h)은 각 전송의 소요 시간을 계산한다.
`hbm_contention`과 `noc_contention`은 각각 공유 포트와 방향별 링크에서 선행 요청으로 발생하는 대기를 제어한다.

```text
HBM → 공유 포트 → 메시 링크 → 입력 DMA → 코어 VMEM → MXU / VPU
HBM ← 공유 포트 ← 메시 링크 ← 출력 DMA ← 코어 VMEM ← 결과
```

| 구성요소 | 설정 | 기본값 |
|---|---|---|
| [HBMConfig](../mininpu/fabric.py) | `fabric.hbm.memory_node` | 코어 0. 활성 코어 번호여야 한다. |
| HBM | `fabric.hbm.bytes_per_cycle` | 64 B/사이클 |
| [NoCConfig](../mininpu/fabric.py) | `fabric.noc.mesh_cols` | 2열 |
| NoC | `fabric.noc.link_bytes_per_cycle` | 방향별 128 B/사이클 |
| NoC | `fabric.noc.hop_cycles` | 홉당 2사이클 |

기본 설정에서 HBM은 하나의 포트가 읽기·쓰기를 도착순으로 처리한다. 점유 시간은 `ceil(바이트 / HBM 대역폭)`이다.
메시는 방향별 링크를 중재한다. 한 홉은 `hop_cycles + ceil(바이트 / 링크 대역폭)`이며 전송이 끝나면 다음 홉을 요청한다.
XY, YX, 적응형 라우팅은 GEMM 스케줄에서 선택한다.

## 4. 명령 실행과 동기화

[ISA v1](../mininpu/isa.py)은 리틀엔디언 256비트 고정 길이 명령과 디스크립터 표를 사용한다.
명령은 16비트 opcode와 flags, 32비트 dst·a·b·c·디스크립터 번호·token·imm 순서다.
GEMM은 `WAIT`로 입력 토큰을 소비하고 `WAIT_OUTPUT`으로 출력 슬롯 재사용을 보호한다. 벡터는 DMA와 VPU를 번들로 묶고 `SYNC.BARRIER`에서 완료를 기다린다.
[모델 실행기](../mininpu/machine.py)는 엔트리를 순차 실행하며 단계 사이의 중간 텐서를 HBM 바인딩으로 넘긴다.
GEMM은 바이너리의 타일·코어 배정표를 따른다. 별도 작업표가 없는 그리드는 프로그램 순번을 코어 수로 나눈 나머지로 배정한다.
`check_bits=True`는 지원 명령의 중간값과 최종값을 [정수 기반 참조 실행기](../tests/test_bit_exact.py)와 대조한다. `exp` 등 참조 규칙이 없는 연산은 별도 수치 검증이 필요하다.

<a id="ffn-example"></a>
## 5. 컴파일러와 시뮬레이터에서 사용하는 방법

칩만 지정할 때는 `NPUHardwareSpec`을 그대로 전달한다. 정책을 지정할 때는 [NPUTargetConfig](../minitriton/npu/target.py)에 칩과 정책을 함께 넣는다.
아래 예제는 Transformer FFN의 입력 투영과 SiLU를 한 모델로 컴파일한다. 칩과 GEMM 스케줄을 고정하고 벡터 타일 크기만 바꾼다.
각 바이너리를 추적 없이 한 번, 추적을 켜고 한 번 실행해 출력과 가상 사이클을 비교한다.

```python
import torch
import minitriton as mt
from mininpu import Program

chip = mt.NPUHardwareSpec(
    num_cores=2,
    core=mt.NPUCoreConfig(
        mxu=mt.MXUConfig(dim=16, dataflow="output_stationary"),
        vpu=mt.VPUConfig(width=128),
        vmem=mt.VMEMConfig(layout=mt.NPUSRAMConfig()),
        dma=mt.DMAConfig(channels=2, queue_depth=3),
    ),
    fabric=mt.NPUFabricConfig(
        hbm=mt.HBMConfig(bytes_per_cycle=64),
        noc=mt.NoCConfig(mesh_cols=2, link_bytes_per_cycle=128),
    ),
)
options = mt.NPUSimulationOptions(trace=True)

class Projection(torch.nn.Module):
    def forward(self, x, w):
        return torch.nn.functional.silu(x @ w)

torch.manual_seed(0)
x, w = torch.randn(8, 32), torch.randn(32, 256)
model = Projection()
for width in (256, 128):
    policy = mt.NPUCompilerPolicy(tile_elems=width)
    target = mt.NPUTargetConfig(hardware=chip, policy=policy)
    program = mt.compile_torch(model, x, w, hw=target, tile=(16, 32, 16), num_stages=2)
    gemm, silu = Program.decode(program.binary).header["entries"]
    assert gemm["program"]["hw"] == silu["program"]["hw"]

    baseline = program(x, w)
    first = program.kernel.last_sim_stats
    traced = program(x, w, simulation=options)
    stats = program.kernel.last_sim_stats
    torch.testing.assert_close(traced, model(x, w), atol=1e-4, rtol=1e-4)
    assert torch.equal(baseline, traced) and first.total_cycles == stats.total_cycles
    assert not first.timeline and stats.timeline
    matrix, vector = stats.stages
    print(width, matrix.total_cycles, vector.vliw_cycles, vector.vmem_used_bytes,
          stats.hbm_bytes_read, stats.hbm_bytes_written, stats.total_cycles)
```

| 벡터 타일 원소 수 | GEMM 사이클 | SiLU 사이클 | SiLU VMEM | 전체 HBM 읽기 | 전체 HBM 쓰기 | 전체 가상 사이클 |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 2,272 | 1,192 | 2,112 B | 57,344 B | 24,576 B | 3,464 |
| 128 | 2,272 | 2,072 | 1,664 B | 57,344 B | 24,576 B | 4,344 |

이 형상에서 폭 256인 한 행을 두 타일로 나누면 SiLU 단계의 VMEM 점유량이 448 B 줄어든다.
같은 양의 데이터를 전송해도 SiLU 단계의 HBM 이벤트가 16개에서 32개로 늘고 전체 실행에 880사이클이 더 걸린다.
두 경우 모두 GEMM의 타일과 실행 시간은 같다. 추적을 켜면 이 차이를 단계별로 확인할 수 있다.

PyTorch와 표준 GEMM은 `hw=chip`, DSL은 `npu_config=chip`, 독립 실행기는 `NPUSimulator(chip)`을 받는다. 모든 컴파일 경로에 동일한 `target`도 전달할 수 있다.

컴파일 정책을 지정하는 `NPUCompilerPolicy`의 기본값은 `tile_elems=256`, `allow_spill=False`, `reorder_vpu=False`, `bank_aware=True`다. GEMM 타일, 파이프라인, Split-K, 라우팅 등은 [MatMulPolicy](../minitriton/npu/matmul_npu.py)가 담당한다. 정책은 하드웨어 헤더에 들어가지 않는다.

실행 시 `simulation=mt.NPUSimulationOptions(...)`로 자원별 경합 계산, 명령 수 한도, 추적, 비트 검증과 PE 콜백을 지정한다. 웹 프로파일러의 초기 예제는 2코어, 입력 DMA 2채널, 큐 깊이 3, 명시적 뱅크 배치를 사용한다.

`compile_npu_matmul`에서 탐색을 끈 경우의 기본값인 입력 2슬롯, 출력 1슬롯, 타일 32×32×16은 컴파일러가 선택한다.
입력 상주·bias·추가 패딩이 없는 예제의 VMEM 사용량은 `4 × (2 × (32×16 + 16×32) + 32×32) = 12,288 B`다. 기본 뱅크 배치에서는 64 B의 패딩을 더해 12,352 B를 사용한다.
출력은 1~16슬롯이며 Split-K 분할 수는 코어 수와 K 타일 수를 넘을 수 없다.

### 기존 설정과 호환성

기존 `NPUTargetConfig`와 `NPUMatMulHWConfig`의 키워드 및 위치 인자를 지원한다. 새 코드에서는 구성요소 이름을 사용한다.
예를 들어 `NPUTargetConfig(dma_channels=2)`와 `NPUTargetConfig(hardware=NPUHardwareSpec(core=NPUCoreConfig(dma=DMAConfig(channels=2))))`는 같은 설정이다.
`fabric=None`과 `VMEMConfig(layout=None)`은 허용하지 않는다. `NPUSRAMConfig(port_contention=...)`은 `NPUSimulationOptions(sram_port_contention=...)`으로 옮긴다.

`dataclasses.asdict(target)`은 `hardware`와 `policy`로 나뉜 중첩 구조를 반환한다. v1 실행기에 필요한 평면 값은 `chip.v1_config()`로 얻는다.
[바이너리 인코더](../minitriton/npu/codegen.py)는 새 커널에 `sram`과 `fabric`을 기록한다. 이전 v1 바이너리에서 생략된 구성요소는 기본값으로 채우며 기존 포트 경합 플래그는 무시한다. 이전과 실행 사이클이 달라질 수 있다.

## 6. Transformer 적용 및 검증

| 연산 | 현재 가능한 매핑 | 컴파일러가 고려할 제약 |
|---|---|---|
| Q/K/V 투영, 출력 투영, FFN | 2D GEMM, 선택적 열·행렬 bias와 ReLU, 별도 VPU 연산 | 입력 링과 출력 슬롯을 VMEM에 함께 배치한다. K 분할 시 부분합 전송과 덧셈이 필요하다. |
| Attention | 명시적 타일로 QKᵀ → 행별 최댓값·지수·합 → PV를 구성 | Q, K, V, 점수 타일, 온라인 softmax 상태, 누산기의 수명이 겹친다. 마지막 K/V 타일의 무효 열을 softmax에서 제외한다. |
| 정규화, 활성화, 잔차 연결 | DSL의 [RMSNorm, LayerNorm, SiLU, GELU](../minitriton/language.py), 축약, 원소별 연산 | VPU 폭과 축약 축, 중간값 수명, 커널 경계를 넘는 HBM 전송을 확인한다. |
| 임베딩·인덱스 접근 | DSL의 gather, scatter, 마스크, 형 변환 | 유효 원소의 전송량을 집계한다. 비연속 접근의 실제 DRAM 트랜잭션은 계산하지 않는다. |

[PyTorch 경로](../minitriton/npu/frontends.py)는 정적 형상의 연속된 1·2차원 CPU FP32 입력을 받는다.
DSL의 지원 범위가 더 넓다. 위 연산을 조합한 전체 Transformer 자동 변환, 가변 시퀀스, 요청 간 KV 캐시 관리, 모델별 prefill·decode 성능은 이 명세의 검증 범위 밖이다.
모델 종류, 배치, 헤드 수, 문맥 길이는 고정하지 않았다.

[단일 헤드 Attention](../examples/flash_attention.py)을 기본 설정으로 컴파일하고 바이너리를 재실행했다.
Q는 17×32, K와 V는 49×32, BM과 BN은 16이다. 정적 63개 명령을 두 프로그램에서 총 322회 실행했다.

| VMEM 사용 | HBM 읽기 | HBM 쓰기 | 가상 사이클 | 출력 검증 |
|---:|---:|---:|---:|---|
| 14,592 B | 27,264 B | 2,176 B | 8,986 | NumPy와 비교, atol·rtol 각 1e-4 |

Q는 한 번, K와 V는 두 프로그램에서 각각 한 번씩 읽는다. 따라서 읽기는 `4 × (17×32 + 2×2×49×32)`바이트다.
전체 점수 행렬은 HBM에 쓰지 않는다. 이 예제의 마스크는 마지막 타일 경계만 처리한다.

### 시간 모델의 적용 범위

정적 GEMM 비용과 기본 옵션의 ISA 실행은 [같은 시간 모델](../mininpu/native/Hardware.h)을 사용한다.
두 값의 일치는 구현의 일관성을 확인한다. SRAM은 [대표 접근 표본](../mininpu/native/BankLayout.h)과 [명령 구간 예약](../mininpu/native/Ports.h)을 사용하며, 사이클별 데이터 공급에 따라 PE를 정지시키지 않는다.
예를 들어 4×4 출력 고정 배열, M=N=4, K=256, 한 타일, XOR 끔, 4뱅크, 읽기 1·쓰기 8포트, 포트 경합 켬에서 MXU 점유 시간은 322사이클이다.
포트당 4 B/사이클이고 모든 입력을 MXU 실행 중 VMEM에서 읽는다고 가정하면 최소 512사이클이 필요하다. 이 구성에서는 현재 모델이 공급 제약을 과소평가한다.

HBM 행·뱅크 타이밍, 메시의 유한 버퍼와 흐름 제어, 명령 인출·디코드 비용, 유한한 레지스터·동기화 자원은 모델링하지 않는다.
하드웨어 명세의 변경은 [공통 설정 테스트](../tests/test_npu_target.py)와 [웹 프로파일러 테스트](../tests/test_web_profiler.py)에서 확인한다.

```bash
.venv/bin/python -m pytest -q tests/test_npu_target.py tests/test_web_profiler.py
.venv/bin/python -m examples.flash_attention
```
