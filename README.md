# MiniTriton

MiniTriton은 PyTorch 모델과 자체 Python DSL 커널을 NPU용 MLIR로 변환하고 C++ 시뮬레이터로 CPU에서 실행하는 학습용 컴파일러입니다.
PyTorch가 모델 그래프를 담당하고 MiniTriton DSL은 개별 커널을 표현합니다. 두 경로는 행렬곱과 벡터의 네이티브 최적화 패스를 공유합니다.
모든 MiniTriton 커널은 컴파일러 없이도 실행할 수 있는 공통 ISA 바이너리로 변환됩니다.

[하드웨어 명세](docs/npu_hardware_spec.md) · [컴파일러 정책 명세](docs/npu_compiler_policy_spec.md) · [시뮬레이션 옵션 명세](docs/npu_simulation_options_spec.md) · [계층 분류](docs/npu_optimization_layers.md) · [구현 현황](docs/npu_implementation_status.md) · [구현 로드맵](docs/npu_implementation_roadmap.md)

---

## 설치와 검증

Linux에서 Python 3.11 또는 3.12, C++17 컴파일러, Make, curl과 tar가 필요합니다.
LLVM/MLIR 빌드는 20.1.2 소스 트리를 공유하며 같은 버전의 개발 패키지도 사용할 수 있습니다.
저장소 루트에서 PyTorch 패키지 구성을 하나 선택하세요. 기본 설치는 CPU용 PyTorch를 사용합니다.

```bash
# CPU 환경
uv sync --locked --extra dev --extra frontends

# NVIDIA GPU 환경에서 CUDA 12.6용 PyTorch가 필요한 경우
uv sync --locked --no-group cpu --extra cuda --extra dev --extra frontends
```

`frontends`는 컴파일러와 Python 바인딩을 빌드하는 CMake, Ninja, nanobind를 설치합니다.
CUDA 환경을 유지할 때는 이후 동기화에도 `--no-group cpu --extra cuda`를 지정하세요.
Linux에서 CUDA용 PyTorch가 Triton 패키지를 간접 설치할 수 있습니다. 두 설치 구성 모두 MiniTriton의 실행 대상은 가상 NPU입니다.

```bash
make -C minitriton/npu/mlir
.venv/bin/python -m examples.npu_frontends
.venv/bin/python -m examples.dsl_ops
.venv/bin/python -m pytest
```

### 테스트 실행

전체 테스트는 저장소 루트에서 `.venv/bin/python -m pytest`로 실행합니다. 예를 들어 하드웨어와 타이밍만 확인하려면 `.venv/bin/python -m pytest tests/hardware tests/timing`을 사용하세요.

| 디렉터리 | 검증 범위 |
|---|---|
| [frontend](tests/frontend/) | MiniTriton DSL과 PyTorch 모델 변환 |
| [compiler](tests/compiler/) | MLIR 패스, 타일 선택, 정적 비용과 자동 튜닝 |
| [correctness](tests/correctness/) | 수치 정확성, ISA와 바이너리 재실행 |
| [hardware](tests/hardware/) | MXU, VPU, SRAM, DMA와 코어 간 통신 |
| [timing](tests/timing/) | 실행 옵션, 자원 경합, 의존성 및 사이클별 전송 |
| [profiler](tests/profiler/) | 성능 카운터, 타임라인과 웹 프로파일러 |

기능 테스트는 기본 `cycle` 모델로 실행합니다. 구간 모델의 시간 규칙과 정적 비용을 대조할 때는 [공통 설정](tests/simulation.py)의 `INTERVAL`을 명시합니다. 자동 튜닝은 기본 모델로 실행한 뒤 각 후보를 같은 설정으로 고정하고 구간 모델에서 별도로 검증합니다.

## PyTorch 모델과 MiniTriton 커널

Transformer 추론을 목표로 행렬곱·벡터·명시적 타일이 [하나의 장치 설정](docs/npu_hardware_spec.md)을 사용합니다.
[NPUHardwareSpec](mininpu/hardware.py)에 코어별 제어 유닛·스칼라 연산기·레지스터 파일·MXU·VPU·VMEM·DMA와 칩 공용 SRAM·HBM·NoC를 정의합니다.
[VPU 실행 유닛](docs/npu_hardware_spec.md#vpu)은 FP ALU, 정수 ALU, FMA, SFU, 축약, 재배열의 여섯 종류입니다. 예를 들어 `mt.VPUConfig(sfu=mt.ExecutionUnitConfig(width=16, latency=12, count=2))`로 SFU만 바꿀 수 있습니다.
코어당 VPU 발행 폭은 `mt.ControlUnitConfig(vpu_issue_width=2)`로 지정합니다. 같은 바이너리를 `mt.NPUSimulationOptions(vpu_pipelining=False)`로 다시 실행하면 직렬 실행과 비교할 수 있습니다.
같은 `chip = mt.NPUHardwareSpec()`을 PyTorch와 행렬곱에는 `hw=chip`, DSL에는 `npu_config=chip`으로 전달하세요.
[컴파일 정책](minitriton/npu/target.py)은 `mt.NPUTargetConfig(hardware=chip, policy=mt.NPUCompilerPolicy(tile_elems=128))`로 지정합니다.
[실행 옵션](mininpu/options.py)은 `simulation=mt.NPUSimulationOptions(trace=True)`로 실행할 때 전달합니다. 같은 바이너리에서 HBM 포트, NoC 링크, 명령 내부 SRAM 뱅크 충돌과 유닛 간 SRAM 포트 경합을 각각 켜거나 끌 수 있습니다. 기본값은 모두 켜짐입니다.
MXU·VPU·DMA의 SRAM 접근은 기본적으로 사이클별로 계산합니다(`"cycle"`). `trace=True`로 전송 기록을 확인하거나 `simulation=mt.NPUSimulationOptions(sram_access_model="interval")`로 기존 구간 모델을 선택하세요. [두 방식의 차이와 FlashAttention 실험](docs/npu_simulation_options_spec.md#sram-cycle)을 확인할 수 있습니다.
기존 `mt.NPUMatMulHWConfig`와 개별 키워드 인자도 사용할 수 있습니다.

| 작성 대상 | 진입점 | 컴파일 경로 |
|---|---|---|
| 여러 연산이 연결된 모델 | `mt.compile_torch`, `mt.npu_backend` | PyTorch의 FX 그래프 → Torch-MLIR → Linalg → 모델 단위 MLIR 변환 → 커널별 스케줄 |
| PyTorch에서 실행 가능한 DSL 생성 | `torch.compile(..., backend=mt.DSLBackend())` | 같은 모델 단위 MLIR 변환 → 커널별 `@mt.jit` 소스 → TTIR → NPU 패스 → 공통 ISA |
| 단일 GEMM, 벡터, 행 단위 축약 | `@mt.jit` | Python AST → TTIR → 네이티브 NPU 패스 |
| 임베딩, 축별 연산, FP16·BF16, 배치 행렬곱, 원자 연산 | `@mt.jit` | 주소와 자료형을 검사하고 타일별 MLIR을 공통 ISA로 변환 |
| 여러 타일에 걸친 직접 구현 | `@mt.jit`과 `load_tile`, `store_tile` | 표준 GEMM은 행렬곱 패스를 거치고, 복합 타일은 MLIR의 SCF 영역과 VMEM 할당을 거쳐 공통 ISA로 변환 |

모델을 작성할 때는 PyTorch 연산으로 연결하세요. 이미 내보낸 `ExportedProgram`이 있으면 그 그래프를 그대로 가져옵니다.
입력은 크기가 고정된 비어 있지 않은 1~4차원 연속 CPU 텐서입니다. FP32·FP16·BF16·int32·int64·bool을 지원합니다.
다음 FP32 예제에서 첫 번째 행렬곱은 bias와 ReLU를 함께 처리하고, 두 번째 행렬곱은 그 결과를 사용합니다.

```python
import torch
import minitriton as mt

class MLP(torch.nn.Module):
    def forward(self, x, w1, b1, w2, b2):
        return torch.relu(x @ w1 + b1) @ w2 + b2

args = tuple(torch.randn(s) for s in [(32, 48), (48, 32), (32,), (32, 16), (16,)])
model = MLP()
exported = torch.export.export(model, args)
program = mt.compile_torch(exported, *args)
torch.testing.assert_close(program(*args), model(*args), atol=1e-4, rtol=1e-4)
print(program.linalg)  # 최적화된 Linalg 함수
print(program.npuir)   # 한 함수에 연결된 두 npu.matmul
```

기존 DSL에서 여러 전체 행렬곱을 연결한 코드는 위처럼 모델로 옮기세요. 타일을 직접 공유하거나 누산 상태를 제어하려면
[FlashAttention 커널](examples/flash_attention.py)처럼 한 타일 프로그램 안에 여러 연산을 작성할 수 있습니다.
이 커널은 마지막 K/V 타일의 유효하지 않은 열을 최댓값과 정규화 계산 전에 제외합니다.
`.venv/bin/python -m examples.flash_attention`을 실행하면 `build/npu/replay/`에 바이너리와 입력을 저장하고 독립 실행 결과를 NumPy와 비교합니다.

[DSL 통합 예제](examples/dsl_ops.py)는 FP16 테이블에서 토큰을 조회하고, RMSNorm과 배치 행렬곱을 거쳐 토큰별 상위 두 전문가를 선택합니다.
`atomic_add`로 선택 횟수를 집계하고 NumPy 기준값과 바이너리 재실행 결과를 대조합니다.

### torch.compile에서 MiniTriton DSL 생성

`mt.DSLBackend`는 TorchDynamo에 직접 등록하는 백엔드입니다. TorchInductor나 Triton 설치가 필요하지 않습니다.
입력으로 받은 FX 그래프를 수정하지 않고 Torch-MLIR로 가져와서 Linalg 연산을 융합합니다.
[DSL 생성기](minitriton/conversion/linalg_to_dsl.py)는 단계별 커널을 작성하고, 기존 DSL 파서가 각 커널을 TTIR로 변환합니다.
실행 시에는 이 커널들을 연결한 MiniNPU 바이너리를 사용합니다. `mt.npu_backend`는 기존 MLIR 직접 변환 경로를 유지합니다.

```python
import torch
import minitriton as mt
from examples.npu_frontends import Projection

backend = mt.DSLBackend(output_dir="build/npu/dsl")
model = torch.compile(Projection(), backend=backend, fullgraph=True, dynamic=False)
x, w, bias = torch.randn(7, 13), torch.randn(13, 9), torch.randn(9)
y = model(x, w, bias)
torch.testing.assert_close(y, torch.relu(x @ w + bias), atol=1e-4, rtol=1e-4)
print(backend.source)
print(backend.paths[-1])
```

첫 호출 후 `backend.source`에서 가장 최근 소스를 확인할 수 있습니다. 같은 형상과 자료형으로 컴파일된 그래프를 재사용하면 새 파일을 만들지 않습니다.
`output_dir`를 생략하면 메모리에만 보관합니다. 지정하면 기존 파일을 보존하면서 `graph_0.py`, `graph_1.py` 순으로 저장합니다.
`backend.programs`에는 컴파일한 그래프별로 소스(`dsl_source`), 패스 기록(`pass_trace`), 바이너리(`binary`)가 남습니다.
모델이나 `ExportedProgram`을 직접 컴파일할 때도 `mt.compile_torch(model, *args, emit_dsl=True)`를 사용할 수 있습니다.

저장한 모듈의 `run(*inputs)`는 `INPUT_NAMES` 순서대로 `INPUT_SHAPES`와 `INPUT_DTYPES`에 맞는 연속 CPU 텐서를 받고 평탄화된 튜플을 반환합니다.
그래프 입력으로 분리된 가중치와 버퍼도 전달해야 합니다. 파일에는 이 텐서들의 값이 포함되지 않습니다.
하드웨어와 행렬곱 정책을 지정하려면 `run(*inputs, npu_config=chip, policy=policy)`를 사용하세요.
파일을 수정한 후에는 해당 모듈을 새로 불러와 실행하세요. 컴파일된 모델의 바이너리는 그대로 유지됩니다.

[실행 검증](tests/frontend/test_torch_dsl.py)은 GEMM과 bias·ReLU, 전치, 브로드캐스트, 꼬리 타일, 마지막 축 축약과
안정적인 Softmax를 조합한 단일 헤드 Attention을 포함합니다. 정적 1~4차원 입력에서 `view`·`reshape`·`flatten`은
버퍼를 공유합니다. `transpose`·`permute`는 NPU 타일을 재배치하며, 배치·헤드 축 브로드캐스트와
[임의 축 축약](tests/frontend/test_torch_reductions.py)을 지원합니다. [배치 행렬곱](tests/frontend/test_torch_transformer.py)은 `torch.bmm`과
`[..., M, K] @ [..., K, N]`을 `MXU.BATCH`로 실행합니다. 같은 크기의 3차원 배치는 `mt.bmm`,
서로 다른 차원이나 브로드캐스트를 쓰는 배치는 `mt.dot`으로 출력합니다. `tile=(BM, BN, BK)`로 분할 크기를
정할 수 있습니다. 2차원 GEMM 전용 스케줄 정책은 배치 행렬곱에 적용할 수 없습니다.

`sum`·`mean`·`amax`·`amin`은 여러 축과 `keepdim`을 지원합니다. `prod`·`argmax`·`argmin`은
단일 축 또는 전체 입력에 적용할 수 있습니다. `max(dim)`과 `min(dim)`은 값과 int64 인덱스를 반환합니다.
`any`·`all`·`logsumexp`·`var`·`std`도 지원합니다. 분산과 표준편차의 `correction`은 축약 원소 수보다 작은 0 이상의 정수여야 합니다.

[`topk`·`sort`·`argsort`](tests/frontend/test_torch_order.py)는 지정한 축의 값과 int64 인덱스를 처리합니다.
동점이면 원래 순서를 유지하고, `topk(sorted=False)`는 선택한 원소를 원본 인덱스 순으로 반환합니다.
따라서 동점 인덱스나 정렬을 생략한 경우의 순서는 PyTorch CPU 실행과 다를 수 있습니다. `k`는 1 이상이어야 합니다.

[`gather`·`scatter`·`index_select`](tests/frontend/test_torch_indexing.py)는 정수 인덱스의 범위를 검사합니다.
`scatter`는 텐서 또는 유한한 스칼라로 선택한 위치를 갱신한 새 텐서를 반환합니다.
`zeros_like(x).scatter(...)`는 커널 안에서 타일을 0으로 초기화합니다. 첫 축의 `index_select`는
임베딩과 같이 선택한 슬라이스만 HBM에서 읽습니다.

[`cumsum`·`cumprod`·`cummax`·`cummin`](tests/frontend/test_torch_scan.py)은 임의의 단일 축에서
`SCAN`으로 실행합니다. 누적 최댓값과 최솟값은 동점에서 마지막 위치를 int64로 반환합니다.
같은 축의 `flip → 누적 연산 → flip`은 값만 사용할 때 역방향 스캔 한 번으로 처리합니다.
정수 누적 합과 곱은 기본적으로 int64로 승격하고 지정한 정수 너비에서 넘친 상위 비트를 버립니다.

[`cat`·`stack`·`split`·슬라이싱](tests/frontend/test_torch_slicing.py)은 정적 축과 비어 있지 않은
결과를 지원합니다. `chunk`·`tensor_split`(분할 수)·`unbind`에서 사용하지 않는 결과는 읽지 않습니다.
정수 선택, 양수 간격의 슬라이스, `narrow`, `flip`도 처리합니다.
`torch.cat((torch.zeros_like(x[:1]), x.cumsum(0)[:-1]))`처럼 같은 축에 항등원을 붙이고 마지막 원소를 제외하는 패턴은
합이나 곱을 다른 곳에서 사용하지 않을 때 `exclusive=True`인 스캔으로 합칩니다.

[수학·활성화 함수](tests/frontend/test_torch_math.py)는 `erfc`, `reciprocal`, 짝수 반올림 `round`,
`clamp`, `fmod`, `remainder`, `isinf`·`isnan`·`isfinite`·`signbit`를 포함합니다.
GELU의 `none`·`tanh` 방식, 양수 `beta`와 유한한 `threshold`를 쓰는 Softplus, Mish를 지원합니다.
FP16·BF16의 LayerNorm과 LogSoftmax는 FP32로 계산한 뒤 출력 자료형으로 변환합니다.
FP32와 int32 사이의 `view(dtype)`은 비트 패턴을 재해석하는 `mt.bitcast`로 출력합니다.

### DSL과 PyTorch 연산 비교

[연산별 비교](examples/torch_op_parity.py)는 공개 DSL 텐서 함수 100개에 대응하는 PyTorch 식을 한 개씩 실행합니다.
같은 입력에서 직접 작성한 DSL 식, `mt.npu_backend`, `mt.DSLBackend()`의 결과를 PyTorch 기본 실행과 비교합니다.
두 백엔드는 `fullgraph=True, dynamic=False`로 컴파일하며 FX 그래프가 그대로인지, MiniNPU 바이너리가 생성됐는지 검사합니다.

```bash
.venv/bin/python -m examples.torch_op_parity
.venv/bin/python -m examples.torch_op_parity --json > build/npu/torch_op_parity.json
.venv/bin/python -m pytest -q tests/frontend/test_torch_op_parity.py
```

출력 형상과 자료형, 정수·불리언 값은 정확히 일치해야 합니다. 부동소수점은 `rtol=1e-5`, `atol=2e-6`을 적용합니다.
DSL이 반환하는 int32 인덱스는 비교 커널에서 PyTorch의 int64로 명시적으로 변환합니다.
대표 입력에서 한 경로라도 실패하거나 미분류 공개 심벌이 생기면 명령은 오류 코드로 종료합니다.
자료형·컴파일 상수 7개와 포인터·그리드·원자 연산 등 커널 전용 API 16개는 별도로 분류합니다.
각 함수의 다른 인자 조합, 동적 크기, 임의의 PyTorch 연산까지 보장하는 검사는 아닙니다.

### 정수 토큰에서 BF16 로짓까지

`.venv/bin/python -m examples.torch_transformer`를 실행하면 [디코더 예제](examples/torch_transformer.py)가
int64 토큰 ID를 받아 BF16 임베딩, RMSNorm, Q·K·V 투영, 인과 GQA, 잔차 연결, SiLU 게이트와 출력층을
함께 컴파일합니다. 5토큰과 1토큰 입력의 로짓을 각각 PyTorch와 대조하고 생성한 소스를 `build/npu/dsl/`에 저장합니다.

| 연산 | 두 PyTorch 백엔드에서 지원하는 범위 |
|---|---|
| `nn.Embedding`, `F.embedding` | int32·int64 인덱스로 부동소수점 테이블의 행을 읽습니다. `mt.embedding`은 각 인덱스의 범위를 검사합니다. |
| 행렬곱·축약 | FP16·BF16 입력의 곱셈과 누산은 FP32로 수행합니다. 축약 한 번에 읽는 영역과 중간값이 VMEM에 들어가야 합니다. |
| `F.scaled_dot_product_attention` | `dropout_p=0`에서 기본·사용자 지정 배율, 인과·가산·불리언 마스크와 GQA를 지원합니다. 불리언 마스크의 `True`는 허용된 위치입니다. 모두 가린 행의 결과는 0이며 점수와 확률 행렬은 HBM에 저장합니다. |
| 정수·불리언 | 정수 덧셈·뺄셈·곱셈, 축별 합·곱·최댓값·최솟값과 비교·비트 연산·`torch.where`를 지원합니다. |
| 자료형 변환 | `.float()`, `.half()`, `.to(dtype=...)` 등의 변환을 지원합니다. Torch-MLIR에서 입력 메타데이터 검사를 확인하고 증명할 수 없는 조건과 CPU 외 장치로의 변환은 거부합니다. |

[정밀도 테스트](tests/frontend/test_torch_precision.py)는 컴파일한 바이너리와 저장한 DSL을 각각 재실행해
자료형과 값을 확인합니다. 추론 시 가중치가 있는 모델은 `torch.no_grad()`에서 실행하세요.

### 단일 커널의 스케줄 확인

[두 프런트엔드 예제](examples/npu_frontends.py)는 같은 벡터 덧셈의 출력과 메모리 계획을 비교합니다.
[지원 범위](docs/npu_implementation_status.md#l2)와 [패스별 검증 테스트](tests/frontend/test_minitriton_frontends.py)도 참고하세요.

```python
import torch
import minitriton as mt
from examples.npu_frontends import Projection

x, w, bias = torch.randn(77, 85), torch.randn(85, 53), torch.randn(53)
program = mt.compile_torch(Projection(), x, w, bias, cost_model=True)
torch.testing.assert_close(program(x, w, bias), Projection()(x, w, bias), atol=1e-4, rtol=1e-4)
print(program.linalg)
print(program.npuir)
print(program.npuasm)
best = program.kernel.estimated_cost
print(best.tile, best.num_stages, best.total_cycles)

model = torch.compile(Projection(), backend=mt.npu_backend, fullgraph=True, dynamic=False)
y = model(x, w, bias)
```

```python
import numpy as np
import minitriton as mt
from examples.npu_frontends import add

x = np.arange(1003, dtype=np.float32)
y = np.ones_like(x)
out = np.empty_like(x)
cfg = mt.NPUTargetConfig(tile_elems=128)
kernel = add[(2,)](x, y, out, x.size, BLOCK_SIZE=512, npu_config=cfg)
np.testing.assert_array_equal(out, x + y)
print(kernel.npuasm)
# kernel.binary.save("add.npubin")
print(kernel.last_sim_stats)
```

실행할 때 `check_bits=True`를 추가하면 중간 결과와 최종 출력을 [비트 단위로 검증](docs/npu_implementation_status.md#validation)합니다.

### L3 타일링과 병렬화

[실행 예제](examples/npu_tiling.py)는 같은 입력으로 경계 타일 처리, 공유 SRAM, 코어별 부하 균형, Split-K와 자동 튜닝을 비교합니다.

```bash
make -C minitriton/npu/mlir
.venv/bin/python -m examples.npu_tiling
.venv/bin/python -m pytest tests/compiler/test_npu_tiling.py
```

```python
import minitriton as mt

hw = mt.NPUMatMulHWConfig(num_cores=4)
kernel = mt.compile_npu_matmul(32, 32, 512, hw=hw, block_m=32, block_n=32, block_k=16,
                               tail_policy="shrink", autotune=True)
trial = kernel.autotune_results[0]
print(trial.candidate.split_k, trial.candidate.num_stages, trial.stats.total_cycles)  # 3 2 2790
```

기본값은 한 코어와 경계 패딩입니다.
`cost_model=True`는 입력 데이터 없이 구간 모델로 후보별 완료 시간을 추정합니다.
`autotune=True`는 사이클 모델로 모든 후보의 ISA 명령을 실행하고 FP32 출력을 NumPy와 비교합니다.
[타일링 옵션](docs/npu_implementation_status.md#l3)과 [검증 결과](docs/npu_implementation_status.md#l3-results)를 참고하세요.

### L4 메모리 계층과 버퍼 수명

[실행 예제](examples/npu_memory.py)는 여러 연산에서 참조하는 벡터의 마지막 사용 시점과 DMA 완료 시점을 추적합니다.
VMEM 용량을 줄이면서 버퍼 재사용, 직렬 실행, HBM 스필이 필요한 시점과 비용을 비교합니다.
행렬곱은 같은 입력을 두 가지 HBM 대역폭으로 실행해 A 패널을 공유 SRAM에 유지하는 편이 유리한지 확인합니다.

```bash
make -C minitriton/npu/mlir
.venv/bin/python -m examples.npu_memory
.venv/bin/python -m pytest tests/hardware/test_npu_memory.py
```

벡터는 `NPUTargetConfig(allow_spill=True)`로 용량 초과 시 재배치와 스필을 허용합니다.
행렬곱은 `shared_sram_bytes`로 용량을 설정하고 `memory_policy="auto"`로 입력 배치를 탐색합니다.
[메모리 설정](docs/npu_implementation_status.md#l4)과 [시뮬레이터 결과](docs/npu_implementation_status.md#l4-results)를 참고하세요.

### 웹 프로파일러

설치와 MLIR 빌드를 마친 뒤 저장소 루트에서 실행하고 [로컬 프로파일러](http://127.0.0.1:8787/)를 여세요.
포트를 바꾸려면 `--port 9000`처럼 지정합니다.

```bash
.venv/bin/python -m minitriton.profiler
```

첫 화면에서 FP32 행렬곱과 ReLU가 실행됩니다. **코어 수**를 2에서 4로 바꾸고 **시뮬레이션 실행 → 실행 비교**를 누르면
같은 입력에 대한 가상 사이클, 전송량과 지연 변화를 확인할 수 있습니다. 기본 설정에서는 13,724에서 7,360사이클로 줄고
HBM 전송량은 160 KiB로 유지됩니다. **경합 시뮬레이션**에서 항목을 하나씩 꺼서 어느 자원에서 대기가 발생하는지 비교할 수 있습니다.

- **타임라인**에서 막대를 선택해 발행·시작·종료·결과 준비 시각, PC와 VMEM 접근 범위를 확인하세요.
  아래 명령 표에서 행을 선택하면 해당 명령이 강조됩니다. **성능 카운터**에는 코어별 중첩 시간과 자원별 대기가 표시됩니다.
- **PE 배열**에서는 출력 고정 또는 가중치 고정 모드의 MXU 명령을 사이클별로 살펴볼 수 있습니다.
  **입력 재사용 자동 튜닝**은 타일과 스테이지 설정을 유지하고 재사용 후보를 최대 3개 실행합니다.
- 웹에서 실행할 수 있는 연산은 행렬곱과 ReLU(`M, N, K` 각각 1~256), 벡터 덧셈과 `exp(x) + abs(y)`(길이 1~32,768)입니다.
- **SRAM 접근**의 기본값은 **사이클별**입니다. 기존 동작을 비교하려면 **명령 구간**을 선택하세요. 타임라인의 VPU 막대를 누른 뒤 **VPU 그룹과 사이클별 SRAM 전송**을 열면 그룹별 입력 요청, 계산 시작, 쓰기 요청과 결과 준비 시각이 표시됩니다.
- **행렬곱**에서 MXU 입력은 기본적으로 공통 설정을 따릅니다. 사이클별로 실행하면 PE 배열에서 입력 대기와 실제 연산 시각을 확인할 수 있습니다. A와 B의 FIFO 깊이를 각각 바꿔 비교해 보세요.
- **벡터 연산**의 **벡터 결과 전달**과 **VPU 비순차 발행**은 독립적으로 선택합니다. Python에서는 `mt.NPUSimulationOptions(sram_access_model="cycle", vector_forwarding=True, vpu_out_of_order=True)`로 함께 켭니다.
- **벡터 연산**에서 `exp(x) + abs(y)`를 선택하고 읽기·쓰기 포트를 각각 2개로 설정하면 SFU와 FP ALU의 동시 발행을 확인할 수 있습니다. **VPU 발행 폭**을 1로 바꿔 비교해 보세요.
  [로컬 서버](minitriton/profiler.py)는 고정 시드로 입력을 생성하고 C++ 시뮬레이터의 결과를 NumPy와 대조합니다.
- 다른 커널은 아래의 `mt.write_npu_timeline`으로 저장한 HTML을 **열기**로 불러오세요.
  `python -m mininpu run`의 `--trace` JSON도 열 수 있습니다. 이 경우 관측 구간은 마지막 종료·준비 시각까지이며
  이벤트만으로 알 수 없는 통계는 생략합니다.
- 파일은 브라우저에서 읽습니다. 최근 8개 실행 기록은 새로고침하면 사라집니다. 보관하려면 **JSON 저장**을 누르세요.
  내보낸 JSON과 오프라인 HTML은 서버 없이도 HTML의 **열기**로 비교할 수 있습니다.

#### 임계 경로와 메모리 병목 확인

1. **임계 경로 강조**를 누르면 마지막 완료 시각을 결정한 경로 하나가 강조됩니다. 타임라인 아래 **임계 경로**에서 자원별 기여 시간과 순서를 보고 구간을 선택해 해당 명령으로 이동하세요.
2. **SRAM 접근 → 명령 구간**에서 4코어로 실행하세요. 행렬곱에서 C1의 첫 CTRL 대기 막대를 누르면 앞선 HBM 읽기 두 건(각 64사이클), 자신의 HBM 읽기(64), 링크(34), DMA(64)가 290사이클의 대기를 어떻게 구성했는지 볼 수 있습니다. 선행 이벤트 버튼으로 원인을 따라갈 수 있습니다.
3. **DMA B/cycle**은 64로 두고 **HBM B/cycle**만 바꿔 비교하세요. 링크 대역폭, 홉 지연, 메시 열 수, 메모리 노드도 독립적으로 설정할 수 있습니다.
4. **메모리 · 전송 설정**에서 DMA 시작 지연과 큐 깊이, 출력 슬롯, SRAM 뱅크와 포트 수를 조절합니다.
5. **명령 구간**으로 2코어 행렬곱을 실행하고 **경합 시뮬레이션**에서 **유닛 간 SRAM 포트 경합**만 끄면 실행 시간이 5,632에서 4,928사이클로 줄어듭니다. 뱅크 구성과 명령 내부 충돌 계산은 유지됩니다.

Python에서는 [NPUSimulationOptions](docs/npu_simulation_options_spec.md)로 선택합니다. `trace=False`에서도 경합은 계산됩니다.
아래 코드는 컴파일된 행렬곱과 입력을 그대로 사용해 유닛 간 포트 경합의 영향을 비교합니다.

```python
from mininpu.events import critical_path

stats = kernel.run(a, b, out, simulation=mt.NPUSimulationOptions(trace=True))
ideal_ports = kernel.run(a, b, out, simulation=mt.NPUSimulationOptions(sram_port_contention=False))
print(stats.total_cycles, ideal_ports.total_cycles)
profile = mt.profile_npu(stats)
print(profile.port_stall_cycles, profile.critical_path)
wait = next(e for e in stats.timeline if e.stall_reason == "dma_input")
print(critical_path(stats.timeline, wait.event_id))  # 실행 시작부터 해당 대기가 끝날 때까지
```

이전 버전의 파일도 열 수 있습니다. 임계 경로와 선행 이벤트를 보려면 새 버전에서 다시 추적하세요.
[포트 모델의 범위와 검증 결과](docs/npu_implementation_status.md#port-timing)를 참고하세요.

### L5~L8 레이아웃, 데이터 이동, 스케줄과 코어 배치

[프로파일링 예제](examples/npu_profile.py)는 SRAM 뱅크와 포트, 입력 DMA 채널과 큐, VMEM 입력 재사용,
출력 파이프라인, 공유 HBM과 XY 메시를 구성하고 MLIR이 고른 후보를 CPU 시뮬레이터에서 검증합니다.

```bash
make -C minitriton/npu/mlir
.venv/bin/python -m examples.npu_profile
.venv/bin/python -m pytest tests/profiler/test_npu_profile.py
```

`build/npu/matrix.html`과 `build/npu/vector.html`을 브라우저에서 열면 타일·블록별 실행 구간과
자원별 대기 시간을 볼 수 있습니다. 행렬곱 예제의 `autotune_top_k=12`는 정적 비용 순위 상위 12개만
실행해 비교합니다. 수치는 가상 NPU의 사이클입니다.

직접 실행한 커널은 `trace=True`로 기록한 뒤 `mt.profile_npu(stats)`로 집계하고
`mt.write_npu_timeline(kernel, "build/npu/run.html")`로 저장할 수 있습니다.
[P1~P6에서 달라진 점](docs/npu_implementation_status.md#phases)과 [정책별 비교](docs/npu_implementation_status.md#policy-results)를 참고하세요.

### MXU의 PE 배열 실행

`mt.NPUMatMulHWConfig(mxu_dim=8, pe_dataflow="output_stationary")`를 `hw`로 넘기면
8×8 배열에서 각 PE가 출력 부분합을 유지합니다. `"weight_stationary"`는 B를 먼저 적재한 뒤 부분합을 아래로 전달합니다.
기본값 `"throughput"`은 기존 처리량 모델을 사용합니다.

```bash
.venv/bin/python -m examples.npu_pe_array
```

[예제](examples/npu_pe_array.py)는 2×2 배열의 누산 과정을 출력하고
`build/npu/pe_output_stationary.html`과 `build/npu/pe_weight_stationary.html`을 생성합니다.
보고서의 **PE 배열** 탭에서 MXU 명령과 사이클을 고르고 PE를 누르면 해당 연산의 A·B·C 좌표가 표시됩니다.
[PE 배열 검증 결과](docs/npu_implementation_status.md#pe-results)에서 데이터플로별 사이클을 비교할 수 있습니다.

## 코드 위치

| 구성 요소 | 코드 |
|---|---|
| PyTorch 그래프와 Linalg 변환 | [pytorch.py](minitriton/frontend/pytorch.py), [conversion](minitriton/conversion) |
| 자체 DSL과 TTIR | [compiler.py](minitriton/compiler.py), [ast_to_ttir.py](minitriton/frontend/ast_to_ttir.py), [passes](minitriton/passes) |
| NPU 연산 정의와 공통 패스 | [NPUOps.td](minitriton/npu/mlir/NPUOps.td), [NPU.cpp](minitriton/npu/mlir/NPU.cpp) |
| 벡터 코드 생성과 실행 | [compiler.py](minitriton/npu/compiler.py), [codegen.py](minitriton/npu/codegen.py), [machine.py](mininpu/machine.py) |
| 행렬곱 실행 계획과 시뮬레이션 | [matmul_npu.py](minitriton/npu/matmul_npu.py), [MatrixEngine.h](mininpu/native/MatrixEngine.h), [Units.h](mininpu/native/Units.h) |
