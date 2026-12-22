# MiniTriton

MiniTriton은 PyTorch 모델과 자체 Python DSL 커널을 NPU용 MLIR로 변환하고 C++ 시뮬레이터로 CPU에서 실행하는 학습용 컴파일러입니다.
PyTorch가 모델 그래프를 담당하고 MiniTriton DSL은 개별 커널을 표현합니다. 두 경로는 행렬곱과 벡터의 네이티브 최적화 패스를 공유합니다.
모든 MiniTriton 커널은 공통 ISA 바이너리로 변환됩니다. [독립 실행과 명령어 명세](docs/NPU_ISA.md)에서 컴파일러 없이 바이너리를 재실행하거나 수정하는 방법을 확인할 수 있습니다.

> 개념 정리 및 실습 가이드는 [docs/MINITRITON_STUDY_GUIDE.md](docs/MINITRITON_STUDY_GUIDE.md)를 참고하세요.
>
> [NPU 컴파일러의 계층별 성능 최적화](docs/NPU_OPTIMIZATION_LAYERS.md)에서는 프런트엔드부터 런타임까지 12개 계층의 최적화 기법과 성능 지표를 정리합니다.
>
> [NPU 시뮬레이터 사양별 영향](docs/NPU_SIMULATOR_SPECS.md)에서는 연산 폭, 메모리 용량, 대역폭, 코어 수를 바꿀 때 타일 선택과 실행 사이클이 어떻게 달라지는지 비교합니다.

---

## 설치와 검증

Linux에서 Python 3.11 또는 3.12, C++17 컴파일러, Make, curl과 tar가 필요합니다.
[LLVM/MLIR 빌드](docs/NPU_MLIR.md#빌드와-확인)는 20.1.2 소스 트리를 공유하며 같은 버전의 개발 패키지도 사용할 수 있습니다.
저장소 루트에서 PyTorch 패키지 구성을 하나 선택하세요. 기본 설치는 CPU용 PyTorch를 사용합니다.

```bash
# CPU 환경
uv sync --locked --extra dev --extra frontends --extra pallas

# NVIDIA GPU 환경에서 CUDA 12.6용 PyTorch가 필요한 경우
uv sync --locked --no-group cpu --extra cuda --extra dev --extra frontends --extra pallas
```

`frontends`는 컴파일러와 Python 바인딩을 빌드하는 CMake, Ninja, nanobind를 설치합니다. `pallas`는 비교 예제용입니다.
CUDA 환경을 유지할 때는 이후 동기화에도 `--no-group cpu --extra cuda`를 지정하세요.
Linux에서 CUDA용 PyTorch가 Triton 패키지를 간접 설치할 수 있습니다. 두 설치 구성 모두 MiniTriton의 실행 대상은 가상 NPU입니다.

```bash
make -C minitriton/npu/mlir
.venv/bin/python -m examples.npu_frontends
.venv/bin/python -m examples.dsl_ops
.venv/bin/python -m pytest
```

## PyTorch 모델과 MiniTriton 커널

| 작성 대상 | 진입점 | 컴파일 경로 |
|---|---|---|
| 여러 연산이 연결된 모델 | `mt.compile_torch`, `mt.npu_backend` | PyTorch의 FX 그래프 → Torch-MLIR → Linalg → 모델 단위 MLIR 변환 → 커널별 스케줄 |
| 단일 GEMM, 벡터, 행 단위 축약 | `@mt.jit` | Python AST → TTIR → 네이티브 NPU 패스 |
| 임베딩, 축별 연산, FP16·BF16, 배치 행렬곱, 원자 연산 | [DSL P0~P6](docs/DSL_OPERATIONS.md) | 주소와 자료형을 검사하고 타일별 MLIR을 공통 ISA로 변환 |
| 여러 타일에 걸친 직접 구현 | `@mt.jit`과 `load_tile`, `store_tile` | 표준 GEMM은 행렬곱 패스를 거치고, 복합 타일은 MLIR의 SCF 영역과 VMEM 할당을 거쳐 공통 ISA로 변환 |

모델을 작성할 때는 PyTorch 연산으로 연결하세요. 이미 내보낸 `ExportedProgram`이 있으면 그 그래프를 그대로 가져옵니다.
입력은 정적 크기의 연속 FP32 CPU 텐서입니다. 다음 예제에서 첫 번째 행렬곱은 bias와 ReLU를 함께 처리하고, 두 번째 행렬곱은 그 결과를 사용합니다.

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

[DSL 통합 예제](examples/dsl_ops.py)는 FP16 테이블에서 토큰을 조회하고, RMSNorm과 배치 행렬곱을 거쳐 토큰별 상위 두 전문가를 선택합니다.
`atomic_add`로 선택 횟수를 집계하고 NumPy 기준값과 바이너리 재실행 결과를 대조합니다.

### 단일 커널의 스케줄 확인

[두 프런트엔드 예제](examples/npu_frontends.py)는 같은 벡터 덧셈의 출력과 메모리 계획을 비교합니다.
[지원 범위](docs/NPU_MLIR.md#inputs)와 [패스별 검증 테스트](tests/test_minitriton_frontends.py)도 참고하세요.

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
from examples.vector_add import add_kernel

x = np.arange(1003, dtype=np.float32)
y = np.ones_like(x)
out = np.empty_like(x)
cfg = mt.NPUTargetConfig(tile_elems=128)
kernel = add_kernel[(2,)](x, y, out, x.size, BLOCK_SIZE=512, npu_config=cfg)
np.testing.assert_array_equal(out, x + y)
print(kernel.npuasm)
# kernel.binary.save("add.npubin")
print(kernel.last_sim_stats)
```

### L3 타일링과 병렬화

[실행 예제](examples/npu_tiling.py)는 같은 입력으로 경계 타일 처리, 공유 SRAM, 코어별 부하 균형, Split-K와 자동 튜닝을 비교합니다.

```bash
make -C minitriton/npu/mlir
.venv/bin/python -m examples.npu_tiling
.venv/bin/python -m pytest tests/test_npu_tiling.py
```

```python
import minitriton as mt

hw = mt.NPUMatMulHWConfig(num_cores=4)
kernel = mt.compile_npu_matmul(32, 32, 512, hw=hw, block_m=32, block_n=32, block_k=16,
                               tail_policy="shrink", autotune=True)
trial = kernel.autotune_results[0]
print(trial.candidate.split_k, trial.candidate.num_stages, trial.stats.total_cycles)  # 4 3 956
```

기본값은 한 코어와 경계 패딩입니다. 두 탐색 모드는 [C++ 시뮬레이터](mininpu/native/MatrixEngine.h)의 시간 계산을 공유합니다.
`cost_model=True`는 입력 데이터 없이 후보별 완료 시간을 비교합니다.
`autotune=True`는 모든 후보의 ISA 명령을 실행하고 FP32 출력을 NumPy와 비교합니다.
[옵션과 비용 계산](docs/NPU_MLIR.md#l3) 및 [검증 결과](docs/NPU_IMPLEMENTATION_STATUS.md#l3-results)를 참고하세요.

### L4 메모리 계층과 버퍼 수명

[실행 예제](examples/npu_memory.py)는 여러 연산에서 참조하는 벡터의 마지막 사용 시점과 DMA 완료 시점을 추적합니다.
VMEM 용량을 줄이면서 버퍼 재사용, 직렬 실행, HBM 스필이 필요한 시점과 비용을 비교합니다.
행렬곱은 같은 입력을 두 가지 HBM 대역폭으로 실행해 A 패널을 공유 SRAM에 유지하는 편이 유리한지 확인합니다.

```bash
make -C minitriton/npu/mlir
.venv/bin/python -m examples.npu_memory
.venv/bin/python -m pytest tests/test_npu_memory.py
```

벡터는 `NPUTargetConfig(allow_spill=True)`로 용량 초과 시 재배치와 스필을 허용합니다.
행렬곱은 `shared_sram_bytes`로 용량을 설정하고 `memory_policy="auto"`로 입력 배치를 탐색합니다.
[설정과 통계](docs/NPU_MLIR.md#l4) 및 [시뮬레이터 결과](docs/NPU_IMPLEMENTATION_STATUS.md#l4-results)를 참고하세요.

### L5~L8 레이아웃, 데이터 이동, 스케줄과 코어 배치

[프로파일링 예제](examples/npu_profile.py)는 SRAM 뱅크와 포트, 입력 DMA 채널과 큐, VMEM 입력 재사용,
출력 파이프라인, 공유 HBM과 XY 메시를 켜고 MLIR이 고른 후보를 CPU 시뮬레이터에서 검증합니다.

```bash
make -C minitriton/npu/mlir
.venv/bin/python -m examples.npu_profile
.venv/bin/python -m pytest tests/test_npu_profile.py
```

`build/npu/matrix.html`과 `build/npu/vector.html`을 브라우저에서 열면 타일·블록별 실행 구간과
자원별 대기 시간을 볼 수 있습니다. 행렬곱 예제의 `autotune_top_k=12`는 정적 비용 순위 상위 12개만
실행해 비교합니다. 수치는 가상 NPU의 사이클입니다.

직접 실행한 커널은 `trace=True`로 기록한 뒤 `mt.profile_npu(stats)`로 집계하고
`mt.write_npu_timeline(kernel, "build/npu/run.html")`로 저장할 수 있습니다.
[P1~P6에서 달라진 점](docs/NPU_IMPLEMENTATION_STATUS.md#phases), [MLIR 설정](docs/NPU_MLIR.md#l5-l8), [카운터 해석](docs/NPU_SIMULATOR_SPECS.md#profile)을 참고하세요.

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
[사이클 계산과 값 추적](docs/NPU_SIMULATOR_SPECS.md#pe-array)에서 자세한 사용법을 확인하세요.

## 추가 실행 예제

| 예제 | 실행 명령 |
|---|---|
| FlashAttention 바이너리 생성과 독립 실행 검증 | `.venv/bin/python -m examples.isa_replay` |
| 벡터 덧셈의 TTIR, NPU IR, 어셈블리 및 실행 통계 | `.venv/bin/python -m examples.vector_add` |
| 커널 융합과 VMEM 재사용 | `.venv/bin/python -m examples.mlir_optimizations_demo` |
| 행렬곱의 XOR 스위즐과 버퍼 단계별 사이클 비교 | `.venv/bin/python -m examples.matmul_tiling_swizzle_pipeline` |

### Pallas로 NPU 최적화 재현하기

[Pallas 커널](examples/pallas_npu.py)은 MiniTriton 패스를 호출하지 않고 같은 연산과 스케줄을 직접 표현합니다.
기존 패스에서 MLIR이 제공하는 변환과 NPU별로 구현할 기능은 [NPU용 MLIR 최적화의 구현 범위](docs/NPU_MLIR.md)에 정리했습니다.
CPU에서도 [TPU 해석 모드](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html)로 DMA와 세마포어 동작을 확인할 수 있습니다.

```bash
.venv/bin/python -m examples.pallas_npu_demo
.venv/bin/python -m pytest tests/test_minitriton_pallas.py
```

| MiniTriton 최적화 | Pallas에서 표현한 방식 |
|---|---|
| 2D 타일링 | 프로그램 하나가 `BlockSpec`으로 출력 타일 하나를 맡고 K축을 순회 |
| XOR 스위즐 | DMA 이후 VMEM 슬롯의 열을 `col ^ (row % min(16, width))`로 재배열하고 dot 전에 복원 |
| 멀티버퍼와 DMA | A/B별 VMEM 링과 슬롯별 DMA 세마포어를 할당. S−1개를 미리 읽고, 각 단계에서 다음 복사를 시작한 뒤 현재 복사를 대기 |
| 벡터 덧셈 | 입력과 출력 DMA에 별도 핑퐁 버퍼를 사용하고 슬롯 재사용 전에 이전 쓰기 완료를 확인 |
| affine + ReLU 융합 | 한 커널에서 출력 VMEM을 중간값에 재사용. FP32 256원소 × 2슬롯 기준 2,048바이트 절약 |

기본 데모는 MiniTriton 시뮬레이터와 수치 결과를 비교합니다. VMEM 바이트와 사이클은 가상 NPU 모델 값입니다.
타일 경계에서는 입력을 0으로 패딩하므로 원본의 부분 DMA와 전송량이 다를 수 있습니다.
XOR은 가상 NPU의 주소 변환을 소프트웨어로 재현합니다. TPU에서의 뱅크 충돌 감소나 FMA 명령 선택을 보장하지 않습니다.

TPU가 연결된 JAX 환경에서는 `python -m examples.pallas_tpu_benchmark`로 네이티브 실행을 비교합니다.
이때는 FP32 1024² 행렬, 128×128×128 타일, 1 MiB 논리 VMEM 예산을 사용합니다.
컴파일과 전송을 제외하고 3회 예열 후 20회 동기화한 호출의 중앙값과 p90을 출력합니다.

---

## 코드 위치

| 구성 요소 | 코드 |
|---|---|
| PyTorch 그래프와 Linalg 변환 | [pytorch.py](minitriton/frontend/pytorch.py), [conversion](minitriton/conversion) |
| 자체 DSL과 TTIR | [compiler.py](minitriton/compiler.py), [ast_to_ttir.py](minitriton/frontend/ast_to_ttir.py), [passes](minitriton/passes) |
| NPU 연산 정의와 공통 패스 | [NPUOps.td](minitriton/npu/mlir/NPUOps.td), [NPU.cpp](minitriton/npu/mlir/NPU.cpp) |
| 벡터 코드 생성과 실행 | [compiler.py](minitriton/npu/compiler.py), [codegen.py](minitriton/npu/codegen.py), [machine.py](mininpu/machine.py) |
| 행렬곱 실행 계획과 시뮬레이션 | [matmul_npu.py](minitriton/npu/matmul_npu.py), [MatrixEngine.h](mininpu/native/MatrixEngine.h), [Units.h](mininpu/native/Units.h) |
