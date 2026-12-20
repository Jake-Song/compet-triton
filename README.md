# MiniTriton

Triton 컴파일러의 동작 원리를 처음부터 직접 구현하며 이해하기 위한 학습용 GPU/NPU 컴파일러입니다.  
기본 `@mt.jit` 경로는 Triton 런타임에 의존하지 않고 **Python AST → TTIR → (GPU: TTGIR → LLIR → PTX → CUBIN → SASS / NPU: NPU-IR → VLIW → Simulator)**까지 레이어별로 분리해 구현했습니다.

> 개념 정리 및 실습 가이드는 [docs/MINITRITON_STUDY_GUIDE.md](docs/MINITRITON_STUDY_GUIDE.md)를 참고하세요.
>
> [NPU 컴파일러의 계층별 성능 최적화](docs/NPU_OPTIMIZATION_LAYERS.md)에서는 프런트엔드부터 런타임까지 12개 계층의 최적화 기법과 성능 지표를 정리합니다.
>
> [NPU 시뮬레이터 사양별 영향](docs/NPU_SIMULATOR_SPECS.md)에서는 연산 폭, 메모리 용량, 대역폭, 코어 수를 바꿀 때 타일 선택과 실행 사이클이 어떻게 달라지는지 비교합니다.

---

## PyTorch 그래프와 Triton 커널을 같은 NPU에서 실행하기

NPU 경로는 [TableGen으로 정의한 MLIR dialect](minitriton/npu/mlir/NPUOps.td)와 C++ 패스를 사용합니다.
먼저 [LLVM/MLIR 20 빌드 안내](docs/NPU_MLIR.md#빌드와-확인)에 따라 `npu-opt`를 준비하세요.

선택 기능인 `frontends`는 실제 PyTorch 그래프와 Triton 커널을 공통 MLIR로 변환합니다.
두 경로 모두 CPU에서 MiniTriton의 가상 NPU를 실행합니다. [예제](examples/npu_frontends.py)는
동일한 행렬곱·bias·ReLU의 최적화된 Linalg IR, NPU 어셈블리, 수치 결과를 검증합니다.

```text
torch.nn.Module → torch.export → FX → Torch-MLIR ─────┐
@triton.jit → TTIR → 포인터·마스크·축약 루프 검사 ─────┤
                                                     ▼
                                    Linalg on tensors → 연산 융합
                                                     │
                        ┌────────────────────────────┴──────────────────┐
                        ▼                                               ▼
               npu.matmul → MXU + VPU                      npu.dma_load → npu.vpu_*
               K축 DMA 링 버퍼와 누산기                    VMEM 재사용과 VLIW 스케줄
```

```bash
uv sync --locked --extra dev --extra frontends --extra pallas
make -C minitriton/npu/mlir
.venv/bin/python -m examples.npu_frontends
.venv/bin/python -m pytest tests/test_minitriton_frontends.py
```

```python
import torch
import minitriton as mt
from examples.npu_frontends import Projection, projection_kernel

x, w, bias = torch.randn(77, 85), torch.randn(85, 53), torch.randn(53)
graph = mt.compile_torch(Projection(), x, w, bias)
kernel = mt.compile_triton(projection_kernel, x, w, bias, tile=(32, 32, 16))
torch.testing.assert_close(graph(x, w, bias), kernel(x, w, bias))
print(graph.linalg)
print(graph.npuir)
print(kernel.npuasm)

# 비용 모델이 선택한 타일, 슬롯 수, 예상 사이클
tuned = mt.compile_torch(Projection(), x, w, bias, cost_model=True)
best = tuned.kernel.estimated_cost
print(best.tile, best.num_stages, best.total_cycles)  # (32, 64, 16) 2 3696

# 같은 모델을 torch.compile에서 직접 실행
model = torch.compile(Projection(), backend=mt.npu_backend, fullgraph=True, dynamic=False)
y = model(x, w, bias)
```

지원 범위는 정적 크기의 연속 FP32 CPU 텐서와 단일 출력 추론입니다.
행렬곱에 선택적으로 `[N]` 또는 `[M,N]` bias와 ReLU를 붙일 수 있습니다.
벡터는 같은 길이의 `x + y`와 `relu(x * w + b)`를 지원합니다.
프런트엔드별 입력 규약과 타일 선택은 [NPU MLIR 가이드](docs/NPU_MLIR.md)에 정리했습니다.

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

기본값은 한 코어와 경계 패딩입니다. `cost_model=True`는 정적으로 예상한 완료 시간을 비교하고,
`autotune=True`는 모든 후보를 CPU 시뮬레이터에서 실행해 고릅니다.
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
[MLIR 설정](docs/NPU_MLIR.md#l5-l8)과 [카운터 해석](docs/NPU_SIMULATOR_SPECS.md#profile)을 참고하세요.

## 기본 MiniTriton 컴파일 파이프라인 (GPU와 NPU 분기)

```text
Layer 0: Python DSL & AST     (minitriton/language.py, minitriton/compiler.py)
   ▼
Layer 1: AST -> Raw TTIR      (minitriton/frontend/ast_to_ttir.py)
   ▼
Layer 2: TTIR 최적화 패스      (minitriton/passes/ttir.py: Canonicalize -> CSE -> DCE)
   │
   ├────────────────────────── target="cuda" (GPU: SIMT/Warp) ──────────────────────────┐
   │  Layer 3: TTIR -> TTGIR  (ConvertToTTGIR -> Coalesce -> RemoveLayoutConversions)   │
   │  Layer 4: TTGIR -> LLIR  (minitriton/passes/ttgir_to_llir.py)                      │
   │  Layer 5: LLIR -> PTX    (minitriton/backend/llir_to_ptx.py)                       │
   │  Layer 6: PTX -> CUBIN   (minitriton/backend/ptx_to_cubin.py, ptxas)               │
   │  Layer 7: CUBIN -> SASS  (minitriton/backend/cubin_to_sass.py, nvdisasm)           │
   │  Layer 8: CUDA Driver    (minitriton/runtime/cuda_driver.py, libcuda.so.1)         │
   │                                                                                    │
   └────────────────────────── target="npu" (NPU: SRAM/DMA/VLIW) ───────────────────────┘
      Layer 3: TTIR -> NPU-IR (lower_to_npuir -> sram_tiling -> static_sram_alloc -> dma_double_buffer_vliw)
      Layer 4/5: VLIW -> .npuasm + Binary (`minitriton/npu/codegen.py`)
      Layer 6: NPU Simulator  (HBM + VMEM SRAM + DMA + VPU 사이클 모델, `minitriton/npu/simulator.py`)
```

---

## GPU 예제 사전 요구사항

- 프로젝트 가상환경(`.venv`, Python 3.11 + CUDA 지원 PyTorch)
- NVIDIA GPU 및 CUDA 드라이버 (`libcuda.so.1`)
- NVIDIA 바이너리 도구 (`ptxas`, `nvdisasm` 또는 `cuobjdump`)

---

## 실행 방법

### 1. Vector Add 전체 레이어 출력 및 GPU 검증

Python AST부터 TTIR, TTGIR 패스별 변화, LLIR, PTX, CUBIN 리소스 통계, SASS 디스어셈블리, 그리고 실제 GPU 연산 결과 검증까지 한 번에 실행합니다.

```bash
PYTHONPATH=. .venv/bin/python examples/vector_add.py
```

### 2. GPU vs NPU 타깃 비교 실행 (같은 커널 → TTGIR/SASS vs NPU-IR/VLIW)

동일한 `@mt.jit` 커널이 `TTIR` 이후 어떻게 **GPU(Warp/Coalesce/SASS)**와 **NPU(SRAM 타일링/정적 VMEM 할당/DMA 더블버퍼링 VLIW)**로 갈라지는지 한 번에 비교 실행합니다.

```bash
PYTHONPATH=. .venv/bin/python examples/vector_add_gpu_vs_npu.py
```

### 3. MLIR 기본 최적화 + 커널 융합 + VMEM 재사용 데모

Constant Folding, Strength Reduction(`* 1024 → << 10`), Scalar Pointer Hoisting, FMA 패턴 융합(`FFMA`/`VPU.VFMA`), Producer-Consumer 커널 융합(`affine + relu`), NPU VMEM 수명 기반 버퍼 재사용의 전후 변화를 확인합니다.

```bash
PYTHONPATH=. .venv/bin/python examples/mlir_optimizations_demo.py
```

### 4. 2D MatMul 하드웨어 최적화 비교 (타일링 + XOR 스위즐링 + 멀티버퍼링 + DMA 파이프라이닝)

`S=1 (단일 버퍼, 비스위즐)` → `S=1 (XOR 스위즐)` → `S=2 (더블버퍼)` → `S=3 (트리플버퍼)` 4단계 최적화를 **실제 RTX 2080 SUPER GPU**와 **NPU MXU 시뮬레이터** 양쪽에서 비교 실행합니다.

```bash
PYTHONPATH=. .venv/bin/python examples/matmul_tiling_swizzle_pipeline.py
```

### 5. 테스트 실행 (LLVM FileCheck + GPU + NPU)

GPU 백엔드, NPU 백엔드, MLIR 최적화, 2D MatMul(타일링/스위즐/멀티버퍼/파이프라이닝) 테스트를 모두 실행합니다.

```bash
.venv/bin/pytest tests/test_minitriton_vector_add.py tests/test_minitriton_npu.py tests/test_minitriton_mlir_opts.py tests/test_minitriton_matmul_opts.py
```

### 6. Pallas로 NPU 최적화 재현하기

[Pallas 커널](examples/pallas_npu.py)은 MiniTriton 패스를 호출하지 않고 같은 연산과 스케줄을 직접 표현합니다.
기존 패스에서 MLIR이 제공하는 변환과 NPU별로 구현할 기능은 [NPU용 MLIR 최적화의 구현 범위](docs/NPU_MLIR.md)에 정리했습니다.
CPU에서도 [TPU 해석 모드](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html)로 DMA와 세마포어 동작을 확인할 수 있습니다.
아래 비교에는 CUDA 드라이버가 필요 없습니다.

```bash
uv sync --locked --extra dev --extra pallas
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

## Python 코드에서 직접 사용하기

```python
import torch
import minitriton as mt
import minitriton.language as tl


@mt.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(output_ptr + offsets, x + y, mask=mask)


n = 98432
x = torch.rand(n, device="cuda", dtype=torch.float32)
y = torch.rand(n, device="cuda", dtype=torch.float32)
out = torch.empty_like(x)

grid = ((n + 1023) // 1024,)
compiled = add_kernel[grid](x, y, out, n, BLOCK_SIZE=1024, num_warps=4, arch="sm_75")

# 각 레이어 중간 산출물 확인
print(compiled.raw_ttir)   # Layer 1: Raw TTIR
print(compiled.ttir)       # Layer 2: Optimized TTIR
print(compiled.ttgir)      # Layer 3: TTGIR (#ttg.blocked 레이아웃 적용)
print(compiled.llir)       # Layer 4: Thread-level LLVM/NVVM IR
print(compiled.ptx)        # Layer 5: NVPTX
print(compiled.sass)       # Layer 7: Disassembled SASS

# TTGIR 패스별 변화 추적 (ConvertToTTGIR -> Coalesce -> RemoveLayoutConversions)
for snap in compiled.ttgir_pass_trace:
    print(f"=== {snap.pass_name} ===")
    print(snap.ir_text)
```

> GPU를 실행하지 않고 컴파일 산출물만 확인하려면 `add_kernel.compile(x, y, out, n, BLOCK_SIZE=1024, num_warps=4, arch="sm_75")`를 호출하면 됩니다.

### NPU 타깃 실행 및 하드웨어 설정 변경

동일한 커널에 `target="npu"`만 넘기면 GPU 대신 NPU 파이프라인으로 컴파일·시뮬레이션됩니다. (NumPy 배열만으로도 실행 가능)

```python
import numpy as np
from minitriton import NPUTargetConfig

x_np = np.random.randn(4096).astype(np.float32)
y_np = np.random.randn(4096).astype(np.float32)
out_np = np.empty_like(x_np)

cfg = NPUTargetConfig(vmem_size_bytes=32 * 1024, tile_elems=256, vpu_width=128)
npu_compiled = add_kernel[(4,)](x_np, y_np, out_np, 4096, BLOCK_SIZE=1024, target="npu", npu_config=cfg)

print(npu_compiled.npuasm)          # 정적 VMEM 주소 + VLIW 번들 어셈블리
print(npu_compiled.last_sim_stats)  # VLIW 사이클 vs 비파이프라인 사이클 통계
```

### GPU 아키텍처 변경

기본 타깃은 `arch="sm_75"`입니다. 다른 GPU에서 실행할 때는 커널 호출 시 `arch` 인자를 지정하세요.

```python
add_kernel[grid](x, y, out, n, BLOCK_SIZE=1024, num_warps=4, arch="sm_89")
```

---

## 디렉터리 구조

```text
minitriton/
├── language.py                 # Layer 0: DSL (@jit 커널 내부 심볼)
├── compiler.py                 # @jit 데코레이터 및 전체 파이프라인 오케스트레이터
├── ir/
│   ├── linalg.py               # 공통 MLIR 패턴과 원소별 연산 융합
│   ├── types.py                # ScalarType, PointerType, TensorType, BlockedLayout
│   ├── ops.py                  # Multi-dialect SSA IR (TTIR / TTGIR) & MLIR 프린터
│   └── llir.py                 # Thread-level LLVM/NVVM IR
├── frontend/
│   ├── pytorch.py              # torch.export → Torch-MLIR → Linalg
│   ├── triton.py               # upstream TTIR → Linalg
│   └── ast_to_ttir.py          # Layer 1: Python AST -> Raw TTIR
├── conversion/
│   ├── linalg_to_npu.py        # 공통 최적화, MXU 타일과 버퍼 수 결정
│   └── vector_to_npu.py        # 벡터 패턴을 VPU 커널로 변환
├── passes/
│   ├── pass_manager.py         # MLIR 스타일 Pass / PassManager (패스별 스냅샷 기록)
│   ├── ttir.py                 # Layer 2: Canonicalize/StrengthReduce, HoistScalarAddPtr, FMAFusion, Commutative CSE, DCE
│   ├── fusion.py               # Producer-Consumer 커널 융합 (중간 HBM 제거)
│   ├── ttgir.py                # Layer 3: ConvertToTTGIR, Coalesce, RemoveLayoutConversions
│   └── ttgir_to_llir.py        # Layer 4: TTGIR -> LLIR 로워링
├── testing/
│   └── filecheck.py            # MLIR FileCheck IR 단위 테스트 러너
├── backend/
│   ├── llir_to_ptx.py          # Layer 5 (GPU): LLIR -> NVPTX
│   ├── ptx_to_cubin.py         # Layer 6 (GPU): PTX -> CUBIN (ptxas)
│   └── cubin_to_sass.py        # Layer 7 (GPU): CUBIN -> SASS (nvdisasm / cuobjdump)
├── npu/
│   ├── frontends.py            # compile_torch, compile_triton, npu_backend
│   ├── mlir/                   # 네이티브 NPU dialect, 비용 모델과 컴파일 패스
│   ├── matmul_npu.py           # 행렬곱 컴파일과 실행 기반 후보 선택
│   ├── matmul_simulator.py     # 행렬곱, 부분합 병합, VPU 후처리와 저장
│   ├── events.py               # 자원별 실행 구간과 완료 시각
│   ├── sram.py                 # 뱅크별 동시 접근 및 포트 비용
│   ├── fabric.py               # 공유 HBM과 XY 메시의 요청 처리
│   ├── profile.py              # 자원 점유·중첩 집계와 HTML 보고서
│   ├── ir.py                   # NPU-IR (VMEMSlot, NPUOp, VLIWBundle, NPUTargetConfig)
│   ├── passes.py               # Layer 3 (NPU): lower_to_npuir, sram_tiling, static_sram_alloc, dma_double_buffer_vliw
│   ├── codegen.py              # Layer 4/5 (NPU): VLIW -> .npuasm & 실행 바이너리
│   ├── simulator.py            # Layer 6 (NPU): HBM + VMEM SRAM + DMA + VPU 시뮬레이터
│   └── compiler.py             # NPU 백엔드 오케스트레이터 (`CompiledNPUKernel`)
└── runtime/
    └── cuda_driver.py          # Layer 8 (GPU): CUDA Driver API (libcuda.so.1)

examples/
├── npu_frontends.py                  # PyTorch와 Triton의 공통 NPU 경로
├── npu_profile.py                    # 행렬곱과 벡터 연산의 타임라인 및 성능 카운터
├── vector_add.py                     # GPU 전체 레이어 출력 + 실행 스크립트
├── vector_add_gpu_vs_npu.py          # 동일 커널의 GPU vs NPU 분기 비교 스크립트
├── mlir_optimizations_demo.py        # MLIR 최적화(FMA/호이스팅/커널 융합/VMEM 재사용) 데모
└── matmul_tiling_swizzle_pipeline.py # 2D MatMul: 타일링+스위즐링+멀티버퍼링+DMA 파이프라이닝 비교

tests/
├── test_minitriton_frontends.py
├── test_minitriton_vector_add.py
├── test_minitriton_npu.py
├── test_minitriton_mlir_opts.py
└── test_minitriton_matmul_opts.py
```
