# MiniTriton & AI 컴파일러 학습 가이드

이 문서는 `minitriton` 코드베이스를 직접 실행하고 수정하면서 **프론트엔드(AST) → MLIR 최적화 → GPU(SIMT/SASS) 및 NPU(SRAM/DMA/VLIW) 백엔드**까지 AI 컴파일러의 전체 원리를 체계적으로 이해하기 위한 학습 자료입니다.

---

## 1장. 프론트엔드: 파서(Parser), AST, 그리고 TTIR

### 1.1 소스 코드가 IR이 되는 흐름

```text
Python 소스 코드 (문자열)
   │  1. Lexer (토큰화)
   │  2. Parser (구문 분석)
   ▼
AST (Abstract Syntax Tree, 추상 구문 트리)
   │  3. AST Visitor (의미 해석 · constexpr 폴딩 · SSA 생성)
   ▼
Raw TTIR (`tt.*`, `arith.*` 멀티-다이얼렉트 SSA IR)
```

- **CST (구체 구문 트리 / Parse Tree)**: 괄호, 세미콜론 등 원본 문법 기호를 모두 보존 (포매터/리팩토링 용도)
- **AST (추상 구문 트리)**: 연산 우선순위와 논리 구조만 남긴 트리 (컴파일러 분석·IR 생성 용도)
- **SSA (Static Single Assignment)**: 모든 변수가 딱 한 번만 정의(`%0 = ...`, `%1 = ...`)되는 표현으로, 최적화 패스(CSE, DCE, 패턴 매칭)를 매우 단순하게 만듭니다.

### 1.2 `minitriton`에서 확인하기
- DSL 심볼 정의: `minitriton/language.py` (`@mt.jit`, `tl.constexpr`, `program_id`, `arange`, `load`, `store`, `maximum`)
- Python AST → Raw TTIR 변환기: `minitriton/frontend/ast_to_ttir.py` (`ASTToTTIRVisitor`)
  - `BLOCK_SIZE: tl.constexpr`는 컴파일 타임 상수로 치환되어 `tt.make_range {start = 0, end = 1024}` 같은 정적 Shape를 만듭니다.
  - 런타임 인자(`x_ptr`, `n_elements`)의 16-byte 정렬/배수 여부는 `tt.divisibility` 속성으로 기록되어 후속 벡터화 패스에 전달됩니다.

---

## 2장. MLIR 멀티-다이얼렉트와 핵심 최적화 패스

### 2.1 왜 AI 컴파일러 성능의 80~90%가 MLIR 단계에서 결정되는가?

LLVM IR까지 내려가면 이미 1차원 포인터와 스칼라 연산으로 풀려버립니다. 반면 **MLIR 단계**에는 아직 다음 정보가 그대로 살아 있습니다.
- 텐서 Shape와 2D/4D 타일 구조
- 연산 간 Producer-Consumer 그래프 관계
- 메모리 계층 (HBM ↔ 온칩 SRAM/Shared Memory)
- 비동기 파이프라이닝 구조

따라서 2배~10배의 성능 차이를 만드는 최적화(융합·타일링·메모리 배치·더블버퍼링)는 모두 MLIR 단계에서 수행되고, 하단 LLVM/어셈블러는 마지막 10~20%(레지스터 할당·명령어 스케줄링)를 마감합니다.

### 2.2 `minitriton`에 구현된 핵심 MLIR 최적화 패스 6종

| 패스 | 변환 전 → 후 | 효과 | 코드 위치 |
| :--- | :--- | :--- | :--- |
| **Constant Folding & Strength Reduction** | `pid * 1024` → `arith.shli %pid, 10`<br>`x * 1.0 + 0.0` → `x`<br>`x * 2.0` → `x + x` | 곱셈·불필요 연산 제거 | `minitriton/passes/ttir.py` (`CanonicalizePass`) |
| **Scalar Pointer Hoisting** | `addptr(splat(ptr), splat(base) + range)`<br>→ `addptr(splat(addptr(ptr, base)), range)` | 벡터 단위 포인터 덧셈을 스칼라 1회로 끌어올림 | `minitriton/passes/ttir.py` (`HoistScalarAddPtrPass`) |
| **FMA Pattern Rewrite** | `t = mulf(a, b); addf(t, c)`<br>→ `arith.fma(a, b, c)` | GPU `FFMA` / NPU `VPU.VFMA` 1명령으로 융합 | `minitriton/passes/ttir.py` (`FMAFusionPass`) |
| **Commutative CSE** | `addf(x, y)` + `addf(y, x)` → 단일 `addf` | 교환법칙 포함 중복 연산 제거 | `minitriton/passes/ttir.py` (`CSEPass`) |
| **DCE** | 사용되지 않는 순수 연산 제거 | 레지스터·명령어 절감 | `minitriton/passes/ttir.py` (`DCEPass`) |
| **Producer-Consumer Kernel Fusion** | `affine(store tmp)` + `relu(load tmp)`<br>→ 단일 커널 `fused_affine_relu` | **중간 HBM 왕복 완전 제거 (-33.3% 트래픽)** | `minitriton/passes/fusion.py` (`fuse_ttir_kernels`) |

### 2.3 MLIR `FileCheck` IR 단위 테스트

실제 Triton/Mosaic/MLIR 개발자들은 패스를 만들 때 매번 GPU/TPU를 돌리지 않고 **`FileCheck`**로 IR 변환 자체를 0.01초 만에 검증합니다.

```mlir
// CHECK-LABEL: tt.func public @affine_kernel
// CHECK: [[PID:%.*]] = tt.get_program_id x : i32
// CHECK: [[BASE:%.*]] = arith.shli [[PID]], {{.*}} : i32
// CHECK-NOT: arith.mulf
// CHECK-NOT: arith.addf
// CHECK: arith.fma [[X]], [[W]], [[B]] : tensor<1024xf32>
```

- **`CHECK:`**: 의도한 최적화가 실제로 적용되었는가?
- **`CHECK-NOT:`**: 제거되어야 할 연산(`mulf`, `ttg.convert_layout`, `tmp_ptr`)이 정말 사라졌는가?
  - *(수치 실행 테스트는 최적화가 실패해도 숫자가 똑같이 맞기 때문에, 성능 회귀 방지에 `FileCheck`가 필수입니다.)*
- 구현 위치: `minitriton/testing/filecheck.py`, `tests/test_minitriton_mlir_opts.py`

---

## 3장. GPU 백엔드 (SIMT / Warp 모델): TTIR → TTGIR → LLIR → PTX → CUBIN → SASS

### 3.1 TTIR → TTGIR은 "전면 교체"가 아니라 "레이아웃 부착 + 점진적 재작성"

MLIR의 멀티-다이얼렉트 특성 덕분에 `make_ttgir`에서는 `tt.load`, `arith.addf` 같은 연산을 그대로 둔 채 **텐서 타입에 GPU 레이아웃(`#ttg.blocked`)을 입히고** 필요한 곳에만 `ttg.*` 연산을 끼워 넣습니다.

1. **`ConvertToTTGIRPass`**: 모든 텐서에 기본 `#ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>` 부착
2. **`CoalescePass`**: 포인터·`n_elements`의 `tt.divisibility`를 분석해 128-bit 병합 접근(`sizePerThread = [4]`) 선택 후 경계에 `ttg.convert_layout` 삽입 *(홀수 크기 `n=1003`에서는 `[1]`로 안전 폴백)*
3. **`RemoveLayoutConversionsPass`**: 병합 레이아웃을 elementwise 연산으로 전파해 불필요한 `ttg.convert_layout` 제거

- 코드 위치: `minitriton/passes/ttgir.py`

### 3.2 TTGIR → LLIR → PTX → CUBIN → SASS

- **LLIR (`minitriton/passes/ttgir_to_llir.py`)**: 블록 텐서를 스레드 단위(`ctaid.x`, `tid.x`, `<4 x float>`)로 완전히 낮춤
- **PTX (`minitriton/backend/llir_to_ptx.py`)**: 가상 GPU 어셈블리 (`ld.global.v4.f32`, `fma.rn.f32`, `st.global.v4.f32`)
- **CUBIN (`minitriton/backend/ptx_to_cubin.py`)**: NVIDIA `ptxas`가 PTX → 실제 GPU용 128-bit 기계어 ELF 조립
- **SASS (`minitriton/backend/cubin_to_sass.py`)**: `nvdisasm`으로 역어셈블 (`LDG.E.128.SYS`, `FFMA`, `FMNMX`, `STG.E.128.SYS`)

### 3.3 GPU 하드웨어 핵심 포인트
- **Tensor Core 내부 구조**: 전형적인 Systolic Array가 아니라, **FEDP(병렬 곱셈 + 지수 정렬 + 다입력 Adder Tree + 단일 정규화)** 유닛을 2D 배열로 배치하고 A·B를 행·열 브로드캐스트로 공급하는 구조입니다.
  - FP16 / TF32 / BF16 / FP8 / INT8은 핵심 정수 곱셈기 어레이를 공유·분할해 재사용합니다. *(TF32가 10-bit 가수인 이유가 FP16의 `11×11` 곱셈기를 그대로 쓰기 위함입니다.)*
- **SASS 128-bit와 Control Code**: SASS 1명령에는 연산 본체(Opcode·레지스터·Predicate)뿐 아니라 `ptxas`가 컴파일 타임에 계산한 **스케줄링 제어 비트(`Stall Count`, `Yield`, `Barrier B0~B5`)**가 함께 인코딩됩니다.

---

## 4장. NPU / TPU 백엔드 (SRAM / DMA / Systolic Array / VLIW 모델)

### 4.1 GPU vs TPU / NPU 아키텍처 비교

칩 면적(Die Area)과 전력(TDP)이 유한하기 때문에, TPU/NPU는 GPU의 **하드웨어 워프 스케줄러와 캐시 관리 회로를 덜어낸 자리에 초대형 행렬 연산기(MXU)와 순수 온칩 SRAM(스크래치패드)을 채워 넣은 설계**입니다.

| 구분 | **GPU (NVIDIA / AMD)** | **TPU / NPU** |
| :--- | :--- | :--- |
| **실행 모델** | **SIMT** (Warp 32/64 스레드 협력) | **Wide SIMD (VPU) + 거대 Systolic Array (MXU) + VLIW** |
| **연산기 배치** | 수백 개의 작은 Tensor Core (예: H100 528개) | 2~8개의 초대형 MXU (예: TPU v6e `256×256` 2개) |
| **온칩 메모리** | L1/L2 **캐시** + SM별 **Shared Memory** | **TensorCore별 VMEM / Unified Buffer** (순수 SRAM 스크래치패드) |
| **지연 은닉** | 하드웨어 워프 스위칭 + 캐시 | 컴파일러 **정적 VLIW 스케줄링 + 비동기 DMA Double Buffering** |
| **컴파일러 분기점** | `TTIR` → **`TTGIR` (`#ttg.blocked`)** → `LLIR` | `TTIR` → *(TTGIR 생략!)* **`NPU-IR` (SRAM·DMA·VLIW)** |

> **스크래치패드 vs 캐시**: 물리적 소자는 둘 다 똑같은 **온칩 SRAM**입니다. 하드웨어 Tag 회로가 자동 관리하면 **캐시**, 소프트웨어(컴파일러)가 직접 주소를 지정하면 **스크래치패드**(GPU Shared Memory, TPU VMEM, NPU Unified Buffer)입니다.

### 4.2 `minitriton/npu/`의 4단계 컴파일 패스

`@mt.jit`의 벡터 경로는 `minitriton/npu/passes.py`에서 TTIR을 가져오고 [네이티브 MLIR 패스](../minitriton/npu/mlir/NPU.cpp)로 최적화합니다. [빌드와 Linalg 경로](NPU_MLIR.md)를 함께 참고하세요.

1. **`ttir.lower_to_npuir`**: 블록 연산을 명시적 `npu.dma_load` / `npu.vpu_*` / `npu.dma_store`로 변환
2. **`npu.sram_tiling`**: `BLOCK_SIZE(1024)`를 VMEM에 맞는 서브타일(`256 × 4`)로 분할
3. **`npu.static_sram_alloc` (Liveness Buffer Reuse 포함)**:
   - DMA 입출력 버퍼에는 Ping-Pong 2-슬롯의 정적 64B 정렬 주소(`0x0000`, `0x0400`, ...) 할당
   - 중간 VPU 버퍼는 수명 분석을 통해 출력 슬롯에 **in-place 재사용** (VMEM 절감)
   - 용량 초과 시 컴파일 타임 `MemoryError` 발생
4. **`npu.dma_double_buffer_vliw` + 정적 해저드 검증 (`verify_vliw_hazards`)**:
   - 3단계 소프트웨어 파이프라이닝으로 VLIW 번들 구성:
     ```text
     Steady Bundle k:  [ DMA_LD(tile k -> slot A)  ||  VPU(tile k-1 on slot B)  ||  DMA_ST(tile k-2 from slot A) ] ; SYNC.BARRIER
     ```
   - `verify_vliw_hazards`가 같은 번들 내 유닛 간 물리 VMEM 바이트 범위가 절대 겹치지 않음을 정적 검증

### 4.3 실무 NPU의 표준 컴파일러 전략
- **MLIR + RISC-V/LLVM 혼합 구조**:
  - **MLIR 층**: 그래프 융합, 타일링, SRAM 할당, DMA 더블버퍼링 전담
  - **하단 코드젠**: 복잡한 4D DMA·행렬 설정은 32-bit 스칼라 명령어 대신 **MLIR에서 곧바로 하드웨어 Descriptor(커맨드 큐) 바이너리**로 내리고, 제어 흐름(루프·분기·MoE 라우팅)만 **순정 RISC-V + LLVM**으로 컴파일해 개발·유지보수 비용을 최소화합니다.
- **VLIW 검증 원칙**: CPU 실행은 하드웨어 OoO·캐시가 지연을 가려버리므로 **기능 정확도만 검증 가능**합니다. VLIW 파이프라인 품질(해저드·포트 충돌·지연 은닉률)은 반드시 **정적 Verifier + 사이클 시뮬레이터(또는 실물 NPU 프로파일러)**로 검증해야 합니다.

---

## 5장. 오픈소스 생태계 지도

| 프로젝트 | 역할 | 기계어 생성까지 오픈? | 학습 포인트 |
| :--- | :--- | :---: | :--- |
| **[triton-lang/triton](https://github.com/triton-lang/triton)** | GPU 커널 컴파일러 (NVIDIA/AMD) | PTX까지 오픈 (`ptxas` 비공개) | `TTIR → TTGIR → LLIR` 패스 정석, 로컬 `sm_75` 실물 실행 가능 |
| **[microsoft/triton-shared](https://github.com/microsoft/triton-shared)** | Triton → 표준 MLIR(`linalg`/`memref`) | 중간층 전용 | Triton을 GPU 외 NPU/CPU로 빼내는 표준 관문 |
| **[Xilinx/mlir-aie](https://github.com/Xilinx/mlir-aie) + peano** | AMD XDNA NPU 컴파일러 + LLVM VLIW | **✅ 끝까지 오픈** | SRAM·DMA·2D 타일 + 실제 LLVM VLIW 백엔드 교과서 |
| **[tenstorrent/tt-mlir](https://github.com/tenstorrent/tt-mlir)** | Tenstorrent NPU 풀스택 MLIR | **✅ 끝까지 오픈** | 상용 다중 코어 NPU의 다계층 Dialect(`TTIR→TTNN→TTMetal`) |
| **[jax-ml/jax](https://github.com/jax-ml/jax) (Pallas / Mosaic)** | Google TPU & GPU 커널 스택 | MLIR 패스 오픈 (`libtpu` 비공개) | `jaxlib/mosaic/dialect/tpu` vs `gpu` 비교 학습, Colab TPU 실습 |
| **[IREE](https://github.com/iree-org/iree)** | End-to-End MLIR 컴파일러 + HAL 런타임 | 타깃별 오픈 | 그래프 분할(`Flow`)·전역 메모리(`Stream`)·런타임(`HAL`) 통합 구조 |
| **[ucb-bar/gemmini](https://github.com/ucb-bar/gemmini)** | 교육용 Systolic Array + SW 스택 | **✅ RTL까지 오픈** | 소규모 Systolic Array + 스크래치패드 + 사이클 시뮬레이터 |

---

## 6장. `minitriton` 실습 가이드 & 추천 과제

### 6.1 기본 실행 순서

```bash
# 1. GPU 단일 커널: AST -> TTIR -> TTGIR -> LLIR -> PTX -> CUBIN -> SASS -> GPU 실행
PYTHONPATH=. .venv/bin/python examples/vector_add.py

# 2. 같은 커널이 TTIR 이후 GPU(SIMT) vs NPU(SRAM/DMA/VLIW)로 갈라지는 과정 비교
PYTHONPATH=. .venv/bin/python examples/vector_add_gpu_vs_npu.py

# 3. MLIR 핵심 최적화(FMA/호이스팅/커널 융합/VMEM 재사용) 전후 비교
PYTHONPATH=. .venv/bin/python examples/mlir_optimizations_demo.py

# 4. 2D MatMul: 타일링 + XOR 스위즐링 + 멀티버퍼링(S=1/2/3) + DMA 파이프라이닝 비교 (GPU & NPU)
PYTHONPATH=. .venv/bin/python examples/matmul_tiling_swizzle_pipeline.py

# 5. 전체 테스트 (실제 LLVM FileCheck + RTX 2080 SUPER GPU + NPU 시뮬레이터)
.venv/bin/pytest tests/test_minitriton_vector_add.py tests/test_minitriton_npu.py tests/test_minitriton_mlir_opts.py tests/test_minitriton_matmul_opts.py
```

### 6.2 직접 코드를 건드려 보며 체감하는 실습 과제 5가지

1. **Coalescing 폴백 확인**: `examples/vector_add.py`에서 `size = 98432`를 `98433`(홀수)으로 바꿔 실행해 보세요.
   - TTGIR의 `sizePerThread`가 `[4]` → `[1]`로, SASS가 `LDG.E.128` → `LDG.E`로 바뀌는 과정을 직접 확인할 수 있습니다.
2. **FMA 융합 끄고 켜기**: `minitriton/passes/ttir.py`의 `run_ttir_pipeline(..., enable_fma_fusion=False)`로 바꿔 SASS에서 `FFMA`가 `FMUL + FADD` 2명령으로 풀리는지 비교해 보세요.
3. **NPU VMEM 오버플로 & 타일링 실험**: `NPUTargetConfig(vmem_size_bytes=4096, tile_elems=256)`으로 줄여 정적 메모리 오버플로가 나는 것을 확인한 뒤, `tile_elems=128`로 낮춰 통과시켜 보세요.
4. **NPU VMEM 버퍼 재사용 끄기**: `reuse_intermediate_buffers=False` vs `True`로 `.npuasm`의 `.vmem` 오프셋 맵이 어떻게 달라지는지 비교해 보세요.
5. **다음 확장 구현 도전**:
   - **제어 흐름 (`scf.for`)**: Python `for` 루프 지원 + 루프 불변 코드 이동(LICM)
   - **Reduction (`tl.sum`)**: GPU Warp Shuffle(`shfl.sync.bfly`) vs NPU VPU Reduction
   - **2D MatMul (`tl.dot`)**: GPU Shared Memory + `mma.sync` vs NPU VMEM + `npu.mxu_matmul`
