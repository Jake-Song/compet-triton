# NPU용 MLIR dialect와 실행 경로

MiniTriton의 NPU 백엔드는 [TableGen 연산 정의](../minitriton/npu/mlir/NPUOps.td)와
[C++ 검증기](../minitriton/npu/mlir/NPUOps.cpp), [MLIR 패스](../minitriton/npu/mlir/NPU.cpp)를 사용한다.
`npu-opt`가 upstream MLIR에 `npu` dialect를 등록하고, 패스마다 MLIR 검증기를 실행한다.

## 빌드와 확인

Linux에서 C++17 컴파일러, Make, LLVM/MLIR 20 개발 헤더와 공유 라이브러리, `mlir-tblgen`이 필요하다.
아래 명령은 저장소 루트에서 실행한다. Ubuntu에서 `libllvm20`과 빌드 도구가 설치되어 있으면
개발 패키지를 프로젝트 안에만 풀어서 사용할 수 있다.

```bash
mkdir -p build/mlir-20
(
  cd build/mlir-20
  apt-get download libmlir-20 libmlir-20-dev llvm-20-dev mlir-20-tools
  for pkg in ./*.deb; do dpkg-deb --extract "$pkg" .; done
)
make -C minitriton/npu/mlir
```

이미 개발 도구가 설치되어 있으면 `make -C minitriton/npu/mlir MLIR_PREFIX=/usr/lib/llvm-20`만 실행한다.
빌드 결과는 `build/npu/npu-opt`에 생긴다. Python에서 다른 빌드를 사용하려면
`MINITRITON_NPU_OPT`에 실행 파일의 절대 경로를 지정한다. Python 패키지 설치만으로는 네이티브
실행 파일이 생성되지 않는다. C++ 또는 TableGen 소스 변경 후 Make를 다시 실행한다.

```bash
uv sync --locked --extra dev --extra frontends
.venv/bin/python -m examples.npu_frontends
.venv/bin/python -m pytest tests/test_npu_dialect.py tests/test_minitriton_frontends.py
```

다음 명령은 PyTorch와 Triton 프런트엔드를 설치하지 않은 기본 Python 환경에서도 사용할 수 있다.
첫 번째 명령이 최종 IR을 저장하고 두 번째 명령이 그 파일을 다시 파싱하고 검증한다.

```bash
.venv/bin/python -c 'import minitriton as mt; print(mt.compile_npu_matmul(77, 53, 85, num_stages=3).npuir)' > build/kernel.mlir
build/npu/npu-opt < build/kernel.mlir
```

## 계층별 동작

```text
torch.export → Torch-MLIR ────┐
@triton.jit → TTIR 패턴 검사 ─┴→ Linalg → 구조 검사 → linalg.to_npu
                                                      ├→ npu.matmul → 타일·레이아웃·VMEM·DMA → MXU + VPU
                                                      └→ npu.dma_load / npu.vpu_* / npu.dma_store
                                                              ↑              ↓
@mt.jit → MiniTriton TTIR → ttir.lower_to_npuir ───────────────┘       타일·VMEM·VLIW → VPU
```

| 단계 | MLIR에서 하는 일 |
|---|---|
| `linalg.to_npu` | 정적 FP32 패턴의 연산과 피연산자를 검사하고, 행렬곱과 후처리를 `npu.matmul`에 담거나 벡터 연산을 DMA와 VPU의 SSA 연산으로 변환한다. |
| `npu.tile` | 행렬곱의 BM, BN, BK, 슬롯 수를 확정한다. 비용 모델을 켜면 스위즐도 함께 선택한다. 입력 링과 누산기, bias가 사용할 공간을 검사한다. |
| `npu.layout` | A와 B의 XOR 주소 변환 폭을 정한다. 타일 너비에 맞지 않는 설정을 거부한다. |
| `npu.allocate` | `npu.vmem_alloc`으로 A와 B의 링과 C 누산기를 배치한다. 각 결과는 `memref<슬롯x행x열xf32>` 타입이다. |
| `npu.pipeline` | K축을 펼쳐 `npu.dma_load_2d → npu.wait → npu.mxu_matmul`로 연결한다. 선택한 후처리를 거쳐 `npu.dma_store_2d`로 저장한다. |
| `npu.sram_tiling` | 벡터 SSA 연산을 하위 타일별로 복제하고 피연산자와 결과 타입을 갱신한다. |
| `npu.static_sram_alloc` | 벡터 버퍼를 64바이트 경계에 배치하고 단일 소비자로 이어지는 연산의 출력 슬롯을 재사용한다. |
| `npu.dma_double_buffer_vliw` | 타일별 DMA 로드, VPU 연산, DMA 저장에 실행 단계를 부여하고 단계 순으로 정렬한다. |

행렬곱은 출력 타일 하나의 프로그램을 생성한다. 각 입력 DMA는 완료를 식별하는 `!npu.token` 타입의 SSA 값을 반환하고
`npu.wait`가 반환한 두 타일이 MXU의 입력이 된다. `npu.dma_store_2d` 검증기는 입력을 소비하기 전에
같은 슬롯을 덮어쓰거나 K축 누산을 빠뜨린 프로그램을 거부한다. 경계 패딩, 출력 타일 반복,
실제 FP32 연산과 사이클 계산은 시뮬레이터가 담당한다. K축 타일 수에 비례해 IR 크기가 커진다.

`mt.compile_npu_matmul`은 직접 `npu.matmul`에서 시작한다. `@mt.jit`의 Python AST와 자체 TTIR,
GPU용 `mt.run_matmul_mlir_pipeline`의 교육용 IR은 기존 구현을 유지한다.
네이티브 컴파일러가 없으면 NPU 컴파일은 빌드 방법을 안내하는 오류를 반환한다.

## 예시로 보는 3단계 버퍼링

FP32, BM=32, BN=32, BK=16이면 A와 B 타일은 각각 2,048바이트이고 C 누산기는 4,096바이트다.
세 슬롯을 쓰면 `3 × (2,048 + 2,048) + 4,096 = 16,384`바이트가 필요하다.
이 모델에서 VMEM이 10 KiB라면 한 슬롯만 들어간다. 슬롯 수를 자동으로 선택할 때는 용량에 맞게 줄인다.
고정한 타일과 명시한 단계 수를 수용할 수 없으면 컴파일 시점에 오류를 낸다.

K=160이면 10개 타일을 처리한다. 아래 슬롯 번호는 A와 B에 각각 적용된다.

| 단계 | 새로 발행할 DMA | 완료를 기다리고 계산할 타일 |
|---|---|---|
| 준비 | 0 → 슬롯 0, 1 → 슬롯 1 | 없음 |
| t=0 | 2 → 슬롯 2 | 0, 슬롯 0 |
| t=1 | 3 → 슬롯 0 | 1, 슬롯 1 |
| t=2 | 4 → 슬롯 1 | 2, 슬롯 2 |
| t=8, 9 | 없음 | 8, 9 순으로 계산한 뒤 C 저장 |

슬롯 0을 타일 3에 할당하려면 타일 0을 읽는 연산이 끝나야 한다. MXU 읽기도 비동기라면
입력 DMA의 완료 외에 MXU의 소비 완료도 추적해야 한다. 이 조건을 MLIR에서 검사할 수 있게
메모리 효과와 완료 토큰을 모델링하는 일이 타깃별 구현에 해당한다.

[Pallas 예제](../examples/pallas_npu.py)의 `_pipeline`은 이미 정한 스케줄을 직접 실행한다.
타일 크기나 버퍼 수를 자동으로 탐색하지 않는다.

## 실제 구현된 공통 프런트엔드

[실행 예제](../examples/npu_frontends.py)에서 `graph.pass_trace`와 `kernel.pass_trace`를 순회하면
각 단계의 `pass_name`과 `ir_text`를 확인할 수 있다. `program.linalg`는 최적화한 공통 IR이고
`program.npuir`은 검증된 최종 MLIR, `program.npuasm`은 시뮬레이터용 어셈블리다.

### MLIR과 시뮬레이터의 경계

- [PyTorch 경로](../minitriton/frontend/pytorch.py)는 모듈을 `torch.export`로 캡처하거나
  `ExportedProgram`을 받는다. IREE에 포함된 FX importer와 Torch-MLIR의 두 파이프라인을 통해
  Torch dialect에서 Linalg로 내린다. `mt.npu_backend`도 이 경로를 사용한다.
- [Triton 경로](../minitriton/frontend/triton.py)는 Triton 3.5.1의 ASTSource로 실제 TTIR을 생성한다.
  프런트엔드 옵션을 얻을 때만 SM80을 사용한다. CUDA 실행이나 GPU 성능 측정은 없다.
  인라이닝, 정규화, CSE 이후의 TTIR 텍스트를 읽고 지원하는 패턴의 접근 범위와 SSA 의존성을 확인한다.
  이 구현은 Triton의 내부 바인딩과 출력 형식에 의존한다.
- [공통 패스](../minitriton/ir/linalg.py)는 MLIR verifier와 `canonicalize`, `cse`,
  `linalg-fuse-elementwise-ops`를 실행한다. [변환 단계](../minitriton/conversion/linalg_to_npu.py)에서
  인덱스 맵, 타입, 연산 본문과 SSA 연결이 지원 패턴과 구조적으로 같은지 확인한다.
  지원 범위를 벗어난 그래프를 만나면 컴파일 오류를 반환한다.
- [프로세스 경계](../minitriton/npu/mlir/__init__.py)에서 검증된 Linalg 모듈에 패턴과 타깃 설정을 붙여
  MLIR 텍스트로 전달한다. IREE, Triton, upstream MLIR이 각자 사용하는 LLVM 라이브러리를 분리한다.
  `npu-opt --compile`은 이 구조 검사를 거친 내부 입력용이다. 일반 파일 검증에는 옵션 없이 실행한다.
- 최종 연산 및 SSA 연결을 구조화된 데이터로 내보낸다. [행렬곱](../minitriton/npu/mlir/matrix.py)은
  이 순서로 DMA와 MXU를 실행하고, [벡터](../minitriton/npu/mlir/vector.py)는 VLIW 번들과
  시뮬레이터용 바이너리를 생성한다. 두 경로 모두 CPU에서 동작한다.

### 입력 계약

모든 입력은 연속 FP32 CPU 텐서다. 매 호출에서 컴파일 시점의 형태를 검사한다.
파라미터는 입력 텐서로 전달한다. 학습, 가변 크기, 임의의 모델 그래프, 임의의 Triton 포인터 산술은 지원하지 않는다.

| 연산 | 컴파일 함수에 전달하는 입력 | Triton 커널의 인자 순서 |
|---|---|---|
| 행렬곱, 선택적 bias와 ReLU | A[M,K], B[K,N], 선택적 bias[N] 또는 bias[M,N] | A, B, 선택적 bias, C, constexpr M·N·K·BM·BN·BK |
| 벡터 덧셈 | x[N], y[N] | x, y, out, n, constexpr BLOCK_SIZE |
| 벡터 affine + ReLU | x[N], w[N], b[N] | x, w, b, out, n, constexpr BLOCK_SIZE |

Triton 행렬곱은 행 우선 `tl.make_block_ptr`, 모든 축의 경계 검사, 0 패딩,
`input_precision="ieee"`인 `tl.dot`과 `range(0, K, BK)` 축약을 사용한다.
그리드의 0축이 행, 1축이 열을 담당한다. 벡터는 `pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)`와
`offsets < n` 마스크를 사용한다. 벡터 ReLU는 `tl.maximum(..., propagate_nan=tl.PropagateNan.ALL)`로
NaN 전파를 명시한다. [벡터 테스트](../tests/test_minitriton_frontends.py)에 두 커널 예제가 있다.

### 하드웨어 정책

- 행렬곱에 `hw=mt.NPUMatMulHWConfig(...)`를 전달할 수 있다. PyTorch에서는 기본적으로
  MXU 한 변 길이의 두 배를 BM과 BN으로, 한 변 길이를 BK로 시도한다. 최소 슬롯 수조차 들어가지 않으면
  각 차원을 절반으로 줄인다. Triton 기본 타일은 `(32, 32, 16)`이다. 명시한 타일과 Triton 타일은 고정한다.
- `num_stages`를 생략하면 VMEM에 들어가는 슬롯 수, K 타일 수, 3 중 최솟값을 사용한다.
  32×32×16 타일에서 VMEM 10 KiB는 단일 버퍼, 64 KiB는 K 타일이 충분할 때 트리플 버퍼를 선택한다.
  K축 누산이 끝난 시점에 사용을 마친 A/B 영역을 bias에 재사용하고, VPU가 누산기에 직접 덧셈과 ReLU를 적용한다.
- 벡터는 `tile=(512,)`처럼 블록 크기만 지정한다. 기본 블록은 1024원소다.
  `hw=mt.NPUTargetConfig(tile_elems=128)`로 VMEM 내부의 하위 타일을 제어한다.
  [VPU 변환](../minitriton/conversion/vector_to_npu.py)은 검증된 Linalg를 직접 NPU dialect로 내린다.

### 비용 모델로 행렬곱 타일 선택하기

`cost_model=True`를 지정하면 [네이티브 npu.tile 패스](../minitriton/npu/mlir/NPU.cpp)가
[비용 모델](../minitriton/npu/mlir/MatmulCost.h)로 후보를 평가한다. 컴파일 중에 입력 데이터를 읽거나
후보별 커널을 실행할 필요가 없다. 기본값은 `False`로 기존 선택 정책을 유지한다.

```python
import minitriton as mt

kernel = mt.compile_npu_matmul(64, 64, 128, cost_model=True)
best = kernel.estimated_cost
print(best.tile, best.num_stages, best.swizzle)  # (64, 64, 16) 2 True
print(best.total_cycles, best.vmem_bytes)       # 2532 32768
for candidate in kernel.cost_candidates[:3]:
    print(candidate.tile, candidate.num_stages, candidate.total_cycles)
```

- `mt.compile_torch(model, *inputs, cost_model=True)`는 타일을 탐색한다. `tile=(BM, BN, BK)`를 지정하면 고정한다.
- `mt.compile_triton(kernel, *inputs, cost_model=True)`는 TTIR 생성에 사용한 타일을 유지한다.
- `mt.compile_npu_matmul`에서는 `block_m`, `block_n`, `block_k`를 개별적으로 고정할 수 있다.
- 세 경로 모두 `num_stages`와 `swizzle`을 지정하면 해당 값을 유지한다. 고정한 조건을 만족하는 후보가 없으면 컴파일이 실패한다.

MXU 한 변 길이가 D일 때 BM과 BN은 각각 D, 2D, 4D를, BK는 D, 2D를 시도한다.
자동 슬롯 수는 1부터 `min(3, ceil(K / BK))`까지다. 선형 배치와 XOR 배치를 비교하며
VMEM 용량을 초과하거나 XOR 주소 변환이 타일 범위를 벗어나는 조합은 제외한다.
후보가 없으면 고정하지 않은 축에 한해 기준 크기 D를 절반씩 줄여 다시 탐색한다.
예상 총 사이클이 같으면 VMEM 사용량이 작은 후보가 앞선다.

비용은 출력 타일 하나의 **MXU 연산 + 뱅크 충돌 지연 + 입력 DMA 대기 + 후처리 + 출력 저장**에
출력 타일 수를 곱한 값이다. 경계에서도 패딩된 타일 전체를 처리한다.
슬롯이 S개라면 처음 S개의 DMA를 시각 0에 발행할 수 있다. 이후 타일 t의 DMA는 타일 t−S의
MXU 연산이 끝나야 발행할 수 있다. 전송은 버스를 순서대로 사용하고 DMA 시작 지연은 서로 겹칠 수 있다.
후처리에는 bias 전송과 VPU 연산을 포함한다.

프런트엔드에서는 `program.kernel.estimated_cost`로 선택된 비용의 세부 항목을,
`program.kernel.cost_candidates`로 순위를 확인한다. 선택된 총 사이클은 MLIR의
`npu.estimated_cycles`에도 기록된다. 실행 후 `program.kernel.last_stats`와 대조할 수 있다.
[검증 결과](NPU_IMPLEMENTATION_STATUS.md#cost-model)는 가상 단일 코어의 사이클 기준이다.
