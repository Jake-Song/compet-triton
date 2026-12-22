# NPU용 MLIR dialect와 실행 경로

MiniTriton의 NPU 백엔드는 [TableGen 연산 정의](../minitriton/npu/mlir/NPUOps.td)와
[C++ 검증기](../minitriton/npu/mlir/NPUOps.cpp), [MLIR 패스](../minitriton/npu/mlir/NPU.cpp)를 사용한다.
Python 바인딩과 `npu-opt`는 같은 C++ 패스와 MLIR 검증기를 사용한다.

## 빌드와 확인

Linux에서 Python 3.11 또는 3.12, C++17 컴파일러, Make, curl과 tar가 필요하다.
저장소 루트에서 아래 명령을 실행한다. GPU용 PyTorch를 유지하려면 [README](../README.md#설치와-검증)의 CUDA용 동기화 명령을 사용한다.

```bash
uv sync --locked --extra dev --extra frontends
make -C minitriton/npu/mlir
```

[빌드 스크립트](../minitriton/npu/mlir/build_compiler.py)는 LLVM 20.1.2와 Torch-MLIR 리비전
`169032010793ee7fe3e305ab920e4119fdfc3b11`의 압축 파일을 내려받아 SHA-256을 확인하고
`build/src`에 소스를 보관한다. 최초 빌드에는 네트워크가 필요하다. [CMake 설정](../minitriton/npu/mlir/CMakeLists.txt)은
LLVM 소스에서 버전을 읽고 LLVM과 MLIR의 버전 및 경로를 고정한다. Python 바인딩, Torch-MLIR의
FX → Linalg 패스, NPU 패스가 같은 `libMLIR`과 `libLLVM`을 사용한다.

- 새 환경에서는 LLVM과 MLIR을 `build/llvm`에 빌드한다. 첫 빌드는 시간이 오래 걸린다. 메모리가 부족하면 `JOBS=1`을 지정한다. 기본값은 3이다.
- `build/mlir-20/usr/lib/llvm-20`에 로컬 개발 패키지가 있으면 이를 재사용한다. 전체 소스 빌드를 강제하려면 `make -C minitriton/npu/mlir from-source`를 실행한다.
- 기존 20.1.2 설치를 사용하려면 `make -C minitriton/npu/mlir MLIR_PREFIX=/usr/lib/llvm-20`을 실행한다. CMake 설정 파일, 개발 헤더, LLVM·MLIR 공유 라이브러리, MLIR C API 정적 라이브러리, `mlir-tblgen`이 필요하다. 이 경우에도 Python 바인딩과 Torch-MLIR는 고정된 소스에서 빌드한다.

Ubuntu 24.04에서 20.1.2 패키지를 사용할 수 있다면 아래와 같이 프로젝트 안에만 풀어 둘 수 있다.

```bash
mkdir -p build/mlir-20
(
  cd build/mlir-20
  apt-get download libllvm20 llvm-20 llvm-20-dev llvm-20-runtime llvm-20-tools llvm-20-linker-tools \
    libmlir-20 libmlir-20-dev mlir-20-tools clang-20 libclang-cpp20 libclang-common-20-dev
  for pkg in ./*.deb; do dpkg-deb --extract "$pkg" .; done
)
make -C minitriton/npu/mlir
```

빌드 결과는 `build/native/python`의 MLIR 바인딩과 FX importer, `build/npu/npu-opt`, `mininpu/_native*.so`다.
Python에서 다른 빌드를 사용하려면 `MINITRITON_MLIR_PATH`를 해당 빌드의 `python` 디렉터리로 설정한다.
Python 패키지 설치만으로는 컴파일러가 생성되지 않는다. 시뮬레이터만 빌드하려면 [MiniNPU 실행 명세](NPU_ISA.md#재현)를 참고한다.

```bash
.venv/bin/python -m examples.npu_frontends
.venv/bin/python -m pytest tests/test_npu_dialect.py tests/test_minitriton_frontends.py
```

다음 명령은 PyTorch용 추가 패키지를 설치하지 않은 기본 Python 환경에서도 사용할 수 있다.
첫 번째 명령이 최종 IR을 저장하고 두 번째 명령이 그 파일을 다시 파싱하고 검증한다.

```bash
.venv/bin/python -c 'import minitriton as mt; print(mt.compile_npu_matmul(77, 53, 85, num_stages=3).npuir)' > build/kernel.mlir
build/npu/npu-opt < build/kernel.mlir
```

## 계층별 동작

```text
torch.export → Torch-MLIR → Linalg → 모델/단일 커널 ─┐
@mt.jit → 자체 TTIR → 벡터 연산 또는 tt.dot ────────┴→ NPU dialect
                                                       ├→ 벡터 → 타일·VMEM·VLIW
                                                       └→ 행렬곱 → 타일·레이아웃·VMEM·DMA
```

**벡터와 행렬곱의 공통 경계는 NPU dialect다.** 프런트엔드는 입력 언어의 연산과 의존성을 NPU 연산으로 옮긴다.
[네이티브 패스](../minitriton/npu/mlir/NPU.cpp#L438)는 모듈의 연산 종류에 따라 행렬곱 또는 벡터 패스를 실행한다.
새 하드웨어 정책은 해당 패스와 비용 모델에 구현해 같은 종류의 연산을 만드는 모든 경로가 공유한다.

| 단계 | MLIR에서 하는 일 |
|---|---|
| `linalg.lower_graph` | 모델의 한 함수에서 각 행렬곱을 `npu.matmul`로 바꾸고, 단일 소비자 조건을 만족할 때만 bias와 ReLU를 융합한다. |
| `linalg.to_npu` | 정적 FP32 패턴의 연산과 피연산자를 검사하고, 행렬곱과 후처리를 `npu.matmul`에 담거나 벡터 연산을 DMA와 VPU의 SSA 연산으로 변환한다. |
| `npu.tile` | BM, BN, BK, 입출력 슬롯 수, K 분할 수, 패널 배치와 뱅크 패딩을 정한다. VMEM과 공유 SRAM 용량을 검사하고 물리 코어 순서에 따라 출력 타일을 배정한다. |
| `npu.layout` | A와 B의 XOR 주소 변환 폭을 정한다. 타일 너비에 맞지 않는 설정을 거부한다. |
| `npu.allocate` | `npu.vmem_alloc`으로 A와 B의 링과 C 누산기를 배치한다. 각 결과는 `memref<슬롯x행x열xf32>` 타입이며 상주 입력과 비동기 출력은 별도 수명을 갖는다. |
| `npu.pipeline` | 각 K 구간을 `npu.dma_load_2d → npu.wait → npu.mxu_matmul`로 펼친다. 여러 구간이면 `npu.reduce`로 합산한 뒤 후처리를 거쳐 `npu.dma_store_2d`로 저장한다. |
| `npu.sram_tiling` | 벡터 SSA 연산을 하위 타일별로 복제하고 피연산자와 결과 타입을 갱신한다. |
| `npu.static_sram_alloc` | 벡터의 모든 사용과 DMA 완료를 반영해 수명을 구하고 64바이트 정렬 슬롯을 재사용한다. 허용된 경우 필요한 스필과 재로드를 삽입한다. |
| `npu.dma_double_buffer_vliw` | 배치에 사용한 실행 순서대로 DMA와 VPU에 단계를 부여한다. VMEM 부족으로 직렬화한 경우 단계마다 한 연산을 실행한다. |

행렬곱은 출력 타일 하나의 프로그램과 이를 반복 실행할 코어 배정표를 생성한다. 각 입력 DMA는 완료를 식별하는 `!npu.token` 타입의 SSA 값을 반환하고
`npu.wait`가 반환한 두 타일이 MXU의 입력이 된다. `npu.dma_store_2d` 검증기는 입력을 소비하기 전에
같은 슬롯을 덮어쓰거나 K축 누산을 빠뜨린 프로그램을 거부한다. 경계 처리, 출력 타일 반복,
실제 FP32 연산과 사이클 계산은 시뮬레이터가 담당한다. K축 타일 수에 비례해 IR 크기가 커진다.

`mt.compile_npu_matmul`은 직접 `npu.matmul`에서 시작해 PyTorch의 행렬곱과 동일한 패스를 실행한다.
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

## 두 프런트엔드와 공통 패스

[실행 예제](../examples/npu_frontends.py)에서 PyTorch의 `program.pass_trace`와 DSL의 `kernel.npu_pass_trace`를 확인할 수 있다.
벡터의 첫 단계는 각 프런트엔드의 변환이다. 후속 패스의 IR, VMEM 배치, 실행 타임라인이 같은지
[두 경로의 덧셈과 affine + ReLU 테스트](../tests/test_minitriton_frontends.py)에서 검증한다.

### MLIR과 시뮬레이터의 경계

- [PyTorch 경로](../minitriton/frontend/pytorch.py)는 모듈을 `torch.export`로 캡처하거나
  `ExportedProgram`을 받는다. Torch-MLIR의 FX importer와 두 변환 파이프라인을 통해
  Torch dialect에서 Linalg로 내린다. `mt.npu_backend`도 이 경로를 사용한다.
- [자체 DSL 경로](../minitriton/npu/passes.py)는 Python AST에서 만든 TTIR의 SSA 값을 따라 입력 로드, VPU 연산과 저장을 생성한다.
  중간에 Linalg 그래프를 만들지 않는다.
- [PyTorch 경로의 Linalg 패스](../minitriton/ir/linalg.py)는 MLIR verifier와 `canonicalize`, `cse`,
  `linalg-fuse-elementwise-ops`를 실행한다. [변환 단계](../minitriton/conversion/linalg_to_npu.py)에서
  인덱스 맵, 타입, 연산 본문과 SSA 연결이 지원 패턴과 구조적으로 같은지 확인한다.
  함수 전체가 기존 단일 커널 패턴에 맞으면 전용 패스를 사용한다. 그 외의 함수는
  [모델 변환 패스](../minitriton/npu/mlir/Graph.cpp)에서 분석한다. 지원하지 않는 연산과 축약 축은 컴파일 오류로 진단한다.
- [Python 바인딩](../minitriton/npu/mlir/Bindings.cpp)은 검증된 Linalg 모듈의 핸들을 C++에 직접 전달한다.
  같은 컨텍스트에서 모듈을 복제하고 타깃 설정을 붙여 자동 튜닝의 각 시도가 원본을 유지한다.
  패스 기록에는 IR 텍스트를 저장한다. DSL이 생성한 텍스트와 외부 IR은 프로세스 안에서 파싱한다.
  `npu-opt --compile`은 이 구조 검사를 거친 내부 입력용이다. 일반 파일 검증에는 옵션 없이 실행한다.
- 최종 연산 및 SSA 연결을 구조화된 데이터로 내보낸다. [행렬곱](../minitriton/npu/mlir/matrix.py)은
  이 순서로 DMA와 MXU를 실행하고, [벡터](../minitriton/npu/mlir/vector.py)는 VLIW 번들을 구성한다.
  두 경로는 [공통 ISA](NPU_ISA.md)의 물리 주소와 디스크립터로 변환된다. CPU 시뮬레이터는 직렬화한 바이너리를 디코딩해 실행한다.

<a id="inputs"></a>
### PyTorch 모델의 입출력과 실행

`mt.compile_torch`는 정적 크기의 비어 있지 않은 연속 FP32 CPU 텐서(1차원 또는 2차원)를 받는다.
`ExportedProgram.graph`를 FX importer에 전달한다. 파라미터와 버퍼는 그래프 서명의 입력 순서에 따라 바인딩한다.
모델이 반환하는 텐서의 순서와 튜플, 딕셔너리 구조는 PyTorch 출력 명세로 복원한다.

모델 변환 패스는 최적화된 Linalg 모듈을 받아 모델 함수의 SSA 연결을 유지한다.
예를 들어 `h = x @ w`와 `return h, torch.relu(h + b)`에서 원래 행렬곱 결과가 출력에도 쓰이므로
bias와 ReLU는 별도 벡터 커널에서 처리한다. 모델의 `program.npuir`에는 네이티브 검증을 거친
`npu.matmul`, `linalg.generic`, `linalg.transpose`가 함께 나타날 수 있다.

| 지원 연산 | 처리 방식 |
|---|---|
| FP32 행렬곱, 선택적 bias와 ReLU | 표준 인덱스 맵과 0 초기화를 확인하고 공통 행렬곱 패스를 적용한다. |
| 원소별 산술과 활성화 | Linalg 영역의 SSA 연산을 VPU 연산으로 선택한다. 열 벡터와 행별 스칼라 브로드캐스트를 지원한다. |
| 행별 합계와 평균 | 마지막 축을 합산하고 평균에 필요한 나눗셈 등은 VPU에서 처리한다. |
| 2차원 전치 | `linalg.transpose`를 타일별 DMA 로드, `TRANSPOSE`, DMA 저장 명령으로 변환한다. |

[시뮬레이터 연결 코드](../minitriton/conversion/linalg_graph.py)는 네이티브 패스가 내보낸 SSA 번호로 커널을 연결한다.
`program.kernel.stages`에서 개별 커널을 확인할 수 있다. 단계들은 순서대로 실행하며 중간 텐서를 마지막 소비 후 해제한다.
서로 다른 행렬곱 사이의 타일 공유나 병렬 실행은 자동화하지 않는다.
[모델 테스트](../tests/test_torch_graph.py)는 분기, 합류, 다중 출력, 가중치와 버퍼, 재실행을 검증한다.

### DSL 커널의 입력 계약

`@mt.jit`은 한 커널을 컴파일한다. [DSL 연산과 제약](DSL_OPERATIONS.md)에 지원 자료형, 축약 결과의 형태, 외부 버퍼 접근 방식과 예제를 정리했다.

- [벡터 예제](../examples/vector_add.py)의 연속 주소와 공통 경계 마스크는 [주소식 검사](../minitriton/conversion/addressing.py)를 거쳐 벡터 DMA로 변환한다. 단일 출력 FP32 벡터와 행 단위 연산에 VLIW 패스를 적용한다.
- 간격이 있는 접근, 간접 인덱스, 서로 다른 마스크는 [타일 변환기](../minitriton/conversion/tile_program.py)가 `npu.dma_gather`·`npu.dma_scatter`의 피연산자로 보존한다. 원자 갱신에는 `npu.atomic`을 사용한다.
- 축별 축약, 다중 출력, 배치 행렬곱과 [FlashAttention](../examples/flash_attention.py) 같은 복합 타일은 [네이티브 타일 패스](../minitriton/npu/mlir/TileLowering.cpp)가 VMEM과 레지스터를 할당한다. 명시적 타일 프로그램의 SCF 루프와 분기도 이 경로를 거친다.

[DSL 행렬곱 변환](../minitriton/conversion/ttir_to_matmul.py)은 `tl.dot`을 `tt.dot`으로 표현하고 `npu.matmul`에 연결한다.
연속된 FP32 행렬 A[M,K], B[K,N]과 출력 C[M,N]을 사용한다. bias[N] 또는 bias[M,N]과 ReLU를 선택적으로 융합한다.
한 프로그램이 전체 행렬곱을 표현하며 타일과 코어 배치는 NPU 패스가 결정한다. 부분 행렬에는 `load_tile` 또는 블록 포인터를 사용한다. [배치·저정밀도 행렬곱](../minitriton/conversion/batch.py)은 단독 곱셈의 작업 공간이 VMEM을 초과하면 K축 반복문과 타일별 경계 검사를 생성한다.

### 하드웨어 정책

- 행렬곱에 `hw=mt.NPUMatMulHWConfig(...)`를 전달할 수 있다. PyTorch에서는 기본적으로
  MXU 한 변 길이의 두 배를 BM과 BN으로, 한 변 길이를 BK로 시도한다. 최소 슬롯 수조차 들어가지 않으면
  각 차원을 절반으로 줄인다. 명시한 타일은 고정한다.
- PyTorch에서 탐색을 끄고 `num_stages`를 생략하면 VMEM에 들어가는 슬롯 수, K 타일 수, 3 중 최솟값을 사용한다.
  32×32×16 타일에서 VMEM 10 KiB는 단일 버퍼, 64 KiB는 K 타일이 충분할 때 트리플 버퍼를 선택한다.
  기본 배치는 K축 누산을 마친 A/B 영역을 bias에 재사용한다. 입력 상주 또는 출력 다중 버퍼링을 켜면
  누산기와 별도 bias 공간까지 고려해 입력 슬롯 수를 정한다. VPU가 누산기에 직접 덧셈과 ReLU를 적용한다.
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
- `mt.compile_npu_matmul`에서는 `block_m`, `block_n`, `block_k`를 개별적으로 고정할 수 있다.
- 두 행렬곱 경로 모두 `num_stages`와 `swizzle`을 지정하면 해당 값을 유지한다. 고정한 조건을 만족하는 후보가 없으면 컴파일이 실패한다.

MXU 한 변 길이가 D일 때 BM과 BN은 각각 D, 2D, 4D를, BK는 D, 2D를 시도한다.
자동 슬롯 수는 1부터 `min(3, ceil(K / BK))`까지다. 선형 배치와 XOR 배치를 비교하며
VMEM 용량을 초과하거나 XOR 주소 변환이 타일 범위를 벗어나는 조합은 제외한다.
후보가 없으면 고정하지 않은 축에 한해 기준 크기 D를 절반씩 줄여 다시 탐색한다.
예상 총 사이클이 같으면 VMEM 사용량이 작은 후보가 앞선다.

기본 단일 코어 설정의 비용은 출력 타일 하나의 **MXU 연산 + 뱅크 충돌 지연 + 입력 DMA 대기 + 후처리 + 출력 저장**에
출력 타일 수를 곱한 값이다. 기본값은 경계에서도 패딩된 타일 전체를 처리한다.
슬롯이 S개라면 처음 S개의 DMA를 시각 0에 발행할 수 있다. 이후 타일 t의 DMA는 타일 t−S의
MXU 연산이 끝나야 발행할 수 있다. 전송은 버스를 순서대로 사용하고 DMA 시작 지연은 서로 겹칠 수 있다.
후처리에는 bias 전송과 VPU 연산을 포함한다.

프런트엔드에서는 `program.kernel.estimated_cost`로 선택된 비용의 세부 항목을,
`program.kernel.cost_candidates`로 순위를 확인한다. 선택된 총 사이클은 MLIR의
`npu.estimated_cycles`에도 기록된다. 실행 후 `program.kernel.last_stats`와 대조할 수 있다.
[검증 결과](NPU_IMPLEMENTATION_STATUS.md#cost-model)에는 기본 단일 코어와 공유 HBM을 사용하는 멀티코어 설정이 포함된다.

<a id="l3"></a>
### L3 타일링과 병렬화

`compile_npu_matmul`과 `compile_torch`의 행렬곱 경로에서 같은 옵션을 사용한다.
직접 호출의 기본값은 `32×32×16`, 2슬롯, XOR이다. 아래 예제는 4개 논리 코어로 실행한다.

```python
import numpy as np
import minitriton as mt

hw = mt.NPUMatMulHWConfig(num_cores=4, shared_sram_bytes=40 * 1024)
kernel = mt.compile_npu_matmul(35, 21, 113, hw=hw, split_k=3, tail_policy="shrink",
                               cost_model=True, epilogue=mt.MatMulEpilogue("column", "relu"))
a = np.ones((35, 113), np.float32)
b = np.ones((113, 21), np.float32)
out = np.empty((35, 21), np.float32)
stats = kernel.run(a, b, out, bias=np.ones(21, np.float32))
np.testing.assert_array_equal(out, np.full_like(out, 114))
print(kernel.grid.group, kernel.grid.assignments)
print(stats.core_cycles, stats.reduction_bytes, stats.total_cycles)
```

| 설정 | 동작 |
|---|---|
| `tail_policy="pad"` | 경계를 0으로 채우고 BM, BN, BK 전체에 대해 비용을 계산한다. 유효한 출력만 저장한다. |
| `tail_policy="shrink"` | 마지막 M, N, K 타일의 유효 영역만 전송하고 계산한다. VMEM 예약 크기, 행 간격, XOR 위상은 유지한다. |
| `hw.num_cores` | 기본값은 1이다. 코어마다 VMEM, DMA 버스와 시계가 따로 있다. |
| `load_balance=True` | 순환 배정과 긴 작업부터 일찍 비는 코어에 배정하는 방법을 비교한다. 후자의 총 사이클이 더 작을 때만 채택한다. `False`이면 순환 배정한다. |
| `split_k` | 고정값은 1부터 `min(num_cores, ceil(K / BK))`까지다. 생략하면 일반 컴파일은 1, 비용 모델과 자동 튜닝은 가능한 모든 분할 수를 시도한다. |
| `hw.shared_sram_bytes` | 기본값 0이면 HBM에서 코어별 VMEM으로 전송한다. 양수이면 기본적으로 A/B를 모두 공유한다. [L4 메모리 정책](#l4)으로 패널별 선택이 가능하다. |
| `autotune=True` | 정적 탐색이 열거한 모든 후보를 컴파일하고 실행한다. `autotune_top_k`를 함께 지정하면 상위 후보만 실행한다. |
| `autotune_top_k=N` | 양의 정수 N을 주면 단독으로도 자동 튜닝이 켜진다. 정적 순위 상위 N개 또는 후보가 더 적으면 전부 실행한다. |

#### 공유 SRAM에서 MXU까지

`kernel.grid.group`이 `(GM, GN)`이면 최대 `GM × GN`개 출력 타일이 한 그룹이다.
[타일 선택 패스](../minitriton/npu/mlir/MatmulCost.h)는 A와 B를 모두 공유할 때
`4 × K × (min(M, GM × BM) + min(N, GN × BN))` 바이트가 공유 SRAM에 들어가는 그룹 중
HBM 입력 전송량이 가장 작은 크기를 고른다. 동점이면 그룹 수가 적은 쪽을 택한다.
각 그룹은 모든 코어의 이전 작업이 끝나면 패널을 한 번 읽어 온다. 전체 K축을 보관하므로
고정 타일 하나에 필요한 패널조차 들어가지 않으면 컴파일이 실패한다.

[시뮬레이터](../mininpu/native/Memory.h)는 패널을 공유 메모리에 복사하고, 각 코어가
`shared_bytes_per_cycle` 속도로 BK 길이만큼 VMEM 링에 옮긴다. 공유 SRAM 읽기의 추가 시작 지연은 0이다.
MXU는 VMEM의 A와 B를 읽는다. `hw.fabric`을 설정하면 여러 코어가 HBM 포트와 링크를 공유한다.
공유 SRAM 자체의 포트 경합은 모델에서 제외한다.

#### MXU 데이터플로와 후보 비용

[`hw.pe_dataflow`](NPU_SIMULATOR_SPECS.md#pe-array)는 하드웨어 설정으로 지정한다. MLIR은 선택된 방식 안에서
타일·슬롯·Split-K 등을 탐색한다. `npu.pe_dataflow` 모듈 속성이 없거나 0이면 기존 처리량 모델,
1이면 출력 고정, 2이면 가중치 고정이다. [후보 평가](../minitriton/npu/mlir/MatmulCost.h)는 각 MXU 명령에서 실제 실행할 크기 `m,n,k`에
다음 비용을 적용한다. D는 `mxu_dim`이고 r, c는 경계까지 고려한 조각의 행·열 수다.

| 설정 | 조각을 나누는 축 | MXU 연산 사이클 |
|---|---|---|
| `throughput` | 명령 단위 | `ceil(m × n × k / D²)` |
| `output_stationary` | M, N | 조각마다 `k + r + c − 2` |
| `weight_stationary` | K, N | 조각마다 B 적재 `r`과 연산 `m + r + c − 2` |

[공통 헤더](../mininpu/native/PEArray.h)의 `peWork`는 각 조각의 비용을 수식으로 합산한다.
ISA 실행 시에는 `runPEArray`가 레지스터를 한 사이클씩 갱신한다. 두 경로 모두 [이벤트 엔진](../mininpu/native/MatrixEngine.h)에
MXU 명령 하나를 발행하며, 읽기 뱅크 지연은 연산 사이클에 별도로 더한다. `kernel.estimated_cost`와
`kernel.last_stats`의 `mxu_tiles`, `mxu_compute_cycles`, `pe_wavefront_cycles`, `pe_preload_cycles`를 대조할 수 있다.

#### 코어 배정과 Split-K

`kernel.grid.jobs(kernel.ir)`의 각 항목은 `(출력 행 타일 번호, 열 타일 번호, 소유 코어, 나머지 코어...)`다.
K 타일 수가 8이고 `split_k=3`이면 세 코어가 각각 타일 0~2, 3~5, 6~7을 처리한다.
각 구간은 별도 `npu.zero`와 DMA 파이프라인을 사용한다. `npu.reduce`는 모든 부분합이 준비된 뒤
첫 번째 코어로 모아 구간 순서대로 더한다. 합산이 끝나면 나머지 코어는 다음 작업을 시작할 수 있다.
소유 코어가 bias, 활성화, 출력 저장을 한 번씩 수행한다. FP32 덧셈 순서에 따라 끝자리 오차가 달라질 수 있다.

합산 대상 원소 수가 E라면 추가 부분합 하나의 로컬 비용은 아래 세 항의 합이다. 메시를 켜면 코어 간 전송에 링크 시간과 경합 비용이 추가된다.

- 전송 시작 지연 `interconnect_startup_cycles`
- 전송 시간 `ceil(4 × E / interconnect_bytes_per_cycle)`
- VPU 덧셈 시간 `ceil(E / vpu_width)`

`total_cycles`는 `max(core_cycles)`다. 연산, 대기, 후처리 등 항목별 통계는 전체 작업량이므로
여러 코어에서 겹치는 시간까지 더하면 총 완료 시간보다 클 수 있다. `load_imbalance_cycles`는
마지막 완료 시각과 첫 완료 시각의 차이다. `mxu_utilization`은 전체 코어 가용 시간 대비 MXU 연산 시간,
`useful_mac_ratio`는 실제 실행한 MAC 중 패딩을 제외한 비율이다.
`hbm_bytes_read`와 `hbm_bytes_written`은 패딩 정책에 따라 과금하는 전송량이다.

#### 실행 기반 자동 튜닝

[자동 튜너](../minitriton/npu/matmul_npu.py)는 컴파일 시 동일한 고정 시드의 FP32 입력을 생성해
평가 대상 후보를 실행하고 NumPy 결과와 대조한다. 타깃의 사이클 모델은 입력값과 무관하다.
시뮬레이터 총 사이클, 코어당 VMEM 바이트, 분할 수, 입력 슬롯 수, 타일 크기, 스위즐,
공유 SRAM 사용 정책, VMEM 상주 입력, 출력 슬롯 수, 물리 코어 배치 순으로 비교한다.
`kernel.cost_candidates`는 정적 예측 순위, `kernel.autotune_results`는 실행 순위이며
각 항목의 `.candidate`와 `.stats`에서 예측과 측정을 대조할 수 있다.
`kernel.estimated_cost`는 최종 선택한 설정의 예측값이다. `kernel.autotune_seconds`는
후보 컴파일과 수치 검증을 포함한 호스트 탐색 시간이다. 컴파일된 커널을 다시 호출하면 탐색을 반복하지 않는다.
`kernel.tuning_summary`는 실행 개수, 선택된 후보의 예측 순위, 정적 1위와 선택된 후보의 시뮬레이션 사이클,
평균 절대 백분율 오차를 제공한다. [프로파일러](NPU_SIMULATOR_SPECS.md#profile)에서 후보별 차이를 확인할 수 있다.

```bash
.venv/bin/python -m examples.npu_tiling
.venv/bin/python -m pytest tests/test_npu_tiling.py tests/test_npu_cost_model.py tests/test_minitriton_frontends.py
```

<a id="l4"></a>
### L4 메모리 계층과 버퍼 수명

[실행 예제](../examples/npu_memory.py)는 벡터의 VMEM 용량과 행렬곱의 HBM 대역폭을 바꿔 가며
각 설정의 출력을 NumPy와 대조한다. [검증 결과](NPU_IMPLEMENTATION_STATUS.md#l4-results)의 사이클은 가상 NPU 기준이다.

#### 벡터의 마지막 사용과 스필

```python
import numpy as np
import minitriton as mt
from examples.npu_memory import branches

x = np.arange(1003, dtype=np.float32)
out = np.empty_like(x)
hw = mt.NPUTargetConfig(tile_elems=128, vmem_size_bytes=1024, allow_spill=True)
kernel = branches[(2,)](x, out, len(x), BLOCK_SIZE=512, target="npu", npu_config=hw)
np.testing.assert_array_equal(out, 3 * x + 2)
plan, stats = kernel.memory_plan, kernel.last_sim_stats
print(kernel.total_vmem_bytes, plan.peak_live_bytes, plan.padding_bytes, plan.spill_bytes)
print(stats.spill_bytes_written, stats.spill_bytes_read, stats.vliw_cycles)
```

[수명 분석](../minitriton/npu/mlir/VectorMemory.h)은 하위 타일들을 실행 순서로 정렬한다.
`plan.buffers`의 각 `BufferLifetime`은 공간, 바이트 주소, 크기와 양 끝을 포함하는 논리 구간
`[begin, end]`를 기록한다. 구간의 단위는 연산 순서다. DMA 대상은 발행 시점부터 확보하고
원본은 전송이 끝나는 번들 경계까지 유지한다. VPU는 피연산자를 읽은 다음 결과를 쓴다.
한 값이 여러 경로로 전달되면 모든 경로에서 마지막 읽기가 끝나야 그 자리에 새 결과를 쓸 수 있다.

[할당 패스](../minitriton/npu/mlir/VectorMemory.cpp)는 수명이 끝난 슬롯 중 주소가 가장 낮은 곳부터 재사용한다.
벡터 한 개가 B바이트이고 슬롯이 S개이면 VMEM 사용량은 `(S − 1) × align_up(B, 64) + B`다.
`peak_live_bytes`는 동시에 살아 있는 VMEM 값의 최대 합이고 `padding_bytes`는 정렬로 생긴 빈 공간이다.
마지막 슬롯 뒤에는 여백을 두지 않는다. [검증기](../minitriton/npu/mlir/NPUOps.cpp)는 실행 순서에서 수명을
다시 계산해 잘못된 수명, 동시에 사용되는 주소의 중복, 용량 초과를 거부한다.

기본값 `allow_spill=False`에서는 VMEM이 부족하면 `MemoryError`가 발생한다.
`True`일 때는 아래 순서로 진행하며 용량을 만족하면 그 단계에서 멈춘다.

1. 이전 번들에서 DMA가 끝난 입력을 VPU가 마지막으로 읽은 직후부터 재사용한다. 이때 `plan.compact_inputs`가 켜진다.
2. 한 단계에 연산 하나씩 실행하고 입력 로드를 첫 사용 직전으로 미룬다. 이때 `plan.serial`이 켜진다.
3. 그래도 자리가 부족하면 다음 사용까지의 거리를 필요한 DMA 횟수로 나눈 값이 큰 버퍼부터 비운다.
   원본 입력은 HBM에서 다시 읽는다. 중간값은 `npu.spill`로 전용 HBM 공간에 한 번 저장한 뒤
   `npu.reload`로 가져온다. 동시에 읽어야 하는 피연산자조차 들어가지 않으면 컴파일이 실패한다.

`plan.spill_bytes`는 수명에 따라 재사용하는 HBM 임시 공간의 크기다. `spill_bytes_written`과
`spill_bytes_read`는 마스크를 반영한 전체 실행의 전송량이고 `spill_cycles`는 두 전송의 합산 비용이다.
입력 재전송은 `input_reread_bytes`에 기록한다. 모든 전송은 `dma_bytes_read`와 `dma_bytes_written` 합계에도 포함된다.
비교용 `reuse_intermediate_buffers=False`는 정의별 전용 슬롯을 유지하므로 용량 초과 시 항상 실패한다.

#### 행렬곱 입력 배치와 승격

```python
import minitriton as mt

hw = mt.NPUMatMulHWConfig(shared_sram_bytes=32 * 1024, dma_bytes_per_cycle=16)
kernel = mt.compile_npu_matmul(32, 256, 256, hw=hw, memory_policy="auto")
print(kernel.grid.memory_policy)
for cost in kernel.cost_candidates:
    print(cost.memory_policy, cost.shared_sram_bytes, cost.hbm_bytes_read, cost.total_cycles)
```

| `memory_policy` | A 입력 | B 입력 |
|---|---|---|
| `"direct"` | HBM → VMEM | HBM → VMEM |
| `"shared_a"` | 공유 SRAM에서 N축 타일 간 재사용 | HBM → VMEM |
| `"shared_b"` | HBM → VMEM | 공유 SRAM에서 M축 타일 간 재사용 |
| `"shared"` | 공유 SRAM에서 재사용 | 공유 SRAM에서 재사용 |
| `"auto"` | 두 입력의 배치를 함께 비교해 예상 총 사이클이 가장 작은 후보를 고른다. | A와 함께 결정한다. |

`compile_npu_matmul`과 `compile_torch`의 행렬곱 경로에서 같은 옵션을 받는다.
정책을 생략하면 공유 SRAM 용량이 0일 때 `direct`, 양수일 때 `shared`를 적용한다.
승격할 입력은 그룹마다 전체 K축 패널이 들어가야 한다. 고정한 정책이 용량을 초과하면 오류를 낸다.
`auto`는 직접 전송과 그룹 안에서 하나 이상의 패널을 재사용할 수 있는 배치를 비교한다.
타일과 슬롯까지 탐색하려면 `cost_model=True`를 함께 지정한다.
`autotune=True`는 각 후보의 입력 배치를 고정해서 시뮬레이터로 실행한다.

승격 비용에는 그룹 시작 시 HBM에서 공유 SRAM으로 패널을 읽는 시간이 포함된다.
K 타일의 A와 B는 하나의 입력 DMA 요청을 구성한다. 두 입력의 출처가 다르면 두 전송 시간을 합산한다.
HBM 직접 전송이 있을 때만 해당 DMA의 시작 지연을 더한다. 실행 뒤 `kernel.last_stats`에서
`shared_sram_used_bytes`, `shared_bytes_read`, `hbm_bytes_read`로 용량과 전송량을 구분해 볼 수 있다.

벡터 VLIW 경로는 단일 출력과 고정 폭의 FP32 연산 그래프를 대상으로 한다. 동적 제어 흐름과
가변 크기 버퍼의 배치는 지원하지 않는다. 행렬곱의 입력 링과 누산기는 코어별 VMEM에 유지하며
행렬 누산기를 HBM으로 스필하지 않는다.

<a id="l5-l8"></a>
### L5~L8 레이아웃과 실행 자원

`compile_npu_matmul`과 `compile_torch`의 행렬곱에서 아래 정책을 공통으로 쓴다.
벡터는 `NPUTargetConfig`의 뱅크와 DMA 설정을 사용한다. [프로파일링 예제](../examples/npu_profile.py)는 두 경로를 모두 실행한다.

| 계층 | 하드웨어와 정책 | 생성되는 프로그램 |
|---|---|---|
| [L5](NPU_SIMULATOR_SPECS.md#banks) | `hw.sram=mt.NPUSRAMConfig(...)`, `bank_aware=True` | [뱅크별 요청](../mininpu/native/BankLayout.h)을 비교해 A/B 사이 패딩 또는 벡터 슬롯 간격을 정한다. `bank_aware=False`는 패딩 탐색만 끈다. |
| [L6](NPU_SIMULATOR_SPECS.md#dma) | `hw.dma_channels`, `hw.dma_queue_depth`, `input_reuse="auto"` | 입력 채널과 미완료 요청 한도를 반영한다. 상주 입력은 K축 전체에 슬롯을 할당하고 코어별로 이미 보유한 타일의 전송을 생략한다. |
| [L7](NPU_SIMULATOR_SPECS.md#outputs) | `output_stages=None` | 누산기 1~3개를 비교한다. `npu.output_stages`와 저장 연산의 `release_slots`가 일치해야 한다. 이전 출력이 완료된 슬롯에서 다음 타일을 시작한다. |
| [L8](NPU_SIMULATOR_SPECS.md#fabric) | `hw.fabric=mt.NPUFabricConfig(...)`, `core_mapping="auto"` | `linear`, `compact`, `snake`의 링크 사용량과 예상 시간을 비교한다. 검증된 `npu.core_order`에 따라 물리 코어에 작업을 보낸다. |
| [L8](NPU_SIMULATOR_SPECS.md#pe-array) | `hw.pe_dataflow`, `hw.mxu_dim` | 출력 고정은 M×N, 가중치 고정은 K×N을 배열에 배치한다. 조각마다 채움·비움과 가중치 적재 비용을 반영한다. |

위 정책에서 `"auto"` 또는 `None`으로 지정한 축은 단독으로도 비교한다. 타일, K 분할, 입력 슬롯, XOR까지
함께 탐색하려면 `cost_model=True` 또는 자동 튜닝을 켠다. 지정한 값은 유지한다.

### 공유 HBM과 NoC의 정적 비용

[MLIR 타일 선택](../minitriton/npu/mlir/MatmulCost.h)은 각 후보의 코어 배치와 K 타일 순서에 따라
[C++ 시뮬레이터](../mininpu/native/MatrixEngine.h)에 DMA, MXU, VPU 명령을 발행한다.
ISA를 실행할 때도 같은 [이벤트 엔진](../mininpu/native/Timing.h)이 자원별 시작·완료 시각을 계산한다.
`hw.fabric`을 켜면 HBM 포트와 메시 링크의 대기까지 포함한다.
탐욕적 코어 배정은 로컬 시간과 첫 전송 지연으로 작업을 배치하고, 완성된 배치의 순위는 아래 시간 계산을 거쳐 결정한다.

1. 코어별 DMA 큐에 빈자리가 생기면 다음 명령을 발행한다. MXU는 해당 입력의 DMA 완료와 이전 누산을 모두 기다린다.
2. HBM 포트와 각 방향의 링크를 도착 순으로 배정한다. 같은 시각에는 이벤트 등록 순서를 따른다.
   `noc_routing="adaptive"`는 패킷이 메시로 들어올 때 XY와 YX 경로에서 가장 늦게 비는 링크의 시각을 비교한다. 동점이면 XY를 선택한다.
3. Split-K는 모든 분할의 누산이 끝나면 소유 코어에서 전송과 VPU 합산을 차례로 수행한다.
   여러 출력 슬롯을 쓰면 후처리와 저장은 다음 타일과 겹칠 수 있다. 동일한 슬롯은 HBM 쓰기가 끝나야 재사용한다.

`estimated_cost.total_cycles`는 마지막 작업의 완료 시각이다. `hbm_service_cycles`는 HBM 점유 시간,
`busiest_link_cycles`는 가장 바쁜 방향별 링크의 점유 시간이다. `hbm_wait_cycles`와 `link_wait_cycles`는
요청별 대기 시간의 합이라 여러 코어가 동시에 기다리면 총 실행 시간보다 커질 수 있다.
`fabric=None`이면 코어 간 공유 자원이 없어 발행 시점에 완료 시각을 결정할 수 있다.
