# NPU용 MLIR 최적화의 구현 범위

MiniTriton은 Python 객체와 문자열로 MLIR 패스의 동작을 모사한다. 실제 MLIR로 옮길 때는
[Linalg](https://mlir.llvm.org/docs/Dialects/Linalg/)에서 행렬곱과 원소별 연산의
인덱싱, 병렬 축, 축약 축을 표현하고 NPU에 맞는 변환 순서를 정한다.
아래는 LLVM으로 내리기 전까지의 작업이다.

## 기존 패스와 실제 MLIR의 대응

| 현재 구현 | MLIR에서 재사용할 부분 | NPU 개발자가 결정하거나 구현할 부분 |
|---|---|---|
| [기본 TTIR 최적화](../minitriton/passes/ttir.py) | 표준 op의 folding, canonicalize, CSE, 죽은 연산 제거 | 전용 op의 메모리 효과와 정규화 패턴. 부동소수점 수축 허용 여부와 VPU의 FMA 지원 조건 |
| [affine + ReLU 융합](../minitriton/passes/fusion.py) | 같은 함수의 tensor SSA에 표현한 producer와 consumer의 타일 융합 | 서로 다른 커널을 하나의 데이터 흐름으로 구성하는 단계, 다른 소비자의 존재 여부, 융합 후 VMEM 사용량과 손익 |
| [2D 타일링](../minitriton/passes/matmul_opt.py) | `transform.structured.tile_using_for`로 루프와 부분 텐서 생성 | MXU 크기, DMA 정렬, 꼬리 처리 비용에 따라 BM·BN·BK와 루프 순서 선택 |
| [XOR 스위즐](../minitriton/ir/matmul_ir.py) | 일반 인덱스 연산과 레이아웃 표현 | 실제 뱅크 주소식과 동시 접근 패턴 모델링, 쓰기와 읽기에 같은 주소 변환 적용, DMA의 변환 지원 여부 확인 |
| [VMEM 할당과 재사용](../minitriton/npu/passes.py) | One-Shot Bufferize로 제자리 갱신 가능성 분석 | HBM과 VMEM 구분, 정렬과 용량을 반영한 배치, 비동기 전송 완료까지 수명 연장 |
| [다중 버퍼와 DMA](../minitriton/passes/matmul_opt.py) | 조건이 맞는 임시 할당에 `transform.memref.multibuffer` 적용. affine DMA의 이중 버퍼링에는 `-affine-pipeline-data-transfer` 검토 | 단계 수, DMA 동시 요청 제한, 각 슬롯의 시작·대기·재사용 순서, 마지막 전송 완료 검증 |
| [NPU IR 변환](../minitriton/npu/passes.py) | dialect conversion의 합법성 검사와 rewrite 인프라 | 지원하는 형태의 matmul과 원소 연산을 MXU·VPU op로 변환. DMA와 함께 실행할 수 있는지 IR에서 검증 |

[Transform dialect](https://mlir.llvm.org/docs/Dialects/Transform/)의 `transform.loop.pipeline`은
memref와 vector transfer의 읽기·쓰기를 다룬다. 전용 DMA op를 도입하면 그 op가 사용하는
메모리 범위와 완료 시점을 명시해야 한다. [표준 DMA 패스](https://mlir.llvm.org/docs/Passes/#-affine-pipeline-data-transfer)와
[One-Shot Bufferize](https://mlir.llvm.org/docs/Bufferization/)의 적용 조건도 각각 확인한다.

## 예시로 보는 3단계 버퍼링

FP32, BM=32, BN=32, BK=16이면 A와 B 타일은 각각 2,048바이트이고 C 누산기는 4,096바이트다.
세 슬롯을 쓰면 `3 × (2,048 + 2,048) + 4,096 = 16,384`바이트가 필요하다.
이 모델에서 VMEM이 10 KiB라면 한 슬롯만 들어간다. 현재 구현은 초과 시 예외를 내므로
자동 선택을 원하면 변환 전에 후보를 거르는 코드를 추가해야 한다.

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
`program.npuasm`은 시뮬레이터용 어셈블리다.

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
  이후 단계는 기존 MiniTriton의 Python IR과 시뮬레이터를 쓴다. 전용 NPU dialect를 MLIR에 등록하지는 않는다.
  지원 범위를 벗어난 그래프를 만나면 컴파일 오류를 반환한다.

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
  [VPU 변환](../minitriton/conversion/vector_to_npu.py)은 검증된 패턴에 대응하는 MiniTriton 커널을 선택해
  기존 TTIR 최적화와 DMA 이중 버퍼링을 적용한다.
