# MiniTriton NPU 구현 현황 · L0~L11

2026-12-25 · [하드웨어 명세](npu_hardware_spec.md) · [컴파일러 정책 명세](npu_compiler_policy_spec.md) · [시뮬레이션 옵션 명세](npu_simulation_options_spec.md) · [계층 분류](npu_optimization_layers.md) · [구현 로드맵](npu_implementation_roadmap.md) · [검증 방법과 결과](#validation)

**PyTorch 모델과 MiniTriton DSL 커널을 MiniNPU v1 바이너리로 컴파일하고 CPU에서 실행할 수 있다.**
두 프런트엔드는 표준 행렬곱과 벡터의 네이티브 MLIR 패스를 공유한다. 모델은 여러 커널을 연결하고,
DSL은 한 커널 안에서 타일과 누산기를 직접 제어할 수도 있다.

모델 추론과 DSL은 FP32·FP16·BF16 입력과 FP32 누산, int32·int64·bool 버퍼를 지원한다. 아래 사이클은 C++ 시뮬레이터가 계산한 가상 NPU 시간이다.
호스트의 컴파일·입력 복사·가중치 패킹 시간은 포함하지 않는다. 실물 NPU에서 성능을 검증한 결과는 없다.

현재 실행과 자동 튜닝의 기본 SRAM 모델은 `cycle`이다. 아래의 기존 성능 비교표는 별도 표시가 없으면 구간 모델에서 얻은 결과다. 같은 조건으로 재실행하려면 `simulation=mt.NPUSimulationOptions(sram_access_model="interval")`을 지정한다.

[PE 배열 비교](#pe-results) · [타일 선택](#cost-model) · [공유 SRAM 용량 경계](#panel-limit) · [패킹·멀티캐스트·스케줄 비교](#policy-results) · [모델 단계별 비용](#graph-results)

## 계층별 요약

| 계층 | 현재 할 수 있는 일 | 남은 제약과 다음 작업 |
|---|---|---|
| [L0 프런트엔드](#l0) | PyTorch 모델 가져오기, DSL 커널과 명시적 타일 작성 | [주소식과 마스크](#stride)를 검사한다. DSL 버퍼는 FP64를 거부한다. |
| [L1 그래프](#l1) | 분기·합류·다중 출력 보존, 조건부 bias·ReLU 융합 | 모델 단계가 직렬로 실행되고 중간 텐서가 HBM을 거친다. |
| [L2 텐서와 연산자](#l2) | 배치 행렬곱, 원소별 연산, 축별 축약·정렬·스캔, 형태 변환 | PyTorch 축약 영역은 VMEM 용량의 제약을 받는다. 복합 커널은 직접 작성한다. |
| [L3 타일링과 병렬화](#l3) | 타일·Split-K·코어 배정과 자동 튜닝 | 전체 K축 패널이 들어가지 않을 때 쓸 분할 단위가 필요하다. |
| [L4 메모리 계층](#l4) | VMEM 수명과 스필, 공유 SRAM 승격, 출력 슬롯 관리 | 여러 K 구간에 걸쳐 유지할 출력 타일 수와 용량을 함께 결정해야 한다. |
| [L5 데이터 레이아웃](#l5) | XOR, 뱅크별 패딩, B 타일 패킹, 모델 전치 | 요청 간 패킹 재사용과 전치 제거가 남아 있다. |
| [L6 데이터 이동](#l6) | 비동기 DMA, 입력 재사용, 패널 멀티캐스트, 디스크립터 중복 제거 | 인덱스와 블록 포인터 기반 전송은 유효 바이트를 센다. 요청 병합과 버스트 선택이 남아 있다. |
| [L7 실행 스케줄링](#l7) | 프리페치 거리 탐색, VPU 재배치, 출력 중첩 | 여러 유닛에 걸친 명령 재배치와 불필요한 동기화 제거가 남아 있다. |
| [L8 하드웨어 매핑](#l8) | 출력·가중치 고정 PE 배열, 물리 코어 배치, 라우팅, DMA 동기화 ID | 데이터플로 자동 선택, 다중 HBM 포트와 유한한 동기화 자원 배정이 남아 있다. |
| [L9 명령어 선택](#l9) | 공통 ISA의 DMA·MXU·VPU·제어 명령 생성 | 표준 행렬곱의 명령 수가 K 타일 수에 비례한다. |
| [L10 기계어 최적화](#l10) | 벡터 VLIW 번들, 주소 충돌 검증, 타일 루프와 분기 | 레지스터 수와 명령 용량을 검사한다. 한도에 맞춘 재할당·스필은 없다. |
| [L11 런타임](#l11) | JIT 커널 캐시, 바이너리 독립 실행, 프로파일링 | 모델 중간 버퍼 풀과 요청 간 가중치 상주를 지원하지 않는다. |

### NPU 전용 패스의 기능별 집계

| 계층 | 구현 | 부분 구현 | 미구현 |
|---|---:|---:|---:|
| [L3](#l3) | 9 | 0 | 0 |
| [L4](#l4) | 10 | 0 | 0 |
| [L5](#l5) | 3 | 4 | 2 |
| [L6](#l6) | 6 | 2 | 2 |
| [L7](#l7) | 6 | 4 | 1 |
| [L8](#l8) | 4 | 5 | 0 |

아래 상세표에서 **구현**은 명시한 대상에서 동작과 검증 경로가 있는 기능, **부분 구현**은 결정의 일부만 처리하는 기능,
**미구현**은 해당 변환이나 자원 모델이 없는 기능이다. L3·L4의 집계는 정적 FP32 행렬곱과 벡터에 한정한다.
한 기능이 여러 계층에 걸치므로 항목 수를 합산해 전체 완성률로 환산하지 않는다.

## 프런트엔드와 모델 변환

<a id="l0"></a>
### L0. 입력 경로와 지원 범위

| 진입점 | 변환 및 실행 범위 |
|---|---|
| [`mt.compile_torch`, `mt.npu_backend`](../minitriton/npu/frontends.py) | 모듈 또는 `ExportedProgram`의 FX 그래프를 Torch-MLIR과 Linalg로 변환한다. 비어 있지 않은 1~4차원 정적 크기의 연속 CPU 텐서를 받는다. 입력과 가중치의 형상 및 자료형을 검사한다. |
| [`mt.DSLBackend`](../minitriton/npu/frontends.py) | 같은 Torch-MLIR 그래프에서 [실행 가능한 DSL](../minitriton/conversion/linalg_to_dsl.py)을 만들고 기존 DSL 파서와 TTIR 패스를 거쳐 바이너리를 연결한다. [재실행 및 소스 편집 테스트](../tests/frontend/test_torch_dsl.py)에서 두 실행 경로를 PyTorch와 대조한다. |
| [`@mt.jit`](../minitriton/compiler.py) | Python AST → TTIR → 단일 커널. 일반 벡터에는 런타임 길이를 줄 수 있다. 전체 행렬의 `dot`과 표준 타일 루프는 공통 행렬곱 패스를 사용한다. 여러 전체 행렬곱을 연결하는 모델은 PyTorch 경로가 맡는다. |
| [`load_tile`과 `store_tile`](../minitriton/conversion/tile_program.py) | 일반 GEMM으로 인식되지 않는 명시적 타일 프로그램은 MLIR의 `scf.for`·`scf.if`와 [타일 할당 패스](../minitriton/npu/mlir/TileLowering.cpp)를 거친다. 여러 누산기와 출력을 지원한다. |
| [`mt.compile_npu_matmul`](../minitriton/npu/matmul_npu.py) | 프런트엔드 없이 `npu.matmul`에서 시작한다. 모델·DSL의 표준 행렬곱과 같은 타일 선택, 배치, DMA 파이프라인을 실행한다. |

[빌드](../README.md#설치와-검증)는 LLVM/MLIR 20.1.2에 Torch-MLIR과 NPU 패스를 맞춘다.
[Python 바인딩](../minitriton/npu/mlir/Bindings.cpp)은 검증된 Linalg 모듈을 같은 컨텍스트에서 복제해 C++ 패스에 넘긴다.
[`npu-opt`와 Python 검증기](../tests/compiler/test_npu_dialect.py)는 같은 dialect를 사용한다.
[프런트엔드 테스트](../tests/frontend/test_minitriton_frontends.py)는 모듈 전달과 두 입력 경로의 스케줄 일치를 확인한다.

<a id="stride"></a>
**주소식과 마스크**를 [TTIR에서 검사](../minitriton/conversion/addressing.py)한다. 연속 블록과 공통 길이 조건을 만족하면 기존 벡터 DMA를 사용한다.
간격 2, 역순, 간접 인덱스, 서로 다른 읽기·쓰기 마스크는 [인덱스별 접근](../mininpu/native/Indexed.h)으로 실행한다.
[회귀 테스트](../tests/frontend/test_dsl_memory.py)는 아래 사례가 `[0, 2, 4, 6, 8, 10, 12, 14]`를 반환하는지 바이너리 재실행까지 확인한다.

<details>
<summary>원소 간격 2로 읽고 연속 위치에 저장하는 예제</summary>

DSL이 함수 소스를 읽을 수 있도록 아래 코드를 Python 파일에 저장해 실행한다.

```python
import numpy as np
import minitriton as mt

@mt.jit
def stride_kernel(x, out, n, BLOCK: mt.constexpr):
    i = mt.program_id(0) * BLOCK + mt.arange(0, BLOCK)
    value = mt.load(x + 2 * i, mask=i < n, other=0.0)
    mt.store(out + i, value, mask=i < n)

x = np.arange(16, dtype=np.float32)
out = np.full(8, np.nan, dtype=np.float32)
stride_kernel[1](x, out, 8, BLOCK=8)
np.testing.assert_array_equal(out, x[::2])
```

</details>

<a id="l1"></a>
### L1. 그래프 최적화

[Linalg 패스](../minitriton/ir/linalg.py)는 정규화, 공통 부분식 제거와 원소별 연산 융합을 수행한다.
[모델 패스](../minitriton/npu/mlir/Graph.cpp)는 한 함수의 SSA 연결을 유지하며 표준 GEMM을 `npu.matmul`로 바꾼다.
예를 들어 `h = x @ w`에서 `relu(h + b)`만 반환하면 후처리를 융합할 수 있다. `h`도 반환하면 원본 보존을 위해 후처리를 분리한다.
[모델 테스트](../tests/frontend/test_torch_graph.py)는 분기·합류, 파라미터·버퍼, 공유 값과 중첩 출력을 검증한다.

<a id="l2"></a>
### L2. 텐서와 연산자

[연산별 비교 도구](../examples/torch_op_parity.py)는 공개 DSL 심벌 123개를 텐서 함수 100개,
커널 전용 API 16개, 자료형·컴파일 상수 7개로 분류한다.
[회귀 테스트](../tests/frontend/test_torch_op_parity.py)는 각 텐서 함수에 대해 독립적인 DSL 식과
두 `torch.compile` 백엔드를 PyTorch 기본 실행과 비교한다. 각 함수의 대표 입력에서 형상·자료형·값을 검사하고
인덱스는 DSL의 int32를 명시적으로 int64로 변환한다.

- [정렬과 선택](../tests/frontend/test_torch_order.py)은 TopK·Sort·Argsort의 값과 위치를 보존한다. 동점은 원래 순서로 처리한다. `sorted=False`인 TopK는 선택한 위치 순으로 반환한다.
- [인덱싱](../tests/frontend/test_torch_indexing.py)은 Gather, 함수형 Scatter와 Index Select를 지원한다. 첫 축의 조회는 선택된 행을 DMA로 가져온다.
- [누적 연산](../tests/frontend/test_torch_scan.py)은 합·곱·최대·최소에 `SCAN`을 사용한다. 누적 극값의 위치는 동점에서 마지막 원소를 가리킨다. 같은 축을 앞뒤로 뒤집는 값 스캔과 항등원을 덧붙인 배타적 스캔 패턴도 인식한다.
- [결합과 분할](../tests/frontend/test_torch_slicing.py)은 Cat, Stack, Split과 슬라이스를 타일 주소로 변환한다. 분할 결과를 일부만 읽을 때는 나머지 출력 버퍼를 만들지 않는다.
- [수학과 활성화](../minitriton/npu/mlir/TorchMath.cpp)는 원소별 연산을 Linalg 영역에 남겨 융합한다. [정밀도와 경계값](../tests/frontend/test_torch_math.py)은 GELU 두 방식, Softplus, Mish, 짝수 반올림, 부호 비트와 NaN·무한대 마스크를 포함한다.

- **모델**은 부동소수점 행렬곱과 배치 행렬곱, 열·행·배치·헤드 브로드캐스트, 원소별 산술과 활성화, 축별 합·곱·평균·최댓값·최솟값, 뷰와 축 순열을 지원한다. 뷰는 원본 버퍼를 참조하고 [다차원 타일 변환](../minitriton/conversion/linalg_tiles.py)은 축 순열과 부분 브로드캐스트에 필요한 주소를 계산한다. [단일 토큰과 Softmax 테스트](../tests/frontend/test_torch_transformer.py)는 크기 1인 축의 인덱싱과 최댓값을 먼저 빼는 정규화를 검증한다. 배치 행렬곱은 원소별 융합 전에 `npu.batch_matmul`로 보존하고 [MXU 타일 변환](../minitriton/conversion/batch.py)을 공유한다. [Torch 커널 선택](../minitriton/npu/mlir/TorchKernels.cpp)은 임의 축 축약을 선택한다. 연속하지 않은 여러 축도 하나의 타일로 읽고, 최댓값과 최솟값의 인덱스는 int64로 반환한다.
- **자료형**은 입력부터 뷰, 커널별 입출력과 저장한 DSL의 `INPUT_DTYPES`까지 추적한다. FP16·BF16 행렬곱, 평균, Softmax와 RMSNorm은 FP32로 계산한다. 정수 산술과 축별 합·곱·최댓값·최솟값은 정수 레인을 사용한다. [정밀도 테스트](../tests/frontend/test_torch_precision.py)는 int32·int64 인덱스의 임베딩을 `DMA.GATHER`로 실행하고 선택된 행의 HBM 전송량과 범위 검사를 확인한다.
- **Transformer** 변환은 [Torch MLIR 패스](../minitriton/npu/mlir/Torch.cpp)에서 RMSNorm의 정규화 축을 한 행으로 묶고, `dropout_p=0`인 SDPA를 두 배치 행렬곱과 행 단위 Softmax로 내린다. 인과 마스크는 프로그램의 행 번호와 열 인덱스로 계산한다. 불리언·가산 마스크로 전부 가린 행의 가중치는 0이다. GQA의 K·V 헤드 반복과 점수·확률 행렬은 중간 버퍼를 사용한다. [디코더 예제](../examples/torch_transformer.py)는 int64 토큰에서 BF16 로짓까지 실행한다.
- **DSL**은 [TTIR 상수 접기·FMA 융합·CSE·DCE](../minitriton/passes/ttir.py), [행 단위 축약과 softmax](../tests/frontend/test_dsl_pipeline.py), 비교·선택 및 초월함수를 지원한다. 단일 출력의 연속 FP32 벡터는 VLIW 경로를 사용한다. [DSL 타일 경로](../minitriton/conversion/tile_program.py)는 다중 출력, 축별 축약, top-k, 스캔, 배치 행렬곱, 임베딩과 원자 연산도 실행한다.
- **명시적 타일**로 [FlashAttention](../examples/flash_attention.py), [SwiGLU·RMSNorm·LayerNorm과 다중 출력](../tests/frontend/test_dsl_extensions_and_l5_l8.py)을 검증했다. 타일 경계 처리와 연산 순서는 커널 작성자가 결정한다.

<a id="phases"></a>
## NPU 최적화 P1~P6에서 달라진 점과 이후의 통합

P1~P6는 `a8779c9` 이후 `63f251d`까지 진행한 개발 단계다. 이후에 추가한 정책과 공통 ISA의 현재 동작은 아래 계층별 상세표에서 다룬다.

| 단계와 관련 계층 | 컴파일러와 튜너가 결정하는 내용 | 시뮬레이터와 프로파일러가 확인하는 내용 | 회귀 테스트 |
|---|---|---|---|
| P1 이벤트 엔진 · 공통 | 기존 행렬곱·벡터 실행 경로에 공통 이벤트 기록을 연결한다. | 발행, 자원 점유, 결과 준비 시점을 구분하고 기존 L3·L4 설정의 사이클을 비교한다. | [이벤트](../tests/timing/test_npu_events.py) |
| P2 SRAM 뱅크와 포트 · L5 | VMEM 한도 내에서 행렬 B의 시작 주소와 벡터 슬롯 간격을 고른다. | 뱅크별 읽기·쓰기 포트 수에 따른 지연과 패딩 효과를 계산한다. | [SRAM](../tests/hardware/test_npu_sram.py) |
| P3 입력 DMA와 재사용 · L4·L6·L8 | VMEM에 유지할 입력과 타일 순회 순서를 정하고 K축 슬롯을 확보한다. | 먼저 비는 채널에 요청을 배정한다. 큐가 가득 찬 시간과 재사용으로 생략한 전송량을 집계한다. | [DMA](../tests/hardware/test_npu_dma.py) |
| P4 출력 파이프라인 · L4·L7 | 출력 슬롯 수를 정하고 비동기 저장을 생성한다. 저장 완료 전 누산기 재사용을 검사한다. | 서로 다른 타일의 행렬곱, 후처리, 저장이 겹치는 구간과 슬롯 대기를 계산한다. | [출력](../tests/hardware/test_npu_output_pipeline.py) |
| P5 물리 코어와 메시 · L8 | 번호순, 메모리 인접순, 홀수 행 역순 배치의 비용을 비교한다. | 공유 HBM 포트와 방향별 메시 링크를 요청 도착 순으로 배정하고 경합 시간을 집계한다. | [패브릭](../tests/hardware/test_npu_fabric.py) |
| P6 프로파일링과 자동 튜닝 · 공통·L3 | MLIR 비용 순위 상위 N개를 실행하고 NumPy로 출력을 검증한 뒤 실행 사이클로 다시 순위를 매긴다. | 자원별 점유율, 대기, 연산과 전송의 중첩 시간, 예측 오차를 HTML 보고서에 표시한다. | [프로파일러](../tests/profiler/test_npu_profile.py) |

**P6 이후**에는 모델·DSL의 표준 연산을 공통 패스에 연결하고, 벡터·행렬곱·복합 타일·모델의 실행 형식을
[MiniNPU v1](../mininpu/isa.py)으로 통합했다. 행렬곱 후보 평가와 바이너리 실행은 이제 같은
[C++ 시간 모델](../mininpu/native/MatrixEngine.h)을 사용한다. 후보 평가는 데이터 없이 명령의 비용을 계산하고,
실행은 바이너리를 디코딩해 각 버퍼에 지정된 자료형으로 데이터를 읽고 쓴다.

<a id="l3"></a>
## L3. 타일링과 병렬화

행렬곱 `A[M,K] × B[K,N] → C[M,N]`에서 `BM × BN`은 출력 타일 크기, `BK`는 한 번에 누산하는 K축 길이다.

| 기능 | 상태 | 현재 동작과 남은 작업 |
|---|---|---|
| 2D 타일링 | 구현 | BM과 BN을 정하고 시뮬레이터에서 M, N 출력 타일을 순회한다. |
| K축 타일링 | 구현 | BK 단위로 나누고 각 구간에서 순서대로 누산한다. |
| 타일 크기 선택 | 구현 | [비용 모델](#cost-model)로 합법적인 후보의 사이클을 비교한다. 명시한 타일은 고정한다. |
| 경계 처리 | 구현 | `tail_policy="pad"`로 0 패딩하거나 `"shrink"`로 M, N, K 경계의 유효 크기만 처리한다. |
| 계층별 타일링 | 구현 | 여러 출력 타일이 공유하는 전체 K축 입력 패널, 코어별 VMEM 타일, 데이터플로별 MXU 조각으로 나눈다. |
| 공간 분할 | 구현 | 각 출력 타일을 하나 이상의 논리 코어에 배정하고 코어별 VMEM과 시계를 사용한다. |
| Split-K | 구현 | 연속된 K 구간을 여러 코어에 나눠 주고 `npu.reduce`로 합산한다. 부분합 전송 및 VPU 덧셈 비용을 반영한다. |
| 부하 균형 | 구현 | 순환 배정과 긴 작업부터 배정하는 방식의 완료 시간을 비교한다. 여러 코어에서 입력 상주와 `split_k=1`을 쓰면 같은 패널을 같은 코어에 고정하는 `panel_affinity`도 비교한다. |
| 실행 기반 자동 튜닝 | 구현 | `autotune=True`로 전체 후보를, `autotune_top_k=N`으로 정적 상위 N개를 실행한다. 출력을 검증하고 총 사이클로 선택한다. |

[`MatMulHints`](../minitriton/npu/matmul_npu.py)로 탐색 범위 밖의 타일도 제안할 수 있다.
최저 예상 사이클에서 `slack_percent` 이내인 합법적 후보끼리 우선순위를 조정한다.
기본 허용폭은 5%다. 명시적으로 고정한 타일·슬롯이나 용량 제약은 그대로 유지한다.
[DSL 정책과 패널 배정 테스트](../tests/frontend/test_dsl_pipeline.py), [타일 선택](../minitriton/npu/mlir/MatmulCost.h),
[파이프라인 생성](../minitriton/npu/mlir/NPU.cpp), [회귀 테스트](../tests/compiler/test_npu_tiling.py)와 [비교 결과](#l3-results)를 참고한다.

<a id="l4"></a>
## L4. 메모리 계층과 버퍼 수명

벡터는 정적 FP32 단일 출력 그래프에서 한 값이 여러 연산으로 갈라졌다가 합쳐지는 경우를 포함한다.
행렬곱은 입력 패널, 코어별 입력 링, 누산기와 후처리 버퍼를 다룬다.
[명시적 타일](../minitriton/npu/mlir/TileLowering.cpp)은 루프 안에서 참조하는 외부 값과 반복 간에 넘기는 누산기를 구분해 VMEM에 배치한다.
가변 크기 텐서의 범용 배치, 행렬 누산기나 명시적 타일의 HBM 스필은 지원하지 않는다.

| 기능 | 상태 | 현재 동작 |
|---|---|---|
| 정적 메모리 할당 | 구현 | 행렬 입력 링과 누산기, 벡터 슬롯과 스필 영역의 바이트 오프셋을 컴파일 시 결정한다. |
| 다중 버퍼링 | 구현 | 행렬 입력 링과 벡터 DMA의 읽기·쓰기 영역을 분리한다. 벡터 복사는 저장 완료까지 최대 세 타일이 동시에 살아 있다. |
| 용량 검증 | 구현 | VMEM과 공유 SRAM 용량, 스필 영역의 경계, 정렬과 동시 사용 주소의 중복을 검증한다. |
| 버퍼 재사용 | 구현 | 입력 상주 없이 출력 1슬롯을 쓸 때 누산 후 입력 링을 bias에 재사용한다. 벡터는 마지막 소비 뒤 VMEM과 HBM 임시 영역을 재사용한다. |
| 수명 분석 | 구현 | 모든 SSA 사용과 비동기 DMA 완료 시점을 반영한다. VPU 입력의 마지막 읽기와 결과 쓰기를 구분한다. |
| 버퍼화 | 구현 | 텐서와 각 피연산자를 실제 버퍼 위치에 대응시킨다. 스필한 값은 별도의 HBM 버퍼를 가리키는 SSA 값으로 연결한다. |
| 메모리 공간 선택 | 구현 | 행렬곱은 HBM 직접 전송, A만 공유, B만 공유, 둘 다 공유를 비교한다. 입력 링과 누산기는 코어별 VMEM에 둔다. |
| 메모리 승격 | 구현 | 출력 타일 간 입력 재사용, 패널 적재와 그룹 대기 비용을 포함한 예상 완료 시간으로 승격을 결정한다. |
| 스필 관리 | 구현 | 벡터 VMEM 부족 시 입력 주소 재사용과 직렬 실행을 시도하고, 다음 사용 거리와 전송 횟수에 따라 입력 재전송 또는 중간값 저장·복원을 선택한다. |
| 단편화 최소화 | 구현 | 동일 크기 벡터에 가장 낮은 빈 슬롯을 배정하고 마지막 슬롯 뒤의 패딩을 제거한다. 정렬에 쓰인 바이트를 별도로 기록한다. |

[수명 계산](../minitriton/npu/mlir/VectorMemory.h), [할당과 스필](../minitriton/npu/mlir/VectorMemory.cpp),
[주소 검증](../minitriton/npu/mlir/NPUOps.cpp), [행렬 입력 배치](../minitriton/npu/mlir/MatmulCost.h),
[회귀 테스트](../tests/hardware/test_npu_memory.py)와 [비교 결과](#l4-results)를 확인할 수 있다.

<a id="l5"></a>
## L5. 데이터 레이아웃

| 기능 | 상태 | 현재 동작과 남은 작업 |
|---|---|---|
| XOR 스위즐 | 구현 | A/B 타일별 변환 폭을 결정하고 VMEM 쓰기와 읽기에 동일한 주소 변환을 적용한다. 패킹된 B는 XOR을 끈다. |
| 뱅크 충돌 분석 | 부분 구현 | `sram`으로 뱅크 수, 포트 수와 동시 접근 폭을 지정한다. 행렬곱은 첫 열 읽기와 첫 행 쓰기를 표본으로 쓰며 패킹된 B의 충돌 비용은 0으로 가정한다. |
| 메모리 정렬 | 부분 구현 | 벡터와 명시적 타일은 64바이트 경계에 배치한다. 표준 행렬곱 버퍼는 4바이트 정렬을 검사한다. |
| 뱅크를 고려한 할당 | 구현 | MLIR이 VMEM 한도 안에서 행렬 B 시작 패딩과 벡터 슬롯 간격을 고른다. |
| 레이아웃 변환 | 부분 구현 | 모델의 2D 전치를 별도 `DMA.LD.2D → TRANSPOSE → DMA.ST.2D` 단계로 실행한다. 연산마다 물리 레이아웃을 자동 선택하지 않는다. |
| B 타일 패킹 | 구현 | `weight_packing=True`면 호스트가 B의 경계를 패딩하고 BK×BN 타일 순서로 재배열한다. `"auto"`는 패킹 유무를 비교한다. |
| 가중치 사전 패킹 | 부분 구현 | 매 실행의 입력 바인딩에서 패킹한다. 패킹 시간은 후보 비용에서 빠지며, 요청 간 패킹 결과를 캐시하지 않는다. |
| 레이아웃 전파 | 미구현 | 인접 연산이 같은 물리 레이아웃을 공유하도록 결정해야 한다. |
| 레이아웃 변환 제거 | 미구현 | 중복 재배열을 제거하거나 생산자가 소비자의 레이아웃으로 직접 쓰게 해야 한다. |

[뱅크 비용](../mininpu/native/BankLayout.h), [전치 단계](../minitriton/conversion/linalg_graph.py), [호스트 패킹](../mininpu/machine.py),
[주소별 검증](../tests/hardware/test_npu_sram.py)과 [정책별 비교](#policy-results)를 참고한다.

<a id="l6"></a>
## L6. 데이터 이동

| 기능 | 상태 | 현재 동작과 남은 작업 |
|---|---|---|
| 비동기 입력 DMA | 구현 | 행렬 A/B 타일 쌍의 전송을 발행하고 `!npu.token`을 반환한다. |
| DMA 대기 | 구현 | `npu.wait`가 토큰을 받아 MXU가 사용할 두 타일을 반환한다. |
| 프리페치 | 구현 | `prefetch_distance`로 K 타일을 얼마나 앞서 요청할지 정한다. 입력 슬롯 S개에서 기본값과 상한은 S−1이다. |
| 2D DMA | 부분 구현 | 블록 포인터의 다차원 간격·경계와 타일별 유효 영역을 처리한다. 반복 패턴을 합쳐 DMA 요청 수를 줄이는 최적화가 남아 있다. |
| 데이터 재사용 | 부분 구현 | GEMM에서는 C 누산기를 유지하고 bias와 ReLU를 적용한 뒤 결과만 저장한다. 모델의 다음 커널로 타일을 직접 넘기지는 않는다. |
| DMA 요청 병합 | 미구현 | 인접한 작은 전송을 분석해 하나의 큰 요청으로 묶어야 한다. |
| 버스트 최적화 | 미구현 | 시작 비용, 정렬, 대역폭을 고려해 전송 크기를 선택해야 한다. |
| 출력 타일 간 입력 재사용 | 구현 | 그룹 전체의 공유 SRAM 승격과 독립적으로 같은 코어의 VMEM에 A 또는 B를 유지한다. 패널과 K 타일이 일치하면 해당 전송을 건너뛴다. |
| DMA 디스크립터 최적화 | 구현 | `kernel.dma_descriptors`에 방향·주소·크기·간격·위상·동기화 ID가 같은 전송을 합쳐 `reuse_count`를 기록한다. ISA 인코더도 동일한 명령 디스크립터를 한 번만 저장한다. |
| 패널 멀티캐스트 | 구현 | `multicast=True`면 코어 수만큼 묶은 출력 작업에서 중복된 A/B 패널을 공유한다. 복수 코어, `split_k=1`에서 가능하며 양쪽 입력을 모두 공유 SRAM에 올린 경우는 제외한다. |

같은 행의 출력 타일이 A를 공유할 때 `memory_policy="shared_a"`는 그룹마다 A 전체 패널을 공유 SRAM에 한 번 적재한다.
`input_reuse="a"`는 코어별 VMEM에 남은 A를 다시 쓴다. `multicast="auto"`는 같은 작업 묶음에서 중복 HBM 읽기를
줄일 수 있는지 비교한다. 절약한 바이트는 `multicast_saved_bytes`에 기록한다.

[DMA 연산 정의](../minitriton/npu/mlir/NPUOps.td), [전송 계획](../minitriton/npu/matmul_npu.py),
[ISA 생성](../minitriton/npu/codegen.py)과 [실행 시 DMA 처리](../mininpu/native/Memory.h)를 참고한다.

<a id="l7"></a>
## L7. 실행 스케줄링

| 기능 | 상태 | 현재 동작과 남은 작업 |
|---|---|---|
| 소프트웨어 파이프라이닝 | 구현 | K축 전송 준비, 반복 중 발행과 대기, 마지막 타일 소비까지 명령 순서를 생성한다. |
| 이중·삼중 버퍼 스케줄 | 구현 | K 타일 번호를 슬롯 수로 나눈 나머지로 슬롯을 순환한다. 벡터는 DMA와 VPU를 겹쳐 실행하며 VMEM 부족 시 직렬 실행할 수 있다. |
| 입력 DMA와 연산 중첩 | 구현 | 다음 입력 타일을 전송하는 동안 현재 타일의 MXU 연산을 진행할 수 있다. |
| 의존성 분석 | 부분 구현 | DMA 토큰, 대기 결과, 누산기 SSA 연결로 정해진 패턴의 실행 순서를 검사한다. |
| 충돌 검증 | 부분 구현 | 소비 전 슬롯 덮어쓰기, VMEM 영역 중복, 벡터 번들의 실행 유닛 간 주소 충돌을 검사한다. |
| 프리페치 거리 선택 | 구현 | `prefetch_distance="auto"`는 입력 슬롯 수 S를 고정해도 0부터 S−1까지 비교한다. 0이면 현재 타일만 발행한다. |
| MXU와 VPU 중첩 | 구현 | 출력 슬롯이 여러 개면 이전 출력의 VPU 후처리 중 다음 타일의 MXU 연산을 시작할 수 있다. |
| 행렬 출력 DMA 중첩 | 구현 | 비동기 저장을 발행하고 같은 누산기 슬롯을 다시 사용할 때까지 저장 완료를 기다릴 수 있다. |
| 불필요한 동기화 제거 | 미구현 | 의존성을 분석해 중복 대기와 배리어를 제거하는 패스가 필요하다. |
| 자원 기반 스케줄링 | 부분 구현 | 입력 DMA 채널과 큐 깊이, 포트 및 링크 사용량을 비용에 반영한다. 스케줄 탐색은 정해진 파이프라인 패턴에 한정된다. |
| 명령 재배치 | 부분 구현 | `reorder_vpu=True`는 벡터 타일 안에서 SSA 의존성을 보존하며 중간값을 많이 쓰는 하위 식부터 계산한다. DMA·MXU를 포함한 일반 재배치는 없다. |

[행렬 파이프라인](../minitriton/npu/mlir/NPU.cpp), [거리 탐색](../minitriton/npu/mlir/MatmulCost.h),
[벡터 재배치](../minitriton/npu/mlir/VectorMemory.cpp)와 [번들 충돌 검사](../minitriton/npu/passes.py)를 참고한다.

<a id="l8"></a>
## L8. 하드웨어 매핑

| 기능 | 상태 | 현재 동작과 남은 작업 |
|---|---|---|
| 물리 SRAM 주소 배치 | 구현 | 가상 코어의 VMEM 안에서 버퍼별 바이트 주소를 확정하고 범위를 검증한다. |
| 물리 뱅크 매핑 | 부분 구현 | FP32 주소를 뱅크 수로 나눈 나머지와 XOR 변환을 쓴다. 버퍼별 뱅크와 포트를 독립적으로 배정하지 않는다. |
| 코어 배치 | 구현 | 논리 코어를 메시의 물리 ID에 대응시킨다. 번호순, 메모리에서 가까운 순, 홀수 행 역순을 비교한다. |
| 연산 요소(PE) 매핑 | 구현 | [D×D 배열](../mininpu/native/PEArray.h)의 각 PE가 매 사이클 이웃에서 입력이나 부분합을 받아 FP32 MAC을 수행한다. 마지막 조각에서 비는 PE와 전달 지연을 집계한다. |
| 데이터플로 선택 | 부분 구현 | `pe_dataflow`로 출력 고정 또는 가중치 고정을 지정하면 [MLIR 비용 모델](../minitriton/npu/mlir/MatmulCost.h)이 그 방식에 맞춰 타일을 평가한다. 데이터플로 자체를 자동 선택하지 않는다. |
| 칩 내부 네트워크(NoC) 라우팅 | 부분 구현 | `fabric`에서 `noc_routing="auto"`는 XY·YX·적응형을 비교한다. 적응형은 패킷 진입 시 XY와 YX 중 하나를 고른다. 단일 HBM 포트와 방향별 링크를 모델링한다. |
| DMA 채널 배정 | 부분 구현 | 코어별 복수 입력 채널 중 먼저 비는 채널에 요청을 배정한다. 채널별 고정 배치 탐색은 없다. |
| 하드웨어 동기화 자원 배정 | 부분 구현 | 입력 DMA와 대기에 `sync_id = K 타일 번호 % 입력 슬롯 수`를 부여하고 중복·불일치를 거부한다. 장치 전체에서 유한한 이벤트 ID를 배분하지 않는다. |
| 가상 NPU 디스크립터 생성 | 구현 | MiniNPU v1 명령에 VMEM 주소와 토큰을 넣고 전송 형태·좌표·피치를 디스크립터로 인코딩한다. 실물 장치의 명령 형식은 지원하지 않는다. |

[검증기](../minitriton/npu/mlir/NPUOps.cpp)는 주소, 물리 코어 배치와 동기화 ID를 검사한다.
[시간 모델](../mininpu/native/Timing.h)은 기본적으로 공유 HBM과 링크를 도착 순서대로 배정한다. [경합 조합 테스트](../tests/timing/test_npu_contention.py)는 같은 칩과 바이너리로 HBM, NoC, SRAM 뱅크와 포트 경합을 개별 제어한다.
[회귀 테스트](../tests/frontend/test_dsl_extensions_and_l5_l8.py)의 K=128, BK=16, 입력 2슬롯에서는
K 타일 8개에 대해 A 2개, B 2개, C 1개로 총 5개의 전송 설정을 얻는다. 이는 `kernel.dma_descriptors`의 개수다.
바이너리의 디스크립터 표는 K 좌표 등을 포함한 명령별 속성을 기준으로 별도로 중복을 제거한다.

## 코드 생성과 실행

<a id="l9"></a>
### L9. 명령어 선택

[표준 커널 인코더](../minitriton/npu/codegen.py)는 행렬곱을 입력 DMA·대기, MXU 누산, 선택적 Split-K 합산,
후처리와 저장으로 변환한다. 벡터는 VMEM 주소와 즉시값을 사용하는 VPU 명령으로 변환한다.
[명시적 타일](../minitriton/conversion/tile_program.py)은 같은 ISA의 연산과 루프·분기로 복합 커널을 표현한다.
FlashAttention 전용 명령은 없다.

<a id="l10"></a>
### L10. 기계어 최적화와 검증

벡터는 DMA와 VPU를 VLIW 번들로 묶고 `SYNC.BARRIER`로 구분한다.
[ISA 검증기](../mininpu/isa.py)는 바이너리 길이·명령·분기·루프와 연결된 모델의 엔트리 범위를 확인한다.
[실행기](../mininpu/native/Machine.cpp)는 대기 전 읽기, 출력 슬롯 조기 재사용 등 실행 중 충돌을 검출한다.
명시적 타일의 스칼라 값에는 순서대로 레지스터 번호를 부여한다. `register_file.scalar_registers`, `control.instruction_capacity`와 `control.loop_stack_depth`가 양수이면 한도를 검사한다.
[VPU 실행 유닛](npu_hardware_spec.md#vpu)별 처리 시간과 스칼라·분기·루프 지연을 설정할 수 있다. [VPU 발행기](../mininpu/native/VectorPipeline.h)는 유닛별 발행 간격과 VMEM 주소 의존성을 검사하고 코어당 기본 2개까지 순서대로 동시 발행한다. 실행 옵션으로 같은 구간의 비순차 발행과 벡터 레지스터 전달을 켤 수 있다.

표준 행렬곱은 K 루프를 펼친다. `mt.compile_npu_matmul(32, 32, K)`의 기본 설정은 타일 `32×32×16`, 입력 2슬롯,
XOR, 단일 코어, 후처리 없음이다. 명령 수는 `len(mininpu.Program.decode(kernel.binary).code)`,
헤더와 메타데이터를 포함한 전체 크기는 `len(kernel.binary)`로 확인한다.

| K | K 타일 수 | 정적 명령 수 | 바이너리 (B) |
|---:|---:|---:|---:|
| 128 | 8 | 28 | 7,482 |
| 512 | 32 | 100 | 22,116 |
| 2,048 | 128 | 388 | 80,828 |

[명시적 타일의 온라인 softmax 테스트](../tests/correctness/test_isa.py)는 ISA 루프를 사용해 N=128과 8,192에서 정적 명령 수와 VMEM 사용량이 같다.

<a id="l11"></a>
### L11. 런타임과 독립 실행

[`@mt.jit` 캐시](../minitriton/compiler.py)는 함수별로 인자 명세, 컴파일 상수, 타깃, 정책과 버퍼 재사용 옵션을 키로 쓴다.
[모델 연결기](../minitriton/conversion/linalg_graph.py)는 커널과 SSA 입출력을 한 바이너리에 담는다.
[런타임](../mininpu/machine.py)은 각 단계를 순서대로 실행하고 마지막 사용이 끝난 중간 배열을 해제한다.
서로 다른 단계의 VMEM을 공유하거나 요청을 비동기로 배치하지 않는다.

[`mininpu` 명령행 도구](../mininpu/__main__.py)는 컴파일러 없이 바이너리를 디스어셈블·재조립·실행할 수 있다.
같은 바이너리의 하드웨어 설정을 바꿔 실행하면 [C++ 인터프리터](../mininpu/native/Machine.cpp)가 명령에 따라 시간을 다시 계산한다.

<a id="validation"></a>
## 검증 방법과 결과

`check_bits=True`를 지정하면 [정수 기반 참조 실행기](../mininpu/_replay.py)가 같은 명령 순서와 반올림 규칙으로 중간 결과와 최종 출력의 비트를 검증한다.
PE는 기본적으로 곱셈과 덧셈을 따로 반올림하고 `pe_mac="fma"`에서는 한 번 반올림한다. `exp`, `log` 등 참조 규칙이 없는 명령은 검증을 중단한다.
[수치 회귀 테스트](../tests/correctness/test_bit_exact.py)는
PE의 반올림 위치와 K 누산 순서, FP16·BF16 변환, 중간 결과 및 출력의 1비트 오류 검출을 확인한다.

저장소 루트에서 [설치와 빌드](../README.md#설치와-검증)를 마친 뒤 실행한다. Python 3.11.13과
CPU용 PyTorch 2.9.1에서 전체 테스트 **742개가 통과**했다. MXU 공급 하한, DMA 선인출과 벡터 발행·전달을 포함한다.
아래 명령은 전체 테스트와 개별 예제를 실행한다.

```bash
.venv/bin/python -m pytest -q --tb=short
.venv/bin/python -m examples.torch_op_parity
.venv/bin/python -m examples.torch_transformer
.venv/bin/python -m examples.dsl_ops
.venv/bin/python -m examples.npu_frontends
.venv/bin/python -m examples.npu_tiling
.venv/bin/python -m examples.npu_memory
.venv/bin/python -m examples.npu_profile
.venv/bin/python -m examples.npu_pe_array
.venv/bin/python -m examples.flash_attention
```

- [연산 비교](../examples/torch_op_parity.py)는 DSL, `mt.npu_backend`, `mt.DSLBackend()`가 각각 100개 중 100개를 통과했다. 정수와 불리언은 정확히 일치하고 부동소수점의 허용 오차는 `atol=2e-6`, `rtol=1e-5`다. 모든 인자 조합이나 동적 크기를 검사하지는 않는다.
- [BF16 디코더](../examples/torch_transformer.py)는 배치 2에서 5토큰과 1토큰을 각각 42개 커널로 실행했다. PyTorch 로짓과의 최대 절대 오차는 각각 0.0078125와 0이었다.
- [DSL 통합 예제](../examples/dsl_ops.py)는 FP16 테이블에서 10개 토큰을 조회해 배치 행렬곱과 GELU, top-k, 원자 갱신을 수행한다. VMEM은 3,648 B, HBM 읽기는 952 B, MAC은 1,280회다. 세 출력을 NumPy와 비교하고 바이너리 재실행으로 확인했다.
- [프로파일링](../examples/npu_profile.py)에서 `(M,N,K)=(65,96,83)`, 열 bias와 ReLU, 4코어로 9,576개 후보 중 정적 상위 12개를 실행했다. 사이클 모델에서 정적 1위는 3,282사이클, 실행 기준 1위는 3,169사이클이었다. 평균 절대 예측 오차는 20.70%였다. 벡터는 1,394사이클이 걸렸고 DMA와 VPU가 376사이클 겹쳤다.
- [FlashAttention 독립 실행](../examples/flash_attention.py)에서 Q는 17×32, K와 V는 49×32, BM=BN=16이다. 정적 명령 63개를 두 프로그램에서 총 322회 실행했다. 기본 사이클 모델에서 13,592사이클이 걸렸으며 NumPy 허용 오차를 만족하고 재조립한 바이트열이 원본과 일치했다.

<a id="pe-results"></a>
## L8 PE 배열 검증 결과

[`examples.npu_pe_array`](../examples/npu_pe_array.py)는 1코어, 8×8 배열, `(M,N,K)=(35,21,49)`,
`32×32×16` 타일, 입력 2슬롯, XOR, 경계 축소로 같은 FP32 입력을 비교한다. 세 설정 모두 36,015 MAC을 실행하고
HBM에서 15,092 B를 읽고 2,940 B를 쓴다. 가중치 적재와 채움·비움은 MXU 사이클에 포함된다.

| 설정 | MXU 계산 (cycle) | 가중치 적재 | 채움·비움 추가 | 유휴 PE 슬롯 | PE 가동률 | 총 시간 (interval) | 총 시간 (cycle) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 기본 처리량 모델 | 735 | — | — | — | — | 1,276 | 1,836 |
| 출력 고정 | 1,455 | 0 | 720 | 57,105 | 38.7% | 2,113 | 4,524 |
| 가중치 고정 | 1,533 | 294 | 504 | 62,097 | 36.7% | 2,191 | 3,487 |

**행렬 모양에 따라 유리한 방식이 달라진다.** 같은 8×8 배열에서 명령 하나로 `(32,8,8)`을 실행하면
출력 고정은 4조각에 88사이클, 가중치 고정은 1조각에 54사이클을 쓴다. `(8,8,32)`에서는
출력 고정이 1조각에 46사이클, 가중치 고정이 4조각에 120사이클이다. 이 비교는 뱅크 지연을 제외한 MXU 시간이다.

[PE 테스트](../tests/hardware/test_npu_pe_array.py)는 2×2 배열의 직접 계산,
Split-K, 비정방 경계, 패킹, 명시적 타일과 모델 연결을 검증한다. 4×4 배열과 `(17,14,19)`에서 두 방식별로
구간 모델로 108개씩 총 216개 후보를 실행했고, 예상 MXU 시간과 전체 사이클이 모두 실행 결과와 일치했다.

<a id="cost-model"></a>
## L3 비용 모델 검증 결과

[후보별 검증 테스트](../tests/compiler/test_npu_cost_model.py)는 기본 하드웨어 설정에서 각 입력마다 108개 후보를 개별 컴파일하고 시뮬레이션한다.
각 후보의 출력을 NumPy 기준값과 대조한 뒤 예상 사이클과 시뮬레이터의 총 사이클, 비용 항목, VMEM 사용량을 비교한다.
아래 기준 설정은 두 경우 모두 `32×32×16`, 3슬롯, XOR이다.

| 입력 (M, N, K) | 후처리 | 선택 타일 / 슬롯 / 배치 | 기준 → 선택 사이클 | 기준 → 선택 VMEM | 후보 최저 사이클 |
|---|---|---|---:|---:|---:|
| 64, 64, 128 | 없음 | 64×64×16 / 2 / XOR | 5,392 → 3,844 | 16,448 → 32,832 B | 3,844 |
| 77, 53, 85 | 열 bias + ReLU | 32×64×16 / 2 / XOR | 7,224 → 5,880 | 16,448 → 20,544 B | 5,880 |

두 입력에서 216개 후보 모두 예측 사이클이 시뮬레이터와 일치했고 최저 사이클 후보를 놓친 경우는 없었다.
힌트가 없는 기본 순위에서는 사이클이 같으면 VMEM 사용량이 작은 후보를 고른다. 예를 들어 두 번째 입력의 선택 타일은 3슬롯에서도 5,880사이클이지만 VMEM이 26,688 B 필요하다.

[공유 HBM·NoC 테스트](../tests/hardware/test_npu_fabric.py)는 4코어에서 물리 배치 3종, 파이프라인 깊이 3종,
K 분할 4종을 조합한 36개 후보를 모두 실행해 예측 순위와 대기 시간을 검증한다.
[4코어 Split-K 회귀 테스트](../tests/correctness/test_isa.py)의 `M=N=32, K=256`에서는 HBM 점유 시간이 1,088사이클,
요청별 HBM 대기 합계가 3,520사이클이고 마지막 저장이 끝나는 시각은 예측과 실행 모두 1,836사이클이다.

컴파일러와 시뮬레이터는 같은 가상 하드웨어 가정을 쓴다. 실제 NPU에서의 예측 정확도는 검증하지 않았다.

<a id="l3-results"></a>
## L3 타일링과 병렬화 검증 결과

[비교 예제](../examples/npu_tiling.py)를 `.venv/bin/python -m examples.npu_tiling`으로 실행한다.
아래는 후처리가 없는 FP32 행렬곱의 시뮬레이터 결과다. 타일은 `32×32×16`으로 고정했고 자동 튜닝을 제외하면 2슬롯, XOR이다.
예제는 모든 출력을 NumPy와 대조한다.

| M, N, K | 코어 | 정책 | 총 사이클 | 코어별 완료 시각 | HBM 읽기 바이트 |
|---|---:|---|---:|---|---:|
| 128, 40, 128 | 1 | 패딩 | 10,784 | 10,784 | 262,144 |
| 128, 40, 128 | 1 | 경계 축소 | 8,240 | 8,240 | 212,992 |
| 128, 40, 128 | 1 | 경계 축소 + 공유 SRAM 96 KiB | 7,876 | 7,876 | 86,016 |
| 128, 40, 128 | 2 | 경계 축소 + 순환 배정 | 5,492 | 5,492 / 3,832 | 212,992 |
| 128, 40, 128 | 2 | 경계 축소 + 부하 균형 | 4,780 | 4,552 / 4,780 | 212,992 |
| 32, 32, 512 | 4 | K 분할 없음 | 4,516 | 4,516 / 0 / 0 / 0 | 131,072 |
| 32, 32, 512 | 4 | K 4분할 | 2,860 | 2,860 / 2,632 / 2,632 / 2,632 | 131,072 |
| 32, 32, 512 | 4 | 자동 튜닝으로 K 3분할, 2슬롯, XOR 선택 | 2,630 | 2,630 / 2,402 / 2,402 / 0 | 131,072 |

첫 입력에서 N축의 두 번째 타일은 8열만 유효하다. 경계를 줄이면 유효 MAC 비율이 62.5%에서 100%가 된다.
두 번째 입력은 출력 타일이 하나다. 4분할 시 부분합 세 개를 전송하고 더하는 데 180사이클이 든다.
자동 튜닝은 분할 수 4가지, 슬롯 수 3가지, 배치 2가지의 조합 24개를 실행했다.
호스트에서 걸린 탐색 시간은 실행할 때마다 달라지며 예제에서 초 단위로 표시한다.

<a id="l4-results"></a>
## L4 메모리 관리 검증 결과

[실행 예제](../examples/npu_memory.py)를 `.venv/bin/python -m examples.npu_memory`로 실행한다.
벡터는 1,003개 원소를 두 블록에서 처리한다. 블록당 128원소짜리 하위 타일 4개를 사용하며 한 타일은 512바이트다.
예제에서 `base = x + 1`을 세 번 참조하므로 두 경로의 합을 계산한 뒤에도 `base`가 필요하다.

| VMEM 한도 (B) | 사용량 (B) | 실행 방식 | HBM 임시 공간 (B) | 스필 쓰기 / 읽기 (B) | 사이클 |
|---:|---:|---|---:|---:|---:|
| 8,192 | 3,392 | 뱅크 배치 패딩 320 B | 0 | 0 / 0 | 1,484 |
| 2,560 | 2,560 | 마지막으로 읽은 입력 주소까지 재사용 | 0 | 0 / 0 | 1,926 |
| 1,536 | 1,536 | 직렬 실행 | 0 | 0 / 0 | 2,404 |
| 1,024 | 1,024 | 직렬 실행과 스필 | 512 | 4,012 / 4,012 | 4,256 |

[전용 슬롯을 쓰는 기준 설정](../tests/hardware/test_npu_memory.py)은 6,144바이트를 사용한다.
1,024바이트 설정에서는 모든 타일이 같은 HBM 임시 공간을 차례로 쓴다.
마지막 타일은 유효한 107개 원소만 전송하므로 한 방향의 총 전송량은 `1,003 × 4 = 4,012`바이트다.

행렬곱은 `M=32, N=256, K=256`에 타일 `32×32×16`, 2슬롯, XOR, 단일 코어, 공유 SRAM 32 KiB, 뱅크당 읽기·쓰기 각 2포트를 사용한다. DMA 대역폭은 64 B/사이클로 고정했다.
A의 전체 K축 패널 하나를 N축 출력 타일 8개가 공유할 수 있다.
예제는 각 후보를 실행해 NumPy 출력, 예상 HBM 읽기와 총 사이클을 검증한다. 굵은 글씨가 자동 선택 결과다.

| HBM 대역폭 (B/사이클) | 입력 배치 | HBM 읽기 (B) | 총 사이클 |
|---:|---|---:|---:|
| 16 | 직접 전송 | 524,288 | 37,152 |
| 16 | **A 공유** | 294,912 | **23,236** |
| 128 | **직접 전송** | 524,288 | **12,576** |
| 128 | A 공유 | 294,912 | 13,444 |

A를 공유하면 HBM 읽기가 43.75% 줄어든다. 16 B/사이클에서는 총 사이클도 37.5% 줄지만,
128 B/사이클에서는 패널 적재 비용 때문에 직접 전송이 868사이클 빠르다. 모두 가상 NPU의 모델 값이다.

<a id="panel-limit"></a>
### 공유 SRAM의 용량 경계

위 예제에서 `memory_policy="auto"`, `tail_policy="pad"`로 K 3종과 HBM 대역폭 2종을 조합해 6개 구성을 실행했다.
타일 크기와 슬롯은 고정했다. [공유 그룹 선택](../minitriton/npu/mlir/MatmulCost.h)에서 용량과 대역폭이 선택을 어떻게 바꾸는지 볼 수 있다.

| K | A 패널 (B) | 16 B/사이클 선택 | HBM 읽기 (B) | 총 사이클 | 128 B/사이클 선택 | HBM 읽기 (B) | 총 사이클 |
|---:|---:|---|---:|---:|---|---:|---:|
| 256 | 32,768 | `shared_a` | 294,912 | 23,236 | `direct` | 524,288 | 12,576 |
| 257 | 32,896 | `direct` | 557,056 | 39,200 | `direct` | 557,056 | 13,376 |
| 512 | 65,536 | `direct` | 1,048,576 | 69,920 | `direct` | 1,048,576 | 23,072 |

K=257에서 A 패널은 `32 × 257 × 4 B`로 용량을 128바이트 초과한다. 직접 전송량은 BK=16 타일 17개로 패딩한 크기를 기준으로 계산한다.
K 구간별로 패널을 교체하면서 여러 출력의 부분합을 유지하는 방법은 [로드맵 R2](npu_implementation_roadmap.md#r2)에 제안했다.

<a id="policy-results"></a>
## L5~L8 정책별 비교

[정책 테스트](../tests/frontend/test_dsl_extensions_and_l5_l8.py)의 입력 크기와 설정을 기준으로 정책을 하나씩 바꿔 실행했다.
행렬곱은 `(M,N,K)` 순서이며 타일 `32×32×16`, `split_k=1`, HBM 직접 전송, 후처리 없음이다.
각 행렬곱의 출력은 NumPy와, 벡터는 재배치 전후 출력을 서로 비교했다.

| 비교 | 고정 조건 | 관찰한 변화 | 총 사이클 |
|---|---|---|---:|
| B 패킹 끔 → 켬 | (64,64,64), 2슬롯, XOR 끔, 뱅크 충돌 페널티 8 | 뱅크 읽기 지연 1,920 → 896사이클 | 5,200 → 4,112 |
| 멀티캐스트 끔 → 켬 | (64,128,64), 4코어, 2슬롯, XOR, DMA 16·코어 간 128 B/사이클 | HBM 읽기 131,072 → 81,920 B | 4,370 → 3,478 |
| 프리페치 거리 0 → 1 → 2 | (32,32,128), 3슬롯, XOR, DMA 큐 깊이 1 | `"auto"`는 거리 1 선택 | 1,796 → 1,348 → 1,412 |
| VPU 재배치 끔 → 켬 | `wide_branch_tree`, 512원소, 타일 256 | 최대 동시 사용 VMEM 8,192 → 7,168 B | 920 → 984 |

멀티캐스트 비교는 HBM 64 B/사이클, 링크 128 B/사이클이다. [메시 경합 테스트](../tests/hardware/test_npu_fabric.py)는 별도로 5코어,
`(81,127,33)`, 2개 입력 DMA 채널과 출력 2슬롯에서 XY·YX·적응형을 비교한다.
세 후보의 HBM 대기, 링크 대기, 총 사이클이 예측과 일치하고 적응형이 선택된다.

<a id="graph-results"></a>
## 모델 단계별 비용

[모델 테스트](../tests/frontend/test_torch_graph.py)의 세 그래프를 PyTorch 기준값과 비교하고 연결된 바이너리로 다시 실행했다.
기본 하드웨어와 패딩을 사용했다. HBM 열은 [각 단계의 전송량 합계](../mininpu/stats.py)이며 중간 결과도 포함한다.

| 모델과 입력 | 실행 순서 | 단계별 사이클 | 총 사이클 | HBM 읽기 / 쓰기 (B) |
|---|---|---:|---:|---:|
| `x @ w.T + b * 2`, x[24,32], w[16,32], 기본 타일 | 전치 → GEMM → 벡터 | 332 + 556 + 7,464 | 8,352 | 13,312 / 7,680 |
| 2층 MLP, x[32,48], 은닉 32, 출력 16, 타일 16×16×16 | GEMM+bias+ReLU → GEMM+bias | 1,656 + 736 | 2,392 | 33,152 / 6,144 |
| 두 GEMM의 결과를 합친 뒤 스케일·bias·SiLU, M=35, N=21, K=49·31, 타일 16×16×8 | GEMM → GEMM → 벡터 | 2,880 + 2,184 + 14,700 | 19,764 | 76,404 / 15,228 |

첫 모델은 `weight_packing=True`로 재실행해도 전치가 남고 총 사이클이 같다. 전치의 HBM 읽기와 쓰기는 각각 2,048 B다.
세 번째 모델에서는 마지막 벡터 단계가 총 사이클의 약 74%를 차지한다. `trace=True`로 이 단계의 타임라인을 확인하면
35개 행에 대해 `DMA.LD.ASYNC` 105회, `DMA.ST.ASYNC` 35회가 기록된다. [로드맵 R3](npu_implementation_roadmap.md#r3)의 비교 기준이다.

## 현재 확인할 수 있는 성능 지표

각 실행 경로는 `resource_stats`로 자원별 점유 시간을 제공한다. 실행할 때 `trace=True`를 지정하면 [자원별 타임라인](../examples/npu_profile.py)을 확인할 수 있다.

| 경로 | 실행 후 통계 | 해석 시 주의할 점 |
|---|---|---|
| [행렬곱 MXU](../mininpu/native/Units.h) | `kernel.last_stats`에서 코어별 완료 시각, 연산과 대기, 합산 비용, HBM 전송량, VMEM과 공유 SRAM 사용량 확인 | `mxu_utilization`은 전체 코어 시간 대비 MXU 연산 시간, `pe_utilization`은 그 연산 시간의 PE 슬롯 중 MAC을 수행한 비율이다. `useful_mac_ratio`로 패딩 영향을 확인한다. |
| [벡터 VPU](../mininpu/native/Units.h) | `kernel.last_sim_stats`에서 DMA 읽기·쓰기, 입력 재전송, 스필 전송량과 비용, 벡터 연산 수와 사이클 확인. `kernel.memory_plan`에 수명, 최대 동시 사용량, 정렬 여백과 스필 공간 기록 | 유닛별 파이프라인에서 독립 명령을 겹쳐 실행한다. [사이클 모델](npu_simulation_options_spec.md#sram-cycle)은 VPU의 입력 공급과 쓰기, 버퍼 정지를 추적한다. 번들은 모든 명령이 완료되면 끝난다. 명령 내부 뱅크 지연과 선택적으로 켤 수 있는 유닛 간 SRAM 포트 대기를 따로 집계한다. |
| [명시적 타일](../minitriton/conversion/tile_program.py) | `kernel.last_sim_stats`의 실행 프로그램 수, MXU·VPU 사이클, HBM 전송량 | 제어 명령은 발행 기록에 남지만 fetch·decode 비용은 제외한다. |
| [다단계 모델](../mininpu/stats.py) | `program.kernel.last_sim_stats.stages`에 단계별 통계 기록 | `total_cycles`는 단계별 완료 시간의 합이고 `vmem_used_bytes`는 단계별 최댓값이다. |

행렬곱의 `dma_wait_stall_cycles`는 **입력 DMA 완료를 기다린 시간**이다. bias 로드 비용은 후처리에 포함되고 결과 저장 비용은 총 사이클에 포함된다. 행렬곱과 벡터 명령의 사이클 수는 모두 가상 하드웨어 설정에 따른 추정치다.

<a id="port-timing"></a>
### 임계 경로와 코어별 SRAM 포트 중재

[실행 시계](../mininpu/native/Timing.h)는 발행 순서, DMA 티켓, 출력 슬롯, 배리어, HBM과 링크의 전달 순서를 추적한다.
[이벤트](../mininpu/events.py)의 `event_id`는 실행 안에서 유일하며 `dependency_ids`와 `dependency_cycles`는 선행 이벤트와 해당 제약이 풀린 시각을 짝지어 기록한다.
예를 들어 DMA 채널은 64사이클에 비고 결과는 100사이클에 준비될 수 있다. 다음 전송에는 전자가, 해당 결과를 읽는 명령에는 후자가 적용된다.
`critical_path`는 가장 늦게 완료한 이벤트부터 가장 늦게 풀린 제약을 따라간다. 동률이면 작은 이벤트 ID를 선택한다.
CTRL 대기는 생산자와 겹치므로 별도 시간을 더하지 않는다. 전체 경로에는 서비스 구간과 추가 준비 지연이 들어간다.
특정 대기 막대의 분석에서는 같은 방식으로 추적한 경로를 대기 구간에 맞춰 자른다.

[포트 중재](../mininpu/native/Ports.h)는 기본적으로 활성화된다. [실행 옵션](npu_simulation_options_spec.md)의 `sram_port_contention=False`로 이 대기만 끌 수 있다.
구간 모델에서 각 명령은 피치를 포함한 물리 VMEM 범위가 걸친 각 뱅크에서 방향별 포트 하나를 예약한다.
연산은 명령의 점유 구간 전체, DMA는 시작 시점부터 전송 바이트를 로컬 대역폭으로 나눠 올림한 구간(최대 명령 점유 시간)에 예약한다.
예약된 구간과 충돌하면 모든 포트를 함께 확보할 수 있는 첫 구간까지 시작을 미룬다. 먼저 예약한 명령이 우선하며 코어와 읽기·쓰기는 독립적이다.
정적 GEMM 비용 계산은 이 구간 모델을 사용한다.
[사이클 모델](npu_simulation_options_spec.md#sram-cycle)에서는 MXU·DMA·VPU가 물리 뱅크별로 워드를 요청하고 아직 처리되지 않은 워드만 재시도한다. 배열 입력 FIFO, DMA 버스트와 벡터 레지스터 전달, 명령 큐와 스코어보드의 영향을 같은 바이너리에서 비교할 수 있다.

- `bank_stall_cycles`는 기존 명령 내부 뱅크 충돌로 인한 점유 시간이다.
- `port_stall_cycles`는 다른 유닛을 기다린 시간이며 요청별 대기열 시간에 포함된다. `port_bank`와 `port_access`는 마지막으로 시작을 막은 뱅크와 방향을 표시한다.
- `stall_reason`은 대표 원인이다. 여러 원인이 겹치면 포트 대기, 자원 대기, 제어 대기, 뱅크 지연, 준비 지연 순으로 표시한다. 요청별 누적 대기는 서로 겹칠 수 있다.

[검증](../tests/timing/test_npu_dependencies.py)과 [웹 설정 비교](../tests/profiler/test_web_profiler.py)에서 확인한 예는 다음과 같다.
웹 기본 행렬곱(64×128×64, 2코어)은 사이클 모델에서 13,724사이클이다. 구간 모델을 선택하고 유닛 간 포트 경합만 끄면 4,928사이클이다.
경합을 켜고 뱅크당 읽기·쓰기 각 1포트를 쓰면 5,632사이클, 쓰기만 2포트로 바꾸면 4,928사이클이다.
기본 사이클 모델의 8코어 공유 HBM 구성에서 DMA 64 B/사이클, 링크 128 B/사이클로 고정하고 HBM을 64에서 128 B/사이클로 바꾸면
4,044에서 3,756사이클로 줄어든다. 모두 가상 사이클이다.
