# MiniNPU v1 실행 명세

MiniTriton의 컴파일 결과는 `kernel.binary`에 담긴 바이트열이다. [독립 실행기](../mininpu/machine.py)는 이 바이트열과 실행 인자만 사용한다. `kernel.npuasm`은 매번 바이너리를 디스어셈블해서 만든다. 명령을 수정하려면 편집한 텍스트를 다시 조립한 뒤 새 바이너리를 로드한다.

## 재현

저장소 루트에서 다음 명령으로 FlashAttention을 컴파일한다. Q는 17×32, K와 V는 49×32이며 BM과 BN은 모두 16이다. 예제가 두 개의 프로그램을 실행하고 NumPy 전체 softmax와 비교한다.

```sh
make -C minitriton/npu/mlir
.venv/bin/python -m examples.isa_replay
```

실행에는 Python, NumPy와 C++ 확장 모듈을 포함한 `mininpu/`가 필요하다. 위 Make 명령이 MLIR 드라이버와 확장을 함께 빌드한다.
컴파일러가 없는 환경에서 소스만 복사한 경우 Python 개발 헤더, pybind11, Make, C++17 컴파일러로
`make -C mininpu PYTHON=python3`을 실행한다. 실행할 Python 버전과 빌드에 사용한 버전이 같아야 한다.
어셈블과 디스어셈블은 확장을 로드하지 않는다.

다음 명령은 별도 프로세스에서 실행하고 다시 조립한 바이트열을 원본과 비교한다.

```sh
D=build/npu/replay
.venv/bin/python -m mininpu disasm "$D/attention.npubin" "$D/decoded.npuasm"
.venv/bin/python -m mininpu asm "$D/decoded.npuasm" "$D/rebuilt.npubin"
cmp "$D/attention.npubin" "$D/rebuilt.npubin"
.venv/bin/python -m mininpu run "$D/rebuilt.npubin" "$D/inputs.npz" "$D/outputs.npz" --grid 2 --trace "$D/events.json"
```

`--grid`는 DSL의 프로그램 수를 지정한다. 행렬곱의 코어 배정과 모델의 단계별 grid는 실행 파일에 들어 있다. NPZ 키는 벡터와 명시적 타일에서 DSL 인자 이름, 표준 행렬곱에서 `A`, `B`, `C`, 선택적 `bias`를 사용한다. 정적 크기의 출력은 생략하면 자동으로 할당한다. 동적 벡터에는 길이 인자가 필요하다. 연결된 모델의 NPZ 키는 그래프 입력과 출력의 SSA 번호를 문자열로 표현한다. 모델 가중치와 버퍼도 입력 순서에 맞춰 별도로 전달한다. Python의 중첩 출력 구조는 PyTorch 래퍼가 복원한다.

## 바이너리와 어셈블리

[인코더와 검증기](../mininpu/isa.py)의 `Program`과 `Instruction`이 물리 주소를 사용하는 Machine IR이다. 파일은 리틀 엔디언이며 헤더 16바이트, 가변 길이 메타데이터, 32바이트 명령어 배열 순이다. 헤더에는 매직 `MNPUv1\0\0` 8바이트, 메타데이터 길이와 명령어 개수 각 4바이트가 들어간다. 메타데이터는 UTF-8로 인코딩한 Python JSON 배열로 실행 속성과 중복 제거한 디스크립터 표를 담는다. FP32 마스킹 상수에 Python JSON의 `-Infinity` 표기를 허용한다.

| 바이트 | 필드 | 의미 |
|---|---|---|
| 0–1 | opcode | `OPS`의 1부터 시작하는 명령 번호 |
| 2–3 | flags | MOV의 레지스터 복사, MXU 누산, BR 조건 모드 |
| 4–19 | dst, a, b, c | 32비트 필드 4개. 명령에 따라 VMEM 바이트 주소 또는 스칼라 레지스터 번호 |
| 20–23 | descriptor | Shape, stride, 즉시 상수, 주소 계산, 실행 유닛 배정 정보의 표 인덱스 |
| 24–27 | token | 비동기 DMA 완료 및 메시지 식별자. 마스크가 있는 인덱스 기반 `ATOMIC.CAS`에서 네 번째 피연산자 |
| 28–31 | imm | 분기 대상 PC, 반복 횟수, PID 축 등 |

어셈블리의 첫 지시자는 `.program`과 실행 속성이다. 각 명령은 `opcode dst a b c token imm flags descriptor` 순으로 표기한다. 마지막 항목에 디스크립터 본문을 쓰면 조립 시 인덱스를 배정한다. 세미콜론으로 시작하는 줄은 설명이다. PC는 명령어 단위로 증가하고 분기 주소는 엔트리 기준이다. 연결된 그래프의 trace는 파일 전체 기준 PC로 환산한다.

## DSL의 자료형과 타일 명령

기존 v1 명령 번호를 유지하고 [명령 표](../mininpu/isa.py) 뒤에 [DSL 연산](DSL_OPERATIONS.md)을 추가했다. 헤더의 `dtypes`는 이름별 버퍼 자료형을, 명령의 `inputs`·`input_types`·`registers`는 각 피연산자의 형태·자료형·스칼라 레지스터 여부를 기록한다.

| 명령 | 동작 |
|---|---|
| `GET_GRID`, `AND`, `OR`, `XOR` | 실행 그리드 조회와 정수·불리언 연산 |
| `DMA.GATHER`, `DMA.SCATTER`, `DMA.LD.BLOCK`, `DMA.ST.BLOCK` | [HBM 인덱스와 블록 접근](../mininpu/native/Indexed.h). 마스크 또는 경계를 확인한 뒤 활성 주소만 접근 |
| `ATOMIC.*` | 같은 위치의 읽기와 갱신을 순서대로 실행하고 갱신 전 값을 반환 |
| `CAST`, `BITCAST`, `RESHAPE`, `REINDEX`, `CAT`, `FIRST`, `GATHER`, `SCATTER` | [VMEM 연산](../mininpu/native/Units.h). `FIRST`는 반복된 행 축약의 첫 원소를 저장용으로 추출 |
| `REDUCE_*`, `SCAN`, `SORT`, `ARGSORT`, `TOPK`, `VPU.V*.F32` | [축별 연산](../mininpu/native/Collectives.h), 기존 축약 및 수학 함수 |
| `MXU.BATCH` | 각 배치의 입력 위치를 브로드캐스트 규칙에 따라 구하고 기존 MXU와 PE 모델로 실행 |

<a id="collective-cycles"></a>
[축약 비용](../tests/test_dsl_collectives.py)은 입력 원소 수를 VPU 폭으로 나눈 올림값에 축약 트리 단계를 더한다. 트리 깊이는 축 길이와 VPU 폭 중 작은 값에 대해 log₂를 올림한 값이다. 이 계산에 지연과 뱅크 충돌 비용을 별도로 더한다.
기존 v1의 `input_types`가 없는 명령은 FP32와 출력 원소 수 기준의 비용을 유지한다. [FlashAttention 예제](../examples/isa_replay.py)에서 16×16 → 16×1 축약의 VPU 폭은 128이다. 새 명령은 2+4사이클, 기존 명령은 1+4사이클이다. 최댓값과 합계를 각각 8회 계산해 총 16사이클 차이가 난다.

## 실행과 동기화

- 각 코어에 독립적인 VMEM, 스칼라 레지스터, DMA 토큰과 출력 슬롯이 있다. 디스패치 표가 각 타일의 좌표, 담당 코어와 출력 슬롯을 지정한다. 명령어의 rank는 이 표의 코어 인덱스다.
- `GET_PID`, 정수 연산, `CMP`, `BR`, `LOOP`, `ENDLOOP`가 주소와 제어 흐름을 결정한다. `BR`의 flags 0은 무조건, 1은 참, 2는 거짓일 때 이동한다.
- `DMA.LD.2D.ASYNC`의 쌍 전송 디스크립터는 A와 B를 한 요청으로 발행한다. `WAIT`가 해당 토큰의 완료를 확인한 뒤 VMEM에 반영한다. 그 전에 해당 영역을 읽거나 덮어쓰면 오류가 발생한다. 출력 저장은 슬롯별로 보류하며 `WAIT_OUTPUT` 또는 실행 종료에서 완료한다.
- VLIW 번들 안에서는 같은 유닛의 연산이 순서를 따른다. 다른 유닛의 접근이 충돌하면 오류가 발생한다. `SYNC.BARRIER`가 번들 종료를, 그룹 장벽은 Split-K의 합류를 나타낸다. `FENCE`는 보류 중인 전송도 완료한다.
- `MXU.MATMUL`은 flags의 하위 비트가 1이면 누산한다. `MXU.MMA`는 항상 누산한다. `REDUCE.ADD.F32`는 다른 코어의 부분합을 읽는다. VPU 축약은 디스크립터의 `axis`를 따르고 축이 생략되면 마지막 축을 사용한다. 타일 외부 로드는 패딩하고 저장은 유효 영역으로 제한한다.
- 두 MXU 명령은 헤더의 `hw.pe_dataflow`가 `output_stationary` 또는 `weight_stationary`이면 [PE 배열](NPU_SIMULATOR_SPECS.md#pe-array)에서 실행한다. 누산을 지정한 경우 한 명령 안의 K축을 FP32로 합산한 뒤 기존 누산기 값을 한 번 더한다. 필드가 없는 v1 바이너리는 기존 처리량 모델을 사용한다. 명령 형식과 opcode는 그대로다.
- [타일 변환](../minitriton/npu/mlir/TileLowering.cpp)은 SCF 영역에서 캡처한 값과 루프 누산기의 수명을 보존한다. MLIR이 정한 위치와 명령어를 사용해 [타일 인코더](../minitriton/conversion/tile_program.py)가 분기 대상을 확정한다. FlashAttention이나 SwiGLU 전용 opcode는 없다.

## 검증 범위

`trace=True`를 지정하면 `sim.history`가 제어 명령을 포함한 발행 순서를 기록한다. `stats.timeline`의 자원 이벤트에서 PC, opcode, 발행·시작·완료 사이클과 VMEM 접근 구간을 확인한다. VMEM 구간은 시작 주소를 포함하고 끝 주소를 제외한다. [회귀 테스트](../tests/test_isa.py)는 바이너리 패치, 누산·마스킹·대기 제거, 주소 오류, 독립 실행, 모델 재실행, 긴 루프와 멀티코어 실행을 다룬다.

PE 모델에서 `sim.run(on_pe_update=callback)`은 레지스터를 갱신할 때마다 [`PEUpdate`](../mininpu/events.py)를 전달한다.
`trace=True`를 함께 쓰면 `(pc, pe_index)`로 MXU 이벤트와 연결할 수 있다. `pe_index`는 엔트리 안에서
`MXU.MATMUL`과 `MXU.MMA`를 실행한 순서다. 연결된 그래프에서 PC는 바이너리 전체 기준이고 인덱스는 엔트리마다 0부터 시작한다.

[Python 실행기](../mininpu/machine.py)는 바이너리 디코딩, 배열 바인딩, 가중치 사전 패킹과 그래프의 커널 연결을 담당한다.
[C++ 인터프리터](../mininpu/native/Machine.cpp)가 PC와 레지스터를 갱신하고, [DMA와 VMEM](../mininpu/native/Memory.h),
[MXU와 VPU](../mininpu/native/Units.h)를 실행한다. 바인딩과 사전 패킹, 제어 명령의 fetch/decode 비용은 가상 사이클에서 제외한다.

[MLIR 후보 평가](NPU_MLIR.md#공유-hbm과-noc의-정적-비용)와 ISA 실행은 [행렬 명령별 통계](../mininpu/native/MatrixEngine.h)와
[자원 배정 및 완료 시각](../mininpu/native/Timing.h)을 공유한다. 후보 평가에서는 데이터 이동과 수치 연산을 생략한다.
실행 시에는 바이너리의 명령과 [자료형](../mininpu/native/Lanes.h)에 맞춰 데이터를 처리하고, 대기 명령에서 보류 중인 전송을 반영한다.
