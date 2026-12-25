# MiniNPU v1 하드웨어 명세

2026-12-25 · [컴파일러 정책 명세](npu_compiler_policy_spec.md) · [시뮬레이션 옵션 명세](npu_simulation_options_spec.md) · [구현 현황](npu_implementation_status.md) · [최적화 계층](npu_optimization_layers.md) · [로드맵](npu_implementation_roadmap.md)

[NPUHardwareSpec](../mininpu/hardware.py) 하나가 칩 전체를 정의한다. 코어는 동일한 구성을 복제하며, 코어 수를 늘려도 칩 공용 자원의 용량과 대역폭은 그대로다.
Transformer 추론을 목표로 한다. 아래 기본값은 현재 시뮬레이터의 가상 사이클 기준이다. 물리 클록, 전력, 면적은 미정이다.

## 1. 칩 구성

```text
NPUHardwareSpec
├── core × num_cores                각 코어가 독립적으로 소유
│   ├── mxu                         행렬 연산기와 PE 배열
│   ├── control                     분기, 루프, 명령 저장 용량
│   ├── scalar                      레지스터 산술과 주소 계산
│   ├── register_file               스칼라 레지스터 파일
│   ├── vpu                         벡터 실행 유닛
│   │   ├── fp_alu                  부동소수점 산술과 비교
│   │   ├── int_alu                 정수 산술과 논리 연산
│   │   ├── fma                     융합 곱셈·덧셈
│   │   ├── sfu                     특수함수와 부동소수점 나눗셈
│   │   ├── reduction               축약, 스캔, 정렬
│   │   └── permutation             원소 재배열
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
| 코어 | `core.control` | VPU 발행 폭 2, 큐 8칸, 스코어보드 16칸, 분기·루프 지연 0 | [ControlUnitConfig](../mininpu/hardware.py) |
| 코어 | `core.scalar` | ALU·곱셈·나눗셈 지연 0 | [ScalarUnitConfig](../mininpu/hardware.py) |
| 코어 | `core.register_file` | 스칼라 레지스터 수 제한 없음, 벡터 8개 × 512 B | [RegisterFileConfig](../mininpu/hardware.py) |
| 코어 | `core.vpu` | 6종 각각 128레인 × 1개, 지연·발행 간격 각 1사이클 | [VPUConfig](../mininpu/hardware.py) |
| 코어 | `core.vmem` | 64 KiB, 뱅크 구간 모델에서 충돌당 4사이클 | [VMEMConfig](../mininpu/hardware.py) |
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

`core.mxu.a_fifo_depth`와 `b_fifo_depth`는 각각 기본 2이며 양의 정수다. 한 칸은 배열 한 틱에 해당 입력 가장자리에서 주입할 유효 워드를 담는다.
[사이클 모델](../mininpu/native/LocalMemory.h)은 피치와 XOR 배치를 반영해 A와 B를 미리 읽고, 해당 틱에 두 입력이 준비되면 배열을 한 번 전진시킨다. 하나라도 늦으면 배열 전체가 멈춘다.
가중치 고정에서는 B 적재도 같은 규칙을 따른다. 처리량 모드의 사이클 모델은 M과 N을 배열 크기로 분할하고 조각마다 시차 없이 K번 주입하므로 경계 조각에 빈 레인이 생길 수 있다.
누산 명령은 기존 누산기 값을 먼저 읽고, 모든 조각이 끝나면 결과를 쓴다. `MXU.ZERO`는 쓰기만 수행한다.

`core.mxu.mac="mul_add"`는 곱셈과 덧셈을 따로 반올림한다. `"fma"`는 한 번 반올림한다.
표준 GEMM은 K 타일마다 FP32 부분합을 계산해 기존 누산기에 더한다.
Split-K는 코어별 부분합을 첫 코어에 모아 합산하고 후처리와 저장을 한 번 수행한다.

<a id="vpu"></a>
### 2.2 VPU

[ExecutionUnitConfig](../mininpu/hardware.py)는 한 종류의 벡터 실행 유닛을 정의한다. `core.vpu`의 각 필드에 하나씩 지정한다.
기본값은 기존 벡터 비용을 재현하기 위한 가정이다. 실제 NPU의 측정값은 없다.

| 필드 | 기본값 | 의미 |
|---|---:|---|
| `width` | 128 | 유닛 하나가 한 번에 받는 원소 수 |
| `count` | 1 | 한 명령에 병렬로 투입할 같은 종류의 유닛 수 |
| `latency` | 1 | 첫 그룹을 발행한 뒤 첫 결과가 나올 때까지의 사이클 |
| `initiation_interval` | 1 | 같은 명령에서 다음 그룹을 발행하기까지의 사이클 |
| `operand_buffer_depth` | 1 | 사이클 모델에서 한 유닛 종류가 입력을 모을 수 있는 그룹 수 |
| `result_buffer_depth` | 1 | 사이클 모델에서 쓰기 완료를 기다릴 수 있는 결과 그룹 수 |

여섯 값은 모두 양의 정수다. 한 그룹의 처리 폭은 `width × count`다. N개 원소를 처리하는 그룹 수는 `ceil(N / (width × count))`다.
기본 시간은 `latency + (그룹 수 − 1) × initiation_interval`이다. 16레인 SFU 한 개에 지연 12, 발행 간격 1을 주면 1,024개 원소의 EXP는 64그룹, 75사이클이 걸린다.
동일한 SFU를 두 개 두면 32그룹, 43사이클이다. 뱅크 지연과 포트 대기는 별도로 계산한다.

| 구성요소 | [명령 배정](../mininpu/native/VectorUnit.h) |
|---|---|
| `fp_alu` | FP 덧셈·뺄셈·곱셈·비교, min/max, GEMM bias·ReLU, Split-K 부분합의 원소별 덧셈 |
| `int_alu` | 정수 산술, 비트 연산, 정수 비교, 인덱스 벡터 생성 |
| `fma` | 벡터 FMA. MXU의 `mac` 반올림 설정과 독립적이다. |
| `sfu` | FP 나눗셈, 거듭제곱, EXP·LOG·SQRT·RSQRT, 삼각함수, sigmoid 등 |
| `reduction` | 축약, scan, sort, argsort, top-k. 그룹 처리 시간에 축약 트리 깊이를 더한다. |
| `permutation` | 전치, 복사, reshape, reindex, concatenate, VMEM gather/scatter 등 |

#### 코어별 명령 발행과 결과 준비

[실행기](../mininpu/native/Units.h)가 명령별 처리 시간을 계산하고 [발행기](../mininpu/native/VectorPipeline.h)가 여섯 종류의 유닛별로 다음 발행 가능 시각을 관리한다.
한 사이클에 `core.control.vpu_issue_width`개까지 발행한다. 기본은 프로그램 순서다. `vpu_out_of_order=True`이면 큐에서 준비된 독립 명령이 먼저 발행될 수 있다.
`count`개 유닛은 한 명령의 그룹을 나눠 처리한다. 명령을 추가로 받는 슬롯 수는 발행 폭이 정한다.

아래는 구간 모델의 규칙이다. 기본 [사이클 모델](npu_simulation_options_spec.md#sram-cycle)에서는 발행 후에 입력 공급, 계산과 결과 쓰기가 단계별로 진행된다.

- 다른 종류의 유닛은 VMEM 의존성과 포트 여유가 허용하면 같은 사이클에 시작한다.
- 같은 종류는 첫 명령을 시작하고 `그룹 수 × initiation_interval + 축약 트리 지연 + 뱅크 지연` 후 다음 독립 명령을 받을 수 있다. 예를 들어 지연 8, 발행 간격 2인 SFU가 두 그룹을 받으면 결과는 10사이클 뒤에 준비되고 다음 명령은 4사이클 뒤부터 받을 수 있다.
- 실제 VMEM 바이트 범위가 일부라도 겹치고 한쪽이 쓰기이면 선행 명령 완료를 기다린다. 쓰기 후 읽기(RAW), 읽기 후 쓰기(WAR), 쓰기 후 쓰기(WAW)에 적용한다. 두 명령이 같은 입력을 읽을 때는 포트 제약만 남는다. 사이클 모델에서는 벡터 레지스터를 통한 RAW 전달도 선택할 수 있다.
- 포트 경합을 켜면 명령 시작부터 읽기 포트를, 시작 후 `latency − 1`부터 쓰기 포트를 예약한다. 각 구간 길이는 `명령 처리 시간 − latency + 1`이다. 두 구간 중 한쪽이라도 포트가 부족하면 명령 시작을 늦춘다. 그룹 사이의 빈 사이클도 예약 구간에 포함한다.

적용 범위는 벡터 커널의 같은 VLIW 번들과 명시적 타일의 연속 VPU 명령이다. 번들 경계와 명시적 타일의 후속 동기 명령은 먼저 시작한 명령 중 가장 늦게 끝나는 결과까지 기다린다.
표준 GEMM의 후처리와 Split-K 부분합 덧셈은 기존 행렬곱 스케줄을 따른다.

`trace=True`로 실행하면 `NPUEvent.execution_unit`에서 각 VPU 명령이 사용한 유닛을 확인할 수 있다. 웹 프로파일러의 **성능 카운터**는 유닛별 계산 사이클을 모든 코어에 걸쳐 합산하며 뱅크 지연은 제외한다.

기존 `VPUConfig(width=32, op_latency=3)`은 여섯 종류에 각각 `width=32, count=1, latency=4, initiation_interval=1`을 적용한다.
이전 형식의 `width`를 지정하면 각 유닛의 폭을 일괄 변경하고 개수를 1로 설정한다. `op_latency`도 모든 유닛에 적용한다. 서로 다른 유닛을 구성할 때는 개별 필드를 사용한다.
기존 `vpu_width`와 `vpu_op_latency`를 읽으면 FP ALU의 총 레인 수와 `latency − 1`을 반환한다.
이전 바이너리에 `vpu_units`가 없으면 두 필드로 모든 유닛을 복원한다.

### 2.3 VMEM, 뱅크와 포트

`core.vmem.size_bytes`는 소프트웨어가 배치할 수 있는 로컬 메모리의 한도다.
머신은 바이트 오프셋의 4바이트 정렬과 범위를 검사한다. 벡터와 명시적 타일 할당기는 64바이트 경계를 사용한다.
`core.vmem.bank_conflict_penalty`는 구간 모델에서 명령 내부의 추가 서비스 라운드마다 부과하는 지연이다.

모든 코어에 `core.vmem.layout`이 있다. 기본값은 `NPUSRAMConfig()`다.

| 필드 | 기본값 | 의미 |
|---|---:|---|
| `banks` | 32 | 뱅크 번호는 `(바이트 주소 // 4) % banks` |
| `read_ports`, `write_ports` | 각각 1 | 뱅크별 읽기·쓰기 포트 수 |
| `lanes` | 16 | 구간 모델에서 동시 접근을 표본화하는 그룹 폭 |
| `port_width_bytes` | 4 | 포트 하나가 한 사이클에 처리할 바이트 수. 4~1,024 범위의 4의 배수 |
| `read_latency` | 1 | 읽기 요청을 처리한 뒤 데이터가 도착하기까지의 사이클 |
| `write_latency` | 1 | 쓰기 요청을 처리한 뒤 결과를 읽을 수 있기까지의 사이클 |

뱅크 수, 방향별 포트 수와 `lanes`는 1~256이다. 포트 폭과 읽기·쓰기 지연은 MXU·VPU·DMA의 사이클 모델에 적용하며 지연은 양의 32비트 정수다.
포트 폭을 늘려도 주소를 뱅크에 배정하는 단위는 4 B다. 각 뱅크가 한 사이클에 처리할 워드 수는 방향별로 `포트 수 × port_width_bytes / 4`다. 읽기와 쓰기는 독립적이다.

GEMM과 벡터는 같은 배치를 사용한다. 구간 모델에서 GEMM은 A와 B를 함께 읽는 표본으로, 벡터는 연속 접근 그룹으로 [뱅크 충돌](../mininpu/native/BankLayout.h)을 계산한다.
VPU 사이클 모델에서는 [메모리 요청 처리기](../mininpu/native/VectorMemory.h)가 실제 레인 주소로 그룹별 뱅크 요청을 만든다. 이때 `bank_conflict_penalty`를 더하지 않는다.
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
| `core.dma.fifo_depth` | 2 | 채널에서 동시에 응답을 기다릴 수 있는 SRAM 전송 수. 양의 정수 |
| `core.dma.sram_bytes_per_cycle` | 64 | 채널당 한 사이클에 SRAM에 요청할 수 있는 바이트 수. 4의 양의 배수 |
| `core.dma.burst_bytes` | 256 | SRAM 버스트 크기. 4의 양의 배수이며 다음 버스트는 앞선 응답을 모두 받은 뒤 시작 |

[일반 DMA](../mininpu/native/Memory.h)는 0보다 큰 전송에 `startup_cycles + ceil(바이트 / bytes_per_cycle)`을 기본으로 쓴다.
GEMM의 A/B 비동기 입력에 HBM 직접 전송이 포함되면 시작 지연은 요청 수락부터 결과 준비까지의 하한이다.
결과 준비 전에 채널이 비면 다음 전송을 시작할 수 있다. 벡터는 유효 원소만, 패딩한 GEMM은 패딩을 포함한 타일 크기로 계산한다.

사이클 모델에서는 채널 대역폭과 SRAM 대역폭을 함께 적용한다. 마스크로 건너뛴 HBM 읽기에도 VMEM 채움 쓰기가 발생할 수 있다. 입력 슬롯을 여러 개 사용하는 기존 바이너리는 다음 타일의 DMA와 현재 타일의 계산을 겹칠 수 있다. 명령별 FIFO 깊이와 타일 슬롯 수는 독립적이다.

### 2.5 제어 유닛, 스칼라 연산기와 레지스터 파일

| 구성요소 | 필드 | 동작 |
|---|---|---|
| `control` | `vpu_issue_width` | 코어당 한 사이클에 발행 가능한 VPU 명령 수다. 기본 2이며 양의 정수다. 1로 설정해도 서로 다른 사이클에 발행한 명령은 겹칠 수 있다. |
| `control` | `vpu_queue_depth` | 발행 대기 명령 수. 기본 8이며 0은 무제한이다. 발행 다음 사이클에 빈자리가 생긴다. |
| `control` | `scoreboard_entries` | 발행 후 결과 준비를 기다리는 명령 수. 기본 16이며 0은 무제한이다. |
| `control` | `branch_latency` | `BR`을 실행할 때 분기 결과에 관계없이 한 번 부과한다. |
| `control` | `loop_latency` | `LOOP` 진입과 `ENDLOOP` 실행마다 부과한다. 반복 횟수가 K이면 총 K+1번이다. |
| `control` | `loop_stack_depth` | 동시에 중첩할 수 있는 ISA 루프 수다. |
| `control` | `instruction_capacity` | 한 엔트리의 정적 명령 수 한도다. `HALT`를 포함하며 한 워드는 32 B다. |
| `scalar` | `alu_latency` | 레지스터 이동, 프로그램 번호, 비교, 주소 계산 등 일반 스칼라 명령의 시간이다. |
| `scalar` | `mul_latency`, `div_latency` | 스칼라 `MUL`과 `DIV`·`REM`의 시간이다. |
| `register_file` | `scalar_registers` | 코어별 스칼라 레지스터 슬롯 수다. 번호는 0부터 시작한다. |
| `register_file` | `vector_registers`, `vector_register_bytes` | 기본 8개, 각 512 B. 개수 0은 전달을 끈다. 크기는 4의 양의 배수다. |
| `register_file` | `vector_read_ports`, `vector_write_ports` | 기본 읽기 2개, 쓰기 1개. 각 포트는 한 사이클에 레지스터 하나를 처리한다. |
| `register_file` | `forwarding_latency` | 마지막 레지스터 쓰기부터 소비자가 읽을 때까지 추가 지연. 기본 0사이클 |

별도 기본값을 표기하지 않은 필드는 0이다. 스칼라 레지스터 수, 명령 용량과 루프 깊이의 0은 무제한이다.
분기·루프·스칼라 연산에 양의 지연을 주면 [명령 실행기](../mininpu/native/Machine.cpp)는 해당 코어에서 명령 완료를 기다린다. 타임라인의 `CONTROL`과 `SCALAR`가 이 시간을 나타낸다. `CTRL`은 기존 DMA·출력 대기 구간이다.
[ISA 검증기](../mininpu/isa.py)는 정적 명령 수, 루프 깊이, 스칼라 레지스터 번호를 검사한다. 하드웨어를 바꿔 재실행할 때도 한도를 검사한다.
한도를 초과하면 오류를 보고한다. 레지스터 재할당이나 자동 스필은 지원하지 않는다. 실행 중 반복 횟수까지 세는 `NPUSimulationOptions.max_steps`는 별도 안전 한도다.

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
`check_bits=True`는 지원 명령의 중간값과 최종값을 [정수 기반 참조 실행기](../tests/correctness/test_bit_exact.py)와 대조한다. `exp` 등 참조 규칙이 없는 연산은 별도 수치 검증이 필요하다.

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
[바이너리 인코더](../minitriton/npu/codegen.py)는 새 커널에 `vpu_units`, `control`, `scalar`, `register_file`, `sram`과 `fabric`을 기록한다. 이전 v1 바이너리에서 생략된 구성요소는 기본값으로 채우며 기존 포트 경합 플래그는 무시한다. 이전과 실행 사이클이 달라질 수 있다.

## 6. Transformer 적용 및 검증

| 연산 | 현재 가능한 매핑 | 컴파일러가 고려할 제약 |
|---|---|---|
| Q/K/V 투영, 출력 투영, FFN | 2D GEMM, 선택적 열·행렬 bias와 ReLU, 별도 VPU 연산 | 입력 링과 출력 슬롯을 VMEM에 함께 배치한다. K 분할 시 부분합 전송과 덧셈이 필요하다. |
| Attention | 명시적 타일로 QKᵀ → 행별 최댓값·지수·합 → PV를 구성 | Q, K, V, 점수 타일, 온라인 softmax 상태, 누산기의 수명이 겹친다. 마지막 K/V 타일의 무효 열을 softmax에서 제외한다. |
| 정규화, 활성화, 잔차 연결 | DSL의 [RMSNorm, LayerNorm, SiLU, GELU](../minitriton/language.py), 축약, 원소별 연산 | VPU 폭과 축약 축, 중간값 수명, 커널 경계를 넘는 HBM 전송을 확인한다. |
| 임베딩·인덱스 접근 | DSL의 gather, scatter, 마스크, 형 변환 | 유효 원소의 전송량을 집계한다. 비연속 접근의 실제 DRAM 트랜잭션은 계산하지 않는다. |

[PyTorch 경로](../minitriton/npu/frontends.py)는 비어 있지 않은 정적 1~4차원 연속 CPU 텐서를 받는다.
입력 자료형은 FP32·FP16·BF16·int32·int64·bool이다. [연산 비교](../examples/torch_op_parity.py)는
DSL과 두 PyTorch 백엔드에서 텐서 함수별 대표 사례를 검증한다. 포인터와 원자 연산은 커널 작성에 사용한다.
[디코더 예제](../examples/torch_transformer.py)는 int64 토큰과 BF16 가중치로 인과 GQA를 실행한다.
가변 시퀀스의 단일 바이너리 실행, 요청 간 KV 캐시 관리와 모델별 prefill·decode 성능은 이 명세의 검증 범위 밖이다.

[단일 헤드 Attention](../examples/flash_attention.py)을 기본 설정으로 컴파일하고 바이너리를 재실행했다.
Q는 17×32, K와 V는 49×32, BM과 BN은 16이다. 정적 63개 명령을 두 프로그램에서 총 322회 실행했다.

| VMEM 사용 | HBM 읽기 | HBM 쓰기 | 가상 사이클 | 출력 검증 |
|---:|---:|---:|---:|---|
| 14,592 B | 27,264 B | 2,176 B | 13,592 | NumPy와 비교, atol·rtol 각 1e-4 |

Q는 한 번, K와 V는 두 프로그램에서 각각 한 번씩 읽는다. 따라서 읽기는 `4 × (17×32 + 2×2×49×32)`바이트다.
전체 점수 행렬은 HBM에 쓰지 않는다. 이 예제의 마스크는 마지막 타일 경계만 처리한다.

### 같은 Attention 바이너리에서 SFU만 바꾸기

[FlashAttention 커널](../examples/flash_attention.py)을 한 번 컴파일한 뒤, SFU의 처리 폭·지연·개수만 바꿔 비교한다.
이 비교에서는 구간 모델을 사용하고 입력, 명령 순서, VMEM 주소와 네 가지 경합 옵션을 고정한다. 아래 숫자는 하드웨어 후보를 비교하기 위한 가상 사이클이다.

```python
import numpy as np
import minitriton as mt
from examples.flash_attention import flash_attention_tiled

rng = np.random.default_rng(7)
q, k, v = (rng.standard_normal((rows, 32), dtype=np.float32) for rows in (17, 49, 49))
kernel = flash_attention_tiled.compile(q, k, v, np.empty_like(q), 17, 49, 32,
                                       BM=16, BN=16, SCALE=32**-0.5)
scores = (q @ k.T) * 32**-0.5
weights = np.exp(scores - scores.max(axis=1, keepdims=True))
expected = (weights / weights.sum(axis=1, keepdims=True)) @ v

for width, latency, count in [(128, 1, 1), (16, 12, 1), (16, 12, 2)]:
    sfu = mt.ExecutionUnitConfig(width=width, latency=latency, count=count)
    chip = mt.NPUHardwareSpec(core=mt.NPUCoreConfig(vpu=mt.VPUConfig(sfu=sfu)))
    sim = mt.NPUSimulator(chip).load_binary(kernel.binary).bind_inputs(Q=q, K=k, V=v)
    stats = sim.run(grid=2, simulation=mt.NPUSimulationOptions(sram_access_model="interval", trace=True))
    np.testing.assert_allclose(sim.read_output(), expected, atol=1e-4, rtol=1e-4)
    cost = sum(e.duration - e.bank_stall_cycles for e in stats.timeline if e.execution_unit == "sfu")
    print(width, latency, count, cost, stats.total_cycles)
```

| SFU 폭 | 지연 | 개수 | SFU 계산 사이클 | 전체 사이클 |
|---:|---:|---:|---:|---:|
| 128 | 1 | 1 | 32 | 8,986 |
| 16 | 12 | 1 | 398 | 9,352 |
| 16 | 12 | 2 | 302 | 9,168 |

이 커널은 SFU에서 EXP 16회와 FP 나눗셈 2회를 수행한다. 16레인 유닛을 한 개 더 두면 SFU 계산이 96사이클 줄고 VPU 명령이 88사이클 겹쳐 전체 시간은 184사이클 줄어든다.
같은 2개 구성에서 `simulation=mt.NPUSimulationOptions(sram_access_model="interval", vpu_pipelining=False)`를 적용하면 9,256사이클이다.
각 명령의 첫 결과 지연과 다른 유닛의 계산 시간은 유지된다. [실행 유닛 테스트](../tests/hardware/test_npu_execution_units.py)에서 개별 명령의 처리 시간과 자원 한도를 검증한다.

### 시간 모델의 적용 범위

ISA 실행은 기본적으로 사이클 모델을 사용한다. 정적 GEMM 비용과 `sram_access_model="interval"`을 지정한 ISA 실행은 [같은 시간 모델](../mininpu/native/Hardware.h)을 사용한다.
두 값의 일치는 구현의 일관성을 확인한다. 구간 모델에서 MXU의 SRAM 접근은 [대표 접근 표본](../mininpu/native/BankLayout.h)과 [명령 구간 예약](../mininpu/native/Ports.h)을 사용하며, 사이클별 데이터 공급에 따라 PE를 정지시키지 않는다.
예를 들어 4×4 출력 고정 배열, M=N=4, K=256, 한 타일, XOR 끔, 4뱅크, 읽기 1·쓰기 8포트, 포트 경합 켬에서 MXU 점유 시간은 322사이클이다.
포트당 4 B/사이클이고 모든 입력을 MXU 실행 중 VMEM에서 읽는다고 가정하면 최소 512사이클이 필요하다. 같은 바이너리에서 [사이클 모델](../tests/timing/test_npu_sram_cycle.py)의 MXU 명령은 누산기 읽기 4, 배열 전진 262, 입력 대기 257, 결과 쓰기 1로 총 524사이클이다. 별도의 초기화 명령은 1사이클이다.

HBM 행·뱅크 타이밍, 메시의 유한 버퍼와 흐름 제어, 명령 인출·디코드 비용, 스칼라 레지스터 포트 경합, 유한한 동기화 자원은 모델링하지 않는다.
하드웨어 명세의 변경은 [공통 설정 테스트](../tests/compiler/test_npu_target.py)와 [웹 프로파일러 테스트](../tests/profiler/test_web_profiler.py)에서 확인한다.

```bash
.venv/bin/python -m pytest -q tests/compiler/test_npu_target.py tests/profiler/test_web_profiler.py
.venv/bin/python -m examples.flash_attention
```
