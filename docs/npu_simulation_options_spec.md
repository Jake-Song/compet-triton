# MiniNPU v1 시뮬레이션 옵션 명세

2026-12-24 · [하드웨어 명세](npu_hardware_spec.md) · [컴파일러 정책 명세](npu_compiler_policy_spec.md) · [구현 현황](npu_implementation_status.md)

[`NPUSimulationOptions`](../mininpu/options.py)는 한 번의 실행에서 VPU 발행 방식, 계산할 경합, 수집할 기록, 수치 검증 방식과 명령 수 한도를 정한다.
같은 바이너리를 반복 실행하면서 옵션만 바꿀 수 있다. 실행 옵션은 하드웨어 헤더와 JIT 컴파일 캐시 키에 들어가지 않는다.

## 1. 옵션과 기본값

| 필드 | 자료형과 기본값 | 동작 |
|---|---|---|
| `hbm_contention` | `bool = True` | 공유 HBM 포트에서 앞선 읽기·쓰기가 끝나기를 기다린다. |
| `noc_contention` | `bool = True` | 각 홉에서 같은 방향의 링크를 사용 중인 전송이 끝나기를 기다린다. |
| `sram_access_model` | `"interval"` 또는 `"cycle"`, 기본 `"cycle"` | MXU·일반 VPU·DMA의 공통 SRAM 시간 모델을 선택한다. |
| `mxu_input_model` | `None`, `"interval"`, `"cycle"` | 기본 `None`은 공통 모델을 따른다. MXU 입력과 누산기 접근만 별도로 지정할 수 있다. |
| `dma_access_model` | `None`, `"interval"`, `"cycle"` | 기본 `None`은 공통 모델을 따른다. DMA의 로컬 SRAM 접근을 별도로 지정할 수 있다. |
| `vector_forwarding` | `bool = False` | VPU 레지스터에 남은 결과를 전달한다. `sram_access_model="cycle"`이 필요하다. |
| `vpu_out_of_order` | `bool = False` | 발행 가능한 독립 명령을 먼저 선택한다. `vpu_pipelining=True`가 필요하다. |
| `sram_bank_conflicts` | `bool = True` | 한 명령의 동시 접근이 뱅크별 포트 수를 초과하면 추가 처리 시간을 부과한다. |
| `sram_port_contention` | `bool = True` | 같은 코어의 다른 명령이 해당 VMEM 뱅크의 읽기 또는 쓰기 포트를 점유하면 기다린다. |
| `vpu_pipelining` | `bool = True` | [VPU 실행 유닛](npu_hardware_spec.md#vpu)별 파이프라인과 코어별 동시 발행을 계산한다. |
| `trace` | `bool = False` | 명령 실행 이력과 자원별 타임라인을 저장한다. |
| `check_bits` | `bool = False` | 정수 기반 참조 실행기와 중간 결과 및 최종 출력의 비트를 대조한다. |
| `max_steps` | `int = 10_000_000` | 한 엔트리에서 실행할 수 있는 명령 수를 제한한다. 1 이상 2⁶³−1 이하의 정수다. |
| `on_pe_update` | 콜백 또는 `None`, 기본 `None` | PE의 레지스터가 갱신될 때마다 `PEUpdate` 하나를 전달한다. |

옵션 객체는 불변이며 필드는 키워드로 지정한다. `simulation=options`와 개별 키워드를 함께 주면 `None`이 아닌 개별 값이 우선한다.
예를 들어 `simulation=options, trace=False`는 한 번만 기록을 끈다. 기존 콜백을 제거하려면 `dataclasses.replace(options, on_pe_update=None)`으로 새 객체를 만든다.

### VPU 실행 방식 비교

`vpu_pipelining=True`는 하드웨어의 발행 폭과 유닛별 발행 간격을 적용한다.
`False`는 코어당 VPU 한 곳에서 명령을 순서대로 완료하며 구간 모델에서 포트 경합을 켜면 읽기와 쓰기 포트를 명령 전체 구간에 예약한다. 사이클 모델에서는 직렬로 발행해도 실제 전송 사이클에 포트를 사용한다.
두 모드 모두 유닛별 명령 처리 시간과 네 가지 경합 옵션을 유지한다. 바이너리의 `control.vpu_issue_width`는 바뀌지 않는다.

[벡터 실행 테스트](../tests/hardware/test_npu_vector_pipeline.py)는 구간 모델로 같은 바이너리에서 64원소 `exp(x) + abs(y)`를 계산한다. 뱅크당 읽기·쓰기 포트 각 2개, 발행 폭 2, SFU와 FP ALU 각 4레인이다.
직렬 모드는 394사이클이 걸린다. 파이프라인을 켜면 EXP와 ABS가 212사이클에 함께 시작하고 ADD가 두 입력을 모두 받은 250사이클에 시작해 전체 실행이 376사이클에 끝난다.

<a id="sram-cycle"></a>
### MXU·VPU·DMA의 사이클별 SRAM 접근

기본값 `sram_access_model="cycle"`은 같은 코어의 세 장치가 공유하는 [포트 예약표](../mininpu/native/Ports.h)를 워드 단위로 갱신한다. 실제로 발급한 요청만 포트를 사용하며, 먼저 예약한 명령에 우선권이 있다. 명령 단위로 미리 예약하므로 매 사이클 순환 중재하는 방식과 결과가 다를 수 있다.
`NPUSimulationOptions(sram_access_model="interval")`로 실행하면 기존 명령 구간과 뱅크 충돌 페널티를 사용한다. [하드웨어 설정](npu_hardware_spec.md#vpu)은 두 실행에서 동일하게 유지할 수 있다.

[MXU와 DMA](../mininpu/native/LocalMemory.h)는 [하드웨어 명세](npu_hardware_spec.md)의 FIFO와 포트 한도를 사용한다. MXU는 배열 가장자리에서 A와 B를 동시에 요청하고, 필요한 마지막 입력이 도착할 때까지 배열을 정지한다. DMA는 버스트를 나누어 처리하고 SRAM 응답이 오면 FIFO 공간을 돌려준다. HBM과 NoC는 기존 요청 단위로 진행한다. 같은 명령에서 여러 전송 경로가 합쳐지면 전체 전송 시간에 걸쳐 워드가 도착한다고 가정한다.

벡터 번들과 명시적 타일의 일반 VPU 명령은 다음 순서로 실행한다.

1. 발행기는 VMEM 의존성, 명령 순서, 코어 발행 폭과 유닛 상태를 확인한다. 포트가 부족한 명령도 발행 후 데이터를 기다릴 수 있다.
2. [입력 공급](../mininpu/native/VectorMemory.h)은 레인별 물리 주소를 뱅크에 매핑한다. 상수와 스칼라 레지스터는 SRAM을 읽지 않는다. 브로드캐스트는 각 레인의 읽기를 집계한다. 축약과 정렬은 축 순서로 입력을 한 번 읽고 내부 작업 공간에서 처리한다고 가정한다.
3. 뱅크마다 읽기·쓰기 한도까지 처리하고 남은 워드를 다시 요청한다. 먼저 예약한 명령에 우선권이 있다. 구간 모델로 설정한 다른 장치가 예약한 포트도 반영한다.
4. 마지막 입력이 도착하고 유닛의 발행 간격이 지나면 그룹이 계산을 시작한다. 이때 입력 버퍼 한 칸을 돌려준다. 결과 버퍼가 가득 차면 출력이 나갈 때까지 파이프라인이 멈춘다. 마지막 쓰기가 완료되면 해당 결과 슬롯을 돌려주고 의존 명령이 그 값을 읽을 수 있다.

`sram_bank_conflicts=False`는 그룹의 최소 전송 시간 안에 처리하지 못하는 뱅크 수요만 빈 뱅크로 분산한다. 전체 대역폭 한도는 유지한다.
`sram_port_contention=False`는 서로 다른 명령의 포트 쟁탈을 생략한다. 둘 다 꺼도 한 그룹의 입력 전송, 계산 및 쓰기 단계는 유지된다.
표준 GEMM 후처리와 Split-K 부분합은 기존 행렬곱 스케줄을 사용한다. 정적 GEMM 비용은 구간 모델로 추정한다.

#### 벡터 결과 전달과 비순차 발행

[벡터 레지스터 파일](../mininpu/native/VectorRegisters.h)은 물리 VMEM 주소 범위별로 한 명령의 결과 전체를 저장한다. 모든 결과를 VMEM에도 쓴다. 레지스터가 부족하면 먼저 들어온 결과부터 내보내고 한 결과가 전체 용량보다 크면 저장을 생략한다. 한 레인 그룹에서 같은 레지스터를 여러 번 읽으면 포트는 한 번 사용한다.
쓰기 후 읽기 의존성은 입력 범위가 모두 레지스터에 있을 때 마지막 그룹의 계산과 레지스터 쓰기, 전달 지연이 끝나면 풀린다. 나머지 읽기는 VMEM 쓰기 완료를 기다린다. 읽기 후 쓰기와 쓰기 후 쓰기 순서는 유지한다.

[발행기](../mininpu/native/Timing.h)는 코어별로 같은 입력 조건을 가진 연속 VPU 명령을 큐에 넣는다. 발행 다음 사이클에 빈자리를 채우고, 미완료 명령이 스코어보드를 모두 사용하면 먼저 끝나는 명령을 기다린다.
비순차 모드에서는 앞선 미발행 명령과 주소 의존성이 없는 후보 중 가장 일찍 발행할 수 있는 명령을 선택한다. 동률은 프로그램 순서로 정한다. DMA, 동기화, 번들 경계를 넘어 발행하지 않으며 구간마다 벡터 레지스터를 비운다.
수치 계산과 `sim.history`는 ISA 순서를 유지한다. 시간 모델의 발행 순서는 타임라인의 `start_cycle`과 `event_id`에서 확인한다.

```python
import minitriton as mt

options = mt.NPUSimulationOptions(
    sram_access_model="cycle", vector_forwarding=True, vpu_out_of_order=True, trace=True
)
```

#### FlashAttention 비교

[검증 커널](../tests/timing/test_npu_sram_cycle.py)은 Q 17×32, K와 V 49×32, BM=BN=16이며 VPU 명령 188개를 실행한다. 첫 표에서는 `mxu_input_model="interval", dma_access_model="interval"`로 고정하고 같은 바이너리에서 VPU 시간 모델, 포트와 발행 폭을 바꿨다. 아래 수치는 가상 사이클이다.

| 뱅크당 읽기·쓰기 포트 | 구간 모델 발행 폭 2 | 사이클 모델 직렬 | 사이클 모델 발행 폭 1 | 사이클 모델 발행 폭 2 | 폭 2의 동시 발행 추가 명령 수 |
|---|---:|---:|---:|---:|---:|
| 각각 1 | 8,986 | 9,160 | 9,050 | 9,050 | 34 |
| 각각 2 | 4,686 | 6,460 | 6,354 | 6,354 | 34 |

포트 각 2개에서는 첫 번째 타일의 EXP와 SUB가 모두 692사이클에 발행된다. EXP가 4사이클 동안 1,024 B를 읽고 SUB가 다음 1사이클에 128 B를 읽는다. 첫 그룹의 연산은 각각 694, 697사이클에 시작한다. 결과는 699, 700사이클에 준비된다.
발행 폭을 1에서 2로 늘려도 전체 시간은 같았다. 이 구간에서 입력 공급 순서와 완료 시각이 같기 때문이다.

두 번째 표는 같은 바이너리에서 MXU·VPU·DMA를 모두 사이클 단위로 계산하고 발행 폭을 2로 고정한 결과다. 모든 출력은 NumPy 참조와 일치했다(`atol=rtol=1e-5`).

| 뱅크당 읽기·쓰기 포트 | 순차 발행 | 전달만 사용 | 비순차 발행만 사용 | 둘 다 사용 |
|---|---:|---:|---:|---:|
| 각각 1 | 13,592 | 11,794 | 13,496 | 11,740 |
| 각각 2 | 8,496 | 7,604 | 8,400 | 7,556 |

포트 각 1개에서 두 기능을 함께 켜면 VPU의 VMEM 읽기가 219,008 B에서 98,944 B로 줄고 명령 34개가 큐의 앞선 명령보다 먼저 발행된다. MXU 입력 대기는 두 경우 모두 5,672사이클이다. 이 수치는 가상 하드웨어에서 측정한 값이다.

#### 전송 기록과 통계

`trace=True`로 실행하면 다음 값이 [NPUEvent](../mininpu/events.py)에 남는다. 시간은 `start_cycle`을 기준으로 한 상대값이다.

| 필드 | 의미 |
|---|---|
| `mxu_ticks` | 배열이 전진한 상대 사이클. 가중치 적재도 포함하며 `PEUpdate.cycle`도 같은 시계를 쓴다. |
| `mxu_input_stall_cycles` | A 또는 B를 기다리며 배열이 정지한 시간. 기존 누산기 읽기와 최종 쓰기는 제외한다. |
| `mxu_sram_read_bytes`, `mxu_sram_write_bytes` | MXU의 입력과 누산기 VMEM 전송량 |
| `dma_sram_read_bytes`, `dma_sram_write_bytes` | DMA가 VMEM에서 읽고 쓴 양. 마스크 채움과 자료형 확장 때문에 HBM 바이트 수와 다를 수 있다. |
| `dma_fifo_stall_cycles` | FIFO 공간이나 버스트의 마지막 응답을 기다리며 다음 전송이 지연된 시간 |
| `vpu_forwarded_bytes`, `vpu_register_stall_cycles` | 레지스터에서 공급한 바이트와 포트·슬롯 대기 합계 |
| `vpu_queue_stall_cycles`, `vpu_scoreboard_stall_cycles` | 구간 시작부터 큐에 들어가기까지의 대기와 스코어보드 부족으로 추가된 발행 대기 |
| `vpu_reordered` | 대기열 맨 앞의 명령을 추월했는지 표시한다. 전체 횟수는 `stats.vpu_reordered_instructions`에 남는다. |
| `vpu_groups` | 그룹별 (입력 요청, 계산 시작, 쓰기 요청, 결과 준비). 마지막 그룹에 쓰기를 모으면 앞선 그룹의 마지막 두 값은 내부 계산 완료 시각이다. |
| `sram_transfers` | 실제 전송이 있었던 (사이클, 읽은 워드 수, 쓴 워드 수). 한 워드는 4 B다. |
| `vpu_compute_cycles` | SRAM 대기를 제외한 유닛 계산 시간 |
| `vpu_sram_read_bytes`, `vpu_sram_write_bytes` | VPU가 VMEM에서 읽고 쓴 바이트 수 |
| `vpu_input_wait_cycles` | 계산 유닛이 입력을 기다린 시간. 읽기 지연을 포함한다. |
| `vpu_output_stall_cycles` | 결과 버퍼 슬롯 부족으로 계산이 정지한 시간 |

바이트 수와 입력·결과 버퍼 대기는 추적을 꺼도 `stats`에 합산한다. 포트 대기와 뱅크 지연은 이 시간에 포함될 수 있다. 명령별 중첩 시간은 입력 요청부터 결과 준비까지를 포함하므로 산술 유닛의 실제 동시 계산 시간과 구분한다.

### 경합 항목별 비교

각 항목은 켜짐과 꺼짐 중 하나를 선택한다. HBM이나 NoC 경합을 끄면 해당 자원의 요청들이 겹쳐 진행될 수 있다.
예를 들어 64 B/사이클인 HBM에 4,096 B 읽기 두 건이 동시에 도착하면 각각 64사이클이 걸린다. 경합을 켜면 두 번째 읽기는 64사이클을 더 기다리고, 끄면 두 건이 함께 끝난다.
NoC의 홉 수, 홉 지연과 전송 시간도 유지된다. DMA 채널·큐 한도와 데이터 의존성은 계속 적용된다.

`stats.contention`은 실행에 적용된 네 값을 보여 준다. `hbm_wait_cycles`, `link_wait_cycles`, `port_stall_cycles`는 요청별 대기의 합이다.
같은 시간에 여러 요청이 대기할 수 있어 이 값들의 합은 총 실행 시간과 다르다. 뱅크 읽기 지연은 GEMM에서 `bank_conflict_stall_cycles`, 벡터에서 `bank_read_stall_cycles`에 기록한다. 쓰기 지연은 `bank_write_stall_cycles`다.

[16개 조합 검증](../tests/timing/test_npu_contention.py) 중 구간 모델로 실행한 4코어 FP32 GEMM(64×64×64) 결과다. 타일은 32×32×16, 입력은 3슬롯, DMA는 2채널, VMEM은 8뱅크다. HBM은 128 B/사이클, 링크는 32 B/사이클로 고정했다.

| 켠 항목 | HBM 대기 | 링크 대기 | 뱅크 읽기 지연 | 포트 대기 | 총 사이클 |
|---|---:|---:|---:|---:|---:|
| 없음 | 0 | 0 | 0 | 0 | 1,296 |
| HBM 포트 | 2,394 | 0 | 0 | 0 | 1,616 |
| NoC 링크 | 0 | 3,030 | 0 | 0 | 1,786 |
| 명령 내부 뱅크 충돌 | 0 | 0 | 960 | 0 | 1,440 |
| 유닛 간 SRAM 포트 | 0 | 0 | 0 | 1,116 | 1,424 |
| 네 항목 모두 | 2,150 | 1,948 | 960 | 880 | 2,010 |

한 항목을 끄면 다른 자원에 요청이 도착하는 시각도 달라진다. 병목을 비교할 때는 같은 바이너리에서 한 번에 한 항목만 바꾼다.
[컴파일러](npu_compiler_policy_spec.md)는 정적 비용을 구간 모델로 추정하고 자동 튜닝 후보를 기본 사이클 모델로 실행한다.

## 2. 실행 경로

| 진입점 | 옵션 객체 | 별도로 받는 실행 키워드 |
|---|---|---|
| [독립 실행기](../mininpu/machine.py) `sim.run(...)` | `simulation=options` | `trace`, `check_bits`, `max_steps`, `on_pe_update` |
| [표준 GEMM](../minitriton/npu/matmul_npu.py) `kernel.run(a, b, out, ...)` | `simulation=options` | `trace`, `check_bits`, `on_pe_update` |
| [PyTorch 모델](../minitriton/npu/frontends.py) `program(x, w, ...)` | `simulation=options` | `trace`, `check_bits` |
| [DSL](../minitriton/compiler.py) `kernel[grid](...)` 및 컴파일 후 `kernel.launch(...)` | `simulation=options` | `trace`, `check_bits` |
| [독립 실행 CLI](../mininpu/__main__.py) `python -m mininpu run` | 개별 플래그 사용 | `--trace 파일명`, `--check-bits`, 아래 경합 플래그 |

CLI도 기본값은 `cycle`이다. `--sram-access-model interval`로 구간 모델을 선택한다. 사이클 모델에서는 `--vector-forwarding --vpu-out-of-order`로 두 기능을 켤 수 있다. `--mxu-input-model`, `--dma-access-model`로 공통 모델을 덮어쓸 수 있다. JSON의 `sramAccessModel`, `mxuInputModel`, `dmaAccessModel`, `vectorForwarding`, `vpuOutOfOrder`에 적용값이 남는다.
기본 기능을 끌 때는 `--no-vpu-pipelining`, `--no-hbm-contention`, `--no-noc-contention`, `--no-sram-bank-conflicts`, `--no-sram-port-contention`을 조합한다.
`--trace` JSON의 `contention`에 선택한 설정이 남는다. 웹 프로파일러의 **경합 시뮬레이션**에서도 네 항목을 따로 조절한다.
`vpuPipelining`, `vpuCoissued`, `vpuOverlap`은 실행 방식, 동시 발행 추가 명령 수, 중첩 사이클 합계를 나타낸다. 웹의 **벡터 연산**에서 발행 폭과 실행 방식을 조정할 수 있다.
모델의 모든 엔트리에 같은 실행 옵션이 적용된다.

`grid`는 실행할 프로그램의 개수와 차원을 정하는 호출 인자다. 독립 실행기의 기본값은 1이며 바이너리에 고정된 그리드가 우선한다.
연속 벡터 커널은 1차원, 명시적 타일 커널은 최대 3차원까지 지원한다. 모델은 엔트리마다 기록된 그리드를 사용한다.

`NPUSimulator()`는 바이너리의 하드웨어 설정을 사용한다. `NPUSimulator(chip)`은 지정한 칩으로 같은 명령을 재실행한다.
코어 배정과 VMEM 주소는 컴파일할 때 정해져 있다. 새 칩에 맞춰 스케줄도 바꾸려면 해당 칩으로 다시 컴파일한다.

## 3. 실행 기록과 프로파일링

`trace=False`에서도 가상 사이클, 메모리 전송량, 자원별 집계와 출력은 계산한다.
`trace=True`이면 `sim.history`에 코어, 명령 주소(PC), opcode, 피연산자가 남는다. `stats.timeline`에는 [자원 이벤트](../mininpu/events.py)가 남는다.

| 이벤트 필드 | 해석 |
|---|---|
| `issue_cycle` | 자원 사용을 요청한 시점. 같은 VPU 명령 구간은 요청 시점을 공유한다. |
| `start_cycle`, `end_cycle` | 자원을 점유한 반개구간. VPU는 `start_cycle`에 실제 발행한다. 점유 시간은 `end_cycle - start_cycle`이다. |
| `ready_cycle` | 결과를 사용할 수 있는 시점. 자원 점유 종료보다 늦을 수 있다. |
| `execution_unit` | VPU 명령을 처리한 [실행 유닛](npu_hardware_spec.md#vpu). 다른 자원은 `None`이다. |
| `dependency_ids`, `stall_reason` | 선행 이벤트와 대기 원인 |

[`profile_npu(stats)`](../minitriton/npu/profile.py)는 비어 있지 않은 타임라인으로 자원 대기, 중첩과 임계 경로를 계산한다.
[실행 통계](../mininpu/stats.py)에서 표준 GEMM과 명시적 타일은 `total_cycles`, 벡터는 `vliw_cycles`를 읽는다.
여러 코어가 동시에 실행되면 가장 늦게 끝난 코어가 해당 단계의 시간을 결정한다. 그래프의 `GraphStats.total_cycles`는 순차 실행한 단계 시간의 합이다. `stages`에서 각 단계의 통계를 확인한다.

### VPU 중첩과 대기 원인

`stats.vpu_pipelining`은 적용한 모드다. 아래 두 통계는 추적을 꺼도 계산하며 코어별로 구한 뒤 합산한다.

- `vpu_coissued_instructions`는 같은 사이클에 시작한 명령 중 첫 명령을 제외한 수다. 한 번에 세 개를 발행하면 2가 증가한다.
- `vpu_overlap_cycles`는 명령별 점유 시간의 합에서 VPU가 하나 이상 동작한 구간의 길이를 뺀 값이다. 세 명령이 같은 한 사이클 동안 실행되면 2가 증가한다. DMA 등과 겹치므로 전체 실행 시간 단축량은 별도로 비교한다.

`stall_reason`에 VMEM 의존성(`vpu_dependency`), 같은 유닛의 발행 간격(`vpu_pipeline`), 선행 명령의 발행 순서(`vpu_issue_order`), 코어 발행 폭(`vpu_issue_width`)을 기록한다.
결과 전달을 기다리면 `vpu_forward`, 명령 큐나 스코어보드가 발행을 늦추면 `vpu_queue` 또는 `vpu_scoreboard`를 기록한다. 포트가 추가 대기를 일으키면 `sram_port`와 `port_stall_cycles`를 기록한다. `dependency_cycles`는 선행 명령이 해당 제약을 해제한 시각이다. 같은 유닛이 다음 명령을 받는 시각은 선행 명령의 결과 준비보다 빠를 수 있다.

## 4. 비트 검증과 PE 관찰

- `check_bits=True`는 [참조 실행기](../mininpu/_replay.py)를 같은 입력, 명령 순서와 반올림 설정으로 실행한다. 비트 불일치는 `mininpu.BitMismatch`로 보고한다. `exp` 등 참조 규칙이 없는 명령은 `NotImplementedError`로 중단한다.
- `sim.reference(grid=..., max_steps=...)`는 참조 실행기만 사용해 출력 이름별 배열을 반환한다. 입력 바인딩을 수정하지 않는다.
- `on_pe_update`는 MXU의 `output_stationary`와 `weight_stationary`에서 사용할 수 있다. `throughput` 모드의 GEMM은 콜백을 거부한다. 벡터 전용 단계에서는 콜백이 호출되지 않는다. PE 관찰과 비트 검증은 `trace`를 켜지 않아도 동작한다.
- `PEUpdate`에는 코어, PC, PE 좌표, 행렬 인덱스, 두 피연산자, 갱신 전후 부분합이 담긴다. `cycle`은 현재 MXU 명령을 기준으로 한다. `preload=True`이면 가중치 이동이다. 그래프에서는 PC에 엔트리의 시작 위치를 더한다.

`max_steps`는 [실행한 명령 수](../mininpu/native/Machine.cpp)를 센다. 루프 반복과 `HALT`도 포함하며 같은 엔트리의 모든 그리드 작업이 한도를 공유한다.
다음 엔트리에서 한도가 초기화된다. 한도를 넘으면 네이티브 실행은 `mininpu.HazardError`, 참조 실행은 `RuntimeError`를 발생시킨다.
사이클이나 호스트 경과 시간을 제한하는 옵션은 없다.

## 5. 동일한 바이너리로 실행 조건 비교

```python
from dataclasses import replace
import numpy as np
import minitriton as mt

chip = mt.NPUHardwareSpec(
    num_cores=4,
    core=mt.NPUCoreConfig(
        dma=mt.DMAConfig(channels=2),
        vmem=mt.VMEMConfig(layout=mt.NPUSRAMConfig(banks=8)),
    ),
    fabric=mt.NPUFabricConfig(
        hbm=mt.HBMConfig(bytes_per_cycle=128),
        noc=mt.NoCConfig(link_bytes_per_cycle=32),
    ),
)
kernel = mt.compile_npu_matmul(64, 64, 64, hw=chip, block_m=32, block_n=32,
                               block_k=16, num_stages=3, swizzle=False, split_k=1)
x = np.ones((64, 64), dtype=np.float32)
out = np.empty_like(x)
options = mt.NPUSimulationOptions()
for run in (options, replace(options, noc_contention=False)):
    stats = kernel.run(x, x, out, simulation=run)
    np.testing.assert_array_equal(out, x @ x)
    print(stats.total_cycles, stats.hbm_wait_cycles, stats.link_wait_cycles)
```

추적과 비트 검증만 추가하면 실행 사이클이 유지된다.

```python
import numpy as np
import minitriton as mt

chip = mt.NPUHardwareSpec(
    core=mt.NPUCoreConfig(mxu=mt.MXUConfig(dataflow="output_stationary"))
)
kernel = mt.compile_npu_matmul(16, 16, 16, hw=chip, block_m=16, block_n=16, block_k=16)
x = np.ones((16, 16), dtype=np.float32)
sim = mt.NPUSimulator().load_binary(kernel.binary).bind_inputs(A=x, B=x)
baseline = sim.run()
expected = sim.read_output().copy()

updates = []
options = mt.NPUSimulationOptions(trace=True, check_bits=True, on_pe_update=updates.append)
observed = sim.run(simulation=options)
np.testing.assert_array_equal(sim.read_output(), expected)
np.testing.assert_array_equal(expected, x @ x)
assert baseline.total_cycles == observed.total_cycles
assert not baseline.timeline and observed.timeline
assert len(updates) == 16 ** 3
print(observed.total_cycles, len(sim.history), len(updates))
```

Transformer의 Q/K/V 투영처럼 표준 GEMM으로 변환되는 구간에서는 지원 명령의 비트를 검증할 수 있다.
`exp`가 포함된 [Attention 예제](../examples/flash_attention.py)는 `check_bits=False`로 실행하고 같은 입력의 NumPy 출력과 절대·상대 허용 오차 각각 1e-4로 비교한다.
기록과 참조 계산은 호스트 시간과 메모리 사용량을 늘릴 수 있다. 큰 배열에서는 모든 PE 갱신을 리스트에 보관하지 않고 콜백에서 필요한 통계만 집계한다.

[실행 옵션 테스트](../tests/timing/test_npu_simulation_options.py) · [PE 배열 테스트](../tests/hardware/test_npu_pe_array.py) · [비트 검증 테스트](../tests/correctness/test_bit_exact.py) · [프로파일러 테스트](../tests/profiler/test_npu_profile.py)
