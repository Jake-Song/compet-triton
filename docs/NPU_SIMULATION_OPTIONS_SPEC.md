# MiniNPU v1 시뮬레이션 옵션 명세

2026-12-24 · [하드웨어 명세](NPU_HARDWARE_SPEC.md) · [컴파일러 정책 명세](NPU_COMPILER_POLICY_SPEC.md) · [구현 현황](NPU_IMPLEMENTATION_STATUS.md)

[`NPUSimulationOptions`](../mininpu/options.py)는 한 번의 실행에서 수집할 기록, 수치 검증 방식과 명령 수 한도를 정한다.
같은 바이너리를 반복 실행하면서 옵션만 바꿀 수 있다. 실행 옵션은 하드웨어 헤더와 JIT 컴파일 캐시 키에 들어가지 않는다.

## 1. 옵션과 기본값

| 필드 | 자료형과 기본값 | 동작 |
|---|---|---|
| `trace` | `bool = False` | 명령 실행 이력과 자원별 타임라인을 저장한다. |
| `check_bits` | `bool = False` | 정수 기반 참조 실행기와 중간 결과 및 최종 출력의 비트를 대조한다. |
| `max_steps` | `int = 10_000_000` | 한 엔트리에서 실행할 수 있는 명령 수를 제한한다. 1 이상 2⁶³−1 이하의 정수다. |
| `on_pe_update` | 콜백 또는 `None`, 기본 `None` | PE의 레지스터가 갱신될 때마다 `PEUpdate` 하나를 전달한다. |

옵션 객체는 불변이며 필드는 키워드로 지정한다. `simulation=options`와 개별 키워드를 함께 주면 `None`이 아닌 개별 값이 우선한다.
예를 들어 `simulation=options, trace=False`는 한 번만 기록을 끈다. 기존 콜백을 제거하려면 `dataclasses.replace(options, on_pe_update=None)`으로 새 객체를 만든다.

## 2. 실행 경로

| 진입점 | 옵션 객체 | 별도로 받는 실행 키워드 |
|---|---|---|
| [독립 실행기](../mininpu/machine.py) `sim.run(...)` | `simulation=options` | `trace`, `check_bits`, `max_steps`, `on_pe_update` |
| [표준 GEMM](../minitriton/npu/matmul_npu.py) `kernel.run(a, b, out, ...)` | `simulation=options` | `trace`, `check_bits`, `on_pe_update` |
| [PyTorch 모델](../minitriton/npu/frontends.py) `program(x, w, ...)` | `simulation=options` | `trace`, `check_bits` |
| [DSL](../minitriton/compiler.py) `kernel[grid](...)` 및 컴파일 후 `kernel.launch(...)` | `simulation=options` | `trace`, `check_bits` |
| [독립 실행 CLI](../mininpu/__main__.py) `python -m mininpu run` | 개별 플래그 사용 | `--trace 파일명`, `--check-bits` |

`grid`는 실행할 프로그램의 개수와 차원을 정하는 호출 인자다. 독립 실행기의 기본값은 1이며 바이너리에 고정된 그리드가 우선한다.
연속 벡터 커널은 1차원, 명시적 타일 커널은 최대 3차원까지 지원한다. 모델은 엔트리마다 기록된 그리드를 사용한다.

`NPUSimulator()`는 바이너리의 하드웨어 설정을 사용한다. `NPUSimulator(chip)`은 지정한 칩으로 같은 명령을 재실행한다.
코어 배정과 VMEM 주소는 컴파일할 때 정해져 있다. 새 칩에 맞춰 스케줄도 바꾸려면 해당 칩으로 다시 컴파일한다.

## 3. 실행 기록과 프로파일링

`trace=False`에서도 가상 사이클, 메모리 전송량, 자원별 집계와 출력은 계산한다.
`trace=True`이면 `sim.history`에 코어, 명령 주소(PC), opcode, 피연산자가 남는다. `stats.timeline`에는 [자원 이벤트](../mininpu/events.py)가 남는다.

| 이벤트 필드 | 해석 |
|---|---|
| `issue_cycle` | 명령이 발행된 시점 |
| `start_cycle`, `end_cycle` | 자원을 점유한 반개구간. 점유 시간은 `end_cycle - start_cycle`이다. |
| `ready_cycle` | 결과를 사용할 수 있는 시점. 자원 점유 종료보다 늦을 수 있다. |
| `dependency_ids`, `stall_reason` | 선행 이벤트와 대기 원인 |

[`profile_npu(stats)`](../minitriton/npu/profile.py)는 비어 있지 않은 타임라인으로 자원 대기, 중첩과 임계 경로를 계산한다.
[실행 통계](../mininpu/stats.py)에서 표준 GEMM과 명시적 타일은 `total_cycles`, 벡터는 `vliw_cycles`를 읽는다.
여러 코어가 동시에 실행되면 가장 늦게 끝난 코어가 해당 단계의 시간을 결정한다. 그래프의 `GraphStats.total_cycles`는 순차 실행한 단계 시간의 합이다. `stages`에서 각 단계의 통계를 확인한다.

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

[실행 옵션 테스트](../tests/test_npu_simulation_options.py) · [PE 배열 테스트](../tests/test_npu_pe_array.py) · [비트 검증 테스트](../tests/test_bit_exact.py) · [프로파일러 테스트](../tests/test_npu_profile.py)
