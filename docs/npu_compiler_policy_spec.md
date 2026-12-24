# MiniNPU v1 컴파일러 정책 명세

2026-12-24 · [하드웨어 명세](npu_hardware_spec.md) · [시뮬레이션 옵션 명세](npu_simulation_options_spec.md) · [구현 현황](npu_implementation_status.md)

컴파일러는 칩의 자원 한도와 입력 형상을 기준으로 타일 크기, 데이터 배치, 전송 순서와 코어 배정을 결정한다.
정책을 바꾸면 다시 컴파일해야 한다. v1 바이너리에는 선택한 스케줄과 메모리 배치가 반영된다. 탐색에 사용한 힌트는 바이너리에 저장하지 않는다. 탐색 후보와 튜닝 결과는 컴파일 결과 객체에서 확인한다.

## 1. 설정 범위와 진입점

| 결정할 내용 | 설정 위치 | 적용 범위 |
|---|---|---|
| 벡터 분할, 스필, 뱅크 배치, VPU 재정렬 | [`NPUCompilerPolicy`](../minitriton/npu/target.py) → `NPUTargetConfig.policy` | 벡터 경로, 뱅크 배치는 표준 GEMM에도 적용 |
| 버퍼 수명에 따른 재사용 | `reuse_intermediate_buffers` | DSL 벡터 컴파일 |
| 타일 형상, 입력 슬롯 수, XOR 배치 | `tile` 또는 `block_m/n/k`, `num_stages`, `swizzle` | 표준 GEMM |
| 메모리 경로, 병렬화, 후보 탐색 | [`MatMulPolicy`와 `MatMulHints`](../minitriton/npu/matmul_npu.py) | 표준 GEMM |
| 명시적 타일과 루프 | 커널 코드, `constexpr` 인자 | 직접 작성한 Attention 등 |

`target = mt.NPUTargetConfig(hardware=chip, policy=mt.NPUCompilerPolicy(...))`로 하드웨어와 공통 정책을 결합한다.
칩만 넘기면 공통 정책에 기본값을 사용한다.
[Transformer FFN 예제](npu_hardware_spec.md#ffn-example)에서 벡터 타일 크기가 메모리 점유량과 전송 횟수에 미치는 영향을 확인할 수 있다.

| 진입점 | 공통 정책 전달 | GEMM 정책 전달 |
|---|---|---|
| [`compile_npu_matmul`](../minitriton/npu/matmul_npu.py) | `hw=target` | `block_m`, `block_n`, `block_k`와 개별 키워드 |
| [`compile_torch`](../minitriton/npu/frontends.py) | `hw=target` | `tile=(BM, BN, BK)`와 개별 키워드. 그래프 안의 표준 GEMM에 전달 |
| [`@mt.jit`](../minitriton/compiler.py) | `npu_config=target` | `tile=(BM, BN, BK)`와 `policy=mt.MatMulPolicy(...)` 또는 개별 키워드 |

DSL의 `policy=`는 GEMM 전용이다. 한 호출에서 `policy=`와 `MatMulPolicy`의 개별 필드를 함께 지정하면 오류가 발생한다.
JIT는 하드웨어와 공통 정책을 검증한 뒤 캐시를 조회한다. 정수 필드에 불리언이나 실수를 넘기면 값이 기존 설정과 같아도 거부한다.
데코레이터에 지정한 정책은 호출 시 개별 필드로 변경할 수 있다. 커널 매개변수와 이름이 같은 옵션은 해당 매개변수에 바인딩된다.
[명시적 타일 경로](../minitriton/npu/compiler.py)는 표준 GEMM으로 변환할 수 있을 때만 GEMM 스케줄을 적용한다. 복합 Attention 루프는 BM과 BN을 커널에서 정한다.

## 2. 벡터 분할과 VMEM 배치

| 필드 | 기본값 | 동작 |
|---|---|---|
| `tile_elems` | `256` | 양의 32비트 정수. 원소별 벡터 연산을 나눌 크기 |
| `allow_spill` | `False` | VMEM이 부족하면 직렬 배치를 시도하고 필요할 때 HBM으로 임시값을 내보내거나 입력을 다시 읽는다. |
| `bank_aware` | `True` | `core.vmem.layout`에 따른 뱅크 충돌을 고려해 버퍼를 배치한다. |
| `reorder_vpu` | `False` | 의존성을 지키면서 VMEM 할당 전에 VPU 연산 순서를 조정한다. |
| `reuse_intermediate_buffers` | `True` | 별도 컴파일 인자다. 수명이 겹치지 않는 중간값의 버퍼를 재사용한다. |

[연속 벡터 패스](../minitriton/npu/mlir/NPU.cpp)는 블록 크기와 `tile_elems` 중 작은 값을 사용한다. 이 값으로 블록이 나누어떨어져야 한다.
예를 들어 `BLOCK_SIZE=512`, `tile_elems=128`이면 4개로 분할한다. 행 단위 경로와 그래프 벡터 단계는 행 너비를 나누는 가장 큰 허용 크기를 찾는다.
블록 전체의 합·최대·최소·평균 축약은 한 타일로 유지한다. PyTorch 1차원 경로의 기본 `tile=(1024,)`는 외부 블록 크기다.

[벡터 할당기](../minitriton/npu/mlir/VectorMemory.cpp)는 버퍼 재사용과 스필이 모두 허용되고 한 타일이 VMEM에 들어갈 때만 스필을 시도한다.
할당할 수 없으면 컴파일이 실패한다. DSL의 `tile_elems`, `allow_spill`, `reorder_vpu` 키워드는 공통 정책의 해당 값을 덮어쓴다.
GEMM은 공통 정책과 GEMM 정책의 `bank_aware`가 모두 참이어야 뱅크 배치를 최적화한다. 이 값을 꺼도 시뮬레이터는 설정된 뱅크 충돌 비용을 계산한다.

## 3. 타일과 파이프라인

탐색을 끈 경우에도 [진입점에 따라 생략한 값의 처리](../minitriton/npu/mlir/matrix.py)가 다르다. 비교 실험에서는 세 타일 차원과 단계 수를 고정한다.

| 설정 | `compile_npu_matmul` | PyTorch와 DSL의 표준 GEMM |
|---|---|---|
| 타일 생략 | 각 차원의 기본값은 `(32, 32, 16)` | MXU 한 변이 D이면 `(2D, 2D, D)`부터 시도한다. 배치가 불가능하면 D를 절반으로 줄인다. |
| `num_stages=None` | 입력 2슬롯 | `min(3, ceil(K/BK))`부터 가능한 깊이까지 줄인다. |
| `swizzle=None` | XOR 켬 | XOR 켬 |

명시한 타일 차원과 입력 단계 수는 양수여야 한다. XOR 배치는 BN과 BK가 각각 2의 거듭제곱 또는 16의 배수여야 한다.
입력 링, 누산기, 출력 슬롯, 상주 패널, bias와 정렬 패딩을 합한 크기가 코어 VMEM 한도에 들어가야 한다.

| `MatMulPolicy` 필드 | 기본값 | 선택과 제약 |
|---|---|---|
| `tail_policy` | `"pad"` | 경계를 패딩한다. `"shrink"`는 경계의 유효 크기를 사용한다. |
| `output_stages` | `1` | 출력 슬롯 1~16개. `None`이면 1부터 출력 타일 수와 3 중 작은 값까지 비교한다. |
| `prefetch_distance` | `None` | 입력 단계 수 − 1이 기본이다. 0~16은 그 상한으로 제한하고 `"auto"`는 0부터 상한까지 비교한다. |
| `memory_policy` | `None` | 공유 SRAM이 있으면 `"shared"`, 없으면 `"direct"`. `"shared_a"`, `"shared_b"`, `"auto"`도 가능하다. |
| `input_reuse` | `"none"` | `"a"` 또는 `"b"`로 한 입력 패널을 로컬 VMEM에 유지한다. `"auto"`는 재사용 가능한 후보를 비교한다. |
| `bank_aware` | `True` | 공통 정책과 함께 A/B 버퍼 배치를 결정한다. |
| `weight_packing` | `False` | `True`는 B를 타일 순서로 미리 배치한다. `"auto"`는 두 경로를 비교한다. 호스트 패킹 시간은 가상 사이클에서 제외한다. |

## 4. 코어 배정과 통신

| `MatMulPolicy` 필드 | 기본값 | 선택과 제약 |
|---|---|---|
| `split_k` | `None` | 일반 실행은 1이다. 탐색 시 1부터 `min(num_cores, ceil(K/BK))`까지 비교한다. 양의 정수로 고정할 수 있다. |
| `load_balance` | `True` | 경계 타일, Split-K, 멀티캐스트에서 코어별 예상 종료 시간을 고려한다. 입력 상주 시 패널을 같은 코어에 배정하는 방식도 비교한다. |
| `core_mapping` | `"linear"` | `"compact"`, `"snake"`, `"auto"`로 메시 위의 코어 배치를 바꾼다. |
| `noc_routing` | `"xy"` | `"yx"`, `"adaptive"`, `"auto"`로 메시 경로를 선택한다. |
| `multicast` | `False` | `True` 또는 `"auto"`. 활성 후보는 2코어 이상, `split_k=1`이어야 한다. A와 B를 모두 공유 SRAM에 두는 방식과 함께 쓸 수 없다. |

예를 들어 4코어에서 K=48, BK=16이면 K 타일은 3개다. `split_k=4`는 허용되지 않는다.
Split-K를 바꾸면 부분합의 덧셈 순서가 바뀔 수 있으므로 각 정책의 출력을 동일한 수치 기준으로 검증한다.

## 5. 탐색과 선택

정적 GEMM 비용은 [FP ALU](npu_hardware_spec.md#vpu)의 처리 폭, 개수, 지연과 발행 간격을 반영해 부분합 덧셈과 후처리 시간을 계산한다.
연속 FP32 벡터의 뱅크 배치에는 해당 명령이 사용하는 유닛의 처리 폭을 반영한다.
정적 비용 모델과 자동 튜닝은 네 가지 경합을 모두 계산한다. `bank_aware`는 컴파일 시 주소 배치에만 관여한다.
실행 시 [경합 옵션](npu_simulation_options_spec.md)을 바꿔도 타일, 배치, 정적 예상 사이클과 튜닝 결과는 유지된다. 정적 예상값은 구간 모델로 계산하고 자동 튜닝 후보는 기본 사이클 모델로 실행한다. 같은 조건에서 정적 예상값을 검증하려면 경합 옵션을 기본값으로 두고 `simulation=mt.NPUSimulationOptions(sram_access_model="interval")`을 지정한다.

| 필드 | 기본값 | 효과 |
|---|---|---|
| `cost_model` | `False` | 실행 가능한 후보의 예상 가상 사이클을 계산해 정렬한다. |
| `autotune` | `False` | 후보를 컴파일하고 시뮬레이터에서 실행해 가장 빠른 후보를 선택한다. |
| `autotune_top_k` | `None` | 양의 정수 N을 지정하면 시뮬레이션을 활성화하고 정적 순위 상위 N개까지만 실행한다. |
| `hints` | `None` | `MatMulHints`를 주면 탐색을 켜고 예상 시간이 최선에 가까운 후보 중 선호 조건이 맞는 후보를 앞에 둔다. |

하나라도 활성화되면 [타일 탐색](../minitriton/npu/mlir/MatmulCost.h)을 수행한다.
`"auto"`만 지정하면 해당 항목의 대안을 비교한다. 타일 전체 탐색을 별도로 켜지는 않는다.

1. 고정하지 않은 BM·BN은 D의 1·2·4배, BK는 D의 1·2배를 검사한다. 가능한 후보가 없으면 D를 절반으로 줄인다. 미지정 입력 단계는 1~3 중 K 타일 수 이하, XOR은 켬과 끔을 비교한다.
2. 자원과 명령 제약을 만족한 후보를 예상 완료 사이클, VMEM 사용량, 분할 수 등의 순서로 정렬한다.
3. [힌트 처리](../minitriton/npu/mlir/NPU.cpp)는 최저 예상 사이클에서 `slack_percent` 이내인 후보만 재정렬한다. 기본 5%, 허용 범위 0~100%다. `tile`, `num_stages`, `split_k`, `swizzle`, `input_reuse`, `memory_policy`, `prefetch`, `core_mapping`, `output_stages`, `noc_routing` 중 지정한 조건의 불일치 수를 비교한다. `prefetch` 힌트는 입력 단계가 2개 이상인지 검사한다.
4. [자동 튜닝](../minitriton/npu/matmul_npu.py)은 시드 0으로 생성한 FP32 입력에 대해 NumPy와 비교한다. 절대·상대 허용 오차는 각각 1e-4다. 실행한 후보 중 가상 사이클이 가장 짧은 스케줄을 선택한다.

## 6. 같은 칩에서 정책 비교

```python
import numpy as np
import minitriton as mt

chip = mt.NPUHardwareSpec(num_cores=2)
target = mt.NPUTargetConfig(hardware=chip, policy=mt.NPUCompilerPolicy(bank_aware=True))
a = np.ones((32, 64), dtype=np.float32)
b = np.ones((64, 96), dtype=np.float32)
for settings in ({}, {"autotune_top_k": 4}):
    kernel = mt.compile_npu_matmul(32, 96, 64, hw=target, **settings)
    out = np.empty((32, 96), dtype=np.float32)
    stats = kernel.run(a, b, out)
    np.testing.assert_allclose(out, a @ b, rtol=1e-4, atol=1e-4)
    tile = (kernel.ir.block_m, kernel.ir.block_n, kernel.ir.block_k)
    print(tile, kernel.split_k, stats.vmem_used_bytes,
          stats.hbm_bytes_read, stats.total_cycles)
```

비교할 때는 형상, 자료형, 입력, 칩을 고정하고 선택된 타일, Split-K, VMEM 점유량, HBM 전송량과 가상 사이클을 기록한다.
`kernel.tuning_summary`의 `speedup`은 정적 순위 1위와 튜닝 승자의 실행 사이클 비율이다. 위 예제의 첫 번째 기본 설정과 비교하려면 두 실행의 `stats.total_cycles`를 직접 나눈다.

[공통 정책 테스트](../tests/compiler/test_npu_target.py) · [GEMM 옵션 테스트](../tests/compiler/test_minitriton_matmul_opts.py) · [출력 파이프라인 테스트](../tests/hardware/test_npu_output_pipeline.py)
