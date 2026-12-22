# MiniTriton DSL 연산 지원 범위

`@mt.jit` 커널은 Python AST에서 TTIR, NPU MLIR, MiniNPU v1 바이너리를 거쳐 [C++ 시뮬레이터](../mininpu/native/Machine.cpp)에서 실행된다.
아래 P0~P6은 DSL 연산 확장 단계다. [PyTorch 모델 입력 계약](NPU_MLIR.md#inputs)과 [NPU 최적화 개발 이력](NPU_IMPLEMENTATION_STATUS.md#phases)은 별도로 관리한다.

## 바로 실행하기

[설치와 빌드](../README.md#설치와-검증) 후 저장소 루트에서 실행한다.

```bash
.venv/bin/python -m examples.dsl_ops
.venv/bin/python -m pytest -q tests/test_dsl_*.py
```

[통합 예제](../examples/dsl_ops.py)는 두 배치에서 토큰 10개를 읽어 토큰마다 전문가 2명을 선택한다.
FP16 테이블의 4,096행 중 필요한 행만 읽고 FP32에서 정규화와 배치 행렬곱을 실행한다. 상위 점수와 인덱스를 저장하고 선택 횟수를 원자적으로 갱신한다.
예제는 세 출력을 NumPy 기준값과 비교한 뒤 바이너리만 다시 실행한다.

| 단계 | 구현한 기능 | 회귀 테스트 |
|---|---|---|
| P0 | 포인터 주소식·읽기/쓰기 마스크·자료형·범위 검증 | [주소와 마스크](../tests/test_dsl_memory.py) |
| P1 | 간격이 있는 접근, 정수 인덱스, gather·scatter, embedding, KV 캐시 갱신 | [간접 접근](../tests/test_dsl_memory.py) |
| P2 | 형태와 축 변환, 브로드캐스트, 슬라이스, 결합·분할 | [형태 변환](../tests/test_dsl_shapes.py) |
| P3 | 축별 축약과 정규화, argmin·argmax, top-k, 정렬, 누적 연산 | [축별 연산](../tests/test_dsl_collectives.py) |
| P4 | FP16·BF16, FP32 누산, 정수·불리언, 자료형·비트 변환 | [정밀도](../tests/test_dsl_precision.py) |
| P5 | 삼각함수, 오차 함수, 로그·지수, 반올림, 정확한 GELU | [수학 함수](../tests/test_dsl_math.py) |
| P6 | 배치 행렬곱, 원자 연산, 블록 포인터, 그리드 조회 | [배치와 병렬 연산](../tests/test_dsl_parallel.py) |

## P0·P1. 주소와 인덱스

```python
import minitriton as mt

@mt.jit
def lookup(table, ids, out, n, BLOCK: mt.constexpr):
    i = mt.program_id(0) * BLOCK + mt.arange(0, BLOCK)
    idx = mt.load(ids + i, mask=i < n, other=-1)
    v = mt.gather(table, idx, mask=(i < n) & (idx >= 0), other=0.0)
    mt.store(out + i, v, mask=i < n)
```

- 블록 커널은 `lookup[(n + 7) // 8](table, ids, out, n, BLOCK=8)`처럼 실행한다. `arange(start, end)` 길이는 정적이고 2의 거듭제곱이어야 한다. 전체 텐서 커널은 `kernel[1](...)`로 실행한다.
- 포인터 오프셋과 간격의 단위는 원소다. `x + stride*i`, `x + idx`, `x + rows[:, None]*n + cols[None, :]`처럼 쓸 수 있다. 인덱스는 int32 또는 int64, 마스크는 불리언이어야 한다. 텐서의 `and`·`or`·연쇄 비교는 각 레인에서 결합하며 모든 피연산자를 평가한다.
- 마스크가 거짓이면 주소를 읽지 않고 `other`를 사용한다. 기본값은 0이다. 저장 마스크가 거짓이면 기존 값이 남는다. 활성 레인이 HBM 범위를 벗어나면 실행 중 `IndexError`가 발생한다.
- 연속 주소와 공통 길이가 확인된 FP32 벡터는 VLIW 경로를 사용한다. [나머지 주소식](../minitriton/conversion/addressing.py)은 접근마다 인덱스·마스크·대체값을 유지한다. 호스트의 비연속 뷰는 논리 순서대로 복사하므로 간격은 이 복사본 기준이다. 표준 행렬곱 경로에는 연속 버퍼를 넘긴다.

| 호출 | 의미 |
|---|---|
| `gather(source, indices, axis=None, mask=None, other=0)` | 기본은 평탄화한 인덱스다. 축을 지정하면 해당 축의 좌표만 교체한다. |
| `scatter(source, indices, values, axis=None, mask=None)` | 포인터이면 HBM을 갱신하고, 로드한 텐서이면 갱신된 새 텐서를 반환한다. 두 호출의 마스크는 HBM 접근에서 지원한다. |
| `index_select(source, axis, indices)` | 선택한 축을 인덱스 텐서의 차원으로 교체한다. |
| `embedding(table, ids)` | `[vocab, width]` 테이블을 0번 축으로 조회한다. 결과 형태는 `ids.shape + (width,)`다. |

## P2. 형태와 축

`x`는 로드한 텐서다. 형태·축·슬라이스 경계는 컴파일 시 정해져야 한다. VMEM에서 값으로 변환하므로 `view` 뒤에 쓴 결과가 원본에 자동 반영되지 않는다.

| 구분 | 표기와 조건 |
|---|---|
| 형태 | `reshape(x, shape)`, `view`, `flatten(x, start_dim=0, end_dim=-1)`. 크기 추론용 `-1`은 한 차원에만 허용한다. |
| 축 | `permute(x, dims)`, `expand_dims`·`unsqueeze`, `squeeze`, `flip`. 2D는 `x.T`, `trans`, `transpose`도 가능하다. |
| 확장 | 산술식의 브로드캐스트는 뒤쪽 축부터 맞춘다. `broadcast(x, y)`는 두 텐서를, `broadcast_to(x, shape)`는 한 텐서를 반환한다. |
| 선택 | `x[:, None, ..., ::-1]`, `slice(x, starts, sizes, strides=None)`. 빈 결과는 거부한다. 데이터에 따라 달라지는 위치는 `gather`를 사용한다. |
| 결합 | `cat`, `stack`, `repeat`, `interleave`, `join(x,y)`, `split(x, sections=None, axis=-1)`. 인자 없는 `split`은 크기 2인 축을 분리해 `join`을 되돌린다. |


## P3. 축약·정렬·스캔

- `sum`, `mean`, `min`, `max`, `prod`, `argmin`, `argmax`, `any`, `all`, `var`, `std`, `logsumexp`의 기본 축은 마지막 축이다. 음수 축, 정수 축 하나 또는 전체 축을 뜻하는 `axis=None`을 받는다. `keepdims=True`이면 축 길이를 1로 유지한다. 분산과 표준편차의 기본값은 `correction=0`이다.
- 기존 FP32 마지막 축 `sum`·`mean`·`min`·`max`는 후속 원소별 식에서 행 전체에 결과를 반복한다. 행마다 하나만 저장할 수도 있다. 중간 결과에서 축을 제거하려면 `reduce(x, axis, "sum")`을 쓴다. 모든 축을 없앤 결과는 원소 하나로 표현한다.
- `softmax`, `log_softmax`, `rmsnorm`, `layernorm`은 선택한 축을 따라 계산하고 입력 형태를 유지한다. 두 정규화 함수는 `weight`, LayerNorm은 `bias`도 받는다. 계수는 결과에 브로드캐스트할 수 있어야 한다.
- `values, indices = mt.topk(x, k, axis=-1, largest=True, sorted=True)`는 정적 `k`개를 선택한다. `sorted=False`이면 선택된 항목을 원래 인덱스 순으로 돌려준다. `sort`는 기본 오름차순이며 `return_indices=True`이면 두 값을 반환한다. `argsort`는 인덱스만 반환한다. 동점에서는 앞선 인덱스를 우선하며 인덱스 자료형은 int32다.
- `scan(x, axis=-1, op="sum", reverse=False, exclusive=False)`, `associative_scan`, `cumsum`, `cumprod`, `cummin`, `cummax`는 입력과 같은 형태를 반환한다. `reverse`는 역방향, `exclusive`는 현재 원소를 제외하는 누적이다. `reduce`·`associative_scan`의 `combine_fn`은 `"sum"`, `"prod"`, `"min"`, `"max"` 또는 대응하는 DSL 기호를 받는다. 임의의 Python 콜백은 지원하지 않는다.

## P4. 자료형과 누산

| DSL 자료형 | 버퍼 | HBM 바이트/원소 | VMEM 바이트/원소 |
|---|---|---:|---:|
| `mt.float32` | float32 | 4 | 4 |
| `mt.float16`, `mt.bfloat16` | float16 또는 PyTorch bfloat16 | 2 | 4 |
| `mt.int32`, `mt.int64` | int32, int64 | 4, 8 | 4, 8 |
| `mt.bool_` | bool | 1 | 4 |

`mt.cast(x, dtype)`, `mt.to(x, dtype)`, `x.to(dtype)`는 수치를 변환한다. `bitcast`는 float32와 int32 사이에서 비트 패턴을 유지한다.
`zeros`·`full`은 `dtype`을 받는다. FP64 버퍼는 컴파일 단계에서 거부한다. 바이너리를 다시 실행할 때도 입력 자료형이 일치해야 한다.

FP16·BF16은 반올림한 값을 VMEM에서 FP32 폭으로 보관한다. 행렬곱과 저정밀도 합·평균·곱 축약은 FP32로 누산한다.
저정밀도 버퍼에 저장할 때 다시 반올림한다. BF16 출력은 PyTorch 텐서로 받을 수 있다. 시뮬레이터의 `read_output`은 BF16 값을 FP32 NumPy 배열에 담아 돌려준다.

## P5. 수학 함수

- 삼각·쌍곡 함수와 오차 함수에 `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `erf`, `erfc`를 지원한다.
- `exp`, `exp2`, `expm1`, `log`, `log2`, `log1p`, `pow`, `sqrt`, `rsqrt`, `reciprocal`, `floor`, `ceil`, `round`, `trunc`, `sign`, `isnan`, `isinf`를 사용할 수 있다. `%`는 내림 몫을 사용하고 `fmod`는 0 방향으로 절삭한 몫을 사용한다.
- `gelu(x, approximate="none")`은 erf 기반 식을 계산한다. 기본값은 기존 `"tanh"` 근사식이다. `relu`, `sigmoid`, `silu`, `softplus`도 지원한다. `softplus`는 큰 양수에서 지수 연산이 넘치지 않게 계산한다.

## P6. 배치 행렬곱·원자 연산·블록 포인터

- `bmm(a, b)`는 `[B,M,K] × [B,K,N]`을 계산한다. `dot`, `matmul`, `@`은 앞쪽 배치 차원을 브로드캐스트한다. 두 입력은 같은 실수 자료형이어야 한다. 배치 또는 저정밀도 단독 행렬곱은 `[1]`로 호출한다. VMEM 용량을 넘거나 여러 코어 또는 `tile=(BM, BN, BK)`를 지정하면 [타일별 그리드와 K축 루프](../minitriton/conversion/batch.py)를 생성한다.
- 표준 2D FP32 전체 행렬곱은 한 번의 곱과 선택적 bias·ReLU를 처리한다. 임의의 후처리나 여러 행렬곱을 연결하려면 [명시적 타일](../examples/flash_attention.py)을 사용한다. 사용자가 구성한 복합 타일에서는 동시에 살아 있는 값이 코어 VMEM에 들어가야 한다.
- `atomic_add`, `atomic_min`, `atomic_max`, `atomic_xchg`, `atomic_cas`는 int32·int64·FP32를 받는다. `atomic_and`, `atomic_or`, `atomic_xor`는 정수 전용이다. 활성 레인은 갱신 전 값을, 비활성 레인은 0을 반환한다. 시뮬레이터는 중복 주소를 프로그램과 레인 순으로 처리한다.
- `make_block_ptr(base, shape, strides, offsets, block_shape, order)`에서 `order`는 가장 빠르게 바뀌는 축부터 나열한다. `advance(ptr, offsets)`로 다음 블록을 만든다. `load`·`store`의 `boundary_check=(0, 1)`처럼 검사할 축을 지정한다. 로드의 `padding_option`은 `"zero"` 또는 실수 전용 `"nan"`이다. 검사하지 않은 축의 범위 이탈은 오류다.
- `program_id(axis)`와 `num_programs(axis)`는 축 0·1·2에서 프로그램 좌표와 실행 개수를 반환한다.

[시뮬레이터](NPU_ISA.md)는 실제로 접근한 레인의 HBM 바이트를 계산한다. 인덱스별 접근의 물리 버스트, 원자 연산의 경합 지연, 정렬 회로와 저정밀도 전용 처리량은 모델링하지 않는다.
