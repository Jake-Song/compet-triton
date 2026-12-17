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
