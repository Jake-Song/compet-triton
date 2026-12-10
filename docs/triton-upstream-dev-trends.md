# Triton upstream 개발 동향 분석

- 분석일: 2026-12-11
- 대상 저장소: [triton-lang/triton](https://github.com/triton-lang/triton)
- 데이터: `gh pr list`로 수집한 PR 목록
  - 3개월 분석: 2026-09-11 ~ 2026-12-11에 머지된 PR 724건
  - 이번 달 분석: 2026-12-01 이후 생성된 PR 161건 (머지 79 / 오픈 67 / 닫힘 15)
- 주의: 개발 배경은 PR 설명에 적힌 동기를 우선 근거로 삼았고, 나머지는 제목을 보고 추론했다.

---

## 1. 공식 로드맵 유무

공식 기능 로드맵은 **없다**.

- 2024년 8월에 "Does Triton have a roadmap plan?"라는 이슈(#4480)가 올라왔지만, 메인테이너 답변 없이 지금까지 열려 있다.
- 방향을 짐작할 수 있는 자료는 다음 세 가지다.
  1. **`RELEASE.md`**: 기능 계획 없이 릴리스 날짜만 있다. 앞으로 PyTorch 릴리스 주기를 따르고, 예정일은 해당 PyTorch 릴리스 1주 전이다.

     | Triton | PyTorch | 예정일 |
     |---|---|---|
     | 3.10.0 | 2.17 | 2027-02-17 |
     | 3.10.1 (선택) | 2.18 | 2027-04-14 |
     | 3.11.0 | 2.19 | 2027-06-09 |
     | 3.12.0 | 2.21 | 2027-09-29 |

     최신 릴리스는 3.9.0(2026-10-27)이다.
  2. **`docs/meetups/`의 커뮤니티 미팅 노트**: 사실상 로드맵 역할을 한다.
     - 2026-11-18 미팅:
       - out-of-tree 백엔드 확장(triton-ext, Intel XPU, RFC #12439)
       - Windows DLL 심볼 한도 문제
       - aggregate를 이용한 조합형 커널
       - 프론트엔드 확장성의 빈틈
     - 2026-09-03 미팅:
       - 2의 거듭제곱이 아닌 shape(NPOT) 지원을 위한 mixed-radix linear layout
       - Proton 프로파일러 신규 기능
  3. **`[RFC]` 태그가 붙은 PR과 이슈**: 개별 기능 제안 역할을 한다.

---

## 2. 최근 3개월: 어떤 필요에 따라 개발했나

### 개요

| 월 | 머지 PR 수 |
|---|---|
| 2026-09 (11일부터) | 177 |
| 2026-10 | 247 |
| 2026-11 | 197 |
| 2026-12 (11일까지) | 103 |

작성자 상위: lezcano(140), peterbell10(65), Jokeren(56), antiagainst(43, AMD), ThomasRaoux(27)

주제별 월간 머지 수 (제목 키워드 기준, 한 PR이 여러 주제에 들어갈 수 있음):

| 주제 | 9월 | 10월 | 11월 | 12월 | 합계 |
|---|---|---|---|---|---|
| Membar / 동기화 | 4 | 18 | 22 | 36 | 80 |
| Sanitizer (ConSan / FPSan / GSan) | 13 | 21 | 24 | 16 | 74 |
| AMD | 41 | 79 | 54 | 16 | 190 |
| Multi-CTA / 클러스터 | 10 | 16 | 17 | 15 | 58 |
| Gluon | 11 | 17 | 16 | 8 | 52 |
| 저정밀 포맷 (FP4/6/8, MX) | 13 | 19 | 17 | 6 | 55 |
| Rubin | 1 | 1 | 1 | 4 | 7 |
| Revert | 6 | 4 | 3 | 2 | 15 |

### 2.1 최신 GPU에서 cuBLAS급 성능 내기 (Blackwell, Rubin)

배경: Blackwell(B200, GB300, SM103)과 Rubin에서 손으로 짠 라이브러리 성능을 따라잡아야 한다.

- **Two-CTA 모드 (#10676)**: PR에 직접 적은 B200 FP16 matmul 수치는 다음과 같다. 아직 약 5~15% 뒤처진다.
  - cuBLASLt: 1262~1431 TFLOP/s
  - Triton: 1163~1241 TFLOP/s
- **Multi-CTA/클러스터 관련 PR 58건**: CGA 레이아웃, 크로스 CTA 공유 메모리, 클러스터 배리어 등
- **Rubin 대응**: FA와 MoE 튜닝, TMA 유효성 검사, packed fp16 exp2, Early A Release. 12월에 PR이 몰리기 시작했다.

### 2.2 동기화 오버헤드 줄이기 (Membar, 약 80건)

배경: warp specialization, TMA, TMEM, mbarrier를 쓰는 파이프라인 커널이 늘었다. lowering 단계마다 배리어를 따로 넣다 보니 중복 배리어가 성능을 깎았다.

- **#11481 (10월 초)**: 개별 lowering이 넣던 배리어를 없애고, Membar 분석이 한곳에서 배치하도록 구조를 바꿨다. 이후 작업은 모두 이 위에 쌓였다.
- **#12752 ~ #12829 (11월)**: CFG 위에서 cut solver로 배리어 위치를 최적화하고, 분기 빈도로 가중치를 준다. async proxy fence와 클러스터 배리어도 같은 solver로 배치한다.
- **12월**: warp 단위 배리어로 범위를 줄이는 작업(#13044 등), 파이프라인된 TMEM 접근 사이의 wait 생략, 그 과정에서 생긴 버그 수정이 이어진다.
- 월별 PR 수가 4 → 18 → 22 → 36건으로 계속 늘어, 지금 가장 활발한 영역이다.

### 2.3 커널 정확성 검증 도구 (Sanitizer, 약 74건)

배경: 비동기와 warp-specialized 코드가 복잡해지면서 레이스와 수치 오류를 사람이 찾기 어려워졌다. 이를 도구로 잡으려는 흐름이다.

- **ConSan (동시성)**: TMA, multicast, 클러스터, multi-CTA 접근 추적을 정밀하게 다듬고 있다.
- **FPSan (부동소수점)**:
  - 샤드 수를 바꿔도 결과 비교가 일관되도록 하는 기능(#12881, shard-invariant attention)이 들어갔다. 분산 추론에서 결과를 검증하려는 목적으로 보인다.
  - 12월에는 오버헤드를 줄이는 10단계 스택(#13107 ~ #13115, #13054)이 머지됐다. 벤치마크는 GB300에서 Blackwell 커널 21개로 측정한다.
- **GSan (전역 메모리)**:
  - 커널 의존 그래프, 멀티 GPU(NCCL, IPC), 메모리 접근 프로파일러(#12338)가 추가됐다.
  - AMD(HIP)로 확장 중이다(#12234 머지, #13125 오픈).

### 2.4 AMD 하드웨어 지원 (190건, 전체의 약 26%)

배경: 차세대 CDNA5(gfx1250, MI450)를 지원하고, AMD 백엔드를 자체 LLVM 위에서 독립적으로 운영하려 한다.

- **CDNA5 신기능**: TDM(텐서 데이터 무버), partitioned shared layout, multi-CTA, packed FMA, HW tanh
- **AMD 전용 LLVM 분리**:
  - 별도 고정 버전의 AMD LLVM을 패키징했다(#11485).
  - MIR dump/swap 기능을 그쪽 LLVM으로 옮겼다(#12122). 덤프하는 컴파일러와 실제 배포되는 컴파일러를 일치시키려는 것이다.
- **정리**: RDNA1/2 지원 제거(#12042, "placeholder에 불과"), pre-CDNA2 지원 제거, C++20 현대화
- **Gluon AMD API**: 디스크립터 기반 buffer op를 gfx1250, RDNA4, CDNA3/4에 걸쳐 추가했다.
- 10월에 79건으로 정점을 찍은 뒤 12월에는 16건으로 줄었다. 3.9 릴리스를 앞두고 몰아서 작업한 것으로 보인다.

### 2.5 저정밀도 포맷과 수치 정확성 (약 55건)

배경: LLM 추론과 학습에서 FP4, FP6, FP8, MX 포맷을 많이 쓰게 됐다.

- **새 포맷 지원**: NVFP4 활성값에 MXFP4 가중치 조합, SM103용 FP6 TMA, fp4와 e8m0 네이티브 타입
- **수치 결과의 예측 가능성**:
  - FP fusion을 기본으로 끄는 BC-breaking 변경(#11270). 하드웨어나 컴파일러에 따라 결과가 달라지지 않게 하려는 것이다.
  - FP8 반올림 수정, fp16/bf16 상수를 한 번만 반올림하도록 변경(#12778)

### 2.6 그 밖의 흐름

- **인라인 PTX를 LLVM/NVVM으로 교체 (#12212 외 다수)**: LLVM 최적화가 개입할 수 있게 하려는 것이다. NVIDIA 전용 벡터화기 도입(#11478)도 같은 방향이다.
- **프로그래밍 모델 정리**:
  - warp 균일성 유지(#13088, #13100, #13137)
  - 컴파일러 변경과 MLIR 테스트를 프론트엔드에서 도달 가능한 IR로 한정하는 규칙(#12667)
- **생태계 요구**:
  - triton-ext 심볼 버저닝(#12371, Intel 등 외부 백엔드용)
  - free-threaded Python(3.14t, 3.15t) wheel
  - 런치 오버헤드 감소(#13035)
- **안정성 비용**: 3개월간 revert 15건. 큰 구조 변경을 빠르게 넣고 문제가 생기면 되돌리는 방식으로 개발하고 있다.

### 시기별 흐름

| 시기 | 중심 |
|---|---|
| 9월 | 3.9 준비, 수치 정확성(FP fusion 기본값 변경), AMD LLVM 분리 |
| 10월 | 3.9 브랜치 cut과 릴리스(10/27), AMD CDNA5 집중, Membar 구조 개편 시작, two-CTA |
| 11월 | Membar cut solver, ConSan multi-CTA, FP6/NVFP4, Gluon API 확장 |
| 12월 | Membar 세부 최적화, FPSan 성능, Rubin 대응 (3.10 대상) |

---

## 3. 이번 달(2026-12) 상세

PR 작성 상위는 lezcano 38건(36건 머지)과 pawelszczerbuk 29건이다.

| 주제 | PR 수 (머지) | 내용 |
|---|---|---|
| Membar | 35 (32) | 배리어 범위 축소, 정확한 cut 탐색, TMEM과 비동기 wait 생략, 디스크립터 추적 정밀화, cross-CTA 분리(revert 후 재반영) |
| FPSan | 26 (10) | MMA 에뮬레이션 최적화 스택. 후속 PR 약 15건이 오픈 상태 |
| AMD | 18 (5) | GL2 prefetch, FpToFp 정리, gfx1250 atomic, TDM fusion |
| NVIDIA | 18 (9) | WGMMA 누산 버그 수정, ptxas 13.5.79, sparse WGMMA(WIP) |
| Gluon | 12 (4) | Rubin TMA 포맷 추론, packed fp16 exp2, CLC multi-CTA matmul |
| ConSan / GSan | 5 | ConSan 버그 수정 4건, AMDGPU용 GSan 대형 PR(#13125, +7.7k줄) |

---

## 4. 결론

현재 Triton 개발의 중심은 두 가지다.

1. **Blackwell과 Rubin급 하드웨어에서 손으로 짠 커널 성능을 내는 것**: multi-CTA, two-CTA, TMA/TMEM, warp specialization
2. **그 과정에서 늘어난 비동기 코드의 복잡도를 감당하는 것**: 컴파일러 쪽은 Membar, 검증 쪽은 ConSan/FPSan/GSan

AMD 쪽은 같은 목표를 CDNA5(gfx1250, MI450)에서 따로 추진하고 있다. 공식 로드맵이 없으므로 앞으로의 방향은 PR 흐름, 커뮤니티 미팅 노트, RFC를 함께 보며 추적해야 한다.
