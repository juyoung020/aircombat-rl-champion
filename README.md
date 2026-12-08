# 종이비행기 — 드론 강화학습 기말 프로젝트 🏆 34명 중 1위

한국항공대학교 2026-2학기 **드론 강화학습** 기말 과제 *AI Pilot 2D Dogfight* (교수님 환경 inmo-jang/aircombat-rl) 에서 수강생 **34명 중 1위**를 한 policy와 학습 코드입니다.

<p align="center"><img src="images/cover.gif" width="720"></p>

📑 **[발표자료](https://view.officeapps.live.com/op/view.aspx?src=https%3A%2F%2Fraw.githubusercontent.com%2Fjuyoung020%2Faircombat-rl-champion%2Fmain%2Fpresentation%2Ffinal_presentation.pptx)** (웹에서 바로 보기 · [pptx 다운로드](https://raw.githubusercontent.com/juyoung020/aircombat-rl-champion/main/presentation/final_presentation.pptx))

## 기말 프로젝트 결과

교수님 결과 사이트 KAU-AI-PILOT 2026 — 정책 34개, 4개 조 조별 리그(대진 128번) 후 각 조 1·2위 8명이 본선 토너먼트. 대진마다 5판 (나란히 2 · 추격 2 · 정면 1).

| 순위 | 팀 |
|---|---|
| 🥇 우승 | **종이비행기** (이 저장소) |
| 🥈 준우승 | 오징어집 |
| 🥉 3위 | 무엇이 두려우랴 무적의 사나이 |
| 4위 | 라영짱 |

**종이비행기 경기 기록**

| 단계 | 상대 | 결과 |
|---|---|---|
| 조별 리그 (B조, 8팀) | 7개 팀 | **7승 0무 0패, 조 1위** (판 23승 10무 2패) |
| 8강 | 셰리피트 (A조 2위) | **3 : 0** |
| 4강 | 무엇이 두려우랴 무적의 사나이 (D조 1위) | **2 : 1** |
| 결승 | 오징어집 (D조 2위) | **4 : 0** |

### 결과 화면 (누르면 원본)

<table>
<tr><td align="center" valign="top" width="50%"><a href="images/tournament/1_본선_토너먼트.png"><img src="images/thumbs/knockout.jpg" width="400"></a><br><sub>본선 토너먼트</sub></td><td align="center" valign="top" width="50%"><a href="images/tournament/2_조별_순위표.png"><img src="images/thumbs/standings.jpg" width="400"></a><br><sub>조별 순위표 (예선, B조 1위)</sub></td></tr>
<tr><td align="center" valign="top" width="50%"><a href="images/tournament/3_대진_현황.png"><img src="images/thumbs/matches.jpg" width="400"></a><br><sub>조별 대진 현황 128경기</sub></td><td align="center" valign="top" width="50%"><a href="images/tournament/4_2026_기록.png"><img src="images/thumbs/record.jpg" width="400"></a><br><sub>대회 기록 페이지</sub></td></tr>
<tr><td align="center" valign="top" width="50%"><a href="images/tournament_final.png"><img src="images/thumbs/final_v2.jpg" width="400"></a><br><sub>발표회 결과 화면</sub></td></tr>
</table>

## 핵심 전략 — 기수 명령만으로 고도 낮추기

<p align="center"><img src="images/altitude_trick.gif" width="720"></p>

- 우리가 보낼 수 있는 명령은 **기수(heading) 변화와 속도 변화 두 개뿐**입니다. 고도 명령은 없고, 교수님 환경의 저수준 컨트롤러(오토파일럿)가 고도를 지키도록 막혀 있습니다.
- 그런데 기수 명령을 크게 주면 오토파일럿이 뱅크를 깊게 걸고, 양력이 옆으로 기울면서 기체가 아래로 내려갑니다. policy는 **기수만 조종해서 고도를 낮추는 법**을 스스로 배웠습니다 (예: 나란히 출발에서 선회하며 약 780 ft 하강).
- 고도가 기준에서 **±1,000 ft를 넘으면 실격**이라, 실격선을 넘지 않는 범위 안에서만 내려가도록 학습했습니다.
- 그 결과 기수를 아래로 기울인 선회, 곧 **슬라이스(slice)** 를 잘 활용합니다. 고도를 속도로 바꿔 상대보다 빨리 돌아 먼저 꼬리를 잡습니다.

## 병렬화 · 속도 최적화

| 학습 환경 | |
|---|---|
| PC | Ryzen 9 9950X · RAM 64 GB · Windows 11 |
| GPU | RTX 5070 Ti 16 GB 한 장 |
| 보조 | 리눅스 PC 1대 (출발별 이어 학습 일부) |
| 동시 판 수 | GPU 한 장에서 판 130,944개 |
| 처리량 | GPU 초당 64만 ~ 300만 스텝 · CPU 초당 4,200 스텝 |
| 총 학습 시간 | GPU 한 장으로 약 3.3일 (CPU로만: 코어 1개 54년 · 8코어 6.8년 · 16코어 3.4년) |

교수님 환경(JSBSim, CPU)은 코어 하나에 초당 약 4,200 스텝이라, 이대로면 총 4,500억 스텝 학습에 16코어 CPU로 **약 3.4년**이 걸립니다. 학습 전체를 GPU로 옮겨 **RTX 5070 Ti 한 장으로 약 3.3일**에 끝냈습니다 (16코어 CPU의 약 380배).

- **비행 물리를 CUDA로 직접 포팅**: F-16 JSBSim 비행 모델을 GPU 배치 연산으로 다시 짜고, 원본 JSBSim과 프레임 단위로 같은 숫자가 나오는지 대조했습니다. 판 130,944개 동시, 엔진만 **345배**, 학습 한 바퀴 전체 **125배** (CPU 경로 대비).
- **CUDA 호출 병목 제거**: PyTorch 연산을 나열하면 물리 서브스텝 하나에 커널이 1,049개 호출되어, 계산보다 커널 실행 대기가 더 길었습니다. 손으로 짠 **융합 커널 1개**(스레드 하나 = 기체 하나, 상태는 레지스터)로 바꿔 결정 한 스텝 **24.2 ms → 0.27 ms (90배)**. 롤아웃은 CUDA Graph로 묶어 파이썬이 끼어드는 시간을 없앴고, 이터당 CPU↔GPU 동기화를 **1,305회 → 58회**로 줄였습니다.
- **복사 구조 줄이기**: 커널이 torch 텐서를 제자리에서 읽고 쓰게 해 상태를 옮기지 않습니다. 미니배치를 버퍼에서 바로 모아 정규화까지 한 커널로 처리하고(2.2배, 값 비트 동일), 미니배치마다 하던 쓸데없는 복사를 없앴습니다 (586 → 375 µs).
- **역전파를 바로**: PPO 손실 사슬(log_softmax · ratio · clip · entropy · value) 전체를 커널 하나로 만들어, 손실과 함께 **출력층 경사를 바로 계산해 몸통 역전파로 넘깁니다** (손실 쪽 autograd 그래프 없음). 몸통 MLP의 순전파·역전파도 Triton 융합 커널(bf16, Blackwell FP8 GEMM)로 짜서 경사 한 번 **27.0 → 17.7 ms**, 이터 **15.6 → 12.9 s**.
- **실험·평가도 GPU로 포팅**: 검증 대전, 상대별 승률 측정, 우리 모델 3,297개 스위스 토너먼트(13라운드)까지 GPU 시뮬레이터로 돌렸습니다. GPU 판정은 CPU 판(교수님 JSBSim 환경)과 같은 결과가 나오는지 대조했고, 최종 제출 후보는 교수님 판정 코드로 다시 확인했습니다.

자세한 기록: `docs/학습_루프_속도.md`, `docs/CUDA_융합커널_만들기.md`, `docs/GPU시뮬레이터_JSBSim_포팅.md`, `docs/학습속도_최적화_방법론.md`

## 한 줄 요약

PPO + Self-play(Exploiter 포함)로 학습한 MLP policy. 교수님 환경의 JSBSim 비행 물리를 CUDA로 옮겨 GPU 한 장에서 판 13만 개를 동시에 돌렸고, 출발 상황(나란히 · 정면 · 쫓음 · 쫓김)마다 따로 이어 학습한 policy를 판 첫 observation으로 골라 씁니다.

## 접근

- **GPU 병렬화**: JSBSim → CUDA 커널, 원본과 프레임 단위로 맞춤. 판 130,944개 동시, 초당 64만~300만 스텝 (CPU 4,200 스텝). 총 약 4,500억 스텝.
- **State 108칸**: 상대 기하, 나/상대 비행 상태(받음각 · 선회율 · G · 에너지 여유 Ps), 무기 판정, 예측 위치, 상대 명령 추정, 2·8·30초 기억 등. 남은 시간 1칸은 critic만 봄.
- **Action**: discrete 두 head — 기수 변화 121칸(±30°, 0.5° 간격) × 속도 변화 81칸(±20 kt). 평가에선 argmax. 같은 조건에서 continuous와 맞붙여 96 : 4로 이겨 discrete를 채택.
- **Reward**: 결과만 — 스텝마다 `0.5 × 상대 체력 감소 − 0.05 × 내 체력 감소`, 판 끝 격추승 +1.5 · 판정승 +0.7 · 무승부/패배 −1. γ = 0.9995.
- **Network**: Actor · Critic 분리, MLP 512 × 512 tanh. Critic은 privileged 14칸(상대 실제 명령 등)을 추가로 봄.
- **PPO**: rollout 30 스텝 × 130,944판, 미니배치 65,536, 에폭 2, GAE λ 0.99, clip 0.2, 엔트로피 계수는 목표 엔트로피에 맞춰 매 이터 조정.
- **Opponent pool 단계**: ① Self-play + Exploiter (1.4일) → ② 모델 약 1,800개를 가중치 cosine 0.98로 묶어 대표 222명 pool, 다 이기면 쉬운 절반 제거 (1.4일) → ③ 출발 상황별 전문 policy 이어 학습 (0.5일).
- **최종 제출 (하이브리드)**: 나란히 / 쫓음 / 쫓김 / 정면 마다 다른 체크포인트. 교수님 판정 코드로 상대 64개 × 5대진 **315승 1패 4무**.
- MCTS · 탐색 없음 (policy network 한 번 계산). 규칙은 출발 판별 조건문 하나뿐.

## 폴더

| 경로 | 내용 |
|---|---|
| `submission/2024130045_JuyoungKim/` | 기말 제출본 (`policy.py`, `policy_net.zip`, `wrappers.py`) |
| `submission/bot_checks/` | 교수님 기본 봇(ace · pursuit · lead · circler · evader 등) 상대 확인 결과 |
| `student/` | 학습 코드 — GPU 시뮬레이터·PPO(`gpu/`), 관측·보상·리그, 학습 뷰어(`viewer/`), 시험(`test/`) |
| `presentation/` | 기말 [발표자료](https://view.officeapps.live.com/op/view.aspx?src=https%3A%2F%2Fraw.githubusercontent.com%2Fjuyoung020%2Faircombat-rl-champion%2Fmain%2Fpresentation%2Ffinal_presentation.pptx) (`final_presentation.pptx`) |
| `images/` | 결과 사이트 캡처(본선 · 조별 순위표 · 대진 현황 · 기록)와 결과 화면 사진 |
| `workspace/` | 실험 · 평가 도구 전부 — 대전 · 스위스 토너먼트 · 출발별 하이브리드 탐색(`hunt/hybrid`), 학습 실행 스크립트(`hunt/*/train.sh`), 룰베이스 봇(`bt2`·`bt3`), 관측 실험(`obs9`) 등 |
| `tools/` | 교수님 저장소 `tools/` 에 더한 검증 반복 스크립트 |
| `docs/` | 학습 환경 · GPU 시뮬레이터 · 관측 · 보상 · 리그 · 속도 최적화 · 룰베이스 봇 · 운영 기록 문서 (목차 `docs/README.md`) |

## 실행

1. 교수님 저장소 inmo-jang/aircombat-rl 을 받아 환경을 설치합니다.
2. `submission/2024130045_JuyoungKim/` 폴더를 기말 템플릿의 `players/` 아래에 넣고 교수님 대전 스크립트로 돌립니다.
3. 학습 코드 `student/` 와 `workspace/`, `tools/` 는 교수님 저장소 루트에 그대로 두고 실행하는 구조입니다 (CUDA GPU 필요). 학습 실행 · 학습 중 설정 바꾸기 · 검사 방법은 `student/CLAUDE.md` 와 `docs/README.md` 에 있습니다.
4. 학습된 체크포인트는 용량이 커서 저장소에 넣지 않았습니다 (제출본 가중치만 `submission/` 에 있음).

## 링크

- 교수님 환경 저장소 (aircombat-rl): https://github.com/inmo-jang/aircombat-rl
- 결과 사이트 (KAU-AI-PILOT 2026): https://aircombat-leaderboard.inmo-jang.workers.dev/
- 교전 규칙: https://inmo-jang.github.io/aircombat-rl/rules.html

---
환경 · 비행 물리 · 교전 규칙은 장인모 교수님의 aircombat-rl 입니다. 이 저장소는 그 위에 만든 학생 코드와 결과물만 담습니다.
