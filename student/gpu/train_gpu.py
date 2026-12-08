"""GPU PPO -- `gpu/vec.py` 위에서 롤아웃부터 업데이트까지 전부 디바이스에서 끝낸다.

    python gpu/train_gpu.py --envs 240 --steps 200000             # 소규모 시험
    python gpu/train_gpu.py --bench                               # 속도표만
    python gpu/train_gpu.py --steps 100000000                     # 본학습 (승인 뒤)
    python gpu/train_gpu.py --resume g0_20260917-170220           # 이어받기

**`--envs` 는 48 의 배수여야 한다** (240 = 48x5).  `--league` 가 기본 켜짐이고
리그는 환경 축을 좌석 48 블록으로 자르기 때문이다 -- 배수가 아니면 터진다.
배수를 맞추기 싫으면 `--no-league` 를 같이 줘라.

**BC 는 안 쓴다** (2026-09-17 사용자 결정).  `my_network.INIT_FROM = None`,
`BC_ANCHOR = 0.0` 이라 워밍스타트도 앵커도 자동으로 빠진다 -- 정책이 여러 스타일을
찾는 것을 BC 가 한 스타일로 끌어당기기 때문이다.  **붕괴 방지의 몫이 그만큼
보조 예측 head 로 넘어갔다**: `train/aux_loss` 가 내려가다 평평해지면서 정책
반응성이 죽으면 몸통이 무너지는 신호다 (`my_probe` 를 손으로 돌리기 전에 곡선에서
먼저 보인다).

**판 하나는 결정 4,000 개다** (200 s x 20 Hz).  그래서 `--envs B` 로 돌릴 때
판이 하나라도 끝나려면 최소 `B x 4,000` 스텝이 필요하다 -- 기본값(환경 65,472)
이면 **2 억 6,200 만 스텝**이다.  이터로 세면 `올림(4,000 / n_steps)` 이라
기본값(`n_steps` 96)에서 **42 이터**이고, 실측 13.7 초/이터(`runs/g0probe`,
기본 설정)라 **약 9.6 분**을 지나야 첫 승률이 찍힌다.  "20 만 스텝" 짜리 시험은
크래시·NaN·손실 곡선만 본다 (판 기록은 0 줄이 정상이다).

## 왜 SB3 를 버리지 않았나 -- 버리지 **못한** 것이 아니라 반만 썼다

요구는 둘이 충돌한다.

    (1) 데이터가 GPU 를 떠나면 안 된다
    (2) 기존 CPU 학습과 알고리즘·하이퍼파라미터가 같아야 비교가 된다

SB3 `PPO` 에서 (1) 을 깨는 곳은 **`RolloutBuffer` 하나뿐**이다.  그것은 numpy
배열이고 `collect_rollouts` 가 매 스텝 `VecEnv` 에서 numpy 를 받아 채운다.
4096 x 128 롤아웃이면 관측만 4096x128x196x4 = **411 MB 를 스텝마다 쪼개어
PCIe 로 왕복**시키는 셈이라, 1,390 배가 거기서 통째로 사라진다.

반면 `PPO.train()` 은 버퍼가 내주는 **텐서만** 본다.  `rollout_buffer.get(batch)`
가 `RolloutBufferSamples` 를 내주면 그 안이 cuda 텐서인지 cpu 텐서인지 묻지
않는다.  그래서 이 파일은

    롤아웃 수집   직접 짠다 (`collect`)      -- GPU 텐서를 GPU 버퍼에 쓴다
    GAE          직접 짠다 (`_GpuBuffer`)   -- SB3 식을 그대로 텐서로
    업데이트      **SB3 것을 그대로 부른다** (`my_network._PPO.train`)

로 갈랐다.  업데이트를 옮겨 적지 않았으므로 클리핑·어드밴티지 정규화·`target_kl`
조기중단·`vf_coef`·`max_grad_norm` 이 CPU 학습과 **같은 코드**다.  덤으로
`my_network._PPO` 가 얹는 **BC 앵커**와 **엔트로피 목표 제어**도 손대지 않고
그대로 따라온다 (그 둘은 `_PPO.train()` 안에 있다).

하이퍼파라미터도 옮겨 적지 않는다 -- `my_network` 에서 **읽는다**.  숫자를 두
군데 두면 언젠가 갈라지고, 갈라진 뒤에는 두 실행을 비교할 수 없다.

## 배치·롤아웃·미니배치 -- 재어 보고 정했다

CPU 는 러너 28 x `N_STEPS` 128 = 3,584 스텝 롤아웃, 미니배치 896(= 롤아웃/4),
10 에폭 -> 롤아웃당 **40 번**의 경사 갱신이었다.  그것을 그대로 키우면 안 된다는
것이 `--bench` 로 잰 아래 두 표의 요지다.

### 잰 것 1 -- 한 스텝을 통째로 CUDA 그래프로 뜬다

이 파이프의 병목은 계산이 아니라 **커널 실행 대기**였다 (Windows WDDM, 커널당
20 us 대).  물리·관측·보상 세 계층이 전부 제자리 갱신으로 바뀌어 캡처가 가능해진
뒤, `gpu/vec.py` 가 **엔진 + 관측 + 보상 + 프레임스택을 한 그래프**로 뜬다
(`--graph full`, 기본값).  환경 4,096 · 미니배치 8,192 · 상대 self 기준:

    그래프        롤아웃/s    업데이트/s     전체/s
    engine 만      59,935     159,657      43,576
    full          246,452     211,930     113,946     <- 롤아웃 4.1 배, 전체 2.6 배

`--selftest` 의 `그래프-eager 대조` 가 두 경로의 값을 **최대오차 0** 으로 묶는다.

### 잰 것 2 -- 이제 병목은 업데이트다.  미니배치를 키워라

    미니배치     업데이트/s   (환경 16,384, n_steps 128, 10 에폭)
     8,192       271,831
    16,384       404,796
    32,768       634,885
    65,536       812,453

경사 한 번의 비용이 미니배치에 거의 안 붙는 구간(SB3 `train()` 이 미니배치마다
거는 동기화 다섯 번이 비용의 대부분이다)이라 **키우는 것이 거의 공짜**다.
`LEARNING_RATE` 는 CPU 와 비교해야 하므로 올리지 않았다 -- 대신 같은 시간에 더
많은 표본으로 경사를 잰다.

### 잰 것 3 -- 스텝 비용은 환경 수에 거의 안 붙는다

한 스텝에 실제로 걸리는 시간이 환경 4,080 에서 17.5 ms, 16,368 에서 19.9 ms 다.  **환경이
4 배인데 14 % 만 는다** -- 그러니 환경을 늘리는 것은 사실상 공짜로 표본이 4 배다.
VRAM 도 제약이 아니다 (아래 프레임 버퍼 절감 뒤 실측 peak):

    환경 4,080 x 128   0.72 GiB        환경 16,368 x 64   0.98 GiB
    환경 32,736 x 64   1.42 GiB        (카드는 15.9 GiB)

반면 롤아웃 한 벌에 실제로 걸리는 시간는 `n_steps x 17~20 ms` 로 **환경 수와 거의 무관**하다.
그래서 **롤아웃에 몇 샘플이 들어가는지는 환경 수가, 정책이 얼마나 자주 갱신되는지는
`n_steps` 가** 정한다.  둘을 따로 돌려야 한다.

### 기본값 -- 벽까지 올려 보고 골랐다

`n_steps` 는 **64 로 고정**하고(아래 근거) 환경 수만 올리며 잰 것이다.
`--bench --n-steps 64 --sweep-batch 65536`, 전부 48 의 배수.

> 🔴 **이 표는 `--n-steps 64`·착취자 없이 잰 것이고, 둘 다 지금 기본값이
> 아니다.**  `n_steps` 는 96 으로 올랐고(아래 "`n_steps` 는 96 이 바닥이다")
> 착취자 셋이 기본으로 같이 돈다.  측정 자체는 유효하다 -- 환경 수를 고르는
> 데 쓴 표이고 그 비교는 세 조건이 같으니 그대로다.  **지금 설정의 실측은
> 아래 "지금 기본값에서 실제로 도는 값" 에 따로 적었다.**

**이 표는 `--bench` 를 실제 학습 설정으로 맞춘 뒤 다시 잰 것이다** (2026-09-17).
전에는 벤치가 TF32 를 안 켜고, 리그를 안 쓰고, aux head 를 안 붙이고, 판 기록을
안 내렸다 -- 학습과 **다른 기계에서 잰 표**로 기본값을 고르고 있었다.  자세한
것은 `bench()` 머리말에 적었다.  네 오차가 서로 반대 방향이라 16,368 의 전체
steps/s 는 우연히 거의 같게 나온다 (399,358 -> 406,709).  **그래서 못 알아챘다.**

     환경      롤아웃      미니배치   전체/s   롤아웃/s  업데이트/s  upd%  이터초  이터/s  경사/s  VRAM
    16,368   1,047,552    65,536   406,709    895,703   745,275  55%   2.58  0.388   62.1  1.04G
    32,736   2,095,104    65,536   484,777  1,390,311   744,443  65%   4.32  0.231   74.0  1.96G
  **65,472** **4,190,208** **65,536** **525,692** **1,810,962** **740,790** **71%** **7.97** **0.125** **80.3** **3.08G**
   130,944   8,380,416    65,536   540,833  2,010,892   739,840  73%  15.50  0.065   82.6  5.59G
   261,888  16,760,832    65,536   538,760  1,997,855   737,711  73%  31.11  0.032   82.3 10.62G

**벽이 어디인지부터.**  환경을 두 배씩 올리면 롤아웃 처리량이
0.90M -> 1.39M -> 1.81M -> 2.01M -> 2.00M 으로 **포화한다.**  130,944 위로는 환경을
늘려도 안 는다 (-0.6 %).  **롤아웃의 벽은 약 2.01M steps/s** 다.  거기까지 오르는
이유는 커널 실행 대기(WDDM)가 환경 수로 나뉘어서고, 멈추는 이유는 계산
바운드로 넘어가서다.  **업데이트는 환경 수와 무관하게 740K steps/s 로 평평하다**
-- 업데이트 일감은 표본 수에 정비례하므로 당연하고, 그래서 환경을 늘릴수록
이터에서 업데이트가 차지하는 몫만 커진다 (55 % -> 73 %).

    전체 steps/s 의 천장 = 1 / (1/2.01M + 1/0.74M) = 약 542K

**즉 롤아웃을 공짜로 만들어도 542K 위로는 못 간다.**  남은 여유는 전부 업데이트에
있는데, 그쪽은 MLP 순전파·역전파가 85 % 라 수치를 안 바꾸고는 더 못 줄인다
(`train_step` 머리말).

**VRAM 은 130,944 까지만 여유다.**  261,888 은 10.62 GiB 로 카드(15.9)의 2/3 다 --
앞서 "VRAM 은 벽이 아니다" 라고 적힌 것은 aux head 를 안 붙이고 잰 값이었다
(aux 는 롤아웃마다 `T x B x 2 x 9` 짜리 상태 버퍼를 든다).

**눈금이 둘이고 서로 반대다.  하나로 합치지 않는다.**

    이터/s  = 초당 정책이 갱신되는 횟수.  환경을 늘리면 **떨어진다** (0.388 -> 0.032)
    경사/s  = 초당 경사 갱신 횟수.        환경을 늘리면 **오른다** (62.1 -> 82.6)

**한 가지는 표에 안 보이니 같이 적어 둔다.**  경사 갱신 횟수는 **스텝 예산이
같으면 환경 수와 무관하다** (`n_epochs x 스텝수 / 미니배치` 이고 셋 다 안 변한다).
1 억 스텝이면 어느 줄에서든 경사가 15,300 번이다.  환경을 늘려서 사는 것은
**실제 걸리는 시간뿐**이고(1 억 스텝이 16,368 에서 246 초, 65,472 에서 190 초), 파는 것은
**그 경사들이 몇 개의 서로 다른 정책이 모은 데이터를 쓰느냐**다 (95 번 -> 24 번).
뒤엣것은 PPO 가 클리핑과 `target_kl` 로 막고 있는 바로 그 신선도라, **이 벤치로는
값을 매길 수 없다.**

**환경 수 기본값은 `--envs 65472`, 미니배치는 `--batch-size 65536`** 이다
(이 표에서 525,692 steps/s, CPU 경로 4,200 의 **125 배** -- 다시 적지만
`--n-steps 64`·착취자 없이 잰 값이다).  거기가 무릎인 이유:

    16,368 -> 32,736    전체 +19.2 %
    32,736 -> 65,472    전체  +8.4 %      <- 여기까지
    65,472 -> 130,944   전체  +2.9 %      <- 환경 2 배에 3 % 면 안 산다
   130,944 -> 261,888   전체  -0.4 %

즉 **한계 이득이 5 % 아래로 떨어지기 직전의 마지막 자리**다.  같이 보면
경사/s 가 최대값(82.6)의 97 % 인데 이터/s 는 130,944 의 **두 배**이고,
VRAM 은 3.08 GiB 로 아직 여유 구간이다.

> **되돌리기는 플래그 하나다.**  위 "신선도" 값을 모르는 채로 4 배를 올린
> 것이므로, 보수적으로 가려면 `--envs 16368` 이면 된다 (커밋된 검증 통과 값).
> 사는 것은 실제 걸리는 시간 1.29 배, 파는 것은 이터/s 3.1 배다.

**`n_steps` 는 96 이 바닥이다.**  `GAMMA x GAE_LAMBDA` = 0.9995 x 0.99 = 0.9895 의
유효 지평이 `1/(1-0.9895)` = 약 95 스텝이라 **96 은 GAE 창이 지평을 덮고 64 는
못 덮는다.**  처리량은 `n_steps` 에 거의 안 붙으므로 64 로 줄여도 안 빨라지고
창만 잃는다.  (2026-09-18 이전에는 0.999 x 0.98 = 0.979, 지평 48 스텝이라 64 가
바닥이었다.  **두 상수는 같이 움직여야 한다** -- `N_STEPS` 주석에 같은 경고가
있다.)  `my_network.N_STEPS` 는 128 이지만
**여기서는 안 따른다** -- 그 값은 "킬 시퀀스(중앙 79 스텝)가 한 창에 들어가야
한다" 는 CPU 쪽 근거인데, GAE 는 창 끝에서 `V(s_T)` 로 부트스트랩하므로 창이
지평만 덮으면 신용이 안 끊긴다.  128 로 두면 롤아웃만 두 배가 되어 표본 효율을 잃는다.

`LEARNING_RATE` 는 **안 올렸다** (미니배치가 CPU 의 73 배인데도).

**환경 수는 48 의 배수**여야 한다 (65,472 = 48x1364, 130,944 = 48x2728).
`gpu/league.py` 가 환경 축을 좌석 48 블록으로 자르는데 `SeatPlan.block` 이 올림
나눗셈이라 배수가 아니면 마지막 좌석만 작아지고(48 x 16,384 이면 342 : 310) 그
좌석만 Elo 표본이 얇아진다.  `GpuVec` 이 리그를 받으면 배수가 아닐 때 **터진다**.

> **"더 빠르다" 까지만 읽어라.**  큰 배치는 처리량을 늘리는 대신 표본당 효율을
> 떨어뜨린다.  어느 쪽이 이기는지는 이 표가 아니라 **실제 학습 곡선**으로만
> 안다.  본학습을 걸 때 `65472 x 64 x 65536` 과 `16368 x 64 x 65536` 을 같은
> 스텝 예산으로 짧게 붙여 보고 정하기를 권한다 (전자가 이터/s 는 1/3, 경사/s 는
> 1.36 배다 -- 곡선이 어느 쪽을 따르는지가 답이다).

### 지금 기본값에서 실제로 도는 값 -- 위 표가 아니라 **살아 있는 실행**의 실측

위 표는 `n_steps` 64·착취자 없이 잰 것이라 지금 설정과 다르다.  아래는
`runs/g0probe` (기본값 그대로: 환경 65,472 · `n_steps` 96 · 미니배치 65,536 ·
에폭 10 · 리그 48 좌석 · 착취자 press/guard/drain) 에서 **이터 4,905 -> 5,220 의
315 이터를 4,308 초**에 돈 것이다.

    이터 하나            13.7 s     (`progress.json` 의 `time/rollout_s` 4.2 s
                                    + `time/update_s` 6.3 s, 남는 3.2 s 가
                                    착취자 셋 갱신 + 기록이다)
    한 이터에 굴리는 것   6,285,312 스텝 = 65,472 환경 x 96
    그중 Main 이 배우는 것 4,321,152 스텝 = 45,012 환경 x 96 (좌석 33/48)
    착취자 셋            1,964,160 스텝 = 20,460 환경 x 96 (좌석 5 씩)
    Main 기준 처리량      316,000 steps/s
    판 하나              42 이터      스냅샷 간격  63 이터

**위 표(525,692 steps/s)보다 낮은 것이 정상이다.**  숫자가 세는 대상이 다르다 --
표는 배치 전체를 분자로 놓고 착취자 없이 쟀고, 여기 316,000 은 **Main 좌석만**을
분자로 놓은 값이다.  배치 전체로 세면 6,285,312 / 13.7 = 459,000 steps/s 다.

### 롤아웃 버퍼는 프레임만 든다

관측을 쌓인 196 차원으로 저장하면 연속 스텝끼리 3/4 이 같은 값이라 VRAM 을 네 배
쓴다.  49 차원만 저장하고 미니배치에서 다시 쌓는다 (`_GpuBuffer.stack_rows`).

    환경 16,384 x n_steps 128 의 관측 텐서:   1.64 GB -> 0.42 GB
    (= 128 x 16,384 x 196 x 4 B  ->  (128+3) x 16,384 x 49 x 4 B.
     앞 3 칸은 `lag`.  `--selftest` 가 쓰는 식 그대로다)

`--selftest` 가 재조립을 실제 롤아웃과 **최대오차 0** 으로 대조한다 (판 경계와
롤아웃 경계를 모두 포함해서).  이 절감으로 환경 32,768 (롤아웃 4.19 M) 까지
16 GB 안에서 돌았다.

## 저장 형식

`model.save()` -- SB3 zip 그대로다.  `my_network.load`(= `PPO.load`)가 읽고,
`my_h2h.py <zip> ace` 가 실제 JSBSim 에서 붙일 수 있다.  정책 구조를
`my_network.policy_kwargs()` 에서 가져오므로 CPU 실행의 zip 과 층·폭이 같다.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import weakref
import sys
import time
from pathlib import Path

# 🔴 **우리 학습 방식 = 기본값 (2026-11-26 사용자: "인자 안 붙여도 처음 보는 사람이 받아서 우리처럼 학습하게").**
# 아래 환경 변수는 **이미 정해져 있지 않을 때만** 채운다 (`setdefault`) -- 다른 값을 쓰려면 실행 전에 지정한다
# (예 옛 9 칸 실행 이어받기: AIRCOMBAT_ACTION_GRID= 빈 값).  뒤의 import 들이 모듈을 읽을 때 이 값을 보므로 맨 앞에 둔다.
_STUDENT = Path(__file__).resolve().parent.parent
for _k, _v in {
    "AIRCOMBAT_ACTION_GRID": "q27",            # 행동 격자 q27 (기수 9 x 속도 3, 연속 모드로 제출)
    "AIRCOMBAT_SWAP_P": "0.5",                 # 좌석(빨강 · 파랑) 반반
    "AIRCOMBAT_FOE_NOTE_DELTAS": "1",
    "AIRCOMBAT_TAIL_START_P": "0",             # 꼬리 배치 끔 -- 교수님 스폰 100 %
    "AIRCOMBAT_TAIL_CHASED_P": "0.67",
    "AIRCOMBAT_TAIL_DIST_M": "1200,3500",
    "AIRCOMBAT_REWARD_FILE": str(_STUDENT / "reward" / "v10" / "reward.yaml"),       # 보상 판 10
    "AIRCOMBAT_REWARD_PLUGIN": str(_STUDENT / "reward" / "v10" / "plugin_v10.py"),
    "AIRCOMBAT_EXP_REWARD_FILE": str(_STUDENT / "reward" / "v10" / "exploiters.yaml"),
    # 엔트로피 목표 제어 (11-26 사용자): 계단 감쇠로 이터 900 에 엔트로피 0.16 (최대의 5 %) 까지 무너져 목표 제어로 되돌림.
    # Main 1.0 (ln27 3.30 의 30 %, 예전 1.82 보다 낮게 -- 흔들림은 줄이고 바닥은 받친다), 착취자 1.8 (약점 찾기라 더 넓게)
    "AIRCOMBAT_ENT_TARGET": "1.0",
    "AIRCOMBAT_EXP_ENT_TARGET": "1.8",
}.items():
    os.environ.setdefault(_k, _v)

import numpy as np
import torch

HERE = Path(__file__).resolve().parent

#: 킥스타트(`--kick`)를 받는 Main 모델의 id.  None 이면 킥스타트 없음 (BC 앵커는 예전 그대로).
KICK_MODEL_ID = None
#: 흡수 (`--absorb`, 킥스타팅 -- `gpu/absorb.py`).  None 이면 없음.  켜져 있으면 Main 롤아웃이 선생 log 확률을 담고
#: Main 업데이트가 `lambda * KL(선생 || 학생)` 을 더한다.
ABSORB = None


def _ab_owner(m):
    """모델 `m` 의 흡수 객체 (켜졌든 꺼졌든) -- 없으면 None."""
    return ABSORB if (ABSORB is not None and ABSORB.model_id == id(m)) else None


def _ab_on(m):
    """모델 `m` 의 **켜진** 흡수 객체 -- 없으면 None."""
    a = _ab_owner(m)
    return a if (a is not None and a.on) else None


if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import gymnasium as gym                                       # noqa: E402
from torch.distributions import Categorical                   # noqa: E402
from stable_baselines3.common.logger import Logger            # noqa: E402
from stable_baselines3.common.type_aliases import (           # noqa: E402
    RolloutBufferSamples)
from stable_baselines3.common.vec_env import DummyVecEnv      # noqa: E402

import my_network as N                                        # noqa: E402
from my_env_config import TRAIN_T_MAX as _TRAIN_T_MAX         # noqa: E402
import my_runlog                                              # noqa: E402
import torch.nn as nn                                         # noqa: E402
from gpu import combat as C                                   # noqa: E402
from gpu import league_math as _LM                           # noqa: E402
from gpu.vec import (AUX_DIM, AUX_HORIZON, EP_COLS, GpuVec,   # noqa: E402
                     aux_targets)
from gpu.vec import (AUX2_PRIV, AUX2_CORE_DIM, AUX2_DIM, AUX2_DMG, AUX2_ENG, AUX2_EXPAND,  # noqa: E402
                     AUX2_GROUPS, AUX2_RESID, aux_targets_v2)
from my_runlog import (FRAME_COLS, REPLAY_EXP_KEEP,            # noqa: E402
                       REPLAY_FRAMES, REPLAY_KEEP,
                       REPLAY_PIN_KEEP, RunLog)

# 🔴 **분포 인자 검증을 프로세스 전체에서 끈다** (2026-09-23).
#
# `_Slot._step` 은 2026-09-21 에 미니배치마다 `Categorical(validate_args=False)`
# 로 바꿔 동기화 둘을 걷었다.  그런데 **롤아웃은 그대로였다** -- `collect_multi`
# 가 부르는 SB3 `ActorCriticPolicy.forward` 는 `Categorical(logits=...)` 를
# 기본 검증으로 세우고 `log_prob(actions)` 로 표본까지 검증한다.  둘 다 `.all()`
# 을 호스트로 읽으므로 **정책 하나 x 스텝 하나에 동기화 둘**이다.  기본 설정
# (정책 5, 스텝 96)이면 롤아웃 한 벌에 **960 회**이고, 그것이 이터당 호스트
# 동기화 1,305 회 중 74 % 였다 (`torch.cuda.set_sync_debug_mode` 로 셌다).
#
#     환경 65,472 롤아웃 한 벌   정책 순전파 5.3 -> 3.1 ms/스텝, 3,946 -> 3,693 ms
#
# **값은 한 비트도 안 바뀐다** -- 검증은 읽기만 하고 통과하면 아무것도 안 한다
# (`--selftest` 의 SB3 대조가 최대오차 0 으로 남는다).  검증이 하던 일 중 뜻이
# 있는 것은 "logits 에 NaN" 하나인데, 그 자리는 두 군데에 그대로 있다:
# 롤아웃 끝의 `_check_finite`(아래)와 업데이트 안의 `_Slot.nan` 이다.  둘 다
# **체크포인트를 쓰기 전에** 소리 내어 죽는다.
torch.distributions.Distribution.set_default_validate_args(False)

RUNS_DIR = HERE.parent / "runs"

#: 한 판이 끝나는 네 가지.  **이 넷의 합이 판수**다 (`combat.OUTCOME_NAMES` 에서
#: `running` 을 뺀 것).  `League.take_outcomes()` 는 이 넷에 더해 시간초과를
#: 가른 `dwin`/`dloss`/`draw` 를 같이 주므로, 판수를 셀 때 그 dict 를 통째로
#: 더하면 **시간초과를 두 번 센다** -- 반드시 이 넷만 더한다.
OUTCOME_KEYS = tuple(C.OUTCOME_NAMES[1:])
#: 판정 세 칸.  2026-11-19 부터 `dwin` · `dloss` = 둘 다 체력이 남은 KILL · DIED (그 칸의 부분집합, 시간초과는
#: `combat.timeout_by_health` 가 이미 KILL · DIED 로 바꾼다), `draw` = 남은 TIMEOUT(체력 같음).
DECISION_KEYS = ("dwin", "dloss", "draw")

#: 기본 환경 수와 미니배치.  근거는 파일 머리말의 두 표.
ENVS = 65472         # 48 x 1364 -- 리그 좌석의 배수
#: 롤아웃 길이.  **`my_network.N_STEPS`(128) 와 다르다** -- 아래 머리말 근거.
#:
#: 🔴 **64 -> 96 (2026-09-18).**  `GAMMA` 0.999 -> 0.9995, `GAE_LAMBDA` 0.98 -> 0.99 로
#: 어드밴티지의 신용 창이 48 -> **95 스텝**이 됐다.  GAE 는 롤아웃 끝에서 `V(s_T)` 로
#: 부트스트랩하므로 **`n_steps` 가 창보다 짧으면 lambda 를 올려도 잘려서 효과가 없다.**
#: 둘은 같이 움직여야 한다 -- 한쪽만 바꾸면 조용히 안 듣는다.
N_STEPS = 96
BATCH_SIZE = 65536
#: 셀프플레이 스냅샷 슬롯 수와 찍는 간격 [업데이트]
SLOTS = 4
SNAPSHOT_EVERY = 25
# --- 기록 간격은 전부 **이터 기준**이다 -------------------------------------
#
# CPU 시절 간격은 스텝 기준이었다 (`SAVE_EVERY = 2_000_000` 스텝).  GPU 에서는
# 그것이 뜻을 잃는다 -- 롤아웃 하나가 환경 16,384 x n_steps 128 이면 **2,097,152
# 스텝**이라 "200 만 스텝마다" 가 곧 "매 이터마다" 다.  간격의 목적은 "얼마나
# 촘촘히 되돌아갈 수 있나" 이고 그 단위는 스텝이 아니라 **실제 걸리는 시간**이므로,
# 이터를 세는 것이 맞다 (이터 하나에 실제로 걸리는 시간은 설정을 바꿔도 거의 안 변한다).

#: 체크포인트 간격 [이터].  한 이터에 실제로 걸리는 시간은 실측으로
#:
#:     기본값 65,472 x 96      13.7 s   <- 지금 기본값.  착취자 셋까지 포함한
#:                                         살아 있는 실행 (`runs/g0probe`
#:                                         이터 4,905 -> 5,220 을 4,308 초)
#:     환경 16,368 x 64         2.6 s   \
#:     환경 65,472 x 64         8.0 s    > `--n-steps 64`·착취자 없이 잰 옛 표
#:     환경 130,944 x 64       15.5 s   /  (파일 머리말).  환경 수 비교용이다
#:     환경 261,888 x 64       31.1 s   /
#:
#: 이므로 **10 이터**가 기본값에서 137 초다 (환경을 4 배로 올리면서 25 -> 10 으로
#: 줄였다 -- 25 면 5.7 분이라 너무 뜸하다).  죽었을 때 잃는 것이 그만큼이고,
#: 체크포인트 하나가 2.8 MB 라 그 빈도로 써도 디스크는 문제가 아니다.
#: 스텝으로 환산하면 기본값에서 4,320 만 스텝마다(= Main 45,012 환경 x 96 x 10)
#: 인데, **그 숫자를 기준으로 잡으면 안 된다** -- 설정에 따라 10 배씩 흔들린다.
SAVE_EVERY_IT = 10

#: 이터당 `episodes_*.jsonl` 에 남길 판 수 상한.  0 이면 상한 없음.
#:
#: 기본 설정(`--log-envs 1024` 는 좌석 48 로 내림해 1,008, n_steps 96)에서는
#: 이터당 판이 1,008 x 96 / 4,000 = **약 24 개**다.  **집계는 그 24 개 전부로 내고
#: 디스크에는 4 줄만 쓴다** -- 승률 곡선의 해상도는 집계 쪽이 정하고, 줄 수는
#: 상한이 정한다.  옮기는 양은 롤아웃당 `96 x 1,008 x 12`(= `len(EP_COLS)`) 개
#: 4.6 MB 한 덩어리뿐이고 이터가 13.7 초라 초당 0.34 MB 다.
#: 승률 집계는 **상한과 무관하게 내려온 판 전부**로 낸다 (상한은 디스크에 쓰는
#: 줄 수만 제한한다).  **궤적이 붙은 판은 항상 남긴다** -- 그 줄이 없으면 뷰어가
#: 궤적의 상대를 모른다.  좌석마다 궤적 줄기가 하나이므로 판이 한꺼번에 끝나는
#: 이터에는 이 상한을 넘어 좌석 수만큼(48) 줄이 나간다.  판 하나가 42 이터라
#: 그런 이터는 42 이터에 한 번뿐이고, 42 이터 기준으로 168 -> 216 줄이다.
EP_PER_ITER = 4

#: `gpu/league.ACE_TAG` 와 같은 낱말.  리그는 **지연 임포트**라 여기에도 둔다
#: (리그를 안 쓰는 실행은 `gpu/league.py` 를 읽지도 않는다).
ACE_TAG = "ace"

#: 궤적(리플레이)을 남길 최소 간격 [이터].
#:
#: 사실상 안 걸린다 -- 궤적은 대표 환경의 판이 끝날 때만 나오고, 그것은
#: `올림(4,000 / n_steps)` 이터에 한 번이다 (기본값 96 이면 **42 이터**,
#: 실측 13.7 초/이터라 **약 9.6 분**).
#: 폴더 상한은 `my_runlog.REPLAY_KEEP` 이 따로 보고, `_Episodes` 가 좌석 수에
#: 맞춰 (좌석당 10 판) 올려 준다.  `t_max` 를 크게 줄인 실험에서만 걸리라고 둔 값이다.
#:
#: 🔴 **`ace` 궤적은 이 간격을 안 탄다.**  좌석이 48 중 4 뿐이라 (`ACE_SEATS` 6 은
#: 비율이고, 착취자 셋이 15 좌석을 떼 가면 `6 x 33/48` = 4 로 다시 센다 --
#: `league.League.__init__`) 한 번 밀리면
#: 그 상대의 궤적만 통째로 비는데, 지금 제일 보고 싶은 판이 정확히 그것이다.
REPLAY_EVERY_IT = 10
#: 12-02: 쉬는 착취자가 `MAIN_REST_MIN` 명 이상이면 Main 에폭을 이만큼 더 (`AIRCOMBAT_MAIN_REST_EPOCHS`, 0 = 끔)
MAIN_REST_EPOCHS = int(os.environ.get("AIRCOMBAT_MAIN_REST_EPOCHS", "0"))
MAIN_REST_MIN = int(os.environ.get("AIRCOMBAT_MAIN_REST_MIN", "4"))

# --- 보조 예측 head ----------------------------------------------------------
#
# 하나씩 얹어, 등속 외삽 잔차(상대 +0.5 s, 나 +1.0 s)를 MSE 로 맞히게 한다.
# 추론에는 안 쓰므로 저장 zip 에는 **안 들어간다** (아래 `_Aux` 문서).
#
#: 손실 가중치.  0 이면 head 자체를 안 만든다 (속도도 원래대로 -- `--aux-coef 0`
#: 으로 A/B 를 잰다).
#:
#: 근거는 **재 본 손실 크기**다 (`--aux-scan --envs 4096 --aux-warmup 4096`,
#: 무작위 초기화 정책, 상대 ace, 한 업데이트 평균):
#:
#:     aux (head 둘 합, 정규화 MSE)   0.0487
#:     |policy_gradient_loss|         0.0059
#:     vf_coef x value_loss           0.0172
#:
#: 0.1 을 곱하면 aux 항이 0.0049 -- **정책 손실의 0.82 배, 가치 항의 0.28 배**다.
#: 같은 자리수로 거들되 압도하지 않는다.  1.0 으로 두면 aux 가 정책 손실의 8 배가
#: 되어 몸통이 예측기로 끌려간다.  그것은 보조가 아니라 주작업이다.
AUX_COEF = 0.1

#: 잔차를 나누는 길이 [m].  지평별로 따로다.  `--aux-scan` 실측 (환경 4,096 x
#: 128 스텝, 워밍업 4,096 스텝 = 판 205 초 지점, 유효 표본 44~48 만):
#:
#:     지평            |잔차| 중앙   p90     p99     축별 표준편차 (fwd, right, down)
#:     상대 +0.5 s      4.3 m   6.6 m   7.3 m   (2.6, 2.7, 2.2) m
#:     나   +1.0 s      5.4 m  12.1 m  18.7 m   (1.1, 2.5, 5.9) m
#:
#: 작아 보이는 것이 맞다 -- F-16 이 0.5 초에 꺾을 수 있는 양이 그 정도다 (선회율
#: 10 deg/s, 속도 300 m/s 면 0.5 초 횡변위가 약 6.6 m).  다만 이 측정은 **무작위
#: 정책**이라, 학습이 진행돼 9 g 선회를 물고 들어가면 1.0 초 잔차가 40 m 대까지
#: 커진다 (0.5 x 88 m/s^2 x 1 s^2).  그래서 스케일을 지금 중앙값이 아니라 **두
#: 구간 사이**로 잡았다: (5, 15) 면 무작위에서 타깃이 0.9 / 0.4, 세게 기동할 때
#: 1.4 / 1.1 로 양쪽 다 O(1) 안에 있다.
#:
#: **축별로 나누지 않는다.**  축을 따로 정규화하면 body right(횡방향, 곧 선회)
#: 성분의 비중이 down 과 같아져, 정작 배우게 하려던 "얼마나 꺾었나" 가 묽어진다.
#: 지평별 한 숫자로 나누고 축 사이 비중은 물리 그대로 둔다.
#:
#: **판 초반을 재면 안 된다** -- 워밍업 없이 재면 스폰 직후 직선 구간만 보게 되고
#: (실측 2.9 m / 4.1 m), 그 값으로 스케일을 잡으면 교전이 붙은 뒤 타깃이 튄다.
AUX_SCALE_M = (5.0, 15.0)

# --- 보조 head v2 (관측 v2 실행) ---------------------------------------------
#
# 타깃 구성은 `gpu/vec.py` 의 `AUX2_*` (잔차 8 x 3 + 교전 2 x 5 + 피해 2 = 36).
# 나눔수는 **실측 표준편차**다 (`--aux-scan --obs-version 2 --opponent ace --no-league
# --envs 4096 --aux-warmup 4032`, 무작위 초기화 정책 대 ace, 2026-09-23):
#
#     잔차 (등가속 외삽) |v| 중앙 / p90 / 세 축 표준편차의 RMS [m]
#         상대 +0.5 s   0.44 /   1.83 /  0.60      나 +0.5 s   0.97 /   1.92 /  0.71
#         상대 +1.0 s   2.87 /  12.1  /  3.91      나 +1.0 s   4.63 /   9.71 /  3.53
#         상대 +2.0 s  19.5  /  77.0  / 24.5       나 +2.0 s  20.3  /  45.1  / 16.1
#         상대 +3.0 s  60.3  / 209    / 68.0       나 +3.0 s  47.6  / 105    / 37.4
#     교전 +1 s   ATA sin 0.27, cos 0.23, AA sin 0.33, cos 0.58, 거리 1,536 m
#     교전 +2 s   ATA sin 0.27, cos 0.23, AA sin 0.33, cos 0.57, 거리 1,517 m
#     피해 2 s    받은 0.103 (준 것은 무작위 정책이 한 번도 못 맞혀 0 -- 받은 쪽 값을 같이 쓴다)
#
# 잔차는 지평·좌석별로 세 축을 **한 숫자**(세 축 표준편차의 RMS)로 나눈다 -- 축마다
# 나누면 옆(선회) 성분의 비중이 아래 성분과 같아져, 배우게 하려던 "얼마나 꺾었나" 가
# 묽어진다 (v1 과 같은 이유).  교전·피해 칸은 차원마다 제 표준편차로 나눈다.
# 0.5 초 잔차가 1 m 도 안 되는 것이 요점이다 -- 등가속 외삽이 짧은 지평을 거의 다
# 맞히므로, 배울 것(기동을 바꾸는 순간)은 2~3 초 쪽에 있다.
AUX2_SCALE = (
    *([0.6] * 3), *([0.7] * 3), *([3.9] * 3), *([3.5] * 3),
    *([24.0] * 3), *([16.0] * 3), *([68.0] * 3), *([37.0] * 3),
    0.27, 0.23, 0.33, 0.58, 1536.0,
    0.27, 0.23, 0.33, 0.57, 1517.0,
    0.10, 0.10,
) + (1.0,) * AUX2_PRIV                  # 특권 칸 (T4-4) 은 이미 +-1 눈금
assert len(AUX2_SCALE) == AUX2_DIM
#: v2 aux 손실 계수.  위 나눔수로 계수 1 짜리 aux 를 붙여 한 업데이트를 돌렸을 때
#: aux (head 둘 합) 0.801, |policy_gradient_loss| 0.0012, vf_coef x value_loss 0.028
#: -- "aux 합 x 계수 ~ 정책 손실" 이 되는 값이 0.0015 다.  (v1 은 0.1 x 0.049 = 0.0049
#: 대 정책 0.0059 로 같은 기준이었다.)
AUX2_COEF = 0.0015
#: 크리틱 따라하기 칸 (`AIRCOMBAT_CRITIC_MIMIC`) 손실 가중치 -- 손실에 `CM_COEF * mse(칸, 크리틱 값)` 이 더해진다
CM_COEF = float(os.environ.get("AIRCOMBAT_CM_COEF", "0.1"))
#: 공유 몸통의 가치 기울기 배수 (11-29 사용자): 처음 `HOLD` 이터는 `LOW` (몸통은 거의 안 움직이고 가치 머리만 -- Adam 이 머리
#: 기울기 크기를 맞춰 준다), 그 뒤 `RAMP` 이터 동안 `FINAL` 까지 선형.  `AIRCOMBAT_SHARED_VGRAD="0.1:300:300:0.01"`
_VG_SPEC = [float(x) for x in os.environ.get("AIRCOMBAT_SHARED_VGRAD", "0.1:300:300:0.01").split(":")]
_VG = {"t": None, "it0": None}


def _vgrad_t(device):
    if _VG["t"] is None:
        _VG["t"] = torch.full((), _VG_SPEC[3], device=device)
    return _VG["t"]


def _vhead_unscale(pol) -> None:
    """공유 몸통: 가치 기울기 배수는 **몸통으로 가는 몫만** -- 가치 머리 (선형 한 층, 가치 손실만 받는다) 기울기는 배수를 되돌린다.
    (Adam 이 기울기 크기를 맞춰 준다고 봤지만 2 차 모멘트가 옛 큰 기울기를 ~1,000 스텝 기억해 머리가 100 배 느려졌다 -- 11-29 s66
    예측률 0.9 -> 0.3 에 멈춤)"""
    mx = pol.mlp_extractor
    if getattr(mx, "value_net", None) is not getattr(mx, "policy_net", 0) or _VG["t"] is None:
        return
    side = getattr(pol, "_side", None)
    for q in list(pol.value_net.parameters()) + (list(side.parameters()) if side is not None else []):
        if q.grad is not None:
            q.grad.div_(_VG["t"])


#: 크리틱 전용 작은 신경망이 보는 칸 (11-29 사용자 "체력 · 남은 시간 · 거리 · 조준각 · 에너지 · 상대 명령만 보게") -- 판 9 이름
SIDE_NAMES = ("hp_own hp_opp t_remaining track_own track_opp cone_own cone_opp since_wez_own since_wez_opp "
              "range range_rate lead_offset opp_hdg_cos opp_hdg_sin energy_diff own_speed opp_speed own_ps opp_ps "
              "t_point_own t_point_opp t_cpa d_cpa in_his_circle he_in_my_circle").split()
SIDE_OPP_CMD = ("opp_cmd_bank", "opp_cmd_thrust", "opp_cmd_bank_mean", "opp_cmd_thrust_mean")


class _SideCritic(nn.Module):
    """공유 몸통 가치 = 몸통 머리 + 이것.  고른 칸 (지금 프레임 판세 칸 + 상대 명령 추정 x 4 프레임 + 특권) 만 본다.
    정책은 안 쓴다 (제출본 그대로).  마지막 층 0 -- 붙인 순간 가치가 안 바뀐다."""

    def __init__(self, idx, fe, hid: int = 128) -> None:
        super().__init__()
        self.register_buffer("idx", torch.as_tensor(idx, dtype=torch.long))
        self.fe = [fe]                       # 정규화 (정책 추출기와 공유) -- 모듈로 안 넣는다 (저장 · 옵티마이저 밖)
        k = len(idx)
        self.net = nn.Sequential(nn.Linear(k, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        import my_network as _N
        fe = self.fe[0]
        i = self.idx
        z = (x.index_select(1, i).float() - fe.shift.index_select(0, i)) * fe.scale.index_select(0, i)
        return self.net(z.clamp(-_N.NORM_CLIP, _N.NORM_CLIP))


def _attach_side_critic(model, vec, run_dir) -> None:
    import my_observation_v9 as O9
    p = model.policy
    d = vec.base_dim
    K = getattr(vec, "obs_stack", 1)
    cur = d * (K - 1)
    W = p.observation_space.shape[0]
    mode = os.environ.get("AIRCOMBAT_SIDE_COLS", "all")
    if mode == "all":                       # 11-29 사용자 "더 넣어": 입력 전부 (4 프레임 x 94 + 특권 14)
        idx = list(range(W))
    elif mode == "cur":                     # 지금 프레임 94 + 상대 명령 x 4 프레임 + 특권
        idx = list(range(cur, cur + d))
        for j in range(K - 1):
            idx += [j * d + O9.NAMES.index(n) for n in SIDE_OPP_CMD]
        idx += list(range(d * K, W))
    else:                                   # 판세 칸만
        idx = [cur + O9.NAMES.index(n) for n in SIDE_NAMES]
        for j in range(K):
            idx += [j * d + O9.NAMES.index(n) for n in SIDE_OPP_CMD]
        idx += list(range(d * K, W))
    hid = int(os.environ.get("AIRCOMBAT_SIDE_HID", "256"))
    side = _SideCritic(idx, p.pi_features_extractor, hid=hid).to(model.device)
    f = run_dir / "side_critic.pt"
    if f.is_file():
        side.load_state_dict(torch.load(f, map_location=model.device))
        print(f"    크리틱 전용 신경망: {f} 에서 이어받음", flush=True)
    _slr = float(os.environ.get("AIRCOMBAT_SIDE_LR", "3e-4"))
    side.opt = (_fused_adam(side.parameters(), lr=_slr, eps=1e-5) if model.device.type == "cuda"
                else torch.optim.Adam(side.parameters(), lr=_slr, eps=1e-5))
    side.file = f
    object.__setattr__(p, "_side", side)     # 하위 모듈로 등록하지 않는다 -- 등록하면 정책 zip 에 들어가 검증 · 제출이 못 연다 (11-29)
    fz = getattr(p, "_fused_v2", None)
    if fz is not None:
        raw0 = fz.raw

        def raw(obs, rows=None):
            po, vo = raw0(obs, rows)
            x = obs if rows is None else obs.index_select(0, rows)
            return po, torch.cat((vo[:, :1] + side(x), vo[:, 1:]), 1)
        fz.raw = raw
        pv0 = p.predict_values

        def pv(obs):
            return pv0(obs) + side(obs)
        p.predict_values = pv
        pvw0 = getattr(p, "predict_values_where", None)
        if pvw0 is not None:
            def pvw(obs, mask):
                return pvw0(obs, mask) + side(obs).reshape(-1) * mask.to(torch.float32)
            p.predict_values_where = pvw
    opt = p.optimizer
    z0, s0 = opt.zero_grad, opt.step

    def zero_grad(*a, **k):
        side.opt.zero_grad(set_to_none=True)
        return z0(*a, **k)

    def step(*a, **k):
        nn.utils.clip_grad_norm_(side.parameters(), N.MAX_GRAD_NORM)
        side.opt.step()
        return s0(*a, **k)
    opt.zero_grad, opt.step = zero_grad, step
    print(f"    크리틱 전용 신경망: 칸 {len(idx)} 개 ({mode}) -> {hid} -> {hid} -> 1, 학습률 {_slr}", flush=True)


def _vgrad_update(it: int) -> float:
    """이터마다 한 번 -- 배수를 제자리로 (그래프가 주소를 읽는다)."""
    if _VG["t"] is None:
        return 1.0
    if _VG["it0"] is None:
        _VG["it0"] = it
    fin, hold, ramp, low = _VG_SPEC
    k = it - _VG["it0"]
    v = low if k < hold else (fin if k >= hold + ramp else low + (fin - low) * (k - hold) / max(ramp, 1))
    _VG["t"].fill_(v)
    return v


#: 진 판 (돌려받을 값 < 0) 스텝 어드밴티지 배수 (`_GpuBuffer._loss_weight`)
LOSS_ADV_W = float(os.environ.get("AIRCOMBAT_LOSS_ADV_W", "1"))
#: 🔴 **좌우 대칭 학습 (11-30 계획 T5-1)** -- 정책 손실에 `SYM_KL x mean KL(P softmax z(o) || softmax z(flip o))` 를 더한다.
#: 목표 (원래 관측의 행동 분포를 좌우 반전 칸 `P` 로 옮긴 것) 는 멈춘 값이고 기울기는 반전 관측 쪽으로만 흐른다 -- 반전 관측을
#: 하나 더 본 셈 (데이터 증강) 이라 정책이 좌우 같은 판단을 배운다.  반전표 `my_symmetry` (판 9 · 11, 교수님 환경 실측).
#: 융합 손실 경로 (`_step_fused`) · torch 경로 (`_step`, 판 12) 둘 다.  0 이면 끔
SYM_KL = float(os.environ.get("AIRCOMBAT_SYM_KL", "0"))
#: 크리틱 목표만 다른 λ (`_GpuBuffer.compute_returns_and_advantage`)
VF_LAMBDA = float(os.environ["AIRCOMBAT_VF_LAMBDA"]) if os.environ.get("AIRCOMBAT_VF_LAMBDA") else None



# =============================================================================
# GPU 롤아웃 버퍼
# =============================================================================

def _FR():
    """`gpu/fused_rollout` (GAE · aux 타깃 · 정규화 통계 커널).  cuda 경로에서만 부른다."""
    import fused_rollout
    return fused_rollout



def _shared_body_setup(model) -> None:
    """11-29 사용자: 정책 몸통을 크리틱과 같이 쓰게 -- 크리틱 학습의 경사가 정책 가중치를 직접 고친다.
    가치 몸통 자리에 정책 몸통 (같은 모듈) 을, 가치 추출기 정규화 버퍼에 정책 쪽 것 (특권 칸 가림 포함) 을 건다.
    옛 크리틱 (추출기 · 몸통 · 머리) 사본은 `_shared_body_fit` 이 새 가치 머리를 맞출 때 선생으로 쓴다."""
    import copy
    p = model.policy
    mx = p.mlp_extractor
    old = (copy.deepcopy(p.vf_features_extractor), copy.deepcopy(mx.value_net), copy.deepcopy(p.value_net))
    # 선생 크리틱 (분리 몸통 · 특권 포함) 은 따로 파일로 둔다 -- 통합 뒤 저장한 zip 의 가치 몸통은 정책 몸통 사본이라 재시작하면
    # 선생이 사라진다 (11-29).  파일이 있으면 그것을, 없으면 `AIRCOMBAT_TEACHER_ZIP` 의 크리틱을, 둘 다 없으면 지금 크리틱을 쓰고 파일로 남긴다.
    tf = getattr(model, "_teacher_file", None)
    sd = None
    if tf is not None and tf.is_file():
        sd = torch.load(tf, map_location="cpu")
        src = str(tf)
    elif os.environ.get("AIRCOMBAT_TEACHER_ZIP"):
        import io as _io
        import zipfile as _zf
        z = os.environ["AIRCOMBAT_TEACHER_ZIP"]
        full = torch.load(_io.BytesIO(_zf.ZipFile(z).read("policy.pth")), map_location="cpu", weights_only=False)
        sd = {k: v for k, v in full.items()
              if k.startswith(("vf_features_extractor.", "mlp_extractor.value_net.", "value_net."))}
        src = z
    if sd is not None:
        for mod, pre in zip(old, ("vf_features_extractor.", "mlp_extractor.value_net.", "value_net.")):
            mod.load_state_dict({k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)})
        print(f"    공유 몸통 선생 크리틱: {src}", flush=True)
    if tf is not None and not tf.is_file():
        out = {}
        for mod, pre in zip(old, ("vf_features_extractor.", "mlp_extractor.value_net.", "value_net.")):
            out.update({pre + k: v.detach().cpu() for k, v in mod.state_dict().items()})
        torch.save(out, tf)
    for o in old:
        for q in o.parameters():
            q.requires_grad_(False)
    mx.value_net = mx.policy_net
    fp, fv = p.pi_features_extractor, p.vf_features_extractor
    # 정규화 값은 정책 것을 같이 쓰고, 가림 표시는 따로 둔다 (11-29 사용자 "실제 명령을 넣을 수 있잖아"): 가치 쪽은 특권 칸 (상대가
    # 실제로 낸 명령) 을 본다.  정책은 그 칸이 0 이라 첫 층의 그 열 가중치는 정책 출력에 닿지 않는다 -- 그 열은 크리틱 몫이다.
    for k in ("shift", "scale", "mean", "var", "count"):     # 통계까지 같이 (한쪽만 나누면 갱신마다 서로 덮어쓴다)
        if hasattr(fp, k) and hasattr(fv, k):
            setattr(fv, k, getattr(fp, k))
    if hasattr(fp, "keep") and hasattr(fv, "keep"):
        _pd = int(getattr(p, "priv_dim", 0) or N.priv_dim(getattr(p, "obs_version", 9)))
        with torch.no_grad():
            fv.keep.copy_(fp.keep)
            if _pd:
                fv.keep[-_pd:] = True                         # 특권 칸 = 입력 맨 뒤 (`my_network.pad_priv`)
            priv = (fv.keep & ~fp.keep).nonzero().flatten()
            tf = getattr(model, "_teacher_file", None)
            mark = tf.with_name("priv_cols_init.done") if tf is not None else None
            if priv.numel() and (mark is None or not mark.is_file()):
                mx.policy_net[0].weight[:, priv] = 0.0      # 정책이 안 쓰던 열 (값이 아무거나) -- 처음 한 번만 0 에서, 그 뒤는 배운 값
                if mark is not None:
                    mark.write_text("1", encoding="utf-8")
        print(f"    공유 몸통: 크리틱만 보는 특권 칸 {priv.numel()} 개 (첫 층 그 열은 크리틱 기울기로만)", flush=True)
    model._vfit = old
    f = getattr(model, "_vhead_file", None)
    if f is not None and f.is_file():
        d = torch.load(f, map_location="cpu")
        with torch.no_grad():
            p.value_net.weight.copy_(d["w"].reshape_as(p.value_net.weight).to(p.value_net.weight.device))
            p.value_net.bias.copy_(d["b"].reshape_as(p.value_net.bias).to(p.value_net.bias.device))
        model._vfit = None
        print(f"    공유 몸통: 크리틱 BC 머리 (R^2 {d['r2']:.4f}, 누적 {d['n']} 이터) 를 붙였다", flush=True)
        return
    print("    공유 몸통 (AIRCOMBAT_SHARED_BODY=1): 가치 몸통 = 정책 몸통, 가치 추출기 = 정책 추출기 정규화 -- "
          "첫 롤아웃으로 가치 머리를 옛 크리틱에 맞춘다", flush=True)


@torch.no_grad()
def _shared_body_fit(model, buf) -> float:
    """옛 크리틱 예측을 선생으로 새 가치 머리 (선형 한 층) 를 최소제곱으로 푼다.  돌려주는 것은 R^2."""
    p = model.policy
    mx = p.mlp_extractor
    ofe, obody, ohead = model._vfit
    # 롤아웃 전체를 쓴다 (11-29: 스텝 3 개 = 2.8 만 행으로 513 개를 맞추면 외워 맞춘다 -- 맞춘 R^2 0.95 가 다음 롤아웃 0.28).
    # 행 묶음마다 정규방정식만 쌓고 (513 x 513), 검증 R^2 는 맞추는 데 안 쓴 행 (홀수 스텝) 으로 잰다.
    A = bb = None
    held = []
    for t in range(buf.T):
        obs = buf.frames[buf.lag + t]
        for c in range(0, obs.shape[0], 65_536):
            o = obs[c:c + 65_536].float()
            f = mx.policy_net(p.vf_features_extractor(o)).double()
            y = ohead(obody(ofe(o))).reshape(-1).double()
            X1 = torch.cat((f, torch.ones(f.shape[0], 1, dtype=f.dtype, device=f.device)), 1)
            if t % 2 == 1:
                if len(held) < 16:
                    held.append((X1.float(), y.float()))
                continue
            A = X1.T @ X1 if A is None else A + X1.T @ X1
            bb = X1.T @ y if bb is None else bb + X1.T @ y
    w = torch.linalg.solve(A + 1e-3 * torch.eye(A.shape[0], dtype=A.dtype, device=A.device), bb)
    p.value_net.weight.copy_(w[:-1].float().reshape_as(p.value_net.weight))
    p.value_net.bias.copy_(w[-1:].float().reshape_as(p.value_net.bias))
    # 옵티마이저의 머리 상태 (옛 크리틱 머리의 모멘텀 · 2 차 모멘트) 를 비운다 -- 남아 있으면 첫 걸음들이 옛 방향으로 맞춘 머리를 민다
    for q in p.value_net.parameters():
        p.optimizer.state.pop(q, None)
    X1 = torch.cat([h[0] for h in held]); y = torch.cat([h[1] for h in held])
    r = y - X1 @ w.float()
    model._teacher = model._vfit            # 옛 크리틱 (분리 몸통, 특권 포함) -- 선생 구간 동안 어드밴티지 · 가치 목표 (`_teacher_targets`)
    model._vfit = None
    return float(1.0 - r.var() / y.var().clamp_min(1e-12))


@torch.no_grad()
def _vhead_refit(model, buf, vec, hi: int) -> tuple:
    """공유 몸통 (11-29): 롤아웃마다 가치 머리를 최소제곱으로 다시 푼다 -- 지금 몸통 특징 -> 돌려받을 값 (λ-return).
    정책 갱신이 몸통을 옮겨도 머리는 늘 그 특징에 최적이다.  푼 머리로 가치 · GAE 를 다시 낸다.  돌려주는 것 (전 EV, 후 EV)."""
    p = model.policy
    mx = p.mlp_extractor
    side = getattr(p, "_side", None)
    fr = buf.frames[buf.lag:]
    ret = buf._returns
    ev0 = float(1.0 - (ret - buf._values).var() / ret.var().clamp_min(1e-12))
    A = bb = None
    for t in range(0, buf.T, 2):                     # 짝수 스텝으로 풀고
        for c in range(0, fr.shape[1], 65_536):
            o = fr[t, c:c + 65_536].float()
            f = mx.policy_net(p.vf_features_extractor(o)).double()
            y = ret[t, c:c + 65_536].double()
            if side is not None:
                y = y - side(o).reshape(-1).double()
            X1 = torch.cat((f, torch.ones(f.shape[0], 1, dtype=f.dtype, device=f.device)), 1)
            A = X1.T @ X1 if A is None else A + X1.T @ X1
            bb = X1.T @ y if bb is None else bb + X1.T @ y
    w = torch.linalg.solve(A + 1e-2 * torch.eye(A.shape[0], dtype=A.dtype, device=A.device), bb)
    p.value_net.weight.copy_(w[:-1].float().reshape_as(p.value_net.weight))
    p.value_net.bias.copy_(w[-1:].float().reshape_as(p.value_net.bias))
    for t in range(buf.T):
        for c in range(0, fr.shape[1], 65_536):
            o = fr[t, c:c + 65_536].float()
            buf._values[t, c:c + 65_536].copy_(p.predict_values(o).reshape(-1))
    lastv = p.predict_values(vec.pstack[:hi]).reshape(-1)
    buf.compute_returns_and_advantage(lastv, vec._last_done[:hi])
    r2 = buf._returns
    ev1 = float(1.0 - (r2 - buf._values).var() / r2.var().clamp_min(1e-12))
    return ev0, ev1


@torch.no_grad()
def _teacher_targets(model, buf, vec, hi: int, report: bool = False):
    """공유 몸통 선생 구간 (11-29 사용자 "크리틱 BC"): 롤아웃 가치 · 마지막 가치를 옛 크리틱 (선생) 으로 바꿔 GAE 를 다시 내고
    (정책 어드밴티지가 선생 값 -- 정책이 안 흔들린다), 가치 목표를 선생 값으로 (통합 머리 · 몸통이 선생을 따라 배운다)."""
    ofe, obody, ohead = model._teacher
    p = model.policy
    mx = p.mlp_extractor
    fr = buf.frames[buf.lag:]
    sv = []
    for t in range(buf.T):
        o = fr[t].float()
        y = ohead(obody(ofe(o))).reshape(-1)
        if report and t % max(1, buf.T // 8) == 0:
            sv.append((y, p.value_net(mx.policy_net(p.vf_features_extractor(o))).reshape(-1)))
        buf._values[t].copy_(y)
    lastv = ohead(obody(ofe(vec.pstack[:hi].float()))).reshape(-1)
    buf.compute_returns_and_advantage(lastv, vec._last_done[:hi])
    buf._returns.copy_(buf._values)
    if sv:
        y = torch.cat([a for a, _ in sv]); q = torch.cat([b for _, b in sv])
        return float(1.0 - (y - q).var() / y.var().clamp_min(1e-12))
    return None



@torch.no_grad()
def _vhead_accumulate(model, buf, run_dir) -> None:
    """공유 몸통 전 크리틱 BC (11-29 사용자: "학습 전에 정책이 안 무너지게 크리틱 BC 부터") -- 구조는 그대로 둔 채,
    정책 몸통 특징 -> 지금 크리틱 예측 의 선형 머리를 이터마다 정규방정식으로 쌓아 푼다.  `vhead_fit.pt` 에 머리 · R^2 저장.
    메모리: 2 만 행씩 나눠 (513 x 513) 만 쌓는다 (한 번에 30 만 행이면 1.2 GB -- 11-29 OOM)."""
    p = model.policy
    mx = p.mlp_extractor
    st = getattr(model, "_vh", None)
    if st is None:
        st = model._vh = {"A": None, "b": None, "n": 0}
    A = b = None
    ys, ps = [], []
    rows = []
    for t in sorted({0, buf.T // 2, buf.T - 1}):
        obs = buf.frames[buf.lag + t]
        rows.append(obs[torch.randperm(obs.shape[0], device=obs.device)[:60_000]])
    obs_all = torch.cat(rows)
    chunks = []
    for c in range(0, obs_all.shape[0], 20_000):
        o = obs_all[c:c + 20_000].float()
        f = mx.policy_net(p.pi_features_extractor(o)).double()
        y = p.value_net(mx.value_net(p.vf_features_extractor(o))).reshape(-1).double()
        X1 = torch.cat((f, torch.ones(f.shape[0], 1, dtype=f.dtype, device=f.device)), 1)
        A = X1.T @ X1 if A is None else A + X1.T @ X1
        b = X1.T @ y if b is None else b + X1.T @ y
        chunks.append((X1.float(), y.float()))
    st["A"] = A if st["A"] is None else 0.9 * st["A"] + A
    st["b"] = b if st["b"] is None else 0.9 * st["b"] + b
    st["n"] += 1
    w = torch.linalg.solve(st["A"] + 1e-3 * torch.eye(A.shape[0], dtype=A.dtype, device=A.device), st["b"])
    wf = w.float()
    res = torch.cat([y - X1 @ wf for X1, y in chunks]); yy = torch.cat([y for _, y in chunks])
    r2 = float(1.0 - res.var() / yy.var().clamp_min(1e-12))
    model.logger.record("train/vhead_r2", r2)
    torch.save({"w": w[:-1].float().cpu(), "b": w[-1:].float().cpu(), "r2": r2, "n": st["n"]}, run_dir / "vhead_fit.pt")
    if st["n"] % 10 == 1:
        print(f"    크리틱 BC (공유 몸통 준비): 이터 누적 {st['n']}  R^2 {r2:.4f}", flush=True)


class _GpuBuffer:
    """`SB3 RolloutBuffer` 와 **같은 계약**, 다만 안이 cuda 텐서다.

    `PPO.train()` 이 버퍼에게 묻는 것은 셋뿐이다.

        `get(batch_size)`   `RolloutBufferSamples` 를 내주는 제너레이터
        `.values`           `explained_variance` 에 넘길 배열
        `.returns`          같음

    뒤 둘은 로그 한 줄을 위한 것이라 numpy 로 내린다 -- 롤아웃당 T x B x 2 개,
    131k 롤아웃에서 1 MB 다.  관측(103 MB)은 내리지 않는다.
    """

    def __init__(self, n_steps: int, n_envs: int, obs_dim: int, device,
                 gamma: float, gae_lambda: float, aux: bool = False,
                 n_stack: int | None = None, aux_v2: bool = False, cont: bool | None = None) -> None:
        """`cont` 는 연속 행동 (n, 2) 버퍼 -- None 이면 프로세스 설정 (`my_network.CONTINUOUS`), 착취자 출력층이 다르면 그 값.
        `n_stack` 은 관측 판의 프레임 스택 (v1 4 = 기본, v2 1 -- 그러면 `lag` 0).
        `aux_v2` 면 보조 타깃이 v2 판이다 (`gpu/vec.aux_targets_v2`) -- 가속도·체력을
        스텝마다 같이 든다 (`add_extra`)."""
        self.T, self.B, self.D = int(n_steps), int(n_envs), int(obs_dim)
        stack = N.FRAME_STACK if n_stack is None else int(n_stack)
        self.dim = self.D // stack                  # v1 49, v2 343
        self.lag = stack - 1                        # v1 3, v2 0
        f = dict(device=device, dtype=torch.float32)
        # 🔴 **v2 는 관측을 fp16 으로 든다** (프레임 버퍼만).  환경 65,472 x 96 스텝 x
        # 343 칸이 fp32 로 8.6 GB 라, aux·망·그래프 풀을 얹으면 16 GB 카드를 넘어 WDDM
        # 이 공유 메모리로 흘리고 이터가 세 배로 늘었다 (실측 alloc 13.8 / reserved
        # 17.8 GB, 롤아웃 7.8 -> 38.5 s).  fp16 이면 4.3 GB 다.  **정책이 롤아웃에서 본
        # 값과 버퍼에 든 값이 같아야** ratio 가 1 이므로, 학습자 스택 자체를 fp16 으로
        # 반올림해 둔다 (`gpu/vec.GpuVec._push`, 채점 경로는 `my_network.policy_input`).
        # 관측은 [-1, 1] 이라 반올림 오차가 2.4e-4 이하다.  v1 은 fp32 그대로다.
        self.frame_dtype = torch.float16 if aux_v2 or stack == 1 else torch.float32
        # 관측은 **쌓기 전 한 프레임만** 든다.  쌓인 196 차원을 그대로 저장하면
        # 연속 스텝끼리 3/4 이 같은 값이라 VRAM 을 네 배 쓴다 (환경 16,384 x
        # n_steps 128 이면 1.64 GB -> 0.42 GB).  미니배치를 만들 때 `stack_rows`
        # 가 다시 쌓는다.
        #
        # 앞에 `lag` 칸을 더 둔다 -- 롤아웃 t=0 의 스택에는 **직전 롤아웃의**
        # 마지막 세 프레임이 들어 있다.  그 칸이 없으면 롤아웃 경계마다 앞
        # 세 스텝의 입력이 0 으로 잘린다 (곡선에는 안 보이는 종류의 오염이다).
        self.frames = torch.zeros(self.T + self.lag, self.B, self.dim, device=device,
                                  dtype=self.frame_dtype)
        self.starts_ext = torch.zeros(self.T + self.lag, self.B, **f)
        self.cont = bool(N.CONTINUOUS if cont is None else cont)
        self.actions = (torch.zeros(self.T, self.B, 2, device=device, dtype=torch.float32) if self.cont
                        else torch.zeros(self.T, self.B, device=device, dtype=torch.int64))
        self.rewards = torch.zeros(self.T, self.B, **f)
        self.episode_starts = torch.zeros(self.T, self.B, **f)
        self.log_probs = torch.zeros(self.T, self.B, **f)
        self.advantages = torch.zeros(self.T, self.B, **f)
        self._values = torch.zeros(self.T, self.B, **f)
        self._returns = torch.zeros(self.T, self.B, **f)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.pos = 0
        self._filled = False
        #: 프레임 마스크용 누적합.  **제자리로만** 채운다 (`torch.cumsum(out=)`) --
        #: 업데이트 CUDA 그래프가 이 주소를 박아 두고 읽는다 (`_Slot._graph`).
        #: 그래프가 읽는 버퍼는 전부 같은 규칙이다: 재대입 하나가 그래프를 **지난
        #: 롤아웃의 값**에 묶는다 (`gpu/guards.py` [4] 와 같은 고장).
        self._cum = torch.zeros_like(self.starts_ext)
        #: `stack_rows` 의 지연 목록 `[lag, ..., 1, 0]`.  **한 번 잡고 다시
        #: 대입하지 않는다** -- 업데이트 CUDA 그래프가 이 주소를 읽는다.
        self._ks = torch.arange(self.lag, -1, -1, device=device)
        # 보조 head 용.  `aux` 가 꺼져 있으면 아예 안 잡는다 (37 MB).
        self.states = (torch.zeros(self.T, self.B, 2, 9, **f) if aux else None)
        self.aux_target = self.aux_mask = None
        #: v2 보조 타깃 -- 스텝마다 재구성 가속도 (T,B,2,3) 와 체력 (T,B,2).
        self.aux_v2 = bool(aux and aux_v2)
        self.acc = torch.zeros(self.T, self.B, 2, 3, **f) if self.aux_v2 else None
        self.hp = torch.zeros(self.T, self.B, 2, **f) if self.aux_v2 else None
        #: 손실 무게를 차원으로 펴는 색인.  v1 은 None (지평마다 3 칸 -- 옛 식 그대로).
        self.aux_expand = (torch.tensor(AUX2_EXPAND, device=device)
                           if self.aux_v2 else None)
        self.aux_dim = AUX2_DIM if self.aux_v2 else AUX_DIM
        #: `get()` 이 지금 내준 미니배치의 평평한 인덱스.  `RolloutBufferSamples`
        #: 에는 자리가 없어서, aux 타깃은 이 인덱스로 따로 집어 온다.
        self.idx = None

    def begin(self) -> None:
        """롤아웃 하나를 새로 채우기 **전에** 부른다.

        앞 `lag` 칸에 직전 롤아웃의 마지막 세 프레임을 옮겨 둔다.  옮기는 것이
        롤아웃 **끝**이 아니라 **시작**인 이유: 업데이트(`get`)가 끝난 뒤에야
        옮길 수 있다.  끝에서 옮기면 t=0,1,2 의 재조립이 자기 앞칸 대신 **자기
        꼬리**를 읽는다 (그 세 스텝만 조용히 틀린다).

        첫 롤아웃은 앞칸이 0 이다 -- `vec.reset()` 직후 스택이 `[0,0,0,f_0]`
        이므로 0 프레임이 그것을 그대로 만든다.
        """
        if self._filled:
            self.frames[:self.lag].copy_(self.frames[self.T:])
            self.starts_ext[:self.lag].copy_(self.starts_ext[self.T:])
        else:
            self.frames[:self.lag].zero_()
            self.starts_ext[:self.lag].zero_()
            self._filled = True
        self.pos = 0

    def add_state(self, S) -> None:
        """`observations[pos]` 가 설명하는 그 상태를 **스텝 전에** 베껴 둔다.

        `eng.S` 는 엔진이 제자리에서 고쳐 쓰는 버퍼다.  참조만 들고 있다가
        스텝이 끝난 뒤에 베끼면 한 칸 **뒤**(auto-reset 까지 지난) 상태가 들어가고,
        보조 head 의 타깃이 판 경계에서 조용히 20 km 짜리 잔차를 만든다
        (실측: 유효 표본의 0.09 % 가 1 km 를 넘었다).
        """
        if self.states is not None:
            self.states[self.pos].copy_(S)

    def add_extra(self, acc, hp) -> None:
        """v2 보조 타깃용 -- 지금 관측 시점의 재구성 가속도와 체력 (스텝 전에)."""
        if self.acc is not None:
            self.acc[self.pos].copy_(acc)
            self.hp[self.pos].copy_(hp)

    def add_frame(self, f) -> None:
        """`observations[pos]` 의 **맨 뒤 프레임**을 스텝 전에 베껴 둔다.

        `add_state` 와 같은 이유다 -- `gpu/obs.py` 가 제자리 갱신으로 바뀌면서
        `obs(S)` 가 같은 출력 버퍼를 돌려주므로, 참조만 들고 있다가 스텝 뒤에
        베끼면 **한 칸 앞선 프레임**이 들어간다.  그러면 재조립한 스택이 통째로
        한 칸 밀리는데, 손실 곡선에는 안 보인다 (`--selftest` 가 오차 2.0 으로
        잡았다).
        """
        self.frames[self.pos + self.lag].copy_(f)

    def add(self, action, reward, episode_start, value, log_prob) -> None:
        t = self.pos
        self.starts_ext[t + self.lag] = episode_start
        self.actions[t] = action.reshape(self.actions.shape[1:])
        self.rewards[t] = reward
        self.episode_starts[t] = episode_start
        self._values[t] = value.reshape(-1)
        self.log_probs[t] = log_prob.reshape(-1)
        self.pos = t + 1

    def stack_rows(self, idx: torch.Tensor) -> torch.Tensor:
        """평평한 인덱스 `idx` 의 **쌓인 관측** `(m, 49*4)` 를 다시 만든다.

        `my_network.FrameStacker` 규약을 식 하나로 옮긴 것이다.  `_roll` 을 펴면

            stack_t = [f_{t-3}, f_{t-2}, f_{t-1}, f_t] 이고,
            f_{t-k} 는 (t-k, t] 구간의 `episode_starts` 를 전부 곱해서 살아남는다

        (`_roll` 이 판이 끝날 때마다 앞칸 전체에 `~done` 을 곱하기 때문이다).
        그래서 "그 구간에 리셋이 없다" 를 누적합 차이로 재서 마스크로 쓴다 --
        판이 시작된 스텝의 앞 프레임이 정확히 0 으로 눌린다.

        `python gpu/train_gpu.py --selftest` 가 이것을 실제 롤아웃과 대조한다
        (최대오차 0 이어야 한다).

        🔴 **네 프레임을 gather 한 번으로 모은다** (2026-09-23).  전에는 지연
        마다 따로 `frames[r-k, b]` 를 모아 `out` 의 조각에 베껴 넣었다 -- 경사
        하나에 gather 4 + 복사 4 + 곱 3 = 커널 11 개이고, 그 복사 넷이 순전히
        덤이었다 (모은 자리에서 최종 자리로 옮기기만 한다).  인덱스를 `(m, 4)`
        로 세우면 gather 가 `(m, 4, 49)` 를 **처음부터 최종 배치로** 내주므로
        `reshape` 이 공짜고 복사가 사라진다.  값은 비트까지 같다 (같은 원소를
        같은 마스크로 곱한다) -- `--selftest` 의 재조립 대조가 최대오차 0 이다.

            미니배치 65,536 하나   586 -> 375 us   (환경 65,472 기준 경사 640 회)
        """
        t = torch.div(idx, self.B, rounding_mode="floor")
        b = idx - t * self.B
        r = t + self.lag                                  # 확장 좌표
        rr = r.unsqueeze(1) - self._ks                    # (m, 4) 지연 3,2,1,0
        bb = b.unsqueeze(1).expand_as(rr)
        out = self.frames[rr, bb]                         # (m, 4, 49)
        if self.lag:
            w = self._cum[rr, bb]                         # (m, 4)
            out[:, :self.lag].mul_(
                ((w[:, self.lag:] - w[:, :self.lag]) == 0).unsqueeze(2))
        return out.reshape(-1, self.D)

    @torch.no_grad()
    def build_aux(self, scale_m) -> None:
        """롤아웃이 다 찬 뒤 한 번.  잔차 타깃을 만들어 평평하게 눕힌다."""
        if self.states is None:
            return
        n = self.T * self.B
        if self.aux_v2 and getattr(self, "_aux2_scale", None) is None:
            # 나눔수는 디바이스 텐서로 한 번만 -- 파이썬 튜플이면 부를 때마다 pageable H2D 복사
            # (= 동기화) 이고 롤아웃 끝 CUDA 그래프가 캡처를 거부한다 (조사 5-2).  값은 같다.
            self._aux2_scale = torch.as_tensor(AUX2_SCALE, device=self.states.device,
                                               dtype=self.states.dtype)
        if self.aux_v2 and self.states.is_cuda and _FR().AUX_ON:
            # 스레드 하나 = (t, b) 하나 커널이 fp16 타깃 · 마스크를 바로 쓴다 (`gpu/fused_rollout.aux2`
            # -- 아래 torch 판 + clamp 와 같은 규칙, 교전 칸 합산 순서만 달라 fp16 1 ulp 가 드물다).
            if self.aux_target is None:
                self.aux_target = torch.zeros(n, AUX2_DIM, device=self.states.device,
                                              dtype=torch.float16)
                self.aux_mask = torch.zeros(n, len(AUX2_GROUPS), device=self.states.device,
                                            dtype=self.states.dtype)
            if AUX2_PRIV:
                self._aux_priv_fill(n)
            else:
                _FR().aux2(self, self._aux2_scale)
            return
        if self.aux_v2:
            tgt, msk = aux_targets_v2(self.states, self.acc, self.hp,
                                      self.episode_starts, self._aux2_scale)
            tgt = tgt.reshape(n, AUX2_DIM)
            msk = msk.reshape(n, len(AUX2_GROUPS))
        else:
            tgt, msk = aux_targets(self.states, self.episode_starts, scale_m)
            tgt = tgt.reshape(n, AUX_DIM)
            msk = msk.reshape(n, len(AUX_HORIZON))
        # 첫 롤아웃에서 한 번 잡고 그 뒤로는 **제자리로 베낀다** (`_cum` 주석).
        # v2 는 **타깃만** fp16 으로 든다 -- 표준편차로 나눈 O(1) 값이라 반올림이 5e-4 다
        # (36 칸 x 6.3 M 행이 fp32 로 0.9 GB).  마스크는 fp32 로 둔다: 손실의 분모가
        # 마스크 합이라 fp16 이면 6 만을 넘는 순간 inf 가 되어 aux 손실이 통째로 0 이
        # 된다 (실제로 한 번 그렇게 0 이 찍혔다).
        if self.aux_target is None:
            _dt = torch.float16 if self.aux_v2 else tgt.dtype
            self.aux_target = torch.empty_like(tgt, dtype=_dt)
            self.aux_mask = torch.empty_like(msk)
        if AUX2_PRIV:                          # 특권 칸 (T4-4) -- 관측 뒤 14 열, 마스크 1
            fr = self.frames.view(n, -1)
            tgt[:, AUX2_CORE_DIM:] = fr[:, fr.shape[1] - AUX2_PRIV:].to(tgt.dtype)
            msk[:, -1] = 1.0
        if self.aux_target.dtype == torch.float16:
            # fp16 최대 65504 -- 넘는 값은 inf 가 되어 손실을 NaN 으로 만든다 (`aux_targets_v2`
            # 머리 주석).  마스크 1 자리에서 이만큼 큰 잔차는 어차피 이상치라 자른다.
            tgt = tgt.clamp(-6e4, 6e4)
        self.aux_target.copy_(tgt)
        self.aux_mask.copy_(msk)

    def _aux_priv_fill(self, n: int) -> None:
        """타깃 커널 (앞 36 칸) 을 임시 버퍼에 돌리고 특권 14 칸 (관측 뒤 열, 그 스텝 값) 을 붙인다 (T4-4)."""
        if getattr(self, "_aux_core_t", None) is None:
            dev = self.states.device
            self._aux_core_t = torch.zeros(n, AUX2_CORE_DIM, device=dev, dtype=torch.float16)
            self._aux_core_m = torch.zeros(n, len(AUX2_GROUPS) - 1, device=dev, dtype=self.states.dtype)
        full_t, full_m = self.aux_target, self.aux_mask
        self.aux_target, self.aux_mask = self._aux_core_t, self._aux_core_m
        try:
            _FR().aux2(self, self._aux2_scale[:AUX2_CORE_DIM].contiguous())
        finally:
            self.aux_target, self.aux_mask = full_t, full_m
        fr = self.frames.view(n, -1)
        full_t[:, :AUX2_CORE_DIM].copy_(self._aux_core_t)
        full_t[:, AUX2_CORE_DIM:].copy_(fr[:, fr.shape[1] - AUX2_PRIV:].to(full_t.dtype))
        full_m[:, :-1].copy_(self._aux_core_m)
        full_m[:, -1].fill_(1.0)

    @torch.no_grad()
    def compute_returns_and_advantage(self, last_values, dones) -> None:
        """크리틱만 다른 λ (11-29 사용자): `AIRCOMBAT_VF_LAMBDA` 가 있으면 그 λ 로 가치 목표 (`_returns`) 를, 정책 어드밴티지는
        원래 λ 로 낸다 (GAE 두 번 -- 크리틱 목표는 덜 출렁이고, 정책은 먼 결과를 그대로 받는다)."""
        lv = VF_LAMBDA
        if lv is None or lv == self.gae_lambda:
            return self._gae_once(last_values, dones)
        lam = self.gae_lambda
        if getattr(self, "_ret_v", None) is None:
            self._ret_v = torch.zeros_like(self._returns)
        self.gae_lambda = lv
        self._gae_once(last_values, dones, weight=False)
        self._ret_v.copy_(self._returns)
        self.gae_lambda = lam
        self._gae_once(last_values, dones)
        self._returns.copy_(self._ret_v)

    def _gae_once(self, last_values, dones, weight: bool = True) -> None:
        """`SB3 RolloutBuffer.compute_returns_and_advantage` 를 텐서로 옮긴 것.

        식은 한 글자도 안 바꿨다 -- `delta = r + gamma*V'*(1-done') - V`,
        `A = delta + gamma*lambda*(1-done')*A'`, `return = A + V`.
        """
        if self.rewards.is_cuda and _FR().GAE_ON:
            # 스레드 하나 = 환경 하나 커널 (`gpu/fused_rollout.gae`) -- 아래 루프와 비트 동일.
            # 루프는 T x 커널 9 개라 호스트가 병목이었다 (학습자 5 벌 약 120 ms/이터).
            _FR().gae(self, last_values, dones)
            if weight:
                self._loss_weight()
            return
        last_gae = torch.zeros(self.B, device=self.rewards.device)
        last_values = last_values.reshape(-1)
        for t in reversed(range(self.T)):
            if t == self.T - 1:
                next_non_terminal = 1.0 - dones.to(self.rewards.dtype)
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.episode_starts[t + 1]
                next_values = self._values[t + 1]
            delta = (self.rewards[t] + self.gamma * next_values * next_non_terminal
                     - self._values[t])
            last_gae = (delta + self.gamma * self.gae_lambda
                        * next_non_terminal * last_gae)
            self.advantages[t] = last_gae
        torch.add(self.advantages, self._values, out=self._returns)   # 제자리 (`_cum` 주석)
        if weight:
            self._loss_weight()

    def _loss_weight(self) -> None:
        """진 판 더 세게 (11-29 사용자): 돌려받을 값 (GAE 목표) 이 음수 = 지는 · 비기는 쪽으로 가는 스텝의 어드밴티지에
        `LOSS_ADV_W` 를 곱한다.  롤아웃이 20 스텝이라 판 결과를 롤아웃 안에서 못 보므로 크리틱 (판 결과 예측) 이 판정한다.
        목표 값 (`_returns`) 은 그대로 -- 크리틱 학습은 안 바뀐다."""
        if LOSS_ADV_W != 1.0:
            self.advantages.mul_(1.0 + (LOSS_ADV_W - 1.0) * (self._returns < 0).to(self.advantages.dtype))

    # -- PPO.train() 이 보는 면 -------------------------------------------

    @property
    def values(self):
        return self._values.flatten().cpu().numpy()

    @property
    def returns(self):
        return self._returns.flatten().cpu().numpy()

    def get(self, batch_size: int | None = None):
        n = self.T * self.B
        act = self.actions.reshape(n, -1)
        val = self._values.reshape(n)
        lp = self.log_probs.reshape(n)
        adv = self.advantages.reshape(n)
        ret = self._returns.reshape(n)
        # 프레임 마스크용 누적합.  에폭마다 다시 세지 않게 여기서 한 번.
        torch.cumsum(self.starts_ext, dim=0, out=self._cum)
        idx = torch.randperm(n, device=act.device)
        bs = n if batch_size is None else int(batch_size)
        for s in range(0, n, bs):
            i = idx[s:s + bs]
            self.idx = i
            yield RolloutBufferSamples(self.stack_rows(i), act[i], val[i],
                                       lp[i], adv[i], ret[i])


# =============================================================================
# 학습기
# =============================================================================

class _Aux(nn.Module):
    """정책 몸통·가치 몸통에 하나씩 붙는 선형 예측 head.

    ## 왜 `policy` 의 서브모듈로 안 넣었나

    넣으면 `model.save()` 가 `policy.state_dict()` 와 `policy.optimizer.
    state_dict()` 에 head 를 같이 적는다.  그러면

      * `PPO.load` 의 첫 시도(`exact_match=True`)가 깨지고
      * 옵티마이저는 **파라미터 그룹 수가 다르면 `ValueError`** 라 SB3 가 잡지도
        못한다 -- `my_h2h.py` 와 채점기에서 "돌지 않는 제출" 이 된다.

    그래서 head 는 정책 **바깥**에 두고 자기 옵티마이저를 쓴다.  저장 zip 은
    aux 를 안 켠 실행과 **바이트 구조가 같다** ("추론 시 head 를 제거" 가 저절로
    지켜진다).  몸통 파라미터는 원래 옵티마이저가 갱신하므로, aux 손실이 몸통에
    주는 경사는 그대로 살아 있다.

    ## 손실을 SB3 `train()` 안으로 넣는 법

    `PPO.train()` 을 베끼지 않는다.  손실에서 **선형인 자리는 엔트로피 항 하나**
    뿐이다 (`loss = pg + ent_coef*(-entropy.mean()) + vf_coef*value_loss`).
    그래서 `evaluate_actions` 가 돌려주는 엔트로피에

        entropy - (AUX_COEF / ent_coef) * (aux - aux.detach())

    를 실어 보낸다.  `aux - aux.detach()` 는 **값이 정확히 0** 이고 경사만
    `d aux` 다.  그래서

      * 손실에는 정확히 `+ AUX_COEF * aux` 가 더해지고
      * `my_network._PPO` 가 재는 `entropy_true` 는 **한 톨도 안 움직인다**
        (엔트로피 목표 제어기가 aux 때문에 오작동하지 않는다)

    BC 앵커가 같은 자리를 쓰지만 부딪히지 않는다 -- `_PPO.train()` 이 이 래퍼를
    `eval_orig` 로 삼아 그 위에 자기 항을 얹는다.  둘 다 더해진다.
    """

    def __init__(self, latent: int, dim: int = AUX_DIM) -> None:
        super().__init__()
        self.pi = nn.Linear(latent, dim)
        self.vf = nn.Linear(latent, dim)


def attach_aux(model, buf, coef: float):
    """`_Aux` 를 세우고 SB3 업데이트 루프에 끼운다.  `coef<=0` 이면 아무것도 안 한다.

    끼우는 데는 세 자리를 건드린다 (전부 이 함수 안, 남의 파일은 안 고친다).

        `mlp_extractor.forward_actor/critic`  잠재 벡터를 훔쳐 온다 (계산 안 늘린다)
        `policy.evaluate_actions`             aux 손실을 엔트로피에 실어 보낸다
        `policy.optimizer.zero_grad/step`     head 옵티마이저를 같이 돌린다
    """
    if coef <= 0:
        return None
    pol = model.policy
    latent = pol.mlp_extractor.latent_dim_pi
    _cm = 1 if os.environ.get("AIRCOMBAT_CRITIC_MIMIC", "0") == "1" else 0
    aux = _Aux(latent, getattr(buf, "aux_dim", AUX_DIM)).to(model.device)   # 칸 수는 그대로 (64 칸 머리는 융합 역전파가 못 받는다)
    #: 11-29 사용자: 정책 몸통에 "지금 크리틱 예측 따라하기" 한 칸 (aux.pi 의 마지막 칸 -- 그 칸의 원래 보조 타깃은 버린다).  타깃 = 같은 순전파의 크리틱 값 (특권 포함,
    #: 정답) -- 경사가 정책 몸통으로 들어가 크리틱이 아는 판세를 정책 몸통이 직접 배운다.  가중치 `AIRCOMBAT_CM_COEF`.
    aux.cm = _cm
    # 정책 옵티마이저와 같은 이유로 cuda 에서는 fused 다 (`_fused_adam` 머리말).
    # 이쪽은 저장되지 않으므로 형식 후크는 상관없지만 같은 함수를 쓴다.
    aux_opt = (_fused_adam(aux.parameters(), lr=N.LEARNING_RATE, eps=1e-5)
               if model.device.type == "cuda" else
               torch.optim.Adam(aux.parameters(), lr=N.LEARNING_RATE, eps=1e-5))

    mx = pol.mlp_extractor
    fa, fc = mx.forward_actor, mx.forward_critic
    cache: dict = {}

    def fa2(x):
        z = fa(x)
        cache["pi"] = z
        return z

    def fc2(x):
        z = fc(x)
        cache["vf"] = z
        return z

    mx.forward_actor, mx.forward_critic = fa2, fc2

    eval_orig = pol.evaluate_actions
    # 손실 기록은 **GPU 텐서**에 쌓는다.  `float(...)` 로 받으면 미니배치마다
    # 호스트 동기화가 하나 더 붙는다 (`train_step` 머리말 참고).
    stat_t = torch.zeros((), device=model.device)

    def evaluate(obs, actions):
        values, log_prob, entropy = eval_orig(obs, actions)
        buf = aux.buf                 # 좌석 몰아주기가 버퍼를 갈아 끼운다 (`_replan`)
        if buf.aux_target is None or buf.idx is None:
            return values, log_prob, entropy
        i = buf.idx
        t, m = buf.aux_target[i], buf.aux_mask[i]
        # 마스크는 지평별 3 칸씩 펴서 건다.  판 경계를 건넌 타깃은 여기서 0 이 된다.
        # v2 는 묶음마다 폭이 달라(3 / 5 / 2) 색인으로 편다.
        w = (m.repeat_interleave(3, dim=1) if buf.aux_expand is None
             else m.index_select(1, buf.aux_expand))
        got = [cache[k] for k in ("pi", "vf") if k in cache]
        if not got:
            return values, log_prob, entropy
        n = w.sum().clamp(min=1.0)
        # 마스크 0 자리 타깃을 0 으로 -- 거기 inf 가 있으면 `(y - inf)^2 * 0` 이 NaN 이다.
        # `where(w > 0, (y - t)^2, 0)` 은 안 된다: 값은 막아도 역전파가 2 (y - t) * 0 = NaN.
        t = torch.where(w > 0, t, torch.zeros((), device=t.device, dtype=t.dtype))
        _e = t.shape[1] - (1 if getattr(aux, "cm", 0) else 0)
        tot = sum(((getattr(aux, k)(cache[k])[:, :_e] - t[:, :_e]) ** 2 * w[:, :_e]).sum() / n
                  for k in ("pi", "vf") if k in cache)
        stat_t.add_(tot.detach())
        c = coef / max(float(model.ent_coef), 1e-8)
        return values, log_prob, entropy - c * (tot - tot.detach())

    pol.evaluate_actions = evaluate

    opt = pol.optimizer
    zero_orig, step_orig = opt.zero_grad, opt.step

    def zero_grad(*a, **k):
        aux_opt.zero_grad(set_to_none=True)
        return zero_orig(*a, **k)

    def step(*a, **k):
        nn.utils.clip_grad_norm_(aux.parameters(), N.MAX_GRAD_NORM)
        aux_opt.step()
        return step_orig(*a, **k)

    opt.zero_grad, opt.step = zero_grad, step
    aux.buf = buf
    aux.stat_t = stat_t
    aux.opt = aux_opt        # `_check_train` 이 상태를 되돌리려면 손이 닿아야 한다
    # `train_multi` 는 이 후크(`evaluate`)를 안 거치고 같은 식을 직접 쓴다 --
    # 계수를 텐서로 들어야 해서다 (`_Slot.begin`).  그래서 계수를 밖에 내놓는다.
    aux.coef = float(coef)
    aux.cache = cache        # `_Slot._step` 이 스텝 끝에 비운다 (거기 주석)
    return aux


class _Spaces(gym.Env):
    """공간만 있는 껍데기 환경.

    SB3 `PPO` 는 생성자에서 `env` 를 요구하고, 거기서 `observation_space` 와
    `action_space` 를 읽어 정책을 세운 뒤 zip 에도 적는다.  **스텝은 한 번도
    돌지 않는다** -- 롤아웃은 `gpu/vec.py` 가 만든다.
    """

    def __init__(self, obs_dim: int, n_act: int, cont: bool | None = None) -> None:
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,),
                                                dtype=np.float32)
        # 연속 (`my_network.CONTINUOUS`, 또는 착취자 출력층 `cont`) -- [-1, 1] 두 칸 (기수 · 속도), SB3 가 대각 가우시안을 쓴다
        cont = N.CONTINUOUS if cont is None else bool(cont)
        self.action_space = (gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32) if cont
                             else gym.spaces.Discrete(n_act))

    def reset(self, **kw):
        return np.zeros(self.observation_space.shape, np.float32), {}

    def step(self, a):
        return np.zeros(self.observation_space.shape, np.float32), 0.0, True, False, {}


def build(obs_dim: int, n_act: int, device: str, seed: int, batch_size: int,
          total_steps: int, bc: str | None, version: int = 1, head=None):
    """`my_network._PPO` 를 GPU 롤아웃용으로 세운다.

    하이퍼파라미터는 전부 `my_network` 에서 읽는다.  여기에 숫자를 적지 않는
    것이 요점이다 -- CPU 실행과 비교하려면 두 경로가 같은 상수를 봐야 한다.

    `version` 은 관측 판.  v1 은 **예전 그대로**("MlpPolicy", [256,256], 10 에폭)이고
    v2 는 `my_network.V2Policy` ([1024,1024], 정규화 버퍼, 특권 가치망), 4 에폭이다.
    v3 는 `my_network.V3Policy` (1024 x 4 + 잔차, 나머지는 v2 와 같다).
    판 번호를 모델 속성 `obs_version` 으로 심는다 -- SB3 가 zip 에 적어 두므로
    `policy.Policy(weights=...)` 가 체크포인트만 보고 관측·스택을 고른다.
    `obs_dim` 은 인자다 -- 관측 v3 가 합쳐지기 전에도 v3 몸통을 v2 관측(343 + 18)으로 세운다.
    `head` = (연속인가, 격자 이름값 | None) -- 프로세스와 다른 출력층 (착취자, `gpu/exp_heads.py`).  None 이면 프로세스 것.
    """
    cont, grid = (None, None) if head is None else (bool(head[0]), head[1])
    if bc is not None or KICK_MODEL_ID is None:
        N.INIT_FROM = bc                  # BC 앵커·워밍스타트가 읽는 이름 (킥스타트 중엔 착취자를 세워도 안 지운다)
    env = DummyVecEnv([lambda: _Spaces(obs_dim, n_act, cont)])
    v2 = N.normed(version)                # v2 계열 (v2, v3)
    model = N._PPO(
        N.policy_class(version) if v2 else "MlpPolicy", env, seed=seed, device=device,
        n_steps=32, batch_size=32,        # 안 쓰는 SB3 내부 버퍼.  아래에서 갈아낀다
        n_epochs=N.N_EPOCHS_BY_VERSION[int(version)],
        gamma=N.GAMMA, gae_lambda=N.GAE_LAMBDA,
        learning_rate=N.LEARNING_RATE, clip_range=N.CLIP_RANGE,
        ent_coef=N.ENT_COEF, vf_coef=N.VF_COEF,
        max_grad_norm=N.MAX_GRAD_NORM, target_kl=0.03, verbose=0,
        policy_kwargs=N.policy_kwargs(version, cont=cont, grid=grid))
    if v2:
        model.obs_version = int(version)
    model.batch_size = int(batch_size)
    model._total = int(total_steps)
    # SB3 내부 버퍼는 아래에서 `_GpuBuffer` 로 갈아 끼운다.  다만 `n_steps` 는
    # **유효한 정수로 남겨야 한다** -- `PPO.load` 가 zip 의 `n_steps` 로
    # `RolloutBuffer` 를 다시 세우므로, None 을 저장하면 `my_h2h.py` 가 그 zip 을
    # 못 읽는다 (= 채점기가 "돌지 않는 제출"로 처리하는 것과 같은 고장).
    model.n_steps = int(N.N_STEPS)
    if model.device.type == "cuda":
        model.policy.optimizer = _fused_adam_like(
            model.policy.optimizer, adamw_wd=(N.WEIGHT_DECAY_V12 if int(version) == 12 else None))
    return model


# --- fused Adam -------------------------------------------------------------
#
# SB3 기본 옵티마이저는 `torch.optim.Adam(eps=1e-5)` 이고 cuda 에서는 foreach
# 경로다 -- 파라미터 12 개를 `_foreach_*` 커널 **열 개 남짓**으로 돌리고, `step`
# 을 CPU 텐서로 들고 있어서 bias correction 을 호스트에서 계산한다.  fused 는 그
# 전부를 커널 **하나**(+ step 증가 하나)로 낸다.  식은 같다 (Adam 원식, 같은 lr /
# betas / eps) -- 다른 것은 float32 연산 순서뿐이고, `--selftest` 의 "업데이트 경로
# 대조" 는 두 경로가 **같은 옵티마이저 객체**를 쓰므로 여전히 최대오차 0 이다.
# foreach 와 fused 를 같은 파라미터·같은 경사로 직접 대면 한 스텝 차가 최대
# 2.98e-08 (가중치 크기 0.1~0.4 의 1 ulp) 이다.
#
# 번 것은 작다 -- Adam 이 경사 한 번의 2.4 % 뿐이라서다 (`train_step` 머리말의 표).
# 기본 설정(환경 65,472 x 96, 착취자 넷) 7 이터 평균으로 Main 갱신 5.384 -> 5.349 s,
# 착취자 갱신 2.687 -> 2.657 s.  그래도 커널 수가 줄어 뒤의 CUDA 그래프 캡처가
# 가벼워지고, 값은 그대로이니 안 할 이유가 없다.
#
# 🔴 **저장 형식은 한 비트도 안 바꾼다.**  `Optimizer.load_state_dict` 는 **저장된
# 쪽의** `param_groups` 설정(`fused` 포함)으로 덮어쓰므로, 손대지 않으면
#   * 옛 체크포인트(`runs/g0probe`)를 `--resume` 하는 순간 `fused=None` 이 실려
#     조용히 foreach 로 되돌아가고,
#   * 새 체크포인트에는 `fused=True` 와 cuda 위의 `step` 이 적혀, 옛 코드·채점기가
#     읽을 때 옵티마이저가 fused 로 바뀐다.
# 그래서 후크 둘을 단다: 내보낼 때는 기본 Adam 모양(`fused=None`, `step` 은 CPU
# float32)으로 되돌려 적고, 읽은 뒤에는 fused 를 다시 켜고 `step` 을 디바이스로
# 옮긴다.  후크는 옵티마이저 객체에만 붙어 있고 zip 에는 안 들어간다 (zip 은
# `state_dict()` 가 내준 **평범한 dict** 만 담는다).

def _plain_adam_sd(opt, sd):
    """`state_dict()` 뒤 후크: fused 흔적을 지워 기본 Adam 과 같은 dict 로 만든다.

    안쪽 state dict 는 **옵티마이저가 들고 있는 그 객체**라(`Optimizer.state_dict`
    가 얕게 싼다) 제자리에서 고치면 학습 중인 상태가 CPU 로 끌려간다 -- 새 dict 를
    만들어 바꿔 끼운다.
    """
    for g in sd["param_groups"]:
        g["fused"] = None
        g["capturable"] = False
        if torch.is_tensor(g["lr"]):
            g["lr"] = float(g["lr"])
    sd["state"] = {k: ({**v, "step": v["step"].detach().to("cpu", torch.float32)}
                       if torch.is_tensor(v.get("step")) else v)
                   for k, v in sd["state"].items()}
    return sd


def _refuse_adam(opt) -> None:
    """`load_state_dict()` 뒤 후크: 저장본이 덮어쓴 설정을 fused 로 되돌린다."""
    for g in opt.param_groups:
        g["fused"] = True
        g["foreach"] = None
        for p in g["params"]:
            s = opt.state.get(p)
            if s and torch.is_tensor(s.get("step")):
                s["step"] = s["step"].to(device=p.device, dtype=torch.float32)


def _fused_adam(params, **kw):
    """fused Adam 하나 + 저장 형식 후크.  cuda 전용이다 (부르는 쪽이 가른다)."""
    opt = torch.optim.Adam(params, fused=True, **kw)
    opt.register_state_dict_post_hook(_plain_adam_sd)
    opt.register_load_state_dict_post_hook(_refuse_adam)
    return opt


def _fused_adam_like(opt, adamw_wd=None):
    """SB3 가 세운 Adam 을 **같은 lr / betas / eps** 의 fused Adam 으로 갈아 끼운다.
    `adamw_wd` 를 주면 decoupled weight decay 의 fused AdamW (판 12, 11-30 계획 T5-3).

    학습 전(상태가 빈) 옵티마이저만 받는다 -- 모멘텀이 든 것을 갈아 끼우면
    상태가 날아간다.  SB3 정책은 파라미터 그룹이 하나뿐이다.
    """
    if len(opt.param_groups) != 1 or len(opt.state):
        raise RuntimeError("fused 로 바꿀 수 있는 것은 학습 전 단일 그룹 Adam 뿐이다")
    g = opt.param_groups[0]
    if adamw_wd is not None:
        o = torch.optim.AdamW(g["params"], lr=g["lr"], betas=g["betas"], eps=g["eps"],
                              weight_decay=float(adamw_wd), fused=True)
        o.register_state_dict_post_hook(_plain_adam_sd)
        o.register_load_state_dict_post_hook(_refuse_adam)
        return o
    return _fused_adam(g["params"], lr=g["lr"], betas=g["betas"], eps=g["eps"],
                       weight_decay=g["weight_decay"], amsgrad=g["amsgrad"])


def warm_start(model, bc: str | None, scratch: bool) -> str:
    """BC 가중치에서 출발한다.  못 읽으면 **소리 내어** 죽는다.

    `my_network.build` 와 같은 태도다 -- 조용히 무작위에서 출발하면 곡선만
    보고는 알 수 없고, 반나절을 버린 뒤에야 알게 된다.
    """
    if scratch or not bc:
        return "scratch"
    p = HERE.parent / bc
    if not p.is_file():
        raise SystemExit(f"\n{p} 가 없다.  `python my_bc.py` 로 만들거나 "
                         f"`--scratch` 로 무작위에서 출발해라.\n")
    try:
        model.set_parameters(str(p))
    except Exception as e:                                     # noqa: BLE001
        raise SystemExit(
            f"\n{p.name} 을 지금 구조에 실을 수 없다 "
            f"({e.__class__.__name__}: {e}).\n"
            f"  지금 구조는 {model.observation_space.shape[0]} "
            f"(= 49 x {N.FRAME_STACK}) -> MLP{list(N.NET_ARCH)} 다.\n"
            f"  고치는 법:  python my_bc.py --episodes 60 --epochs 20\n"
            f"  BC 없이 가려면 --scratch\n") from e
    return bc


# =============================================================================
# 업데이트 -- SB3 `train()` 을 호스트 동기화 없이 다시 쓴 것
# =============================================================================
#
# SB3 `PPO.train()` 은 미니배치마다 호스트로 **일곱 번** 내려온다:
#
#     pg_losses.append(policy_loss.item())                   ppo.py:230
#     clip_fraction = ... .item()                            ppo.py:231
#     value_losses.append(value_loss.item())                 ppo.py:245
#     entropy_losses.append(entropy_loss.item())             ppo.py:254
#     approx_kl_div = ... .cpu().numpy()                     ppo.py:264
#     ents.append(float(entropy.mean().detach()))            my_network.py:291
#     stat["loss"] += float(tot.detach())                    (이 파일의 aux 후크)
#
# 미니배치마다 일곱 번이다.  기본 설정이면 Main 롤아웃 4,321,152 를 미니배치
# 65,536 으로 가르면 66 덩어리이고 에폭이 10 이라 롤아웃당 미니배치가 660 회,
# 곧 동기화가 **4,620 번**이다.  아래
# `train_step` 은 같은 식을 같은 순서로 계산하고 기록만 GPU 텐서에 누적한다 --
# 내리는 것은 업데이트가 끝난 뒤 **한 번**이다.
#
# **얼마나 버는지는 미리 짐작하지 말 것.**  전에 "미니배치마다 거는 동기화
# 다섯 번이 비용의 대부분" 이라고 적혀 있었는데 **틀렸다.**  재 보니
# (TF32 on, aux on -- 즉 실제 학습 조건.  업데이트만, 에폭 10):
#
#     미니배치     SB3 (동기화 7 회/배치)   train_step      차이
#      8,192            205,297             215,448       +4.9 %
#     32,768            605,332             664,408       +9.8 %
#     65,536            781,090             804,708       +3.0 %   <- 기본값
#
# 경사 하나를 구간별로 뜯으면 (미니배치 65,536, TF32 on):
#
#     역전파 53.8 %   순전파 30.7 %   미니배치 만들기 8.4 %
#     손실 3.5 %      Adam 2.4 %      grad clip 1.3 %
#     (Adam 은 그때 foreach 였다.  지금은 fused -- `_fused_adam` 머리말)
#
# **순전파 + 역전파가 85 %** 다.  동기화 일곱 번은 0.13 ms 뿐이고 나머지는
# 커널 실행 60 여 회인데, 기본 미니배치에서는 경사 하나가 8.7 ms 라 그 실행
# 대기가 이미 묻힌다.  그래서 여기서 더 짜낼 것은 **없다** -- 업데이트 한
# 스텝을 CUDA 그래프로 떠도 실행 대기가 아니라 계산이 벽이라 안 남고, 남은
# 길은 autocast 나 `torch.compile` 인데 **둘 다 수치를 바꾼다**.
# 그래도 `train_step` 을 두는 이유는 **공짜이고 정확히 같기 때문**이다
# (`--selftest` 가 정책 가중치 최대오차 0 으로 묶는다).
#
# 🔴 **위 "더 짜낼 것이 없다" 는 틀렸다** (2026-09-21 재측정).  위 표는 SB3 가
# 미니배치마다 거는 `.item()` 일곱 개만 셌고, **SB3 가 세우는 `Categorical` 의
# 인자 검증이 거는 동기화 둘**(생성자·`log_prob`)을 못 봤다.  그 둘이 남아 있는 한
# 미니배치마다 CPU 가 GPU 를 기다렸다가 다시 커널 270 여 개를 넣는다:
#
#     미니배치 65,536 하나 (TF32 on, aux on)   CPU 가 넣는 시간   벽시계
#         검증 동기화 둘 남음                   8.17 ms          8.31 ms
#         검증 끔 (`_Slot.minibatch`)           6.22 ms          7.49 ms
#     (GPU 커널 시간 합은 6.5~6.8 ms 로 같다 -- 계산은 그대로이고 기다림만 빠졌다)
#
# 기본 설정 7 이터 평균으로 Main 갱신 5.349 -> 4.726 s, 착취자 갱신 2.657 -> 2.352 s,
# 업데이트 구간 GPU 사용률 83 -> 91 %.  남은 벽은 CPU 가 커널을 넣는 속도다 (6.22 ms
# 대 GPU 6.5 ms 로 거의 붙었다) -- 그것을 걷는 것이 CUDA 그래프다.
#
# **그래서 한 스텝을 CUDA 그래프로 뜬다** (`_Slot._graph`).  미니배치 하나가 커널
# 270 여 개 대신 `idx.copy_` + `replay` 둘이다.  같은 조건 7 이터 평균:
#
#                      eager (동기화 제거까지)   그래프
#     Main 갱신              4.726 s            4.148 s
#     착취자 갱신            2.352 s            2.068 s
#     업데이트 GPU 사용률     91 %               99 %
#
# `torch.compile(mode="reduce-overhead")` 가 아니라 손으로 뜬 이유: 그쪽은 Inductor
# 가 커널을 융합해 **수치가 바뀌고**(이 파일의 `--compile` 도움말과 같은 이유),
# Windows 에서 Triton 첫 컴파일이 수 분이다.  손으로 뜬 그래프는 eager 와 **같은
# 커널을 같은 순서로** 다시 트는 것뿐이라 `--selftest` 의 "업데이트 그래프-eager
# 대조" 가 최대오차 0 이다.
#
# 손실 식을 한 글자도 안 바꾼 것이 요점이다.  특히 BC 앵커와 aux 를 엔트로피
# 항에 실어 보내는 꼴(`entropy - c*kl`)을 그대로 뒀다 -- 수학적으로 같은
# `loss + w*kl` 로 펴면 부동소수점 결과가 달라져서 `--check-train` 의
# "가중치 최대오차 0" 이 안 나온다.
#
# `target_kl` 조기중단만 예외다.  그것은 **값을 봐야** 멈출지 정할 수 있어서
# 동기화를 완전히 없앨 수 없다.  두 모드를 뒀다 (`--kl-check`).
#
#     batch  미니배치마다 판정한다.  SB3 와 **완전히 같다** -- 걸린 미니배치의
#            갱신을 건너뛰고 거기서 멈춘다.  판정은 **디바이스에서** 하고
#            (아래 "멈춤을 디바이스에서"), 호스트는 에폭 끝에 한 번만 읽는다.
#            동기화 10 회/롤아웃 (전에는 미니배치마다 = 기본 설정 640 회)
#     epoch  에폭 끝에만 본다.  동기화 10 회/롤아웃.  조기중단이 **실제로 걸릴
#            때만** SB3 와 달라진다 (SB3 는 걸린 미니배치의 갱신을 건너뛰고 바로
#            멈추고, 이쪽은 그 에폭을 마치고 멈춘다)
#
# ## 멈춤을 디바이스에서 -- 미니배치마다 `float(approx_kl)` 을 안 읽는다  (2026-09-21)
#
# 전에는 batch 모드가 미니배치마다 `float(approx_kl)` 로 내려와 판정했다.  그 한
# 줄이 GPU 큐를 매번 비운다 -- CPU 가 다음 미니배치의 커널 100 여 개를 다시 넣는
# 동안 GPU 가 논다.  실측 GPU 사용률이 업데이트 구간에서 83 % 였고, 학습
# 프로세스는 CPU 코어 하나를 100 % 로 물고 있었다.
#
# 그래서 판정을 텐서로 옮겼다.  미니배치마다
#
#     run  = ~stopped                       이 미니배치를 셀 것인가
#     stop = stopped | (approx_kl > thresh) 걸렸으면 이 미니배치부터 갱신 안 함
#
# 을 디바이스에서 내고, 옵티마이저는 `stop` 을 fused Adam 의 `found_inf` 로 받아
# **커널 안에서** 갱신을 건너뛴다 (AMP 가 inf 경사를 만났을 때 쓰는 바로 그 길이다.
# 파라미터·모멘텀이 한 비트도 안 움직이고 `step` 도 +1 뒤 -1 로 되돌아간다).
# 기록 누적은 `where(run, x, 0)` 이다 -- 0 을 더하는 것은 정확히 아무것도 안 한 것과
# 같다.  그래서 **멈추는 미니배치가 SB3 와 같고**, 멈춘 뒤의 미니배치는 계산만 되고
# 아무 데도 안 남는다.  호스트는 에폭 끝에 `stopped` 를 한 번 읽어 다음 에폭을
# 돌지 정한다 -- 다음 에폭의 `randperm` 을 SB3 가 뽑는 횟수 그대로 뽑기 위해서다
# (거기서 난수를 더 뽑으면 다음 롤아웃의 행동 샘플이 바뀐다).
# 대가는 멈춘 에폭의 남은 미니배치를 헛계산하는 것뿐인데, 조기중단은 드물다
# (지금 구간의 approx_kl 0.006~0.012 < 문턱 0.045).
#
# ## 착취자 넷을 한 루프로  (2026-09-21)
#
# 전에는 착취자 넷을 `train_step` 으로 **차례로** 불렀다 -- 한 착취자의 열 에폭을
# 다 돌고 다음 착취자로.  이제 `train_multi` 가 넷을 **한 루프**에서 미니배치 단위로
# 번갈아 돈다 (착취자1 미니배치0, 착취자2 미니배치0, ...).  정책마다 제 손실·제
# `ent_coef`·제 lr·제 Adam·제 aux head·제 grad clip·제 조기중단을 그대로 들고
# 다니고(`_Slot`), 섞이는 것은 **순서뿐**이다.  한 정책의 연산열은 따로 돌 때와
# 한 커널도 다르지 않으므로 결과가 **비트 단위로 같다** (`--selftest` 의 "착취자
# 묶음 갱신 대조" 가 최대오차 0 으로 묶는다).
#
# **가중치를 (K, in, out) 으로 쌓아 bmm 하지 않았다 -- 재 보고 버렸다.**
#
#     4 정책 순전파+역전파 (미니배치 65,536, TF32 on, CUDA 이벤트 20 회 평균)
#         정책마다 F.linear            19.3 ms
#         가중치를 쌓아 baddbmm         23.5 ms     <- 22 % 느리다
#
# 미니배치 65,536 이면 행렬 하나가 이미 GPU 를 채워서 bmm 이 벌 몫이 없고, 쌓기
# 복사와 bmm 역전파가 그 위에 붙는다.  게다가 **비트가 안 맞는다**: bmm 역전파의
# 가중치 경사는 누산 순서가 달라 최대 1.3e-2 (크기 ~256 인 원소) 가 갈리고, Adam
# 이 작은 경사를 부호처럼 키워서 한 업데이트 뒤에는 lr 크기(1e-4 대)까지 벌어진다.
# 넷을 한 루프로 도는 것으로 버는 것은 커널 수가 아니라 **동기화 수**다 --
# 착취자마다 에폭 끝 동기화가 따로 있던 것(4 x 10)이 에폭당 한 번(10)이 되고,
# 미니배치마다 있던 것(4 x 80)은 위 절대로 없어졌다.
#
# 🔴 **난수는 순서만 바뀐다.**  정책마다 에폭마다 `randperm` 을 한 번 뽑는 것은
# 같은데, 뽑는 **차례**가 "착취자1 의 열 에폭 -> 착취자2 ..." 에서 "에폭0 의
# 넷 -> 에폭1 의 넷 ..." 이 됐다.  그래서 착취자가 받는 순열 자체는 전과 다른
# 무작위 순열이다 (분포는 같다: 에폭마다 새 균등 순열, 같은 미니배치 수·크기).
# 뽑는 **총 횟수**는 그대로라 뒤따르는 롤아웃이 보는 난수 생성기 위치도 그대로다
# (CUDA `randperm` 의 Philox 오프셋 증가는 길이 `n` 만의 함수이고 착취자 넷의 `n` 이
# 같다).


class _Slot:
    """`train_multi` 안에서 정책 하나가 들고 다니는 것 -- 전부 **그 정책 몫**이다.

    손실 계수·문턱·기록 누산·멈춤 표시를 정책마다 따로 둔다.  여럿을 한 루프에서
    돌려도 서로의 값을 한 번도 안 읽는다.
    """

    def __init__(self, model, aux) -> None:
        self.model, self.aux = model, aux
        self.pol = model.policy
        self.buf = model.rollout_buffer
        if self.pol.share_features_extractor:
            # 아래 `minibatch` 는 SB3 `evaluate_actions` 의 비공유 갈래를 그대로
            # 옮겨 적었다.  `my_network.policy_kwargs` 가 False 로 박는다.
            raise ValueError("share_features_extractor=True 는 지원하지 않는다")
        self.n = self.buf.T * self.buf.B
        self.bs = int(model.batch_size)
        self.n_epochs = int(model.n_epochs)
        # 업데이트마다 값만 바뀌는 것들.  **여기서 한 번 잡고 그 뒤로는 제자리로만
        # 채운다** -- CUDA 그래프가 이 주소들을 박아 두고 읽는다 (`_graph`).
        dev = self.buf.advantages.device
        f32 = dict(device=dev, dtype=torch.float32)
        self.ent_t = torch.zeros((), **f32)
        self.c_t = torch.zeros((), **f32)
        self.wc_t = torch.zeros((), **f32)
        self.thresh = torch.zeros((), device=dev, dtype=torch.float64)
        self.acc = torch.zeros(9, device=dev, dtype=torch.float64)
        self.one = torch.ones((), **f32)
        self.zero = torch.zeros((), **f32)
        self.last_loss = torch.zeros((), **f32)
        self.ep_kl = torch.zeros((), **f32)
        self.stopped = torch.zeros((), device=dev, dtype=torch.bool)
        #: logits 에 NaN 이 한 번이라도 나왔나 (분포 검증을 끈 대신 -- `_step`)
        self.nan = torch.zeros((), device=dev, dtype=torch.bool)
        #: fused Adam 의 `found_inf`.  1 이면 커널이 갱신을 건너뛴다.
        self.skip = torch.zeros((), **f32)
        #: 흡수 (`--absorb`): lambda (텐서 -- 그래프가 읽는다) 와 기록 누산
        #: [KL(선생||학생) 합, argmax 일치 합, 미니배치 수, |흡수 기울기| 합, |PPO 기울기| 합] (logits 에 대한, 융합 경로만)
        self.ab = None
        self.ab_t = torch.zeros((), **f32)
        self.ab_acc = torch.zeros(5, device=dev, dtype=torch.float64)
        #: 출발별 머리 (12-02) 의 출발 갈래마다 [KL 합, argmax 일치 합, 행 수] -- "선생과 얼마나 똑같나" 를 갈래별로
        self.ab_route = torch.zeros(4, 3, device=dev, dtype=torch.float64)
        #: 옵티마이저별 lr 텐서 (그래프 안의 fused Adam 이 읽는다 -- `_graph`)
        self.lr_t: dict = {}
        #: (미니배치 크기, 모드, ...) -> (CUDAGraph, 고정 인덱스 버퍼)
        self.graphs: dict = {}
        self.gsig = None
        self.use_graph = False
        #: v2 는 미니배치 한 스텝 전체를 `precision_v2.compile_step` 으로 감싼다 (켜져
        #: 있을 때만 -- 꺼져 있으면 받은 것을 그대로 돌려준다).  **v1 은 그 파일을
        #: 임포트조차 안 한다.**
        self._P = None
        if getattr(self.pol, "obs_version", 1) >= 2:
            import precision_v2 as P
            f = P.compile_step(self._step)
            if getattr(f, "_precision_v2", False):
                self._step, self._P = f, P

    def begin(self, graph: bool = False) -> None:
        """`PPO.train()` 의 앞부분 -- lr·clip·앵커·계수를 **이번 업데이트 값으로** 고정한다."""
        m, pol, buf = self.model, self.pol, self.buf
        dev = buf.advantages.device
        pol.set_training_mode(True)
        m._update_learning_rate(pol.optimizer)        # `train/learning_rate` 도 여기서 찍힌다
        self.clip_range = m.clip_range(m._current_progress_remaining)
        # 킥스타트는 Main 만 (착취자는 선생을 따라 하지 않는다)
        self.w = (m._anchor_weight() if KICK_MODEL_ID is None or id(m) == KICK_MODEL_ID else 0.0)
        # 가중치가 0 이 되면(킥스타트가 끝나면) 선생 순전파도 끈다 -- 융합 손실 길로 돌아간다
        self.ref = m._anchor() if self.w > 0 else None
        if self.ref is not None:
            self.ref.to(m.device)
        # 흡수 -- Main 만, 이번 롤아웃에 선생 log 확률이 담겼을 때만 (`gpu/absorb.py`)
        ab = _ab_owner(m)
        self.ab = ab if (ab is not None and ab.on and ab.model_id == id(m) and ab.coef_now > 0) else None
        self.ab_t.fill_(ab.coef_now if self.ab is not None else 0.0)
        self.ab_acc.zero_()
        self.ab_route.zero_()
        #: 이번 업데이트에 **실제로 쓴** 계수 (끝의 제어기가 바꾸기 전 값)
        self.ent_coef = float(m.ent_coef)
        # 파이썬 float 대신 **float32 텐서**로 든다.  `c * x` 에서 파이썬 float 은
        # 커널에 float32 로 넘어가므로 값이 같고, 텐서면 CUDA 그래프에 박히지 않고
        # 업데이트마다 바뀔 수 있다 (`ent_coef` 는 제어기가 매번 고친다).
        self.ent_t.fill_(self.ent_coef)
        coef = 0.0 if self.aux is None else float(self.aux.coef)
        self.c_t.fill_(coef / max(self.ent_coef, 1e-8))
        self.wc_t.fill_(self.w / max(self.ent_coef, 1e-8))
        # 문턱은 **float64** 로 비교한다.  SB3 는 `float(approx_kl) > 1.5*target_kl`
        # 을 파이썬 float(= float64) 으로 비교한다.  float32 문턱으로 바꾸면
        # float32(0.045) = 0.0450000018 이라 경계 한 칸에서 판정이 갈린다.
        tk = m.target_kl
        self.thresh.fill_(math.inf if tk is None else 1.5 * tk)
        #  0 ent  1 kl_bc  2 pg  3 vf  4 entloss  5 clipfrac  6 approx_kl  7 n
        #  8 approx_kl 을 센 미니배치 수
        #
        # **6·8 번만 에폭마다 0 으로 지운다** (`new_epoch`).  SB3 는 `approx_kl_divs
        # = []` 를 에폭 루프 **안**에 두고 나머지 리스트(`pg_losses` 등)는 밖에 둔다
        # (ppo.py).  그래서 `train/approx_kl` 만 **마지막 에폭의 평균**이고 나머지는
        # 열 에폭 전체의 평균이다.  열 에폭을 합쳐 평균 내면 approx_kl 이 에폭마다
        # 커지는 만큼 **낮게 찍히는데**, 그 값은 정책이 한 롤아웃에서 얼마나
        # 멀리 갔는지를 보는 유일한 눈금이라 낮게 찍히면 사람이 조용히 틀린다.
        # (`_check_train` 의 기록값 대조가 7.485e-04 으로 잡았다.)
        #
        # **float64 로 쌓는다.**  SB3 는 `.item()` 으로 받은 **파이썬 float**(= float64)
        # 을 `np.mean` 하므로 누산이 float64 다.  여기서 float32 로 쌓으면 미니배치
        # 160 개를 더하는 동안 2 ulp 가 벌어진다 (실측 5.4e-07).  그 중 `acc[0]`
        # 은 그냥 기록이 아니라 `_tune_ent_coef` 의 입력이라, **다음** 업데이트의
        # 손실 계수(`ent_coef`)를 통해 가중치로 흘러 들어간다.  원소 9 개짜리라
        # float64 로 올리는 비용은 없다.
        self.acc.zero_()
        self.last_loss.zero_()
        self.ep_kl.zero_()
        self.stopped.fill_(False)
        self.nan.fill_(False)
        self.skip.zero_()
        self.stat = None if self.aux is None else self.aux.stat_t
        self.done = False
        # 프레임 마스크용 누적합.  `_GpuBuffer.get()` 은 에폭마다 다시 셌지만 값은
        # 롤아웃 안에서 안 변하므로 한 번이면 된다.
        torch.cumsum(buf.starts_ext, dim=0, out=buf._cum)
        self.opts = ([pol.optimizer] + ([] if self.aux is None else [self.aux.opt])
                     + ([pol._side.opt] if getattr(pol, "_side", None) is not None else []))
        self.fused = all(o.defaults.get("fused") for o in self.opts)
        if self.fused:
            for o in self.opts:
                o.found_inf = self.skip
        # 그래프는 fused(= `found_inf` 로 멈춤을 디바이스에서 거는 길)일 때만 뜬다.
        self.use_graph = bool(graph and self.fused and dev.type == "cuda")
        if self.use_graph:
            for o in self.opts:
                if id(o) in self.lr_t:
                    # 이번 업데이트의 lr 을 그래프가 읽는 텐서에 싣는다.  SB3
                    # `_update_learning_rate` 가 방금 `param_groups` 에 적은 값이다.
                    self.lr_t[id(o)].fill_(o.param_groups[0]["lr"])
            self.sig = self._sig()

    def _sig(self) -> tuple:
        """그래프가 박아 둔 주소 목록.  하나라도 바뀌었으면 그래프를 다시 뜬다.

        `Optimizer.load_state_dict`(재개·`--selftest` 의 되돌리기)는 모멘텀 텐서를
        **새 객체로 갈아 끼운다** -- 그 뒤에 옛 그래프를 돌리면 떨어져 나간 메모리를
        갱신하고 실제 상태는 멈춘다.  정책 가중치는 `load_state_dict` 가 제자리로
        베끼므로(착취자 리셋) 주소가 안 바뀐다.  훑는 텐서는 정책 하나에 60 개 남짓,
        업데이트마다 한 번이라 비용이 없다.
        """
        buf = self.buf
        ts = list(self.pol.parameters())
        if self.aux is not None:
            ts += list(self.aux.parameters()) + [self.aux.stat_t]
        for o in self.opts:
            for p in o.param_groups[0]["params"]:
                st = o.state.get(p) or {}
                ts += [st[k] for k in sorted(st) if torch.is_tensor(st[k])]
        ts += [buf.frames, buf._cum, buf.actions, buf.log_probs, buf.advantages,
               buf._returns, buf.aux_target, buf.aux_mask]
        if self.ab is not None:
            ts += [self.ab.buf]
        return (tuple(id(o) for o in self.opts)
                + tuple(0 if t is None else t.data_ptr() for t in ts))

    def end(self) -> None:
        """`found_inf` 를 떼어 낸다 -- 남겨 두면 SB3 `train()` 이 같은 옵티마이저를
        쓸 때(`--selftest`) 지난 업데이트의 멈춤 표시를 읽는다."""
        for o in self.opts:
            if hasattr(o, "found_inf"):
                del o.found_inf

    def new_epoch(self) -> None:
        # **6·8 번만 에폭마다 0 으로 지운다** -- `train/approx_kl` 은 마지막 에폭의
        # 평균이다 (SB3 `approx_kl_divs = []` 가 에폭 루프 안에 있다).
        #
        # 🔴 `self.acc[6] = 0.0` 이 아니라 **슬라이스 `zero_()`** 다 (2026-09-23).
        # 쿠다 텐서에 파이썬 스칼라를 대입하면 그 값을 담은 CPU 텐서를 만들어
        # H2D 로 부치는데, 그 복사가 **호스트 동기화**다.  에폭마다 둘 x 정책
        # 다섯 x 에폭 열 = 이터당 100 회였다 (`set_sync_debug_mode` 로 셌다).
        # `acc[6:9:2]` 는 6·8 번 두 칸이고, `zero_()` 는 커널 하나다 -- 같은 값.
        self.acc[6:9:2].zero_()
        self.ep_kl.zero_()
        self.perm = torch.randperm(self.n, device=self.buf.advantages.device)

    def minibatch(self, s: int, kl_check: str) -> None:
        """미니배치 하나 -- 그래프가 있으면 재생, 없으면 `_step` 을 그대로."""
        i = self.perm[s:s + self.bs]
        if not self.use_graph:
            self._step(i, kl_check)
            return
        g, idx = self._graph(i, kl_check)
        idx.copy_(i)
        g.replay()

    def _graph(self, i, kl_check: str):
        """이 미니배치 크기·모드의 CUDA 그래프.  없으면 **지금** 뜬다.

        기본 설정에서 정책 하나에 둘이다 (꽉 찬 65,536 과 짧은 꼬리).  뜨는 절차는
        `torch.cuda.graph` 문서의 "전체 망 캡처" 그대로다 -- 옆 스트림에서 한 번
        예열하고, 순전파·역전파·clip·옵티마이저 스텝을 통째로 뜬다.  아래 셋만
        이 코드에 맞춰 손봤다.

        * **예열은 흔적을 안 남긴다.**  `stopped` 를 잠시 참으로 두고 돌린다 --
          기록 누산은 0 을 더하고 옵티마이저는 `found_inf` = 1 로 갱신을 건너뛴다
          (`step` 도 되돌아간다).  남는 것은 Adam 의 **지연 초기화**(모멘텀 0,
          step 0)뿐인데, 그것은 캡처 **전에** 일어나야 한다: 캡처 안에서 만들면
          재생할 때마다 모멘텀을 0 으로 다시 지운다.  첫 실제 갱신 때 0 에서
          시작하는 것과 값이 같다.
        * **lr 은 텐서로 뜬다.**  파이썬 float 으로 뜨면 캡처 당시 값이 커널
          인자로 박힌다.  캡처하는 동안만 `param_groups` 의 lr 을 텐서로 바꿔
          끼우고(fused Adam 은 텐서 lr 을 디바이스에서 읽는다), 끝나면 float 으로
          되돌린다 -- 저장본과 SB3 `update_learning_rate` 는 전과 같이 float 을
          본다.  업데이트마다 `begin` 이 새 lr 을 그 텐서에 싣는다.
        * **메모리 풀은 그래프 전부가 하나를 나눠 쓴다** (`_update_pool`).  그래프
          하나가 미니배치 활성값을 통째로 잡는데, 정책 다섯 x 크기 둘을 따로
          잡으면 그만큼 곱해진다.  나눠 써도 되는 이유: 각 그래프의 임시 텐서(경사
          포함)는 **자기 재생 안에서만** 살고, 재생을 넘어 남는 값(가중치·Adam
          상태·기록 누산·멈춤 표시)은 전부 풀 **밖**에서 잡은 텐서다.

        파이썬 float 으로 박히는 나머지(`clip_range`, `vf_coef`, `max_grad_norm`,
        BC 앵커를 쓰나)와 FP8 모드(`fused_mlp.FP8` -- 어느 커널을 뜨는지 정한다)는 키에
        넣어, 바뀌면 새로 뜬다.
        """
        m = self.model
        fm = sys.modules.get("fused_mlp")
        key = (i.numel(), kl_check, self.ref is None, bool(self.w),
               float(self.clip_range), float(m.vf_coef), float(m.max_grad_norm),
               self.buf.aux_target is not None, fm.fp8_mode() if fm is not None else "off",
               FUSED_LOSS, self.ab is not None)
        if self.sig != self.gsig:
            self.graphs.clear()                      # 주소가 바뀌었다 -- 전부 다시
        hit = self.graphs.get(key)
        if hit is not None:
            return hit
        dev = self.buf.advantages.device
        idx = i.clone()
        saved = []
        for o in self.opts:
            g0 = o.param_groups[0]
            lr = self.lr_t.setdefault(id(o), torch.zeros((), device=dev,
                                                         dtype=torch.float32))
            lr.fill_(g0["lr"])
            saved.append((g0, g0["lr"], g0["capturable"]))
            g0["lr"], g0["capturable"] = lr, True
        real = self.stopped.clone()
        self.stopped.fill_(True)
        # 다른 경로(SB3 `train()`)가 남긴 **옛 autograd 그래프**를 놓는다.  붙들린
        # 그래프의 `AccumulateGrad` 노드는 그것을 만든 스트림(기본 스트림)에 묶여 있어,
        # 캡처 안의 역전파가 그 스트림을 기다리려다 `cudaErrorStreamCaptureImplicit`
        # 로 깨진다.  붙드는 곳은 둘이다 (gc 로 찾았다):
        #   aux 후크의 잠재 벡터 캐시           (`_step` 끝의 같은 줄 주석)
        #   SB3 `action_dist.distribution`      정책이 들고 있는 마지막 `Categorical`
        #                                       -- logits 에 grad_fn 이 달려 있다
        if self.aux is not None:
            self.aux.cache.clear()
        if getattr(self.pol, "action_dist", None) is not None:
            self.pol.action_dist.distribution = None
        try:
            side = _side_stream("upd", dev)
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                if self._P is not None:
                    # 컴파일·오토튠을 캡처 **밖**에서 끝낸다 (`precision_v2.warmup`).
                    self._P.warmup(self._step, idx, kl_check, n=3)
                self._step(_warm_rows(idx, self._P is None), kl_check)   # 예열 -- 흔적 없음 (위)
            torch.cuda.current_stream().wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with _no_gc(), torch.cuda.graph(g, pool=_update_pool()):
                self._step(idx, kl_check)
        finally:
            # 파이썬 쪽만 되돌린다.  캡처가 깨졌으면 CUDA 호출이 원래 오류를 덮어쓰므로
            # (`cudaErrorStreamCaptureInvalidated` 만 남는다) 텐서 복원은 성공한 뒤에.
            for g0, lr, cap in saved:
                g0["lr"], g0["capturable"] = lr, cap
        self.stopped.copy_(real)
        self.graphs[key] = (g, idx)
        # 예열이 Adam 상태를 만들었을 수 있다 -- 지금 주소가 기준이다.
        self.sig = self.gsig = self._sig()
        return g, idx

    def _step(self, i, kl_check: str) -> None:
        """미니배치 하나.  `PPO.train()` 안쪽 루프와 **같은 식, 같은 순서**다.

        CUDA 그래프에 그대로 뜬다 -- 그래서 안에 호스트로 내려오는 줄이 **하나도
        없어야** 한다 (fused 가 아닐 때의 `bool(self.stopped)` 는 그래프를 안 뜨는
        경로다).

        달라진 것은 셋뿐이고 셋 다 값을 안 바꾼다: 계수가 텐서라는 것, 조기중단
        판정이 `if float(...)` 대신 `run`/`skip` 텐서라는 것, 분포를 인자 검증 없이
        세운다는 것 (아래 🔴).
        """
        import torch.nn.functional as F

        m, pol, buf, aux = self.model, self.pol, self.buf, self.aux
        n = self.n
        fz = getattr(pol, "_fused_v2", None)
        if (fz is not None and FUSED_LOSS and self.ref is None and self.fused
                and buf.lag == 0 and not _pcont(pol)):          # 융합 손실 커널은 Categorical 전용
            return self._step_fused(i, kl_check, fz)
        obs = buf.stack_rows(i)
        actions = (buf.actions.reshape(n, -1)[i] if _pcont(pol)
                   else buf.actions.reshape(n, 1)[i].long().flatten())
        old_lp = buf.log_probs.reshape(n)[i]
        advantages = buf.advantages.reshape(n)[i]
        returns = buf._returns.reshape(n)[i]
        run = ~self.stopped

        # --- SB3 `ActorCriticPolicy.evaluate_actions` (비공유 추출기 갈래) ------
        #
        # 🔴 분포만 **`validate_args=False`** 로 직접 세운다.  SB3 의
        # `_get_action_dist_from_latent` 는 `Categorical(logits=...)` 를 기본 검증으로
        # 세우는데, 그 검증이 생성자(`logits` 에 NaN 이 있나)와 `log_prob`(행동이
        # 0..8 인가)에서 **`.all()` 을 호스트로 읽는다** -- 미니배치마다 동기화 둘이다.
        # 실측(미니배치 65,536): 그 둘 때문에 CPU 가 커널 277 개를 넣는 데 8.17 ms,
        # GPU 는 6.83 ms 만 일한다 -- `float(approx_kl)` 하나를 걷어내도 안 빨라진
        # 이유가 이것이었다.  식은 SB3 와 같다 (`action_net` -> `Categorical(logits)`).
        # 검증이 하던 일 중 뜻이 있는 것은 "logits 에 NaN" 하나라(행동은 우리가 버퍼에
        # 넣은 정수다) 그것만 디바이스에서 세어 에폭 끝 동기화 때 소리 내어 죽는다
        # (`self.nan`, `train_multi`) -- 전처럼 **그 업데이트 안에서, 저장 전에** 멈춘다.
        if fz is not None:
            # v2 융합 경로 (`gpu/fused_policy.py`): 몸통 둘 + 머리 넷(행동·가치·aux 둘)을
            # Triton 커널로.  롤아웃과 같은 커널이라 첫 미니배치 ratio 가 정확히 1 이다.
            logits, values, a_pi, a_vf = fz.outputs(obs)
            preds = (("pi", a_pi), ("vf", a_vf))
        else:
            pi_f, vf_f = pol.extract_features(obs)
            latent_pi = pol.mlp_extractor.forward_actor(pi_f)
            latent_vf = pol.mlp_extractor.forward_critic(vf_f)
            logits = pol.action_net(latent_pi)
            values = pol.value_net(latent_vf)
            if pol.mlp_extractor.value_net is pol.mlp_extractor.policy_net:
                _g = _vgrad_t(values.device)       # 공유 몸통: 값은 그대로, 기울기만 배수 (`_VG_SPEC`)
                values = values * _g + values.detach() * (1.0 - _g)
            preds = None
        _fac = N.head_factor(pol)
        if _pcont(pol):
            # 대각 가우시안 (SB3 `DiagGaussianDistribution` 과 같은 식: 칸별 log_prob · 엔트로피의 합)
            std = pol.log_std.exp().expand_as(logits)
            dist = torch.distributions.Normal(logits, std, validate_args=False)
            log_prob = dist.log_prob(actions).sum(-1)
            entropy = dist.entropy().sum(-1)
        elif _fac is not None:
            # 기수 · 속도 분리 머리 (12-01) -- log 확률 · 엔트로피 = 두 칸의 합
            log_prob, entropy = N.factor_lp_ent(logits, actions, *_fac)
        else:
            dist = Categorical(logits=logits, validate_args=False)
            log_prob = dist.log_prob(actions)
            entropy = dist.entropy()
        self.nan.logical_or_(torch.isnan(logits).any())

        # --- aux 손실을 엔트로피에 싣는다 (`attach_aux.evaluate` 와 같은 식) -----
        if aux is not None and buf.aux_target is not None:
            t, msk = buf.aux_target[i], buf.aux_mask[i]
            w = (msk.repeat_interleave(3, dim=1) if buf.aux_expand is None
                 else msk.index_select(1, buf.aux_expand))
            nrm = w.sum().clamp(min=1.0)
            # 마스크 0 자리 타깃 = 0 (`attach_aux.evaluate` 의 같은 줄 주석 -- 0 * inf 차단)
            t = torch.where(w > 0, t, torch.zeros((), device=t.device, dtype=t.dtype))
            if preds is None:
                preds = tuple((k, getattr(aux, k)(z))
                              for k, z in (("pi", latent_pi), ("vf", latent_vf)))
            cm_loss = None
            if getattr(aux, "cm", 0):
                y_pi = dict(preds)["pi"]
                cm_loss = ((y_pi[:, -1].float() - values.detach().reshape(-1).float()) ** 2).mean()
                preds = tuple((k, y[:, :-1]) for k, y in preds)       # 마지막 칸은 보조 타깃과 안 견준다
                t, w = t[:, :-1], w[:, :-1]
                nrm = w.sum().clamp(min=1.0)
            tot = sum(((y - t) ** 2 * w).sum() / nrm for _k, y in preds)
            if cm_loss is not None:
                tot = tot + (CM_COEF / max(aux.coef, 1e-12)) * cm_loss
            self.stat.add_(torch.where(run, tot.detach(), self.zero))
            entropy = entropy - self.c_t * (tot - tot.detach())
        ent_mean = entropy.mean().detach()     # 앵커가 안 섞인 진짜 엔트로피

        # --- BC 앵커 (`my_network._PPO.train` 의 `watched` 와 같은 식) ----------
        kl_bc = self.zero
        if self.ref is not None:
            logp = torch.log_softmax(dist.logits, dim=-1)
            with torch.no_grad():
                # `ref.get_distribution(obs).distribution.logits` 를 검증 없이 편 것.
                # `Categorical` 이 정규화한 logits(`z - logsumexp(z)`)까지 같게 낸다.
                ref = self.ref
                z = ref.action_net(ref.mlp_extractor.forward_actor(
                    ref.pi_features_extractor(obs.float())))
                logq = torch.log_softmax(
                    z - z.logsumexp(dim=-1, keepdim=True), dim=-1)
            kl = (logp.exp() * (logp - logq)).sum(-1)
            kl_bc = kl.mean().detach()
            if self.w:
                entropy = entropy - self.wc_t * kl

        # --- 흡수 (킥스타팅): lambda * KL(선생 || 학생), 롤아웃이 담은 선생 log 확률 (`gpu/absorb.py`) ---
        ab_term = None
        if self.ab is not None and not _pcont(pol) and _fac is None:
            ab_term = self._absorb_kl(logits, i, run, obs)

        # --- `PPO.train()` 의 손실 ------------------------------------------------
        values = values.flatten()
        if len(advantages) > 1:
            advantages = ((advantages - advantages.mean())
                          / (advantages.std() + 1e-8))
        cr = self.clip_range
        ratio = torch.exp(log_prob - old_lp)
        policy_loss_1 = advantages * ratio
        policy_loss_2 = advantages * torch.clamp(ratio, 1 - cr, 1 + cr)
        policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()
        value_loss = F.mse_loss(returns, values)
        entropy_loss = -torch.mean(entropy)
        loss = policy_loss + self.ent_t * entropy_loss + m.vf_coef * value_loss
        if ab_term is not None:
            loss = loss + self.ab_t * ab_term
        if SYM_KL > 0.0 and not _pcont(pol) and getattr(m, "_sym_ok", True):
            # 좌우 대칭 항 (T5-1) -- 분리 머리면 기수 칸만 뒤집고 속도 칸은 그대로 (`_sym_kl_torch`) -- torch 경로: 반전 관측의 logits 와 KL (목표는 원래 logits 를 반전 칸으로 옮긴 멈춘 값)
            loss = loss + SYM_KL * self._sym_kl_torch(pol, obs, logits)
        with torch.no_grad():
            log_ratio = log_prob - old_lp
            approx_kl = torch.mean((torch.exp(log_ratio) - 1) - log_ratio)
            # 아홉 칸을 한 번에 더한다.  `where(run, x, 0)` 이라 멈춘 뒤에는 0 을
            # 더한다 = 안 더한 것과 비트까지 같다.
            vals = torch.stack((ent_mean, kl_bc, policy_loss.detach(),
                                value_loss.detach(), entropy_loss.detach(),
                                ((ratio - 1).abs() > cr).float().mean(),
                                approx_kl, self.one, self.one))
            self.acc.add_(torch.where(run, vals, self.zero).double())
            self.last_loss.copy_(torch.where(run, loss.detach(), self.last_loss))
            if kl_check == "batch":
                # SB3: `if approx_kl > 1.5*target_kl: break` -- **이 미니배치의 갱신부터**
                # 건너뛴다.  기록은 위에서 이미 셌다 (SB3 도 판정 전에 센다).
                self.stopped.logical_or_(approx_kl.double() > self.thresh)
            else:
                self.ep_kl.copy_(torch.where(run, torch.maximum(self.ep_kl, approx_kl),
                                             self.ep_kl))
            self.skip.copy_(self.stopped)
        if not self.fused:
            # CPU(비 fused) 경로.  `found_inf` 가 없으므로 호스트가 본다.
            if bool(self.stopped):
                return
        pol.optimizer.zero_grad()              # aux 옵티마이저도 같이 (`attach_aux`)
        loss.backward()
        _vhead_unscale(pol)
        nn.utils.clip_grad_norm_(pol.parameters(), m.max_grad_norm)
        pol.optimizer.step()                   # aux 먼저, 그다음 정책 (`attach_aux`)
        if aux is not None:
            # `attach_aux` 의 `fa2`/`fc2` 가 잠재 벡터를 이 dict 에 걸어 둔다.  그대로
            # 두면 **이 미니배치의 autograd 그래프 전체**(저장된 활성값 포함)가 다음
            # 순전파가 덮어쓸 때까지 살아 있고, 그 그래프가 쥔 `AccumulateGrad` 노드가
            # 예전 스트림에 묶여 CUDA 그래프 캡처를 깬다 (`cudaErrorStreamCaptureImplicit`
            # -- 캡처 안의 역전파가 기본 스트림을 기다리려 한다).  이 경로는 캐시를
            # 안 읽으므로(잠재 벡터를 직접 받는다) 비운다.
            aux.cache.clear()

    def _step_fused(self, i, kl_check: str, fz) -> None:
        """`_step` 의 v2 융합 손실 경로 -- 손실 사슬을 커널 하나로 (`gpu/fused_loss.py`).

        식·기록·멈춤 판정은 `_step` 과 **같다** (위 `_step` 의 SB3 대응 주석이 그대로 적용된다).
        다른 것은 셋:
          * 미니배치 행을 버퍼에서 **직접** 읽는다 -- `stack_rows`/`[i]` gather 가 없다
            (정규화 커널이 `frames` 의 행 `i` 를 모으고, 손실 커널이 행동·어드밴티지·aux
            타깃을 `i` 로 읽는다).  v2 는 프레임을 안 쌓으므로 (`lag == 0`) 쌓인 관측 =
            `frames` 의 그 행이다.
          * 손실 쪽 autograd 그래프가 없다 -- 커널이 머리 출력에 대한 경사를 바로 내고
            `torch.autograd.backward((po, vo), (dpo, dvo))` 가 몸통 커널로 넘긴다.
          * 부동소수 합 순서가 다르다 (fp32, 블록 부분합) -- `--selftest` 가 경사 cos 와
            기록값을 `_step` 과 대조한다.
        BC 앵커(`self.ref`)가 있으면 이 길을 안 탄다 (`_step` 첫머리).
        """
        import fused_loss as FL
        m, pol, buf, aux = self.model, self.pol, self.buf, self.aux
        n = self.n
        M = i.numel()
        run = ~self.stopped
        po, vo = fz.raw(buf.frames.view(n, -1), rows=i)
        adv = buf.advantages.reshape(n)
        a = adv.index_select(0, i)
        has_aux = aux is not None and buf.aux_target is not None
        if has_aux:
            if getattr(self, "_aux_exp", None) is None:
                ex = (torch.arange(buf.aux_target.shape[1], device=i.device) // 3
                      if buf.aux_expand is None else buf.aux_expand)
                self._aux_exp = ex.to(torch.int32)
                self._aux_cnt = torch.bincount(ex.long(), minlength=buf.aux_mask.shape[1]).to(
                    buf.aux_mask.dtype)
            nrm = (buf.aux_mask.index_select(0, i) @ self._aux_cnt).sum().clamp(min=1.0)
        else:
            nrm = self.one
        norm_adv = M > 1
        scal = torch.stack((a.mean() if norm_adv else self.zero,
                            a.std() if norm_adv else self.zero,
                            nrm.to(torch.float32), self.ent_t, self.c_t))
        cr = self.clip_range
        dpo, dvo, part = FL.ppo_loss(
            po.detach(), vo.detach(), i, buf.actions.reshape(n), buf.log_probs.reshape(n), adv,
            buf._returns.reshape(n), buf.aux_target if has_aux else None, buf.aux_mask,
            self._aux_exp if has_aux else None, scal, cr, m.vf_coef, fz.n_act, norm_adv)
        inv = 1.0 / M
        ab_term = None
        sym_out = None
        if SYM_KL > 0.0 and not _pcont(pol) and getattr(m, "_sym_ok", True):
            sym_out = self._sym_kl(po, i, fz, inv_m=1.0 / M)
        if self.ab is not None:
            # 손실 커널이 낸 logits 기울기에 흡수 항의 기울기를 더한다: d/dz [lambda * mean KL(p_T || softmax z)]
            # = lambda / M * (softmax z - p_T).  RL 손실 · 엔트로피 · 가치 기울기는 그대로다.
            A = fz.n_act
            z = po[:, :A].detach()
            lq = torch.log_softmax(z.float(), -1)
            tl = self.ab.buf.view(n, A).index_select(0, i).float()
            pt = tl.exp()
            kl = (pt * (tl - lq)).sum(-1)
            g = (lq.exp() - pt) * (self.ab_t * inv)
            with torch.no_grad():
                d0 = dpo[:, :A]
                ga, gp = g.norm(), d0.norm()
                agree = (z.argmax(-1) == tl.argmax(-1)).float().mean()
                self.ab_acc.add_(torch.where(run, torch.stack((kl.mean(), agree, self.one, ga, gp)),
                                             self.zero).double())
            d0.add_(g)
            ab_term = kl.mean()
        ent_mean = part[0] * inv
        self.nan.logical_or_(part[7] > 0)
        if has_aux:
            self.stat.add_(torch.where(run, (part[5] + part[6]) / nrm, self.zero))
        policy_loss = part[1] * inv
        value_loss = part[2] * inv
        entropy_loss = -ent_mean
        loss = policy_loss + self.ent_t * entropy_loss + m.vf_coef * value_loss
        if ab_term is not None:
            loss = loss + self.ab_t * ab_term
        with torch.no_grad():
            approx_kl = part[4] * inv
            vals = torch.stack((ent_mean, self.zero, policy_loss, value_loss, entropy_loss,
                                part[3] * inv, approx_kl, self.one, self.one))
            self.acc.add_(torch.where(run, vals, self.zero).double())
            self.last_loss.copy_(torch.where(run, loss, self.last_loss))
            if kl_check == "batch":
                self.stopped.logical_or_(approx_kl.double() > self.thresh)
            else:
                self.ep_kl.copy_(torch.where(run, torch.maximum(self.ep_kl, approx_kl),
                                             self.ep_kl))
            self.skip.copy_(self.stopped)
        if getattr(pol.mlp_extractor, "value_net", None) is getattr(pol.mlp_extractor, "policy_net", 0):
            dvo = dvo * _vgrad_t(dvo.device)     # 공유 몸통: 가치 기울기를 줄여 몸통으로 (`_VG_SPEC`)
        outs, grads = [po, vo], [dpo, dvo]
        if sym_out is not None:                # 좌우 대칭 항 -- 반전 관측의 정책 출력과 그 기울기 (`_sym_kl`)
            outs.append(sym_out[0])
            grads.append(sym_out[1])
        pol.optimizer.zero_grad()              # aux 옵티마이저도 같이 (`attach_aux`)
        torch.autograd.backward(outs, grads)
        _vhead_unscale(pol)
        nn.utils.clip_grad_norm_(pol.parameters(), m.max_grad_norm)
        pol.optimizer.step()                   # aux 먼저, 그다음 정책 (`attach_aux`)
        if aux is not None:
            aux.cache.clear()

    def _sym_kl_torch(self, pol, obs, logits):
        """`_sym_kl` 의 torch 경로 (`_step`, 융합 커널 없는 몸통 -- 판 12).  미니배치 평균 KL (기울기는 반전 쪽으로)."""
        if getattr(self, "_sym_sign", None) is None:
            import my_symmetry as SYM
            import my_actions as ACT
            ver = int(N.base_version(int(getattr(self.model, "obs_version", 9))))
            self._sym_sign = torch.as_tensor(SYM.obs_sign(ver), device=obs.device)
            g = ACT.parse(os.environ.get("AIRCOMBAT_ACTION_GRID", "q27"))
            nh, nv = (len(g[0]), len(g[1])) if g is not None else (3, 3)
            self._sym_perm = torch.as_tensor(SYM.action_perm(nh, nv), device=obs.device)
            self.sym_last = torch.zeros((), device=obs.device)
        xm = (obs.float() * self._sym_sign[:obs.shape[1]]).to(obs.dtype)
        zm = pol.action_net(pol.mlp_extractor.forward_actor(pol.extract_features(xm)[0]))
        fac = N.head_factor(pol)
        if fac is not None:
            # 분리 머리 -- 기수 칸은 좌우로 뒤집고 (기수 격자가 0 을 가운데로 대칭) 속도 칸은 그대로, KL 은 두 칸의 합
            nh, nv = fac
            ph = torch.arange(nh - 1, -1, -1, device=logits.device)
            with torch.no_grad():
                th = torch.softmax(logits[:, :nh].float(), -1).index_select(1, ph)
                tv = torch.softmax(logits[:, nh:nh + nv].float(), -1)
            qh = torch.log_softmax(zm[:, :nh].float(), -1)
            qv = torch.log_softmax(zm[:, nh:nh + nv].float(), -1)
            kl = ((th * (torch.log(th.clamp_min(1e-12)) - qh)).sum(-1)
                  + (tv * (torch.log(tv.clamp_min(1e-12)) - qv)).sum(-1)).mean()
            self.sym_last.copy_(kl.detach())
            return kl
        with torch.no_grad():
            pt = torch.softmax(logits.float(), -1).index_select(1, self._sym_perm)
        lq = torch.log_softmax(zm.float(), -1)
        kl = (pt * (torch.log(pt.clamp_min(1e-12)) - lq)).sum(-1).mean()
        self.sym_last.copy_(kl.detach())
        return kl

    def _sym_kl(self, po, i, fz, inv_m: float):
        """좌우 대칭 항 (`SYM_KL`): 미니배치 행 `i` 를 좌우 반전해 정책을 한 번 더 돌린다 -> (반전 출력, 그 기울기).
        기울기 = SYM_KL / M x (softmax z_반전 - P softmax z_원래), 원래 쪽은 멈춘 값.  KL 평균은 `sym_last` 에 남긴다."""
        if getattr(self, "_sym_sign", None) is None:
            import my_symmetry as SYM
            import my_actions as ACT
            ver = int(N.base_version(int(getattr(self.model, "obs_version", 9))))
            self._sym_sign = torch.as_tensor(SYM.obs_sign(ver), device=po.device)
            g = ACT.parse(os.environ.get("AIRCOMBAT_ACTION_GRID", "q27"))
            nh, nv = (len(g[0]), len(g[1])) if g is not None else (3, 3)
            self._sym_perm = torch.as_tensor(SYM.action_perm(nh, nv), device=po.device)
            self.sym_last = torch.zeros((), device=po.device)
        A = fz.n_act
        fr = self.buf.frames.view(self.n, -1)
        xm = (fr.index_select(0, i).float() * self._sym_sign[:fr.shape[1]].to(torch.float32)).to(fr.dtype)
        pm, _vm = fz.raw(xm)
        with torch.no_grad():
            pt = torch.softmax(po[:, :A].float(), -1).index_select(1, self._sym_perm)
            lq = torch.log_softmax(pm[:, :A].float(), -1)
            kl = (pt * (torch.log(pt.clamp_min(1e-12)) - lq)).sum(-1).mean()
            self.sym_last.copy_(kl)
            g = torch.zeros_like(pm)
            g[:, :A] = ((lq.exp() - pt) * (SYM_KL * inv_m)).to(pm.dtype)
        return pm, g

    def _absorb_kl(self, logits, i, run, obs=None):
        """흡수 항 KL(선생 || 학생) 의 미니배치 평균 (경사가 흐른다) -- 비융합 경로.  기록도 쌓는다."""
        A = logits.shape[-1]
        lq = torch.log_softmax(logits.float(), -1)
        tl = self.ab.buf.view(self.n, A).index_select(0, i).float()
        klr = (tl.exp() * (tl - lq)).sum(-1)
        kl = klr.mean()
        with torch.no_grad():
            agr = (logits.argmax(-1) == tl.argmax(-1)).float()
            agree = agr.mean()
            if obs is not None and getattr(self.model.policy, "_route", 0):
                # 출발 갈래별 (나란히 · 쫓음 · 쫓김 · 정면) KL · 일치 -- 학습자 관측의 출발 칸 (`my_network.route_onehot`)
                r = N.route_onehot(obs).double()
                st = torch.stack((klr.detach(), agr, torch.ones_like(agr)), -1).double()
                self.ab_route.add_(torch.where(run, r.t() @ st, torch.zeros_like(self.ab_route)))
            nan = torch.full((), float("nan"), device=kl.device)
            self.ab_acc.add_(torch.where(run, torch.stack((kl.detach(), agree, self.one, nan, nan)),
                                         self.zero).double())
        return kl

    def stop_flag(self, kl_check: str):
        """에폭 끝에 호스트가 읽을 멈춤 표시 (텐서, 아직 안 내린다)."""
        if kl_check == "batch":
            return self.stopped
        return self.ep_kl.double() > self.thresh

    def finish(self) -> None:
        """여기서 **한 번** 내린다 -- 기록과 엔트로피 제어기."""
        m, buf, aux = self.model, self.buf, self.aux
        ev = _explained_variance(buf)
        v = self.acc.cpu().numpy()
        n = max(1.0, float(v[7]))
        m._ent_true = float(v[0]) / n
        m._kl_bc = float(v[1]) / n
        lg = m.logger
        lg.record("train/policy_gradient_loss", float(v[2]) / n)
        lg.record("train/value_loss", float(v[3]) / n)
        lg.record("train/entropy_loss", float(v[4]) / n)
        lg.record("train/clip_fraction", float(v[5]) / n)
        # approx_kl 만 분모가 다르다 -- **마지막 에폭의** 미니배치 수다.
        lg.record("train/approx_kl", float(v[6]) / max(1.0, float(v[8])))
        lg.record("train/loss", float(self.last_loss))
        lg.record("train/explained_variance", ev)
        lg.record("train/n_updates", m._n_updates, exclude="tensorboard")
        lg.record("train/clip_range", self.clip_range)
        lg.record("train/ent_coef", self.ent_coef)
        lg.record("train/entropy_true", m._ent_true)
        lg.record("train/kl_to_bc", m._kl_bc)
        lg.record("train/bc_anchor", self.w)
        ab = _ab_owner(m)
        if ab is not None and id(m) == ab.model_id:
            # 흡수 기록 (Main).  끝난 뒤에는 lambda 0, KL · 일치는 nan (선생을 안 돌린다)
            if self.ab is not None:
                a = self.ab_acc.cpu().numpy()
                k = max(1.0, float(a[2]))
                ab.last = dict(kl=float(a[0]) / k, agree=float(a[1]) / k, coef=float(self.ab_t),
                               grad=float(a[3]) / max(1e-12, float(a[4])))
                if getattr(m.policy, "_route", 0):
                    rr = self.ab_route.cpu().numpy()
                    ab.last["route"] = [(float(rr[j, 0]) / rr[j, 2], float(rr[j, 1]) / rr[j, 2]) if rr[j, 2] > 0
                                        else (float("nan"), float("nan")) for j in range(4)]
                    for j, nm in enumerate(("abeam", "chase_behind", "chase_ahead", "headon")):
                        if rr[j, 2] > 0:
                            lg.record(f"train/absorb_kl_{nm}", float(rr[j, 0]) / rr[j, 2])
                            lg.record(f"train/absorb_agree_{nm}", float(rr[j, 1]) / rr[j, 2])
            else:
                ab.last = dict(kl=float("nan"), agree=float("nan"), coef=0.0, grad=float("nan"))
            # progress.json 에 NaN 을 안 쓴다 (JSON 이 아니게 된다) -- 선생을 돌린 이터만 KL · 일치를 적는다
            lg.record("train/absorb_coef", ab.last["coef"])
            for k_, v_ in (("kl", "kl"), ("agree", "agree"), ("grad_ratio", "grad")):
                # grad_ratio: |흡수 항 기울기| / |PPO 손실 기울기| (logits 에 대한) -- lambda 가 RL 손실 대비 얼마나 큰가
                if math.isfinite(ab.last[v_]):
                    lg.record(f"train/absorb_{k_}", ab.last[v_])
        if getattr(m, "_ent_target", None) is None and v[7]:          # Main 만 (착취자는 목표가 따로)
            _fp8_watch(m, float(v[5]) / n, float(v[6]) / max(1.0, float(v[8])))
        if aux is not None:
            # `model` 에도 남긴다.  진행 줄은 `logger.dump()` **뒤**에 찍히는데
            # dump 가 `name_to_value` 를 비우므로, 거기서 읽으면 화면에 **언제나
            # 0.000** 이 찍힌다 (곡선의 `train/aux_loss` 는 멀쩡한데 화면만 0 이라
            # "aux 가 안 붙었다" 로 읽힌다 -- aux 는 BC 를 끄면서 붕괴 방지를 떠맡은
            # 항이라 그 오독이 제일 비싸다).
            m._aux_loss = float(aux.stat_t) / n
            lg.record("train/aux_loss", m._aux_loss)
            aux.stat_t.zero_()
        if v[7]:
            # 🔴 **Main 은 한 글자도 안 바뀐다** -- `_ent_target` 이 없으면 옛 줄 그대로다.
            # 착취자만 그 속성을 들고 있고, 식은 `my_network._PPO._tune_ent_coef` 와
            # 같고 목표값만 다르다 (`gpu/league.EXPLOITER_ENT_TARGET` 의 근거).
            _tgt = getattr(m, "_ent_target", None)
            _ltg = getattr(m, "_live_ent_target", None)
            if getattr(m, "_ent_fixed", False):
                pass                                # `--ent-decay` · live.json `ent_coef_fixed` -- 계수는 루프가 정한다
            elif _tgt is None and _ltg is not None:
                # live.json `ent_target` -- `my_network._tune_ent_coef` 와 같은 식, 목표만 바꾼다
                c = m.ent_coef * math.exp(N.ENT_GAIN * (_ltg - m._ent_true))
                m.ent_coef = float(min(N.ENT_COEF_MAX, max(N.ENT_COEF_MIN, c)))
            elif _tgt is None:
                m._tune_ent_coef(m._ent_true)       # 제어기는 `my_network` 것 그대로
            else:
                c = m.ent_coef * math.exp(N.ENT_GAIN * (_tgt - m._ent_true))
                m.ent_coef = float(min(N.ENT_COEF_MAX, max(N.ENT_COEF_MIN, c)))


#: v2 융합 경로의 FP8 기본 모드 (`--v2-fp8` 를 안 주면).  2026-09-23 사용자 결정 둘 -- all (학습 곡선
#: 10-5: 이터 -24 %, 곡선은 off 두 seed 폭 안) 에 이어 all+acc16 (fp16 두 단계 누산 + 블록 스케일
#: dgrad, 10-8: 경사 -10 %, 이터 -6.4 %, 곡선은 all 과 같은 자리).  되돌리기 `--v2-fp8 all` / `off`.
V2_FP8_DEFAULT = "all+acc16"

#: FP8 감시 (Main 만): clip 비율·approx_kl 의 최근 `FP8_WATCH_MA` 이터 이동 평균을 progress 에
#: 적고 (`train/clip_fraction_ma`, `train/approx_kl_ma`), 둘 중 하나가 기준(off 곡선 31 이터
#: 평균)의 `FP8_WATCH_FRAC` 아래로 `FP8_WATCH_RUN` 이터 연속이면 한 줄 경고한다.  FP8 두 벌은
#: 곡선 비교에서 clip 6~9 %, approx_kl 3~5 % 낮았다 -- 그보다 훨씬 크게 벗어나면 모드를 볼 때다.
FP8_WATCH_REF = dict(clip=0.0638, kl=0.00640)
FP8_WATCH_FRAC = 0.7
FP8_WATCH_MA = 10
FP8_WATCH_RUN = 20


def _fp8_watch(m, clip: float, kl: float) -> None:
    """`_Slot.finish` 가 Main 에서 부른다 -- 이동 평균 기록과 경고 (위 `FP8_WATCH_*`)."""
    import collections
    fm = sys.modules.get("fused_mlp")
    if fm is None or fm.fp8_mode() == "off":
        return
    w = getattr(m, "_fp8_watch", None)
    if w is None:
        w = m._fp8_watch = dict(c=collections.deque(maxlen=FP8_WATCH_MA),
                                k=collections.deque(maxlen=FP8_WATCH_MA), run=0)
    w["c"].append(clip)
    w["k"].append(kl)
    cm = sum(w["c"]) / len(w["c"])
    km = sum(w["k"]) / len(w["k"])
    m.logger.record("train/clip_fraction_ma", cm)
    m.logger.record("train/approx_kl_ma", km)
    low = (len(w["c"]) == FP8_WATCH_MA
           and (cm < FP8_WATCH_FRAC * FP8_WATCH_REF["clip"]
                or km < FP8_WATCH_FRAC * FP8_WATCH_REF["kl"]))
    w["run"] = w["run"] + 1 if low else 0
    if w["run"] and w["run"] % FP8_WATCH_RUN == 0:
        print(f"\n🔴 FP8 감시 ({fm.fp8_mode()}): 최근 {FP8_WATCH_MA} 이터 평균 clip 비율 {cm:.4f} "
              f"(기준 {FP8_WATCH_REF['clip']:.4f}), approx_kl {km:.5f} (기준 {FP8_WATCH_REF['kl']:.5f}) "
              f"-- 기준의 {FP8_WATCH_FRAC:.0%} 아래가 {w['run']} 이터째.  `--v2-fp8 dgrad+wgrad` / "
              f"`off` 로 이어받기를 검토하라", flush=True)


#: v2 융합 경로의 손실 사슬을 커널 하나로 (`_Slot._step_fused`, `gpu/fused_loss.py`).
#: 끄기 `AIRCOMBAT_FUSED_LOSS=0` (그러면 `_step` 의 torch 손실 그대로).
FUSED_LOSS = os.environ.get("AIRCOMBAT_FUSED_LOSS", "1") != "0"

#: 업데이트 한 스텝을 CUDA 그래프로 뜨나 (`_Slot._graph`).  `--no-update-graph` 가 끈다.
UPDATE_GRAPH = True
#: 정책마다 `_Slot` 하나를 **이어서** 쓴다 -- 그래프와 고정 버퍼가 거기 산다.
#: 모델 객체에 속성으로 달지 않는 이유: `model.save()` 가 인스턴스 `__dict__` 를
#: 통째로 pickle 하므로(`_ent_target` 이 zip 에 들어가는 길이 그것이다) CUDA
#: 그래프가 체크포인트로 새어 들어간다.  키는 약한 참조지만 `_Slot` 이 정책을,
#: 정책이 (`attach_aux` 의 후크 클로저를 거쳐) 모델을 쥐고 있어 실제로는 **모델과
#: 프로세스 끝까지 같이 산다** -- 학습에서는 모델이 원래 그렇게 살고, `--selftest`
#: 는 모델 열 개 남짓이라 문제없다.  키를 약한 참조로 둔 것은 `id()` 재사용으로
#: 다른 모델이 남의 그래프를 집어 가는 일만 막으려는 것이다.
_SLOTS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_POOL = None


#: 갱신 그래프의 예열을 **작은 조각**으로 (`_warm_rows`).  끄기 `AIRCOMBAT_WARM_SMALL=0`.
WARM_SMALL = os.environ.get("AIRCOMBAT_WARM_SMALL", "1") != "0"
#: 작은 예열 조각의 행 수 (+ M mod 16 -- 아래)
WARM_ROWS = 2048


def _warm_rows(idx, small: bool):
    """그래프 캡처 전 예열에 쓸 미니배치 행.

    예열은 흔적을 안 남기고(`stopped`) 할 일이 둘뿐이다 -- Adam 지연 초기화, 커널 컴파일을 캡처
    **밖**에서 끝내기.  둘 다 행 수와 무관하다.  그런데 전 미니배치(65,536)로 예열하면 그 활성값이
    **일반 풀**에 잡히는 동안 갱신 그래프 풀은 앞 그래프 몫을 이미 들고 있어, 첫 이터에 예약이
    활성값 두 벌로 뛴다 (v3 에서 한 벌 2.3 GB -- 전 크기가 16 GB 를 넘어 GPU 가 리셋됐다,
    `docs/학습_루프_속도.md` 12 절).  그래서 앞 `WARM_ROWS` 행만 쓴다.  행 수를 `M mod 16` 까지
    맞춘다 -- Triton 은 정수 인자를 16 의 배수인지로 특수화하므로 같은 컴파일 판이 잡힌다.
    `small` 이 거짓(precision_v2 의 torch.compile 경로 -- 모양을 박는다)이면 전 행 그대로.
    """
    m = idx.numel()
    if not (WARM_SMALL and small) or m <= WARM_ROWS + 16:
        return idx
    return idx[:WARM_ROWS + m % 16]


def _update_pool():
    """업데이트 그래프 전부가 나눠 쓰는 메모리 풀 (`_Slot._graph` 의 세 번째 점).

    `torch.cuda.graph_pool_handle()` 이 아니라 **`MemPool` 객체**를 든다.  핸들은
    풀을 붙들지 않아서, 그 풀을 쓰던 그래프가 전부 사라지면(재개 뒤 재캡처,
    `--selftest` 의 되돌리기) 풀이 풀려 버리고 다음 캡처가 caching allocator 의
    `use_count > 0` 내부 단언으로 죽었다.  `MemPool` 은 살아 있는 동안 풀을 쥔다.
    """
    global _POOL
    if _POOL is None:
        _POOL = torch.cuda.MemPool()
    return _POOL.id


def _slot(model, aux) -> "_Slot":
    s = _SLOTS.get(model)
    if s is None or s.aux is not aux or s.buf is not model.rollout_buffer:
        s = _SLOTS[model] = _Slot(model, aux)
    return s


def train_multi(pairs, kl_check: str = "batch", graph: bool | None = None) -> None:
    """정책 여럿의 PPO 업데이트를 **한 루프**에서.  `pairs` 는 `[(model, aux), ...]`.

    각 정책의 결과는 `train_step(model, aux)` 를 따로 부른 것과 같다 (난수 순서만
    다르다 -- 위 "착취자 넷을 한 루프로").  정책마다 롤아웃 길이·미니배치·에폭
    수가 달라도 된다: 미니배치 번호 j 에서 j 번째 조각이 있는 정책만 돈다.
    """
    graph = UPDATE_GRAPH if graph is None else bool(graph)
    # `_check_finite` 가 입력에 비유한 값을 본 정책은 이번 갱신을 건너뛴다 (그 함수 주석).
    pairs = [(m, a) for m, a in pairs
             if not getattr(m.rollout_buffer, "skip_update", False)]
    if not pairs:
        return
    for m, _a in pairs:
        if _pcont(m.policy):
            N.clamp_log_std(m.policy)          # 이어받은 체크포인트도 첫 갱신 전에 범위 안으로
    slots = [_slot(m, a) for m, a in pairs]
    for s in slots:
        s.n_epochs = int(s.model.n_epochs)          # 12-02: 에폭을 이터마다 바꿀 수 있게 (쉬는 착취자 몫 -> Main, `MAIN_REST_EPOCHS`)
        s.begin(graph)
    try:
        for epoch in range(max(s.n_epochs for s in slots)):
            live = [s for s in slots if not s.done and epoch < s.n_epochs]
            if not live:
                break
            for s in live:
                s.new_epoch()
            for j in range(max(-(-s.n // s.bs) for s in live)):
                for s in live:
                    if j * s.bs < s.n:
                        s.minibatch(j * s.bs, kl_check)
            for s in live:
                s.model._n_updates += 1
            # **여기가 에폭당 유일한 동기화다** -- 정책 전부의 멈춤 표시와 NaN
            # 표시를 한 번에 내린다.
            flags = torch.stack([s.stop_flag(kl_check) for s in live]
                                + [s.nan for s in live]).tolist()
            nan = [s.model for s, bad in zip(live, flags[len(live):]) if bad]
            if nan:
                # SB3 분포 검증이 내던 것과 같은 고장이다 -- 조용히 NaN 가중치를
                # 저장하지 않도록 **이 업데이트 안에서** 죽는다.
                raise ValueError(
                    f"정책 logits 에 NaN 이 나왔다 ({len(nan)} 개 정책, 에폭 {epoch}) "
                    f"-- 가중치나 입력이 깨졌다")
            for s, hit in zip(live, flags[:len(live)]):
                if hit:
                    s.done = True
                    s.stopped.fill_(True)
    finally:
        for s in slots:
            s.end()
    for s in slots:
        s.finish()
    for m, _a in pairs:
        if _pcont(m.policy):
            N.clamp_log_std(m.policy)          # 칸별 표준편차 범위 (`my_network.LOG_STD_MIN/MAX`)


def train_step(model, aux, kl_check: str = "batch",
               graph: bool | None = None) -> None:
    """`my_network._PPO.train()` + `PPO.train()` 을 동기화 없이 다시 쓴 것.

    정책 하나짜리 `train_multi` 다 -- Main 과 착취자가 **같은 코드**를 탄다.
    """
    train_multi([(model, aux)], kl_check, graph)


def _explained_variance(buf) -> float:
    """`stable_baselines3.common.utils.explained_variance` 를 GPU 에서.

    SB3 는 버퍼의 `values`/`returns` 를 numpy 로 받아 계산한다 -- 그것만으로
    롤아웃당 T x B x 2 개를 내린다.  같은 식을 텐서로 두면 내려오는 것이
    **스칼라 하나**다.
    """
    y_pred = buf._values.flatten()
    y_true = buf._returns.flatten()
    var_y = y_true.var(unbiased=False)
    out = 1.0 - (y_true - y_pred).var(unbiased=False) / var_y
    return float(torch.where(var_y == 0, torch.full_like(out, float("nan")), out))


# =============================================================================
# 롤아웃
# =============================================================================
#
# **정책 순전파를 CUDA 그래프에 넣는 것은 재 보고 안 했다** (2026-09-17).
# `--graph full` 은 엔진+관측+보상+프레임스택까지만 뜨고 정책 순전파와 버퍼
# 쓰기는 밖에 있는데, 그것을 안으로 넣으면 얼마나 버는지부터 쟀다.
# 롤아웃 한 벌을 구간별로 (환경 16,368, 리그 on, TF32 on, CUDA 이벤트):
#
#     그래프 재생   87.3 %      <- 엔진+관측+보상+프레임스택.  이미 그래프 안이다
#     정책 순전파    5.1 %      <- 넣으려던 것
#     상대 행동      3.6 %         리그 bmm (좌석 배치가 바뀌므로 그래프 밖이어야 한다)
#     판 장부        1.6 %         `vec._accumulate`
#     부트스트랩 V   1.0 %         잘린 판의 `predict_values`
#     리그 전적      0.8 %
#     버퍼 쓰기      0.5 %      <- 같이 넣으려던 것
#
# 정책 순전파와 버퍼 쓰기를 합쳐 롤아웃의 **5.6 %** 이고, 기본 설정에서 롤아웃은
# 이터의 31 % 이므로 (실측 `time/rollout_s` 4.2 s / 이터 13.7 s)
# **전체의 1.7 %** 다.  통째로 0 으로 만들어도 그만큼이다.
# 게다가 `_GpuBuffer` 는 롤아웃마다 쓰는 자리(`pos`)가 옮겨 다녀서 캡처와
# 맞추려면 버퍼 쪽을 고정 주소로 다시 짜야 한다.  **이득 1.7 % 에 그 위험은
# 안 산다.**  다시 재 보고 싶으면 위 표를 만든 방법대로 하면 된다 --
# `collect` 를 베껴 구간마다 `torch.cuda.Event` 를 박고 스텝마다 동기화한다.


def _check_finite(bufs) -> None:
    """롤아웃이 찬 뒤 **한 번** -- `log_prob` 에 NaN 이 있으면 소리 내어 죽는다.

    SB3 `Categorical` 의 인자 검증이 하던 일(= logits 에 NaN)을 대신한다
    (파일 머리말 `set_default_validate_args`).  검증은 **정책 x 스텝마다**
    동기화 둘을 걸었는데, 여기는 `log_probs` 가 스텝 전부를 이미 담고 있어
    같은 범위를 롤아웃당 동기화 하나로 본다 (logits 가 NaN 이면 그 스텝의
    `log_prob` 도 NaN 이다).  업데이트 전이므로 죽는 자리도 전과 같다.
    """
    # 정책이 여럿이어도 **동기화는 하나다** -- 표시를 쌓아 한 번에 내린다.
    #
    # 🔴 **학습 입력의 유한성도 같이 센다** (2026-09-23).  aux 타깃의 fp16 넘침(inf)이
    # 손실을 NaN 으로 만들어 **가중치를 조용히 깬** 일이 있었다 (`vec.aux_targets_v2` 머리
    # 주석) -- 그때 이 검사는 log_prob 만 봐서 못 잡았고, 다음 롤아웃의 갱신 에폭 0 에서야
    # "logits 에 NaN" 으로 죽었다.  이제 보상·리턴·어드밴티지·aux 타깃(마스크 0 자리는
    # 0 이다)이 하나라도 비유한이면 그 정책의 **이번 갱신을 건너뛰고** 경고한다
    # (`buf.skip_update`, `train_multi` 가 읽는다).  가중치는 멀쩡하므로 다음 롤아웃부터
    # 그대로 이어 간다.  log_prob NaN 은 가중치가 이미 깨졌다는 뜻이라 전처럼 죽는다.
    lp = [torch.isnan(b.log_probs).any() for b in bufs]
    inp = []
    for b in bufs:
        f = (~torch.isfinite(b.rewards).all() | ~torch.isfinite(b._returns).all()
             | ~torch.isfinite(b.advantages).all())
        if getattr(b, "aux_target", None) is not None:
            f = f | ~torch.isfinite(b.aux_target).all()
        inp.append(f)
    flags = torch.stack(lp + inp).tolist()
    n = sum(flags[:len(bufs)])
    if n:
        raise ValueError(
            f"롤아웃의 log_prob 에 NaN 이 나왔다 ({n} 개 정책) "
            f"-- 정책 가중치나 관측이 깨졌다")
    for b, bad in zip(bufs, flags[len(bufs):]):
        b.skip_update = bool(bad)
    if any(flags[len(bufs):]):
        print(f"\n🔴 롤아웃 입력에 비유한 값 -- 정책 {sum(flags[len(bufs):])} 개의 이번 갱신을 "
              f"건너뛴다 (보상·리턴·어드밴티지·aux 타깃 중)", flush=True)


# =============================================================================
# 호스트가 병목인 덩어리를 CUDA 그래프로 -- 값은 그대로 (같은 커널을 녹화해 재생)
# =============================================================================
#
# 롤아웃 끝(마지막 V + GAE + aux 타깃)과 관측 정규화 통계 갱신은 **작은 커널 수천 개**다
# (GAE 는 T=96 스텝 x 커널 9 개 x 정책 5 = 4,300 여 개, aux 타깃 3,300 여 개, 정규화 통계
# 2,500 여 개).  GPU 일은 수십 ms 인데 파이썬이 커널을 하나씩 넣느라 벽시계로 각 100~170 ms
# 가 들었다 (Windows WDDM, 커널당 20 us 대).  모양이 롤아웃마다 같으므로 한 번 녹화해 두고
# 재생하면 호스트 일이 사라진다.  **같은 커널을 같은 순서로** 도는 것이라 값은 비트까지 같다
# (`--selftest` 의 "롤아웃 끝 그래프").
#
# 🔴 그래프는 텐서 **주소**를 굽는다.  주소가 바뀌면(가중치를 새 텐서로 갈아 끼움, 버퍼를
# 다시 잡음, FP8 스위치) 옛 주소를 읽으며 조용히 틀린다.  그래서 부를 때마다 읽는 텐서 전부의
# (주소, 모양) 서명을 보고, 다르면 **이번 호출은 eager 로** 돌고 새로 뜬다.  서명을 세는 값은
# 텐서 수백 개의 `data_ptr()` 라 호출당 0.1 ms 남짓이다.
#
# 끄기 `AIRCOMBAT_ROLLOUT_GRAPHS=0` (전부 eager -- 옛 경로 그대로).
ROLLOUT_GRAPHS = os.environ.get("AIRCOMBAT_ROLLOUT_GRAPHS", "1") != "0"


_ROLL_POOL: list = []


def _shared_pool():
    """롤아웃 그래프 셋(스텝·끝·정규화)이 나눠 쓰는 메모리 풀.

    셋은 동시에 돌지 않고, 각자의 임시 텐서는 재생이 끝나면 죽는다 -- 그래서 한 풀에서
    같은 블록을 돌려 써도 안전하다 (녹화 뒤에도 파이썬이 잡고 있는 텐서의 블록은 할당 중이라
    남이 못 가져간다).  따로 두면 풀마다 최대치를 따로 잡아 VRAM 을 그만큼 더 쓴다.

    `graph_pool_handle()` 이 아니라 **`MemPool` 객체**를 든다 (`_update_pool` 과 같은 까닭).  핸들은 풀을 붙들지
    않는다: 그 풀을 쓰는 그래프가 다 지워지면 (`_replan`) 할당기의 풀 사용 수가 0 이 되는데, 녹화 중 만들어져
    파이썬이 쥔 텐서가 풀 안에 하나라도 남아 있으면 풀이 지워지지 않고 사용 수 0 으로 남는다 -- 같은 id 로 다음
    녹화를 시작하면 `use_count > 0` 내부 단언으로 죽었다 (본학습 11-26 13:04 · 14:41, `tools/graph_pool_repro.py`).
    `empty_cache` 와는 상관없다 (부르든 안 부르든 같다).
    """
    if not _ROLL_POOL:
        _ROLL_POOL.append(torch.cuda.MemPool())
    return _ROLL_POOL[0].id


def _renew_roll_pool() -> None:
    """롤아웃 그래프를 전부 지운 직후 (`_replan`) 풀을 새로 받는다.  살아 있는 `MemPool` 의 빈 블록은
    `empty_cache` 가 돌려주지 않으므로, 옛 풀을 놓아야 옛 크기의 빈 블록이 GPU 로 돌아간다 (풀 안에 남은 텐서가
    있으면 그 블록만 그 텐서가 죽을 때까지 남는다).  새 풀은 새 id -- 사용 수 0 인 옛 풀로는 녹화하지 않는다."""
    if _ROLL_POOL:
        _ROLL_POOL[0] = torch.cuda.MemPool()


_SIDE: dict = {}


def _side_stream(tag: str, dev) -> "torch.cuda.Stream":
    """갱신 그래프 예열 · 롤아웃 스텝 그래프 갈래가 쓰는 옆 스트림 -- 이름마다 **한 개를 계속** 쓴다.

    cuBLAS 는 (핸들, 스트림) 쌍마다 작업 공간을 caching allocator 에서 받아 프로세스 끝까지 쥔다
    (`torch._C._cuda_clearCublasWorkspaces` 로만 풀린다).  예전처럼 그래프를 뜰 때마다 `torch.cuda.Stream()` 을 새로
    받으면 (좌석 재배치마다 학습자별 갱신 그래프 + 스텝 그래프 둘) torch 스트림 풀 32 개를 돌며 스트림마다 작업 공간이
    새로 잡혀 `memory_allocated` 가 재배치마다 수십 MiB 씩 올랐다 (`tools/mem_replan_probe.py`, 11-27)."""
    dev = torch.device(dev)
    key = (tag, dev.index if dev.index is not None else torch.cuda.current_device())
    s = _SIDE.get(key)
    if s is None:
        s = _SIDE[key] = torch.cuda.Stream(device=dev)
    return s


def _drop_graphs(d) -> None:
    """롤아웃 · 끝 · 정규화 그래프 사전을 비운다 -- 녹화를 **지금** 놓는다.

    `_StepGraph` · `_EndGraph` · `_NormGraph` 는 자기 `_GraphCall` 과 고리다 (`call.fn` = 자기 메서드, `call.sig` =
    자기를 잡은 클로저).  사전에서 빼기만 하면 참조 수로는 안 죽고 파이썬 순환 gc 의 3 세대 수거를 기다리는데, 힙이
    커서 그 수거가 거의 안 돈다 -- 그동안 옛 `CUDAGraph` 가 옛 롤아웃 풀 (`_renew_roll_pool` 이 놓은 `MemPool`) 을
    쥐고 있어 재배치마다 그래프 풀 하나 (롤아웃 임시 텐서 최대치) 가 그대로 쌓였다 (본학습 v10pbt 11-26 ~ 27:
    약 180 재배치 뒤 private pool 5.6 GiB 로 OOM).  그래서 고리를 직접 끊는다."""
    if not d:
        return
    for o in list(d.values()):
        c = getattr(o, "call", None)
        if c is not None:
            c.g = None
            c.fn = c.sig = None
    d.clear()


@contextlib.contextmanager
def _no_gc():
    """CUDA 그래프 녹화 동안 파이썬 순환 gc 를 멈춘다.  녹화 중에 gc 가 돌아 옛 그래프 (좌석 재배치로 버려진 라이벌 ·
    롤아웃 그래프 고리) 를 거두면 `CUDAGraph::reset` 이 녹화 중에 불려 녹화가 깨진다 (`operation not permitted when
    stream is capturing (function reset)` 뒤 `cudaErrorStreamCaptureInvalidated`, 11-26 생성 커널 시험).  거두기는
    녹화 뒤로 미뤄질 뿐이다 (`gc.collect` 를 부르지 않는다)."""
    on = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if on:
            gc.enable()


def _tensors_sig(ts) -> tuple:
    return tuple((int(t.data_ptr()), tuple(t.shape), t.dtype) for t in ts if t is not None)


class _GraphCall:
    """`fn()` 을 CUDA 그래프로 재생한다.  `sig()` 가 바뀌면 이번엔 eager 로 돌고 다시 뜬다.

    `fn` 이 읽고 쓰는 것은 전부 `sig()` 가 세는 **고정 주소** 텐서여야 한다 (호출마다 새로
    생기는 텐서를 넘기지 마라 -- 먼저 고정 버퍼에 `copy_` 하고 그것을 읽게 한다).
    `enabled` (값 또는 부를 때마다 묻는 함수) 가 거짓이면 eager 다.
    """

    def __init__(self, fn, sig, enabled=True) -> None:
        self.fn, self.sig = fn, sig
        self.enabled = enabled
        self.g = None
        self.s = None
        self.captures = 0

    def on(self) -> bool:
        en = self.enabled() if callable(self.enabled) else self.enabled
        return bool(ROLLOUT_GRAPHS and en and torch.cuda.is_available())

    def fresh(self) -> bool:
        """녹화가 있고 서명이 그대로인가 (롤아웃 첫머리에 한 번 묻는다)."""
        return self.g is not None and self.sig() == self.s

    def __call__(self, check: bool = True) -> None:
        """`check=False` 는 서명을 안 본다 -- 바로 앞에서 `fresh()` 를 본 롤아웃 안에서만."""
        if not self.on():
            self.fn()
            return
        if self.g is not None and (not check or self.sig() == self.s):
            self.g.replay()
            return
        # 첫 호출이거나 주소가 바뀌었다: 이번 결과는 eager 로 내고 (예열 · 지연 할당도 겸한다)
        # 새로 뜬다.  녹화는 커널을 **실행하지 않는다** -- 상태가 두 번 바뀌지 않는다.
        # 서명은 eager **뒤에** 잰다 (지연 할당된 텐서까지 세려고).
        self.fn()
        self.g = None
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with _no_gc(), torch.cuda.graph(g, pool=_shared_pool()):
            self.fn()
        self.g, self.s = g, self.sig()
        self.captures += 1


#: 머리가 넓은 (torch 경로) 정책의 PPO 미니배치 상한 -- 1,089 칸 logits 가 미니배치 65,536 행이면 한 장 285 MB 이고
#: 손실 · 엔트로피 · 좌우 대칭 KL 이 여러 장을 같이 들어 GPU 상한 (14.5 GB) 을 넘었다 (11-30 밤 s68 촘촘균등 전환)
WIDE_BATCH = int(os.environ.get("AIRCOMBAT_WIDE_BATCH", "32768"))


def _pcont(pol) -> bool:
    """연속 (대각 가우시안) 정책인가 -- 정책마다 (착취자 출력층이 Main 과 다를 수 있다, `gpu/exp_heads.py`)."""
    return getattr(pol, "log_std", None) is not None


def _graphable(learners) -> bool:
    """롤아웃 끝·정규화 그래프를 쓸 수 있나 -- v2 융합 정책(`fused_policy`)만 옮겼다.

    SB3 판 순전파(v1)·`precision_v2` 의 `torch.compile` 은 그래프 안에서 검증하지 않았다 --
    그 경로는 옛날처럼 eager 로 돈다.
    """
    return all((getattr(L.model.policy, "_fused_v2", None) is not None or getattr(L.model.policy, "_graph_ok", False))
               and L.model.device.type == "cuda" for L in learners)


def _learner_tensors(L, aux_targets: bool = True) -> list:
    """학습자 하나가 롤아웃·롤아웃 끝·정규화 갱신에서 읽고 쓰는 텐서 (주소 서명용).

    `aux_targets=False` 면 aux 타깃 칸을 뺀다 -- 스텝 그래프는 안 읽고, 첫 롤아웃 끝에야
    생기는 텐서라 세면 두 번째 롤아웃에서 쓸데없이 한 번 더 뜬다."""
    pol = L.model.policy
    ts = list(pol.parameters()) + list(pol.buffers())
    fz = getattr(pol, "_fused_v2", None)
    if fz is not None:
        ts += fz.prep_tensors()             # 롤아웃 가중치 변환 버퍼 (`FusedV2.prepare`)
    if L.aux is not None:
        ts += list(L.aux.parameters())
    b = L.buf
    ts += [b.rewards, b._values, b.episode_starts, b.advantages, b._returns, b.frames,
           b.starts_ext, b.actions, b.log_probs, b.states, b.acc, b.hp]
    if aux_targets:
        ts += [b.aux_target, b.aux_mask]
    return ts


class _EndGraph:
    """롤아웃 끝 -- 학습자마다 마지막 V, GAE, aux 타깃 -- 을 그래프 한 벌로 (`collect_multi`).

    GAE · aux 타깃은 이제 각각 커널 하나다 (`gpu/fused_rollout`) -- 그래프는 남은 작은 연산
    (마지막 V 의 정규화·GEMM, 형변환) 의 런치를 줄인다."""

    def __init__(self, vec, learners) -> None:
        self.vec, self.learners = vec, list(learners)
        self.done = torch.zeros(vec.n, device=vec.device, dtype=torch.bool)
        import fused_mlp as _FM
        self._fm = _FM

        def sig():
            ts = [vec.pstack, self.done]
            for L in self.learners:
                ts += _learner_tensors(L) + [getattr(L.buf, "_aux2_scale", None)]
            return (_tensors_sig(ts), tuple(sorted(self._fm.FP8.items())), self._fm.fp8_mode(),
                    tuple((L.lo, L.hi, id(getattr(L.model.policy, "_fused_v2", None)),
                           getattr(getattr(L.model.policy, "_fused_v2", None), "_prep_on", None))
                          for L in self.learners))
        self.call = _GraphCall(self._run, sig, enabled=lambda: _graphable(self.learners))

    def _run(self) -> None:
        obs = self.vec.pstack
        for L in self.learners:
            lastv = L.model.policy.predict_values(obs[L.lo:L.hi])
            L.buf.compute_returns_and_advantage(lastv, self.done[L.lo:L.hi])
            L.buf.build_aux(AUX_SCALE_M)

    @torch.no_grad()
    def __call__(self, done) -> None:
        self.done.copy_(done)
        self.call()


def _end_graph(vec, learners) -> _EndGraph:
    """`vec` 에 매단 끝 그래프 (학습자 목록이 같으면 같은 것)."""
    key = tuple(id(L) for L in learners)
    eg = getattr(vec, "_end_graphs", None)
    if eg is None:
        eg = vec._end_graphs = {}
    if key not in eg:
        eg[key] = _EndGraph(vec, learners)
    return eg[key]


class _NormGraph:
    """관측 정규화 통계 갱신 (`my_network.update_obs_norm`, 학습자마다) 을 그래프 한 벌로."""

    def __init__(self, learners) -> None:
        self.learners = list(learners)

        def sig():
            ts = []
            for L in self.learners:
                ts += _learner_tensors(L, aux_targets=False)
            return _tensors_sig(ts), tuple(L.buf.lag for L in self.learners)
        self.call = _GraphCall(self._run, sig, enabled=lambda: _graphable(self.learners))

    def _run(self) -> None:
        for L in self.learners:
            fr = L.buf.frames[L.buf.lag:]
            sums = (_FR().colstats(fr) if fr.is_cuda and _FR().OBSNORM_ON else None)
            N.update_obs_norm(L.model.policy, fr, sums=sums)

    @torch.no_grad()
    def __call__(self) -> None:
        self.call()


_NORM_GRAPHS: dict = {}


def _norm_graph(learners) -> _NormGraph:
    key = tuple(id(L) for L in learners)
    if key not in _NORM_GRAPHS:
        _NORM_GRAPHS[key] = _NormGraph(learners)
    return _NORM_GRAPHS[key]


def _boot_values(pol, term, timeout):
    """잘린 판의 부트스트랩 V `(n,)`.  시간초과 행만 쓰인다 (나머지는 `* timeout` 으로 0).

    v2 융합 정책이면 **시간초과 행에서만** 가치 몸통을 돈다 (`fused_policy.predict_values_where`)
    -- 전에는 스텝마다 전 행(65,472)에 가치 몸통 한 벌이라 롤아웃의 15 % 였다.  그 행의 값은
    전 행 판과 비트까지 같고 (`--selftest` 의 "부트스트랩 V 가린 행"), 나머지 행은 0 이라
    `rew + gamma * vt * timeout` 이 그대로다 (전에는 `V * 0` -- V 가 유한하면 같은 값).
    """
    f = getattr(pol, "predict_values_where", None)
    if f is not None:
        return f(term, timeout)
    return pol.predict_values(term).reshape(-1)


@torch.no_grad()
def collect(vec: GpuVec, model, buf: _GpuBuffer, starts: torch.Tensor):
    """`n_steps` 만큼 모은다.  이 함수 안에 CPU 로 내려가는 줄은 **없다**."""
    pol = model.policy
    pol.set_training_mode(False)
    buf.begin()
    ab = _ab_on(model)
    if ab is not None:
        ab.begin()
    obs = vec.pstack
    done = None
    for _ in range(buf.T):
        # `vec.eng.S` 는 **지금 `obs` 가 설명하는 그 상태**다 (직전 스텝의
        # auto-reset 이 이미 지나갔다).  보조 head 의 타깃이 이것을 앞뒤로 본다.
        buf.add_state(vec.eng.S)
        if buf.acc is not None:
            buf.add_extra(vec.obs.acc, vec.eng.health)
        buf.add_frame(vec.frame)
        actions, values, log_probs = pol(obs)
        if ab is not None:
            ab.record(vec.eng.S, obs, actions)
        obs2, rew, done, aux = vec.step(actions.reshape(-1))
        if aux["term_obs"] is not None:
            # `OnPolicyAlgorithm.collect_rollouts` 가 `TimeLimit.truncated` 에
            # 하는 것과 같다 -- 잘린 판만 보상에 `gamma * V(terminal)` 을 더한다.
            vt = _boot_values(pol, aux["term_obs"], aux["timeout"])
            rew = rew + buf.gamma * vt * aux["timeout"].to(rew.dtype)
        buf.add(actions, rew, starts, values, log_probs)
        starts = done.to(torch.float32)
        obs = obs2
    last_values = pol.predict_values(obs)
    buf.compute_returns_and_advantage(last_values, done)
    buf.build_aux(AUX_SCALE_M)
    _check_finite([buf])
    return starts, done


# =============================================================================
# 한 배치 안의 여러 정책 -- Main + 착취자 셋           (2026-09-18)
# =============================================================================
#
# ## 왜 프로세스를 넷으로 안 쪼갰나
#
# 롤아웃은 이미 48 좌석 x 1,364 판 = 65,472 판을 **한 번에** 굴린다.  좌석을
# 33/5/5/5 로 나누면 각 정책이 자기 몫의 경험으로만 갱신되므로 **표본 총량이
# 그대로다** -- 스텝 수도, 엔진 시간도, 그래프 한 벌도 안 늘어난다.  늘어나는
# 것은 정책 순전파 네 번(롤아웃의 4.7 % -> 약 4 배)과 PPO 갱신이 네 조각으로
# 갈리는 것뿐이다.  프로세스로 쪼개면 그 대신 **롤아웃을 네 번 따로** 돌게 되고,
# GPU 가 이미 천장의 97 % (525K / 542K steps/s) 라 넷이 각각 절반 이하가 된다.
#
# 진짜 대가는 **Main 의 표본이 이터당 6.29 M -> 4.32 M** 이 되는 것이다.  Main 이
# 시간당 31 % 덜 배운다.  그 대신 착취자가 약점을 찾는다 (AlphaStar 는 비-Main
# 에이전트에 절반쯤 썼다).
#
# ## 갈라야 하는 것은 **버퍼**다
#
# `_GpuBuffer` 는 `(T, B, ...)` 로 환경 축을 통째로 들고 있어서, 한 버퍼를
# 네 정책이 나눠 쓰면 미니배치가 좌석 경계를 넘나든다 -- 그러면 착취자의 경사가
# Main 의 경험으로 흐른다.  그래서 **정책마다 버퍼를 따로** 잡고 환경 구간만
# 잘라 넣는다.  잘라 넣는 것은 뷰(view)라 복사가 없다.
#
# 🔴 **Main 의 갱신 경로는 한 줄도 안 바뀐다.**  `_Learner` 는 `collect` 가 하던
# 일을 구간별로 반복할 뿐이고, 갱신은 그대로 `train_step(model, aux, kl_check)`
# 이다.  `--selftest` 의 `업데이트 경로 대조`(SB3 와 가중치 최대오차 0)가 그
# 함수를 직접 부르므로 계속 통과한다.


def _absorb_end(run_dir: Path, it: int, why: str, detail: str) -> None:
    """흡수를 끝낸다 -- 이터 `it` 부터 lambda 0.  이유 · 이터를 run.json 에 남겨 이어받기에서도 끝난 채로 둔다."""
    sp = ABSORB.spec
    sp.ended_it, sp.ended_why = int(it), why
    try:
        meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        meta["absorb"] = sp.as_meta()
        my_runlog.write_json(run_dir / "run.json", meta, indent=2)
    except (OSError, ValueError) as e:
        print(f"    ⚠ run.json 에 흡수 끝을 못 적었다: {e}", flush=True)
    ABSORB.ended = (why, detail)
    print(f"    흡수 끝 이유: {why} (이터 {it:,} 부터 lambda 0) -- {detail}", flush=True)


def _absorbing(L) -> bool:
    """이 학습자 (Main) 의 롤아웃에서 흡수 선생 log 확률을 담는가."""
    return _ab_on(L.model) is not None


class _Learner:
    """한 배치 안의 정책 하나.  환경 `[lo, hi)` 를 몰고 그 경험으로만 갱신된다."""

    def __init__(self, name: str, model, buf: _GpuBuffer, aux,
                 lo: int, hi: int) -> None:
        self.name = name
        self.model = model
        self.buf = buf
        self.aux = aux
        self.lo, self.hi = int(lo), int(hi)
        #: 직전 스텝의 `episode_starts`.  `collect` 의 `starts` 와 같은 것이고
        #: 정책마다 자기 구간의 것을 들고 다닌다.
        self.starts = torch.zeros(self.hi - self.lo,
                                  device=buf.advantages.device)
        #: 한 스텝 안에서 `policy()` 결과를 `vec.step` 뒤까지 들고 있는 자리.
        self._t = None
        #: 출력층이 Main 과 다른 착취자 (`gpu/exp_heads.py`) -- 고른 칸을 자기 격자로 풀어 환경에 델타로 넣는다
        #: (`_own_head_write`).  None = 프로세스 격자 (Main · 보통 착취자).  "cont" = 연속, 아니면 (칸 수, 2) 델타 표.
        self.head = None
        import exp_heads as XH
        if XH.has(name):
            if XH.is_cont(name):
                self.head = "cont"
            else:
                self.head = torch.as_tensor(XH.env_table(name), dtype=torch.float32,
                                            device=buf.advantages.device)

    @property
    def n(self) -> int:
        return self.hi - self.lo


def _own_head_write(vec, L, a, acts) -> None:
    """출력층이 다른 착취자 `L` 의 이번 행동 `a` 를 자기 격자 (또는 연속) 로 풀어 환경의 델타 덮기 자리 (`GpuVec._ovr`) 에
    쓴다.  프로세스 격자 행동 칸 (`acts`) 의 그 구간은 0 -- 환경은 덮기 표시 (`_ovr_m`) 가 켜진 행의 칸을 안 읽는다.
    그래프 안에서 돈다 (구간이 파이썬 정수, 텐서 값 분기 없음)."""
    o = vec._ovr[L.lo:L.hi]
    if isinstance(L.head, str):
        x = a.reshape(-1, 2).clamp(-1.0, 1.0)
        o[:, 0].copy_(x[:, 0] * N.CONT_SCALE[0])
        o[:, 1].copy_(x[:, 1] * N.CONT_SCALE[1])
    else:
        o.copy_(L.head.index_select(0, a.reshape(-1).long()).to(o.dtype))
    acts[L.lo:L.hi].zero_()


def _head_check(vec, lg, learners) -> None:
    """첫 롤아웃 뒤 한 번: 출력층이 다른 착취자 구간의 환경 델타가 그 격자 안인가, Main 의 그 착취자 사본 좌석 상대 델타가
    사본 격자 안인가 (마지막 스텝 값).  틀리면 소리 내어 죽는다 -- 조용히 프로세스 격자로 돌면 실험이 아니다."""
    import exp_heads as XH
    import my_actions as ACT

    def _in(d, name):
        if XH.is_cont(name):
            return True
        t = torch.as_tensor(XH.env_table(name), dtype=torch.float32, device=d.device)
        return bool(((d[:, None, :2].float() - t[None]).abs().amax(-1).amin(-1) < 1e-3).all())

    for L in learners:
        if getattr(L, "head", None) is None or L.n == 0:
            continue
        o, msk = vec._ovr[L.lo:L.hi], vec._ovr_m[L.lo:L.hi]
        u = torch.unique(o.round(decimals=2), dim=0)
        ok = bool(msk.all()) and _in(o, L.name)
        print(f"    출력층 점검 {L.name}: 덮기 {int(msk.sum())}/{L.n} 행, 델타 종류 {u.shape[0]} -- {'격자 안' if ok else '🔴 틀림'}", flush=True)
        if not ok:
            raise SystemExit(f"착취자 {L.name} 의 행동이 자기 출력층으로 안 들어갔다")
    for mid, lo, hi, sc in (getattr(lg, "_side", None) or []):
        nm = lg.members[mid].tag if 0 <= mid < len(lg.members) else str(mid)
        d = vec._foe_del_in[lo:hi]
        u = torch.unique(d[:, :2].round(decimals=2), dim=0)
        ok = sc.cont or bool(((d[:, None, :2].float() - sc.tab[None].to(d.device)).abs().amax(-1).amin(-1) < 1e-3).all())
        print(f"    출력층 점검 Main 쪽 {nm} 사본 [{lo:,}~{hi:,}]: 상대 델타 종류 {u.shape[0]} -- {'격자 안' if ok else '🔴 틀림'}", flush=True)
        if not ok:
            raise SystemExit(f"Main 쪽 {nm} 사본 좌석의 상대 행동이 사본 출력층이 아니다")


def _own_head_mask(vec, learners) -> None:
    """델타 덮기 표시 (`GpuVec._ovr_m`) 를 지금 학습자 구간대로 -- 롤아웃 앞, 그래프 밖 (제자리로만 고친다)."""
    if not getattr(vec, "_ovr_on", False):
        return
    m = vec._ovr_m
    m.zero_()
    for L in learners:
        if getattr(L, "head", None) is not None and L.hi > L.lo:
            m[L.lo:L.hi] = True


@torch.no_grad()
def collect_multi(vec: GpuVec, learners: list, actions_buf: torch.Tensor):
    """여러 정책을 **한 롤아웃**에서 모은다.  구간이 안 겹치므로 섞이지 않는다.

    `collect` 와 식이 같다 -- 다른 것은 한 스텝의 행동을 구간별로 만들어
    `actions_buf` 에 모아 한 번에 `vec.step` 에 넘기는 것뿐이다.  엔진·관측·보상은
    여전히 **한 그래프 한 벌**이다.
    """
    if vec.device.type == "cuda":
        # 관측 v9 조립 · 보상 (+ 플러그인) · 장부 · 표본을 원본 식에서 생성한 CUDA 커널로 (`gpu/kgen.py`, 첫 호출에 torch 판과 비트 대조)
        from gpu import kgen as _KG
        _KG.apply(vec)
        _KG.apply_policy(vec, learners)
    _own_head_mask(vec, learners)
    if STEP_GRAPH and _graphable(learners) and _step_graph_ok(vec, learners):
        return _collect_multi_graphed(vec, learners, actions_buf)
    for L in learners:
        L.model.policy.set_training_mode(False)
        L.buf.begin()
        if _absorbing(L):
            _ab_on(L.model).begin()
    obs = vec.pstack
    done = None
    for _ in range(learners[0].buf.T):
        S, fr = vec.eng.S, vec.frame
        for L in learners:
            L.buf.add_state(S[L.lo:L.hi])
            if L.buf.acc is not None:
                L.buf.add_extra(vec.obs.acc[L.lo:L.hi], vec.eng.health[L.lo:L.hi])
            L.buf.add_frame(fr[L.lo:L.hi])
            a, v, lp = L.model.policy(obs[L.lo:L.hi])
            if L.head is not None:
                _own_head_write(vec, L, a, actions_buf)
            else:
                actions_buf[L.lo:L.hi] = a.reshape(actions_buf[L.lo:L.hi].shape)
            if _absorbing(L):
                _ab_on(L.model).record(S, obs[L.lo:L.hi], a)
            L._t = (a, v, lp)
        obs2, rew, done, aux = vec.step(actions_buf)
        term = aux["term_obs"]
        for L in learners:
            a, v, lp = L._t
            r = rew[L.lo:L.hi]
            if term is not None:
                # 잘린 판의 부트스트랩은 **그 구간을 모는 정책의 가치망**으로
                # 낸다 -- Main 의 V 로 착취자의 보상을 부트스트랩하면 목적함수가
                # 섞인다 (착취자는 다른 보상을 받고 있다).
                to = aux["timeout"][L.lo:L.hi]
                vt = _boot_values(L.model.policy, term[L.lo:L.hi], to)
                r = r + L.buf.gamma * vt * to.to(r.dtype)
            L.buf.add(a, r, L.starts, v, lp)
            L.starts = done[L.lo:L.hi].to(torch.float32)
        obs = obs2
    # 마지막 V + GAE + aux 타깃 -- 그래프 한 벌 (`_EndGraph`; 값은 eager 와 비트까지 같다)
    _end_graph(vec, learners)(done)
    for L in learners:
        L._t = None
    _check_finite([L.buf for L in learners])
    return done


# =============================================================================
# 롤아웃 한 스텝 전체를 CUDA 그래프 한 벌로                      (2026-09-23)
# =============================================================================
#
# 엔진·관측·보상은 이미 한 그래프(`vec._graph`)였지만, 그 **밖**이 스텝마다 커널 수백 개였다:
# 학습자 5 벌 순전파와 표본, 얼린 상대 48 좌석, 판 장부(`_accumulate`)·리그 전적(`report`),
# 부트스트랩 V, 버퍼 쓰기.  파이썬이 이것을 하나씩 넣느라 스텝당 호스트 약 15 ms (환경 4,800
# 으로 줄여 호스트만 남긴 실측) 였고, GPU 가 그 사이사이 놀았다.  여기서는 그 전부 + `_body`
# 를 **한 스텝 = 그래프 한 번 재생**으로 돈다.
#
# 스텝마다 달라지는 것은 버퍼의 쓰는 자리(t)뿐이다 -- 파이썬 정수 대신 **디바이스 텐서**
# `pos` 로 두고 `index_copy_` 로 쓰며, 그래프 끝에서 `pos += 1` 한다.  판 기록 줄은 리스트에
# 붙일 수 없으므로(그래프 풀 텐서) 고리 버퍼 `vec._ring_*[pos]` 에 쓰고 롤아웃 끝에 리스트로
# 옮긴다 (`vec.flush_rings`).  난수는 기본 생성기의 philox 오프셋을 녹화 순서대로 받아 eager 와
# **같은 수**가 나온다 -- 그래서 옛 경로와 비트까지 같은 롤아웃이다 (`--selftest` 의
# "롤아웃 스텝 그래프").
#
# 녹화는 롤아웃 첫 스텝에서 한다 (그 스텝은 eager 로 돌고 = 예열, 녹화는 커널을 실행하지
# 않는다).  주소 서명이 바뀌면 (리그가 상대를 갈아 끼움, 가중치 교체, 좌석 재배치) 다음
# 롤아웃 첫 스텝에서 다시 뜬다.  끄기 `AIRCOMBAT_STEP_GRAPH=0` (옛 `collect_multi` 그대로).
STEP_GRAPH = os.environ.get("AIRCOMBAT_STEP_GRAPH", "1") != "0"
#: 얼린 상대 순전파(리그 48 좌석)를 학습자 순전파와 **다른 스트림에서 나란히** 돌린다 (그래프의
#: 두 갈래).  둘은 서로의 결과를 안 읽는다 (상대는 상대 스택, 학습자는 학습자 스택).  난수는
#: 호스트가 넣는 순서(학습자 -> 상대)대로 오프셋을 받으므로 값은 그대로다.  끄기
#: `AIRCOMBAT_STEP_OVERLAP=0`.
STEP_OVERLAP = os.environ.get("AIRCOMBAT_STEP_OVERLAP", "1") != "0"
#: 롤아웃 첫머리에 가중치 변환을 한 번만 (`fused_policy.FusedV2.prepare`).  끄기 `AIRCOMBAT_PREP_WEIGHTS=0`.
PREP_WEIGHTS = os.environ.get("AIRCOMBAT_PREP_WEIGHTS", "1") != "0"


def _step_graph_ok(vec, learners) -> bool:
    """스텝 그래프로 옮긴 모양인가.  아니면 옛 경로 (eager 스텝 루프)."""
    if vec.graph_mode != "full" or vec._graph is None:
        return False
    lags = {L.buf.lag for L in learners}
    Ts = {L.buf.T for L in learners}
    return len(lags) == 1 and len(Ts) == 1


def _league_tensors(lg) -> list:
    if lg is None:
        return []
    ts = [getattr(lg, k, None) for k in ("_seat_t", "_acc_all", "_acc_s", "_acc_n", "_acc_o", "_acc_o_raw")]
    # 얼린 상대 묶음 + 고정 정책(v2) 묶음 (`league.League.anchor_actor`, 2026-09-26) + 살아 있는 좌석 묶음 (11-29)
    _al = getattr(lg, "_actor_live", None)
    for a in (getattr(lg, "actor", None), getattr(lg, "anchor_actor", None), _al[0] if _al else None):
        if a is None:
            continue
        ts += list(a.W) + list(a.b) + [a.shift, a.scale, getattr(a, "skip", None)]
        f = getattr(a, "_fused", None)
        if f is not None and f.ready:
            # 몸통 둘째 층부터는 목록이다 (v2 하나, v3 셋 -- `fused_league.FusedActor.ws`)
            ts += [f.w0, *f.ws, f.w2, f.b0, *f.bs, f.b2, f.sh, f.sc]
            if getattr(f, "fp8", ""):
                ts += [f.w1q, f.s1] + ([f.w0q, f.s0] if f.fp8 == "all" else [])
    # 출력층이 다른 착취자 사본 (`league.SideCopy`, 11-30)
    st_ = getattr(lg, "side_tensors", None)
    if st_ is not None:
        ts += list(st_())
    # 고정 정책 v1 묶음 + v1 좌석 구간만의 관측 상태 (`league.League.graph_tensors`, 2026-09-29)
    gt = getattr(lg, "graph_tensors", None)
    if gt is not None:
        ts += list(gt())
    return ts


def _league_sig(lg) -> tuple:
    if lg is None:
        return ()
    out = (id(lg.plan), int(lg.plan.block), getattr(lg, "_anchor_env", None),
           getattr(lg, "_v1_env", None), id(getattr(lg, "v1_actor", None)),
           id(getattr(lg, "_v1", None)))
    _al = getattr(lg, "_actor_live", None)              # 11-29: 살아 있는 좌석만 쌓은 묶음 (바뀌면 다시 녹화)
    out += (id(_al[0]) if _al else None, tuple(_al[1:]) if _al else None)
    for a in (getattr(lg, "actor", None), getattr(lg, "anchor_actor", None)):
        f = getattr(a, "_fused", None) if a is not None else None
        out += (id(a), getattr(a, "k", None), id(f), getattr(f, "ready", None),
                getattr(f, "supported", None), getattr(f, "fp8", None))
    # 라이벌 구간 · 묶음 (`league` 1a'' 절).  없으면 아무것도 안 붙인다 (옛 서명 그대로).
    rv = getattr(lg, "_rival_genv", None)
    if rv:
        out += tuple((hash(k), lo, hi, id(lg.rival_actors.get(k)), id(lg.rival_obs.get(k)))
                     for k, _m, lo, hi in rv)
        out += tuple((hash(k), id(v)) for k, v in lg.rival_obs.items())
    # 출력층이 다른 착취자 사본 구간 (`league.SideCopy`)
    out += tuple(("side", m, lo, hi, id(sc)) for m, lo, hi, sc in (getattr(lg, "_side", None) or ()))
    # 룰베이스 봇 구간 · 봇 (`league` 1a''' 절) -- 봇 상태 텐서 주소가 그래프에 박힌다
    sb = getattr(lg, "script_bots", None)
    if sb:
        out += tuple(("script", m, lo, hi, id(b)) for m, (lo, hi, b) in sb.items())
    return out


class _StepGraph:
    """`collect_multi` 한 스텝 (학습자 순전파 -> 상대 -> 엔진·관측·보상 -> 장부 -> 부트스트랩 ->
    버퍼 쓰기) 을 그래프로.  `_collect_multi_graphed` 가 부른다."""

    def __init__(self, vec, learners, actions_buf) -> None:
        self.vec, self.learners, self.acts = vec, list(learners), actions_buf
        dev = vec.device
        self.T = learners[0].buf.T
        self.lag = learners[0].buf.lag
        self.pos = torch.zeros(1, device=dev, dtype=torch.int64)
        self.posl = torch.zeros(1, device=dev, dtype=torch.int64)
        self.starts = [torch.zeros(L.n, device=dev) for L in self.learners]
        self.side = _side_stream("foe", dev) if dev.type == "cuda" else None
        self.side2 = _side_stream("exp", dev) if dev.type == "cuda" else None
        # 궤적 한 줄의 폭 = `_accumulate` 의 `fr` 폭 = `REPLAY_COLS`
        from gpu.vec import REPLAY_COLS
        vec.alloc_rings(self.T, len(REPLAY_COLS))
        import fused_mlp as _FM
        import fused_policy as _FPm
        self._fm, self._fpm = _FM, _FPm

        def sig():
            ts = [vec.pstack, vec.foe_stack, vec.pterm, vec.foe_pstack, vec._act_in, vec._foe_act_in,
                  vec._foe_del_in, vec._last_done, vec._taint, vec.ep_ret, vec.ep_wez,
                  vec.ep_long, vec.ep_steps, vec.ep_first, vec.ep_min_r, vec._exp_acc,
                  getattr(vec, "_exp_alt", None), getattr(vec, "_exp_lo", None), getattr(vec, "_exp_hi", None),
                  getattr(vec, "_exp_tr", None),
                  vec.ep_min_alt, vec.ep_max_alt, vec.ep_max_tr, vec.ep_hprev,
                  vec.ep_alt_s, vec.ep_alt_n,
                  vec._rp_ctl, vec.slot_of, vec._ace_m, actions_buf, self.pos, self.posl,
                  getattr(vec, "_ovr", None), getattr(vec, "_ovr_m", None),
                  *[L.head for L in self.learners if torch.is_tensor(getattr(L, "head", None))],
                  *vec.ring_tensors(), *self.starts]
            rw = vec.rw
            ts += list(getattr(rw, "w", {}).values()) if isinstance(getattr(rw, "w", None), dict) \
                and all(torch.is_tensor(v) for v in rw.w.values()) else []
            for L in self.learners:
                ts += _learner_tensors(L, aux_targets=False)
            ts += _league_tensors(vec.league)
            if ABSORB is not None:
                ts += ABSORB.tensors()
            # 생성 커널 자리 (`gpu/kgen.apply`) 가 늘거나 줄면 다시 녹화 (옛 녹화에는 torch 판이 들어 있다)
            return (_tensors_sig(ts), id(vec._graph), _league_sig(vec.league), tuple(getattr(vec, "_kgen", {}) or ()),
                    (ABSORB.sig() if ABSORB is not None else None),
                    tuple(sorted(self._fm.FP8.items())), self._fm.fp8_mode(), self._fpm.BOOT_WHERE,
                    tuple((L.lo, L.hi, id(getattr(L.model.policy, "_fused_v2", None)),
                           getattr(getattr(L.model.policy, "_fused_v2", None), "_prep_on", None))
                          for L in self.learners))
        self.call = _GraphCall(self._step, sig, enabled=lambda: _graphable(self.learners))

    def _step(self) -> None:
        vec, pos, posl = self.vec, self.pos, self.posl
        S, fr, obs = vec.eng.S, vec.frame, vec.pstack
        ovl = STEP_OVERLAP and self.side is not None
        fused = vec.device.type == "cuda"
        if ovl:
            # 갈래 셋: Main (현재 스트림) / 착취자 넷 (side2) / 얼린 상대 (side).  셋 다 이 지점
            # (= 앞 스텝이 끝난 뒤) 에서 시작해 `_body` 앞에서 합류한다.  착취자는 행이 5,456 뿐이라
            # 혼자 돌면 타일 꼬리로 SM 이 놀고, 상대 48 좌석도 Main 과 서로 안 읽는다.
            cur = torch.cuda.current_stream()
            self.side.wait_stream(cur)
            self.side2.wait_stream(cur)
            cap = torch.cuda.is_current_stream_capturing()
        outs = []
        for i, L in enumerate(self.learners):
            with (torch.cuda.stream(self.side2) if ovl and i > 0 else contextlib.nullcontext()):
                b = L.buf
                # 행 쓰기는 커널 하나 (`fused_rollout.bufw_pre`, 복사 · 형 변환뿐 -- 비트 동일).
                # 가정과 다른 모양이면 옛 `index_copy_` 그대로.
                if not (fused and _FR().bufw_pre(
                        b, pos, posl, S[L.lo:L.hi],
                        vec.obs.acc[L.lo:L.hi] if b.acc is not None else None,
                        vec.eng.health[L.lo:L.hi] if b.acc is not None else None,
                        fr[L.lo:L.hi])):
                    if b.states is not None:
                        b.states.index_copy_(0, pos, S[L.lo:L.hi].unsqueeze(0).to(b.states.dtype))
                    if b.acc is not None:
                        b.acc.index_copy_(0, pos,
                                          vec.obs.acc[L.lo:L.hi].unsqueeze(0).to(b.acc.dtype))
                        b.hp.index_copy_(0, pos,
                                         vec.eng.health[L.lo:L.hi].unsqueeze(0).to(b.hp.dtype))
                    b.frames.index_copy_(0, posl, fr[L.lo:L.hi].unsqueeze(0).to(b.frames.dtype))
                fz = getattr(L.model.policy, "_fused_v2", None)
                direct = (fz is not None and fz._dist is not None and getattr(L.model.policy, "log_std", None) is None
                          and L.head is None)
                if direct:                      # 표본 생성 커널이 행동 칸에 바로 쓴다 (`fused_policy.dist_post` 의 `out`)
                    fz._act_out = self.acts[L.lo:L.hi]
                a, v, lp = L.model.policy(obs[L.lo:L.hi])
                if L.head is not None:
                    _own_head_write(vec, L, a, self.acts)
                elif not direct:
                    self.acts[L.lo:L.hi] = a.reshape(self.acts[L.lo:L.hi].shape)
                if _absorbing(L):
                    _ab_on(L.model).record(S, obs[L.lo:L.hi], a)
                if ovl and i > 0 and not cap:
                    # eager 로 돌 때만: 옆 스트림에서 난 텐서를 현재 스트림이 읽는다 (아래 버퍼
                    # 쓰기) -- 할당기가 그 블록을 먼저 돌려 쓰지 않게.  녹화 중에는 그래프 풀이
                    # 따로라 필요 없다.
                    for x in (a, v, lp):
                        x.record_stream(cur)
            outs.append((a, v, lp))
        if ovl:
            # 상대 순전파를 옆 스트림에.  호스트가 넣는 순서는 옛 경로와 같다 (학습자 표본 ->
            # 상대 표본) -- philox 오프셋이 같으므로 값도 같다.
            with torch.cuda.stream(self.side):
                vec._step_foe()
            cur.wait_stream(self.side)          # 합류: `_body` 가 상대 행동을 읽기 전에
            cur.wait_stream(self.side2)
        else:
            vec._step_foe()
        vec._act_in.copy_(self.acts)
        vec._acts = vec._act_in
        out = vec._body()
        _obs2, rew, done, aux = vec._step_post(out, pos=pos)
        term = aux["term_obs"]
        for L, st, (a, v, lp) in zip(self.learners, self.starts, outs):
            r = rew[L.lo:L.hi]
            if term is not None:
                to = aux["timeout"][L.lo:L.hi]
                vt = _boot_values(L.model.policy, term[L.lo:L.hi], to)
                r = r + L.buf.gamma * vt * to.to(r.dtype)
            b = L.buf
            if not (fused and not b.cont and _FR().bufw_post(b, pos, posl, st, a.reshape(-1), r.reshape(-1),
                                              v.reshape(-1), lp.reshape(-1))):
                b.starts_ext.index_copy_(0, posl, st.unsqueeze(0))
                b.actions.index_copy_(0, pos, a.reshape((1,) + tuple(b.actions.shape[1:])).to(b.actions.dtype))
                b.rewards.index_copy_(0, pos, r.reshape(1, -1).to(b.rewards.dtype))
                b.episode_starts.index_copy_(0, pos, st.unsqueeze(0))
                b._values.index_copy_(0, pos, v.reshape(1, -1).to(b._values.dtype))
                b.log_probs.index_copy_(0, pos, lp.reshape(1, -1).to(b.log_probs.dtype))
            st.copy_(done[L.lo:L.hi])
        pos.add_(1)
        posl.add_(1)


def _step_graph(vec, learners, actions_buf) -> _StepGraph:
    key = (tuple(id(L) for L in learners), id(actions_buf))
    sgs = getattr(vec, "_step_graphs", None)
    if sgs is None:
        sgs = vec._step_graphs = {}
    if key not in sgs:
        sgs[key] = _StepGraph(vec, learners, actions_buf)
    return sgs[key]


@torch.no_grad()
def _collect_multi_graphed(vec: GpuVec, learners: list, actions_buf: torch.Tensor):
    """`collect_multi` 와 같은 롤아웃 -- 스텝마다 그래프 한 번 (`_StepGraph`)."""
    sg = _step_graph(vec, learners, actions_buf)
    for L in learners:
        L.model.policy.set_training_mode(False)
        L.buf.begin()
        # 가중치 변환(패딩 · bf16 · e4m3 · 머리 잇기)은 롤아웃 동안 같다 -- 한 번만 (몸통 15 벌이
        # 스텝마다 하던 것.  값은 같다: 같은 연산을 고정 버퍼에 담아 둘 뿐이다).
        if PREP_WEIGHTS:
            if getattr(L.model.policy, "_fused_v2", None) is not None:
                L.model.policy._fused_v2.prepare()
    if getattr(vec, "_ace_graph", False):
        vec._refresh_ace()                  # 좌석 계획이 바뀌었으면 마스크를 제자리로
    sg.pos.fill_(0)
    sg.posl.fill_(sg.lag)
    for L in learners:
        if _absorbing(L):
            _ab_on(L.model).begin()
    for L, st in zip(learners, sg.starts):
        st.copy_(L.starts)
    fresh = sg.call.on() and sg.call.fresh()
    for t in range(sg.T):
        # 첫 스텝만 서명을 본다 (다르면 그 스텝이 eager + 녹화).  나머지는 바로 재생.
        sg.call(check=(t == 0 and not fresh))
    vec.flush_rings(0, sg.T)
    for L, st in zip(learners, sg.starts):
        L.buf.pos = sg.T
        L.starts = st.clone()
    done = vec._last_done.clone()
    _end_graph(vec, learners)(done)
    for L in learners:                      # 곧 갱신이 가중치를 바꾼다
        if getattr(L.model.policy, "_fused_v2", None) is not None:
            L.model.policy._fused_v2.release()
    _check_finite([L.buf for L in learners])
    return done


def _make_exploiter(main, vec, dev: str, seed: int, batch_size: int,
                    total_steps: int, name: str, ent_target: float):
    """Main 가중치를 복제한 착취자 정책 하나 (의 `ME-EIE`).

    `ME-ERE`("상성이 다른 보관 정책에서 출발")는 **안 한다** -- 상성표가 비어
    있어 "상성이 다른" 을 물을 수가 없다 (`gpu/league.py` 의 성향 절).

    엔트로피 목표만 Main 과 다르게 **인스턴스에 덮어쓴다**.
    `my_network.ENT_TARGET` 은 모듈 상수라 그것을 고치면 Main 까지 같이 움직인다.
    `_PPO._tune_ent_coef` 는 `train_step` 이 `model._tune_ent_coef(h)` 로 부르므로
    인스턴스 속성이 클래스 메서드를 그대로 가린다.
    """
    import exp_heads as XH
    ver = getattr(vec, "model_version", vec.obs_version)
    if XH.has(name):
        # 출력층이 Main 과 다른 착취자 (`gpu/exp_heads.py`) -- 몸통 · 가치망은 Main 그대로, 머리만 자기 격자로 (보간 출발)
        m = build(vec.obs_dim, XH.n_act(name), dev, seed, batch_size, total_steps, None,
                  version=ver, head=(XH.is_cont(name), XH.grid(name)))
        m.policy.load_state_dict(XH.transfer(main.policy.state_dict(), m.policy.state_dict(), name))
        m._sym_ok = False                   # 좌우 대칭 항은 프로세스 격자의 칸 짝 -- 다른 머리에는 안 건다
        ent_target = XH.ent_target(name, 1.80)
    else:
        m = build(vec.obs_dim, vec.action_n, dev, seed, batch_size, total_steps, None, version=ver)
        m.policy.load_state_dict(main.policy.state_dict())
    m.ent_coef = float(main.ent_coef)
    m._exp_name = name
    # 🔴 **함수가 아니라 숫자를 심는다.**  처음에는 `m._tune_ent_coef = <클로저>`
    # 였는데, 그 클로저가 `m` 을 가두므로 `model.save()` 가 cloudpickle 로 그것을
    # 직렬화하다가 **로거의 열린 파일 핸들**까지 따라가 죽었다
    # (`PicklingError: Cannot pickle files that are not opened for reading`).
    # 첫 체크포인트 시각까지 안 터지는 종류의 고장이다 -- 실제로 실행 끝에서 났다.
    # `train_step` 이 이 숫자를 보고 제어기를 고른다 (없으면 Main 경로 그대로).
    m._ent_target = float(ent_target)
    return m


# =============================================================================
# 기록
# =============================================================================

def _exp_heads_meta() -> dict:
    import exp_heads as XH
    out = {}
    for nm in XH.HEADS:
        if XH.is_cont(nm):
            out[nm] = dict(action_mode="continuous", action_n=2)
        else:
            g = XH.grid(nm)
            out[nm] = dict(action_mode="discrete", action_n=XH.n_act(nm), action_grid=[list(g[0]), list(g[1])])
    return out


def _meta(args, vec, model) -> dict:
    import os

    from my_observation import (MUZZLE_MS, TRACK_LOCK_S, WEZ_CONE_DEG,
                                WEZ_R_MAX_M, WEZ_R_MIN_M)
    fm = sys.modules.get("fused_mlp")
    return dict(
        v2_fp8=(fm.fp8_mode() if fm is not None else "off"),
        seed=args.seed, device=args.device,
        action_mode=("continuous" if N.CONTINUOUS else "factor" if C.ACT.FACTOR else "discrete"),
        # 행동 격자 (`my_actions`) -- 칸 수와 단계.  `--resume` 이 이 값과 프로세스의 격자를 맞춰 본다
        action_n=int(vec.action_n), action_grid=[list(C.ACT.NOMINAL_H), list(C.ACT.NOMINAL_V)],
        # 기수 · 속도 분리 머리 (12-01) 면 [기수 칸, 속도 칸]
        action_factor=([int(C.ACT.NH), int(C.ACT.NV)] if C.ACT.FACTOR else None),
        # 출력층이 다른 착취자 (`gpu/exp_heads.py`) -- 뷰어가 그 착취자 재생의 출력층 이름을 이것으로 쓴다
        exp_heads=_exp_heads_meta(),
        engine="gpu", init_from=(None if args.scratch else args.bc),
        t_max=args.t_max, spawn=vec.eng.spawn, separation_m=vec.eng.separation_m,
        # 결정 주기 [Hz].  뷰어가 "첫 에피소드까지 몇 iteration" 을 이것으로 센다 --
        # 서버에 20 이 박혀 있었는데, 엔진이 바뀌면 조용히 어긋날 값이다.
        decision_hz=round(1.0 / float(vec.dt), 6),
        pid=os.getpid(), started=round(time.time(), 3),
        wez=dict(cone_deg=WEZ_CONE_DEG, r_min=WEZ_R_MIN_M, r_max=WEZ_R_MAX_M,
                 track_lock=TRACK_LOCK_S, muzzle_ms=MUZZLE_MS),
        # 관측 판.  `--resume` 이 이 값으로 판을 되찾는다 (없으면 v1 -- 옛 실행).
        obs_version=getattr(vec, "model_version", vec.obs_version), priv_dim=vec.priv_dim,
        obs_dim=vec.dim, frame_stack=getattr(vec, "obs_stack", 1) * vec.n_stack, policy_obs_dim=vec.obs_dim,
        policy=N.describe(model, vec.dim), params=N.n_params(model),
        n_runners=vec.n, vec="gpu", opponent=args.opponent,
        # 착취자 설정.  **`rollout` 은 여전히 배치 전체**(Main + 착취자)다 --
        # 뷰어가 "첫 판까지 몇 이터" 를 그것으로 세고 그 계산은 판 길이만 본다.
        # Main 이 실제로 배우는 몫은 `main_envs` 로 따로 낸다.
        exploiters=list(_exploiter_names(args)) if args.league else [],
        exp_seats=args.exp_seats, exp_ent_target=args.exp_ent_target,
        exp_reset_it=args.exp_reset,
        # 고정 정책 v2 · v1 좌석 (`league` 1a · 1a' 절, 0 이면 없음)
        v2_fixed_seats=int(getattr(vec.league, "anchor_seats", 0) or 0),
        v1_fixed_seats=int(getattr(vec.league, "v1_seats", 0) or 0),
        # 영구 사다리 (`league` 1c 절) -- 간격 [이터] (0 이면 끔) 과 좌석
        perm_every=int(getattr(vec.league, "perm_every", 0) or 0),
        perm_seats=int(getattr(vec.league, "perm_seats", 0) or 0),
        total_steps=args.steps, n_steps=args.n_steps,
        rollout=args.n_steps * vec.n, batch_size=model.batch_size,
        n_epochs=model.n_epochs, gamma=N.GAMMA, gae_lambda=N.GAE_LAMBDA,
        learning_rate=N.LEARNING_RATE, clip_range=N.CLIP_RANGE,
        # **모델에서 읽는다.**  뷰어의 `train/approx_kl` 기준선이 이 값을 쓴다 --
        # 화면에 숫자를 박아 두면 여기를 바꿨을 때 조용히 어긋난다 (실제로 0.02 가
        # 박혀 있었고 진짜 값은 0.03 이었다).
        target_kl=model.target_kl,
        ent_coef=N.ENT_COEF, vf_coef=N.VF_COEF, max_grad_norm=N.MAX_GRAD_NORM,
        net_arch=list(N.NET_ARCHS[getattr(vec, "model_version", vec.obs_version)]), activation=N.ACTIVATION.__name__,
        residual=bool(N.RESIDUAL[getattr(vec, "model_version", vec.obs_version)]),
        ent_target=N.ENT_TARGET, ent_gain=N.ENT_GAIN,
        ent_coef_range=[N.ENT_COEF_MIN, N.ENT_COEF_MAX],
        bc_anchor=N.BC_ANCHOR, bc_anchor_hold=N.BC_ANCHOR_HOLD,
        bc_anchor_end=N.BC_ANCHOR_END,
        # 보조 예측 head -- 곡선의 `train/aux_loss` 가 무엇의 손실인지 여기서 읽는다
        aux_coef=args.aux_coef,
        **(dict(aux_scale_m=list(AUX_SCALE_M),
                aux_horizon=[[k, s] for k, s in AUX_HORIZON])
           if vec.obs_version == 1 else
           dict(aux_scale=list(AUX2_SCALE), aux_resid=[list(x) for x in AUX2_RESID],
                aux_eng=list(AUX2_ENG), aux_dmg=AUX2_DMG, obs_norm=True)))


class _Episodes:
    """`drain_episodes` 가 내린 행렬을 뷰어가 읽는 `episodes_0.jsonl` 로.

    착취자 줄기는 `push_exp` 가 **따로** 받아 `exp_<성향>/` 밑에 떨군다 --
    같은 파일에 섞으면 Main 의 집계가 다른 보상의 판을 먹는다.
    """

    _NAMES = C.OUTCOME_NAMES

    def __init__(self, run_dir, vec, opponent: str, league=None,
                 cap: int = EP_PER_ITER,
                 replay_every: int = REPLAY_EVERY_IT,
                 decision_edge: float | None = None) -> None:
        #: 궤적을 남기는 환경 번호 -- 좌석마다 하나다 (`vec.replay_env`).
        self.rp_env = list(getattr(vec, "replay_env", None) or [])
        # 궤적 줄기가 좌석 수만큼 늘었으니 폴더 상한도 같이 올린다.  안 올리면
        # 한 좌석당 남는 개수가 좌석 수만큼 줄어 (48 개면 200 -> 4 개) "좌석마다
        # 하나씩" 을 만들어 놓고 정작 볼 것이 없어진다.
        #
        # 🔴 **좌석당 몫은 10 -> 6 이다** (2026-09-19).  착취자 궤적이 따로 생기면서
        # 실행 폴더의 총 파일 수가 늘면 안 되기 때문이다 -- 근거와 계산은
        # `my_runlog.REPLAY_EXP_KEEP` 에 적어 두었다.  못 박은 것(`ace`)의 몫은
        # 안 줄인다: 좌석이 6 뿐인데 이 프로젝트에서 제일 보고 싶은 판이다.
        n_pin = sum(1 for e in self.rp_env if self._pin_env(league, vec, e))
        self.log = RunLog(run_dir, 0,
                          keep=max(REPLAY_KEEP, 6 * (len(self.rp_env) - n_pin)),
                          pin_keep=max(REPLAY_PIN_KEEP, 10 * n_pin))

        # --- 착취자 궤적  (2026-09-19) ---------------------------------------
        #
        # 🔴 **Main 과 뒤섞지 않는다.**  폴더도 파일 이름도 갈라 둔다:
        #
        #     runs/<Main>/exp_<성향>/episodes_<성향>.jsonl
        #     runs/<Main>/exp_<성향>/replays/ep_<성향>_<번호>_<결과>.json
        #
        # 폴더만이 아니라 **파일 이름에도 성향이 박힌다** -- 파일 하나만 떠 있어도
        # 어느 실행 것인지 알 수 있어야 한다 (`RunLog` 의 `worker` 자리를 성향
        # 이름으로 쓴다).  그리고 판 기록을 `runs/<Main>/episodes_*.jsonl` **옆**에
        # 두지 않는 이유가 중요하다: 뷰어가 그 glob 으로 Main 의 판 수를 세므로
        # (`viewer/server._runs`) 같은 자리에 두면 Main 의 집계가 조용히 오염된다.
        #
        # 🔴 **폴더를 `runs/` 밑에 새로 만들지는 않는다.**  `latest.txt` 와
        # `--resume latest` 가 착취자를 Main 으로 착각할 길이 생긴다 (이 저장소가
        # 그 파일로 두 번 사고를 냈다) -- Main 실행 폴더 **안**의 하위 폴더다.
        self.exp_rp = list(getattr(vec, "exp_replay_env", None) or [])
        self.exp_logs: dict[int, "RunLog"] = {}
        self.exp_trait: dict[int, str] = {}
        for nm, env in self.exp_rp:
            self.exp_trait[int(env)] = str(nm)
            self.exp_logs[int(env)] = RunLog(Path(run_dir) / f"exp_{nm}", nm,
                                             keep=REPLAY_EXP_KEEP, pin_keep=1)
        #: 착취자 줄기의 미완성 프레임.  Main 것(`self.frames`)과 같은 규약이다.
        self.exp_frames: dict[int, list] = {int(e): [] for _n, e in self.exp_rp}
        self._last_exp_replay_it = -10 ** 9
        self.cap = int(cap)
        self.replay_every = int(replay_every)
        self._last_replay_it = -10 ** 9
        self._rng = np.random.default_rng(0)
        self.opponent = opponent
        self.league = league
        #: 시간초과를 판정승/판정패/무승부로 가르는 체력차 문턱.  `None` 이면
        #: 안 가른다.
        #:
        #: 🔴 **왜 여기에도 있어야 하나** (2026-09-18).  `train()` 의 결과 집계는
        #: 리그의 `take_outcomes()` 를 쓰지만, 그 수가 0 인 롤아웃에서는 **이
        #: 클래스의 `counts` 로 되돌아간다** -- 좌석을 갈아 끼운 직후가 그렇다
        #: (`vec.mark_tainted` 가 진행 중인 판을 전부 오염 표시한다).  실측
        #: (`g8split`, 스냅샷 25 이터 · 판 13 이터): 결과가 찍힌 13 이터 중
        #: **5 이터가 이 경로**였다.  여기서 안 가르면 그 이터만 `timeout` 은
        #: 있고 가른 셋이 없는데, 뷰어는 가른 셋이 있는 실행에서 `timeout` 을
        #: 접으므로(`app.js splitOff`) **그 이터의 시간초과가 화면에서 통째로
        #: 사라진다.**  값은 `league.DECISION_EDGE` 를 그대로 받는다 (문턱이
        #: 두 곳에 따로 박히면 안 된다).  리그가 없으면 `None` 이라 옛 모양
        #: 그대로 네 칸만 나간다.
        self.decision_edge = (None if decision_edge is None
                              else float(decision_edge))
        self.dt = vec.dt
        #: 환경 번호 -> 아직 안 끝난 판의 프레임 (GPU 에서 내려온 원시 행 그대로).
        #: **32 칸 리스트로 바꾸는 것은 판이 끝날 때 한 번**만 한다 -- 줄기가
        #: 48 개가 되면서 그 변환을 스텝마다 하면 파이썬 객체가 수백 MB 로 는다.
        self.frames: dict[int, list] = {e: [] for e in self.rp_env}
        self.n = 0

    @staticmethod
    def _pin_env(league, vec, env: int) -> bool:
        """이 환경이 `ace` 좌석인가.  못 박을 궤적을 세는 데 쓴다."""
        try:
            seat = int(vec.slot_of[env])
            mid = league.plan.member[seat]
            # `mid < 0` 은 착취자가 배우는 좌석이다 (상대가 얼린 Main).
            return mid >= 0 and bool(league.members[mid].is_bot)
        except (AttributeError, IndexError, TypeError):
            return False

    def _label(self, slot: float, env: int | None = None) -> str:
        """뷰어가 `opp_key` 로 묶는 이름.

        리그를 물렸으면 좌석 번호가 아니라 **그 좌석에 앉은 구성원의 태그**를
        쓴다 -- 좌석은 사이클마다 다시 배분되므로, 좌석 번호로 묶으면 같은
        칸에 서로 다른 상대의 전적이 섞인다.
        """
        if self.league is not None:
            try:
                # 🔴 `plan.member[seat]` 를 직접 읽으면 안 된다 -- 착취자가 배우는
                # 좌석은 구성원 id 가 **-1** 이라 `members[-1]`(= 맨 뒤 구성원)의
                # 태그가 붙는다.  그 판은 Main 의 판도 아닌데 Main 의 상대 표에
                # 섞인다.  `League.seat_label` 이 그 자리를 `main<-<성향>` 으로 낸다.
                # 🔴 12-01: 라이벌 좌석은 칸 (RIVAL_SUB) 마다 상대가 다르다 -- 좌석 이름 (첫 칸) 이 아니라 그 판 환경의 칸 이름
                if env is not None and hasattr(self.league, "env_label"):
                    return str(self.league.env_label(int(env), int(slot)))
                return str(self.league.seat_label(int(slot)))
            except (AttributeError, IndexError, TypeError):
                pass
        return "ace" if self.opponent == "ace" else f"self@{int(slot)}"

    def push(self, rows, frames, step: int, it: int = 0) -> tuple[int, dict]:
        """판 기록을 붙이고 이번 롤아웃의 결과 집계를 돌려준다.

        집계(`counts`)는 **내려온 판 전부**로 내고, 디스크에 쓰는 줄만
        `self.cap` 으로 자른다 -- 상한 때문에 승률이 편향되면 안 된다.
        자를 때는 앞에서 자르지 않고 **무작위로 고른다** (앞에서 자르면
        롤아웃 앞쪽 스텝과 낮은 환경 번호에 쏠린다).

        `self.decision_edge` 가 있으면 `timeout` 을 체력차로 한 번 더 갈라
        `dwin`/`dloss`/`draw` 를 같이 낸다 (**합이 `timeout`** 이므로 판수를
        셀 때 이 셋을 더하면 안 된다 -- `OUTCOME_KEYS`).  이 표본 자체가
        `--log-envs` 개 환경에 한정된 **편향 표본**인 것은 나머지 네 칸과
        같다 (`train()` 의 "결과 비율의 출처" 주석).
        """
        cut = self._collect(frames)          # 환경 번호 -> 끝난 판의 프레임들
        c = {k: 0 for k in self._NAMES}
        if self.decision_edge is not None:
            # 🔴 **판이 하나도 안 내려온 롤아웃에서도 칸은 있어야 한다.**  없으면
            # `train()` 이 `if k in counts` 에서 건너뛰어 그 이터만 키가 빠진다.
            c.update({k: 0 for k in DECISION_KEYS})
        if rows is None or not len(rows):
            return 0, c
        col = {k: i for i, k in enumerate(EP_COLS)}
        # 🔴 흩뜨리기 워밍업에서 이어진 판 (판 시계 t 가 기록된 스텝 x DT 보다 앞서 있다 -- 앞부분을 무작위 행동으로 날았다) 은
        # 집계 · 판 기록 · 리플레이에서 뺀다 (11-26 사용자: "1 초 만에 시간초과 된 판").  그 줄기의 궤적도 같이 버린다.
        warm = np.asarray([float(r[col["t"]]) - float(r[col["steps"]]) * C.DT > 0.5 for r in rows], dtype=bool)
        if warm.any():
            for r in rows[warm]:
                got = cut.get(int(r[col["env"]]))
                if got:
                    got.pop(0)
            rows = rows[~warm]
            if not len(rows):
                return 0, c
        n_all = len(rows)
        edge = self.decision_edge            # 🔴 `e` 로 두지 마라 -- 아래 궤적
        for r in rows:                       # 루프의 `e`(환경 번호)와 겹친다
            nm = self._NAMES[int(r[col["outcome"]])]
            c[nm] += 1                       # 집계는 전부로
            # 판정승 · 판정패 = 둘 다 체력이 남은 KILL · DIED (`league.report` 와 같은 규칙, 부분집합)
            if edge is not None and nm in ("kill", "died") and                     float(r[col["own_health"]]) > 0 and float(r[col["opp_health"]]) > 0:
                c["dwin" if nm == "kill" else "dloss"] += 1
                continue
            if edge is None or nm != "timeout":
                continue
            # 리그의 `report()` 와 **같은 식·같은 문턱**이다 (좌석 0 = 나).
            # 여기 합이 곧 위에서 센 `timeout` 이라 항등식이 그대로 선다.
            # NaN 은 두 비교가 다 거짓이라 `draw` 로 간다 -- 항등식은 선다.
            d = float(r[col["own_health"]]) - float(r[col["opp_health"]])
            c["dwin" if d > edge else "dloss" if d < -edge else "draw"] += 1
        if 0 < self.cap < n_all:
            # 궤적이 붙는 판은 무조건 남긴다 -- 그 줄이 없으면 뷰어가 궤적의
            # 상대를 모른다 (파일 이름으로 판 기록 줄과 짝짓는다).
            need = {e: len(v) for e, v in cut.items()}
            keep = []
            for i in range(n_all):
                e = int(rows[i][col["env"]])
                if need.get(e):
                    need[e] -= 1
                    keep.append(i)
            rest = [i for i in range(n_all) if i not in set(keep)]
            take = max(0, self.cap - len(keep))
            if take and rest:
                keep += self._rng.choice(rest, min(take, len(rest)),
                                         replace=False).tolist()
            rows = rows[sorted(keep)]
        # 궤적 간격 제한.  **못 박은 것(`ace`)은 이 제한을 안 탄다** -- 48 좌석 중
        # 6 뿐이라 간격에 걸려 한 번 밀리면 그 상대의 궤적만 통째로 비는데,
        # 지금 이 프로젝트에서 제일 보고 싶은 것이 정확히 그 판이다.
        gated = bool(self.replay_every) and (it - self._last_replay_it) < self.replay_every
        wrote = False
        for r in rows:
            e = int(r[col["env"]])
            got = cut.get(e)
            # 🔴 11-29 (사용자: 리플레이가 판 결과와 다르다 -- 42 초 궤적 + 120 초 끝 프레임이 52 초 피격 판에 붙음):
            # 순서로만 짝지으면 판 기록 줄이 하나 빠지거나 강제로 끝난 판이 섞일 때 한 칸씩 밀린다.
            # **궤적 마지막 시각이 판 시각과 맞는 것**만 짝짓는다 (0.25 초).  맞는 것이 없으면 궤적 없이 판 기록만.
            take = None
            if got:
                t_end = float(r[col["t"]])
                for gi, tr in enumerate(got):
                    try:
                        t_tr = float(self._frame(tr[-1])[0])
                    except Exception:
                        continue
                    if abs(t_tr - t_end) <= 0.25:
                        take = got.pop(gi)
                        break
            key = self._label(r[col["slot"]], e)
            pin = key == ACE_TAG
            if take is not None and gated and not pin:
                take = None
            stride = 1
            if take is not None:
                # 프레임을 32 칸 리스트로 바꾸는 것은 **여기서 한 번**만 한다.
                stride = max(1, -(-len(take) // REPLAY_FRAMES))
                take = [self._frame(x) for x in take[::stride]]
                wrote = wrote or not pin
            name = self._NAMES[int(r[col["outcome"]])]
            self.log.episode(dict(
                step=step, steps=int(r[col["steps"]]),
                t=round(float(r[col["t"]]), 2), outcome=name,
                won=name == "kill", opponent=key,
                swapped=None, opp_rate=None,
                opp_key=key, env=e,
                own_health=round(float(r[col["own_health"]]), 4),
                opp_health=round(float(r[col["opp_health"]]), 4),
                wez_time=round(float(r[col["wez_time"]]), 2),
                first_wez=(None if r[col["first_wez"]] < 0
                           else round(float(r[col["first_wez"]]), 2)),
                longest_track=round(float(r[col["longest_track"]]), 2),
                min_range=round(float(r[col["min_range"]]), 1),
                min_alt_ft=round(float(r[col["min_alt_ft"]]), 0),
                max_turn_dps=round(float(r[col["max_turn_dps"]]), 1),
                max_alt_ft=round(float(r[col["max_alt_ft"]]), 0),
                mean_alt_ft=round(float(r[col["mean_alt_ft"]]), 0),
                reward=round(float(r[col["reward"]]), 3),
            ), take, stride=stride, pin=pin)
            self.n += 1
        if wrote:
            self._last_replay_it = it
        return n_all, c

    def _collect(self, frames, rp_env=None, store=None) -> dict:
        """롤아웃 한 벌치 궤적 프레임을 **줄기별로** 이어 붙이고 끝난 판을 뗀다.

        `frames` 는 `(T, R, C)` 와 `(T, R)` 다.  `R` 은 좌석 수 -- 전에는 0 번
        환경 하나였다.  한 줄로 펴서 읽으면 좌석 48 개의 프레임이 뒤섞인 궤적이
        하나 나오므로, 열마다 따로 쌓는다.

        `rp_env`/`store` 를 주면 그 줄기표와 그 미완성 버퍼를 쓴다 -- 착취자
        궤적(`push_exp`)이 **같은 코드로** 돌기 위한 자리다.  기본은 Main 것.
        """
        rp_env = self.rp_env if rp_env is None else rp_env
        store = self.frames if store is None else store
        cut: dict[int, list] = {}
        if not frames:
            return cut
        rp, rp_done = frames
        if rp is None or not len(rp):
            return cut
        if rp.ndim == 2:                     # 옛 모양 (T, C) -- 줄기 하나
            rp, rp_done = rp[:, None, :], np.asarray(rp_done).reshape(-1, 1)
        for ti in range(len(rp)):
            for j, e in enumerate(rp_env[:rp.shape[1]]):
                buf = store.setdefault(e, [])
                buf.append(rp[ti, j])
                if rp_done[ti, j]:
                    cut.setdefault(e, []).append(buf)
                    store[e] = []
                elif len(buf) > my_runlog.REPLAY_MAX_STEPS:
                    # 판이 안 끝나는데 프레임만 쌓이면 메모리가 는다.  판 길이
                    # 상한을 넘으면 앞을 버린다 (여기까지 오면 설정이 틀린 것이다).
                    del buf[:len(buf) - my_runlog.REPLAY_MAX_STEPS]
        return cut

    def respan_exp(self, vec) -> None:
        """착취자 궤적 환경이 옮겨 갔을 때 (좌석 몰아주기, `GpuVec.respan_exp`) -- 성향별 폴더를 새 환경 번호에 다시
        짝짓는다.  옮긴 환경의 첫 판은 중간부터 찍힌 궤적이라 그림은 버리고 판 기록 줄만 남긴다."""
        new = [(str(nm), int(e)) for nm, e in (getattr(vec, "exp_replay_env", None) or [])]
        old = [(str(nm), int(e)) for nm, e in self.exp_rp]
        if new == old:
            return
        logs = {nm: self.exp_logs.get(e) for nm, e in old}
        frames = {nm: self.exp_frames.get(e, []) for nm, e in old}
        moved = {e for (nm, e) in new if (nm, e) not in old}
        self.exp_rp = new
        self.exp_logs = {e: logs[nm] for nm, e in new if logs.get(nm) is not None}
        self.exp_trait = {e: nm for nm, e in new}
        self.exp_frames = {e: ([] if e in moved else frames.get(nm, [])) for nm, e in new}
        self._exp_partial = set(getattr(self, "_exp_partial", set())) | moved

    def push_exp(self, rows, frames, step: int, it: int = 0) -> int:
        """착취자 줄기의 판 기록·궤적을 **성향별 폴더**에 떨군다.

        🔴 **여기서 나온 수는 Main 의 어디에도 안 들어간다.**  `push` 와 달리
        결과 집계(`counts`)를 돌려주지 않는다 -- 착취자 좌석은 보상 함수가 다르고
        (`league.BlendedReward`), 그 판을 Main 의 `rollout/*` 에 섞으면 곡선이
        두 목적함수의 평균이 되어 조용히 틀린다.  착취자의 집계 곡선은 이미
        `progress_exp_<성향>.json` 이 따로 갖고 있다 (`take_exp_outcomes`).

        여기서 남기는 것은 **그림**뿐이다: 판 하나를 되돌려 볼 궤적과, 그 궤적에
        상대·결과·리턴을 붙일 판 기록 한 줄.

        상대 이름은 `League.seat_label` 이 내는 `main<-<성향>` 이다 -- 착취자의
        상대는 언제나 **얼린 Main** 이고 그 사실이 이름에 그대로 남아야 한다.
        돌려주는 것은 쓴 줄 수다 (진행 줄에 적을 일이 있으면 쓰라고).
        """
        if not self.exp_logs:
            return 0
        cut = self._collect(frames, [e for _n, e in self.exp_rp], self.exp_frames)
        if rows is None or not len(rows):
            return 0
        col = {k: i for i, k in enumerate(EP_COLS)}
        # 궤적 간격 제한.  Main 과 **따로 센다** -- 폴더가 갈려 있어 서로의 상한을
        # 잡아먹지 않고, 한쪽이 밀렸다고 다른 쪽이 같이 밀릴 이유도 없다.
        gated = (bool(self.replay_every)
                 and (it - self._last_exp_replay_it) < self.replay_every)
        wrote = False
        n = 0
        for r in rows:
            e = int(r[col["env"]])
            log = self.exp_logs.get(e)
            if log is None:
                continue                     # 줄기에 없는 환경 -- 있을 수 없다
            got = cut.get(e)
            take = got.pop(0) if got else None
            if e in getattr(self, "_exp_partial", ()):
                self._exp_partial.discard(e)     # 좌석 몰아주기로 옮긴 환경의 첫 판 -- 궤적이 중간부터다
                take = None
            if take is not None and gated:
                take = None
            stride = 1
            if take is not None:
                stride = max(1, -(-len(take) // REPLAY_FRAMES))
                take = [self._frame(x) for x in take[::stride]]
                wrote = True
            name = self._NAMES[int(r[col["outcome"]])]
            key = self._label(r[col["slot"]], e)
            log.episode(dict(
                step=step, steps=int(r[col["steps"]]),
                t=round(float(r[col["t"]]), 2), outcome=name,
                won=name == "kill", opponent=key,
                swapped=None, opp_rate=None,
                opp_key=key, env=e,
                # 🔴 어느 착취자의 판인지.  파일 이름에도 박히지만, 줄만 떼어
                # 봐도 알 수 있어야 한다.
                exploiter=self.exp_trait.get(e),
                own_health=round(float(r[col["own_health"]]), 4),
                opp_health=round(float(r[col["opp_health"]]), 4),
                wez_time=round(float(r[col["wez_time"]]), 2),
                first_wez=(None if r[col["first_wez"]] < 0
                           else round(float(r[col["first_wez"]]), 2)),
                longest_track=round(float(r[col["longest_track"]]), 2),
                min_range=round(float(r[col["min_range"]]), 1),
                # 🔴 이 리턴은 **착취자 자신의 보상**이다 (`BlendedReward`).
                # Main 의 `return` 과 같은 눈금이 아니다.
                reward=round(float(r[col["reward"]]), 3),
            ), take, stride=stride)
            n += 1
        if wrote:
            self._last_exp_replay_it = it
        return n

    def _frame(self, r) -> list:
        """GPU 28 칸(`vec.REPLAY_COLS`) -> `my_runlog.FRAME_COLS` 32 칸.

        뒤 8 칸은 조종면(에일러론·엘리베이터·러더·스로틀)이고
        `combat_plant.FullDynamics.ap_cmd` 에서 온다.  값이 없는 동역학
        (`turn_rate`)은 NaN 으로 내려오고 여기서 `None` 이 된다 -- 0 으로 채우면
        재생 화면이 "조종간을 한 번도 안 움직였다" 는 거짓을 그린다.

        칸 수는 `assert` 로 묶어 둔다 -- `FRAME_COLS` 가 늘면 뷰어가 열을 한 칸씩
        밀어 읽는데, 그 화면은 "그럴듯하게 틀린" 궤적이라 눈으로는 안 걸린다.
        """
        if N.CONTINUOUS or C.ACT.QUANT:
            # 연속 · 잘게 자른 격자 -- 인덱스 자리는 -1, 델타는 실수 그대로 (기수 r[18] · r[19], 속도 r[28] · r[29])
            a, dh, dv = -1, round(float(r[18]), 2), round(float(r[28]), 2)
            foe = [-1, round(float(r[19]), 2), round(float(r[29]), 2)]
        else:
            a, fa = int(r[18]), int(r[19])
            dh, dv = C.DELTA_HEADING_DEG[a // 3], C.DELTA_SPEED_KT[a % 3]
            foe = ([None, None, None] if fa < 0 else
                   [fa, C.DELTA_HEADING_DEG[fa // 3], C.DELTA_SPEED_KT[fa % 3]])
        # NaN 은 "이 동역학이 모르는 값" 이다.  `v != v` 로 거른다 (math 임포트 없이).
        ctl = [None if float(v) != float(v) else round(float(v), 4)
               for v in r[20:28]]
        out = ([round(float(r[0]), 2)]
               + [round(float(x), 1) for x in r[1:4]]
               + [round(float(x), 4) for x in r[4:7]]
               + [round(float(x), 1) for x in r[7:10]]
               + [round(float(x), 4) for x in r[10:13]]
               + [round(float(r[13]), 4), round(float(r[14]), 4),
                  int(r[15]), int(r[16]), round(float(r[17]), 2)]
               + [a, dh, dv] + foe + ctl)
        assert len(out) == len(FRAME_COLS), (len(out), len(FRAME_COLS))
        return out


# =============================================================================
# 본체
# =============================================================================

def _obs_version(args, run_dir: Path) -> int:
    """이 실행의 관측 판.  이어받기면 **그 실행의 `run.json`** 이 정한다 (없으면 v1 --
    `obs_version` 이 생기기 전 실행).  새 실행이면 `--obs-version`, 없으면
    `my_network.OBS_VERSION`.  이어받는 실행과 다른 판을 명시하면 죽는다 -- 가중치
    폭이 달라 어차피 못 싣는데, 거기까지 가서 죽으면 원인이 안 보인다.
    """
    if args.resume:
        try:
            meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        v = int(meta.get("obs_version") or 1)
        if args.obs_version is not None and int(args.obs_version) != v:
            raise SystemExit(f"\n{run_dir.name} 은 관측 v{v} 실행이다 -- "
                             f"--obs-version {args.obs_version} 로 이어받을 수 없다.\n")
        # 행동 격자도 실행이 정한다 (`my_actions`) -- 머리 폭이 달라 어차피 못 싣는데, 거기까지 가면 원인이 안 보인다
        g0 = [list(map(float, x)) for x in (meta.get("action_grid") or (C.ACT.LEGACY_H, C.ACT.LEGACY_V))]
        g1 = [list(map(float, x)) for x in (C.ACT.NOMINAL_H, C.ACT.NOMINAL_V)]
        if g0 != g1:
            raise SystemExit(f"\n{run_dir.name} 의 행동 격자 [{C.ACT.name(*g0)}] 와 이 프로세스의 격자 "
                             f"[{C.ACT.name()}] 가 다르다 -- AIRCOMBAT_ACTION_GRID 를 그 실행과 같게 두어라 "
                             f"(9 칸 실행을 잘게 자른 격자로 바꾸려면 my_to_quant.py).\n")
        return v
    if args.run and (run_dir / "last.zip").exists():
        raise SystemExit(f"\n{run_dir.name} 에 이미 체크포인트가 있다 -- 새 실행 이름을 "
                         f"쓰거나 --resume {run_dir.name} 로 이어받아라.\n")
    return int(args.obs_version if args.obs_version is not None else 9)   # 새 실행 기본 = 관측 판 9 (11-26)


def _v2_fixed_src(args, obs_version: int) -> Path | None:
    """고정 정책 v2 의 가중치 원본 (`league` 1a 절).  `None` 이면 앉히지 않는다.

    **관측 v3 실행만** 앉힌다 -- v3 관측의 앞 343 칸이 v2 관측이다.  v2 실행(`v2obs`)은
    자기 조상과 붙이는 것이 사용자 결정 밖이라, v1 은 관측이 달라 안 한다.  경로는 원본이
    이미 구성원으로 들어온 실행에서는 **읽지도 않는다** (실행 폴더의 사본이 원본이다).
    """
    s = getattr(args, "v2_fixed", None)
    if s is not None and str(s).lower() == "off":
        return None
    # 관측 모듈로 가른다.
    if N.obs_module(obs_version) is not N.obs_module(3):
        if s is not None:
            print(f"    고정 상대 v2 -- 관측 v{obs_version} 실행이라 앉히지 않는다 "
                  f"(관측 v3 계열 전용)", flush=True)
        return None
    import league as _league
    return Path(s) if s is not None else _league.V2_SRC


def _v1_fixed_src(args, obs_version: int) -> Path | None:
    """고정 정책 v1 의 가중치 원본 (`league` 1a' 절, 2026-09-29).  `None` 이면 앉히지 않는다.

    v1 관측은 리그가 좌석 구간만 따로 만들므로 실행의 관측 판에 안 묶인다 -- 그래도 기본은 v2 와
    같이 **관측 v3 이상 실행만** 켠다 (v1 · v2 실행에서 v1 은 자기 조상이라 사용자 결정 밖).
    원본이 이미 구성원으로 들어온 실행에서는 경로를 **읽지도 않는다** (실행 폴더의 사본이 원본).
    """
    s = getattr(args, "v1_fixed", None)
    if s is not None and str(s).lower() == "off":
        return None
    if N.obs_module(obs_version) is not N.obs_module(3):
        if s is not None:
            print(f"    고정 상대 v1 -- 관측 v{obs_version} 실행이라 앉히지 않는다 "
                  f"(관측 v3 계열 전용)", flush=True)
        return None
    import league as _league
    return Path(s) if s is not None else _league.V1_SRC


def _bot_seats_arg(args) -> dict:
    """`--bot-seats bt=3,bt2=3` -> `League(script_seats=...)` (`league` 1a''' 절).  없거나 `off` 면 빈 것."""
    s = getattr(args, "bot_seats", None)
    if not s or str(s).lower() == "off":
        return {}
    import league as _league
    out = {}
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        tag, _, n = part.partition("=")
        tag = tag.strip()
        if tag not in _league.SCRIPT_BOTS:
            raise SystemExit(f"--bot-seats: 봇 {tag!r} 없음 -- {', '.join(_league.SCRIPT_BOTS)}")
        out[tag] = int(n) if n.strip() else 3
    return out


def _perm_every_arg(args) -> int | None:
    """`--perm-every` -> `League(perm_every=...)`.  `None` 이면 기본(`league.PERM_EVERY_IT`),
    0 이면 영구 사다리를 끈다 (`off`)."""
    s = getattr(args, "perm_every", None)
    if s is None:
        return None
    if str(s).lower() == "off":
        return 0
    return max(0, int(s))


#: `--ppo-file` 이 받는 키 (2026-11-17).  관측 · 망 구조는 여기 없다 -- 이 파일로는 못 바꾼다.
PPO_FILE_KEYS = ("gamma", "gae_lambda", "learning_rate", "clip_range", "ent_coef", "vf_coef",
                 "target_kl", "n_epochs", "batch_size", "n_steps", "max_grad_norm")


class _RunLR:
    """`--ppo-file` 의 선형 학습률 `{"start", "end"}` -- **이 프로세스의 `--steps` 에 걸쳐** 선형.
    SB3 진행률(`1 - 누적 스텝 / --steps`)은 이어받기마다 누적 스텝이 커서 0 에 붙어 버리므로 안 쓴다 --
    루프가 매 이터 `p` (남은 비율) 를 적는다.  모델을 가두지 않는 평범한 객체라 zip 저장(cloudpickle)이
    안 걸린다 (`_make_exploiter` 의 클로저 사고)."""

    def __init__(self, start: float, end: float) -> None:
        self.start, self.end, self.p = float(start), float(end), 1.0

    def __call__(self, _progress_remaining: float) -> float:
        return self.end + (self.start - self.end) * self.p


def _test_rest_plan() -> list:
    """시험용 `AIRCOMBAT_TEST_REST="이름:켜는 이터:끄는 이터,..."` -- 착취자의 휴식 판정 (`exp_edge.found`) 을 그 이터에
    동안 켜 두고 끄는 이터에 끈다 (좌석 몰아주기 확인, docs/착취자_휴식과_좌석_재배분.md 3.4 절).  없으면 빈 목록."""
    out = []
    for part in os.environ.get("AIRCOMBAT_TEST_REST", "").split(","):
        if part.strip():
            nm, a, b = part.strip().split(":")
            out.append((nm, int(a), int(b)))
    return out


def _stagger(vec, lg, seed: int) -> None:
    """판 시작 위상 흩뜨리기 (`--stagger`, 2026-11-26) -- 실행을 띄울 때마다 **학습 전에 한 번** (이어받기 포함:
    판 상태는 저장되지 않고 `vec.reset` 이 모든 판을 0 초에서 다시 시작한다 -- v10 첫 이어받기에서 끝난 판이 다시 몰렸다).

    처음에는 65,472 판이 전부 t = 0 에서 출발해 판 길이 (2,400 스텝 = 롤아웃 약 25 이터) 마다 한꺼번에 끝난다 --
    시험 학습에서 끝난 판 수가 이터마다 0 -> 2,392 -> 0 -> 4,435 -> 26,255 로 몰려 나왔고, 그동안 데이터가 전부
    "접근 초반" 이거나 전부 "교차" 로 쏠린다.  1위 `rl_env.py` 의 staggered 랜덤 리셋과 같은 뜻이다.

    판마다 목표 나이 p_e ~ U[0, W) (W = 판 길이 스텝) 를 뽑고, W 스텝을 굴리는 동안 판 e 를 스텝 W - 1 - p_e 에서
    **시계를 시간초과 직전으로 당겨** 끊는다 -- 끊긴 판은 보통의 판 끝 길 (자동 리셋 · 관측 스택 · 보상 플러그인 상태 ·
    리그 좌석 상태) 을 그대로 타고 새로 시작해, 워밍업이 끝날 때 나이 p_e 가 된다.  행동은 균등 무작위 (무작위 가중치로
    시작하는 실행이라 정책도 거의 균등이다).  학습 · 버퍼 없음.  워밍업 동안 끝난 판은 리그 전적에서 뺀다 (오염 표시).
    """
    e = vec.eng
    W = int(e._timeout_steps)
    dev = vec.device
    g = torch.Generator(device=dev)
    g.manual_seed(int(seed) * 7919 + 17)
    age = torch.randint(0, W, (vec.n,), device=dev, generator=g)
    cut = (W - 1) - age                                # 이 스텝에서 끊는다
    near = torch.full_like(e.n_step, e._timeout_steps - 1)
    vec.mark_tainted()
    t0 = time.perf_counter()
    with torch.no_grad():
        for k in range(W):
            hit = cut == k
            e.n_step.copy_(torch.where(hit, near, e.n_step))
            a = torch.randint(0, vec.action_n, (vec.n,), device=dev, generator=g)
            vec.step(a)
    if lg is not None:                                 # 워밍업 판 전적은 버린다 (12-01: 전에는 `drain()` 이라 창 · Elo 에 들어갔다)
        lg.discard_acc()
    # 워밍업 판 기록 (판 기록 줄 · 궤적 · 착취자 판) 도 버린다 -- 안 그러면 첫 롤아웃 진행 줄 · episodes 에 무작위 행동 판이 섞인다
    vec.drain_episodes()
    vec.drain_exp_episodes()
    # 🔴 워밍업이 끝날 때 **도는 판** 도 오염 표시 (11-26) -- 앞부분을 무작위 행동으로 날았으므로 그 판의 결과는
    # 리그 전적 (졸업 · 은퇴 판정) 에 넣지 않는다.  학습 데이터 (보상 · 관측) 로는 그대로 쓴다.
    vec.mark_tainted()
    n = e.n_step.float()
    print(f"  판 위상 흩뜨리기 -- {W:,} 스텝 무작위 행동으로 굴림 ({time.perf_counter() - t0:.0f} 초).  "
          f"판 나이 평균 {float(n.mean()):.0f} · 표준편차 {float(n.std()):.0f} 스텝 (균등이면 {W / 2:.0f} · {W / 12 ** 0.5:.0f})",
          flush=True)


class _StepLR:
    """`--lr-decay` 계단 학습률 -- 루프가 매 이터 `it` 를 적는다 (`_RunLR` 처럼 평범한 객체라 zip 저장이 안 걸린다)."""

    def __init__(self, start: float, every: int, floor: float) -> None:
        self.start, self.every, self.floor, self.it = float(start), int(every), float(floor), 1

    #: `live.json` 의 "lr" (학습 중 고정 학습률) -- 있으면 계단 감쇠 대신 이 값
    fixed: float | None = None

    def __call__(self, _progress_remaining: float) -> float:
        if self.fixed is not None:
            return self.fixed
        return _LM.step_decay(self.it, self.start, self.every, self.floor)


def _ppo_file(path) -> dict:
    """`--ppo-file` JSON 을 읽어 검사한다.  모르는 키 · 틀린 값은 죽는다 (조용히 무시하지 않는다)."""
    f = Path(path)
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"\n--ppo-file {f} 를 못 읽었다: {e}\n")
    if not isinstance(d, dict):
        raise SystemExit(f"\n--ppo-file {f} 는 JSON 객체여야 한다\n")
    bad = sorted(set(d) - set(PPO_FILE_KEYS))
    if bad:
        raise SystemExit(f"\n--ppo-file 모르는 키 {bad} -- 받는 키: {', '.join(PPO_FILE_KEYS)} "
                         f"(관측 · 망 구조는 이 파일로 못 바꾼다)\n")

    def num(k, lo=None, lo_open=False, hi=None, integer=False):
        v = d[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (integer and not isinstance(v, int)):
            raise SystemExit(f"\n--ppo-file {k} = {v!r} -- {'정수' if integer else '숫자'}여야 한다\n")
        if lo is not None and (v <= lo if lo_open else v < lo) or hi is not None and v > hi:
            raise SystemExit(f"\n--ppo-file {k} = {v!r} 범위 밖\n")
        return int(v) if integer else float(v)

    out: dict = {}
    for k in d:
        if k == "learning_rate" and isinstance(d[k], dict):
            lr = d[k]
            if set(lr) != {"start", "end"}:
                raise SystemExit("\n--ppo-file learning_rate 는 숫자 또는 {\"start\": .., \"end\": ..}\n")
            for kk in ("start", "end"):
                if isinstance(lr[kk], bool) or not isinstance(lr[kk], (int, float)) or lr[kk] <= 0:
                    raise SystemExit(f"\n--ppo-file learning_rate.{kk} = {lr[kk]!r} -- 양수여야 한다\n")
            out[k] = dict(start=float(lr["start"]), end=float(lr["end"]))
        elif k == "target_kl" and d[k] is None:
            out[k] = None
        elif k in ("n_epochs", "batch_size", "n_steps"):
            out[k] = num(k, lo=1, integer=True)
        elif k in ("gamma", "gae_lambda"):
            out[k] = num(k, lo=0.0, lo_open=True, hi=1.0)
        elif k in ("ent_coef", "vf_coef"):
            out[k] = num(k, lo=0.0)
        else:                                  # learning_rate 상수 · clip_range · target_kl · max_grad_norm
            out[k] = num(k, lo=0.0, lo_open=True)
    return out


def train(args) -> int:
    global RUNS_DIR
    if args.runs_dir:
        # 시험·측정용.  `runs/` (본학습과 `latest.txt`) 를 안 건드린다.
        RUNS_DIR = Path(args.runs_dir)
    if args.v2_net_arch:
        # MLP 두 층 몸통을 쓰는 판 전부 (2 · 4 · 5 · 6 · 7).  v3 (1024 x 4 + 잔차) 는 그대로.
        for _v in (2, 4, 5, 6, 7, 8, 9, 10, 11, 13):      # 잔차 몸통 (3 · 12) 만 빼고 -- 판 13 출발별 머리 한 겹 2048 (12-02)
            N.NET_ARCHS[_v] = [int(x) for x in args.v2_net_arch.split(",")]
    # 🔴 `--ppo-file` (2026-11-17) -- **무엇을 만들기 전에** 덮는다.  gamma · gae_lambda 는 버퍼 ·
    # 보상 포텐셜(`reward_t` 가 `my_network.GAMMA` 를 읽는다)이, clip_range · vf_coef · max_grad_norm ·
    # 학습률은 `build` 가 `my_network` 상수로 읽으므로 모듈 상수를 바꾸면 Main · 착취자 · aux 가 같이
    # 따라간다.  갱신 그래프는 clip_range · vf_coef · max_grad_norm 을 캐시 키에 넣고(`_UpdGraph`) lr 은
    # 텐서로 뜨므로 박힌 옛 값이 없다.  n_steps · batch_size 는 인자를 덮는다 (롤아웃 · 미니배치 모양).
    # target_kl · n_epochs · ent_coef · 선형 학습률은 모델을 만든 뒤에 (아래 `_ppo_apply`).
    _ppo = _ppo_file(args.ppo_file) if args.ppo_file else {}
    if _ppo:
        for k, attr in (("gamma", "GAMMA"), ("gae_lambda", "GAE_LAMBDA"), ("clip_range", "CLIP_RANGE"),
                        ("vf_coef", "VF_COEF"), ("max_grad_norm", "MAX_GRAD_NORM"),
                        ("ent_coef", "ENT_COEF")):
            if k in _ppo:
                setattr(N, attr, _ppo[k])
        if "learning_rate" in _ppo:
            _lr = _ppo["learning_rate"]
            N.LEARNING_RATE = _lr["start"] if isinstance(_lr, dict) else _lr
        if "n_steps" in _ppo:
            args.n_steps = _ppo["n_steps"]
        if "batch_size" in _ppo:
            args.batch_size = _ppo["batch_size"]
    dev = args.device
    torch.set_num_threads(N.MAIN_THREADS)
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # 실행 폴더를 리그보다 먼저 정한다 -- `League` 가 거기에 풀을 쓴다.
    # 이름을 `g` 로 시작한다 -- CPU 경로(`s0_...`)와 곡선을 같은 축에 얹으면 안
    # 되는 실행이라(엔진이 다르다) 뷰어 목록에서 한눈에 갈려야 하고, `my_resume.
    # wanted` 가 `s*` 만 훑으므로 CPU 쪽 `--resume latest` 도 이것을 안 집어 간다.
    run_dir = (RUNS_DIR / args.resume if args.resume else
               RUNS_DIR / (args.run or f"g{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}"))
    obs_version = _obs_version(args, run_dir)
    (run_dir / "replays").mkdir(parents=True, exist_ok=True)

    lg = None
    if args.league:
        # **지연 임포트**다.  리그를 안 쓰는 실행은 `gpu/league.py` 를 읽지도
        # 않는다 (그쪽이 아직 고쳐지는 중이라 파이프라인을 묶어 두지 않는다).
        import league as _league
        # 🔴 스냅샷 간격은 **판 길이에서 낸다.**
        #
        # 좌석을 갈아 끼우면 그때 돌고 있던 판이 전부 오염 표시된다
        # (`vec.mark_tainted`).  그래서 간격이 판 길이보다 짧으면 **전적이 하나도
        # 안 쌓이고 Elo 가 굳는다** -- 검증 실행에서 80 이터를 돌고도 Elo 가
        # 정확히 1000.0 이었다.  `league.snapshot_every` 가 그 하한을 건다.
        #
        # `--snapshot-every` 로 더 **길게** 는 할 수 있지만 더 짧게는 못 한다.
        # 짧게 하고 싶으면 `--t-max` 나 `--n-steps` 로 판 길이를 줄여라 --
        # 제약이 그쪽에 있으니 손잡이도 그쪽에 있어야 맞다.
        _ep_it = _league.episode_iters(args.t_max, args.n_steps)
        _snap = max(args.snapshot_every, _league.snapshot_every(_ep_it))
        exp_names = _exploiter_names(args)
        # 고정 정책 v2 (`league` 1a 절, 2026-09-26 사용자 결정) -- **관측 v3 실행만**.  v3 관측의
        # 앞 343 칸이 v2 관측이라 v2 가 그대로 앉을 수 있다.  좌석은 ace 와 같은 수(`None`).
        _v2fix = _v2_fixed_src(args, obs_version)
        # 고정 정책 v1 (`league` 1a' 절, 2026-09-29 사용자 결정) -- 좌석 구간만 v1 관측을 따로
        # 만든다.  영구 사다리 (1c 절) -- 스냅샷 간격의 배수 (기본 504).  좌석은 D안:
        # Main 32 = PFSP 11 + 사다리 4 + 착취자 사본 8 + v1 3 + v2 3 + ace 3.
        _v1fix = _v1_fixed_src(args, obs_version)
        lg = _league.League(run_dir, n_envs=args.envs, device=dev,
                            seats=args.seats, snap_every=_snap,
                            exploiters=exp_names,
                            exp_seats_each=args.exp_seats,
                            anchor_seats=(None if _v2fix is not None else 0),
                            v1_seats=(None if _v1fix is not None else 0),
                            perm_every=_perm_every_arg(args),
                            # ace 좌석 수 (`--ace-seats`, 없으면 비율 기본값)
                            share=(dict(fixed=args.ace_seats) if args.ace_seats is not None else None),
                            # 라이벌 (`league` 1a'' 절) -- `--rivals` 가 없으면 0 (옛 좌석 그대로)
                            rival_seats=((args.rival_seats if args.rival_seats is not None
                                          else None) if args.rivals else 0),
                            # 룰베이스 봇 (`league` 1a''' 절) -- `--bot-seats` 가 없으면 없음
                            script_seats=_bot_seats_arg(args),
                            active_selves=args.active_selves,
                            mix=args.league_mix,
                            t_max=args.t_max)
    vec = GpuVec(args.envs, device=dev, opponent=args.opponent,
                 n_slots=args.slots, t_max=args.t_max, seed=args.seed,
                 graph=("off" if args.no_graph else args.graph),
                 bootstrap=not args.no_boot, log_envs=args.log_envs,
                 replay_env=("seats" if args.replays else None), league=lg,
                 compile=args.compile, obs_version=N.base_version(obs_version),
                 obs_stack=N.frame_stack(obs_version) if obs_version == 10 else 1,
                 obs_gap=N.frame_gap(obs_version))
    vec.model_version = obs_version
    if lg is not None and getattr(vec, "obs_stack", 1) > 1:
        lg.live_in = vec.foe_pstack          # 셀프플레이 좌석 (Main 사본) 은 겹친 상대 관측을 받는다
    if args.aux_coef is None:
        args.aux_coef = AUX2_COEF if N.normed(obs_version) else AUX_COEF
    model = build(vec.obs_dim, vec.action_n, dev, args.seed, args.batch_size,
                  args.steps, args.bc, version=obs_version)
    _P = None
    if N.normed(obs_version):
        # 몸통 GEMM bf16 + 미니배치 스텝 전체 `torch.compile` (`gpu/precision_v2.py`).
        # 롤아웃과 갱신이 **같은 래퍼**를 탄다 (`my_network.bind_precision`) -- 그래야
        # PPO 첫 미니배치의 ratio 가 1 이다.  v1 은 이 파일을 임포트하지 않는다.
        import precision_v2 as _P
        # 🔴 `--v2-fused` (기본 켬) 이면 몸통·머리를 Triton 커널이 맡는다
        # (`gpu/fused_policy.py`) -- bf16 autocast·스텝 컴파일은 **끈다** (둘을 같이
        # 켜지 않는다).  아래 `fused_policy.bind` 가 롤아웃과 갱신 둘 다 바꿔 끼운다.
        _prec = args.v2_precision and not args.v2_fused
        _P.configure(bf16=_prec, compile=_prec, scope="step")
        if args.v2_fused:
            print("    v2 융합 커널 (gpu/fused_mlp.py): 몸통 bf16 Triton + 머리 fp32 누산, "
                  "precision_v2 끔", flush=True)
        # 🔴 `--v2-fp8` -- v2 융합 경로의 기본은 **all** (2026-09-23 사용자 결정, `V2_FP8_DEFAULT`).
        # dgrad / wgrad 는 경사만 바꾼다 (롤아웃 logits 는 bf16 그대로).  fwd 는 둘째 층 순전파까지
        # e4m3 라 롤아웃 정책도 바뀐다 (롤아웃·갱신 같은 커널이라 ratio = 1 은 그대로).  학습 곡선
        # 비교는 docs/학습_루프_속도.md 10-5.  되돌리기 `--v2-fp8 off` / `dgrad+wgrad`.
        import fused_mlp as _FM
        if args.v2_fp8 is not None and args.v2_fp8 != "off" and not args.v2_fused:
            raise SystemExit("--v2-fp8 는 --v2-fused 경로 전용이다")
        fp8 = (args.v2_fp8 if args.v2_fp8 is not None
               else (V2_FP8_DEFAULT if args.v2_fused else "off"))
        _FM.set_fp8(fp8)
        on = ", ".join(k for k, v in _FM.FP8.items() if v) or "없음"
        print(f"    v2 FP8 e4m3: {_FM.fp8_mode()} ({on})"
              f"{'  -- 기본' if args.v2_fp8 is None else ''}", flush=True)
        if _prec:
            # 스텝 컴파일은 **정책(`_Slot`)마다 x 미니배치 모양마다** 하나다 -- Main +
            # 착취자 넷 x (꽉 찬 조각, 꼬리) = 10 벌.  dynamo 기본 한도(8)를 넘으면 나머지가
            # 조용히 eager 로 떨어지므로 넉넉히 올린다.
            import torch._dynamo as _dyn
            _dyn.config.cache_size_limit = max(_dyn.config.cache_size_limit, 64)
            if hasattr(_dyn.config, "accumulated_cache_size_limit"):
                _dyn.config.accumulated_cache_size_limit = max(
                    _dyn.config.accumulated_cache_size_limit, 256)
        print(f"    {_P.describe()}", flush=True)
        N.bind_precision(model.policy, _P)
    # 행동이 같은 Discrete(9) 라 목표값도 같다 (`my_network.ENT_TARGET` 머리말).  잘게 자른 격자면 칸 수에 맞춘 값.
    print(f"    엔트로피 목표 제어 (관측 v{obs_version}): ENT_TARGET {N.ENT_TARGET} / "
          f"ln{vec.action_n} {math.log(vec.action_n):.3f}, ENT_GAIN {N.ENT_GAIN}, 계수 범위 "
          f"[{N.ENT_COEF_MIN}, {N.ENT_COEF_MAX}]", flush=True)

    (RUNS_DIR / "latest.txt").write_text(run_dir.name, encoding="utf-8")
    start_it = 0
    if args.resume:
        # **이어받을 때는 워밍스타트를 얹지 않는다.**  체크포인트 위에 BC 를
        # 덮으면 지금까지 배운 것이 통째로 지워지는데 화면에는 "이어서" 라고
        # 찍힌다 (`student/CLAUDE.md` 의 `resume is None` 규칙과 같은 것).
        src = f"{run_dir.name}/last.zip"
        model.set_parameters(str(run_dir / "last.zip"))
        if N.apply_obs_drop(model.policy):                     # 11-24 효율 관측: 실은 keep 위에 다시 가린다
            print(f"  관측 가림 {int((~model.policy.pi_features_extractor.keep).sum())} 칸 (특권 포함)")
        _last = json.loads((run_dir / "last.json").read_text(encoding="utf-8"))
        model.num_timesteps = int(_last["steps"])
        # 🔴 **Main 의 엔트로피 계수도 이어받는다** (2026-09-21).  `set_parameters` 는
        # 정책과 옵티마이저만 싣고 `ent_coef` 는 안 싣는다 -- 그래서 재개할 때마다
        # 계수가 시작값 `ENT_COEF`(0.003) 로 떨어졌고, 제어기가 제자리로 기어 돌아가는
        # 동안 엔트로피 항이 몇 배로 셌다.  `runs/g0probe/progress.json` 에서 재개
        # 자리마다 25 번 찍혀 있다 (0.0183 -> 0.003, 0.0010 -> 0.003, ...).  `_save`
        # 가 `last.json` 에 `ent_coef` 를 **이미 쓰고 있었다** -- 읽지를 않았다 (이터
        # 번호와 같은 고장이다).  착취자는 `lg.exp_meta` 에서 되돌린다 (아래).
        if _last.get("ent_coef") is not None:
            model.ent_coef = float(_last["ent_coef"])
        # 🔴 **이터도 이어받는다.**  전에는 스텝만 이어받고 `it` 은 0 부터 다시 셌다.
        # 실측(`runs/g0probe/progress.json`)에서 이터가 225 -> 1, 31 -> 1, 19 -> 1 로
        # 세 번 되돌아갔다.  그러면 **`it % N == 0` 꼴의 간격이 전부 같이 리셋된다**:
        #
        #     스냅샷 간격(하한 `league.SNAPSHOT_EVERY_IT` 25, 기본 설정 실효 63)
        #       ->  63 이터 전에 끊기면 스냅샷이 영영 안 찍힌다
        #     CYCLE_ITERS       500  ->  사이클이 한 번도 안 돌아 Nash 후보 편입이 멈춘다
        #     SAVE_EVERY_IT / REPLAY_EVERY_IT 도 같다
        #
        # 리그 구성원이 3 명에서 안 늘고 `nash`/`cand` 좌석이 영원히 비어 있던 것이
        # 이것과 겹쳐 있다.  **배선을 고쳐도 사이클이 안 돌면 여전히 안 채워진다.**
        # 뷰어 x 축도 같은 이터 번호가 여러 번 나와 그래프가 뒤로 감겼다.
        #
        # `_save` 가 `last.json` 에 `iters` 를 **이미 쓰고 있었다** -- 읽지를 않았다.
        start_it = _resume_it(run_dir, _last)
        print(f"    {run_dir.name} 에서 재개 -- {model.num_timesteps:,} 스텝"
              f", 이터 {start_it:,}, ent_coef {model.ent_coef:.5f}", flush=True)
    else:
        src = warm_start(model, args.bc, args.scratch)
    if args.kick:
        # 킥스타트 (2026-11-18): 구조가 다른 선생 정책을 BC 앵커 자리에 앉힌다 -- 가중치는 안 싣고
        # 손실에 `w * KL(학생 || 선생)` 만 더한다.  w 는 `--kick-hold` 스텝까지 그대로, `--kick-end` 에서 0.
        N.INIT_FROM, N.BC_ANCHOR = str(Path(args.kick).resolve()), float(args.kick_w)
        N.BC_ANCHOR_HOLD, N.BC_ANCHOR_END = int(args.kick_hold), int(args.kick_end)
        global KICK_MODEL_ID
        KICK_MODEL_ID = id(model)
        print(f"    킥스타트 선생 {args.kick}  w {args.kick_w}  "
              f"{args.kick_hold:,.0f} 스텝까지 유지, {args.kick_end:,.0f} 스텝에서 0", flush=True)
    model.set_logger(N._logger(run_dir))
    # --- 흡수 (`--absorb`, `gpu/absorb.py`) 일정: 이어받기면 이전 run.json 의 시작 이터를 따른다 -----
    global ABSORB
    import absorb as _AB
    ABSORB = None
    _ab_old = None
    if args.resume:
        try:
            _ab_old = json.loads((run_dir / "run.json").read_text(encoding="utf-8")).get("absorb")
        except (OSError, ValueError):
            _ab_old = None
    _ab = _AB.parse(args.absorb) if args.absorb is not None else None
    if _ab is not None:
        if _ab.same(_ab_old) and _ab_old.get("start_it") is not None:
            _ab = _AB.Spec.from_meta(_ab_old)                 # 같은 일정 -- 시작 이터 · 끝난 상태 · 목표 고도 그대로
        else:
            _ab.start_it = start_it + 1
    elif args.absorb is None and _ab_old and _ab_old.get("start_it") is not None:
        _ab = _AB.Spec.from_meta(_ab_old)
    if _ab is not None and args.absorb_alt is not None:
        _ab.alt, _ab.alt_src = ((None, "끔 (--absorb-alt off)") if str(args.absorb_alt).lower() == "off"
                                else (float(args.absorb_alt), "--absorb-alt"))
    elif _ab is not None and not _ab.alt_src and not _ab.finished(start_it + 1):
        _ab.alt, _ab.alt_src = _AB.teacher_alt(_ab.teacher)
        if _ab.alt is None:
            _ab.alt_src = "고도 조건 끔 -- " + _ab.alt_src
    _meta_d = _meta(args, vec, model)
    if _ab is not None:
        if _ab.finished(start_it + 1):
            print(f"    흡수 일정은 이미 끝났다 (이터 {(_ab.ended_it or _ab.end_it()):,}, "
                  f"{_ab.ended_why or '일정'}) -- {_ab.teacher}", flush=True)
        else:
            ABSORB = _AB.Absorb(_ab)
            print(f"    흡수 (킥스타팅) 선생 {_ab.teacher}  lambda {_ab.coef:g} -> 0 선형, 이터 {_ab.start_it:,} ~ "
                  f"{_ab.end_it() - 1:,} ({_ab.iters} 이터, Main 만)", flush=True)
            print(f"      일찍 떼기: 고도 "
                  + (f"최근 {_AB.ALT_WINDOW} 이터 평균 최저 고도 <= {_ab.alt:,.0f} ft ({_ab.alt_src})"
                     if _ab.alt is not None else f"없음 ({_ab.alt_src})")
                  + f" / 승률 선생과 같은 파일의 라이벌 상대 {_AB.WIN_GAMES:,} 판 이상 점수율 >= {_AB.WIN_STOP}",
                  flush=True)
        _meta_d["absorb"] = _ab.as_meta()
    elif _ab_old:
        _meta_d["absorb"] = (dict(_ab_old, ended_it=_ab_old.get("ended_it") or start_it + 1,
                                  ended_why=_ab_old.get("ended_why") or "off")
                             if args.absorb is not None else _ab_old)
    my_runlog.write_json(run_dir / "run.json", _meta_d, indent=2)

    if os.environ.get("AIRCOMBAT_SHARED_BODY", "0") == "1" and N.normed(obs_version):
        model._vhead_file = run_dir / "vhead_fit.pt"
        model._teacher_file = run_dir / "teacher_critic.pt"
        _shared_body_setup(model)
        if _P is not None:
            N.bind_precision(model.policy, _P)          # 가치 몸통이 바뀌었으니 래퍼를 다시 건다

    # --- 좌석을 Main 과 착취자로 가른다 ------------------------------------
    #
    # Main 의 버퍼가 **환경 전부**가 아니라 앞쪽 `main_hi` 개다.  뒤쪽은 착취자가
    # 자기 버퍼로 가져간다.  두 구간은 안 겹치므로 경사가 섞일 수 없다.
    main_hi = lg.main_env_hi() if lg is not None else vec.n
    buf = _GpuBuffer(args.n_steps, main_hi, vec.obs_dim, dev, N.GAMMA,
                     N.GAE_LAMBDA, aux=args.aux_coef > 0, n_stack=vec.n_stack,
                     aux_v2=N.normed(obs_version))
    model.rollout_buffer = buf
    aux = attach_aux(model, buf, args.aux_coef)
    _hx = float(os.environ.get("AIRCOMBAT_HIST_LR_X", "1"))
    if _hx != 1.0 and getattr(vec, "obs_stack", 1) > 1:
        # 11-29 사용자: 판 10 과거 프레임 칸만 학습률 x `_hx` -- 첫 층 (정책 · 가치) 의 과거 칸 [0, (겹-1) x d) 의 옵티마이저
        # 한 걸음을 `_hx` 배로 늘린다 (Adam 은 기울기 크기를 지우므로 기울기 대신 걸음을 늘린다).  나머지 칸은 그대로.
        _H = vec.base_dim * (vec.obs_stack - 1)
        _mx = model.policy.mlp_extractor
        _ws = [m[0].weight for m in {id(_mx.policy_net): _mx.policy_net, id(_mx.value_net): _mx.value_net}.values()]
        _bs = [torch.empty_like(w[:, :_H]) for w in _ws]
        _opt = model.policy.optimizer
        _step0 = _opt.step

        def _hist_step(*a, **k):
            with torch.no_grad():
                for w, b in zip(_ws, _bs):
                    b.copy_(w[:, :_H])
            r = _step0(*a, **k)
            with torch.no_grad():
                for w, b in zip(_ws, _bs):
                    b.sub_(w[:, :_H]).neg_()            # 이번 걸음
                    w[:, :_H].add_(b, alpha=_hx - 1.0)
            return r
        _opt.step = _hist_step
        print(f"    과거 프레임 칸 학습률 x{_hx:g} (첫 층 {len(_ws)} 개, 칸 0 ~ {_H})", flush=True)
    if aux is not None and getattr(aux, "cm", 0):
        _vf = run_dir / "vhead_fit.pt"
        if _vf.is_file():
            _d = torch.load(_vf, map_location="cpu")
            with torch.no_grad():
                aux.pi.weight[-1].copy_(_d["w"].reshape(-1).to(aux.pi.weight.device))
                aux.pi.bias[-1].copy_(_d["b"].reshape(-1)[0].to(aux.pi.bias.device))
            print(f"    크리틱 따라하기 칸: 크리틱 BC 머리 (R^2 {_d['r2']:.4f}, 누적 {_d['n']} 이터) 로 시작, 가중치 {CM_COEF}", flush=True)
        else:
            print(f"    크리틱 따라하기 칸: BC 머리 없음 -- 0 에서 시작, 가중치 {CM_COEF}", flush=True)
    # 머리 폭 (행동 칸 + aux) 이 융합 커널 한 타일 (128) 을 넘는 격자 (11-30 촘촘균등 1,089 칸) 면 Main 도 torch 경로 --
    # 롤아웃 스텝 그래프에는 그대로 들어간다 (`_graph_ok`).  갱신은 `_Slot._step` torch 손실
    _mhw = int(model.policy.action_net.out_features) + (int(aux.pi.out_features) if aux is not None else 0)
    # 출발별 머리 (12-02, `my_network.RoutedLinear`) 는 융합 커널이 갈래 고르기를 모른다 -- torch 경로로
    _main_wide = (1 << max(0, (_mhw - 1).bit_length())) > 128 or bool(getattr(model.policy, "_route", 0))
    if N.normed(obs_version) and args.v2_fused and not _main_wide:
        import fused_policy as _FP
        _FP.bind(model.policy, aux)
    elif _main_wide:
        model.policy._graph_ok = True
        model.batch_size = min(int(model.batch_size), WIDE_BATCH)
        print(f"    Main 머리 폭 {_mhw} -- 융합 커널 대신 torch 경로, 미니배치 {model.batch_size:,}", flush=True)
    if (os.environ.get("AIRCOMBAT_SIDE_CRITIC", "0") == "1"
            and model.policy.mlp_extractor.value_net is model.policy.mlp_extractor.policy_net):
        _attach_side_critic(model, vec, run_dir)
    main_L = _Learner("main", model, buf, aux, 0, main_hi)
    rollout = args.n_steps * main_hi
    eps = _Episodes(run_dir, vec, args.opponent, lg, args.ep_per_iter,
                    args.replay_every,
                    # 리그가 있을 때만 가른다.  문턱은 리그에서 그대로 받아 온다
                    # (`_Episodes.decision_edge` 의 주석에 이유가 있다).
                    decision_edge=(None if lg is None
                                   else _league.DECISION_EDGE))

    exps: list = []                       # `_Learner` (착취자)
    exp_models: dict = {}                 # 이름 -> 모델 (리그가 사본을 뜰 때 쓴다)
    if lg is not None and lg.exp_names:
        for nm in lg.exp_names:
            lo, hi = lg.exp_env_span(nm)
            em = _make_exploiter(model, vec, dev, args.seed + 101 + len(exps),
                                 args.batch_size, args.steps, nm,
                                 args.exp_ent_target)
            # 착취자 체크포인트가 있으면 거기서 이어받는다.  없으면 방금 복제한
            # Main 가중치 그대로다 (`ME-EIE`).
            f = run_dir / f"exp_{nm}.zip"
            if args.resume and f.is_file():
                em.set_parameters(str(f))
                N.apply_obs_drop(em.policy)
            # 곡선은 **따로** 남긴다.  Main 의 `progress.json` 에 섞으면 뷰어의
            # x 축(이터)에 같은 번호가 네 번 들어와 그래프가 뒤로 감긴다.
            em.set_logger(Logger(folder=str(run_dir), output_formats=[
                N._AppendJSON(str(run_dir / f"progress_exp_{nm}.json"))]))
            eb = _GpuBuffer(args.n_steps, hi - lo, vec.obs_dim, dev, N.GAMMA,
                            N.GAE_LAMBDA, aux=args.aux_coef > 0, n_stack=vec.n_stack,
                            aux_v2=N.normed(obs_version), cont=_pcont(em.policy))
            import exp_heads as _XH
            # 머리 폭 (행동 칸 + aux) 이 융합 커널 한 타일 (128, Main 27 + aux 50 = 77 이 이 안) 을 넘는 출력층 (촘촘균등 1,089 칸) 은 torch 경로 --
            # 롤아웃 스텝 그래프에는 그대로 들어간다 (`_graph_ok`, SB3 순전파 · 분포 검증 끔).  갱신은 `_Slot._step` torch 손실.
            _hw = (int(em.policy.action_net.out_features)
                   + (int(getattr(eb, "aux_dim", AUX_DIM)) if args.aux_coef > 0 else 0))
            # 출발별 머리 (12-02) 착취자도 융합 커널이 갈래를 모른다 -- torch 경로
            _wide = (1 << max(0, (_hw - 1).bit_length())) > 128 or bool(getattr(em.policy, '_route', 0))
            if _P is not None and not _wide:
                N.bind_precision(em.policy, _P)
            em.rollout_buffer = eb
            ea = attach_aux(em, eb, args.aux_coef)
            if N.normed(obs_version) and args.v2_fused and not _wide:
                import fused_policy as _FP
                _FP.bind(em.policy, ea)
            elif _wide:
                em.policy._graph_ok = True
                em.batch_size = min(int(em.batch_size), WIDE_BATCH)
                print(f"    착취자 {nm} 머리 폭 {_hw} -- 융합 커널 대신 torch 경로, 미니배치 {em.batch_size:,}", flush=True)
            exps.append(_Learner(nm, em, eb, ea, lo, hi))
            exp_models[nm] = em
            import exp_heads as _XH
            if _XH.has(nm):
                if not getattr(vec, "_ovr_on", False):
                    raise SystemExit(f"착취자 {nm} 의 출력층이 다른데 환경에 델타 덮기 자리가 없다 (AIRCOMBAT_EXP_HEADS 를 환경 만들기 전에)")
                print(f"    착취자 {nm} 출력층: {_XH.describe(nm)}  엔트로피 목표 {em._ent_target}", flush=True)
    # 에폭 = `--n-epochs` 가 있으면 그것, 없으면 판별 표 (`N.N_EPOCHS_BY_VERSION`).  이어받기도
    # 체크포인트 zip 에 든 값이 아니라 이것을 쓴다 -- Main 과 착취자 모두
    _n_ep = int(args.n_epochs or N.N_EPOCHS_BY_VERSION[int(obs_version)])
    model.n_epochs = _n_ep
    for _em in exp_models.values():
        _em.n_epochs = _n_ep
    # `--ppo-file` 의 모델 쪽 (위 `train` 첫머리 주석).  ent_coef 는 이어받기에서 되돌린 값도 덮는다
    # (그 뒤로는 엔트로피 목표 제어기가 늘 하던 대로 움직인다).
    _run_lr = None
    if _ppo:
        _lr = _ppo.get("learning_rate")
        if isinstance(_lr, dict):
            _run_lr = _RunLR(_lr["start"], _lr["end"])
        for _m in (model, *exp_models.values()):
            if "n_epochs" in _ppo:
                _m.n_epochs = _ppo["n_epochs"]
            if "target_kl" in _ppo:
                _m.target_kl = _ppo["target_kl"]
            if "ent_coef" in _ppo:
                _m.ent_coef = _ppo["ent_coef"]
            if _lr is not None:
                _m.learning_rate = _run_lr if _run_lr is not None else _lr
                _m.lr_schedule = _run_lr if _run_lr is not None else (
                    lambda _p, _v=float(_lr): _v)
        print(f"  PPO 파일 {args.ppo_file} 적용 -- gamma {N.GAMMA}  gae_lambda {N.GAE_LAMBDA}  "
              f"learning_rate {(f'{_run_lr.start:g}->{_run_lr.end:g} (이 실행 --steps 에 선형)' if _run_lr else f'{N.LEARNING_RATE:g}')}  "
              f"clip_range {N.CLIP_RANGE}  ent_coef {model.ent_coef:g}  vf_coef {N.VF_COEF}  "
              f"target_kl {model.target_kl}  n_epochs {model.n_epochs}  "
              f"batch_size {model.batch_size}  n_steps {args.n_steps}  "
              f"max_grad_norm {N.MAX_GRAD_NORM}   (파일에 있던 키: {', '.join(_ppo)})",
              flush=True)
    # 계단 감쇠 (`--lr-decay` · `--ent-decay`, 2026-11-26) -- Main 만.  이터 번호로만 정하므로 이어받기에도 같다.
    _step_lr = None
    if args.lr_decay:
        _every, _floor = (float(x) for x in args.lr_decay.split(":"))
        _lr_by_steps = _every >= 1e5         # 큰 수는 Main 스텝 수 간격 (우리 학습 속도 기준), 작은 수는 이터 간격
        _start = float(_run_lr.start) if _run_lr is not None else float(
            model.lr_schedule(1.0) if callable(model.lr_schedule) else N.LEARNING_RATE)
        _step_lr = _StepLR(_start, int(_every), _floor)
        model.learning_rate = _step_lr
        model.lr_schedule = _step_lr
        _run_lr = None
        print(f"  학습률 계단 감쇠 -- {_start:g} 에서 {int(_every):,} {'Main 스텝' if _lr_by_steps else '이터'}마다 절반, "
              f"바닥 {_floor:g} (Main 만)", flush=True)
    _ent_dec = None
    if args.ent_decay:
        _a, _b, _c = args.ent_decay.split(":")
        _ent_dec = (float(_a), int(float(_b)), float(_c))
        _ent_by_steps = _ent_dec[1] >= 1e5
        model._ent_fixed = True
        print(f"  엔트로피 계수 계단 감쇠 -- {_ent_dec[0]:g} 에서 {_ent_dec[1]:,} {'Main 스텝' if _ent_by_steps else '이터'}마다 절반, 바닥 {_ent_dec[2]:g} "
              f"(Main 의 목표 제어 끔, 착취자 {'도 같은 계수' if args.exp_ent_decay else '는 목표 제어 그대로'})", flush=True)
    learners = [main_L] + exps
    acts_all = (torch.zeros(vec.n, 2, device=dev, dtype=torch.float32) if N.CONTINUOUS
                else torch.zeros(vec.n, device=dev, dtype=torch.int64))

    print(f"  {run_dir.name}  환경 {vec.n}  롤아웃 {rollout:,}  "
          f"미니배치 {model.batch_size:,}  에폭 {model.n_epochs}  "
          f"상대 {args.opponent}  출발 {src}  관측 v{obs_version}  "
          f"aux {'off' if aux is None else f'{args.aux_coef} x' + (str(AUX_SCALE_M) if obs_version == 1 else f'{AUX2_DIM}칸')}",
          flush=True)
    print("  " + C.rules_summary(vec.eng), flush=True)
    if exps:
        print(f"  착취자 {len(exps)}  "
              + "  ".join(f"{L.name}[{L.lo:,}~{L.hi:,}, {L.n / vec.n:.1%}]"
                          for L in exps)
              + f"   Main {main_hi / vec.n:.1%}   "
              f"ENT_TARGET {args.exp_ent_target} (Main {N.ENT_TARGET})",
              flush=True)
    print(f"  {N.describe(model, vec.dim)}   엔진 {vec.memory_mb():.0f} MB", flush=True)

    vec.reset(seed=args.seed)
    if lg is not None:
        # 순서가 있다: 풀을 읽거나(이어받기) 지금 정책으로 첫 구성원을 만들고 ->
        # 좌석을 나누고 -> actor 를 쌓는다.  `GpuVec` 은 그 전에 만들어도 된다
        # (좌석 블록 크기는 좌석 수와 환경 수만으로 정해진다).
        if not lg.load():
            lg.snapshot(model)
        # 🔴 **ace 를 리그 구성원으로 넣는다** (2026-09-18).  전에는
        # `add_member(..., "bot")` 호출이 저장소 전체에 **0 개**였다 -- `fixed`
        # 좌석 몫은 표에만 있고 아무도 안 앉는 자리였다.  자가대전만으로는
        # **절대 실력을 못 잰다**: 상대가 같이 세지므로 정책이 나빠져도 승률은
        # 그대로다.  실제로 2026-09-16 에 "자기 과거에는 70 % / 바깥 기준에는
        # 2 %" 인 비이행적 진행을 겪었다.  ace 는 안 변하는 스크립트라 그 자를
        # 다시 세운다 (약한 상대가 아니다 -- 붕괴한 정책이 ace 에게 6 % 였다).
        # 이어받기에서는 이미 있으므로 아무 일도 안 한다.
        lg.ensure_ace()
        # 🔴 **고정 정책 v2 를 넣는다** (2026-09-26).  ace 와 같은 방식이다 -- 이어받은 옛
        # `league.json` 에 없으면 여기서 새로 들어오고 (그때 한 번 zip 을 읽어 actor 사본을
        # `league/` 에 둔다), 있으면 아무것도 안 읽는다.  좌석이 박혀 있고 은퇴 · PFSP 가 없다.
        if _v2fix is not None:
            lg.ensure_anchor(src=_v2fix)
        # 🔴 **고정 정책 v1 도 같은 방식으로** (2026-09-29) -- 태그 `v1_g0probe`, 관측 v1 자리.
        if _v1fix is not None:
            lg.ensure_anchor(tag=_league.V1_TAG, src=_v1fix, version=1)
        # 🔴 **영구 사다리** (2026-09-29, `league` 1c 절) -- 사다리를 켰는데 영구 사본이 하나도
        # 없으면(사다리 전부터 돌던 실행) 보관의 `perm_every` 배수 스냅샷을 영구로 올린다.
        lg.ensure_perm()
        # 🔴 **라이벌** (2026-11-17, `league` 1a'' 절) -- `--rivals` 폴더와 맞춘다 (새 파일 넣기 ·
        # 바뀐 파일 다시 싣기 · 없어진 파일 내리기).  라운드 = 이어받기라 시작 때 한 번이다.
        if args.rivals:
            _rv = lg.sync_rivals(args.rivals, N.base_version(obs_version))
            print(f"  라이벌 {args.rivals} -- 좌석 {lg.rival_seats}  "
                  + "  ".join(f"{k} {len(v)}" for k, v in _rv.items() if v), flush=True)
            lg.save()                      # 맞춘 결과를 바로 남긴다 (첫 스냅샷 전에 끊겨도 다음 라운드가 안다)
        # 🔴 **룰베이스 봇** (2026-11-25, `league` 1a''' 절) -- `--bot-seats` 의 봇을 고정 상대로 (없으면 넣는다)
        if lg.script_seats:
            lg.ensure_scripts()
            print(f"  룰베이스 봇 -- 좌석 " + "  ".join(f"{k} {v}" for k, v in lg.script_seats.items())
                  + "  (gpu/script_bots)", flush=True)
        # 착취자 셋을 **Main 의 상대 명부**에도 넣는다 (ace 1 + 자가대전 6 +
        # 착취자 3 = 10).  좌석 몫은 박혀 있고 PFSP 를 타지 않는다
        # (`league.EXPLOITER_OPP_SEATS_EACH` 의 주석 -- 안 박으면 착취자가
        # Main 좌석 29 개 중 23 개를 가져간다).
        lg.ensure_exploiters()
        # 🔴 엔트로피 계수를 되돌린다.  `set_parameters` 는 정책과 옵티마이저만
        # 싣고 `ent_coef` 는 안 싣는다 -- 없으면 재개할 때마다 착취자의 계수가
        # Main 값으로 떨어지고, 제어기가 상한까지 다시 기어 올라가는 데 수십
        # 이터가 든다 (그 동안은 "탐색을 훨씬 크게" 가 안 지켜진다).
        for nm, em in exp_models.items():
            c = (lg.exp_meta.get(nm) or {}).get("ent_coef")
            if args.resume and c:
                em.ent_coef = float(c)
        lg.set_main_sd(model)              # 착취자가 상대할 얼린 Main
        # Main 이 상대할 얼린 착취자.  🔴 **여기서는 늘 "최신" 으로 물러선다** --
        # 블록 기록과 최고 LCB 사본은 메모리에만 있어 재시작에서 비어 있다
        # (`League._exp_blk*` 의 주석).  한 창(`snap_every`) 안에 다시 쌓이지만
        # 그 사이에는 옛 동작으로 도는 것이므로 **조용히 넘어가면 안 된다.**
        _pub0 = {nm: _league.exp_pub_line(nm, lg.publish_exploiter(nm, em))
                 for nm, em in exp_models.items()}
        if _pub0:
            print(f"    착취자 사본 -- {'  '.join(_pub0.values())}"
                  f"   (최고 LCB 사본은 메모리에만 있다: 재시작 뒤 첫 "
                  f"{lg.snap_every} 이터는 최신 가중치로 물러선다)", flush=True)
        lg.seat_plan()
        lg.bind_actors()
        vec.mark_tainted()
        if lg.exp_rest:
            # 좌석 몰아주기 이어받기 -- `league.json` 의 쉬는 착취자로 좌석 경계를 되살렸다 (`League.load`).  학습자 버퍼 ·
            # 환경 쪽 구간을 그 좌석표에 맞춘다 (위 버퍼는 기본 좌석표로 잡혀 있었다)
            _replan(lg, vec, main_L, exps, eps)
            main_hi = lg.main_env_hi()
            rollout = args.n_steps * main_hi
        print(f"  좌석표: {lg.seat_line()}", flush=True)
        # 뷰어가 읽는 `pool_w.json` 을 **첫 이터 전에** 한 번 낸다 -- 안 그러면
        # 첫 스냅샷까지 상대 표의 "비중 목표/실제" 가 전부 `-` 다.
        lg.publish()
        print(f"  리그 좌석 {lg.seats}  블록 {lg.plan.block}  "
              f"구성원 {len(lg.members)}  "
              f"좌석 배정 {lg.seat_groups()}", flush=True)
        # 스냅샷 간격과 **그 대가**를 같이 찍는다.  좌석을 갈 때마다 도는 판이
        # 오염 표시되므로 전적에 남는 비율이 `1 - 판/간격` 이다.  이 줄이 없으면
        # 그 손실이 화면 어디에도 안 나온다 (실제로 0 % 인 채로 돌았다).
        _keep = max(0.0, 1.0 - _ep_it / max(1, lg.snap_every))
        print(f"  리그 스냅샷 간격 {lg.snap_every} 이터  판 하나 {_ep_it} 이터  "
              f"-> 전적에 남는 판 {_keep:.0%}"
              + ("   🔴 0 % 다 -- Elo 가 안 돈다" if _keep <= 0 else ""),
              flush=True)
        _np = sum(1 for m in lg.members if m.is_perm)
        print(f"  영구 사다리 " + (f"간격 {lg.perm_every} 이터  좌석 {lg.perm_seats}  "
                               f"구성원 {_np} / {_league.PERM_MAX}" if lg.perm_every > 0
                               else "끔 (--perm-every off)")
              + f"   고정 상대 좌석 ace {lg.ace_seats} · v2 {lg.anchor_seats} · "
              f"v1 {lg.v1_seats}"
              + (f"   라이벌 {len(set(m for m, _, _ in lg._rival_env))} 구성원 · 칸 {len(lg._rival_sub)} "
                 f"(칸 {lg._rival_subm} 행) · 묶음 {len(lg._rival_genv)}: "
                 + "  ".join(f"{(k[1][0] if k[1][0] != 'net' else 'v%s/%s' % (k[1][1], k[1][5]))}"
                             f"x{len(k[4])}" for k, _m, lo, hi in lg._rival_genv)
                 if lg._rival_env else "")
              + ("   룰베이스 봇 " + "  ".join(f"{lg.members[m].tag}[{(hi - lo) // lg.plan.block}]"
                                         for m, lo, hi in lg._script_env)
                 if lg._script_env else ""), flush=True)
    elif args.opponent == "self":
        vec.set_opponents([_snapshot(model)])
    starts = torch.zeros(learners[0].n, device=dev)
    learners[0].starts = starts
    #: 좌석 몰아주기 -- [지금 쉬는 착취자 집합, 그 집합이 연속으로 같은 이터 수] (`league.REPLAN_HOLD_IT`)
    _hold = [frozenset(lg.exp_rest) if lg is not None else frozenset(), 0]
    _test_rest = _test_rest_plan()
    t_roll = t_upd = t_exp = 0.0
    t0 = time.perf_counter()
    start_steps = model.num_timesteps
    #: 착취자마다 이번 프로세스가 시작할 때의 스텝.  `time/fps` 의 분자가 된다 --
    #: 이어받으면 `num_timesteps` 가 이미 커서 그것을 그대로 나누면 속도가 뻥튄다
    #: (Main 의 `start_steps` 가 같은 이유로 있다).
    exp_start_steps = {L.name: L.model.num_timesteps for L in exps}
    it = start_it

    wins: dict[str, int] = {}
    #: 플랜트가 만난 NaN/inf 누적.  `vec.take_nan_count()` 를 롤아웃마다 더한다.
    nan_total = 0
    if not vec.has_nan_probe:
        print("    NaN 계수기 없음 -- 동역학이 `full` 이 아니다 "
              "(`rollout/nan` 이 늘 0 이고 그것은 '안 깨졌다' 는 뜻이 아니다)",
              flush=True)

    if args.stagger:                         # 처음 시작 · 이어받기 둘 다 -- 이어받기도 `vec.reset` 이라 모든 판이 0 초부터다
        _stagger(vec, lg, args.seed + start_it)
    # 학습 중 제어 (`gpu/live_ctl.py`) -- 실행 폴더의 `live.json` 을 이터 경계마다 본다
    from gpu import live_ctl as _LC
    _LIVE = _LC.Live(run_dir)

    while model.num_timesteps - start_steps < args.steps:
        it += 1
        if _test_rest and lg is not None:
            for _nm, _a, _b in _test_rest:            # 시험용 (`AIRCOMBAT_TEST_REST`) -- 휴식 판정을 이터로 강제
                if _a <= it < _b and _nm in lg.exp_edge:
                    lg.exp_edge[_nm]["found"] = True
                if it == _b and _nm in lg.exp_edge:
                    lg.exp_edge[_nm]["found"] = False
        # 🔴 **학습 중 흡수 켜기 (11-26 사용자: "흡수할 때 재시작 말고 이어서")** -- 실행 폴더의 `absorb_request.txt`
        # (`<선생 zip>[:<이터 수>[:<시작 lambda>]]`, `--absorb` 와 같은 꼴) 를 읽고 지운 뒤 이 이터부터 새 일정을 건다.
        # 돌던 흡수가 있으면 닫고 바꾼다.  선생 순전파 · 버퍼는 아래 일정 블록이 연다 (롤아웃 그래프가 한 번 다시 뜬다).
        _abq = run_dir / "absorb_request.txt"
        if _abq.is_file():
            try:
                _abtxt = _abq.read_text(encoding="utf-8").strip()
                _abq.unlink()
                import absorb as _AB
                _sp = _AB.parse(_abtxt)
                _sp.start_it = it
                _sp.alt, _sp.alt_src = _AB.teacher_alt(_sp.teacher)
                if _sp.alt is None:
                    _sp.alt_src = "고도 조건 끔 -- " + _sp.alt_src
                if ABSORB is not None and ABSORB.on:
                    ABSORB.close()
                ABSORB = _AB.Absorb(_sp)
                try:
                    _md = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
                    _md["absorb"] = _sp.as_meta()
                    my_runlog.write_json(run_dir / "run.json", _md, indent=2)
                except (OSError, ValueError):
                    pass
                print(f"    흡수 요청 (학습 중, 이터 {it:,}): 선생 {_sp.teacher}  lambda {_sp.coef:g} -> 0, {_sp.iters} 이터",
                      flush=True)
            except Exception as _e:                      # 요청이 틀려도 학습은 죽이지 않는다
                print(f"    🔴 흡수 요청을 못 읽었다 ({_e}) -- 무시", flush=True)
        # 🔴 **학습 중 제어 (11-26 사용자: 교수님 봇 좌석을 "학습 중에 돼야 돼")** -- `live.json` 이 바뀌었으면 여기서 싣는다
        # (봇 좌석 · Main 엔트로피 계수 모드 · 흡수 고도 조건, `gpu/live_ctl.py` 머리말).  그래프 밖 · 다음 롤아웃 전.
        _live_apply(_LIVE, it, lg, vec, main_L, exps, eps, run_dir)
        _g = _LIVE.guard(model, it)          # 엔트로피 안전장치 (live.json 고정 계수 모드에서만)
        if _g:
            print(_g, flush=True)
        if ABSORB is not None:
            # 흡수 lambda (이터 단위 선형).  0 이 되면 선생 순전파 · 버퍼를 놓는다 -- 롤아웃 그래프가 한 번 다시 뜬다
            _c0 = ABSORB.spec.coef_at(it)
            if _c0 <= 0 and ABSORB.spec.ended_it is None and ABSORB.spec.finished(it):
                _absorb_end(run_dir, it, "일정", f"lambda 가 0 ({ABSORB.spec.iters} 이터)")
            ABSORB.coef_now = _c0
            if _c0 > 0 and not ABSORB.on:
                _msg = ABSORB.open(vec, model, main_L.lo, main_L.hi, args.n_steps)
                print(f"    흡수 켬 (이터 {it:,}, lambda {_c0:.3f}): " + _msg, flush=True)
            elif _c0 <= 0 and ABSORB.on:
                ABSORB.close()
                print(f"    흡수 끝 (이터 {it:,}) -- 선생 순전파 · 버퍼를 놓았다", flush=True)
        _it0 = time.perf_counter()
        model._current_progress_remaining = max(
            0.0, 1.0 - model.num_timesteps / max(1, model._total))
        if _run_lr is not None:              # `--ppo-file` 선형 학습률 -- 이 실행의 남은 비율
            _run_lr.p = max(0.0, 1.0 - (model.num_timesteps - start_steps) / max(1, args.steps))
        if _step_lr is not None:             # `--lr-decay` 계단 감쇠 (스텝 간격이면 Main 누적 스텝으로 센다)
            _step_lr.it = (int(model.num_timesteps) + 1) if _lr_by_steps else it
        if _ent_dec is not None and not getattr(model, "_live_ent", False):   # `--ent-decay` 계단 감쇠 (live.json 이 잡으면 멈춤)
            model.ent_coef = _LM.step_decay((int(model.num_timesteps) + 1) if _ent_by_steps else it, *_ent_dec)
            if args.exp_ent_decay:           # 착취자도 같은 계수 (11-26 사용자: 목표 제어로 착취자 행동이 왔다 갔다 한다)
                for L in exps:
                    L.model._ent_fixed = True
                    L.model.ent_coef = model.ent_coef
        for L in exps:
            L.model._current_progress_remaining = \
                model._current_progress_remaining

        # 보상 파일(`my_reward.yaml` · `my_exploiters.yaml`)이 바뀌었으면 여기서 반영한다
        # -- 롤아웃 경계라 그래프 밖이고, 가중치는 제자리로만 바뀐다 (`BlendedReward`).
        # 파일을 잘못 고쳐도(오타 · YAML 문법) 학습을 죽이지 않는다 -- 경고만 찍고 지금
        # 가중치를 유지한다.  파일을 다시 저장하면 그때 다시 읽는다.
        if hasattr(vec.rw, "refresh"):
            try:
                _ch = vec.rw.refresh()
            except Exception as _e:                  # noqa: BLE001 -- 무엇이든 경고로
                print(f"    ⚠ 보상 파일을 못 읽었다 -- 이전 가중치 유지: {_e}", flush=True)
                _ch = []
            if _ch:
                print(f"    보상 가중치 갱신 (이터 {it:,}): " + ", ".join(_ch), flush=True)

        _sync(dev)
        a = time.perf_counter()
        # 🔴 11-29: 학습자가 Main 하나여도 (착취자 끔) 스텝 그래프 경로 (`collect_multi`) 로 -- 옛 `collect` 는 스텝 그래프 ·
        # 상대 옆 스트림 · 생성 커널이 다 꺼진 길이었다.  끄기 `AIRCOMBAT_SINGLE_GRAPH=0`.
        if len(learners) > 1 or (dev == "cuda" and os.environ.get("AIRCOMBAT_SINGLE_GRAPH", "1") != "0"):
            # 0 석 (빈 구간) 으로 쉬는 착취자는 롤아웃에서 뺀다 -- 쉬는 착취자 수별 학습자 묶음마다 그래프가 따로 남는다
            done = collect_multi(vec, [L for L in learners if L.n > 0], acts_all)
            if not getattr(vec, "_head_checked", True):
                vec._head_checked = True
                _head_check(vec, lg, learners)
            starts = learners[0].starts
        else:
            starts, done = collect(vec, model, buf, starts)
        _sync(dev)
        b = time.perf_counter()
        model.num_timesteps += rollout
        if model.policy.mlp_extractor.value_net is model.policy.mlp_extractor.policy_net:
            _vgrad_t(model.device)
            _vg = _vgrad_update(it)
            if it % 50 == 0:
                print(f"    공유 몸통 가치 기울기 배수 {_vg:.4f}", flush=True)
        if os.environ.get("AIRCOMBAT_VHEAD_FIT", "0") == "1" and getattr(model, "_vfit", None) is None:
            _vhead_accumulate(model, buf, run_dir)
        if getattr(model, "_vfit", None) is not None:
            # 공유 몸통 첫 롤아웃 -- 가치 머리를 옛 크리틱에 맞추고 이 롤아웃은 갱신 없이 버린다 (가치 칸이 맞기 전 값이라)
            _r2 = _shared_body_fit(model, buf)
            print(f"    공유 몸통: 가치 머리를 옛 크리틱에 맞춤 -- R^2 {_r2:.4f} (이 롤아웃은 갱신 없이 넘김)", flush=True)
            continue
        if os.environ.get("AIRCOMBAT_VDEBUG") and model.policy.mlp_extractor.value_net is model.policy.mlp_extractor.policy_net:
            with torch.no_grad():
                _p = model.policy; _mx = _p.mlp_extractor
                _o = buf.frames[buf.lag + buf.T // 2][:4096].float()
                _vp = _p.value_net(_mx.policy_net(_p.vf_features_extractor(_o))).reshape(-1)
                _vb = buf._values[buf.T // 2][:4096]
                _fz = getattr(_p, "_fused_v2", None)
                _vf = _fz.outputs(_o)[1].reshape(-1) if _fz is not None else _vp
                _rt = buf._returns[buf.T // 2][:4096]
                ev = lambda v: float(1 - (_rt - v).var() / _rt.var().clamp_min(1e-9))
                print(f"    [VDEBUG it {it}] 롤아웃 값 vs 파이썬 값 최대 차 {float((_vb - _vp).abs().max()):.4f}  융합 vs 파이썬 {float((_vf - _vp).abs().max()):.4f}  "
                      f"EV 롤아웃 {ev(_vb):.3f} 파이썬 {ev(_vp):.3f}", flush=True)
        if (os.environ.get("AIRCOMBAT_VHEAD_LS", "0") == "1"
                and model.policy.mlp_extractor.value_net is model.policy.mlp_extractor.policy_net):
            _e0, _e1 = _vhead_refit(model, buf, vec, main_hi)
            model.logger.record("train/vhead_ev_before", _e0)
            model.logger.record("train/vhead_ev_after", _e1)
            if it % 10 == 0:
                print(f"    가치 머리 다시 풀기: 예측률 {_e0:.3f} -> {_e1:.3f}", flush=True)
        if getattr(model, "_teacher", None) is not None:
            if getattr(model, "_teach_end", None) is None:
                model._teach_end = it + int(os.environ.get("AIRCOMBAT_TEACH_IT", str(int(_VG_SPEC[1] + _VG_SPEC[2]))))   # 기본 = 가치 기울기가 다 열릴 때까지
            _need = float(os.environ.get("AIRCOMBAT_TEACH_R2", "0.8"))
            if it >= model._teach_end and getattr(model, "_teach_r2", 0.0) < _need:
                model._teach_end = it + 100          # 11-29 사용자: 통합 크리틱이 선생을 따라잡을 때까지 (일치 R^2 >= 기준) 선생 구간 연장
                print(f"    크리틱 BC 연장 -- 일치 R^2 {getattr(model, '_teach_r2', 0.0):.4f} < {_need} -> 선생 끝 이터 {model._teach_end}", flush=True)
            if it < model._teach_end:
                _rep = it % 25 == 0 or it >= model._teach_end - 1
                _r = _teacher_targets(model, buf, vec, main_hi, report=_rep)
                if _r is not None:
                    model._teach_r2 = _r
                    print(f"    크리틱 BC (선생 = 옛 크리틱): 통합 크리틱 일치 R^2 {_r:.4f}  -- 선생 끝 이터 {model._teach_end}", flush=True)
            else:
                model._teacher = None
                print("    크리틱 BC 끝 -- 이제 통합 크리틱이 어드밴티지를 낸다", flush=True)
        # SB3 `train()` 대신 동기화를 걷어낸 우리 것을 부른다 (`train_step`).
        train_step(model, aux, args.kl_check)
        _sync(dev)
        c = time.perf_counter()
        # 착취자 갱신.  **Main 과 같은 코드**다 (`train_step` 도 `train_multi` 를
        # 부른다) -- 다른 것은 버퍼(= 자기 좌석의 경험)와 엔트로피 목표뿐이다.
        # Main 을 다 갱신한 **뒤**에 돌린다: 앞에 두면 착취자가 터졌을 때 Main 의
        # 이터가 통째로 날아간다.  넷을 **한 루프**로 돈다 -- 차례로 부르던 것과
        # 정책마다 같은 값이고 동기화만 1/4 이다 (`train_multi` 앞 주석).
        # 🔴 **착취자 휴식 (11-26 사용자)** -- 약점을 찾은 착취자 (`exp_edge.found`) 는 갱신을 멈추고 얼린다.  얼린 사본이 Main 상대 좌석에
        # 그대로 앉아 Main 이 그 약점을 메우는 것을 배우고, 그 사본 좌석 판으로 메워짐을 잰다 (`League.exp_gone_stat`) -- 메워지면
        # (조건 A) 또는 시간이 다 되면 (조건 B) 지금처럼 Main 가중치로 되돌아가 다시 배운다 (되돌리면 found 가 지워져 휴식이 풀린다).
        # 갱신을 건너뛴 만큼 이터가 빨라져 Main 이 같은 시간에 더 많이 배운다.
        # 좌석을 내놓고 쉬는 착취자 (`lg.exp_rest`, 좌석 몰아주기) 도 얼린 채다 -- 복귀했어도 좌석을 돌려받기 전 (다시 짜기는
        # 휴식 집합이 `REPLAN_HOLD_IT` 이터 연속 같아야 한다) 에는 2 ~ 4 석뿐이라 갱신하지 않는다 (갱신은 늘 제 좌석 전부로).
        _rest = {L.name for L in exps if lg is not None and (lg.exp_edge.get(L.name) or {}).get("found")}
        _frozen = _rest | (set(lg.exp_rest) if lg is not None else set())
        if MAIN_REST_EPOCHS:
            # 12-02 사용자 "쉬고 있을 때 Main 이 학습 더 하게 GPU 더 주고": 쉬는 착취자는 갱신을 건너뛰니 그 시간에 Main 이 같은 롤아웃을
            # 한 에폭 더 (메모리 그대로 -- 좌석을 넘기면 Main 버퍼가 커져 VRAM 상한을 넘었다, 12-02 13:26)
            _base_ep = getattr(model, "_base_n_epochs", None)
            if _base_ep is None:
                model._base_n_epochs = _base_ep = int(model.n_epochs)
            _ne = _base_ep + (MAIN_REST_EPOCHS if len(_frozen) >= MAIN_REST_MIN else 0)
            if _ne != int(model.n_epochs):
                model.n_epochs = _ne
                print(f"    Main 에폭 {_ne} (쉬는 착취자 {len(_frozen)} 명{' >= ' + str(MAIN_REST_MIN) if _ne > _base_ep else ''} -- "
                      f"아낀 갱신 시간을 Main 학습에)", flush=True)
        for L in exps:
            if L.name not in _frozen:
                L.model.num_timesteps += args.n_steps * L.n
            L.model.logger.record("rollout/resting", 1.0 if L.name in _frozen else 0.0)
        if _rest != getattr(train, "_rest_prev", set()):
            print(f"    착취자 휴식 (이터 {it:,}): {sorted(_rest) or '없음'} -- 약점을 찾아 얼림, 메워지거나 시간이 다 되면 다시 배운다", flush=True)
            train._rest_prev = set(_rest)
        _live = [L for L in exps if L.name not in _frozen]
        if _live:
            train_multi([(L.model, L.aux) for L in _live], args.kl_check)
        if N.normed(obs_version):
            # 관측 정규화 통계 -- **업데이트가 다 끝난 뒤, 다음 collect 전에**, 학습자마다
            # 제 롤아웃으로 한 번 (`my_network.update_obs_norm`).  얼린 상대는 제 스냅샷의
            # 통계를 그대로 쓴다 (`state_dict` 에 실린 버퍼).  쉬는 착취자도 얼린 채 둔다.
            # 학습자 전부를 CUDA 그래프 한 벌로 (`_NormGraph` -- 값은 eager 와 같다)
            _norm_graph([L for L in [main_L] + _live if L.n > 0])()
        for L in exps:
            if lg is not None:
                lg.exp_meta[L.name] = dict(
                    ent_coef=round(float(L.model.ent_coef), 5),
                    H=round(float(getattr(L.model, "_ent_true", 0.0)), 4),
                    ent_target=float(getattr(L.model, "_ent_target", 0.0)),
                    steps=int(L.model.num_timesteps))
            L.model.logger.record("time/iterations", it)
            L.model.logger.record("train/entropy_true",
                                  float(getattr(L.model, "_ent_true", 0.0)))
            # 🔴 **여기서 `dump` 하지 않는다** (2026-09-18).  착취자의 `rollout/*`
            # 는 `vec.drain_episodes()`/`lg.drain()` 뒤에야 나오는데 그것이 아래
            # 30 줄쯤 뒤다.  여기서 내리면 그 줄에는 `train/*` 넷만 남는다 --
            # 실제로 그래서 화면에 학습 내부 지표 넷만 떴다.  내리는 자리는
            # 아래 "착취자의 `rollout/*`" 블록 **한 곳뿐**이다.
        if exps:
            _sync(dev)
        d = time.perf_counter()
        t_exp += d - c
        t_roll += b - a
        t_upd += c - b

        rows, frames = vec.drain_episodes()
        n_ep, counts = eps.push(rows, frames, model.num_timesteps, it)
        # 🔴 **착취자 궤적은 여기서 따로 내린다** (2026-09-19).  같은 롤아웃
        # 경계이고, 돌려주는 수는 **Main 의 집계에 안 들어간다** (`push_exp`).
        # 안 부르면 `vec` 안의 착취자 버퍼가 롤아웃마다 쌓인다.
        eps.push_exp(*vec.drain_exp_episodes(), model.num_timesteps, it)

        # 🔴 **좌석별 전적을 여기서 내린다** (전에는 아래 진행 줄 *뒤*였다).
        # 여기가 유일한 GPU->CPU 동기화이고, 아래 `rollout/*` 와 진행 줄이 이
        # 숫자를 써야 하기 때문에 순서를 앞으로 당겼다.  이유는 바로 아래.
        got = lg.drain() if lg is not None else None
        seen = lg.take_outcomes() if lg is not None else None
        # 🔴 **착취자의 블록을 여기서 닫는다** -- 롤아웃 경계(호스트)다.
        # `drain()` 이 방금 내려받은 판수가 블록에 들어갔고, 블록이 찼으면
        # 그 시점 가중치 한 벌을 CPU 로 뜬다 (`exp_block_step`).  그래프
        # **안**에서 하면 `cudaErrorStreamCaptureInvalidated` 다.
        # 되돌려 주는 것은 "풀에 남겼다" 사건뿐이고, 그 줄은 리그가 직접 찍는다.
        if lg is not None and exps:
            lg.exp_block_step(exp_models)

        # 🔴 **결과 비율의 출처를 바꿨다.**
        #
        # `counts` 는 `--log-envs`(기본 1,024) **개의 환경**에서만 나온다.  그런데
        # 리그 좌석은 **연속 블록**이다 (`SeatPlan.env_seat` = `arange(n) // 블록`).
        # 지금 설정에서 블록이 65,472/48 = 1,364 이므로 기록 대상 환경 0~1,023 이
        # **전부 좌석 0 안에 있다** -- 즉 `rollout/*_rate` 가 **48 좌석 중 하나,
        # 상대 한 명의 승률**이었다.  롤아웃 전체의 비율이 아니다.
        #   환경 65,472 / 좌석 48 -> 블록 1,364 -> 기록되는 좌석  1 / 48
        #   환경 16,368 / 좌석 48 -> 블록   341 -> 기록되는 좌석  4 / 48
        # 진행 줄의 "판 1,024 ... 시간초과 100 %" 가 한 이터에 몰려 오고 나머지
        # 이터가 전부 "판 0" 이던 것도 같은 이유다 -- 좌석 0 의 판은 동기화돼 있다.
        #
        # (2026-09-18) 그 표본 자체도 좌석에 고르게 퍼지게 고쳤다 (`vec._spread`).
        # 그래도 **집계는 여전히 `take_outcomes()` 를 쓴다** -- 표본은 좌석당
        # 21 판이고 이쪽은 좌석당 1,364 판이라 모집단이 아니다.
        #
        # 리그가 있으면 `report`/`drain` 이 **환경 전부**를 좌석별로 이미 세고
        # 있으므로 그것으로 바꾼다 (오염 표시된 판만 빠진다).  리그가 없으면
        # 옛 경로 그대로다.
        # 🔴 **판수는 `league.OUT_COLS` 의 앞 넷만 더한다.**  뒤의 셋
        # (`dwin`/`dloss`/`draw`)은 `timeout` 을 가른 것이라 일곱 칸을 다 더하면
        # 시간초과를 두 번 세고 `n_ep` 가 부풀어 모든 비율이 같이 줄어든다.
        _n_of = lambda c: int(sum(c.get(k, 0) for k in OUTCOME_KEYS))  # noqa: E731
        if seen and _n_of(seen):
            counts = dict(seen)
            n_ep = _n_of(seen)
        for k, v in counts.items():
            wins[k] = wins.get(k, 0) + v

        # --- 착취자의 `rollout/*` (2026-09-18) --------------------------------
        #
        # 전에는 `progress_exp_*.json` 에 `train/*` 넷뿐이었다.  즉 착취자 셋이
        # **각자 다른 보상**(`league.PROFILES`)으로 배우는데 **그 보상이 먹는지
        # 볼 곡선이 하나도 없었다** -- 승률은 진행 줄과 상대 표에 한 시점 값으로만
        # 있고 시간 곡선이 아니다.
        #
        # 출처는 둘 다 **이미 있던 것**이다.  새로 세지 않는다:
        #   결과 4 종   `League.take_exp_outcomes()` -- `take_outcomes()` 와 같은
        #               `report()` 를 `exp_span` 으로 가른 것 (좌석 전부)
        #   리턴·길이   `GpuVec.take_exp_stats()` -- `ep_ret` 은 이미
        #               `BlendedReward` 가 **그 좌석 가중치**로 낸 보상의 누적이라
        #               🔴 **착취자 자신의 목적함수**다.  Main 것이 아니다.
        #
        # 🔴 **비율은 오염을 안 거른 수로 낸다** (2026-09-18 고침).  전에는 거른
        # 수(`take_exp_outcomes(raw=False)`)를 썼는데, 좌석을 갈 때
        # `vec.mark_tainted()` 가 전부 표시하고 그 표시는 **그 환경의 다음 판이
        # 끝날 때** 지워지므로, 판이 좌석 교체 간격(`snap_every`)에 가까우면
        # 환경마다 **첫 판만 끝나고 그 첫 판이 곧 표시된 판**이라 한 판도 안 남는다.
        # 실측(`runs/g0probe` 이터 4,918~4,978, 착취자마다 환경 6,820):
        #
        #     성향    끝난 판(`n_ep_ret`)   전적에 남던 판(`n_ep`)   비율
        #     press        24,534                 10,705            44 %
        #     drain        13,736                  3,703            27 %
        #     guard        13,614                     69           0.5 %
        #
        # 게다가 **수만 주는 것이 아니라 한쪽으로 쏠린다**: 살아남는 표본은 간격
        # 안에 두 번 끝난 판 = 짧은 판뿐이라 상한 4,000 스텝인 시간초과가 구조적으로
        # 빠진다.  그래서 `ep_len_mean 3,074` 인 롤아웃이 `died_rate 1.0` 으로
        # 찍혔다 -- 평균은 판 13,614 개에서, 비율은 그중 8 개에서 나온 수였다.
        # 거른 수도 **버리지 않고** `rollout/n_ep_clean` 으로 같이 남긴다 (Elo 와
        # 상성표가 실제로 몇 판을 먹었는지가 그 곡선이다).
        _exp_o = lg.take_exp_outcomes(raw=True) if lg is not None else {}
        _exp_oc = lg.take_exp_outcomes(raw=False) if lg is not None else {}
        _exp_alt = vec.take_exp_alt() if hasattr(vec, "take_exp_alt") else {}   # take_exp_stats 가 비우기 전에
        _exp_ep = vec.take_exp_stats()
        for L in exps:
            o = _exp_o.get(L.name)
            if o:
                # 🔴 `sum(o.values())` 가 아니다 -- 뒤의 셋은 `timeout` 을 가른
                # 것이라 다 더하면 시간초과를 두 번 센다 (`OUTCOME_KEYS`).
                ne = sum(o.get(k, 0) for k in OUTCOME_KEYS)
                dec = o["kill"] + o["died"]
                if ne:
                    # 판정승 · 판정패는 kill · died 의 부분집합 -- 격추 · 피격 칸에서 빼서 따로 그린다
                    L.model.logger.record("rollout/win_rate", (o["kill"] - o.get("dwin", 0)) / ne)
                    L.model.logger.record("rollout/died_rate", (o["died"] - o.get("dloss", 0)) / ne)
                    for k in ("timeout", "mutual"):
                        L.model.logger.record(f"rollout/{k}_rate", o[k] / ne)
                    for k in DECISION_KEYS:
                        if k in o:
                            L.model.logger.record(f"rollout/{k}_rate", o[k] / ne)
                    L.model.logger.record("rollout/n_ep", ne)
                    # 몇 좌석에서 나온 값인가.  Main 은 `lg.main_seats` 를 찍는다
                    # (`rollout/seats_seen` 바로 아래) -- 착취자는 자기 좌석 수다.
                    L.model.logger.record("rollout/seats_seen", lg.exp_span[L.name][1] - lg.exp_span[L.name][0])
                if dec:
                    L.model.logger.record("rollout/decided_win", o["kill"] / dec)
            oc = _exp_oc.get(L.name)
            if oc:
                # Elo·`exp_form`·착취자 리셋 판정이 실제로 먹는 판수다.  위
                # `n_ep` 보다 **한참 작으면 그 판정이 굶고 있다는 뜻**이다.
                L.model.logger.record(
                    "rollout/n_ep_clean",
                    sum(oc.get(k, 0) for k in OUTCOME_KEYS))
            rsum, lsum, cnt = _exp_ep.get(L.name) or (0.0, 0.0, 0.0)
            if cnt:
                L.model.logger.record("rollout/ep_rew_mean", rsum / cnt)
                L.model.logger.record("rollout/ep_len_mean", lsum / cnt)
                L.model.logger.record("rollout/n_ep_ret", int(cnt))
                _al = _exp_alt.get(L.name)
                if _al:
                    L.model.logger.record("rollout/min_alt_ft_mean", _al[0])
                    L.model.logger.record("rollout/max_alt_ft_mean", _al[1])
                    L.model.logger.record("rollout/mean_alt_ft", _al[2])
                    if _al[3] != float("inf"):
                        L.model.logger.record("rollout/min_alt_ft_low", _al[3])
                    if _al[4] != float("-inf"):
                        L.model.logger.record("rollout/max_alt_ft_high", _al[4])
                    L.model.logger.record("rollout/max_turn_dps_mean", _al[5])
                    L.model.logger.record("rollout/max_turn_dps_high", _al[6])
            # 속도.  Main 것을 베끼지 않는다 -- 착취자는 자기 좌석만큼만 스텝이
            # 오르므로 (`args.n_steps * L.n`) 숫자가 다르다.  같은 식, 자기 분자.
            L.model.logger.record(
                "time/fps",
                int((L.model.num_timesteps - exp_start_steps[L.name])
                    / max(1e-9, time.perf_counter() - t0)))
            L.model.logger.dump(step=L.model.num_timesteps)

        # --- 플랜트 NaN 계수기 (2026-09-18) ----------------------------------
        #
        # `autopilot.NMaxTable` 이 NaN/inf 입력을 세고 있었는데 **읽는 곳이 없었다**
        # (`grep -rn nan_count gpu/` 가 정의 한 줄뿐).  관측(`obs._finite`)과 보상이
        # NaN 을 걸러 주므로 플랜트 안의 NaN 은 **다른 어떤 곡선에도 안 보인다** --
        # 이 수가 유일한 눈이고, 0 이 아니면 물리 어딘가에서 상태가 깨졌다는 뜻이다.
        # (이터 225·4,570 의 `IndexKernel.cu:111` 크래시가 그것이었다.)
        #
        # 🔴 자리가 여기인 이유: `take_exp_stats()` 와 **같은 롤아웃 경계**다.
        # 그래프 안에서 읽으면 `.item()` 한 줄이 `cudaErrorStreamCaptureInvalidated` 다.
        _nan = vec.take_nan_count()
        nan_total += _nan
        model.logger.record("rollout/nan", int(_nan))
        model.logger.record("rollout/nan_total", int(nan_total))
        if _nan:
            # 곡선만으로는 눈에 안 띈다.  **첫 발과 그 뒤 드문드문**을 화면에 낸다.
            print(f"    🔴 플랜트 NaN/inf {_nan:,} 건 (이터 {it:,}, 누적 "
                  f"{nan_total:,}) -- `autopilot.NMaxTable` 입력이 깨졌다",
                  flush=True)

        if ABSORB is not None and ABSORB.on:
            # 일찍 떼기 (선생의 비행 성질을 얻었다 / 선생을 이긴다) -- 다음 이터부터 lambda 0
            _why = ABSORB.check(lg)
            if _why is not None:
                _absorb_end(run_dir, it + 1, *_why)
        el = time.perf_counter() - t0
        steps = model.num_timesteps - start_steps
        model.logger.record("time/total_timesteps", model.num_timesteps)
        model.logger.record("time/fps", int(steps / max(1e-9, el)))
        model.logger.record("time/iterations", it)
        model.logger.record("time/rollout_s", round(b - a, 4))
        model.logger.record("time/update_s", round(c - b, 4))
        # 이터 한 벌의 벽시계 (착취자 갱신·리그·기록까지)와 VRAM 최고치.  폭·에폭을
        # 바꿀 때 재는 두 숫자라 곡선에 남긴다 (2026-09-23, 관측 v2 신경망 측정).
        model.logger.record("time/iter_s", round(time.perf_counter() - _it0, 4))
        if dev == "cuda":
            model.logger.record("time/vram_alloc_gb",
                                round(torch.cuda.max_memory_allocated() / 2 ** 30, 3))
            model.logger.record("time/vram_reserved_gb",
                                round(torch.cuda.max_memory_reserved() / 2 ** 30, 3))
        if rows is not None and len(rows):
            # 보상·판 길이는 판 기록에서만 나온다 (`--log-envs` 환경뿐이다).
            # 그 표본은 이제 **좌석 48 개에 고르게** 퍼져 있다 (`vec._spread`) --
            # 전에는 앞에서 잘라 좌석 0 하나였다.  다만 판이 동기화돼 있어
            # "짧은 판이 몰려 온다" 는 편향은 그대로 남는다.
            col = {k: i for i, k in enumerate(EP_COLS)}
            model.logger.record("rollout/ep_rew_mean",
                                float(rows[:, col["reward"]].mean()))
            model.logger.record("rollout/ep_len_mean",
                                float(rows[:, col["steps"]].mean()))
            # 2026-11-19: 판마다 내 최저 고도 · 실제 최대 선회율 (뷰어 "고도 · 선회" 칸)
            model.logger.record("rollout/min_alt_ft_mean", float(rows[:, col["min_alt_ft"]].mean()))
            if ABSORB is not None:
                ABSORB.note_alt(float(rows[:, col["min_alt_ft"]].mean()))
            model.logger.record("rollout/min_alt_ft_low", float(rows[:, col["min_alt_ft"]].min()))
            model.logger.record("rollout/max_alt_ft_mean", float(rows[:, col["max_alt_ft"]].mean()))
            model.logger.record("rollout/max_alt_ft_high", float(rows[:, col["max_alt_ft"]].max()))
            model.logger.record("rollout/mean_alt_ft", float(rows[:, col["mean_alt_ft"]].mean()))
            model.logger.record("rollout/max_turn_dps_mean", float(rows[:, col["max_turn_dps"]].mean()))
            model.logger.record("rollout/max_turn_dps_high", float(rows[:, col["max_turn_dps"]].max()))
        if n_ep:
            # 결과 비율.  리그가 있으면 **환경 전부**(좌석 48 개)의 수치고,
            # 없으면 `--log-envs` 환경의 수치다.  어느 쪽이든
            # `episodes_*.jsonl` 로 세면 안 된다 -- 그 파일은 이터당
            # `--ep-per-iter` 줄로 잘리는데, 판이 동기화돼 있어 **시간초과는 한
            # 이터에 몰려 오고 격추는 이터마다 흩어져 온다.**  몰려 온 쪽만
            # 잘리므로 짧은 판(격추)이 통째로 과대표집된다.
            # 실측(2026-09-17, 이터 63~83): 진짜 격추가 1/1,026 = 0.1 % 인데
            # 기록 파일로 세면 8/15 = **53 %** 였다 (500 배).
            dec = counts["kill"] + counts["died"]
            # 판정승 · 판정패(`dwin` · `dloss`)는 kill · died 의 부분집합 (2026-11-19) -- 격추 · 피격 칸에서 빼서
            # 뷰어가 격추 / 판정승 / 무 / 판정패 / 피격 / 동시를 겹치지 않게 그린다.  decided_win 은 판정승 포함 승.
            model.logger.record("rollout/win_rate",
                                (counts["kill"] - counts.get("dwin", 0)) / max(1, n_ep))
            if dec:
                model.logger.record("rollout/decided_win",
                                    counts["kill"] / dec)
            model.logger.record("rollout/died_rate",
                                (counts["died"] - counts.get("dloss", 0)) / max(1, n_ep))
            for k in ("timeout", "mutual"):
                model.logger.record(f"rollout/{k}_rate", counts[k] / max(1, n_ep))
            # 🔴 **시간초과를 가른 셋** (2026-09-18).  `rollout/timeout_rate` 는
            # 그대로 남긴다 -- 셋의 합이 곧 그 값이라 곡선에 같이 그리면 같은
            # 판을 두 번 그리는 셈이지만, (1) 옛 실행에는 이 셋이 없어 뷰어가
            # 기댈 곳이 필요하고 (2) 항등식을 `progress.json` 만 보고 검산할 수
            # 있어야 한다.  **그리지 않고 남긴다** (`viewer/static/app.js` 의
            # `split`).  리그가 없으면 이 셋이 아예 안 들어온다 (판 기록 경로).
            for k in DECISION_KEYS:
                if k in counts:
                    model.logger.record(f"rollout/{k}_rate",
                                        counts[k] / max(1, n_ep))
            model.logger.record("rollout/n_ep", n_ep)
            # 이 비율이 **몇 좌석에서 나왔는가.**  1 이면 상대 한 명의 승률이다.
            # 🔴 `lg.seats` 가 아니라 `lg.main_seats` 다 -- 착취자 좌석의 판은
            # `take_outcomes()` 에 안 들어간다 (좌석 0 이 Main 이 아니다).
            model.logger.record("rollout/seats_seen",
                                lg.main_seats if seen else
                                (min(lg.main_seats, vec.log_seats)
                                 if lg is not None else vec.log_seats))
        model.logger.dump(step=model.num_timesteps)

        if it % args.report == 0:
            # 🔴 `sum(wins.values())` 가 아니다 -- `dwin`/`dloss`/`draw` 는
            # `timeout` 을 가른 것이라 다 더하면 시간초과가 두 번 들어간다.
            n = sum(wins.get(k, 0) for k in OUTCOME_KEYS)
            tot = max(1, n)
            # 시간초과 뒤에 그 판정 내역을 괄호로 붙인다.  비율의 분모는 위와
            # 같은 판수라, 괄호 안의 셋을 더하면 앞의 시간초과가 된다.
            _dw, _dl, _dr = (wins.get(k, 0) for k in DECISION_KEYS)
            _dec = (f"(판정 +{_dw / tot:.1%} / -{_dl / tot:.1%} / 무 {_dr / tot:.1%})"
                    if (_dw or _dl or _dr) else "")
            print(f"  {model.num_timesteps:>12,} steps  it {it:>4}  "
                  f"{steps / max(1e-9, el):8,.0f}/s  "
                  # 🔴 롤아웃은 **배치 전부**를 굴린다 (착취자 좌석 포함) --
                  # Main 의 스텝 수(`rollout`)로 나누면 엔진 처리량을 낮게 읽는다.
                  # 업데이트는 Main 의 표본만 도므로 그쪽은 `rollout` 이 맞다.
                  f"(롤아웃 {args.n_steps * vec.n / max(1e-9, b - a):9,.0f}/s, "
                  f"업데이트 {rollout / max(1e-9, c - b):9,.0f}/s"
                  + (f", 착취자갱신 {sum(args.n_steps * L.n for L in exps) / max(1e-9, d - c):9,.0f}/s"
                     if exps else "") + ")  "
                  f"판 {n:>6,}  승 {wins.get('kill', 0) / tot:5.1%} "
                  f"패 {wins.get('died', 0) / tot:5.1%} "
                  f"동시 {wins.get('mutual', 0) / tot:5.1%} "
                  f"시간초과 {wins.get('timeout', 0) / tot:5.1%} {_dec}  "
                  f"H {getattr(model, '_ent_true', 0.0):.3f} "
                  f"ent_coef {model.ent_coef:.4f}"
                  + ("" if aux is None else
                     f" aux {getattr(model, '_aux_loss', 0.0):.3f}")
                  + (f"  흡수 lambda {ABSORB.last['coef']:.3f} KL {ABSORB.last['kl']:.3f} "
                     f"일치 {ABSORB.last['agree']:.1%} 기울기비 {ABSORB.last['grad']:.2f}"
                     + ("" if "route" not in ABSORB.last else " (출발별 일치 " + " · ".join(
                         f"{nm} {ag:.0%}" for nm, (_k, ag) in zip(("나란히", "쫓음", "쫓김", "정면"), ABSORB.last["route"])) + ")")
                     if ABSORB is not None and ABSORB.last["coef"] > 0 else ""),
                  flush=True)
            if exps and lg is not None:
                # 🔴 **착취자가 Main 을 몇 % 로 이기는가** -- 이 줄이 이 기능의 답이다.
                # 누적(`exp_rec`)과 최근 창을 같이 찍는다.  누적만 보면 초반의
                # 약한 착취자가 영원히 숫자를 눌러 앉히고, 최근만 보면 표본이 얇다.
                # 🔴 **기준선을 같이 찍는다.**  좌석이 대칭이 아니라 (ABEAM
                # `swap_p` 0.7) 좌석 0 은 자기 사본에게도 0.24 밖에 못 낸다 --
                # 기준선 없이 "착취자 35 %" 만 찍으면 "지고 있네" 로 읽힌다.
                # 🔴 **우위와 상태를 같이 적는다.**  점수율만 적으면 "67 % 니까
                # 이긴다" 로 읽히는데, 기준선이 0.677 이면 그것은 지고 있는 수다
                # (실측 이터 4500).  찾기 판정이 보는 값이 바로 이 우위이고, 찾은 뒤 메워짐 판정이 보는
                # Main 쪽 사본 우위는 상태 문구 (`exp_state_label`) 에 같이 나간다 -- 화면과 판정이 **같은 숫자**를 봐야 한다.
                _b = lg.exp_baseline()
                _lab = _league.exp_labels()
                print("       착취자 " + "   ".join(
                    f"{_lab.get(nm, nm)} {_pct(lg.exp_stat(nm)['recent']['rate'])}"
                    f"(최근 {lg.exp_stat(nm)['recent']['n']:,.0f}판, "
                    f"누적 {_pct(lg.exp_stat(nm)['rate'])}/"
                    f"{lg.exp_stat(nm)['n']:,.0f}판, 우위 "
                    + (f"{lg.exp_edge_stat(nm, _b)['edge']:+.1%}"
                       if lg.exp_edge_stat(nm, _b) else "-")
                    + f", {lg.exp_state_label(nm)}) "
                    f"H {(lg.exp_meta.get(nm) or {}).get('H', 0.0):.2f}"
                    for nm in lg.exp_names)
                    + (f"   [기준선 {_pct(_b['rate'])} = 같은 좌석의 Main "
                       f"({_b['tag']} 상대, {_b['n']:,.0f}판)]" if _b else
                       "   [기준선 아직 없음]"), flush=True)
            wins.clear()

        if lg is not None:
            # 좌석별 전적은 **위에서 이미 내렸다** (`lg.drain()`) -- `rollout/*` 가
            # 그 숫자를 쓰기 때문이다.  여기서는 기록과 스냅샷·사이클만 맡는다.
            # 좌석이 갈리면 도는 판을 오염으로 표시해 다음 전적에서 뺀다.
            if got:
                # 🔴 11-29: 라이벌이 2,000 개라 상대마다 적으면 progress.json 한 줄이 78 KB (시간당 150 MB) --
                # 라이벌은 합계 한 칸 (`league/rival_all`) 으로, 나머지는 그대로.  개별 전적은 league.json `form`.
                _ra = [0.0, 0.0]
                for k, v in got.items():
                    if str(k).startswith("rival_"):
                        _ra[0] += float(v[0]); _ra[1] += float(v[1])
                        continue
                    model.logger.record(f"league/{k}", v)
                if _ra[1] > 0:
                    model.logger.record("league/rival_all", _ra)
                # 전적이 바뀌면 Elo 가 움직이고 Elo 가 좌석 비중을 정한다 --
                # `my_selfplay.Pool` 이 판마다 내는 것과 같은 자리다.
                # 수백 바이트짜리 쓰기라 이터당 한 번이면 비용이 없다.
                # 🔴 11-29: 라이벌 2,000 개라 2.6 MB (이터당 ~50 ms) -- 5 이터마다
                if it % 5 == 0:
                    lg.publish()
            # 착취자 전적은 **`league/*` 와 다른 이름**으로 찍는다 -- 뷰어가
            # `league/*` 의 합을 "Main 이 실제로 만난 비중" 의 분모로 쓰는데
            # (`app.js metWindow`), 착취자 좌석의 판은 Main 이 만난 판이 아니다.
            for nm, v in (getattr(lg, "_last_exp", None) or {}).items():
                model.logger.record(f"exploiter/{nm}", v)
            if exps and not got:
                lg.publish()               # 착취자 숫자는 매 이터 화면에 나가야 한다
            ev = lg.on_iter(it, model, exploiters=exp_models)
            if ev:
                print(f"    리그 {ev}", flush=True)
                # 상대가 바뀐 좌석의 판만 오염 표시 (2026-09-29, `league.League.taint_mask`) --
                # 같은 상대가 남은 좌석(ace · 고정 정책 · 자리를 지킨 스냅샷)의 판은 살린다.
                vec.mark_tainted(lg.taint_mask(vec.device))
            # 🔴 **착취자를 Main 가중치로 되돌린다** (`ME-EIE`).  옛 Main 의 약점을
            # 계속 파는 것은 뜻이 없다 -- 판정하려는 것이 "지금 Main 에 약점이
            # 있나" 이므로 출발점도 지금 Main 이어야 한다.
            #
            # 🔴 **2026-09-18: 시계가 아니라 조건으로 판정한다.**  전에는 셋을
            # 한꺼번에 500 이터마다 되돌렸고 **약점을 돌파했는지를 아예 안 봤다.**
            # 이제 `League.exp_reset_due` 가 착취자마다 따로 묻는다:
            #
            #   조건 A  우위(= 점수율 - 기준선)가 메워졌다  -> "새 약점을 찾아라"
            #   조건 B  `--exp-reset` 이터가 지났다 (안전장치.  우위가 음수라
            #           조건 A 에 영원히 안 걸리는 착취자는 여기로만 걸린다)
            #
            # 근거와 문턱은 `league.EXPLOITER_RESET_IT` 아래 주석에 있다.
            # 🔴 **이유를 반드시 남긴다** -- `exp_did_reset` 이 `pool_w.json` 의
            # `exp.<이름>.last_reset` 에 적고, 아래 줄이 진행 로그에 적는다.
            if exps:
                _hit = []
                for L in exps:
                    _due = lg.exp_reset_due(L.name, args.exp_reset)
                    if _due is None:
                        continue
                    if _keep_own(L):
                        # 출력층 착취자 (11-30 사용자 "메인 복사가 아니라 자기 자신 체크포인트") -- Main 으로 안 되돌린다.
                        # 측정 주기 (전적 창 · 찾음 · 휴식) 만 새로 시작하고 가중치 · 엔트로피 계수는 자기 것 그대로
                        _hit.append((L.name, dict(lg.exp_did_reset(L.name, _due), own=True)))
                        continue
                    _load_main_into(L, model)
                    L.model.ent_coef = float(model.ent_coef)
                    _hit.append((L.name, lg.exp_did_reset(L.name, _due)))
                if _hit:
                    lg.set_main_sd(model)
                    lg.bind_actors()
                    vec.mark_tainted()
                    for _nm, _r in _hit:
                        _e = _r.get("edge")
                        _pk = _r.get("peak")
                        print(f"    착취자 {_nm} " + ("새 주기 (자기 가중치 그대로, Main 으로 안 되돌림) " if _r.get("own") else "을 Main 가중치로 되돌렸다 ") +
                              f"(이터 {it}) -- {_r.get('label')}"
                              + (f", 우위 {_e:+.1%}" if _e is not None else "")
                              + (f" (Main 쪽 사본 {_r['n']:,.0f}판)" if _r.get("found_it") is not None
                                 and _r.get("n") is not None else "")
                              + (f", 최대 우위 {_pk:+.1%}@{_r.get('peak_it')}"
                                 if _pk is not None else "")
                              + (f", {_r.get('held')} 이터 연속 확인"
                                 if _r.get("held") else "")
                              + (f", 마지막 리셋에서 {_r.get('since')} 이터"
                                 if _r.get("since") else ""), flush=True)
            # 🔴 **좌석 몰아주기 (11-26 사용자: "쉬는 동안 그 좌석을 Main 학습에 몰아줘서")** -- docs/착취자_휴식과_좌석_재배분.md 3 절.
            # 쉬는 착취자 (`found`) 집합이 `REPLAN_HOLD_IT` 이터 연속 같고 지금 좌석표와 다르면 이 자리 (갱신 뒤 · 다음 롤아웃 전)
            # 에서 다시 짠다: 쉬는 착취자는 `REST_SEATS` 석만 남기고 나머지를 Main 에, 복귀하면 제 좌석으로.
            # 흡수 중 (흡수 버퍼가 Main 구간 크기로 잡혀 있다) 에는 미룬다.
            if exps:
                _want = frozenset(nm for nm in lg.exp_names if (lg.exp_edge.get(nm) or {}).get("found"))
                _hold = [_want, _hold[1] + 1] if _want == _hold[0] else [_want, 1]
                _busy = ABSORB is not None and ABSORB.on
                if _hold[1] >= _league.REPLAN_HOLD_IT and _want != lg.exp_rest and not _busy:
                    _t_rp = time.perf_counter()
                    _old_rest = sorted(lg.exp_rest)
                    lg.set_exp_rest(_want)
                    _chg = _replan(lg, vec, main_L, exps, eps)
                    main_hi = lg.main_env_hi()
                    rollout = args.n_steps * main_hi
                    _sync(dev)
                    _t_rp = time.perf_counter() - _t_rp
                    print(f"    좌석표 다시 짬 (이터 {it:,}, 쉬는 착취자 {_old_rest or '없음'} -> {sorted(_want) or '없음'}, "
                          f"{_t_rp:.2f} s, 버퍼 새로 {len(_chg)}): {lg.seat_line()}", flush=True)
                    lg.save()
        elif args.opponent == "self" and it % args.snapshot_every == 0:
            pool = list(vec.foe_pols)[-(args.slots - 1):] if args.slots > 1 else []
            vec.set_opponents(pool + [_snapshot(model)])

        if it % args.save_every == 0:
            _save(model, run_dir, it)
            _save_exploiters(exps, run_dir)

        # `my_run.py --until HH:MM` 이 심어 둔 마감 시각.  CPU 경로는
        # `my_resume` 가 보는데 이쪽은 그 모듈을 안 쓰므로 여기서 직접 본다.
        # **이터 경계에서만** 본다 -- 롤아웃 중간에 끊으면 그 판의 경험이 버려진다.
        if _past_deadline():
            print(f"\n  --until 시각이 됐다 -- 이터 {it} 에서 저장하고 끝낸다",
                  flush=True)
            break

    _save(model, run_dir, it)
    _save_exploiters(exps, run_dir)
    el = time.perf_counter() - t0
    steps = model.num_timesteps - start_steps
    print(f"\n  끝. {steps:,} 스텝 / {el:.1f} s = {steps / el:,.0f} steps/s")
    print(f"  롤아웃 {t_roll:.1f} s ({t_roll / el:.0%})   "
          f"Main 갱신 {t_upd:.1f} s ({t_upd / el:.0%})   "
          + (f"착취자 갱신 {t_exp:.1f} s ({t_exp / el:.0%})   " if exps else "")
          + f"기타 {el - t_roll - t_upd - t_exp:.1f} s")
    if exps and lg is not None:
        _b = lg.exp_baseline()
        print("  착취자 대 Main -- " + " / ".join(
            f"{nm} {_pct(lg.exp_stat(nm)['rate'])} "
            f"({lg.exp_stat(nm)['n']:,.0f} 판, 격추 "
            f"{_pct(lg.exp_stat(nm)['kill_rate'])})" for nm in lg.exp_names))
        # 🔴 마지막 리셋의 **이유**.  "약점이 메워져서" 인지 "시간이 다 돼서"
        # 인지 구분이 안 되면 다음 사람이 이 실행을 읽을 수 없다.
        for nm in lg.exp_names:
            _r = lg.exp_reset_log.get(nm)
            print(f"    {nm} -- {lg.exp_state_label(nm)}"
                  + (f",  마지막 리셋 이터 {_r.get('it')} ({_r.get('label')})"
                     if _r else ",  이 실행에서 되돌린 적 없다"))
        print("  기준선 -- " + (f"{_pct(_b['rate'])} "
              f"(같은 좌석에서 Main 자신이 {_b['tag']} 상대로 내는 점수, "
              f"{_b['n']:,.0f} 판).  좌석이 대칭이 아니라 50 % 가 아니다"
              if _b else "아직 없다"))
    print(f"  판 {eps.n:,} 개 기록   {run_dir}")
    return 0


def _pct(v) -> str:
    return "-" if v is None else f"{float(v):.1%}"


def _exploiter_names(args) -> tuple:
    """`--exploiters` -> 성향 이름 튜플.  **모르는 이름이면 소리 내어 죽는다.**

    조용히 건너뛰면 착취자가 하나 없는 채로 도는데, 좌석은 그만큼 비고 화면에는
    아무것도 안 적힌다 -- 반나절 뒤에야 알게 되는 종류의 고장이다.
    """
    import league as _L
    names = tuple(s.strip() for s in str(args.exploiters or "").split(",")
                  if s.strip())
    bad = [n for n in names if n not in _L.PROFILES]
    if bad:
        raise SystemExit(f"\n모르는 착취자 성향 {bad} -- 쓸 수 있는 것은 "
                         f"{sorted(_L.PROFILES)} 다.\n")
    if len(set(names)) != len(names):
        raise SystemExit(f"\n착취자 성향이 겹친다: {names}\n")
    return names


#: 착취자 전부 Main 으로 안 되돌림 (12-01 사용자 "착취자들도 학습량이 장난이 아닌데 그대로 쭉 발전시키면 어떻게 될지,
#: 교체할 때 다시 메인으로 하지 말고") -- `AIRCOMBAT_EXP_KEEP_OWN=1` 또는 live.json `exp_keep_own`
EXP_KEEP_OWN = os.environ.get("AIRCOMBAT_EXP_KEEP_OWN", "0") == "1"


def _keep_own(L) -> bool:
    """Main 의 사본이 아니라 자기 체크포인트로만 이어 배우는 착취자인가 -- 되돌리기 때 Main 가중치를 안 싣고 측정 주기만 새로.
    출력층 착취자 (`gpu/exp_heads.py`) 는 늘 (11-30), 나머지는 `EXP_KEEP_OWN` 이면 (12-01)."""
    import exp_heads as XH
    return EXP_KEEP_OWN or XH.has(L.name)


def _load_main_into(L, model) -> None:
    """착취자 `L` 을 지금 Main 가중치로 (`ME-EIE`).  출력층이 다른 착취자는 머리만 자기 격자로 옮긴다 (`gpu/exp_heads.py`)."""
    import exp_heads as XH
    if XH.has(L.name):
        L.model.policy.load_state_dict(XH.transfer(model.policy.state_dict(), L.model.policy.state_dict(), L.name))
    else:
        L.model.policy.load_state_dict(model.policy.state_dict())


def _save_exploiters(exps: list, run_dir: Path) -> None:
    """착취자 체크포인트.  Main 과 같은 방식(임시 파일 -> `os.replace`)이다."""
    for L in exps:
        tmp = run_dir / f"exp_{L.name}.zip.tmp"
        L.model.save(str(tmp))
        tmp.replace(run_dir / f"exp_{L.name}.zip")


def _snapshot(model):
    """지금 정책을 얼려 복제한다.  상대 좌석이 쓴다.

    `deepcopy(model.policy)` 로 하지 않는다.  정책에는 옵티마이저와, 이 파일이
    끼운 후크(잠재 벡터 캐시 · 패치된 `evaluate_actions`)가 딸려 있어서, 학습이
    한 번이라도 돌면 거기 **비-leaf 텐서**가 남고 deepcopy 가 거부한다
    (`Only Tensors created explicitly by the user ... support the deepcopy protocol`).
    구조를 새로 세우고 `state_dict` 만 얹으면 그 길이 아예 없다 --
    `my_network.blank_policy` 가 CPU 셀프플레이 워커에서 하는 것과 같은 방식이다.
    """
    p = N.blank_policy(model.observation_space, model.action_space,
                       str(model.device), version=N.version_of(model))
    p.load_state_dict(model.policy.state_dict())
    p.set_training_mode(False)
    for q in p.parameters():
        q.requires_grad_(False)
    return p


#: `my_run.py --until HH:MM` 이 심는 환경변수.  `my_resume.DEADLINE_ENV` 와 같은 이름을
#: 쓴다 -- 두 경로가 같은 런처를 타므로 이름이 갈리면 한쪽만 조용히 안 멈춘다.
DEADLINE_ENV = "AIRCOMBAT_DEADLINE"


def _past_deadline() -> bool:
    """`--until` 시각이 지났나.  변수가 없거나 망가졌으면 False."""
    raw = os.environ.get(DEADLINE_ENV)
    if not raw:
        return False
    try:
        return time.time() >= float(raw)
    except ValueError:
        return False


def _resume_it(run_dir: Path, last: dict) -> int:
    """이어받을 이터 번호.  **두 곳을 보고 큰 쪽을 쓴다 -- 자가치유다.**

    🔴 전에는 스텝만 이어받고 `it` 은 0 부터 다시 셌다.  실측으로 한 실행의
    `progress.json` 에서 이터가 225 -> 1, 31 -> 1, 19 -> 1 로 **세 번** 되돌아갔다.

    **왜 치명적인가 -- 간격이 전부 `it % N == 0` 꼴이다:**

        스냅샷 간격(하한 `league.SNAPSHOT_EVERY_IT` 25, 기본 설정 실효 63)
          ->  63 이터 전에 끊기면 스냅샷이 **영영 안 찍힌다**
        CYCLE_ITERS       500  ->  사이클이 한 번도 안 돌아 Nash 후보 편입이 멈춘다
        SAVE_EVERY_IT / REPLAY_EVERY_IT 도 같다

    리그 구성원이 3 명에서 안 늘고 `nash`/`cand` 좌석이 영원히 비어 있던 것이 이것과
    겹쳐 있었다.  **배선을 고쳐도 사이클이 안 돌면 여전히 안 채워진다.**  뷰어 x 축도
    같은 번호가 여러 번 나와 그래프가 뒤로 감겼다.

    ## 왜 한 곳만 보면 안 되나

    `last.json` 의 `iters` 는 `_save` 가 쓰지만 **마지막 저장 이후의 이터는 빠진다**
    (죽으면 최대 `SAVE_EVERY_IT` 만큼).  그리고 옛 기록에는 그 칸이 아예 없거나,
    이 버그가 있던 시절이라 **작게** 적혀 있다.

    `progress.json` 은 **한 줄이 한 이터**라 줄 수가 곧 누적 이터다.  이쪽이 더 촘촘하고
    옛 기록에도 있다.  다만 판정이 빠진 이터는 줄이 없을 수 있다.

    그래서 **둘 중 큰 쪽**을 쓴다.  한쪽이 없거나 망가져도 다른 쪽이 받는다.
    이터를 **뒤로 돌리는 것만은 절대 없어야 한다** -- 그것이 위 간격들을 리셋한다.
    """
    saved = int(last.get("iters") or 0)
    lines = 0
    f = run_dir / "progress.json"
    if f.exists():
        try:
            with f.open("rb") as fh:
                lines = sum(1 for line in fh if line.strip())
        except OSError:
            pass
    got = max(saved, lines)
    if got != saved:
        print(f"    (이터 보정: last.json {saved:,} -> progress.json {lines:,})",
              flush=True)
    return got


def _save(model, run_dir: Path, it: int) -> None:
    tmp = run_dir / "last.zip.tmp"
    model.save(str(tmp))
    tmp.replace(run_dir / "last.zip")
    side = getattr(model.policy, "_side", None)
    if side is not None:                     # 크리틱 전용 신경망은 정책 zip 밖 -- 따로 남긴다 (`_attach_side_critic`)
        torch.save(side.state_dict(), side.file)
    my_runlog.write_json(run_dir / "last.json",
                         dict(steps=int(model.num_timesteps), iters=it,
                              ent_coef=float(model.ent_coef),
                              time=time.strftime("%Y-%m-%d %H:%M:%S")), indent=2)


@torch.no_grad()
def _replan(lg, vec, main_L, exps, eps=None, force: bool = False) -> list:
    """좌석 몰아주기 (docs/착취자_휴식과_좌석_재배분.md 3 절) -- 리그 좌석 경계 (`League.set_exp_rest` · `_seat_geom`) 에
    학습자 · 환경 쪽을 맞춘다.  **이터 경계 (갱신 뒤 · 다음 롤아웃 전, 그래프 밖) 에서만** 부른다.

    - 리그: `seat_plan` -> `bind_actors`.
    - 구간이 바뀐 학습자만 버퍼를 새로 (`_GpuBuffer`) -- aux 머리 · 옵티마이저는 그대로 두고 새 버퍼만 가리킨다
      (`aux.buf`).  `L.lo, L.hi, L.starts` 갱신 (`starts` = 그 환경들의 마지막 done -- 어느 학습자가 몰았든 같은 값).
      프레임 스택 앞칸 (`lag`) 은 옛 버퍼들의 꼬리를 이어 붙여 새 구간만큼 옮긴다.
    - 환경 쪽 구간 텐서 · 보상 가중치는 **제자리** (`GpuVec.respan_exp`).
    - 옛 롤아웃 · 끝 · 정규화 그래프와 갱신 슬롯을 지우고 (다음 롤아웃 첫 스텝 · 다음 갱신에서 새로 뜬다) 캐시를
      비운다 -- Main 버퍼가 커지므로 옛 크기의 빈 블록을 쥐고 있으면 VRAM 최대치가 그만큼 오른다.
    - 바뀐 구간 (옛 · 새) 의 진행 중 판은 오염 표시 -- 리그 전적에서 빠진다 (학습 데이터로는 멀쩡하다).

    `force` 는 자체 검사용 -- 구간이 그대로여도 전부 새로 만든다.  돌려주는 것은 버퍼를 새로 만든 학습자 목록.
    """
    # 새로 쉬는 착취자 -- Main 쪽 사본을 얼린 가중치로 (`League.publish_exploiter`, 쉬는 동안 우위를 그 판으로 잰다)
    for L in exps:
        if L.name in lg.exp_rest and L.name not in lg._rest_pub:
            lg.publish_exploiter(L.name, L.model)
    lg._rest_pub = set(lg.exp_rest)
    lg.seat_plan()
    lg.bind_actors()
    want = {id(main_L): (0, lg.main_env_hi())}
    for L in exps:
        want[id(L)] = lg.exp_env_span(L.name)
    allL = [main_L] + list(exps)
    if exps:
        vec.respan_exp(lg.exp_spans_env())
        if eps is not None:
            eps.respan_exp(vec)
    changed = [L for L in allL if force or (L.lo, L.hi) != tuple(want[id(L)])]
    if not changed:
        return []
    dev = vec.device
    mask = torch.zeros(vec.n, dtype=torch.bool, device=dev)
    for L in changed:
        lo, hi = want[id(L)]
        mask[L.lo:L.hi] = True
        mask[lo:hi] = True
    lag = changed[0].buf.lag
    tail = None
    if lag:
        order = sorted(allL, key=lambda L: L.lo)
        tail = (torch.cat([L.buf.frames[L.buf.T:] for L in order], 1),
                torch.cat([L.buf.starts_ext[L.buf.T:] for L in order], 1))
    spec = {id(L): (L.buf.T, L.buf.D, L.buf.gamma, L.buf.gae_lambda, L.buf.states is not None, L.buf.lag + 1,
                    L.buf.aux_v2, L.buf.cont) for L in changed}
    # 옛 그래프 · 갱신 슬롯 · 버퍼를 먼저 놓는다 (새 버퍼와 옛 버퍼가 같이 살지 않게)
    for d in (getattr(vec, "_step_graphs", None), getattr(vec, "_end_graphs", None), _NORM_GRAPHS):
        _drop_graphs(d)                     # 고리를 끊어 녹화 · 옛 풀을 바로 놓는다 (`_drop_graphs`)
    if dev.type == "cuda":
        _renew_roll_pool()                  # 쓰는 그래프 0 이 된 옛 풀로 다시 녹화하지 않게 (`_shared_pool`)
    for L in changed:
        s_ = _SLOTS.pop(L.model, None)
        if s_ is not None:
            s_.graphs.clear()               # 갱신 그래프도 바로 (`_Slot` 은 `_step` 을 감싼 함수로 자기와 고리일 수 있다)
        L.buf = None
        L.model.rollout_buffer = None
        if L.aux is not None:
            L.aux.buf = None
        L._t = None
    s_ = None
    gc.collect()                            # 다른 고리 (라이벌 그래프 · 옛 슬롯) 도 여기서 -- 재배치는 드물다 (이터 60 번에 한 번 남짓)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    for L in changed:
        lo, hi = want[id(L)]
        T, D, gam, lam, aux, ns, v2, ct = spec[id(L)]
        nb = _GpuBuffer(T, hi - lo, D, dev, gam, lam, aux=aux, n_stack=ns, aux_v2=v2, cont=ct)
        if tail is not None:
            nb.frames[T:].copy_(tail[0][:, lo:hi])
            nb.starts_ext[T:].copy_(tail[1][:, lo:hi])
            nb._filled = True
        L.buf = nb
        L.model.rollout_buffer = nb
        if L.aux is not None:
            L.aux.buf = nb
        L.lo, L.hi = int(lo), int(hi)
        L.starts = vec._last_done[lo:hi].to(torch.float32).clone()
    del tail
    vec.mark_tainted(mask)
    return changed


def _live_apply(live, it: int, lg, vec, main_L, exps, eps, run_dir) -> None:
    """`live.json` (`gpu/live_ctl.py`) 이 바뀌었으면 바뀐 칸을 싣고 한 줄로 남긴다.  칸마다 따로 -- 하나가 틀려도 나머지는 싣는다."""
    cfg = live.poll()
    if cfg is None:
        return
    import league as _league
    msgs = []
    # 11-30: 상대 풀 교체 크기 (`rival_active`) · 쉬운 상대 리플레이 몫 (`rival_replay`) -- 바로 다시 뽑아 앉힌다 (재시작 없음)
    # 11-30: 자가대전 좌석 수 (`self_seats`) -- 남는 자리는 라이벌 좌석으로 (봇 좌석과 같은 길, `_replan`)
    if "self_seats" in cfg:
        try:
            if lg is None:
                raise ValueError("리그 없음")
            if lg.set_self_seats(int(cfg["self_seats"])):
                _replan(lg, vec, main_L, exps, eps)
                vec.mark_tainted(lg.taint_mask(vec.device))
                lg.save()
                lg.publish()
            msgs.append(f"자가대전 {lg.share.get('pfsp')} 석 · 라이벌 {lg.rival_seats} 석: {lg.seat_line()}")
        except (ValueError, TypeError, AttributeError) as e:
            msgs.append(f"⚠ 자가대전 좌석 못 바꿈 ({e})")
    if "exp_release_loss" in cfg:
        # 12-02: 휴식 풀리는 조건 = Main 쪽 사본 판에서 사본 점수 (Main 패배율) < 이 값 (`league.EXP_RELEASE_LOSS`, 0 = 옛 조건)
        try:
            _league.EXP_RELEASE_LOSS = float(cfg["exp_release_loss"] or 0)
            msgs.append(f"착취자 휴식 풀림 = Main 패배율 < {_league.EXP_RELEASE_LOSS:.0%}" if _league.EXP_RELEASE_LOSS > 0
                        else "착취자 휴식 풀림 = 옛 조건 (우위 상한 < 5 pp)")
        except (TypeError, ValueError) as e:
            msgs.append(f"⚠ exp_release_loss 못 읽음 ({e})")
    if "exp_rest_opp_w" in cfg:
        # 12-02 사용자 "착취자 잡는 데 너무 오래 걸린다 -- 빨리 배워야": 쉬는 (약점 찾은) 착취자 사본이 Main 의 착취자 상대 좌석에서
        # 갖는 무게 (`league.EXP_REST_OPP_W`, 합 그대로) -- 바뀌면 바로 좌석을 다시 짠다 (재시작 없음)
        try:
            w = float(cfg["exp_rest_opp_w"])
            if w <= 0:
                raise ValueError(f"{w} <= 0")
            if w != _league.EXP_REST_OPP_W:
                _league.EXP_REST_OPP_W = w
                if lg is not None:
                    _replan(lg, vec, main_L, exps, eps)
                    vec.mark_tainted(lg.taint_mask(vec.device))
                    lg.save()
                    lg.publish()
            msgs.append(f"쉬는 착취자 사본 무게 {_league.EXP_REST_OPP_W:g} 배" + (f": {lg.seat_line()}" if lg is not None else ""))
        except (TypeError, ValueError, AttributeError) as e:
            msgs.append(f"⚠ exp_rest_opp_w 못 바꿈 ({e})")
    if "exp_keep_own" in cfg:
        global EXP_KEEP_OWN
        EXP_KEEP_OWN = bool(cfg["exp_keep_own"])
        msgs.append(f"착취자 {'전부 자기 가중치로 이어 배움 (Main 으로 안 되돌림)' if EXP_KEEP_OWN else '출력층 착취자만 자기 가중치, 나머지는 Main 으로 되돌림'}")
    if "rival_halving" in cfg:
        # 상대 풀 절반씩 줄이기 (12-01 사용자) -- 켜면 다음 줄의 다시 뽑기가 단계 명단을 앉힌다.  끄면 PFSP 뽑기로 돌아간다 (단계 기록은 남김)
        hv = cfg["rival_halving"]
        if isinstance(hv, dict) and hv.get("on", True):
            if _league.RIVAL_HALVING is None and hv.get("restart") and lg is not None:
                lg.halving = None                       # 처음부터 (명단 다시)
            if hv.get("list") and lg is not None:
                # 명단 파일로 갈아 끼우기 (12-01 무리 1등) -- 파일 (경로 + 수정 시각) 이 바뀌었을 때만, 이어받기는 league.json 그대로
                import re as _re
                _lp = Path(str(hv["list"]))
                _src = f"{_lp}:{_lp.stat().st_mtime_ns}"
                _st = getattr(lg, "halving", None) or {}
                if _st.get("list_src") != _src:
                    _want = set(json.loads(_lp.read_text(encoding="utf-8")))
                    # 모델마다 한 장 (`_k<n>` 사본 중 번호 가장 앞) -- 같은 모델 여러 장이면 그 모델로 자리가 쏠린다 (12-01 사용자)
                    _tags, _got = [], set()
                    for m in sorted(lg.members, key=lambda m: m.mid):
                        _sm = _re.sub(r"_k\d+$", "", m.tag)
                        if m.is_rival and m.path and _sm in _want and _sm not in _got:
                            _tags.append(m.tag)
                            _got.add(_sm)
                    # 착취자 사본 라이벌 (`EXP_TO_RIVAL`, 명단 파일 밖) 은 갈아 끼워도 남긴다
                    _tags += [m.tag for m in lg.members if m.is_rival and m.path and m.retired_it < 0
                              and m.tag.startswith(_league.XS_PREFIX) and m.tag not in set(_tags)]
                    _log = list(_st.get("log") or [])
                    _log.append(dict(it=int(lg.it), event="list", n=len(_got), file=_lp.name, missing=len(_want - _got)))
                    lg.halving = dict(stage=0, active=_tags, start_it=int(lg.it), hist=[], log=_log, list_src=_src)
                    msgs.append(f"라이벌 명단 {_lp.name}: {len(_got)} 명 (모델마다 한 장), 못 찾음 {len(_want - _got)}")
            _league.RIVAL_HALVING = dict(hv)
            msgs.append(f"상대 풀 절반씩 줄이기 켬 {dict(hv)}")
        else:
            _league.RIVAL_HALVING = None
            msgs.append("상대 풀 절반씩 줄이기 끔")
    if "exp_to_rival" in cfg:
        # 착취자 사본 -> 라이벌 풀 (12-01 사용자) -- 켜면 앞으로 남기는 사본을 라이벌로도 넣고, backfill 이면 쌓인 사본도 옮긴다 (이미 옮긴 건 건너뜀)
        xr = cfg["exp_to_rival"]
        if isinstance(xr, dict) and xr.get("on", True):
            _league.EXP_TO_RIVAL = dict(xr)
            _nb = lg.exp_snap_backfill() if (xr.get("backfill") and lg is not None) else 0
            msgs.append(f"착취자 사본 -> 라이벌 풀 켬 {dict(xr)}" + (f", 쌓인 사본 {_nb} 개 옮김" if _nb else ""))
        else:
            _league.EXP_TO_RIVAL = None
            msgs.append("착취자 사본 -> 라이벌 풀 끔")
    if ("rival_active" in cfg or "rival_replay" in cfg or "rival_pin" in cfg or "rival_heavy" in cfg or "rival_halving" in cfg
            or "exp_to_rival" in cfg):
        try:
            if lg is None or _league.RIVAL_ACTIVE <= 0:
                raise ValueError("상대 풀 교체가 꺼져 있다 (AIRCOMBAT_RIVAL_ACTIVE)")
            if "rival_active" in cfg:
                _league.RIVAL_ACTIVE = max(1, int(cfg["rival_active"]))
            if "rival_replay" in cfg:
                _league.RIVAL_REPLAY = min(1.0, max(0.0, float(cfg["rival_replay"])))
            if "rival_pin" in cfg:
                _league.RIVAL_PIN = [str(x) for x in (cfg["rival_pin"] or [])]
            if "rival_heavy" in cfg:
                _league.RIVAL_HEAVY = [str(x) for x in (cfg["rival_heavy"] or [])]
            lg._rival_active = lg.pick_active_rivals()
            lg.pool["fixed"] = [i for i in lg.pool.get("fixed", []) if not lg.members[i].is_rival] + list(lg._rival_active)
            lg.seat_plan()
            lg.bind_actors()
            lg.save()
            _lg = getattr(lg, "_rival_pick_log", {})
            msgs.append(f"상대 풀 {_league.RIVAL_ACTIVE} 명 · 리플레이 {_league.RIVAL_REPLAY:.2f} -- 지금 {_lg.get('n')} 명 앉힘 (리플레이 {_lg.get('replay')}, 고정 {_lg.get('pin', 0)})")
        except Exception as e:                       # noqa: BLE001
            msgs.append(f"⚠ rival_active/rival_replay 못 실음: {e}")
    if "bots" in cfg:
        try:
            if lg is None:
                raise ValueError("리그 없음 (--opponent league 가 아니다)")
            want = {str(k): int(v) for k, v in (cfg["bots"] or {}).items()}
            old = dict(lg.script_seats)
            # 12-02 사용자 "디폴트를 매번 기본으로": 봇을 늘리는데 자가대전 몫이 모자라면 라이벌 자리를 먼저 자가대전으로 옮긴다
            # (봇 좌석은 자가대전 몫에서 뗀다 -- 자가대전 1 석이면 늘릴 수 없었다).  아래에서 self_seats 를 다시 맞춘다
            _need = sum(want.values()) - sum(old.values())
            _pf = int(lg.share.get("pfsp", 0))
            if _need > 0 and _pf - _need < 1 and lg.rival_seats - (_need - _pf + 1) >= 1:
                lg.set_self_seats(_need + 1)
            if lg.set_script_seats(want):
                _t = time.perf_counter()
                _replan(lg, vec, main_L, exps, eps)
                vec.mark_tainted(lg.taint_mask(vec.device))
                lg.save()
                lg.publish()
                spans = {lg.members[m].tag: [] for _k, m, _a, _b in _league._spans(lg._script_env)}
                for _k, m, a, b in _league._spans(lg._script_env):
                    spans[lg.members[m].tag].append(f"{a}~{b}")
                msgs.append(f"봇 좌석 {old or '없음'} -> {lg.script_seats or '없음'} "
                            f"(환경 {', '.join(f'{t} ' + ' '.join(v) for t, v in spans.items()) or '-'}, "
                            f"{time.perf_counter() - _t:.2f} s): {lg.seat_line()}")
            else:
                msgs.append(f"봇 좌석 그대로 {lg.script_seats or '없음'}")
        except (ValueError, TypeError, AttributeError) as e:
            msgs.append(f"⚠ 봇 좌석 못 바꿈 ({e}) -- 그대로 {lg.script_seats if lg is not None else '-'}")
    if "self_seats" in cfg and "bots" in cfg and lg is not None:
        # 12-02: 적용 순서가 self_seats -> bots 라 봇을 줄이면 빈 자리가 자가대전에 붙었다 (재시작마다 자가대전이 수십 석으로 돌아옴).
        # 봇 뒤에 self_seats 를 한 번 더 맞춘다 -- live.json 하나로 시작 인자와 상관없이 같은 좌석
        try:
            if lg.set_self_seats(int(cfg["self_seats"])):
                _replan(lg, vec, main_L, exps, eps)
                vec.mark_tainted(lg.taint_mask(vec.device))
                lg.save()
                lg.publish()
                msgs.append(f"봇 뒤 자가대전 다시 맞춤 -> 자가대전 {lg.share.get('pfsp')} 석 · 라이벌 {lg.rival_seats} 석")
        except (ValueError, TypeError, AttributeError) as e:
            msgs.append(f"⚠ 봇 뒤 자가대전 못 맞춤 ({e})")
    if "lr" in cfg:
        # Main 학습률 고정 (11-29 사용자: 학습 중에 옮길 수 있게).  다음 갱신의 `_update_learning_rate` 가 optimizer 에 싣는다
        try:
            m = main_L.model
            if cfg["lr"] in (None, "off"):
                if isinstance(m.lr_schedule, _StepLR):
                    m.lr_schedule.fixed = None
                msgs.append("학습률 고정 끔 -- 원래 일정으로")
            else:
                v = float(cfg["lr"])
                if not 0.0 < v <= 1e-2:
                    raise ValueError(f"{v:g} 가 0 ~ 0.01 밖")
                if not isinstance(m.lr_schedule, _StepLR):
                    m.lr_schedule = m.learning_rate = _StepLR(v, 1, v)
                m.lr_schedule.fixed = v
                msgs.append(f"Main 학습률 {v:g} 고정")
        except (ValueError, TypeError) as e:
            msgs.append(f"⚠ 학습률 못 바꿈 ({e})")
    if "ent_coef_fixed" in cfg or "ent_target" in cfg:
        # Main 엔트로피 계수 모드 (착취자는 그대로).  둘 다 있으면 고정이 이긴다
        try:
            _ms = [main_L.model]
            if "ent_coef_fixed" in cfg:
                c = float(cfg["ent_coef_fixed"])
                if not 0.0 <= c <= N.ENT_COEF_MAX:
                    raise ValueError(f"{c:g} 가 0 ~ {N.ENT_COEF_MAX:g} 밖")
                for m in _ms:
                    m._live_ent, m._ent_fixed, m._live_ent_target = True, True, None
                    m.ent_coef = c
                live.reset_guard()
                msgs.append(f"Main 엔트로피 계수 고정 {c:g} (목표 제어 · --ent-decay 끔)")
            else:
                t = float(cfg["ent_target"])
                for m in _ms:
                    m._live_ent, m._ent_fixed, m._live_ent_target = True, False, t
                msgs.append(f"Main 엔트로피 목표 제어 {t:g} (지금 계수 {_ms[0].ent_coef:g} 에서 이어서)")
        except (ValueError, TypeError) as e:
            msgs.append(f"⚠ 엔트로피 못 바꿈 ({e})")
    if "absorb_alt" in cfg:
        v = cfg["absorb_alt"]
        try:
            alt = None if str(v).lower() == "off" else float(v)
            if ABSORB is None:
                raise ValueError("흡수 일정 없음")
            ABSORB.spec.alt, ABSORB.spec.alt_src = alt, ("끔 (live.json)" if alt is None else "live.json")
            try:
                _md = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
                _md["absorb"] = ABSORB.spec.as_meta()
                my_runlog.write_json(run_dir / "run.json", _md, indent=2)
            except (OSError, ValueError):
                pass
            msgs.append(f"흡수 고도 조건 {'끔' if alt is None else f'{alt:,.0f} ft'}")
        except (ValueError, TypeError) as e:
            msgs.append(f"⚠ 흡수 고도 못 바꿈 ({e})")
    print(f"    학습 중 제어 live.json (이터 {it:,}): " + (" | ".join(msgs) or "바뀐 칸 없음"), flush=True)


def _sync(dev: str) -> None:
    if dev == "cuda":
        torch.cuda.synchronize()


# =============================================================================
# 자체 점검
# =============================================================================

#: 자체 검사가 세우는 관측 판.  `selftest` 가 v1 한 벌 뒤에 2, 3 으로 바꿔 한 벌씩 더 돈다.
_ST_V = 1


def _st_aux(aux_coef: float) -> float:
    """검사의 aux 계수 -- v2 벌에서는 v2 기본값."""
    return aux_coef if _ST_V == 1 else AUX2_COEF


def selftest(args) -> int:
    """`gpu/vec.py` 의 검사 + 롤아웃 버퍼 재조립 대조 -- 관측 v1 · v2 · v3 한 벌씩.

    v2 · v3 벌은 `precision_v2` 가 **꺼진 채**(fp32) 돈다 -- 대조가 전부 "최대오차 0" 을
    요구하기 때문이다.  bf16 경로의 ratio 는 `_check_ratio_v2` 가 따로 잰다.
    v3 벌은 몸통(1024 x 4 + 잔차)과 관측(389 = v2 343 + 46)이 v2 와 다르다.
    """
    global _ST_V
    from gpu import vec as V
    dev = args.device
    fails = 0
    for ver in (1, 2, 3):
        _ST_V = ver
        print(f"\n########## 관측 v{ver} ##########")
        if ver == 1:
            fails += V._check_stack_convention()
        fails += V._check_episode_boundary(dev, graph="off", obs_version=ver)
        fails += V._check_episode_boundary(dev, graph="full", obs_version=ver)
        fails += V._check_graph_matches_eager(dev, obs_version=ver)
        if ver >= 2:
            fails += V._check_priv(dev, obs_version=ver)
            fails += V._check_obs_direct(dev, obs_version=ver)
        if ver == 2:
            fails += V._check_reward_geom(dev)
        if ver >= 2:
            fails += _check_priv_blind(dev, version=ver)
            fails += _check_obs_norm(dev, version=ver)
        fails += _check_stack_rebuild(dev)
        fails += _check_train(dev)
        fails += _check_multi(dev)
        if dev == "cuda":
            fails += _check_update_graph(dev)
    _ST_V = 1
    if dev == "cuda":
        fails += _check_ratio_v2(dev)
        fails += _check_fused_v2(dev)
        fails += _check_fused_v2(dev, version=3)
        fails += _check_aux_boundary(dev)
        fails += _check_boot_where(dev)
        fails += _check_boot_where(dev, version=3)
        fails += _check_rollout_kernels(dev)
        fails += _check_rollout_graphs(dev)
        fails += _check_step_graph(dev)
        fails += _check_step_graph(dev, version=3)
        fails += _check_league_skip(dev)
        fails += _check_league_skip(dev, version=3)
        fails += _check_replan(dev)
        # 원본 식에서 생성한 롤아웃 커널 (관측 v9 조립 · 보상 + 플러그인) = torch 판 (비트)
        from gpu import kgen as _KG
        fails += _KG.selftest(n=256, steps=60)
        # 시뮬 그래프 안의 융합 커널 둘 -- 교전 판정(torch 판과 비트), 판 리셋(fp32 허용치)
        import fused_combat as _FCB
        import fused_reset as _FRS
        fails += _FCB.selftest(n=1024, steps=1200)
        fails += _FRS.selftest(n=1024, rounds=2)
        # 학습 기본 FP8 (`V2_FP8_DEFAULT`) 에서도 롤아웃 스텝 그래프 = eager 롤아웃 (비트) -- eager
        # 롤아웃 = 갱신 경로 (ratio 0) 는 `_check_fused_v2` 의 FP8 칸이 본다.
        import fused_mlp as _FM
        _prev = _FM.fp8_mode()
        try:
            _FM.set_fp8(V2_FP8_DEFAULT)
            print(f"  (FP8 {V2_FP8_DEFAULT} 로 한 번 더)", flush=True)
            fails += _check_step_graph(dev)
            fails += _check_step_graph(dev, version=3)
        finally:
            _FM.set_fp8(_prev)
    print("=== 통과 ===" if not fails else f"=== 실패 {fails} 건 ===")
    return fails


def _check_priv_blind(device: str = "cuda", n: int = 4096, version: int = 2) -> int:
    """v2 (v3) 정책망은 특권 18 칸을 **못 본다** -- 그 칸을 바꿔도 행동 분포가 비트 단위로 같다.

    가치망은 봐야 한다 (바뀌어야 한다).  정규화 통계를 한 번 갱신한 뒤에 잰다 --
    통계가 항등일 때만 가려지는 구멍이 있으면 거기서 잡힌다.
    """
    import gymnasium as gym
    torch.manual_seed(0)
    w = N.policy_width(version)
    pol = N.blank_policy(gym.spaces.Box(-np.inf, np.inf, (w,), dtype=np.float32),
                         gym.spaces.Discrete(9), device, version=version)
    pol.set_training_mode(False)
    x = torch.rand(n, w, device=device) * 2 - 1
    N.update_obs_norm(pol, (torch.rand(3, n, w, device=device) * 2 - 1) * 0.5)
    y = x.clone()
    y[:, -N.PRIV_DIM:] = torch.randn(n, N.PRIV_DIM, device=device) * 3
    with torch.no_grad():
        la = pol.get_distribution(x).distribution.logits
        lb = pol.get_distribution(y).distribution.logits
        va, vb = pol.predict_values(x), pol.predict_values(y)
    same = torch.equal(la, lb)
    moved = float((va - vb).abs().max())
    # 리그의 얼린 상대 경로 (`league.StackedActor`) -- 특권 없는 폭(325)을 받아 같은
    # 정규화·같은 망으로 같은 logits 를 내야 한다 (첫 층의 가린 열을 떼어 낸다).
    import league as _lg
    sa = _lg.StackedActor(device)
    sa.load([sa.actor_sd(pol)] * 2)
    with torch.no_grad():
        ls = sa.logits(x[:, :-N.PRIV_DIM].reshape(2, n // 2, -1)).reshape(n, -1)
    # SB3 `Categorical.logits` 는 정규화된 값(z - logsumexp z)이라 같은 모양으로 맞춘다
    e_sa = float((ls - ls.logsumexp(-1, keepdim=True) - la).abs().max())
    ok = same and moved > 0 and e_sa < 1e-4
    print(f"특권 입력 차단 (v{version}) -- 특권 18 칸을 바꾸고: 정책 logits "
          f"{'비트 단위로 같다' if same else '**달라졌다**'}, 가치 최대 변화 {moved:.3e}, "
          f"얼린 상대(StackedActor, 특권 뺀 폭) logits 차 {e_sa:.2e}"
          f"   {'통과' if ok else '실패'}")
    return int(not ok)


def _check_obs_norm(device: str = "cuda", n: int = 512, version: int = 2) -> int:
    """정규화 버퍼: 갱신이 제자리(주소 불변)이고, 통계가 표본 평균·분산과 맞는가."""
    import gymnasium as gym
    w = N.policy_width(version)
    pol = N.blank_policy(gym.spaces.Box(-np.inf, np.inf, (w,), dtype=np.float32),
                         gym.spaces.Discrete(9), device, version=version)
    fe = pol.vf_features_extractor
    keys = ("mean", "var", "count", "shift", "scale")
    ptr = {k: getattr(fe, k).data_ptr() for k in keys}
    g = torch.Generator(device=device).manual_seed(1)
    a = torch.randn(4, n, w, device=device, generator=g) * 0.3 + 0.2
    b = torch.randn(6, n, w, device=device, generator=g) * 0.1 - 0.4
    N.update_obs_norm(pol, a)
    N.update_obs_norm(pol, b)
    allx = torch.cat((a, b)).reshape(-1, w).double()
    c0 = 1e-4
    ref_mean = allx.sum(0) / (allx.shape[0] + c0)
    em = float((fe.mean - ref_mean).abs().max())
    ev = float((fe.var - allx.var(0, unbiased=False)).abs().max())
    moved = [k for k in keys if getattr(fe, k).data_ptr() != ptr[k]]
    pi_keep = int(pol.pi_features_extractor.keep.sum())
    ok = em < 1e-6 and ev < 1e-3 and not moved and pi_keep == w - N.PRIV_DIM
    print(f"관측 정규화 (v{version}) -- 평균 오차 {em:.2e}, 분산 오차 {ev:.2e}, "
          f"주소 {'불변' if not moved else f'**바뀜** {moved}'}, 정책 쪽 보는 칸 {pi_keep}/{w}"
          f"   {'통과' if ok else '실패'}")
    return int(not ok)


def _check_ratio_v2(device: str = "cuda", n: int = 2048, T: int = 16) -> int:
    """bf16 몸통(`precision_v2`)에서 **롤아웃 log-prob 과 갱신 경로 log-prob** 이 같은가.

    두 경로가 같은 `wrap_body` 를 타면 PPO 첫 미니배치의 `ratio` 가 정확히 1 이다
    (`precision_v2` 머리말 규칙 1).  롤아웃 한 벌을 모으고, 버퍼의 관측·행동으로
    `evaluate_actions` 를 **미니배치 크기 조각으로** 다시 돌려 `max |ratio - 1|` 를 잰다.
    """
    import precision_v2 as P
    from stable_baselines3.common.logger import Logger as _L
    P.configure(bf16=True, compile=False, scope="step")
    try:
        vec = GpuVec(n, device=device, opponent="static", t_max=200.0, seed=13,
                     graph="full", log_envs=0, replay_env=None, obs_version=2)
        model = build(vec.obs_dim, vec.action_n, device, 13, 4096, 10 ** 9, None,
                      version=2)
        model.set_logger(_L(folder=None, output_formats=[]))
        N.bind_precision(model.policy, P)
        buf = _GpuBuffer(T, n, vec.obs_dim, device, N.GAMMA, N.GAE_LAMBDA,
                         n_stack=vec.n_stack)
        model.rollout_buffer = buf
        vec.reset(seed=13)
        collect(vec, model, buf, torch.zeros(n, device=device))
        torch.cumsum(buf.starts_ext, dim=0, out=buf._cum)
        worst = 0.0
        with torch.no_grad():
            for s0 in range(0, T * n, 4096):
                i = torch.arange(s0, min(s0 + 4096, T * n), device=device)
                _, lp, _ = model.policy.evaluate_actions(
                    buf.stack_rows(i), buf.actions.reshape(-1)[i])
                worst = max(worst, float((torch.exp(lp - buf.log_probs.reshape(-1)[i])
                                          - 1).abs().max()))
    finally:
        P.configure()
    print(f"bf16 몸통 ratio (v2) -- 롤아웃 {T} x {n}, 갱신 경로로 다시 잰 "
          f"max |ratio - 1| {worst:.3e}")
    return 0


def _check_aux_boundary(device: str = "cuda") -> int:
    """판 경계 + 먼 거리 합성 케이스 -- aux 타깃 fp16 넘침이 손실을 NaN 으로 만들던 것.

    옛 판이 원점에서 40 km 밖에서 끝나고 다음 스텝에 원점에 새로 스폰한다.  `t` 가 옛 판,
    `t+k` 가 새 판인 자리는 마스크 0 인데, 거기 잔차는 |40 km x sqrt2| / 나눔수 로 수만~수십만이라
    fp16 (65504) 을 넘는다 (음성 대조로 그 크기를 잰다).  고친 뒤에는:
      1. `aux_targets_v2` 가 마스크 0 자리를 0 으로 채워 fp16 사본이 유한하다.
      2. 마스크 0 자리에 inf 가 **있어도** (옛 버퍼 흉내) `_step` 의 식(타깃을 w>0 로 거른 뒤
         제곱) 과 융합 손실 커널의 손실·경사가 유한하다.  옛 식은 NaN (음성 대조).
    """
    from gpu.vec import aux_targets_v2
    T_, B_ = 12, 4
    st = torch.zeros(T_, B_, 2, 9, device=device)
    st[..., 7] = 250.0                                     # 앞으로 날고 있다
    st[:6, :, :, 0] = 40_000.0
    st[:6, :, :, 1] = 40_000.0
    st[:6, :, 1, 0] += 600.0
    st[6:, :, 1, 0] = 600.0
    starts = torch.zeros(T_, B_, device=device)
    starts[6] = 1.0
    acc = torch.zeros(T_, B_, 2, 3, device=device)
    hp = torch.ones(T_, B_, 2, device=device)
    tgt, msk = aux_targets_v2(st, acc, hp, starts, AUX2_SCALE)
    ex = torch.tensor(AUX2_EXPAND, device=device)
    w = msk.index_select(-1, ex)
    jump = float(56_600.0 / min(AUX2_SCALE))               # 음성 대조: 고치기 전 잔차 크기
    ok1 = (bool(torch.isfinite(tgt.half()).all()) and bool((tgt[w == 0] == 0).all())
           and bool((w == 0).any()) and jump > 65504.0)
    # 2) 마스크 0 자리에 inf 를 넣은 옛 버퍼
    M = T_ * B_
    t_bad = tgt.reshape(M, -1).clone().half()
    wf = w.reshape(M, -1)
    t_bad[wf == 0] = float("inf")
    y = torch.randn(M, t_bad.shape[1], device=device, requires_grad=True)
    naive = ((y - t_bad) ** 2 * wf).sum()
    ts = torch.where(wf > 0, t_bad, torch.zeros((), device=device, dtype=t_bad.dtype))
    safe = ((y - ts) ** 2 * wf).sum()
    (g,) = torch.autograd.grad(safe, y)
    ok2 = (not bool(torch.isfinite(naive))) and bool(torch.isfinite(safe)) and bool(torch.isfinite(g).all())
    ok3 = True
    if device == "cuda":
        import fused_loss as FL
        na = 9
        po = torch.randn(M, na + t_bad.shape[1], device=device)
        vo = torch.randn(M, 1 + t_bad.shape[1], device=device)
        idx = torch.arange(M, device=device)
        z = torch.zeros(M, device=device)
        scal = torch.tensor([0.0, 1.0, float(wf.sum().clamp(min=1)), 0.003, 0.5], device=device)
        dpo, dvo, part = FL.ppo_loss(po, vo, idx, torch.zeros(M, device=device, dtype=torch.int64),
                                     z - 2.2, z, z, t_bad, msk.reshape(M, -1), ex.to(torch.int32),
                                     scal, 0.2, 0.5, na, True)
        ok3 = (bool(torch.isfinite(dpo).all()) and bool(torch.isfinite(dvo).all())
               and bool(torch.isfinite(part).all()))
    ok = ok1 and ok2 and ok3
    print(f"aux 판 경계 + 40 km -- fp16 타깃 유한 {ok1} (고치기 전 잔차 ~{jump:.0f} > 65504), "
          f"마스크 0 에 inf: 옛 식 {float(naive.detach()):.0f} / 고친 식 유한 {ok2} / "
          f"융합 손실 유한 {ok3}   {'통과' if ok else '실패'}")
    return int(not ok)


def _cmp_fused_loss(model, aux, M: int = 4096) -> tuple[bool, str]:
    """같은 미니배치·같은 가중치·같은 옵티마이저 상태에서 `_step` 을 torch 손실과 융합 손실
    (`FUSED_LOSS`) 로 한 번씩 돌려 경사(clip 뒤)와 기록 누산을 대조한다.  끝나면 되돌린다."""
    import copy
    global FUSED_LOSS
    s = _slot(model, aux)
    s.begin(False)
    s.new_epoch()
    i = s.perm[:M].clone()
    params = list(model.policy.parameters()) + (list(aux.parameters()) if aux is not None else [])
    snap = [p.detach().clone() for p in params]
    ost = [copy.deepcopy(o.state_dict()) for o in s.opts]
    prev = FUSED_LOSS
    res = {}
    try:
        for flag in (False, True):
            FUSED_LOSS = flag
            with torch.no_grad():
                for p, q in zip(params, snap):
                    p.copy_(q)
            for o, st in zip(s.opts, ost):
                o.load_state_dict(copy.deepcopy(st))
            s.acc.zero_()
            s.stopped.fill_(False)
            s.skip.zero_()
            s.last_loss.zero_()
            if aux is not None:
                aux.stat_t.zero_()
            s._step(i, "batch")
            g = torch.cat([p.grad.flatten() for p in params if p.grad is not None]).double()
            res[flag] = (g, s.acc.clone(), None if aux is None else aux.stat_t.clone(),
                         s.last_loss.clone())
    finally:
        FUSED_LOSS = prev
        with torch.no_grad():
            for p, q in zip(params, snap):
                p.copy_(q)
        for o, st in zip(s.opts, ost):
            o.load_state_dict(st)
        s.end()
    (g0, a0, x0, l0), (g1, a1, x1, l1) = res[False], res[True]
    cos = float(torch.nn.functional.cosine_similarity(g0, g1, dim=0))
    rel = [float((a1[k] - a0[k]).abs() / a0[k].abs().clamp(min=1e-12)) for k in (0, 2, 3, 4, 5, 6)]
    rel.append(float((l1 - l0).abs() / l0.abs().clamp(min=1e-12)))
    if x0 is not None:
        rel.append(float((x1 - x0).abs() / x0.abs().clamp(min=1e-12)))
    ok = cos > 1 - 1e-6 and max(rel) < 1e-4 and bool(a0[7] == a1[7])
    return ok, f"융합 손실 경사 cos {cos:.9f}, 기록 상대차 최대 {max(rel):.1e}"


def _check_fused_v2(device: str = "cuda", n: int = 2048, T: int = 16, version: int = 2) -> int:
    """v2 (`version=3` 이면 v3 몸통) 융합 커널 경로 (`gpu/fused_policy.py`) -- 셋을 본다.

      1. ratio = 1: 롤아웃(커널, M = 환경 수) 의 log-prob 을 갱신 경로(커널, 미니배치
         조각) 로 다시 재면 **정확히** 같다 (`max |ratio - 1| = 0`).
      2. 경사: 같은 미니배치에서 fp32 기준 경로(SB3 모듈 그대로) 와 경사 cosine,
         logits 최대차 -- bf16 몸통이라 0 은 아니다 (fused_mlp 자체 검사: 0.999996).
      3. 갱신 한 번이 CUDA 그래프로 돌고 (`train_multi`) 가중치가 움직인다.
    """
    import fused_policy as FP
    from stable_baselines3.common.logger import Logger as _L
    torch.backends.cuda.matmul.allow_tf32 = False
    vec = GpuVec(n, device=device, opponent="static", t_max=200.0, seed=17,
                 graph="full", log_envs=0, replay_env=None, obs_version=version)
    model = build(vec.obs_dim, vec.action_n, device, 17, 4096, 10 ** 9, None, version=version)
    model.set_logger(_L(folder=None, output_formats=[]))
    buf = _GpuBuffer(T, n, vec.obs_dim, device, N.GAMMA, N.GAE_LAMBDA,
                     aux=True, n_stack=vec.n_stack, aux_v2=True)
    model.rollout_buffer = buf
    aux = attach_aux(model, buf, AUX2_COEF)
    vec.reset(seed=17)
    # 정규화 통계가 항등이 아닌 상태에서 잰다 (한 롤아웃 모아 갱신)
    collect(vec, model, buf, torch.zeros(n, device=device))
    N.update_obs_norm(model.policy, buf.frames.float())
    fz = FP.bind(model.policy, aux)
    # 롤아웃 표본 · log_prob 은 학습과 같은 생성 커널 (`kgen.attach_dist`, 첫 호출에 torch 판과 비트 대조)
    from gpu import kgen as _KG
    _KG.attach_dist(fz, f"st_v{version}")
    collect(vec, model, buf, torch.zeros(n, device=device))
    torch.cumsum(buf.starts_ext, dim=0, out=buf._cum)
    _dist_off = [g.off for g in fz._dist if g.off]

    def ratio_worst() -> float:
        w = 0.0
        with torch.no_grad():
            for s0 in range(0, T * n, 3000):
                i = torch.arange(s0, min(s0 + 3000, T * n), device=device)
                lg, _, _, _ = fz.outputs(buf.stack_rows(i))
                lp = Categorical(logits=lg, validate_args=False).log_prob(
                    buf.actions.reshape(-1)[i].long())
                w = max(w, float((torch.exp(lp - buf.log_probs.reshape(-1)[i])
                                  - 1).abs().max()))
        return w
    worst = ratio_worst()
    ok1 = worst == 0.0 and not _dist_off
    if _dist_off:
        print(f"  생성 표본 커널 물러섬: {_dist_off}", flush=True)
    # 2) 경사: 같은 입력, 손실 = logits·가치·aux 의 무작위 선형결합
    i = torch.arange(0, 4096, device=device)
    obs = buf.stack_rows(i)
    params = list(model.policy.parameters()) + list(aux.parameters())

    def grads(fused: bool):
        for p in params:
            p.grad = None
        if fused:
            lg, v, ap, vp = fz.outputs(obs)
        else:
            pol = model.policy
            pf, vf = pol.extract_features(obs)
            zp, zv = pol.mlp_extractor.policy_net(pf), pol.mlp_extractor.value_net(vf)
            lg, v, ap, vp = pol.action_net(zp), pol.value_net(zv), aux.pi(zp), aux.vf(zv)
        loss = 0.0
        for k, x in enumerate((lg, v, ap, vp)):
            gg = torch.Generator(device=device).manual_seed(k + 1)
            loss = loss + (x * torch.randn(x.shape, device=device, generator=gg)).sum()
        loss.backward()
        return lg.detach(), torch.cat([p.grad.flatten() for p in params if p.grad is not None])

    l0, g0 = grads(False)
    l1, g1 = grads(True)
    cos = float(torch.nn.functional.cosine_similarity(g0.double(), g1.double(), dim=0))
    le = float((l0 - l1).abs().max())
    ok2 = cos > 0.9999 and le < 2e-2
    # 3) 그래프 갱신 한 번
    before = model.policy.action_net.weight.detach().clone()
    train_multi([(model, aux)], graph=True)
    moved = float((model.policy.action_net.weight - before).abs().max())
    ok3 = moved > 0.0 and math.isfinite(moved)
    # 4) FP8 (`--v2-fp8`, 기본 off).  dgrad+wgrad 는 순전파가 bf16 그대로여야 하고(logits
    #    비트 동일), all 은 롤아웃·갱신이 같은 FP8 순전파라 ratio = 1 이 그대로여야 한다.
    import fused_mlp as FM
    prev = FM.fp8_mode()
    # 경사 cos 하한: v3 는 FP8 층이 셋이라 v2 (0.998) 보다 느슨하다 -- 합성에서 v2 all+acc16 0.99911,
    # v3 0.99817 (1 - cos 가 층 수만큼 는다, `docs/학습_루프_속도.md` 12 절)
    c_min = 0.998 if version == 2 else 0.996
    l0, g0 = grads(False)
    lb, _ = grads(True)
    rep = []
    ok4 = True
    try:
        for mode in ("dgrad+wgrad", "all"):
            FM.set_fp8(mode)
            l8, g8 = grads(True)
            c8 = float(torch.nn.functional.cosine_similarity(g0.double(), g8.double(), dim=0))
            same = float((l8 - lb).abs().max())
            le8 = float((l8 - l0).abs().max())
            ok4 &= c8 > c_min and (same == 0.0 if mode == "dgrad+wgrad" else le8 < 0.2)
            rep.append(f"{mode} cos {c8:.5f} logits {le8:.1e}")
        collect(vec, model, buf, torch.zeros(n, device=device))     # FM 은 all 인 채
        torch.cumsum(buf.starts_ext, dim=0, out=buf._cum)
        worst8 = ratio_worst()
        before = model.policy.action_net.weight.detach().clone()
        train_multi([(model, aux)], graph=True)
        moved8 = float((model.policy.action_net.weight - before).abs().max())
        ok4 &= worst8 == 0.0 and moved8 > 0.0 and math.isfinite(moved8)
        rep.append(f"all 롤아웃 ratio {worst8:.1e}, 갱신 이동 {moved8:.1e}")
        # fp16 두 단계 누산 (`fused_mlp.ACC16`, 기본 끔): 경사·logits, 롤아웃 ratio, 그래프 갱신
        acc_prev = FM.ACC16[0]
        try:
            FM.set_fp8("all+acc16")
            l0, g0 = grads(False)
            la, ga = grads(True)
            ca = float(torch.nn.functional.cosine_similarity(g0.double(), ga.double(), dim=0))
            lea = float((la - l0).abs().max())
            collect(vec, model, buf, torch.zeros(n, device=device))
            torch.cumsum(buf.starts_ext, dim=0, out=buf._cum)
            wa = ratio_worst()
            before = model.policy.action_net.weight.detach().clone()
            train_multi([(model, aux)], graph=True)
            ma = float((model.policy.action_net.weight - before).abs().max())
            ok4 &= (ca > c_min and lea < 0.2 and wa == 0.0 and ma > 0.0 and math.isfinite(ma)
                    and bool(torch.isfinite(ga).all()))
            rep.append(f"all+acc16 cos {ca:.5f} logits {lea:.1e} ratio {wa:.1e} 이동 {ma:.1e}")
        finally:
            FM.ACC16[0] = acc_prev
    finally:
        FM.set_fp8(prev)
    # 5) 융합 손실 (`_Slot._step_fused`) 이 torch 손실 (`_step`) 과 같은 경사·기록을 내나
    ok5, rep5 = _cmp_fused_loss(model, aux)
    rep.append(rep5)
    torch.backends.cuda.matmul.allow_tf32 = True
    ok = ok1 and ok2 and ok3 and ok4 and ok5
    print(f"v{version} 융합 커널 -- 롤아웃 {T} x {n} 을 갱신 경로(조각 3,000)로 다시 잰 max |ratio - 1| "
          f"{worst:.1e} (0 이어야 한다) / fp32 대비 경사 cosine {cos:.7f}, logits 최대차 {le:.1e} / "
          f"그래프 갱신 가중치 이동 {moved:.1e} / FP8: {'; '.join(rep)}   {'통과' if ok else '실패'}")
    return int(not ok)


def _v2_anchor_sd_synthetic(seed: int = 43) -> dict:
    """selftest 용 고정 정책 v2 (무작위 가중치 + 정규화 통계).  모양은 `model/v2_170B.zip` 과
    같다 (343 + 특권 18 -> 1024 -> 1024 -> 9, 정규화 버퍼).  CPU 에서 만든다."""
    import league as _league
    g = torch.Generator().manual_seed(seed)
    w = N.policy_width(2)
    pol = N.blank_policy(gym.spaces.Box(-np.inf, np.inf, (w,), np.float32),
                         gym.spaces.Discrete(9), "cpu", version=2)
    with torch.no_grad():
        pol.action_net.weight.mul_(100.0)       # 쏠린 분포 -- 표본이 난수 순서를 실제로 탄다
        ex = pol.pi_features_extractor
        ex.shift.copy_(torch.randn(ex.shift.shape, generator=g) * 0.1)
        ex.scale.copy_(torch.rand(ex.scale.shape, generator=g) + 0.5)
    return _league.StackedActor.actor_sd(pol)


def _v1_anchor_sd_synthetic(seed: int = 44) -> dict:
    """selftest 용 고정 정책 v1 (무작위 가중치).  모양은 `model/v1_g0probe.zip` 과 같다
    (49 x 4 = 196 -> 256 -> 256 -> 9, 정규화 없음).  CPU 에서 만든다."""
    import league as _league
    torch.manual_seed(seed)
    pol = N.blank_policy(gym.spaces.Box(-np.inf, np.inf, (N.policy_width(1),), np.float32),
                         gym.spaces.Discrete(9), "cpu", version=1)
    with torch.no_grad():
        pol.action_net.weight.mul_(100.0)       # 쏠린 분포 -- 표본이 난수 순서를 실제로 탄다
    return _league.StackedActor.actor_sd(pol)


def _step_graph_setup(device, seats, blk, T, root, version: int = 2):
    """리그 (착취자 둘 · ace, v3 면 고정 정책 v2 · v1 · 영구 사다리 하나도) + 학습자 셋 (Main,
    착취자 둘, v2/v3 융합) -- `train()` 의 배선 축소판."""
    import fused_policy as FP
    import league as _league
    from stable_baselines3.common.logger import Logger as _L
    torch.manual_seed(41)
    n = seats * blk
    v3obs = N.obs_module(version) is N.obs_module(3)
    # 고정 정책 v2 · v1 은 `train()` 처럼 **관측 v3 계열에서만** 앉는다 (`_v2_fixed_src` ·
    # `_v1_fixed_src`)
    lg = _league.League(root, n_envs=n, device=device, seats=seats,
                        exploiters=("mirror_a", "aggro"), exp_seats_each=2, exp_opp_seats_each=1,
                        anchor_seats=(None if v3obs else 0),
                        v1_seats=(None if v3obs else 0),
                        perm_every=(None if v3obs else 0), t_max=2.0)
    vec = GpuVec(n, device=device, opponent="self", t_max=2.0, seed=41, graph="full",
                 bootstrap=True, log_envs=64, replay_env="seats", league=lg, obs_version=version)

    def mk(seed, lo, hi):
        m = build(vec.obs_dim, vec.action_n, device, seed, 4096, 10 ** 9, None, version=version)
        m.set_logger(_L(folder=None, output_formats=[]))
        b = _GpuBuffer(T, hi - lo, vec.obs_dim, device, N.GAMMA, N.GAE_LAMBDA, aux=True,
                       n_stack=vec.n_stack, aux_v2=True)
        m.rollout_buffer = b
        a = attach_aux(m, b, AUX2_COEF)
        FP.bind(m.policy, a)
        return _Learner("x", m, b, a, lo, hi)
    Ls = [mk(41, 0, lg.main_env_hi())]
    for k, nm in enumerate(lg.exp_names):
        lo, hi = lg.exp_env_span(nm)
        Ls.append(mk(42 + k, lo, hi))
    vec.reset(seed=41)
    m0 = lg.snapshot(Ls[0].model)
    if v3obs:
        # 영구 사본 하나 (시험용 -- 표시만 붙인다) + 새 latest.  사다리 좌석이 실제로 앉는다.
        lg.members[m0].perm_it = 0
        lg.it = 1
        lg.snapshot(Ls[0].model)
    lg.ensure_ace()
    if v3obs:
        lg.ensure_anchor(sd=_v2_anchor_sd_synthetic())
        lg.ensure_anchor(tag=_league.V1_TAG, sd=_v1_anchor_sd_synthetic(), version=1)
    lg.ensure_exploiters()
    lg.set_main_sd(Ls[0].model)
    for nm, L in zip(lg.exp_names, Ls[1:]):
        lg.publish_exploiter(nm, L.model)
    lg.seat_plan()
    lg.bind_actors()
    vec.mark_tainted()
    return vec, lg, Ls


def _check_step_graph(device: str = "cuda", seats: int = 12, blk: int = 96, T: int = 24,
                      rollouts: int = 4, version: int = 2) -> int:
    """롤아웃 스텝 그래프(`_StepGraph`) 가 옛 `collect_multi` (eager 스텝 루프) 와 **비트까지**
    같은 롤아웃을 내는가 -- 리그(얼린 상대·ace·착취자 둘) + v2 융합 학습자 셋, 시간초과·판
    경계를 여러 번 넘기고, 중간에 리그가 상대를 갈아 끼워(새 텐서) 다시 뜨는 것까지.

    두 벌을 **차례로** 같은 씨앗으로 세운다 (난수를 같은 순서로 쓰는지가 곧 검사 대상이다).
    대는 것: 버퍼 전부 (행동·보상·시작·V·log-prob·프레임·상태·GAE·return·aux), 판 기록·궤적
    (Main·착취자), 리그 좌석 전적, 착취자 판 합계, 마지막 done.
    """
    import shutil
    import tempfile
    global STEP_GRAPH
    if device != "cuda":
        return 0
    torch.backends.cuda.matmul.allow_tf32 = True
    recs, caps = {}, {}
    old = STEP_GRAPH
    try:
        for tag, on in (("eager", False), ("graph", True)):
            STEP_GRAPH = on
            root = Path(tempfile.mkdtemp(prefix="aircombat_sg_"))
            try:
                vec, lg, Ls = _step_graph_setup(device, seats, blk, T, root, version)
                acts = torch.zeros(vec.n, device=device, dtype=torch.int64)
                rec = []
                for r in range(rollouts):
                    if r == 2:                      # 리그가 상대를 새 텐서로 갈아 끼운다
                        lg.bind_actors()
                    if r == 3:
                        # 가중치를 제자리에서 바꾼다 (갱신 흉내) -- 롤아웃 가중치 변환(`prepare`)이
                        # 새 값을 집어야 한다.  묵은 변환을 쓰면 여기서 옛 경로와 갈린다.
                        with torch.no_grad():
                            for L in Ls:
                                for prm in L.model.policy.parameters():
                                    prm.mul_(1.001)
                    done = collect_multi(vec, Ls, acts)
                    bufs = []
                    for L in Ls:
                        b = L.buf
                        bufs += [b.actions, b.rewards, b.episode_starts, b._values, b.log_probs,
                                 b.frames, b.starts_ext, b.states, b.acc, b.hp, b.advantages,
                                 b._returns, b.aux_target, b.aux_mask, L.starts]
                    bufs = [x.clone() for x in bufs] + [done.clone()]
                    rows, frames = vec.drain_episodes()
                    xrows, xframes = vec.drain_exp_episodes()
                    got = lg.drain()
                    ex = vec.take_exp_stats()
                    rec.append((bufs, rows, frames, xrows, xframes, repr(sorted(got.items())),
                                sorted(ex.items())))
                recs[tag] = rec
                # 고정 정책 v2 · v1 · 영구 사다리 좌석 (v3 벌만) -- 그 좌석 전적이 실제로
                # 쌓였는지도 본다 (사다리 사본의 태그는 `self@0`)
                caps[f"anchor_{tag}"] = (len(lg._anchor_seats),
                                         sum(1 for r_ in rec if "v2_170B" in r_[5]))
                import league as _league
                caps[f"v1_{tag}"] = (len(lg._v1_seats),
                                     sum(1 for r_ in rec if _league.V1_TAG in r_[5]))
                caps[f"perm_{tag}"] = (sum(1 for g_ in lg.plan.group if g_ == "perm"),
                                       sum(1 for r_ in rec if "'self@0'" in r_[5]))
                if on:
                    sg = _step_graph(vec, Ls, acts)
                    caps["step"] = sg.call.captures
                    caps["end"] = _end_graph(vec, Ls).call.captures
                del vec, lg, Ls
            finally:
                shutil.rmtree(root, ignore_errors=True)
    finally:
        STEP_GRAPH = old
    import numpy as _np
    worst, bad_host = 0.0, 0
    n_done = 0
    for a, b in zip(recs["eager"], recs["graph"]):
        for x, y in zip(a[0], b[0]):
            if not torch.equal(x, y):
                worst = max(worst, float((x.float() - y.float()).abs().nan_to_num(1e30).max())
                            or float("inf"))
        n_done += int(a[0][-1].sum())
        for j, (x, y) in enumerate(zip(a[1:5], b[1:5])):
            if (x is None) != (y is None):
                bad_host += 1
                print(f"    [{j}] None 불일치")
            elif isinstance(x, tuple):
                e = not all(_np.array_equal(u, v) for u, v in zip(x, y))
                bad_host += int(e)
                if e:
                    print(f"    [{j}] 궤적 불일치")
            elif x is not None:
                e = not _np.array_equal(x, y)
                bad_host += int(e)
                if e:
                    print(f"    [{j}] 판 기록 불일치 {x.shape} {y.shape}")
        if a[5] != b[5]:
            bad_host += 1
            print(f"    리그 전적 불일치 {a[5][:300]} / {b[5][:300]}")
        # 착취자 판 합계는 `index_add_` (원자적 더하기) 라 **더하는 순서가 실행마다 다르다** --
        # eager 끼리도 끝자리가 갈린다.  판 수·스텝 수(정수)는 같아야 하고 리턴 합은 상대 1e-5.
        for (na, va), (nb, vb) in zip(a[6], b[6]):
            if na != nb or va[1:] != vb[1:] or abs(va[0] - vb[0]) > 1e-5 * max(1.0, abs(va[0])):
                bad_host += 1
                print(f"    착취자 합계 불일치 {na} {va} / {nb} {vb}")
    ok = (worst == 0.0 and bad_host == 0 and caps.get("step") == 2 and n_done >= 0)
    # v3 벌은 고정 정책 v2 · v1 · 영구 사다리 좌석이 있어야 하고, 그 좌석 전적이 롤아웃 하나
    # 이상에 찍혀야 한다
    an_seats, an_rec = caps.get("anchor_graph", (0, 0))
    v1_seats, v1_rec = caps.get("v1_graph", (0, 0))
    pm_seats, pm_rec = caps.get("perm_graph", (0, 0))
    v3obs = N.obs_module(version) is N.obs_module(3)
    if v3obs:
        ok = (ok and an_seats > 0 and an_rec > 0 and v1_seats > 0 and v1_rec > 0
              and pm_seats > 0 and pm_rec > 0)
    print(f"롤아웃 스텝 그래프 (v{version}) -- 옛 collect_multi 와 {rollouts} 롤아웃 x {T} 스텝 x {seats * blk} 환경 "
          f"(리그 좌석 {seats}, 착취자 둘"
          + (f", 고정 정책 v2 좌석 {an_seats} · 전적 찍힌 롤아웃 {an_rec}, v1 좌석 {v1_seats} · "
             f"{v1_rec}, 영구 사다리 좌석 {pm_seats} · {pm_rec}" if v3obs else "")
          + f"): 버퍼 최대차 {worst:.1e}, 판 기록·궤적·리그 전적·착취자 합계 "
          f"불일치 {bad_host} (둘 다 0), 녹화 {caps.get('step')} 번 (첫 롤아웃 + 상대 교체 = 2)   "
          f"{'통과' if ok else '실패'}")
    return int(not ok)


def _check_replan(device: str = "cuda", seats: int = 12, blk: int = 96, T: int = 24, rollouts: int = 4) -> int:
    """좌석 몰아주기의 다시 짜기 (`_replan`, docs/착취자_휴식과_좌석_재배분.md 3.4 절).

    (1) 좌석이 그대로인 다시 짜기 -- 롤아웃 1 뒤에 `_replan(force=True)` (버퍼 · 그래프 · 슬롯 전부 새로) 를 부른 벌과
        안 부른 벌이 롤아웃 · 갱신 · 정규화 통계까지 **비트로** 같은가.
    (2) 착취자 하나를 쉬게 하면 (0 석) Main 구간이 그만큼 늘고, 버퍼 크기 · `L.n` · 보상 가중치 (Main 구간 = 기준선) ·
        집계 칸이 새 구간을 따르고, 쉬는 착취자를 뺀 묶음으로 롤아웃 · 갱신이 돈다.  되돌리면 처음 좌석표로 돌아온다.
    """
    import shutil
    import tempfile
    if device != "cuda":
        return 0
    recs = {}
    for tag in ("plain", "replan"):
        root = Path(tempfile.mkdtemp(prefix="aircombat_rp_"))
        try:
            vec, lg, Ls = _step_graph_setup(device, seats, blk, T, root)
            for L, nm in zip(Ls[1:], lg.exp_names):
                L.name = nm
            acts = torch.zeros(vec.n, device=device, dtype=torch.int64)
            out = []
            for r in range(rollouts):
                if r == 1 and tag == "replan":
                    _replan(lg, vec, Ls[0], Ls[1:], force=True)
                collect_multi(vec, Ls, acts)
                for L in Ls:
                    b = L.buf
                    out += [x.clone() for x in (b.actions, b.rewards, b.episode_starts, b._values, b.log_probs,
                                                b.frames, b.advantages, b._returns, b.aux_target, L.starts)]
                train_multi([(L.model, L.aux) for L in Ls])
                _norm_graph(Ls)()
                for L in Ls:
                    out += [p.detach().clone() for p in L.model.policy.parameters()]
                    out += [x.clone() for x in L.model.policy.buffers()]
                out.append(vec.eng.S.clone())
            recs[tag] = out
            if tag == "replan":
                # (2) 착취자 aggro 휴식 -> 복귀
                b0 = [(L.lo, L.hi) for L in Ls]
                lg.set_exp_rest({"aggro"})
                _replan(lg, vec, Ls[0], Ls[1:])
                mh = lg.main_env_hi()
                lo_a, hi_a = lg.exp_env_span("aggro")
                rw = vec.rw
                k0 = next(iter(rw.w))
                base = float(rw._wb[0].get(k0, 0.0))
                okw = bool((rw.w[k0][:mh] == base).all())
                bkt = vec._exp_bucket
                okb = bool((bkt[:mh] == len(lg.exp_names)).all()) and hi_a == lo_a
                live = [L for L in Ls if L.n > 0]
                collect_multi(vec, live, acts)
                train_multi([(L.model, L.aux) for L in live])
                _norm_graph(live)()
                fin = all(bool(torch.isfinite(p).all()) for L in live for p in L.model.policy.parameters())
                rest_ok = (Ls[0].hi == mh and Ls[0].buf.B == mh == Ls[0].n and mh == b0[0][1] + (b0[2][1] - b0[2][0])
                           and Ls[2].n == 0 and okw and okb and fin)
                lg.set_exp_rest(set())
                _replan(lg, vec, Ls[0], Ls[1:])
                collect_multi(vec, Ls, acts)
                back_ok = [(L.lo, L.hi) for L in Ls] == b0 and all(L.buf.B == L.n for L in Ls)
            del vec, lg, Ls
        finally:
            shutil.rmtree(root, ignore_errors=True)
    bad = sum(int(not torch.equal(a, b)) for a, b in zip(recs["plain"], recs["replan"]))
    ok = bad == 0 and len(recs["plain"]) == len(recs["replan"]) and rest_ok and back_ok
    print(f"좌석 몰아주기 다시 짜기 -- (1) 좌석 그대로 다시 짠 벌 대 안 짠 벌 {rollouts} 롤아웃 + 갱신: 텐서 {len(recs['plain'])} 개 중 "
          f"불일치 {bad} (0 이어야 한다)  (2) 착취자 하나 0 석 휴식: Main 구간 · 버퍼 · 보상 가중치 · 집계 칸 · 갱신 "
          f"{'맞다' if rest_ok else '틀리다'}, 복귀 {'처음 좌석표' if back_ok else '어긋남'}   {'통과' if ok else '실패'}")
    return int(not ok)


def _check_league_skip(device: str = "cuda", seats: int = 12, blk: int = 96, T: int = 24,
                       version: int = 2) -> int:
    """얼린 상대 커널이 ace 좌석 몸통을 건너뛰어도(`fused_league.SKIP_ACE`) 롤아웃이 **비트까지**
    같은가 -- ace 좌석 logits 는 버려지고(ace 봇이 덮는다), 다른 좌석 값 · 표본 난수는 그대로여야 한다."""
    import shutil
    import tempfile
    import fused_league as FLg
    if device != "cuda":
        return 0
    recs = {}
    old = FLg.SKIP_ACE
    try:
        for on in (False, True):
            FLg.SKIP_ACE = on
            root = Path(tempfile.mkdtemp(prefix="aircombat_sk_"))
            try:
                vec, lg, Ls = _step_graph_setup(device, seats, blk, T, root, version)
                acts = torch.zeros(vec.n, device=device, dtype=torch.int64)
                out = []
                for _ in range(2):
                    collect_multi(vec, Ls, acts)
                    for L in Ls:
                        out += [L.buf.actions.clone(), L.buf.rewards.clone(), L.buf.log_probs.clone(),
                                L.buf.frames.clone()]
                    out += [vec.foe_stack.clone(), vec.eng.S.clone()]
                n_ace = int(lg.actor.skip.sum()) if getattr(lg.actor, "skip", None) is not None else 0
                recs[on] = out
                del vec, lg, Ls
            finally:
                shutil.rmtree(root, ignore_errors=True)
    finally:
        FLg.SKIP_ACE = old
    bad = sum(int(not torch.equal(a, b)) for a, b in zip(recs[False], recs[True]))
    ok = bad == 0 and n_ace > 0
    print(f"얼린 상대 ace 좌석 건너뛰기 (v{version}) -- 건너뛰는 좌석 (ace"
          f"{' · 고정 정책 v2 · v1' if version >= 3 else ''}) {n_ace} / {seats}, 2 롤아웃 x {T} 스텝: 켬 · 끔 "
          f"버퍼 · 상태 불일치 {bad} (0 이어야 한다)   {'통과' if ok else '실패'}")
    return int(not ok)


def _check_rollout_graphs(device: str = "cuda", per: int = 1024, T: int = 24) -> int:
    """롤아웃 끝 그래프(`_EndGraph`)와 정규화 그래프(`_NormGraph`) 가 eager 와 **비트까지** 같은가.

    v2 융합 정책 셋이 환경을 나눠 모는 `collect_multi` 를 두 번 돈다 (첫 번은 eager + 녹화,
    둘째는 재생).  재생 결과(GAE·return·aux 타깃·마스크)를 같은 입력의 eager 재계산과 댄다.
    정규화 통계는 같은 출발 상태에서 재생 한 번 / eager 한 번을 댄다.  마지막으로 가중치를
    **새 텐서로 갈아 끼우면** 서명이 바뀌어 다시 뜨는지 본다 (옛 주소를 읽는 고장 방지).
    """
    import fused_policy as FP
    from stable_baselines3.common.logger import Logger as _L
    if device != "cuda":
        return 0
    torch.backends.cuda.matmul.allow_tf32 = True
    K = 3
    vec = GpuVec(K * per, device=device, opponent="static", t_max=1.0, seed=31, graph="full",
                 log_envs=0, replay_env=None, obs_version=2)
    Ls = []
    for k in range(K):
        m = build(vec.obs_dim, vec.action_n, device, 31 + k, 4096, 10 ** 9, None, version=2)
        m.set_logger(_L(folder=None, output_formats=[]))
        b = _GpuBuffer(T, per, vec.obs_dim, device, N.GAMMA, N.GAE_LAMBDA, aux=True,
                       n_stack=vec.n_stack, aux_v2=True)
        m.rollout_buffer = b
        a = attach_aux(m, b, AUX2_COEF)
        FP.bind(m.policy, a)
        Ls.append(_Learner(f"g{k}", m, b, a, k * per, (k + 1) * per))
    vec.reset(seed=31)
    acts = torch.zeros(vec.n, device=device, dtype=torch.int64)
    collect_multi(vec, Ls, acts)                       # eager + 녹화
    eg = _end_graph(vec, Ls)
    cap0 = eg.call.captures
    collect_multi(vec, Ls, acts)                       # 재생
    outs = lambda: [x.clone() for L in Ls for x in (L.buf.advantages, L.buf._returns,  # noqa: E731
                                                     L.buf.aux_target, L.buf.aux_mask)]
    got = outs()
    eg._run()                                          # 같은 입력, eager
    want = outs()
    e1 = max(float((a.float() - b.float()).abs().max()) if not torch.equal(a, b) else 0.0
             for a, b in zip(got, want))
    replayed = eg.call.captures == cap0 == 1 and eg.call.g is not None
    # 판 경계·시간초과가 실제로 있었나 (GAE 의 next_non_terminal 을 밟았나)
    starts = sum(float(L.buf.episode_starts.sum()) for L in Ls)
    # 정규화 통계: 녹화(= 첫 호출) 뒤 같은 상태에서 재생 vs eager
    ng = _norm_graph(Ls)
    ng()
    fes = [fe for L in Ls for fe in (L.model.policy.pi_features_extractor,
                                     L.model.policy.vf_features_extractor)]
    st = lambda: [t.clone() for fe in fes for t in fe.buffers()]  # noqa: E731
    s0 = st()
    ng()
    g_state = st()
    for t, v in zip([t for fe in fes for t in fe.buffers()], s0):
        t.copy_(v)
    ng._run()
    e_state = st()
    e2 = max(float((a.double() - b.double()).abs().max()) if not torch.equal(a, b) else 0.0
             for a, b in zip(g_state, e_state))
    # 가중치를 새 텐서로 -- 서명이 바뀌어 eager 로 돌고 다시 떠야 한다
    L0 = Ls[0].model.policy
    w = L0.value_net.weight
    L0.value_net.weight = torch.nn.Parameter(w.detach().clone())
    FP.unbind(L0)
    FP.bind(L0, Ls[0].aux)
    collect_multi(vec, Ls, acts)
    recap = eg.call.captures == cap0 + 1
    ok = e1 == 0.0 and e2 == 0.0 and replayed and recap and starts > 0
    print(f"롤아웃 끝·정규화 그래프 -- 재생 vs eager: GAE·return·aux 최대차 {e1:.1e}, 정규화 통계 "
          f"최대차 {e2:.1e} (둘 다 0 이어야 한다), 재생됨 {replayed}, 판 시작 {starts:.0f}, "
          f"가중치 교체 뒤 다시 뜸 {recap}   {'통과' if ok else '실패'}")
    return int(not ok)


def _check_rollout_kernels(device: str = "cuda", T: int = 96, B: int = 3000) -> int:
    """롤아웃 끝 커널 셋 (`gpu/fused_rollout`) 을 torch 판과 댄다.

      GAE        advantages · returns **비트 동일** (판 시작 · 끝 섞임)
      aux 타깃   마스크 **동일**, 타깃 fp16 차이 1 ulp 이내이고 드물다 (교전 칸 합산 순서),
                 마스크 0 자리 정확히 0, 비유한 0 -- 판 경계 + 40 km 이탈 판을 섞는다
      정규화     갱신 뒤 shift · scale 상대차 1e-6 이내 (fp32 선묶음 합산 순서), count 같다
    """
    import copy
    import fused_rollout as FR
    if device != "cuda":
        return 0
    g = torch.Generator(device=device).manual_seed(5)
    buf = _GpuBuffer(T, B, 343, device, N.GAMMA, N.GAE_LAMBDA, aux=True, n_stack=1, aux_v2=True)
    buf.rewards.copy_(torch.randn(T, B, device=device, generator=g))
    buf._values.copy_(torch.randn(T, B, device=device, generator=g) * 3)
    buf.episode_starts.copy_((torch.rand(T, B, device=device, generator=g) < 0.02).float())
    lastv = torch.randn(B, 1, device=device, generator=g)
    dones = torch.rand(B, device=device, generator=g) < 0.05
    saved = FR.GAE_ON, FR.AUX_ON
    try:
        FR.GAE_ON = False
        buf.compute_returns_and_advantage(lastv, dones)
        a0, r0 = buf.advantages.clone(), buf._returns.clone()
        FR.GAE_ON = True
        buf.advantages.zero_(); buf._returns.zero_()
        buf.compute_returns_and_advantage(lastv, dones)
        ok1 = torch.equal(a0, buf.advantages) and torch.equal(r0, buf._returns)
        # aux: 실제 비슷한 상태 + 판 경계에서 40 km 이탈
        st = buf.states
        st.zero_()
        st[..., 0] = torch.randn(T, B, 2, device=device, generator=g) * 3000
        st[..., 1] = torch.randn(T, B, 2, device=device, generator=g) * 3000
        st[..., 2] = 5000 + torch.randn(T, B, 2, device=device, generator=g) * 500
        st[..., 3:6] = torch.randn(T, B, 2, 3, device=device, generator=g)
        st[..., 6:9] = torch.randn(T, B, 2, 3, device=device, generator=g) * 150
        far = torch.rand(B, device=device, generator=g) < 0.05
        st[:, far, :, 0:2] += 40_000.0 * (buf.episode_starts[:, far].cumsum(0) == 0).float()[..., None, None]
        buf.acc.copy_(torch.randn(T, B, 2, 3, device=device, generator=g) * 20)
        buf.hp.copy_(torch.rand(T, B, 2, device=device, generator=g))
        FR.AUX_ON = False
        buf.aux_target = buf.aux_mask = None
        buf.build_aux(AUX_SCALE_M)
        t0, m0 = buf.aux_target.clone(), buf.aux_mask.clone()
        FR.AUX_ON = True
        buf.aux_target = buf.aux_mask = None
        buf.build_aux(AUX_SCALE_M)
        t1, m1 = buf.aux_target, buf.aux_mask
        same_m = torch.equal(m0, m1)
        # fp16 ulp 차이
        i0 = t0.view(torch.int16).int()
        i1 = t1.view(torch.int16).int()
        ulp = (i0 - i1).abs()
        n_diff = int((ulp > 0).sum())
        max_ulp = int(ulp.max())
        w = m1.index_select(1, torch.tensor(AUX2_EXPAND, device=device))
        zero_ok = bool((t1[w == 0] == 0).all())
        fin = bool(torch.isfinite(t1).all())
        ok2 = same_m and max_ulp <= 1 and n_diff <= 1e-4 * t1.numel() and zero_ok and fin
    finally:
        FR.GAE_ON, FR.AUX_ON = saved
    # 정규화 통계
    torch.manual_seed(5)
    model = build(343, 9, device, 5, 4096, 10 ** 9, None, version=2)
    pa = model.policy
    pb = copy.deepcopy(pa)
    fr = (torch.randn(24, 4000, 343, device=device, generator=g) * 2 + 0.3).half()
    N.update_obs_norm(pa, fr)
    N.update_obs_norm(pb, fr, sums=FR.colstats(fr))
    rel = 0.0
    for fa, fb in ((pa.pi_features_extractor, pb.pi_features_extractor),
                   (pa.vf_features_extractor, pb.vf_features_extractor)):
        for k in ("shift", "scale"):
            x, y = getattr(fa, k).double(), getattr(fb, k).double()
            rel = max(rel, float(((x - y).abs() / x.abs().clamp(min=1e-12)).max()))
        rel = max(rel, float((fa.count - fb.count).abs()))
    ok3 = rel <= 1e-6
    ok = ok1 and ok2 and ok3
    print(f"롤아웃 끝 커널 -- GAE 비트 동일 {ok1} / aux 마스크 같음 {same_m}, 타깃 fp16 차 "
          f"{n_diff:,} 칸 (전체 {t1.numel():,}, 최대 {max_ulp} ulp), 마스크 0 자리 0 {zero_ok}, 유한 {fin} / "
          f"정규화 shift·scale 상대차 최대 {rel:.1e}   {'통과' if ok else '실패'}")
    return int(not ok)


def _check_boot_where(device: str = "cuda", version: int = 2) -> int:
    """잘린 판 부트스트랩 V 를 가린 행에서만 (`fused_policy.predict_values_where`).

    전 행 판(`predict_values`)과 **비트까지** 같아야 한다 -- 마스크 모양(전부 / 없음 / 드문드문 /
    절반 / 블록 경계), 행 수(Main·착취자 크기, 타일에 안 맞는 수), CUDA 그래프 재생 모두.
    가린 밖의 행은 정확히 0 이어야 한다 (`rew + gamma * vt * timeout` 이 그 행을 안 바꾼다).
    """
    import fused_policy as FP
    torch.backends.cuda.matmul.allow_tf32 = True
    model = build(343, 9, device, 23, 4096, 10 ** 9, None, version=version)
    buf = _GpuBuffer(4, 64, 343, device, N.GAMMA, N.GAE_LAMBDA, aux=True, n_stack=1,
                     aux_v2=True)
    aux = attach_aux(model, buf, AUX2_COEF)
    g = torch.Generator(device=device).manual_seed(23)
    # 정규화 통계가 항등이 아니게 (실제 학습처럼)
    N.update_obs_norm(model.policy, (torch.randn(8, 512, 343, device=device, generator=g) * 3
                                     + 1).half())
    fz = FP.bind(model.policy, aux)
    pol = model.policy
    worst, zero_bad, cases = 0.0, 0.0, 0
    with torch.no_grad():
        for n in (43648, 5456, 1000, 129):
            obs = (torch.randn(n, 343, device=device, generator=g) * 2).half().float()
            full = fz.predict_values(obs).reshape(-1)
            r = torch.rand(n, device=device, generator=g)
            masks = [torch.ones(n, dtype=torch.bool, device=device),
                     torch.zeros(n, dtype=torch.bool, device=device),
                     r < 0.001, r < 0.5, torch.arange(n, device=device) >= n - 130]
            for m in masks:
                v = pol.predict_values_where(obs, m)
                worst = max(worst, float((v[m] - full[m]).abs().max()) if bool(m.any()) else 0.0)
                if (v[m] != full[m]).any():
                    worst = max(worst, float("inf"))
                zero_bad = max(zero_bad, float(v[~m].abs().max()) if bool((~m).any()) else 0.0)
                cases += 1
        # CUDA 그래프: 캡처 뒤 마스크를 바꿔 재생
        n = 5456
        obs = (torch.randn(n, 343, device=device, generator=g) * 2).half().float()
        m = torch.zeros(n, dtype=torch.bool, device=device)
        out = {}

        def run():
            out["v"] = pol.predict_values_where(obs, m)
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(2):
                run()
        torch.cuda.current_stream().wait_stream(st)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            run()
        full = fz.predict_values(obs).reshape(-1)
        for frac in (0.0, 0.003, 0.7, 1.0):
            m.copy_(torch.rand(n, device=device, generator=g) < frac)
            gr.replay()
            v = out["v"]
            if (v[m] != full[m]).any() or (v[~m] != 0).any():
                worst = float("inf")
            cases += 1
    FP.unbind(pol)
    ok = worst == 0.0 and zero_bad == 0.0
    print(f"부트스트랩 V 가린 행 (v{version}) -- {cases} 경우 (전부/없음/드문/절반/경계 x 행 수 넷 + 그래프 재생 넷), "
          f"전 행 판과 최대차 {worst:.1e}, 가린 밖 최대 {zero_bad:.1e} (둘 다 0 이어야 한다)   "
          f"{'통과' if ok else '실패'}")
    return int(not ok)


def _check_train(device: str = "cuda", n: int = 2048, T: int = 16,
                 batch: int = 4096, aux_coef: float = AUX_COEF) -> int:
    """우리 `train_step` 과 SB3 `PPO.train()` 이 **같은 가중치**를 만드는지 본다.

    같은 롤아웃·같은 옵티마이저 상태·같은 난수(`get()` 의 `randperm`)에서 둘을
    각각 돌리고 정책 파라미터를 뺀다.  **최대오차 0 이어야 한다** -- 근사가
    아니라 기록 방식만 바꾼 것이므로 0 이 아니면 어딘가 식이 달라진 것이다.

    aux head 를 켠 채로 본다.  aux 손실을 엔트로피 항에 실어 보내는 자리가
    바로 식이 갈라지기 쉬운 곳이라, 켜고 재는 것이 맞다.

    `--kl-check epoch` 은 **조기중단이 걸릴 때만** SB3 와 다르다.  여기서는
    걸리지 않는 구간(무작위 초기화 + 한 번의 업데이트)에서 재므로 그 모드도
    0 이 나와야 한다 -- 걸릴 때의 차이는 문서로만 남긴다.
    """
    import copy
    from stable_baselines3.common.logger import Logger as _L

    def snapshot(model, aux):
        return (copy.deepcopy(model.policy.state_dict()),
                copy.deepcopy(model.policy.optimizer.state_dict()),
                copy.deepcopy(aux.state_dict()) if aux is not None else None,
                model._n_updates, float(model.ent_coef),
                # **aux 옵티마이저 상태까지** 되돌려야 한다.  Adam 모멘텀이
                # 다르면 head 가 다르게 움직이고, 그 손실의 경사가 몸통으로
                # 흘러 들어가 정책 가중치가 갈라진다 (처음에 빠뜨려서 8.9e-4).
                copy.deepcopy(aux.opt.state_dict()) if aux is not None else None)

    def restore(model, aux, snap):
        model.policy.load_state_dict(snap[0])
        model.policy.optimizer.load_state_dict(snap[1])
        if aux is not None and snap[2] is not None:
            aux.load_state_dict(snap[2])
        model._n_updates, model.ent_coef = snap[3], snap[4]
        if aux is not None and snap[5] is not None:
            aux.opt.load_state_dict(snap[5])

    vec = GpuVec(n, device=device, opponent="static", t_max=200.0, seed=3,
                 graph="full" if device == "cuda" else "off",
                 log_envs=0, replay_env=None, obs_version=_ST_V)
    aux_coef = _st_aux(aux_coef)
    model = build(vec.obs_dim, vec.action_n, device, 3, batch, 10 ** 9, None,
                  version=_ST_V)
    model.set_logger(_L(folder=None, output_formats=[]))
    model._current_progress_remaining = 1.0
    buf = _GpuBuffer(T, n, vec.obs_dim, device, N.GAMMA, N.GAE_LAMBDA,
                     aux=aux_coef > 0, n_stack=vec.n_stack, aux_v2=_ST_V >= 2)
    model.rollout_buffer = buf
    aux = attach_aux(model, buf, aux_coef)
    vec.reset(seed=3)
    collect(vec, model, buf, torch.zeros(n, device=device))

    snap = snapshot(model, aux)
    rng = torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()

    def run(fn):
        restore(model, aux, snap)
        if device == "cuda":
            torch.cuda.set_rng_state(rng)
        else:
            torch.set_rng_state(rng)
        model.logger.name_to_value.clear()
        fn()
        # bool 버퍼(v2 정규화의 `keep`)는 뺄셈이 안 되므로 실수로 적는다
        w = {k: (v.detach().clone().float() if v.dtype == torch.bool
                 else v.detach().clone())
             for k, v in model.policy.state_dict().items()}
        # 곡선에 찍히는 값도 같이 본다.  `train_step` 은 손실 기록과
        # `explained_variance` 를 **다시 쓴 것**이라, 가중치가 같아도 화면에
        # 찍히는 숫자가 갈릴 수 있다.  그쪽이 갈리면 사람이 곡선을 보고 내리는
        # 판단이 조용히 틀린다 -- 되돌릴 방법이 없기는 가중치와 같다.
        return w, dict(model.logger.name_to_value)

    # SB3 경로: `my_network._PPO.train()` (= SB3 `PPO.train()` + 앵커·엔트로피 제어)
    ref, ref_log = run(model.train)
    # SB3 는 에폭마다 `_n_updates` 를 하나 올리고 조기중단이면 끊는다 -- 몇 에폭 돌았나
    ref_epochs = model._n_updates - snap[3]
    print(f"업데이트 경로 대조 -- 환경 {n} x {T} 스텝, 미니배치 {batch:,}, "
          f"에폭 {model.n_epochs}, aux {aux_coef}, 관측 v{_ST_V}")
    bad = 0
    tk = model.target_kl
    for mode in ("batch", "epoch"):
        if mode == "epoch" and ref_epochs < model.n_epochs:
            # 조기중단이 걸렸다 (v3 는 이 합성 조건의 첫 갱신에서 approx_kl 이 문턱을 넘는다) -- epoch
            # 모드는 그때 SB3 와 **달라야 맞다** (위 머리말).  기계 자체는 target_kl 없이 댄다.
            print(f"    (SB3 가 {ref_epochs}/{model.n_epochs} 에폭에서 조기중단 -- epoch 모드는 "
                  f"target_kl 없이 댄다)")
            model.target_kl = None
            ref, ref_log = run(model.train)
        try:
            got, got_log = run(lambda: train_step(model, aux, mode))
        finally:
            model.target_kl = tk
        err = max(float((got[k] - ref[k]).abs().max()) for k in ref)
        ok = err == 0.0
        bad += int(not ok)
        print(f"    kl-check={mode:<6} 정책 가중치 최대오차 {err:.3e}   "
              f"{'통과' if ok else '실패 -- 0 이어야 한다'}")
        # 기록값.  SB3 가 안 찍는 키(`train/aux_loss` 등)는 견줄 대상이 없다.
        #
        # **두 개만 예외이고, 예외인 이유가 정확히 하나다: SB3 가 그 둘만
        # float32 로 리덕션한다.**  나머지는 `.item()`/`float()` 로 받은
        # **파이썬 float**(= float64) 을 `np.mean` 하므로 누산이 float64 다.
        #
        #     train/approx_kl          `.cpu().numpy()` -> np.float32 배열의 평균
        #     train/explained_variance `np.var` (float32 배열)
        #
        # 우리 쪽은 둘 다 더 정확한 쪽으로 잰다 (approx_kl 은 float64 누산,
        # explained_variance 는 GPU 텐서).  값이 같은 float32 눈금 안에서
        # 리덕션 **트리만** 다르므로 마지막 비트가 남는다 -- 실측 8.1e-10 과 0.
        # 0 으로 맞추려면 T x B 짜리 두 배열을 호스트로 내려 numpy 로 재는
        # 수밖에 없는데, 그것이 바로 걷어낸 그 동기화다 (기본 롤아웃에서 33 MB).
        # 둘 다 **기록 전용**이라 가중치로 흘러가지 않는다 -- 조기중단은 누적값이
        # 아니라 미니배치의 `approx_kl` 을 직접 보고, 그쪽은 이 누산을 안 탄다.
        # **나머지 열한 개는 정확히 0 을 요구한다.**
        F32_ULP = 2e-7
        LOOSE = ("train/approx_kl", "train/explained_variance")
        shared = sorted(set(ref_log) & set(got_log))
        worst, where, loose = 0.0, "", {}
        for k in shared:
            d = abs(float(got_log[k]) - float(ref_log[k]))
            if k in LOOSE:
                loose[k] = d
                continue
            if d > worst:
                worst, where = d, k
        miss = sorted(set(ref_log) - set(got_log))
        # v2 는 망이 넓고 관측이 fp16 이라 두 리덕션 트리의 끝자리 차이가 한 칸 더 난다
        # (실측 explained_variance 2.4e-07) -- `_check_multi` 와 같은 1e-6 로 본다.
        _lt = F32_ULP if _ST_V == 1 else 1e-6
        ok2 = (worst == 0.0 and not miss
               and all(v <= _lt for v in loose.values()))
        bad += int(not ok2)
        print(f"    {'':<15} 기록값 {len(shared) - len(loose)} 개 최대오차 "
              f"{worst:.3e}{'' if not where else f' ({where})'}"
              + "".join(f" / {k.split('/')[1]} {v:.3e}"
                        for k, v in sorted(loose.items()))
              + f" (float32 둘은 <= {_lt:.0e})"
              + ("" if not miss else f"  빠진 키 {miss}")
              + f"   {'통과' if ok2 else '실패'}")
    return bad


def _upd_state(model, aux) -> tuple:
    """업데이트가 건드리는 것 전부의 사본: 가중치·aux·두 옵티마이저 상태, 기록값.

    🔴 **Adam 상태가 없는 파라미터는 0 으로 적는다.**  eager 경로는 첫 실제 갱신
    때 모멘텀을 만들고(지연 초기화), 그래프 경로는 캡처 전 예열에서 0 으로 미리
    만든다 (`_Slot._graph`).  갱신이 한 번도 안 일어난 정책(첫 업데이트의 첫
    미니배치에서 멈춘 경우)은 한쪽이 "없음", 한쪽이 "0" 인데, Adam 의 지연
    초기화가 바로 0 이라 **값으로는 같다** -- 그 차이 하나만 여기서 접는다.
    """
    # bool 버퍼(v2 정규화의 `keep`)는 뺄셈이 안 되므로 실수로 적는다
    out = {f"w.{k}": (v.detach().clone().float() if v.dtype == torch.bool
                      else v.detach().clone())
           for k, v in model.policy.state_dict().items()}
    opts = [("adam", model.policy.optimizer)]
    if aux is not None:
        out.update({f"aux.{k}": v.detach().clone() for k, v in aux.state_dict().items()})
        opts.append(("aux_adam", aux.opt))
    for tag, o in opts:
        for j, p in enumerate(o.param_groups[0]["params"]):
            st = o.state.get(p) or {"step": torch.zeros(()), "exp_avg": torch.zeros_like(p),
                                    "exp_avg_sq": torch.zeros_like(p)}
            for k, v in st.items():
                out[f"{tag}.{j}.{k}"] = v.detach().to(p.device, torch.float32).clone()
    log = dict(model.logger.name_to_value)
    log.update({"n_updates": model._n_updates, "ent_coef_next": float(model.ent_coef)})
    return out, log


def _check_update_graph(device: str = "cuda", n: int = 2048, T: int = 16,
                        batch: int = 3000, aux_coef: float = AUX_COEF) -> int:
    """업데이트 CUDA 그래프가 eager 와 **같은 값**을 내는가 -- 여러 업데이트에 걸쳐.

    `_check_multi` 가 그래프 한 번(= 첫 업데이트, 캡처 직후)을 eager 와 댄다면,
    이것은 **재생**을 본다: 같은 출발점에서 업데이트 세 번을 eager 로 한 번,
    그래프로 한 번 돌려 매 업데이트 뒤를 댄다.  업데이트 사이에

        * **lr 을 바꾼다** (3e-4 -> 1e-4 -> 5e-4).  그래프가 캡처 당시 lr 을 박아
          두었다면 둘째 업데이트부터 갈린다.
        * `ent_coef` 는 제어기가 매번 바꾼다 (손실 계수 -- 역시 박히면 갈린다).
        * 그래프는 **다시 뜨지 않아야** 한다 (객체가 그대로여야 한다).  다시 뜨면
          위 두 가지를 "재캡처로" 맞춘 것이라 시험이 아니다.

    롤아웃 32,768 을 미니배치 3,000 으로 가르므로 꼬리 조각(2,768)의 그래프도 같이
    재생된다.  **최대오차 0** 을 요구한다 -- 그래프는 같은 커널을 같은 순서로
    다시 틀 뿐이다.
    """
    import copy
    from stable_baselines3.common.logger import Logger as _L

    vec = GpuVec(n, device=device, opponent="static", t_max=200.0, seed=9,
                 graph="full", log_envs=0, replay_env=None, obs_version=_ST_V)
    aux_coef = _st_aux(aux_coef)
    model = build(vec.obs_dim, vec.action_n, device, 9, batch, 10 ** 9, None,
                  version=_ST_V)
    model.set_logger(_L(folder=None, output_formats=[]))
    model._current_progress_remaining = 1.0
    buf = _GpuBuffer(T, n, vec.obs_dim, device, N.GAMMA, N.GAE_LAMBDA,
                     aux=aux_coef > 0, n_stack=vec.n_stack, aux_v2=_ST_V >= 2)
    model.rollout_buffer = buf
    aux = attach_aux(model, buf, aux_coef)
    vec.reset(seed=9)
    collect(vec, model, buf, torch.zeros(n, device=device))
    s0 = copy.deepcopy((model.policy.state_dict(), model.policy.optimizer.state_dict(),
                        aux.state_dict(), aux.opt.state_dict(), float(model.ent_coef)))
    rng = torch.cuda.get_rng_state()
    lrs = (3e-4, 1e-4, 5e-4)
    sched = model.lr_schedule

    def run(graph):
        model.policy.load_state_dict(s0[0])
        model.policy.optimizer.load_state_dict(copy.deepcopy(s0[1]))
        aux.load_state_dict(s0[2])
        aux.opt.load_state_dict(copy.deepcopy(s0[3]))
        model.ent_coef, model._n_updates = s0[4], 0
        aux.stat_t.zero_()
        torch.cuda.set_rng_state(rng)
        out, gids = [], []
        try:
            for lr in lrs:
                model.lr_schedule = (lambda _p, _lr=lr: _lr)
                model.logger.name_to_value.clear()
                train_step(model, aux, "batch", graph=graph)
                out.append(_upd_state(model, aux))
                gids.append(sorted(id(g) for g, _ in _slot(model, aux).graphs.values()))
        finally:
            model.lr_schedule = sched
        return out, gids

    ref, _ = run(False)
    got, gids = run(True)
    print(f"업데이트 그래프-eager 대조 -- 환경 {n} x {T} 스텝, 미니배치 {batch:,} "
          f"(꼬리 {n * T % batch:,}), 업데이트 {len(lrs)} 번, lr {lrs}")
    bad = 0
    for u, ((gs, gl), (rs, rl)) in enumerate(zip(got, ref)):
        werr = max(float((gs[k] - rs[k]).abs().max()) for k in rs)
        lerr = max(abs(float(gl[k]) - float(rl[k])) for k in rl)
        miss = (set(gs) ^ set(rs)) | (set(gl) ^ set(rl))
        ok = werr == 0.0 and lerr == 0.0 and not miss
        bad += int(not ok)
        print(f"    업데이트 {u + 1}  lr {lrs[u]:.0e}  ent_coef {float(rl['train/ent_coef']):.4f}"
              f"   가중치·Adam·aux 최대오차 {werr:.3e}  기록값 최대오차 {lerr:.3e}"
              + ("" if not miss else f"  키 불일치 {sorted(miss)[:4]}")
              + f"   {'통과' if ok else '실패 -- 0 이어야 한다'}")
    same = len(gids[0]) == 2 and all(g == gids[0] for g in gids)
    bad += int(not same)
    print(f"    그래프 {len(gids[0])} 개 (꽉 찬 조각 + 꼬리), 업데이트 사이에 "
          + ("다시 뜨지 않았다   통과" if same else f"다시 떴다 {gids}   실패"))
    return bad


def _check_multi(device: str = "cuda", per: int = 512, T: int = 16,
                 batch: int = 3000, aux_coef: float = AUX_COEF) -> int:
    """착취자 넷의 **한 루프 갱신**(`train_multi`)이 따로 돈 것과 같은가.

    같은 롤아웃(`collect_multi` 한 번, 정책 넷이 환경 구간을 나눠 몬다)·같은
    가중치·같은 옵티마이저 상태에서 셋을 돌려 **정책마다** 댄다.

        (a) 옛 방식   정책마다 `train_step` 을 **차례로**, 그래프 없이 (eager)
        (b) SB3       정책마다 `my_network._PPO.train()` (= SB3 `PPO.train()`)
                      -- 우리 코드와 독립인 기준.  batch 모드만 있다
        (c) 새 방식   `train_multi` 한 번, **CUDA 그래프로** (학습과 같은 길)

    **조기중단이 정책마다 다르게 걸리게** 문턱을 박는다 -- 넷 중 하나만 중간에
    멈추고 나머지는 계속 도는 경우가 이 코드의 핵심이라, 그것을 못 밟으면 검사를
    실패로 친다 (덮지 못한 채 통과하는 것이 제일 나쁘다):

        0  target_kl None          끝까지 돈다
        1  마지막 에폭 approx_kl 의 절반쯤   중간 에폭에서 멈춘다
        2  0.03 (실제 값)          (이 구간에선 안 걸린다)
        3  1e-12                   첫 에폭 첫 몇 미니배치에서 멈춘다

    롤아웃 `T x per` = 8,192 를 미니배치 3,000 으로 가르므로 마지막 조각이 2,192 로
    **짧다** -- 짧은 꼬리 조각도 같이 밟는다.  Adam 상태도 일부러 다르게 시작한다
    (0 번은 두 번, 1 번은 한 번 미리 갱신, 2·3 번은 빈 상태 = 첫 갱신의 지연 초기화).

    난수는 **순열만** 맞춘다.  새 방식은 에폭마다 정책 넷의 순열을 차례로 뽑고
    옛 방식은 정책 하나의 열 에폭을 먼저 뽑는다 (`train_multi` 앞 주석) -- 그래서
    (c) 가 정책·에폭마다 받은 순열을 적어 두었다가 (a)·(b) 에 같은 것을 먹인다.
    **최대오차 0** 을 요구한다 (b 의 float32 기록값 둘만 예외 -- 아래 `F32_REL`).
    """
    import copy
    from stable_baselines3.common.logger import Logger as _L

    K = 4
    vec = GpuVec(K * per, device=device, opponent="static", t_max=200.0, seed=5,
                 graph="full" if device == "cuda" else "off",
                 log_envs=0, replay_env=None, obs_version=_ST_V)
    aux_coef = _st_aux(aux_coef)
    Ls = []
    for k in range(K):
        m = build(vec.obs_dim, vec.action_n, device, 7 + k, batch, 10 ** 9, None,
                  version=_ST_V)
        if _ST_V >= 2:
            # 이 검사는 "정책마다 다른 에폭에서 멈추는" 묶음 갱신 기계를 본다 -- 에폭 수와
            # 무관한 기계라, v2 도 에폭 10 으로 돌려 "중간 멈춤" 을 확실히 밟는다.  v2 의
            # 4 에폭 자체는 `_check_train` · `_check_update_graph` 가 본다.  (4 에폭이면
            # 첫 에폭부터 approx_kl 이 크고 거의 안 자라 문턱을 어디 둬도 흔들렸다.)
            m.n_epochs = 10
        m.set_logger(_L(folder=None, output_formats=[]))
        m._current_progress_remaining = 1.0
        m._ent_target = 1.8                              # 착취자처럼
        m.ent_coef = (0.003, 0.01, 0.02, 0.005)[k]       # 계수도 정책마다 다르게
        b = _GpuBuffer(T, per, vec.obs_dim, device, N.GAMMA, N.GAE_LAMBDA,
                       aux=aux_coef > 0, n_stack=vec.n_stack, aux_v2=_ST_V >= 2)
        m.rollout_buffer = b
        Ls.append(_Learner(f"e{k}", m, b, attach_aux(m, b, aux_coef),
                           k * per, (k + 1) * per))
    vec.reset(seed=5)
    collect_multi(vec, Ls, torch.zeros(vec.n, device=device, dtype=torch.int64))
    for k, reps in ((0, 2), (1, 1)):                     # Adam 상태를 다르게
        for _ in range(reps):
            train_step(Ls[k].model, Ls[k].aux, "batch")

    def snap(L):
        m, a = L.model, L.aux
        return copy.deepcopy((m.policy.state_dict(), m.policy.optimizer.state_dict(),
                              a.state_dict(), a.opt.state_dict(),
                              m._n_updates, float(m.ent_coef)))

    def restore(L, s):
        m, a = L.model, L.aux
        m.policy.load_state_dict(s[0])
        # 🔴 **deepcopy 해서 싣는다.**  `Optimizer.load_state_dict` 는 같은 디바이스·
        # dtype 텐서를 `.to()` 로 넘겨 **복사 없이** 제 상태로 삼는다 -- 그러면 다음
        # 갱신이 스냅샷의 모멘텀을 제자리에서 고쳐, 두 번째 복원부터 다른 출발점이
        # 된다 (처음에 그래서 미리 갱신해 둔 0 번만 2.6e-3 이 갈렸다).
        m.policy.optimizer.load_state_dict(copy.deepcopy(s[1]))
        a.load_state_dict(s[2])
        a.opt.load_state_dict(copy.deepcopy(s[3]))
        m._n_updates, m.ent_coef = s[4], s[5]
        a.stat_t.zero_()
        m.logger.name_to_value.clear()

    def state(L):
        return _upd_state(L.model, L.aux)

    s0 = [snap(L) for L in Ls]
    rng = torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()

    def reset_all():
        for L, s in zip(Ls, s0):
            restore(L, s)
        if device == "cuda":
            torch.cuda.set_rng_state(rng)
        else:
            torch.set_rng_state(rng)

    # 1 번의 문턱: **본 실행과 같은 궤적을 한 번 미리** 돌려 정한다.  1 번만 문턱 없이,
    # 나머지는 본 실행과 같은 문턱으로 `train_multi` 를 부르면 -- 멈춘 정책은 순열을 더
    # 안 뽑으므로 -- 1 번이 멈추기 전까지 본 실행과 순열·가중치가 비트 단위로 같다.
    # 그 에폭별 approx_kl 최대에서 "가운데 에폭 j 가 처음으로 지금까지의 최대를 넘는"
    # 자리를 골라 그 사이에 문턱을 두면 **정확히 에폭 j 에서** 멈춘다 (batch 모드도 같은
    # 에폭 안에서 멈춘다).  🔴 전에는 따로 한 번 돌린 정책 하나(순열이 다르다)의 앞 다섯
    # 에폭별 KL 이 더 자라지 않아 한 번도 안 걸렸다 -- 문턱이 운에 기대고 있었다.
    fixed = (None, None, 0.03, 1e-12)
    for L, tk in zip(Ls, fixed):
        L.model.target_kl = tk
    ep_kl: list = []
    m1 = Ls[1].model
    orig_flag = _Slot.stop_flag

    def flag(self, kl_check, _o=orig_flag):
        if self.model is m1:
            ep_kl.append(float(self.ep_kl))
        return _o(self, kl_check)
    reset_all()
    _Slot.stop_flag = flag
    try:
        train_multi([(L.model, L.aux) for L in Ls], "epoch", graph=True)
    finally:
        _Slot.stop_flag = orig_flag
    n_ep = m1.n_epochs
    cand = [j for j in range(1, n_ep - 1) if ep_kl[j] > max(ep_kl[:j])]
    if cand:
        j = min(cand, key=lambda j: abs(j - n_ep // 2))
        x = 0.5 * (max(ep_kl[:j]) + ep_kl[j])
    else:                                   # 가운데서 새 최대가 없다 -- 아래 `covered` 가 잡는다
        x = max(ep_kl) * (1 + 1e-6)
    tks = (None, x / 1.5, 0.03, 1e-12)
    for L, tk in zip(Ls, tks):
        L.model.target_kl = tk

    print(f"착취자 묶음 갱신 대조 -- 정책 {K} x (환경 {per} x {T} 스텝), 미니배치 "
          f"{batch:,} (꼬리 {T * per % batch:,}), 에폭 {Ls[0].model.n_epochs}, aux {aux_coef}, "
          f"target_kl {['-' if t is None else f'{t:.2e}' for t in tks]}")
    bad = 0
    # SB3 가 float32 로 리덕션하는 기록값 둘 (`_check_train` 의 주석).  여기서는
    # **상대오차**로 본다 -- 정책 넷 중 explained_variance 가 -2.48 인 것이 있어
    # float32 눈금 자체가 2.4e-7 이고, 실측 차이가 9.5e-7 (4 ulp, 상대 3.8e-7) 였다.
    # 가중치로는 안 흘러가는 기록 전용 값이라 이것만 푼다.
    F32_REL = 1e-6
    LOOSE = ("train/approx_kl", "train/explained_variance")
    for mode in ("batch", "epoch"):
        # (c) 새 방식.  정책·에폭마다 뽑은 순열을 적는다.
        reset_all()
        perms = {id(L.model): [] for L in Ls}
        orig_new_epoch = _Slot.new_epoch

        def rec(self, _o=orig_new_epoch):
            _o(self)
            perms[id(self.model)].append(self.perm.clone())
        _Slot.new_epoch = rec
        try:
            train_multi([(L.model, L.aux) for L in Ls], mode, graph=True)
        finally:
            _Slot.new_epoch = orig_new_epoch
        got = [state(L) for L in Ls]
        stops = [len(perms[id(L.model)]) for L in Ls]

        # 옛 방식·SB3 는 같은 순열을 **자기 차례대로** 먹는다.
        def fed(fn):
            reset_all()
            q = [p for L in Ls for p in perms[id(L.model)]]
            real = torch.randperm

            def randperm(n, *a, **k):
                if not q:
                    raise RuntimeError("적어 둔 순열보다 더 뽑는다 -- 멈춘 에폭이 다르다")
                p = q.pop(0)
                if p.numel() != n:
                    raise RuntimeError("순열 길이가 다르다")
                return p.clone()
            torch.randperm = randperm
            try:
                for L in Ls:
                    fn(L)
            finally:
                torch.randperm = real
            if q:
                raise RuntimeError(f"적어 둔 순열이 {len(q)} 개 남는다 -- 멈춘 에폭이 다르다")
            return [state(L) for L in Ls]

        refs = [("옛 방식", fed(lambda L: train_step(L.model, L.aux, mode,
                                                    graph=False)))]
        if mode == "batch":
            refs.append(("SB3", fed(lambda L: L.model.train())))
        _ne = Ls[0].model.n_epochs
        covered = (stops[0] == _ne and 1 < stops[1] < _ne
                   and stops[3] == 1)
        print(f"    kl-check={mode:<6} 정책별 돈 에폭 {stops}  "
              + ("(끝까지 / 중간 멈춤 / 첫 에폭 멈춤 을 다 밟았다)" if covered else
                 "-- 🔴 멈춤 경우를 다 못 밟았다"))
        bad += int(not covered)
        for tag, ref in refs:
            werr, lerr, loose, miss, per_w = 0.0, 0.0, 0.0, set(), []
            for (gs, gl), (rs, rl) in zip(got, ref):
                per_w.append(max(float((gs[k] - rs[k]).abs().max()) for k in rs))
                werr = max(werr, per_w[-1])
                miss |= set(rs) ^ set(gs)
                for k in set(gl) & set(rl):
                    if tag == "SB3" and k in ("ent_coef_next",):
                        continue            # SB3 경로는 Main 목표(1.4)로 민다 -- 착취자 제어기가 아니다
                    d = abs(float(gl[k]) - float(rl[k]))
                    if tag == "SB3" and k in LOOSE:
                        loose = max(loose, d / max(1.0, abs(float(rl[k]))))
                    else:
                        lerr = max(lerr, d)
                if tag != "SB3":
                    miss |= set(gl) ^ set(rl)
            ok = werr == 0.0 and lerr == 0.0 and loose <= F32_REL and not miss
            bad += int(not ok)
            print(f"        vs {tag:<5} 가중치·Adam·aux 최대오차 {werr:.3e}  "
                  f"기록값 최대오차 {lerr:.3e}"
                  + (f" (float32 둘 상대 {loose:.1e} <= {F32_REL:.0e})" if tag == "SB3" else "")
                  + ("" if not miss else f"  키 불일치 {sorted(miss)[:4]}")
                  + ("" if not werr else f"  (정책별 {[f'{e:.1e}' for e in per_w]})")
                  + f"   {'통과' if ok else '실패 -- 0 이어야 한다'}")
    return bad


@torch.no_grad()
def _check_stack_rebuild(device: str = "cuda", n: int = 96,
                         t_max: float = 2.5, rollouts: int = 10) -> int:
    """`stack_rows` 가 다시 쌓은 입력이 정책이 **실제로 본** 것과 같은지 본다.

    관측 버퍼를 프레임 단위로 줄인 대가는 전부 여기에 있다.  재조립이 판
    경계에서 한 칸이라도 어긋나면 정책은 "있지도 않았던 과거"를 보고 배우는데,
    손실 곡선에는 그것이 안 나타난다.  그래서 **최대오차 0** 을 요구한다 --
    근사가 아니라 같은 식을 다르게 접은 것이므로 0 이어야 맞다.

    `t_max` 를 2.5 초로 줄여 **50 스텝**마다 판이 끝나게 하고 `T=64` 로 돌린다.
    gcd(50, 64) = 2 라 판 경계가 롤아웃 안의 짝수 자리를 차례로 훑고, 8 번째
    롤아웃에서 **앞 3 칸**에 떨어진다 -- 앞칸 이어받기와 그 마스킹이 실제로
    걸리는 유일한 경우다.  그 경우를 한 번도 못 밟으면 **검사를 실패로 친다**
    (덮지 못한 채 통과하는 것이 제일 나쁘다).
    """
    v = GpuVec(n, device=device, opponent="static", t_max=t_max, seed=11,
               graph=device == "cuda", bootstrap=False, log_envs=0,
               replay_env=None, obs_version=_ST_V)
    model = build(v.obs_dim, v.action_n, device, 0, 4096, 10 ** 9, None,
                  version=_ST_V)
    model.set_logger(Logger(folder=None, output_formats=[]))
    T = 64
    buf = _GpuBuffer(T, n, v.obs_dim, device, N.GAMMA, N.GAE_LAMBDA,
                     n_stack=v.n_stack)
    v.reset(seed=11)
    starts = torch.zeros(n, device=device)
    worst, edges, head = 0.0, 0, 0
    for _ in range(rollouts):
        buf.begin()
        ref = torch.zeros(T, n, v.obs_dim, device=device)
        for t in range(T):
            ref[t] = v.stack                       # 정책이 **실제로 본** 것
            buf.add_frame(v.frame)                 # 그 스택의 맨 뒤 프레임
            a, val, lp = model.policy(v.stack)
            _, rew, done, _ = v.step(a.reshape(-1))
            buf.add(a, rew, starts, val, lp)
            starts = done.to(torch.float32)
            edges += int(done.sum())
        torch.cumsum(buf.starts_ext, dim=0, out=buf._cum)
        idx = torch.arange(T * n, device=device)
        got = buf.stack_rows(idx).reshape(T, n, v.obs_dim)
        worst = max(worst, float((got - ref).abs().max()))
        head += int((buf.episode_starts[:3] > 0).sum())
    print(f"롤아웃 버퍼 재조립 대조 -- {rollouts} 롤아웃 x {T} 스텝 x {n} 환경, "
          f"판 경계 {edges} 회 (그 중 롤아웃 앞 3 칸 {head} 회)")
    # v2 는 스택이 없어(`lag` 0) "앞 3 칸" 경우가 없다 -- 재조립 일치만 본다.
    ok = worst == 0.0 and (head > 0 or buf.lag == 0)
    print(f"    최대오차 {worst:.3e}   "
          f"{'통과' if ok else ('실패 -- 0 이어야 한다' if worst else '실패 -- 앞 3 칸 경계를 한 번도 안 밟았다')}")
    print(f"    VRAM: 쌓아 저장 {T * n * v.obs_dim * 4 / 1e6:.1f} MB -> "
          f"프레임 저장 {(T + 3) * n * v.dim * 4 / 1e6:.1f} MB")
    return int(not ok)


# =============================================================================
# 보조 head 타깃 분포 -- 스케일을 재서 정한다
# =============================================================================

def aux_scan(args) -> int:
    """등속 외삽 잔차가 실제로 몇 미터인지 재고, 손실 크기의 비율을 같이 낸다.

    `AUX_SCALE_M` 과 `AUX_COEF` 를 눈대중으로 정하지 않기 위한 것이다.  타깃이
    O(1) 이어야 선형 head 하나가 따라갈 수 있고, aux 항이 정책 손실을 압도하면
    그것은 보조가 아니라 주작업이 된다.
    """
    dev = args.device
    vec = GpuVec(args.envs, device=dev, opponent=args.opponent,
                 n_slots=args.slots, t_max=args.t_max, seed=args.seed,
                 graph=("off" if args.no_graph else args.graph),
                 bootstrap=not args.no_boot, compile=args.compile,
                 log_envs=0, replay_env=None)
    model = build(vec.obs_dim, vec.action_n, dev, args.seed, args.batch_size,
                  args.steps, None)
    model.set_logger(Logger(folder=None, output_formats=[]))
    model._current_progress_remaining = 1.0
    buf = _GpuBuffer(args.n_steps, vec.n, vec.obs_dim, dev, N.GAMMA,
                     N.GAE_LAMBDA, aux=True)
    model.rollout_buffer = buf
    vec.reset(seed=args.seed)
    if args.opponent == "self":
        vec.set_opponents([_snapshot(model)])
    # **판 초반을 재면 안 된다.**  스폰 직후 수 초는 둘 다 거의 직선이라 잔차가
    # 3 m 대로 나오고, 그 숫자로 스케일을 잡으면 교전이 붙은 뒤 타깃이 10 배로
    # 튄다.  워밍업으로 판을 진행시킨 뒤 잰다.
    starts = torch.zeros(vec.n, device=dev)
    for _ in range(max(0, args.aux_warmup // args.n_steps)):
        starts, _ = collect(vec, model, buf, starts)
    collect(vec, model, buf, starts)

    # 스케일 1 로 다시 만들어 **미터 그대로** 본다
    tgt, msk = aux_targets(buf.states, buf.episode_starts, (1.0, 1.0))
    print(f"등속 외삽 잔차 -- 환경 {vec.n} x {args.n_steps} 스텝, 무작위 정책, "
          f"워밍업 {args.aux_warmup:,} 스텝 (= {args.aux_warmup * C.DT:.0f} s)\n")
    print(f"  {'지평':<14} {'유효표본':>10} {'|잔차| 중앙':>11} {'p90':>9} "
          f"{'p99':>9}   {'축별 표준편차 (body fwd/right/down) [m]':<40}")
    for j, (k, seat) in enumerate(AUX_HORIZON):
        v = tgt[..., 3 * j:3 * j + 3].reshape(-1, 3)
        m = msk[..., j].reshape(-1) > 0
        v = v[m]
        r = v.norm(dim=-1)
        q = torch.quantile(r, torch.tensor([0.5, 0.9, 0.99], device=r.device))
        sd = v.std(dim=0)
        who = "상대" if seat == 1 else "나"
        print(f"  {who} +{k * C.DT:.1f} s      {len(v):>10,} "
              f"{q[0]:>10.1f}m {q[1]:>8.1f}m {q[2]:>8.1f}m   "
              f"({sd[0]:.1f}, {sd[1]:.1f}, {sd[2]:.1f})")

    # 손실 크기 비교.  `AUX_COEF` 를 정하는 근거다.
    aux = attach_aux(model, buf, 1.0)          # 계수 1 로 붙여 크기만 본다
    buf.build_aux(AUX_SCALE_M)
    aux.stat_t.zero_()
    train_step(model, aux, args.kl_check)
    rows = dict(model.logger.name_to_value)
    a = rows.get("train/aux_loss", 0.0)
    pg = abs(rows.get("train/policy_gradient_loss", 0.0))
    vl = N.VF_COEF * rows.get("train/value_loss", 0.0)
    print(f"\n손실 크기 (한 업데이트 평균, `AUX_SCALE_M={AUX_SCALE_M}` 로 정규화)")
    print(f"  aux (head 둘 합)          {a:.4f}")
    print(f"  |policy_gradient_loss|    {pg:.4f}")
    print(f"  vf_coef x value_loss      {vl:.4f}")
    if a:
        print(f"\n  AUX_COEF={AUX_COEF} 이면 aux 항 = {AUX_COEF * a:.5f} "
              f"(정책 손실의 {AUX_COEF * a / max(pg, 1e-9):.2f} 배)")
    return 0


def aux_scan_v2(args) -> int:
    """v2 보조 타깃의 실측 분포와 손실 크기 -- `AUX2_SCALE` · `AUX2_COEF` 의 근거.

    `aux_scan` 과 같은 절차다: 워밍업으로 판을 진행시킨 뒤 롤아웃 한 벌을 모아
    **나눔수 1** 로 타깃을 다시 만들어 원래 단위로 본다.  잔차는 지평·좌석별로 세 축
    표준편차의 RMS 를, 나머지는 차원별 표준편차를 권장 나눔수로 찍는다.  그 나눔수로
    계수 1 짜리 aux 를 붙여 한 업데이트를 돌리고 `|policy_gradient_loss| / aux` 를
    권장 계수로 찍는다 (aux 합 x 계수 ~ 정책 손실).
    """
    global AUX2_SCALE
    dev = args.device
    vec = GpuVec(args.envs, device=dev, opponent=args.opponent,
                 n_slots=args.slots, t_max=args.t_max, seed=args.seed,
                 graph=("off" if args.no_graph else args.graph),
                 bootstrap=not args.no_boot, compile=args.compile,
                 log_envs=0, replay_env=None, obs_version=2)
    model = build(vec.obs_dim, vec.action_n, dev, args.seed, args.batch_size,
                  args.steps, None, version=2)
    model.set_logger(Logger(folder=None, output_formats=[]))
    model._current_progress_remaining = 1.0
    buf = _GpuBuffer(args.n_steps, vec.n, vec.obs_dim, dev, N.GAMMA,
                     N.GAE_LAMBDA, aux=True, n_stack=vec.n_stack, aux_v2=True)
    model.rollout_buffer = buf
    vec.reset(seed=args.seed)
    if args.opponent == "self":
        vec.set_opponents([_snapshot(model)])
    starts = torch.zeros(vec.n, device=dev)
    for _ in range(max(0, args.aux_warmup // args.n_steps)):
        starts, _ = collect(vec, model, buf, starts)
    collect(vec, model, buf, starts)
    tgt, msk = aux_targets_v2(buf.states, buf.acc, buf.hp, buf.episode_starts,
                              [1.0] * AUX2_DIM)
    tgt, msk = tgt.reshape(-1, AUX2_DIM), msk.reshape(-1, len(AUX2_GROUPS))
    print(f"v2 보조 타깃 -- 환경 {vec.n} x {args.n_steps} 스텝, 무작위 정책, "
          f"상대 {args.opponent}, 워밍업 {args.aux_warmup:,} 스텝\n")
    rec, col = [], 0
    names = ([f"잔차 {'상대' if st == 1 else '나'} +{k * C.DT:.1f}s" for k, st in AUX2_RESID]
             + [f"교전 +{k * C.DT:.0f}s" for k in AUX2_ENG] + ["피해 2s"])
    sub = {3: ("fwd", "right", "down"),
           5: ("ATA sin", "ATA cos", "AA sin", "AA cos", "거리 m"),
           2: ("준", "받은")}
    for gi, w in enumerate(AUX2_GROUPS):
        m = msk[:, gi] > 0
        v = tgt[m, col:col + w]
        sd = v.std(dim=0)
        if w == 3:
            q = torch.quantile(v.norm(dim=-1), torch.tensor([0.5, 0.9], device=dev))
            r = float(torch.sqrt((sd * sd).mean()))
            rec += [r] * 3
            print(f"  {names[gi]:<16} 유효 {int(m.sum()):>9,}  |v| 중앙 {q[0]:7.2f} p90 {q[1]:7.2f}"
                  f"  축 표준편차 ({sd[0]:.2f}, {sd[1]:.2f}, {sd[2]:.2f})  -> 나눔수 {r:.2f}")
        else:
            rec += [float(x) for x in sd]
            print(f"  {names[gi]:<16} 유효 {int(m.sum()):>9,}  표준편차 "
                  + ", ".join(f"{nm} {float(x):.4g}" for nm, x in zip(sub[w], sd)))
        col += w
    AUX2_SCALE = tuple(max(x, 1e-3) for x in rec)
    aux = attach_aux(model, buf, 1.0)
    buf.build_aux(AUX_SCALE_M)
    aux.stat_t.zero_()
    train_step(model, aux, args.kl_check)
    rows = dict(model.logger.name_to_value)
    a = rows.get("train/aux_loss", 0.0)
    pg = abs(rows.get("train/policy_gradient_loss", 0.0))
    vl = N.VF_COEF * rows.get("train/value_loss", 0.0)
    print(f"\n권장 나눔수 AUX2_SCALE = ({', '.join(f'{x:.4g}' for x in AUX2_SCALE)})")
    print(f"손실 크기 (한 업데이트 평균, 위 나눔수로)")
    print(f"  aux (head 둘 합)          {a:.4f}")
    print(f"  |policy_gradient_loss|    {pg:.4f}")
    print(f"  vf_coef x value_loss      {vl:.4f}")
    if a:
        print(f"  권장 AUX2_COEF ~ {pg / a:.4g}  (지금 {AUX2_COEF})")
    return 0


# =============================================================================
# 속도 측정
# =============================================================================

def bench(args) -> int:
    """롤아웃 / 업데이트 / 전체를 따로 잰다.  CPU 경로 4,200 steps/s 와 견준다.

    **`train()` 이 켜는 것을 여기서도 전부 켠다.**  안 켜면 이 표로 고른
    기본값이 실제 학습과 **다른 기계에서 잰 것**이 된다.  2026-09-17 에 넷이
    어긋나 있었고, 넷 다 한 방향(업데이트를 낮게, 롤아웃을 낮게)이 아니라
    서로 반대로 틀려서 무릎의 자리가 흔들렸다:

        TF32          안 켬.  업데이트 644,597 -> 753,513 steps/s (+17 %)
        리그          안 씀.  `--league` 가 기본 켜짐인데 벤치만 내장 슬롯
                      루프를 돌았다.  롤아웃 829,208 -> 941,816 (+14 %)
        aux head      안 붙임.  `--aux-coef` 가 기본 0.1 인데 `train_step(model,
                      None)` 으로 불렀다.  업데이트를 **20 % 높게** 잰다
                      (환경 65,472 에서 740,790 대신 890,714)
        판 기록       `log_envs=0`, `drain_episodes()` 미포함.  실제 기본은
                      1,024 이고 이터당 유일한 호스트 동기화가 거기다
    """
    dev = args.device
    torch.set_num_threads(N.MAIN_THREADS)
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"device={dev}  상대={args.opponent}  "
          f"그래프={'off' if args.no_graph else args.graph}  "
          f"부트스트랩={'off' if args.no_boot else 'on'}  "
          f"리그={'on' if args.league else 'off'}  TF32=on")
    print(f"\n{'환경':>7} {'롤아웃':>11} {'미니배치':>9} {'전체/s':>11} "
          f"{'롤아웃/s':>11} {'업데이트/s':>11} {'upd%':>5} {'기록s':>6} "
          f"{'이터초':>7} {'이터/s':>7} {'경사/s':>7} {'VRAM':>7} {'캡처s':>6}")
    for envs in args.sweep_envs:
        for bs in args.sweep_batch:
          try:
            if dev == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            # **리그를 같이 단다.**  `--league` 가 기본 켜짐인데 벤치만 빼면
            # 롤아웃을 낮게 잰다 (환경 16,368 에서 829,208 -> 941,816 steps/s):
            # 좌석 48 개를 bmm 으로 한 번에 도는 쪽이 내장 슬롯 루프보다 빠르다.
            lg = None
            if args.league:
                import shutil

                import league as _league
                bd = RUNS_DIR / "_bench"
                shutil.rmtree(bd, ignore_errors=True)
                (bd / "replays").mkdir(parents=True, exist_ok=True)
                lg = _league.League(bd, n_envs=envs, device=dev,
                                    seats=args.seats)
            t_cap = time.perf_counter()
            vec = GpuVec(envs, device=dev, opponent=args.opponent,
                         n_slots=args.slots, t_max=args.t_max, seed=0,
                         graph=("off" if args.no_graph else args.graph),
                         bootstrap=not args.no_boot, compile=args.compile,
                         log_envs=args.log_envs, league=lg,
                         replay_env=("seats" if args.replays else None))
            t_cap = time.perf_counter() - t_cap      # 그래프 캡처까지 포함
            model = build(vec.obs_dim, vec.action_n, dev, 0, bs, 10 ** 9,
                          None)
            buf = _GpuBuffer(args.n_steps, vec.n, vec.obs_dim, dev, N.GAMMA,
                             N.GAE_LAMBDA, aux=args.aux_coef > 0)
            model.rollout_buffer = buf
            model._current_progress_remaining = 1.0
            model.set_logger(Logger(folder=None, output_formats=[]))
            # aux head 도 붙인다 -- 안 붙이면 업데이트를 11 % 높게 잰다
            bx = attach_aux(model, buf, args.aux_coef)
            vec.reset(seed=0)
            if lg is not None:
                lg.snapshot(model)
                # ace 좌석까지 **같이 잰다** -- 학습이 실제로 도는 모양이 그것이고,
                # ace 델타는 그래프 밖에서 계산되므로 빼면 롤아웃을 낙관적으로 잰다.
                lg.ensure_ace()
                lg.seat_plan()
                lg.bind_actors()
                vec.mark_tainted()
            elif args.opponent == "self":
                vec.set_opponents([_snapshot(model)])
            starts = torch.zeros(vec.n, device=dev)
            rollout = args.n_steps * vec.n

            starts, _ = collect(vec, model, buf, starts)     # 워밍업
            train_step(model, bx, args.kl_check)
            vec.drain_episodes()
            _sync(dev)

            tr = tu = td = 0.0
            reps = max(1, args.reps)
            for _ in range(reps):
                a = time.perf_counter()
                starts, _ = collect(vec, model, buf, starts)
                _sync(dev)
                b = time.perf_counter()
                model.num_timesteps += rollout
                train_step(model, bx, args.kl_check)
                _sync(dev)
                c = time.perf_counter()
                # **판 기록 내리기까지 이터에 넣는다.**  이터당 유일한 호스트
                # 동기화이고, `--log-envs` 를 키우면 여기가 자란다.  빼고 재면
                # 이터초가 실제 학습보다 짧게 나온다.
                vec.drain_episodes()
                tr += b - a
                tu += c - b
                td += time.perf_counter() - c
            n = rollout * reps
            it_s = (tr + tu + td) / reps              # 이터 하나에 실제로 걸리는 시간
            # 롤아웃당 경사 갱신 횟수.  `target_kl` 이 안 걸린다는 가정이고,
            # 실제로 지금 구간의 approx_kl 은 0.006~0.012 로 0.045 아래다.
            grads = N.N_EPOCHS * -(-rollout // bs)
            peak = (torch.cuda.max_memory_allocated() / 2 ** 30
                    if dev == "cuda" else 0.0)
            print(f"{envs:>7,} {rollout:>11,} {bs:>9,} "
                  f"{n / (tr + tu + td):>11,.0f} "
                  f"{n / tr:>11,.0f} {n / tu:>11,.0f} "
                  f"{tu / (tr + tu + td):>4.0%} {td / reps:>6.2f} "
                  f"{it_s:>7.2f} {1 / it_s:>7.3f} {grads / it_s:>7.1f} "
                  f"{peak:>6.2f}G {t_cap:>6.1f}")
            del vec, model, buf, lg
          except RuntimeError as e:                    # OOM 은 벽이므로 적고 넘어간다
            print(f"{envs:>7,} {args.n_steps * envs:>11,} {bs:>9,}   "
                  f"실패 -- {str(e).splitlines()[0][:70]}")
            for k in ("vec", "model", "buf"):
                locals().pop(k, None)
          finally:
            if dev == "cuda":
                torch.cuda.empty_cache()
    if args.league:                      # 벤치가 만든 임시 리그 폴더는 치운다
        import shutil
        shutil.rmtree(RUNS_DIR / "_bench", ignore_errors=True)
    print(f"\nCPU 경로(JSBSim 러너 28) = 4,200 steps/s"
          f"   (경사/s 는 CPU 가 47: 롤아웃 3,584 를 1.17 회/s x 40 갱신)")
    return 0


# =============================================================================

def main(argv=None) -> int:
    # 착취자 목록·좌석의 기본값은 `league` 가 정한다 -- 여기 사본을 두지 않는다.
    import league as _Lg
    _EXP_DEFAULT = _Lg.EXPLOITER_PROFILES
    _EXP_SEATS_DEFAULT = _Lg.EXPLOITER_SEATS_EACH
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=1_000_000_000_000)
    ap.add_argument("--envs", type=int, default=ENVS)
    ap.add_argument("--n-steps", type=int, default=N_STEPS,
                    # 🔴 숫자를 글로 적지 않는다.  전에 "기본 64" 라고 박아 두었다가
                    # `N_STEPS` 를 96 으로 올린 뒤에도 도움말만 64 로 남았다.
                    help=f"롤아웃 길이.  기본 {N_STEPS} -- `my_network.N_STEPS`(128) 와 "
                         "다르고, 그 근거는 파일 머리말에 있다")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--opponent", default="self",
                    choices=("self", "ace", "static"))
    ap.add_argument("--slots", type=int, default=SLOTS)
    ap.add_argument("--snapshot-every", type=int, default=SNAPSHOT_EVERY)
    ap.add_argument("--t-max", type=float, default=_TRAIN_T_MAX,
                    help="판 제한시간 [s].  기본 my_env_config.TRAIN_T_MAX (교수님 배틀 120)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bc", default=N.INIT_FROM,
                    help="BC 워밍스타트 가중치.  **기본은 없음**이다 -- 사용자가 "
                         "BC 를 껐다 (my_network.INIT_FROM=None, BC_ANCHOR=0). "
                         "정책이 여러 스타일을 찾는 것을 BC 가 한 스타일로 "
                         "끌어당겨서다.  그래서 --scratch 는 지금 기본과 같다")
    ap.add_argument("--kick", default=None,
                    help="킥스타트 선생 정책 zip (구조가 달라도 된다).  가중치는 안 싣고 KL 앵커만")
    ap.add_argument("--kick-w", type=float, default=1.0, help="킥스타트 KL 가중치")
    ap.add_argument("--kick-hold", type=float, default=2e9, help="이 스텝(실행 누적)까지 가중치 유지")
    ap.add_argument("--kick-end", type=float, default=6e9, help="이 스텝에서 가중치 0")
    ap.add_argument("--absorb-alt", default=None,
                    help="흡수 일찍 떼기 목표 고도 [ft]: Main 의 최근 20 이터 평균 최저 고도 (rollout/min_alt_ft_mean) 가 "
                         "이 이하면 끝.  안 주면 선생 실행의 progress.json 에서 선생 이터 +-2000 평균을 잰다 "
                         "(못 찾으면 고도 조건 없음).  off 면 끔")
    ap.add_argument("--absorb", default=None,
                    help="흡수 (킥스타팅, gpu/absorb.py): <선생 zip>[:<이터 수, 기본 400>[:<시작 lambda, 기본 1>]].  "
                         "켠 이터부터 그 이터 수 동안 Main 손실에 lambda * KL(선생 || 학생) (Main 롤아웃 상태) 을 더하고 "
                         "lambda 는 0 까지 선형으로 준다.  선생은 관측 판 · 행동 격자가 달라도 된다.  이어받기는 run.json 의 "
                         "시작 이터를 따른다 (같은 값을 다시 줘도, 안 줘도 이어진다).  off 면 남은 일정을 끈다")
    ap.add_argument("--scratch", action="store_true",
                    help="BC 워밍스타트 없이 무작위 초기화에서 출발 (지금은 기본)")
    ap.add_argument("--resume", default=None, help="runs/<이름> 에서 이어받기")
    ap.add_argument("--run", default=None,
                    help="새 실행의 이름 (runs/<이름>).  없으면 g<seed>_<시각>.  "
                         "체크포인트가 이미 있는 이름이면 거부한다 -- 이어받기는 --resume")
    ap.add_argument("--v2-precision", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="v2 만: 몸통 GEMM bf16 + 스텝 torch.compile (gpu/precision_v2.py).  "
                         "--no-v2-precision 이면 fp32/TF32")
    ap.add_argument("--v2-fused", action=argparse.BooleanOptionalAction, default=True,
                    help="v2 만: 몸통+머리 순전파·역전파를 Triton 커널로 (gpu/fused_policy.py).  "
                         "켜면 --v2-precision 을 대신한다.  --no-v2-fused 면 precision_v2 경로")
    ap.add_argument("--v2-fp8", default=None,
                    choices=["off", "dgrad", "wgrad", "dgrad+wgrad", "fwd+dgrad", "all", "all+acc16",
                             "all1", "all1+acc16"],
                    help="v2 융합 경로의 몸통 GEMM 을 FP8 e4m3 로 (gpu/fused_mlp.py FP8).  "
                         "dgrad/wgrad = 역전파만 (롤아웃 그대로), fwd = 둘째 층 순전파도, "
                         f"all = 셋 다, +acc16 = fp16 두 단계 누산 (sm_120 GeForce 에서 FP8 GEMM 1.4 배, "
                         f"fused_mlp.ACC16).  기본 {V2_FP8_DEFAULT} (--no-v2-fused 면 off)")
    ap.add_argument("--runs-dir", default=None,
                    help="실행 폴더를 둘 곳 (기본 student/runs).  시험·측정은 밖에 둬라 -- "
                         "runs/latest.txt 가 바뀌면 --resume 이 그것을 집는다")
    ap.add_argument("--ppo-file", default=None,
                    help="PPO 하이퍼파라미터 덮어쓰기 JSON (키: " + ", ".join(PPO_FILE_KEYS)
                         + ".  learning_rate 는 숫자 또는 {\"start\":..,\"end\":..} -- 이 실행의 "
                           "--steps 에 걸쳐 선형.  target_kl 은 null 허용.  모르는 키는 에러.  관측 · "
                           "망 구조는 못 바꾼다.  --n-epochs · --batch-size · --n-steps 보다 우선)")
    ap.add_argument("--n-epochs", type=int, default=None,
                    help="PPO 에폭 덮어쓰기 (Main · 착취자, 이어받기에도).  없으면 my_network.N_EPOCHS_BY_VERSION")
    ap.add_argument("--v2-net-arch", default="512,512",
                    help="v2 몸통 폭 덮어쓰기, 예 768,768 (측정용.  기본 my_network.NET_ARCHS[2])")
    ap.add_argument("--obs-version", type=int, default=None, choices=N.VERSIONS,
                    help="관측 판.  새 실행만 -- 없으면 my_network.OBS_VERSION.  "
                         "이어받기는 그 실행의 run.json 을 따른다")
    ap.add_argument("--graph", default="full", choices=("off", "engine", "full"),
                    help="off 전부 eager / engine 엔진만 / full 엔진+관측+보상 한 그래프")
    ap.add_argument("--no-graph", action="store_true",
                    help="--graph off 와 같다 (옛 이름)")
    ap.add_argument("--kl-check", default="batch", choices=("batch", "epoch"),
                    help=f"target_kl 조기중단을 언제 보나.  batch 는 SB3 와 완전히 "
                         f"같고(동기화가 미니배치마다 = `에폭 x 롤아웃/미니배치` "
                         f"회.  기본 설정이면 660 회), epoch 는 에폭마다 = "
                         f"{N.N_EPOCHS} 회지만 조기중단이 걸릴 때 SB3 와 달라진다")
    ap.add_argument("--no-update-graph", action="store_true",
                    help="PPO 업데이트 한 스텝을 CUDA 그래프로 뜨지 않는다 (eager). "
                         "값은 같다 -- --selftest 의 '업데이트 그래프-eager 대조' 가 "
                         "최대오차 0 으로 묶는다.  그래프 쪽이 의심스러울 때 끄는 손잡이")
    ap.add_argument("--compile", action="store_true",
                    help="한 스텝을 torch.compile 로 융합한다 (Triton). 첫 실행에 "
                         "약 8 분 걸리고(이후 캐시), 값이 eager 와 미세하게 "
                         "달라진다 -- 판단은 --selftest 의 대조표를 보고 하라")
    ap.add_argument("--no-boot", action="store_true",
                    help="시간초과 판의 가치 부트스트랩을 끈다 (관측 계산 절반)")
    ap.add_argument("--log-envs", type=int, default=1024,
                    help="판 기록을 남길 환경 수.  0 이면 안 남긴다.  앞에서 "
                         "자르지 않고 **좌석마다 같은 수**씩 뽑는다 -- 좌석이 "
                         "연속 블록이라 앞에서 자르면 좌석 하나만 보게 된다.  "
                         "좌석 수로 나누어떨어지게 내림하므로 실제 수가 조금 "
                         "줄고(48 좌석이면 1,024 -> 1,008), 좌석 수보다 작게 "
                         "주면 좌석당 1 개로 올라간다")
    ap.add_argument("--replays", action="store_true", default=True)
    ap.add_argument("--no-replays", dest="replays", action="store_false")
    ap.add_argument("--report", type=int, default=10, help="진행 줄 간격 [이터]")
    ap.add_argument("--save-every", type=int, default=SAVE_EVERY_IT,
                    help=f"체크포인트 간격 [**이터**].  스텝이 아니다 -- 롤아웃 "
                         f"하나가 기본값에서 {ENVS * N_STEPS:,} 스텝이라 "
                         f"스텝 기준은 뜻을 잃는다")
    ap.add_argument("--ep-per-iter", type=int, default=EP_PER_ITER,
                    help="이터당 판 기록에 남길 줄 수 상한 (0 = 무제한).  "
                         "승률 집계는 상한과 무관하게 전부로 낸다")
    ap.add_argument("--replay-every", type=int, default=REPLAY_EVERY_IT,
                    help="궤적을 남길 최소 간격 [이터]")
    ap.add_argument("--aux-coef", type=float, default=None,
                    help="보조 예측 head 의 손실 가중치.  0 이면 head 를 안 만든다.  "
                         "없으면 관측 판의 기본값 (v1 AUX_COEF, v2 AUX2_COEF)")
    ap.add_argument("--league", action="store_true", default=True,
                    help="상대 좌석을 gpu/league.py 가 정한다 (셀프플레이 리그). "
                         "**기본 켜짐** -- 좌석 48 개를 bmm 으로 한 번에 돌려서 "
                         "내장 4 슬롯 루프보다 빠르다 (상대 순전파 3.48 -> 0.62 ms, "
                         "step 19.61 -> 16.40 ms).  --envs 는 --seats 의 배수여야 한다")
    ap.add_argument("--no-league", dest="league", action="store_false",
                    help="리그 대신 내장 셀프플레이 슬롯(--slots)을 쓴다")
    ap.add_argument("--seats", type=int, default=192,
                    help="리그 좌석 수.  --envs 가 이것의 배수여야 한다")
    ap.add_argument("--exploiters", default="mirror_a,mirror_b,cautious,aggro,mirror_c",
                    help="같은 배치에서 같이 돌릴 착취자 성향 (쉼표).  "
                         "`gpu/league.PROFILES` 의 이름이다 "
                         f"({'/'.join(_Lg.PROFILES)}).  빈 문자열이면 끈다")
    ap.add_argument("--no-exploiters", dest="exploiters",
                    action="store_const", const="",
                    help="Main 만 학습한다 (2026-09-18 이전과 같다)")
    ap.add_argument("--exp-seats", type=int, default=19,
                    help="착취자 하나가 **배우는** 좌석 수.  48 좌석에서 4 x 4 면 "
                         "착취자 각 8.3 %%, Main 66.7 %% 다 (`league.EXPLOITER_SEATS_EACH`)")
    ap.add_argument("--v2-fixed", default="off",
                    help="고정 상대 v2 의 가중치 zip (관측 v3 실행만, 좌석 = ace 수).  "
                         "기본 저장소 model/v2_170B.zip -- 실행에 처음 들어올 때 한 번만 "
                         "읽고 사본을 runs/<실행>/league/ 에 둔다.  'off' 면 앉히지 않는다 "
                         "(gpu/league.py 1a 절)")
    ap.add_argument("--rivals", default=str(_STUDENT / "rivals_default"),
                    help="라이벌 폴더 -- 그 안의 *.zip 하나하나를 고정 상대로 앉힌다 (태그 "
                         "rival_<파일 이름>, 은퇴 · PFSP 없음, 관측 v2 실행에서도).  시작(이어받기)"
                         "마다 폴더와 맞춘다: 새 파일은 넣고, 바뀐 파일은 다시 싣고(전적을 비운다), "
                         "없어진 파일은 내린다 (gpu/league.py 1a'' 절)")
    ap.add_argument("--lr-decay", default="1.24e9:5e-5",
                    help="Main 학습률 계단 감쇠 '간격:바닥' (예 '1.24e9:5e-5') -- 시작값(learning_rate)에서 간격마다 절반.  "
                         "간격이 1e5 이상이면 Main 누적 스텝 수 (우리 학습 속도 기준 -- 환경 수 · 착취자 몫이 바뀌어도 같은 전투 시간), "
                         "작으면 이터 수.  "
                         "바닥 아래로는 안 내린다 (gpu/league_math.step_decay, 1위 일정을 스텝 수로 맞춘 값).  착취자는 그대로")
    ap.add_argument("--ent-decay", default=None,
                    help="Main 엔트로피 계수 계단 감쇠 '시작:간격:바닥' (예 '1e-3:1.24e9:1e-4', 간격 규약은 --lr-decay 와 같다) -- 켜면 Main 의 엔트로피 "
                         "목표 제어를 끄고 이 일정을 쓴다.  착취자는 목표 제어 그대로")
    ap.add_argument("--stagger", action=argparse.BooleanOptionalAction, default=True,
                    help="학습 전에 판 시작 위상을 흩뜨린다 (판 길이만큼 무작위 행동으로 굴리며 판마다 다른 때 끊어, "
                         "판 나이가 0 ~ 판 길이에 고르게 퍼지게).  이어받기에서도 한다 (판 상태는 저장되지 않아 모두 0 초부터 다시 시작한다)")
    ap.add_argument("--active-selves", type=int, default=16,
                    help="자가대전 현역 수 (최신 포함, 기본 gpu/league.ACTIVE_SELVES)")
    ap.add_argument("--league-mix", action=argparse.BooleanOptionalAction, default=True,
                    help="리그 판정 수학 (gpu/league_math) -- 승무패 디리클레 구간으로 하한 · 은퇴, "
                         "현역 선발 몫 (어려운 · 비슷한 · 잊은 · 모르는), 좌석을 1위식 몫으로 (PFSP 대신)")
    ap.add_argument("--ace-seats", type=int, default=4,
                    help="ace 고정 좌석 수 (기본: Main 좌석의 FIXED_SHARE 비율, 48 석이면 3).  0 이면 ace 없음.  남는 자리는 자가대전 몫")
    ap.add_argument("--bot-seats", default=None,
                    help="룰베이스 봇을 고정 상대로 -- 'evader=4,pursuit=4' 꼴 (봇=좌석 수, 봇은 bt · bt2 · 교수님 "
                         "pursuit · lead · circler · evader).  은퇴 · PFSP 없음, 자가대전 몫에서 뗀다.  "
                         "이어받기에서 켜면 그때 들어온다.  학습 중에는 실행 폴더 "
                         "live.json 의 \"bots\" (gpu/live_ctl.py, 이 인자보다 우선).  "
                         "기본 끔 (gpu/league.py 1a''' 절, gpu/script_bots.py)")
    ap.add_argument("--rival-seats", type=int, default=8,
                    help="라이벌 전체 좌석 (--seats 중, 라이벌끼리 고르게 나눈다).  기본 Main 좌석의 "
                         "1/3 (48 이면 16).  자가대전 몫에서 뗀다")
    ap.add_argument("--v1-fixed", default="off",
                    help="고정 상대 v1 의 가중치 zip (관측 v3 이상 실행만, 좌석 = ace 수).  "
                         "기본 저장소 model/v1_g0probe.zip -- v2 와 같이 처음 한 번만 읽는다.  "
                         "v1 관측(49 x 4)은 리그가 그 좌석 구간만 따로 만든다.  'off' 면 "
                         "앉히지 않는다 (gpu/league.py 1a' 절)")
    ap.add_argument("--perm-every", default=None,
                    help="영구 사다리 간격 [이터] -- 그 이터의 Main 스냅샷을 은퇴 · 정리 없는 "
                         "영구 상대로 박는다 (스냅샷 간격의 배수로 맞춘다, 기본 500 -> 504).  "
                         "처음 켜는 실행은 보관의 그 배수 스냅샷을 바로 올린다.  'off' 면 끈다 "
                         "(gpu/league.py 1c 절)")
    ap.add_argument("--exp-ent-decay", action=argparse.BooleanOptionalAction, default=False,
                    help="--ent-decay 를 착취자에도 같은 계수로 (기본 켬, 11-26).  끄면 착취자는 --exp-ent-target 목표 제어")
    ap.add_argument("--exp-ent-target", type=float, default=None,
                    help=f"착취자의 엔트로피 목표.  Main 은 my_network.ENT_TARGET"
                         f"({N.ENT_TARGET:.2f}) 이고 상한은 ln 9 = "
                         f"{math.log(9):.3f} 이다 -- 기본값은 그 둘의 중간.  "
                         f"근거는 gpu/league.EXPLOITER_ENT_TARGET")
    ap.add_argument("--exp-reset", type=int, default=500,
                    help="착취자 리셋의 **안전장치** 간격 [이터] -- 판정 기준이 "
                         "아니다.  먼저 보는 것은 우위(= 점수율 - 기준선)가 "
                         "메워졌는가이고 (gpu/league.EXP_EDGE_GONE), 이 시계는 "
                         "'끝내 못 찾았다' 를 거두는 자리다.  0 이면 시계를 끈다 "
                         "-- 그래도 조건 A 로는 리셋된다")
    ap.add_argument("--aux-warmup", type=int, default=2048,
                    help="--aux-scan 이 재기 전에 판을 진행시킬 스텝 (환경당)")
    ap.add_argument("--aux-scan", action="store_true",
                    help="잔차 분포와 손실 크기만 재고 끝낸다 (스케일·계수 근거)")
    ap.add_argument("--selftest", action="store_true",
                    help="프레임 스태킹 규약·판 경계 불변식·버퍼 재조립 대조")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--sweep-envs", type=int, nargs="+",
                    default=[256, 1024, 4096])
    ap.add_argument("--sweep-batch", type=int, nargs="+", default=[8192])
    args = ap.parse_args(argv)
    # 기본값이 켜져 있는 것들을 'off' 로 끈다 (11-26 기본값 전환): --rivals off · --lr-decay off · --ent-decay off
    for _k in ("rivals", "lr_decay", "ent_decay", "bot_seats"):
        if str(getattr(args, _k, "") or "").lower() in ("off", "none", "0", ""):
            setattr(args, _k, None)
    # 착취자 엔트로피 목표: 인자 > 환경 변수 AIRCOMBAT_EXP_ENT_TARGET (그대로 쓴다) > 9 칸 눈금 1.80 (격자에 맞춰 옮긴다)
    _exp_env = os.environ.get("AIRCOMBAT_EXP_ENT_TARGET")
    _exp_literal = args.exp_ent_target is not None or bool(_exp_env)
    if args.exp_ent_target is None:
        args.exp_ent_target = float(_exp_env) if _exp_env else 1.80
    if N.CONTINUOUS:
        # 연속 행동 -- 융합 정책 커널 (`fused_policy`) 은 머리 폭을 가중치에서 읽고 표본만 가우시안 (`FusedV2.forward`).
        # 융합 손실 커널 (`fused_loss`) 은 Categorical 전용이라 `_Slot._step` 이 torch 손실로 간다.
        # 착취자 엔트로피 목표 1.80 은 Discrete(9) 눈금 (Main 1.40 과 ln 9 의 중간).  가우시안 2 칸에서 1.80 이면
        # 칸마다 s = 0.6 (기수 +-18 도 흔들림) -- 본체 (0.0, s 0.24) 보다 조금만 넓게 0.4 (s 0.30) 로.
        if not _exp_literal and abs(args.exp_ent_target - 1.80) < 1e-9:
            args.exp_ent_target = 0.4
        print("    연속 행동 (AIRCOMBAT_CONTINUOUS=1): [-1,1] x 2 (기수 x30 deg, 속도 x20 kt), 대각 가우시안 PPO, "
              f"ENT_TARGET {N.ENT_TARGET}", flush=True)
    if C.ACT.QUANT:
        # 잘게 자른 행동 격자 -- 학습은 카테고리 그대로 (융합 손실 커널 포함), 칸의 뜻만 `my_actions` 격자다.
        # 착취자 엔트로피 목표 1.80 은 9 칸 눈금이라 Main 과 같은 규칙 (가장 자주 고르는 칸의 확률을 같게) 으로 옮긴다.
        if N.CONTINUOUS:
            raise SystemExit("AIRCOMBAT_ACTION_GRID 와 AIRCOMBAT_CONTINUOUS 는 같이 못 켠다")
        if not _exp_literal and abs(args.exp_ent_target - 1.80) < 1e-9:
            args.exp_ent_target = C.ACT.ent_target(1.80, C.ACT.N)
        print(f"    행동 격자 (AIRCOMBAT_ACTION_GRID={C.ACT.SPEC}): {C.ACT.name()}, 카테고리 PPO, "
              f"ENT_TARGET {N.ENT_TARGET} (착취자 {args.exp_ent_target}), 제출은 교수님 continuous 모드", flush=True)
    import my_reward as _R
    if _R.TIMEOUT_TERMINAL and not args.no_boot:
        # 시간초과 = 판의 진짜 끝.  포텐셜이 그 스텝에 Phi' = 0 으로 닫히므로
        # V(s_T) 를 더하면 둘이 어긋난다 -- 부트스트랩을 끈다 (`my_reward` 머리말).
        args.no_boot = True
        print("    시간초과 = 판의 끝 (my_reward.TIMEOUT_TERMINAL): 부트스트랩 끔")
    if args.no_update_graph:
        global UPDATE_GRAPH
        UPDATE_GRAPH = False
    if args.scratch:
        args.bc = None
    if args.selftest:
        return selftest(args)
    if args.aux_scan:
        return aux_scan_v2(args) if N.normed(args.obs_version or 1) else aux_scan(args)
    return bench(args) if args.bench else train(args)


if __name__ == "__main__":
    raise SystemExit(main())
