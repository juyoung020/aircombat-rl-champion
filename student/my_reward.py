"""보상 -- **지금은 승패만** (2026-11-17 사용자 결정, `my_reward.yaml`): 이기면 +1, 지면 -1, 동시 · 시간초과 0.
고도 띠(20,000 +- 1,000 ft) 를 벗어나면 실격 패다 (`my_env_config.Task.verdict`, `gpu/combat.alt_band`).

    win_loss          판이 끝나는 스텝에만 +1 (kill) / -1 (died) / 0

아래 네 항( 방식)은 남아 있고 가중치 0 이다.  가중합이다.  가중치는 `my_reward.yaml` 에서 읽고, 학습을 끄지 않고 바꿀 수 있다
(GPU 경로는 롤아웃 경계마다 `BatchReward.refresh` / `league.BlendedReward.refresh`).

    damage_dealt      이번 스텝에 **상대** HP 가 줄어든 양          >= 0   (HP 눈금 1 -> 0)
    damage_taken      이번 스텝에 **내** HP 가 줄어든 양에 -        <= 0
    potential_geom    gamma * Phi_geom(s')   - Phi_geom(s)          거리 · 조준 ( 식)
    potential_energy  gamma * Phi_energy(s') - Phi_energy(s)        비에너지고도 차 (우리 보완)
    alt_floor         19,000 ft 아래에 있는 스텝마다 -(1 + 깊이/1,000 ft)   교수님 고도 벌점 (2026-09-23)

지금 가중치: `damage_dealt` 10 · `damage_taken` 10 (= own_w 1.0 x damage_scale 10) ·
`potential_geom` 1.5e-4 · `potential_energy` 2.85e-4 (= 1.5e-4 x k_E 1.9).  승·패·동시격추·
시간초과 보너스는 **없다** (도 0).  격추 한 번 = 상대 HP 1 x 10 = **+10** 이 기준 눈금이다.


1. **격추 스텝의 피해도 센다.**   커널은 "둘 다 살아 있을 때만" 피해를 세서, 체력을
   0 으로 만든 마지막 한 틱이 0 이다.  우리는 체력을 0 에서 자른 차(`max(0, 전 - 후)`)를 센다.
2. **포텐셜을 엄밀한 꼴로.**  은 `Phi' - Phi` 라 할인율 gamma < 1 에서 정책 불변이
   근사일 뿐이다.  우리는 `gamma Phi' - Phi` (gamma = `my_network.GAMMA`), 판이 **정말로**
   끝나는 스텝(격추/피격/동시격추, 그리고 `TIMEOUT_TERMINAL` 이면 시간초과)은 `Phi' = 0`,
   판 첫 스텝은 0 이다.  처럼 시간초과를 잘림으로 두면(`TIMEOUT_TERMINAL = False`)
   `Phi'` 를 그대로 두고 학습 루프가 `gamma V(s_T)` 를 부트스트랩한다 -- 둘이 짝이다.
   Phi 의 상수 오프셋( ~1e6)은 뺐다 -- `Phi_geom(R_OUT) = 0` 이다.  오프셋이 있으면
   gamma 항 때문에 매 스텝 `(gamma-1) C` 가 붙어 가치 목표가 커진다.
3. **에너지 항.**   포텐셜은 에너지·고도를 안 본다.  `Phi_energy = E_me - E_foe`,
   `E = h + v^2 / 2g` [m].  엄밀한 PBRS 라 최적 정책은 안 바뀌고 학습 길잡이만 된다.
4. **거리 눈금을 우리 무기 포락선으로.**   500 ft(그쪽 최소 사거리) -> WEZ 최소
   150 m, 15,000 ft(그쪽 최대 사거리 4,000 ft 의 3.75 배) -> 3.75 x WEZ 최대 1,500 m =
   5,625 m.  조준 가중 2.5 는 그대로.  A1/A2 는 환경 무기 모형의 ATA (기수벡터
   `(sin psi, cos psi, sin theta)`, `combat.look_batch` 와 같은 정의).

 환경의 "300 m 아래로 내려가면 끝, 남은 HP 전부 잃음" 은 우리 환경에 없다
(`aircombat_gym/wvr/envs/base.py` 의 `out_of_bounds` 를 부르는 곳이 없다) -- 옮기지 않았다.

## 판 첫 스텝

`prev` 가 None 이면 모든 항이 0 이다 (`wrappers.Shaped.reset` 이 None 을 넘긴다 --
과 같다).  잠금 1 초(`TRACK_LOCK_S`) 때문에 첫 스텝에는 피해가 날 수 없으므로,
잃는 것은 포텐셜 한 스텝분뿐이다.

이 모듈은 학습 경로(`wrappers`, `gpu/reward_t`)에서만 임포트되고 채점 경로(`policy.py`)
에는 없다.  GPU 판 `gpu/reward_t.py` 가 같은 값을 내는지는 `test/test_reward.py` 가
float64 로 대조한다.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

from my_observation import WEZ_R_MAX_M, WEZ_R_MIN_M

# ---------------------------------------------------------------- 상수

FT = 0.3048
KT = 0.514444
#: 비에너지고도의 g [m/s^2].  `gpu/combat.G` 와 같아야 한다 (`test_reward.py` 가 본다).
G0 = 9.80665

POT_R_IN_M = WEZ_R_MIN_M
POT_OUT_RATIO = 3.75
#: 포텐셜 거리 구간의 바깥 경계 [m].  3.75 x 1,500 = 5,625 m.  여기서 `Phi_geom = 0`.
POT_R_OUT_M = POT_OUT_RATIO * WEZ_R_MAX_M
AIM_W = 2.5

#: 시간초과를 판의 **진짜 끝**으로 본다 (2026-09-23 사용자 결정).  관측 v2 에
#: `t_remaining` 이 있어 끝이 보이는 MDP 다.  잘림으로 두면 V(s_T) 부트스트랩이 "종이
#: 울린 뒤에도 마저 잡는다" 는 가치를 얹어, 체력으로 앞서도 끝내지 않는 판(판정승)과
#: True 면 포텐셜이 그 스텝에 `Phi' = 0` 으로 닫히고, 학습 루프는 부트스트랩을 끈다
#: (`train_gpu` 가 `--no-boot` 를 켠다, CPU 경로는 `wrappers` 가 terminated 로 바꾼다).
TIMEOUT_TERMINAL = True

#: 판이 **정말로 끝나는** 결과.  이 스텝의 다음 상태는 포텐셜 0 이다 (흡수 상태).
_ENDED = ("kill", "died", "mutual") + (("timeout",) if TIMEOUT_TERMINAL else ())

#: 가중치 파일.  앞의 것이 있으면 그것을 쓴다.  없으면 `DEFAULT`.
HERE = Path(__file__).resolve().parent
#: 가중치 파일.  환경변수 `AIRCOMBAT_REWARD_FILE` 이 있으면 그 파일 하나 (검증 스타일 학습 -- `val_styles/*.yaml`)
CONF_FILES = ((Path(os.environ["AIRCOMBAT_REWARD_FILE"]),) if os.environ.get("AIRCOMBAT_REWARD_FILE")
              else (HERE / "my_reward.yaml", HERE / "my_reward.json"))

#: 파일이 없을 때.  `my_reward.yaml` 과 같은 값이다 (근거는 그 파일의 주석).
DEFAULT = {"win_loss": 1.0, "damage_dealt": 0.0, "damage_taken": 0.0,
           "potential_geom": 0.0, "potential_energy": 0.0, "alt_floor": 0.0}


# ---------------------------------------------------------------- 포텐셜

def phi_geom(r_m: float, a1_deg: float, a2_deg: float) -> float:
    """거리 · 조준 포텐셜 [m].   `shaping_potential` 을 우리 눈금으로 옮기고
    상수를 뺐다 (`Phi(POT_R_OUT_M) = 0`).

        d = (A2 - A1) / 90         A1 내 ATA, A2 그의 ATA (나를 향한) [deg]
        r <= R_IN          (r + R_OUT - 2 R_IN) x 2.5 d + (R_OUT - R_IN)
        R_IN < r <= R_OUT  (R_OUT - r) x (1 + 2.5 d)
        r > R_OUT          R_OUT - r

    두 경계에서 연속이다.   식의 `(90 - A1) - (90 - A2)` 는 곧 `A2 - A1` 이다.
    가까울수록, 내가 잘 겨눌수록, 그가 못 겨눌수록 크다.  `R_IN` 안에서는 거리 몫이
    평평하다 (최소 사거리보다 붙는 것은 사지 않는다).
    """
    d = (a2_deg - a1_deg) / 90.0
    if r_m <= POT_R_IN_M:
        return (r_m + POT_R_OUT_M - 2.0 * POT_R_IN_M) * AIM_W * d + (POT_R_OUT_M - POT_R_IN_M)
    if r_m <= POT_R_OUT_M:
        return (POT_R_OUT_M - r_m) * (1.0 + AIM_W * d)
    return POT_R_OUT_M - r_m


def e_height(h_m: float, v_ms: float) -> float:
    """비에너지고도 [m].  `h + v^2 / 2g`."""
    return h_m + v_ms * v_ms / (2.0 * G0)


def geom_of(info) -> tuple[float, float, float]:
    """`info` -> (거리 [m], A1 [deg], A2 [deg]).

    A1 은 환경의 `ata` (내 기수와 시선 사이).  A2 는 **그의** ATA 라 `pi - aa` 다 --
    `aa` 는 시선(나 -> 그)과 그의 기수 사이이고, 그가 나를 보는 시선은 그 반대 방향이다.
    거리 0 이면 환경 `look` 이 전부 0 을 주므로 그의 ATA 도 0 으로 둔다 (`look(그, 나)` 와 같다).
    """
    r = float(info["range"])
    a1 = math.degrees(float(info["ata"]))
    a2 = 0.0 if r < 1e-6 else math.degrees(math.pi - float(info["aa"]))
    return r, a1, a2


def phi_geom_of(info) -> float:
    return phi_geom(*geom_of(info))


def phi_energy_of(info) -> float:
    """`E_me - E_foe` [m].  환경 `info` 의 고도는 ft, 속도는 kt 다."""
    h_own = float(info["own_alt"]) * FT
    h_opp = (float(info["own_alt"]) + float(info["alt_diff"])) * FT
    return (e_height(h_own, float(info["own_speed"]) * KT)
            - e_height(h_opp, float(info["opp_speed"]) * KT))


_GAMMA = None


def _gamma() -> float:
    """`my_network.GAMMA`.  포텐셜의 gamma 가 PPO 할인율과 **같아야** 정책이 안 바뀐다.

    지연 임포트다 -- `my_network` 는 torch · SB3 를 끌고 온다.
    """
    global _GAMMA
    if _GAMMA is None:
        import my_network
        _GAMMA = float(my_network.GAMMA)
    return _GAMMA


def _ended(info) -> bool:
    return info.get("outcome") in _ENDED


# ---------------------------------------------------------------- 항
#
# 함수 하나가 항 하나다.  `(info, prev)` 를 받아 **가중치를 곱하기 전** 값을 낸다.
# `prev` 는 직전 스텝의 info, 판 첫 스텝이면 None 이고 그때는 전부 0 이다.

def damage_dealt(info, prev) -> float:
    """이번 스텝에 상대 체력이 줄어든 양.  한 판 합이 최대 1.0 (격추).

    체력은 0 에서 잘리므로 격추 스텝에는 **남은 체력 전부**가 들어간다 (과 다른 점).
    환경의 `damage_rate` 는 쓰지 않는다 -- 실제로 깎이는 것은 고정 0.33/s 다.
    """
    if prev is None:
        return 0.0
    return max(0.0, float(prev["opp_health"]) - float(info["opp_health"]))


def damage_taken(info, prev) -> float:
    """이번 스텝에 내 체력이 줄어든 양에 음수.  한 판 합이 최소 -1.0 (격추당함)."""
    if prev is None:
        return 0.0
    return -max(0.0, float(prev["own_health"]) - float(info["own_health"]))


def potential_geom(info, prev) -> float:
    """`gamma Phi_geom(s') - Phi_geom(s)`.  격추·피격·동시격추 스텝은 `Phi_geom(s') = 0`."""
    if prev is None:
        return 0.0
    nxt = 0.0 if _ended(info) else phi_geom_of(info)
    return _gamma() * nxt - phi_geom_of(prev)


def potential_energy(info, prev) -> float:
    """`gamma Phi_energy(s') - Phi_energy(s)`.  격추·피격·동시격추 스텝은 `Phi_energy(s') = 0`."""
    if prev is None:
        return 0.0
    nxt = 0.0 if _ended(info) else phi_energy_of(info)
    return _gamma() * nxt - phi_energy_of(prev)


#: 고도 벌점 문턱 [ft].  교수님 말씀 (2026-09-23): 저수준 제어기가 못 버틸 만큼 가라앉으면
#: 벌점 -- 19,000 ft 아래.  정식 규칙(형태 · 크기)이 환경 코드에 들어오면 그것에 맞춘다.
ALT_PENALTY_FT = 19000.0


def alt_floor(info, prev) -> float:
    """`ALT_PENALTY_FT` 아래에 있는 스텝마다 `-(1 + 깊이 / 1,000 ft)`.  위에 있으면 0.

    행동은 기수·속도뿐이고 고도는 오토파일럿이 20,000 ft 로 붙잡는다.  느린 속도로 세게
    돌면 고도 루프가 못 버티고 가라앉는데, 본학습 Main 은 이것을 써서 판의 71 % 에서
    19,000 ft 아래로, 45 % 에서 15,000 ft 아래로 내려갔다 (2026-09-23 리플레이 191 판).
    깊이에 비례하게 두어 조금 스친 것보다 깊이 빠진 것을 더 깎는다.
    """
    if prev is None:
        return 0.0
    alt = float(info["own_alt"])
    if alt >= ALT_PENALTY_FT:
        return 0.0
    return -(1.0 + (ALT_PENALTY_FT - alt) / 1000.0)


def draw(info, prev) -> float:
    """판이 끝나는 스텝에만: 결판 안 난 판(동시 격추 · 체력 같은 시간초과) -1 (2026-11-20, 착취자도 비기지 말고 이기게)."""
    return -1.0 if info.get("outcome") in ("mutual", "timeout") else 0.0


def win_loss(info, prev) -> float:
    """판이 끝나는 스텝에만: 이기면 +1 (`kill`), 지면 -1 (`died`), 동시 · 시간초과 0.
    고도 띠 실격도 `kill` / `died` 로 온다 (`my_env_config.Task.verdict`, `gpu/combat.alt_band`)."""
    o = info.get("outcome")
    return 1.0 if o == "kill" else -1.0 if o == "died" else 0.0


# ---------------------------------------------------------------- 스타일 항 (검증 상대 학습용, 기본 가중치 0)
# 스텝마다 받는 값이라 가중치는 작게 (한 판 3,600 스텝).  GPU 판은 `gpu/reward_t.py` 의 같은 이름.

def run_ahead(info, prev) -> float:
    """체력이 앞설 때 거리 변화율 [m/s] / 300 (멀어지면 +) -- 히트앤런."""
    if prev is None or float(info["own_health"]) <= float(info["opp_health"]):
        return 0.0
    return float(info["range_rate"]) / 300.0


def run_any(info, prev) -> float:
    """거리 변화율 / 300 (멀어지면 +) -- 버티기."""
    return 0.0 if prev is None else float(info["range_rate"]) / 300.0


def safe(info, prev) -> float:
    """상대 사거리 안에 들어가 있으면 -1 -- 신중 · 버티기."""
    return -1.0 if prev is not None and info.get("opp_in_wez") else 0.0


def wez_only(info, prev) -> float:
    """나만 상대를 사거리에 넣었으면 그 자리의 대회 초당 피해 (조준 x 후방, 0 ~ 1) -- 정면으로 서로 쏘는 대신 유리한 자리를 잡게 (12-01 사용자).
    12-02 새 대회 피해: 원뿔 가장자리 · 옆 · 정면은 거의 0, 꼬리 정중앙이 1 (GPU `gpu/reward_t.py` 와 같은 식)."""
    if prev is None:
        return 0.0
    if not (info.get("in_wez") and not info.get("opp_in_wez")):
        return 0.0
    aim = max(0.0, 1.0 - math.degrees(float(info["ata_lead"])) / 30.0)
    return aim * (0.15 + 0.85 * max(0.0, math.cos(float(info["aa"]))))


def wez_both(info, prev) -> float:
    """둘 다 서로를 사거리에 넣었으면 -1 -- 정면 맞쏘기 (틱 경주) 를 줄이게 (12-01 사용자)."""
    if prev is None:
        return 0.0
    return -1.0 if info.get("in_wez") and info.get("opp_in_wez") else 0.0


def lead_headon(info, prev) -> float:
    """체력이 앞설 때 (0.02 넘게) 4 km 안에서 서로 마주 보면 (내 ATA · 상대 ATA 둘 다 45 도 안) -1 --
    앞서면 굳이 정면전 하지 말고 꼬리를 잡아 판정승 (12-01 사용자)."""
    if prev is None or float(info["range"]) > 4000.0:
        return 0.0
    lead = float(info.get("own_health", 0.0)) - float(info.get("opp_health", 0.0))
    opp_ata = 180.0 - abs(float(info["aa"]))
    return -1.0 if lead > 0.02 and abs(float(info["ata"])) < 45.0 and opp_ata < 45.0 else 0.0


def six_taken(info, prev) -> float:
    """상대가 지금 이 자리의 나를 쏘면 들어올 대회 초당 피해만큼 스텝마다 -0 ~ -1 (12-01 사용자 "6시 잡히면 스텝 리워드로 벌점",
    12-02 사용자 "덜 아픈 쪽으로 회피해서 뒤를 잡게 -- 원뿔 바깥으로 빠져나오면 덜 아프니까").
    = (1 - 상대 조준오차/30 도)+ x (0.15 + 0.85 max(0, cos aa)) x 거리 (1.5 km 안 1 -> 9 km 0.25, 그 밖도 0.25).
    상대 원뿔 밖이면 0, 옆 · 정면은 0.15 까지, 꼬리 정중앙이 1 (GPU `gpu/reward_t.py` 와 같은 식).  상대 쪽 값은 상대 좌석의 정보로 받는다
    (`opp_ata_lead` · `opp_aa`) -- 없으면 내 정보로 근사 (상대 ATA = 180 - 내 aa, 상대가 본 aa = 180 - 내 ATA)."""
    if prev is None:
        return 0.0
    r = float(info["range"])
    if "opp_ata_lead" in info and "opp_aa" in info:
        lead, aa = math.degrees(float(info["opp_ata_lead"])), float(info["opp_aa"])
    else:
        lead, aa = 180.0 - math.degrees(abs(float(info["aa"]))), math.pi - abs(float(info["ata"]))
    aim = max(0.0, 1.0 - lead / 30.0)
    asp = 0.15 + 0.85 * max(0.0, math.cos(aa))
    rf = 1.0 - 0.75 * min(1.0, max(0.0, (r - 1500.0) / 7500.0))
    return -aim * asp * rf


def speed(info, prev) -> float:
    """(내 속도 kt - 450) / 200 -- 에너지형 (+), 선회전형 (- 가중치)."""
    return 0.0 if prev is None else (float(info["own_speed"]) - 450.0) / 200.0


def headon(info, prev) -> float:
    """서로 마주 보는 정도 (1 - ATA/180)(1 - 상대 ATA/180), 거리 4 km 안에서만 -- 정면돌파."""
    if prev is None or float(info["range"]) > 4000.0:
        return 0.0
    a1 = abs(float(info["ata"])) / 180.0
    a2 = 1.0 - abs(float(info["aa"])) / 180.0           # 상대 ATA = 180 - AA
    return (1.0 - a1) * (1.0 - a2)


#: `early_avoid` -- 판 첫 몇 초 동안 몇 m 안으로 들어가면 -1 (처음엔 싸움 안 하는 착취자, 2026-11-19).
EARLY_AVOID_S = 40.0
EARLY_AVOID_M = 3000.0


def early_avoid(info, prev) -> float:
    """판 첫 40 초 동안 3 km 안이면 -1 -- 첫 정면 교차를 피하고 그 뒤에 싸운다."""
    if prev is None:
        return 0.0
    return -1.0 if float(info.get("t", 1e9)) < EARLY_AVOID_S and float(info["range"]) <= EARLY_AVOID_M else 0.0


def press(info, prev) -> float:
    """3 km 안에서 상대를 겨누는 정도 (1 - ATA/180)^2 -- 붙어서 계속 노리는 압박형 착취자 (2026-11-20)."""
    if prev is None or float(info["range"]) > 3000.0:
        return 0.0
    a1 = abs(float(info["ata"])) / 180.0
    return (1.0 - a1) ** 2


def punish(info, prev) -> float:
    """2 km 안, 상대가 나를 못 보고 (상대 ATA > 90 도) 나는 상대를 30 도 안으로 겨누면 1 -- 오버슈트 반격형 착취자 (2026-11-20)."""
    if prev is None or float(info["range"]) > 2000.0:
        return 0.0
    opp_ata = 180.0 - abs(float(info["aa"]))
    return 1.0 if opp_ata > 90.0 and abs(float(info["ata"])) < 30.0 else 0.0


def opportunist(info, prev) -> float:
    """6 km 안, 유리하면 붙고 불리하면 빠진다 (2026-11-21 착취자 성향 "불리할 때는 안 싸우고 유리할 때만").
    유리함 = (상대 ATA - 내 ATA) / 180 (내가 상대를 더 잘 겨누면 +), 값 = -거리변화율/300 x 유리함."""
    if prev is None or float(info["range"]) > 6000.0:
        return 0.0
    opp_ata = 180.0 - abs(float(info["aa"]))
    adv = (opp_ata - abs(float(info["ata"]))) / 180.0
    return -float(info["range_rate"]) / 300.0 * adv


def flee(info, prev) -> float:
    """도주 감점 (2026-11-26 사용자: "착취자들도 도망 안 치게") -- GPU 학습 전용 (`gpu/reward_t`), CPU 경로는 0.
    본체 보상 판 10 의 r_run 과 같은 규칙: 등지고 (기수각 > 110 도) 2 km 밖에서 곧게 (방위 변화 < 6 도/초) 벌어지는 상태가
    8 초를 넘으면 4 초에 걸쳐 0 -> -1 (스텝마다).  가중치가 크기 (본체와 같게 8e-4 면 60 초 곧게 도망 약 -0.8)."""
    return 0.0


def zoom(info, prev) -> float:
    """고도 쌓기 (2026-11-26 착취자 "고도슬라이드") -- GPU 학습 전용 (`gpu/reward_t`), CPU 경로는 0.
    상대 조준 원뿔 밖 (상대 ATA > 60 도) · 3 ~ 8 km 에서 20,000 ft 위에 있을수록 (+500 ft 에서 1), 스텝마다."""
    return 0.0


def slide(info, prev) -> float:
    """확 내려 슬라이드 (2026-11-26 착취자 "고도슬라이드") -- GPU 학습 전용, CPU 경로는 0.
    상대 원뿔 안 (상대 ATA < 60 도) · 6 km 안에서 clamp(하강률 / 50 ft/s) x clamp(선회율 / 10 도/초), 스텝마다."""
    return 0.0


def plugin(info, prev) -> float:
    """보상 플러그인 자리 (`gpu/reward_t._load_plugin`) -- GPU 학습 전용, CPU 경로는 0."""
    return 0.0


TERMS = {
    "win_loss": win_loss,
    "damage_dealt": damage_dealt,
    "damage_taken": damage_taken,
    "potential_geom": potential_geom,
    "potential_energy": potential_energy,
    "alt_floor": alt_floor,
    "run_ahead": run_ahead,
    "run_any": run_any,
    "safe": safe,
    "wez_only": wez_only,
    "wez_both": wez_both,
    "lead_headon": lead_headon,
    "six_taken": six_taken,
    "speed": speed,
    "headon": headon,
    "early_avoid": early_avoid,
    "draw": draw,
    "press": press,
    "punish": punish,
    "opportunist": opportunist,
    "flee": flee,
    "zoom": zoom,
    "slide": slide,
    "plugin": plugin,
}


# ---------------------------------------------------------------- 가중치 파일

def _conf() -> Path | None:
    for f in CONF_FILES:
        if f.is_file():
            return f
    return None


def _parse(text: str, path: Path) -> dict:
    """어느 쪽이 깨져도 `ValueError` 로 올린다 -- 부르는 쪽이 한 가지만 잡게."""
    if path.suffix != ".yaml":
        return json.loads(text)
    import yaml                          # 없으면 ImportError 로 올라간다
    try:
        return yaml.safe_load(text) or {}
    except yaml.YAMLError as e:
        raise ValueError(str(e)) from e


def read_weights() -> tuple[dict[str, float], list[str]]:
    """(가중치, 모르는 이름).  파일이 없으면 `DEFAULT`.  깨져 있으면 `ValueError`."""
    f = _conf()
    if f is None:
        return dict(DEFAULT), []
    try:
        got = _parse(f.read_text(encoding="utf-8"), f)
    except OSError as e:
        raise ValueError(str(e)) from e
    if not isinstance(got, dict):
        raise ValueError(f"{f.name} 는 `항: 가중치` 꼴이어야 한다")
    unknown = sorted(str(k) for k in got if k not in TERMS)
    return {k: float(v) for k, v in got.items() if k in TERMS}, unknown


class RewardFunction:
    """한 스텝의 보상 (CPU 경로).  가중치는 `my_reward.yaml` 에서 판마다 다시 읽는다."""

    def __init__(self, log_dir: Path | None = None) -> None:
        self.log_dir = log_dir
        self._mtime = None
        self.w: dict[str, float] = {}
        self.reload()

    def reload(self) -> bool:
        """파일이 바뀌었으면 다시 읽는다.  바뀌었으면 True.

        `stat` 한 번이라 판마다 불러도 부담이 없다.  파일이 깨져 있으면 **지금 쓰던
        가중치를 유지한다**.  모르는 항 이름은 경고만 찍고 뺀다.
        """
        f = _conf()
        if f is None:
            if self.w:
                return False
            self.w = dict(DEFAULT)
            return True
        try:
            m = f.stat().st_mtime
        except OSError:
            return False
        if m == self._mtime:
            return False
        try:
            w, unknown = read_weights()
        except (ValueError, TypeError, ImportError):
            return False
        self._mtime = m
        if unknown:
            print(f"    ⚠ {f.name} 에 모르는 항 {unknown} -- 무시한다 "
                  f"(쓸 수 있는 것: {list(TERMS)})", flush=True)
        if w == self.w:
            return False
        self.w = w
        self._note()
        return True

    def _note(self) -> None:
        """바뀐 가중치를 실행 폴더에 적는다.  곡선의 어디서 규칙이 바뀌었는지."""
        if self.log_dir is None:
            return
        try:
            with (self.log_dir / "reward_log.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(ts=round(time.time(), 3), w=self.w)) + "\n")
        except OSError:
            pass

    def terms(self, info, prev) -> dict[str, float]:
        """항별 기여 (가중치 곱한 값).  합이 `__call__` 과 같다."""
        return {k: v * TERMS[k](info, prev) for k, v in self.w.items() if v}

    def __call__(self, info, prev, won=None) -> float:
        total = 0.0
        for k, v in self.w.items():
            if v:
                total += v * TERMS[k](info, prev)
        return total
