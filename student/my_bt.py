"""룰베이스 BT (2026-11-24) -- 본학습 x512 이터 66,010 을 첫 교차 한 번으로 이기는 스크립트 조종사.

학습된 가중치가 없다.  39 채널 관측만 읽고 (기수 델타 [도], 속도 델타 [kt]) 를 낸다 -- 교수님 `project_wvr` 의
연속 행동(`ACTION_MODE = "continuous"`, 기수 +-30 도 · 속도 +-20 kt, 고도 명령 없음)과 같은 범위다.

    import my_bt                                  # 교수님 `baselines.BY_NAME` 에 "bt" 를 더한다
    python my_h2h.py <모델 zip> bt --games 100 --deterministic      # A = 모델, B = bt (봇은 늘 파랑 좌석)
    python my_bt.py --export <폴더>                # 교수님 형식 팀 폴더 (policy.py · wrappers.py · policy_net.zip)
    python my_bt_tune.py <모델 zip>                # 다른 모델에 맞춰 값(beta · 속도 · 이득)을 다시 찾는다

행동 트리 (위에서부터, 먼저 맞는 가지를 탄다):

    1. 이탈      교차를 지났으면 상대를 꼬리에 두고 최고 속도로 곧게 난다.  끝까지 돌아오지 않는다
                 (모델은 도망가는 상대를 쫓아오지 않는다 -- 체력이 앞선 채 시간초과면 승)
    2. 비낀 접근  상대(탄도 리드 조준점)를 내 기수에서 beta(거리) 만큼 비껴 둔 채 575 kt 로 다가간다.
                 beta: 8 km 밖 88 도 -> 5 km 56 도 -> 3.5 km 15 도 -> 2.5 km -4 도 -> 1.8 km -6 도 -> 1.2 km 안 -1 도
                 비끼는 쪽은 "상대가 나를 자기 기수 오른쪽에 두면 나도 상대를 오른쪽에" (6 km 안에서 고정)

왜 이기나 (측정, `docs/룰베이스_BT.md`): 모델은 교차 직전 다음 선회를 미리 시작하려고 롤을 뒤집는 버릇이 있다.
상대가 500 kt 일 때는 손해가 없지만, 575 kt 로 크게 휘어 들어오면 접근 속도가 빨라 그 롤 뒤집기가 조준을
250 ~ 350 m 에서 놓치게 만든다.  이 봇은 150 ~ 180 m 까지 조준을 유지해 2 ~ 6 틱 (체력 0.03 ~ 0.10) 을 더 넣고,
그대로 이탈한다.  값(beta 여섯 칸 · 속도 · 이득)은 모델을 상대로 한 진화 탐색(`my_bt_tune.py`)으로 맞췄다.
"""
from __future__ import annotations

import math

# --- 환경 상수 (aircombat_gym/wvr/engagement.py 와 수동 동기) -------------------------------------------------------
MUZZLE_MS = 1050.0
KT_TO_MS = 0.514444
DECISION_HZ = 20.0
D_HEADING_MAX = 30.0           # 한 결정의 기수 델타 한계 [도]
D_SPEED_MAX = 20.0             # 속도 델타 한계 [kt]

# --- 봇 값 (진화 탐색 결과, 2026-11-24.  시드 61,000 ~ 61,499 로 맞추고 70,000 대로 검증) --------------------------------
#: 비낌 각도 표: 거리 [m] -> 상대를 기수에서 비껴 둘 각도 [도].  사이는 직선 보간, 밖은 끝값
BETA_RANGE_M = (1200.0, 1800.0, 2500.0, 3500.0, 5000.0, 8000.0)
BETA_DEG = (-1.04, -6.29, -4.09, 14.92, 55.72, 87.74)
V_IN_KT = 575.0                # 접근 속도 목표
GAIN = 4.2                     # 기수 오차 [도] -> 기수 델타 [도]
SIDE_LOCK_M = 6000.0           # 이 거리 안에서는 비끼는 쪽을 바꾸지 않는다
PASS_RANGE_M = 2500.0          # 이 거리 안에서 거리가 벌어지기 시작하면 교차를 지난 것
V_OUT_KT = 650.0               # 이탈 속도 목표
#: 12-01 사용자 "규칙 봇 hp 우위일 때 도망가는 거 빼줘" -- 교차 뒤 (· 피하기 판단 뒤) 상대를 꼬리에 두고 650 kt 로 곧게 달아나던 이탈을
#: 다시 붙기로 바꿨다: 리드 조준점으로 기수 (오차 x RE_GAIN), 선회율이 가장 높은 속도 (JSBSim 실측 500 kt 에서 10.4 도/초) 유지.
#: 앞서서 달아나 판정승 (학습에 쓰레기 판) 을 안 만든다.  GPU 판 (`gpu/script_bots.py`) 도 같은 값을 읽는다.
RE_GAIN = 4.0
RE_V_KT = 500.0
OUT_LIMIT_DEG = 3.0            # 이탈 중 기수 델타 한계 (뱅크 약 60 도 -- 급반전은 후반에 기체를 굴려 고도를 잃는다)
OUT_NEAR_M = 3000.0            # 이 거리 안에서 상대가 옆 · 앞에 있으면 한계를 풀고 돌아선다
OUT_FREE_DEG = 25.0
OUT_DEAD_DEG = 1.0             # 이탈 중 이보다 작은 오차는 무시
NEW_GAME_JUMP_M = 500.0        # 한 스텝에 이만큼 넘게 움직였으면 새 판

#: 값 찾기(`my_bt_tune.py`)가 작업 프로세스에서 덮어쓰는 자리: `beta` · `v_in` · `gain`.  비어 있으면 위 값 그대로
TUNE: dict = {}


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _interp(xs, ys, x: float) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            t = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + (ys[i] - ys[i - 1]) * t
    return ys[-1]


def _geometry(me, foe) -> tuple[float, float, float, float]:
    """한 기체가 본 상대: (거리 [m], 상대 방위 [rad, 오른쪽 +], 리드 조준점 방위 [rad], 거리 변화율 [m/s]).

    `me` · `foe` 는 관측의 기체 15 칸 (x, y, h, vx, vy, vz, nx, ny, nz, phi, theta, psi, p, q, r).
    조준점은 환경 `engagement.look` 과 같은 식 -- 탄속 1,050 m/s 로 날아가는 시간만큼 상대 속도를 직선 외삽한다.
    """
    dx, dy, dz = foe[0] - me[0], foe[1] - me[1], foe[2] - me[2]
    r = math.sqrt(dx * dx + dy * dy + dz * dz)
    rvx, rvy, rvz = foe[3] - me[3], foe[4] - me[4], foe[5] - me[5]
    tof = r / MUZZLE_MS
    psi = me[11]
    bearing = _wrap(math.atan2(dx, dy) - psi)
    lead = _wrap(math.atan2(dx + rvx * tof, dy + rvy * tof) - psi)
    r_dot = (dx * rvx + dy * rvy + dz * rvz) / max(1e-6, r)
    return r, bearing, lead, r_dot


class RuleBT:
    """행동 트리 본체.  `act(obs)` 는 39 채널 관측 -> (기수 델타 [도], 속도 델타 [kt])."""

    def __init__(self, beta=BETA_DEG, v_in: float = V_IN_KT, gain: float = GAIN) -> None:
        self.beta, self.v_in, self.gain = tuple(beta), float(v_in), float(gain)
        self.reset()

    def reset(self) -> None:
        self.passed = False          # 교차를 지났나 (지났으면 끝까지 이탈)
        self.side = 0.0              # 비끼는 쪽 (+1 = 상대를 내 기수 오른쪽에)
        self._last_xy = None

    def act(self, obs) -> tuple[float, float]:
        me = [float(v) for v in obs[0:15]]
        foe = [float(v) for v in obs[15:30]]
        # 채점기는 판 사이에 reset() 을 부르지 않는다 -- 위치 점프로 새 판을 알아챈다
        if self._last_xy is not None and math.hypot(me[0] - self._last_xy[0], me[1] - self._last_xy[1]) > NEW_GAME_JUMP_M:
            self.reset()
        self._last_xy = (me[0], me[1])

        r, bearing, lead, r_dot = _geometry(me, foe)
        v_kt = math.sqrt(me[3] * me[3] + me[4] * me[4] + me[5] * me[5]) / KT_TO_MS

        if not self.passed and r < PASS_RANGE_M and r_dot > 0.0:
            self.passed = True

        # --- 1. 이탈 ---------------------------------------------------------------------------------------------
        if self.passed:                                            # 다시 붙기 (12-01, 전에는 곧게 달아났다 -- `RE_GAIN` 주석)
            # 0 은 "목표 얼리기" 라 지난 선회 목표가 남는다 -- 아주 작은 값으로 지금 기수를 잡는다
            return (_clip(math.degrees(lead) * RE_GAIN, -D_HEADING_MAX, D_HEADING_MAX) or 1e-3,
                    D_SPEED_MAX if v_kt < RE_V_KT else -D_SPEED_MAX)

        # --- 2. 비낀 접근 ------------------------------------------------------------------------------------------
        if self.side == 0.0 or r > SIDE_LOCK_M:
            foe_bearing = _geometry(foe, me)[1]                    # 상대 기수 기준 내 방위
            self.side = 1.0 if foe_bearing >= 0.0 else -1.0
        beta = _interp(BETA_RANGE_M, self.beta, r)
        err = math.degrees(lead) - self.side * beta
        return (_clip(err * self.gain, -D_HEADING_MAX, D_HEADING_MAX),
                D_SPEED_MAX if v_kt < self.v_in else -D_SPEED_MAX)


# =====================================================================================================================
# 교수님 스크립트 봇 자리에 (my_h2h · my_gauntlet 의 `bt`)
# =====================================================================================================================

def _register() -> None:
    from aircombat_gym.wvr.baselines import BY_NAME, Bot

    class BT(Bot):
        """`RuleBT` 를 봇 좌석에.  `info` 는 읽지 않는다 -- 관측만 쓴다 (제출 형식과 같은 정보)."""

        name = "bt"

        def __init__(self) -> None:
            self.bt = RuleBT(**TUNE)

        def reset(self) -> None:
            self.bt.reset()

        def act(self, info=None, obs=None):
            d_heading, d_speed = self.bt.act(obs)
            return d_heading, d_speed, 0.0

    BY_NAME.setdefault(BT.name, BT)


try:
    _register()
except ImportError:          # 팀 폴더의 wrappers.py 로 복사돼 aircombat_gym 없이 읽힐 때
    pass


# =====================================================================================================================
# 교수님 형식 팀 폴더로 내보내기
# =====================================================================================================================

_POLICY_PY = '''"""룰베이스 BT -- 학습된 가중치 없이 규칙으로만 난다 (`wrappers.RuleBT`).  행동은 연속 (기수 · 속도)."""
import numpy as np

from wrappers import D_HEADING_MAX, D_SPEED_MAX, RuleBT


class Policy:
    ACTION_MODE = "continuous"

    def __init__(self, weights=None, device="cpu"):
        self.bt = RuleBT()

    def act(self, obs):
        d_heading, d_speed = self.bt.act(obs)
        return np.array([d_heading / D_HEADING_MAX, d_speed / D_SPEED_MAX], dtype=np.float32)

    def __str__(self):
        return "rule-based BT"
'''


def export(folder: str) -> None:
    """`folder` 에 policy.py · wrappers.py (이 파일 그대로) · policy_net.zip (빈 자리 채움) 을 쓴다."""
    import pathlib
    import shutil
    import zipfile

    out = pathlib.Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, out / "wrappers.py")
    (out / "policy.py").write_text(_POLICY_PY, encoding="utf-8")
    with zipfile.ZipFile(out / "policy_net.zip", "w") as z:        # 채점기는 가중치 파일이 있어야 폴더를 읽는다
        z.writestr("README.txt", "rule-based BT: no weights\n")
    print(f"팀 폴더: {out}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--export", metavar="폴더", required=True, help="교수님 형식 팀 폴더로 내보낸다")
    export(ap.parse_args().export)
