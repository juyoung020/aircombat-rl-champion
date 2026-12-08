"""꼬리 · 선회전 실측 실험실 (12-01 사용자 "빙글빙글 돌 때 꼬리를 유지하는지, 도망갈 때 왜 끝까지 안 쫓는지 -- 봇으로 상황을 재현해 실측").

교수님 환경 (JSBSim F-16, CPU) 에서 Main (제출 폴더) 을 red 로, 스크립트 봇을 blue 로 한 판씩 돌리고 스텝마다 기하를 남긴다.

    python bfm_lab.py <Main 제출 폴더> <출력 폴더> [시나리오 이름 ...]

시나리오 = (봇, 출발 기하, 체력).  출발은 상대 (blue) 를 원점 · 북쪽 기수로 두고 Main 을 상대 기준 극좌표로 놓는다:
    behind_m   상대 꼬리에서 떨어진 거리
    off_deg    상대 꼬리 방향에서 돈 각 (+ = 상대 오른쪽 = 오른 선회의 안쪽)
    hdg_deg    Main 기수 - 상대 기수
봇 -- circle (한 방향으로 계속 최대 선회, 속도 유지) · run (곧게 가속) · run_rev (N 초 곧게 뒤 최대 선회) ·
      evader (교수님 봇: 위협받으면 무작위 방향으로 4~8 초 꺾기) · pursuit (교수님 봇: 나를 향해 기수를 돌림 = 마주 선회)
남기는 것 (스텝 0.05 초): 두 기체 위치 · 기수 · 속도 · 뱅크, 거리 · 접근 속도, 내 ATA (부호) · 리드각 · 상대 aa (0 = 내가 상대 정6시),
사격 구역 · 조준 유지 시간 · 체력, Main 이 낸 기수 · 속도 델타와 속도 확률 평균, 상대 선회원 (중심 · 반경) 기준 내 위치.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
WVR = ROOT / "templates" / "project_wvr"
sys.path.insert(0, str(WVR))
sys.path.insert(0, str(ROOT))

import arena  # noqa: E402
from aircombat_gym.wvr.baselines import BY_NAME, Bot, Evader  # noqa: E402
from aircombat_gym.wvr.envs.base import Initial  # noqa: E402

TURN = 30.0
DT = 0.05


# ----------------------------------------------------------------------------- 봇

class CircleBot(Bot):
    name = "circle"

    def __init__(self, side=1.0, dv=0.0):
        self.side, self.dv = float(side), float(dv)

    def act(self, info=None, obs=None):
        return (self.side * TURN, self.dv, 0.0)


class RunBot(Bot):
    name = "run"

    def act(self, info=None, obs=None):
        return (0.0, 20.0 if info["own_speed"] < 640.0 else 0.0, 0.0)


class RunRevBot(Bot):
    name = "run_rev"

    def __init__(self, t_run=15.0, side=1.0):
        self.t_run, self.side = float(t_run), float(side)

    def act(self, info=None, obs=None):
        if info["t"] < self.t_run:
            return (0.0, 20.0 if info["own_speed"] < 640.0 else 0.0, 0.0)
        return (self.side * TURN, 0.0, 0.0)


class AceHold(Bot):
    """교수님 ace 그대로, 고도 명령만 0 (원본은 고도를 따라가다 실격 -- 학습 ace 와 같은 AIRCOMBAT_ACE_ALT_HOLD)."""
    name = "ace_hold"

    def __init__(self):
        self.a = BY_NAME["ace"]()

    def reset(self):
        self.a.reset()

    def act(self, info=None, obs=None):
        h, v, _ = self.a.act(info, obs)
        return (h, v, 0.0)


class SmartRunBot(Bot):
    """놓아주면 돌아오는 도주형: 뒤 반구에서 (aa < 90) 3.5 km 안으로 쫓기면 곧게 가속해 달아나고,
    쫓는 쪽이 기수를 돌리거나 (내가 그 사거리 밖) 멀어지면 최대 선회로 돌아서 나를 향해 간다 (pursuit)."""
    name = "smart_run"

    def __init__(self):
        self.mode = "run"

    def reset(self):
        self.mode = "run"

    def act(self, info=None, obs=None):
        chased = info["range"] < 3500.0 and info["aa"] < math.radians(90.0)
        # 상대 (Main) 가 나를 겨누는지: 이 봇 쪽 info 의 opp 시점은 없어서 under_track 와 거리로 대신
        if self.mode == "run" and not chased and info["t"] > 3.0:
            self.mode = "attack"
        if self.mode == "attack" and chased and info["range"] < 2000.0:
            self.mode = "run"
        if self.mode == "run":
            return (0.0, 20.0 if info["own_speed"] < 640.0 else 0.0, 0.0)
        return (self._turn(info["ata_signed"]), 20.0 if info["own_speed"] < 520.0 else (-20.0 if info["own_speed"] > 560.0 else 0.0), 0.0)


def make_bot(kind, env, **kw):
    if kind == "ace_hold":
        return AceHold()
    if kind == "smart_run":
        return SmartRunBot()
    if kind == "circle":
        return CircleBot(**kw)
    if kind == "run":
        return RunBot()
    if kind == "run_rev":
        return RunRevBot(**kw)
    if kind == "evader":
        return Evader(env._rng)
    return BY_NAME[kind]()


# ----------------------------------------------------------------------------- Main

class MainPilot:
    """제출 `policy.Policy` 그대로 + 속도 확률 평균을 같이 본다."""

    def __init__(self, folder: Path):
        sys.path.insert(0, str(folder))
        spec = importlib.util.spec_from_file_location("main_policy", folder / "policy.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.p = mod.Policy(str(folder / "policy_net.zip"))
        self.last = {}

    def reset(self):
        mod_state = type(self.p.state)
        self.p.state = mod_state()

    @torch.no_grad()
    def act(self, obs):
        p = self.p
        a = p.act(obs)
        # 같은 관측으로 속도 확률만 다시 (상태 갱신 없이 마지막 입력을 쓸 수 없어서 -- act 안 값과 같다)
        self.last = dict(dh=float(a[0]) * TURN, dv=float(a[1]) * 20.0)
        return a


class _Opp:
    def __init__(self, kind, kw):
        self.kind, self.kw = kind, kw

    def pilot(self, env):
        return make_bot(self.kind, env, **self.kw)


class LabEnv(arena.ArenaEnv):
    def __init__(self, ic: Initial, opp: _Opp, **kw):
        self._ic = ic
        super().__init__({}, opp, **kw)

    def sample(self, rng):
        return self._ic, self.opponent.pilot(self)


def initial(sc) -> Initial:
    """상대 (blue) 원점 · 기수 0, Main (red) 은 상대 꼬리 기준 극좌표."""
    d = float(sc.get("behind_m", 1000.0))
    off = math.radians(float(sc.get("off_deg", 0.0)))
    # 상대 꼬리 방향 = 남쪽 (기수 0 의 반대).  off + = 상대 오른쪽 (동쪽) 으로 돈다
    x, y = d * math.sin(off), -d * math.cos(off)
    v_m, v_o = float(sc.get("v_main", 500.0)), float(sc.get("v_opp", 500.0))
    return Initial("lab", ((x, y), (0.0, 0.0)), (float(sc.get("hdg_deg", 0.0)), 0.0), (v_m, v_o))


# ----------------------------------------------------------------------------- 한 판

def run(main: MainPilot, sc: dict, seed: int = 0) -> dict:
    env = LabEnv(initial(sc), _Opp(sc["bot"], sc.get("bot_kw", {})), altitude_band_ft=1000,
                 time_limit_s=float(sc.get("t_max", 120.0)), decide_on_health=True,
                 action_mode="continuous", seed=seed, seat="red")
    obs, info = env.reset(seed=seed)
    c = env._combat
    c.health["red"] = float(sc.get("h_main", 1.0))
    c.health["blue"] = float(sc.get("h_opp", 1.0))
    main.reset()
    rows = []
    prev_psi_b = None
    done = False
    while not done:
        a = main.act(obs)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        R_, B_ = c.ac["red"].state, c.ac["blue"].state
        psi_b = B_.psi
        w_b = 0.0 if prev_psi_b is None else (math.remainder(psi_b - prev_psi_b, 2 * math.pi) / DT)
        prev_psi_b = psi_b
        # 상대 선회원: 중심 = 상대 위치 + 반경 x (선회 쪽 법선).  x 동 · y 북, 기수 psi (북 0, 시계)
        if abs(w_b) > math.radians(2.0):
            Rb = B_.v / abs(w_b)
            nrm = (math.cos(psi_b), -math.sin(psi_b)) if w_b > 0 else (-math.cos(psi_b), math.sin(psi_b))
            cx, cy = B_.x + Rb * nrm[0], B_.y + Rb * nrm[1]
            dc = math.hypot(R_.x - cx, R_.y - cy)
        else:
            Rb, dc = float("nan"), float("nan")
        rows.append(dict(
            t=round(info["t"], 3),
            mx=R_.x, my=R_.y, mpsi=math.degrees(R_.psi), mv=R_.v_kt, mphi=math.degrees(R_.phi), mh=R_.h_ft,
            ox=B_.x, oy=B_.y, opsi=math.degrees(B_.psi), ov=B_.v_kt, ophi=math.degrees(B_.phi),
            r=info["range"], rr=info["range_rate"], ata=math.degrees(info["ata_signed"]),
            lead=math.degrees(info["lead_signed"]), aa=math.degrees(info["aa"]),
            wez=bool(info["in_wez"]), owez=bool(info["opp_in_wez"]), trk=info["track_time"],
            hm=info["own_health"], ho=info["opp_health"], dh=main.last["dh"], dv=main.last["dv"],
            ow=math.degrees(w_b), oR=Rb, dc=dc))
    out = dict(outcome=info.get("outcome", ""), decided=info.get("decided_on", ""), t=rows[-1]["t"],
               hm=rows[-1]["hm"], ho=rows[-1]["ho"])
    return dict(sc=sc, res=out, rows=rows)


# ----------------------------------------------------------------------------- 요약 · 그림

def summary(g: dict) -> dict:
    R = g["rows"]
    a = {k: np.array([x[k] for x in R], dtype=float) for k in ("t", "r", "rr", "ata", "aa", "mv", "ov", "dv", "dh", "trk", "dc", "oR", "ow")}
    wez = np.array([x["wez"] for x in R]); owez = np.array([x["owez"] for x in R])
    tail = (a["aa"] < 60) & (np.abs(a["ata"]) < 45)          # 내가 상대 뒤 반구 + 겨눔
    s = dict(outcome=g["res"]["outcome"], decided=g["res"]["decided"], t=g["res"]["t"],
             dmg_dealt=round(R[0]["ho"] - R[-1]["ho"] if False else (g["sc"].get("h_opp", 1.0) - R[-1]["ho"]), 3),
             dmg_taken=round(g["sc"].get("h_main", 1.0) - R[-1]["hm"], 3),
             wez_s=round(wez.sum() * DT, 1), opp_wez_s=round(owez.sum() * DT, 1),
             tail_s=round(tail.sum() * DT, 1),
             r_med=round(float(np.median(a["r"])), 0),
             r_tail_med=round(float(np.median(a["r"][tail])), 0) if tail.any() else None,
             mv_med=round(float(np.median(a["mv"])), 0), ov_med=round(float(np.median(a["ov"])), 0),
             mv_max=round(float(a["mv"].max()), 0),
             dv_pos=round(float((a["dv"] > 0.5).mean()), 2), dv_neg=round(float((a["dv"] < -0.5).mean()), 2))
    circ = np.isfinite(a["dc"]) & np.isfinite(a["oR"])
    if circ.sum() > 20:
        s["inside_circle"] = round(float((a["dc"][circ] < a["oR"][circ]).mean()), 2)
        s["dc_over_R_med"] = round(float(np.median(a["dc"][circ] / a["oR"][circ])), 2)
    return s


def plot(g: dict, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    R = g["rows"]
    t = np.array([x["t"] for x in R])
    f = plt.figure(figsize=(15, 9))
    ax = f.add_subplot(1, 2, 1)
    mx, my = np.array([x["mx"] for x in R]), np.array([x["my"] for x in R])
    ox, oy = np.array([x["ox"] for x in R]), np.array([x["oy"] for x in R])
    wez = np.array([x["wez"] for x in R]); owez = np.array([x["owez"] for x in R])
    ax.plot(ox, oy, color="#d9534f", lw=1.2, label="상대 (봇)")
    ax.plot(mx, my, color="#2b6cb0", lw=1.2, label="Main")
    ax.scatter(mx[wez], my[wez], s=4, color="#2b6cb0", zorder=3, label="Main 사격 구역")
    ax.scatter(ox[owez], oy[owez], s=4, color="#d9534f", zorder=3, label="상대 사격 구역")
    for k in range(0, len(R), 100):                      # 5 초마다 두 기체 잇기
        ax.plot([mx[k], ox[k]], [my[k], oy[k]], color="#999", lw=0.5)
        ax.annotate(f"{t[k]:.0f}", (mx[k], my[k]), fontsize=7, color="#2b6cb0")
    ax.plot(mx[0], my[0], "o", color="#2b6cb0"); ax.plot(ox[0], oy[0], "o", color="#d9534f")
    ax.set_aspect("equal"); ax.legend(fontsize=8, loc="best"); ax.set_title(title, fontsize=10)
    ax.set_xlabel("동 (m)"); ax.set_ylabel("북 (m)")
    keys = [("r", "거리 m", None), ("mv", "속도 kt (Main 파랑 · 상대 빨강)", "ov"), ("aa", "상대 aa 도 (0 = 내가 정6시) · 내 ATA (주황)", "ata"),
            ("dv", "Main 속도 델타 kt · 기수 델타/3 (회색)", "dh")]
    for i, (k, lab, k2) in enumerate(keys):
        a2 = f.add_subplot(4, 2, 2 * i + 2)
        a2.plot(t, [x[k] for x in R], color="#2b6cb0", lw=1)
        if k2 == "ov":
            a2.plot(t, [x["ov"] for x in R], color="#d9534f", lw=1)
        elif k2 == "ata":
            a2.plot(t, [x["ata"] for x in R], color="#e67e22", lw=1)
        elif k2 == "dh":
            a2.plot(t, [x["dh"] / 3 for x in R], color="#999", lw=0.6)
        if k == "r":
            a2.axhline(1500, color="#aaa", ls="--", lw=0.6); a2.axhline(600, color="#aaa", ls=":", lw=0.6)
            a2.fill_between(t, 0, np.where(wez, 1500, 0), color="#2b6cb0", alpha=0.12, step="mid")
        a2.set_ylabel(lab, fontsize=8); a2.grid(alpha=0.3)
    f.tight_layout(); f.savefig(path, dpi=90); plt.close(f)


# ----------------------------------------------------------------------------- 시나리오

LEAD = dict(h_main=1.0, h_opp=0.8)
SCEN = {
    # 선회: 상대가 오른쪽으로 계속 최대 선회 (500 kt)
    "circle_6_1000_lead":  dict(bot="circle", behind_m=1000, **LEAD),
    "circle_6_2000_lead":  dict(bot="circle", behind_m=2000, **LEAD),
    "circle_6_1000_even":  dict(bot="circle", behind_m=1000),
    "circle_in30_1500_lead": dict(bot="circle", behind_m=1500, off_deg=30, **LEAD),
    # 도주: 곧게 650 kt 까지 가속
    "run_6_1500_lead":     dict(bot="run", behind_m=1500, **LEAD),
    "run_6_1500_even":     dict(bot="run", behind_m=1500),
    "run_6_3000_even":     dict(bot="run", behind_m=3000),
    # 도주 15 초 뒤 반전 (오른쪽 최대 선회)
    "runrev_6_1500_lead":  dict(bot="run_rev", behind_m=1500, bot_kw=dict(t_run=15.0), **LEAD),
    # 반응형: 위협받으면 꺾기 (교수님 evader) · 나를 향해 돌기 (pursuit)
    "evader_6_1500_lead":  dict(bot="evader", behind_m=1500, **LEAD),
    "pursuit_6_1500_lead": dict(bot="pursuit", behind_m=1500, **LEAD),
    # 정면으로 스쳐 지난 뒤 서로 도는 선회전 (Main 은 상대 앞 4 km, 상대 기수선에서 15 도 비켜 마주 봄)
    "merge_pursuit_even":  dict(bot="pursuit", behind_m=4000, off_deg=165, hdg_deg=180),
    "merge_pursuit_lead":  dict(bot="pursuit", behind_m=4000, off_deg=165, hdg_deg=180, **LEAD),
    "merge_lead_even":     dict(bot="lead", behind_m=4000, off_deg=165, hdg_deg=180),
    "merge_ace_even":      dict(bot="ace_hold", behind_m=4000, off_deg=165, hdg_deg=180),
    "merge_ace_lead":      dict(bot="ace_hold", behind_m=4000, off_deg=165, hdg_deg=180, **LEAD),
    # 놓아주면 돌아오는 도주형 (Main 은 뒤 2 km)
    "smartrun_6_2000_even": dict(bot="smart_run", behind_m=2000),
    "smartrun_6_2000_lead": dict(bot="smart_run", behind_m=2000, **LEAD),
}


def main():
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    names = sys.argv[3:] or list(SCEN)
    out.mkdir(parents=True, exist_ok=True)
    pilot = MainPilot(folder)
    allsum = {}
    for nm in names:
        g = run(pilot, SCEN[nm])
        s = summary(g)
        allsum[nm] = s
        (out / f"{nm}.json").write_text(json.dumps(g, ensure_ascii=False), encoding="utf-8")
        plot(g, out / f"{nm}.png", f"{nm}  -> {s['outcome']} {s['decided']}  {s['t']:.0f} 초")
        print(nm, json.dumps(s, ensure_ascii=False), flush=True)
    (out / "summary.json").write_text(json.dumps(allsum, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
