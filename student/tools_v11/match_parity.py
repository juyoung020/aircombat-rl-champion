"""대회 환경 (교수님 `match.py`) 대 우리 GPU 학습 시뮬 대조 (12-02 사용자 "대회 환경이랑 다른 버그가 있는지 리플레이해서 다 봐").

    python match_parity.py --red <우리 제출 폴더> --zip <같은 모델 zip> [--opps teamA_aggro,...] [--passes 1] [--seed0 1000000] [--out x.json]

1. 교수님 대회 환경 그대로 (`match.arena_env`: 조준 x 후방 피해 · 120 초 체력 판정 · 고도 띠 · 도주) 에서 우리 모델 (red) 대
   검증 상대 (blue) 를 대회 다섯 출발 (`config.yaml` scenarios, `match.py` 와 같은 씨앗) 로 돌리며, 스텝마다 두 기체가 엔진에 넣은
   명령 (기수 · 속도 · 고도 델타) 과 상태 · 체력을 남긴다 (`Combat.step` 을 감싼다).
2. 같은 첫 상태에서 GPU 학습 시뮬 (`sim_worker._gpu_batch`, 학습과 같은 엔진 -- 물리 · 교전 · 판정 커널) 에 그 명령을 끝까지 그대로
   먹인다 (갈라 치기의 강제 앞부분을 판 전체로).
3. 비교: 시간마다 위치 차 (0 ~ 5 · 10 · 30 초 최대), 체력 차, 첫 피해 시각, 끝 결과 (교수님 판정 대 GPU 판정).
   명령이 같아도 JSBSim (double) 과 GPU (float32) 의 반올림 차는 선회전에서 조금씩 커진다 (혼돈) -- 앞 몇 초 위치 차가 작고 결과 ·
   피해가 같은 쪽으로 나면 같은 환경이다.  한쪽으로 치우친 차 (예: GPU 만 늘 무승부) 가 버그 신호다.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDENT = HERE.parent
WVR = STUDENT.parent / "templates" / "project_wvr"
# 1 단계 (교수님 대회 환경) 에서는 교수님 폴더만 -- 팀 폴더마다 자기 `my_network` 를 싣는데, 우리 student 모듈이 먼저 올라와 있으면
# 그쪽이 잡혀 상대 zip 을 못 읽는다 (KeyError 'policy_class').  GPU 쪽 (2 단계) 은 대진을 다 돈 뒤에 student 를 붙인다
if str(WVR) not in sys.path:
    sys.path.insert(0, str(WVR))
os.environ.setdefault("AIRCOMBAT_GRID_CHUNK", "300")
FT = 0.3048


def _s9(st) -> list:
    """`sim_worker._s9` 와 같은 식 (교수님 기체 상태 -> GPU 9 칸)."""
    g = float(getattr(st, "gamma", 0.0) or 0.0)
    v = float(st.v)
    return [float(st.x), float(st.y), float(st.h_ft) * FT, float(st.phi), float(st.theta), float(st.psi),
            v * math.cos(g) * math.sin(st.psi), v * math.cos(g) * math.cos(st.psi), v * math.sin(g)]


def _student():
    # 1 단계에서 팀 폴더가 올린 같은 이름 모듈 (`my_network` 등) 을 내린다 -- 안 그러면 GPU 쪽이 상대 팀의 `my_network` 를 집는다
    st = str(STUDENT).replace("\\", "/").lower()
    for name, mod in list(sys.modules.items()):
        f = (getattr(mod, "__file__", None) or "").replace("\\", "/").lower()
        if f and ("/comp/pack/" in f or "/match5/players/" in f or (name.startswith(("my_", "wrappers", "policy")) and not f.startswith(st))):
            del sys.modules[name]
    for p in (str(STUDENT / "viewer"), str(STUDENT)):
        if p not in sys.path:
            sys.path.insert(0, p)

import numpy as np  # noqa: E402


def cpu_games(red_dir: str, opp_dir: str, passes: int, seed0: int):
    import arena
    import match
    from aircombat_gym.wvr.envs import base as B
    cfg = arena.load_config()
    red = match._team(cfg, "red", red_dir)
    blue = match._team(cfg, "blue", opp_dir)
    env = match.arena_env(cfg, red, blue)
    rec = {}
    orig = B.Combat.step

    def step(self, actions):
        rec["cmd"].append([list(map(float, actions["red"])) if actions["red"] is not None else [0.0, 0.0, 0.0],
                           list(map(float, actions["blue"])) if actions["blue"] is not None else [0.0, 0.0, 0.0]])
        out = orig(self, actions)
        rec["S"].append([_s9(self.ac["red"].state), _s9(self.ac["blue"].state)])
        rec["H"].append([float(self.health["red"]), float(self.health["blue"])])
        return out
    B.Combat.step = step
    games = []
    try:
        tally = match.Tally({"red": red.name, "blue": blue.name}, cfg["flee"]["forgiven"])
        for p in match.match_plan(cfg, seed0, tally, passes):
            obs, _ = env.reset(seed=p.seed, options={"swapped": p.swapped, "start": p.start, "fled_before": p.fled_before})
            c = env._combat
            rec.update(cmd=[], S=[], H=[])
            S0 = [_s9(c.ac["red"].state), _s9(c.ac["blue"].state)]
            while True:
                obs, _, term, trunc, info = env.step(red.act(obs))
                if term or trunc:
                    row = tally.add(p, info)
                    break
            games.append(dict(scen=p.label, seed=p.seed, S0=S0, cmd=rec["cmd"], S=rec["S"], H=rec["H"],
                              outcome=row.get("outcome"), t=float(c.t), fled=info.get("fled"),
                              decided_on=info.get("decided_on")))
    finally:
        B.Combat.step = orig
    return games


def gpu_replay(zip_red: str, zip_opp: str, games: list) -> list:
    _student()
    import sim_worker as W
    out = []
    for a in range(0, len(games), W.GRID_CHUNK):
        gs = games[a:a + W.GRID_CHUNK]
        T = max(len(g["cmd"]) for g in gs)
        rd = np.zeros((T, len(gs), 2), np.float32)
        fd = np.zeros((T, len(gs), 2), np.float32)
        for i, g in enumerate(gs):
            c = np.asarray(g["cmd"], np.float32)
            rd[:len(c), i] = c[:, 0, :2]
            fd[:len(c), i] = c[:, 1, :2]
        force = dict(n_pre=[len(g["cmd"]) for g in gs], red_d=rd, foe_del=fd)
        B = W._gpu_batch(zip_red, zip_opp, [g["S0"] for g in gs], [[1.0, 1.0]] * len(gs), 120.0, 0, record_obs=False,
                         force=force)
        for i in range(len(gs)):
            S_, H_, _A, _W, res = W._game(B, i, "red")
            out.append(dict(S=np.asarray(S_), H=np.asarray(H_), res=res, force_err=B.get("force_err")))
    return out


def compare(g: dict, r: dict) -> dict:
    Sc = np.asarray(g["S"])            # (T, 2, 9) 스텝 뒤 상태
    Hc = np.asarray(g["H"])
    Sg, Hg = r["S"], r["H"]
    n = min(len(Sc), len(Sg) - 1)
    # GPU 기록은 0 번이 첫 상태, i 번이 i 스텝 뒤 -- CPU 는 0 번이 1 스텝 뒤
    d = np.linalg.norm(Sc[:n, :, :3] - Sg[1:n + 1, :, :3], axis=-1).max(-1)
    dh = np.abs(Hc[:n] - Hg[1:n + 1, :2]).max(-1) if Hg.ndim == 2 else np.zeros(n)

    def upto(s):
        k = min(n, int(s * 20))
        return float(d[:k].max()) if k > 0 else 0.0

    def first_hit(H):
        hit = np.where((H[:, 0] < 1.0) | (H[:, 1] < 1.0))[0]
        return float(hit[0]) / 20.0 if len(hit) else None
    oc = {"kill": "win", "died": "loss", "mutual": "draw", "timeout": "draw"}.get(g["outcome"], g["outcome"])
    return dict(scen=g["scen"], seed=g["seed"], steps_cpu=len(Sc), steps_gpu=len(Sg) - 1,
                pos_err_5s=upto(5), pos_err_10s=upto(10), pos_err_30s=upto(30), pos_err_end=float(d.max()) if n else 0.0,
                hp_err_max=float(dh.max()) if n else 0.0,
                first_hit_cpu=first_hit(Hc), first_hit_gpu=first_hit(Hg[1:]) if len(Hg) > 1 else None,
                hp_end_cpu=[round(float(x), 3) for x in Hc[-1]], hp_end_gpu=[round(float(x), 3) for x in Hg[-1, :2]],
                out_cpu=oc, decided_on=g.get("decided_on"), fled=g.get("fled"), out_gpu=r["res"].get("red"),
                how_gpu=r["res"].get("how"), t_cpu=g["t"], t_gpu=r["res"].get("t"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--red", required=True, help="우리 제출 폴더 (my_submit.py 로 내보낸 것)")
    ap.add_argument("--zip", required=True, help="같은 모델 zip (GPU 쪽)")
    ap.add_argument("--opps", default="teamA_aggro,teamA_turtle,teamB_hitrun,teamB_turnfight,teamC_energy,teamC_headon")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=1_000_000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    allrows = []
    opps = a.opps.split(",")
    cpu = {opp: cpu_games(a.red, f"C:/aircombat-ab/comp/pack/{opp}", a.passes, a.seed0) for opp in opps}   # 1 단계: 대회 환경 전부 먼저
    for opp in opps:
        games = cpu[opp]
        reps = gpu_replay(a.zip, f"C:/aircombat-ab/comp/results/round3.zips/{opp}.zip", games)
        for g, r in zip(games, reps):
            row = dict(opp=opp, **compare(g, r))
            allrows.append(row)
            print(f"{opp:16s} {row['scen']:15s} 위치차 5초 {row['pos_err_5s']:7.2f} m · 10초 {row['pos_err_10s']:8.1f} · 30초 {row['pos_err_30s']:8.1f}"
                  f" | 첫 피해 CPU {row['first_hit_cpu']} GPU {row['first_hit_gpu']} | 끝 체력 CPU {row['hp_end_cpu']} GPU {row['hp_end_gpu']}"
                  f" | 결과 CPU {row['out_cpu']}({row['decided_on'] or ''}{' 도주 ' + str(row['fled']) if row['fled'] else ''}) {row['t_cpu']:.1f}s"
                  f" GPU {row['out_gpu']}({row['how_gpu']}) {row['t_gpu']}", flush=True)
    same = sum(r["out_cpu"] == r["out_gpu"] for r in allrows)
    print(f"\n합 {len(allrows)} 판: 결과 같음 {same} ({same / max(1, len(allrows)):.0%}) | 위치차 5 초 최대 {max(r['pos_err_5s'] for r in allrows):.2f} m · "
          f"중앙값 10 초 {np.median([r['pos_err_10s'] for r in allrows]):.1f} m | 결과 짝 {dict(Counter((r['out_cpu'], r['out_gpu']) for r in allrows))}")
    if a.out:
        Path(a.out).write_text(json.dumps(allrows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
