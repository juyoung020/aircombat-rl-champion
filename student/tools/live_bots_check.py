"""학습 중 제어 (`live.json`, `gpu/live_ctl.py`) 의 **실제 학습 경로** 시험 -- 교수님 봇 좌석을 학습 중에 켜고 · 바꾸고 · 끈다.

인자 없이 = `train_gpu` 기본값 (착취자 5 · 라이벌 · 롤아웃 그래프 · 생성 커널) 을 환경 수만 줄여 돈다.  본학습 인자를 그대로 줘도 된다.

    롤아웃 3 뒤   live.json = 봇 넷 각 2 석 + Main 엔트로피 계수 고정 1e-4   -> 이터 4 에 실린다
    롤아웃 6 뒤   live.json = pursuit 4 · evader 4 (바꾸기) + 엔트로피 목표 제어 5.0 으로 되돌림 (최대 엔트로피보다 높아 계수가 올라가야 한다)
    롤아웃 9 뒤   live.json = 봇 없음 (끄기) + 엔트로피 계수 고정 1e-4 + 안전장치 바닥 10 (H 가 늘 아래 -- 5 이터 뒤 발동)
                -> 이터 10 에 실리고 이터 14 에 목표 제어 0.4 (`ent_guard_target`) 로 바뀌어 끝까지 그대로

롤아웃마다 확인: 좌석표의 봇 좌석 수 · 자가대전 PFSP 몫 · 봇 구간에서 롤아웃
마지막 스텝의 상대 델타 (`vec._foe_del_in`) 가 그 봇이 낸 값 (`bot.out`) 과 같은가 (그래프 재생이 그 봇을 돌렸다),
Main 엔트로피 계수가 고정 동안 1e-4 그대로인가 · 되돌린 뒤 목표 제어로 움직이는가 (착취자는 목표 제어 그대로),
`[kgen]` 물러섬 줄이 없나.  끄면 좌석표가 처음과 같아야 한다.  안전장치 줄이 정확히 한 번.

    cd student
    PYTHONUTF8=1 python ../../gpurun.py tools/live_bots_check.py -- --envs 4224 --run lt --runs-dir <스크래치> --scratch
"""
from __future__ import annotations

import builtins
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))

rest = sys.argv[1:]
if rest and rest[0] == "--":
    rest = rest[1:]
ITERS = int(os.environ.get("LT_ITERS", "16"))

import gpu.train_gpu as T  # noqa: E402

bad: list[str] = []
log: list[str] = []
_print = builtins.print


def _p(*x, **k):
    s = " ".join(str(v) for v in x)
    if "[kgen]" in s or "⚠" in s or "학습 중 제어" in s or "엔트로피 안전장치" in s:
        log.append(s.strip())
    if "[kgen]" in s or "⚠ 봇" in s or "⚠ 엔트로피" in s or "⚠ live" in s:
        bad.append(s.strip())
    _print(*x, **k)


builtins.print = _p

PLAN = {3: {"bots": {"pursuit": 2, "lead": 2, "circler": 2, "evader": 2}, "ent_coef_fixed": 1e-4},
        6: {"bots": {"pursuit": 4, "evader": 4}, "ent_target": 5.0},
        9: {"bots": {}, "ent_coef_fixed": 1e-4, "ent_floor_h": 10.0, "ent_guard_target": 0.4}}
cnt = {"n": 0}
st: dict = {}
_cm = T.collect_multi


def _frame_locals():
    f = sys._getframe(2)
    while f is not None and not all(k in f.f_locals for k in ("lg", "main_L", "exps", "run_dir")):
        f = f.f_back
    return f.f_locals if f is not None else None


def cm(vec, learners, acts):
    cnt["n"] += 1
    n = cnt["n"]
    L = _frame_locals()
    lg, run_dir = L["lg"], Path(L["run_dir"])
    if "seat0" not in st:
        st["seat0"] = (lg.seat_line(), int(lg.share.get("pfsp", 0)))
    r = _cm(vec, learners, acts)
    # 이번 롤아웃의 봇 구간 -- 마지막 스텝의 상대 델타가 그 봇의 출력인가
    spans = list(lg.script_bots.items())
    same = all(bool((vec._foe_del_in[lo:hi] == bot.out).all()) for _k, (lo, hi, bot) in spans)
    alt = sum(int((bot.out[:, 2] != 0).sum()) for _k, (lo, hi, bot) in spans)
    want = {"pursuit": 2, "lead": 2, "circler": 2, "evader": 2} if 4 <= n <= 6 else         {"pursuit": 4, "evader": 4} if 7 <= n <= 9 else {}
    tot = sum(want.values())
    ok_seats = dict(lg.script_seats) == want and sum(hi - lo for _k, (lo, hi, _b) in spans) == tot * lg.plan.block
    ok_f = int(lg.share.get("pfsp", 0)) == st["seat0"][1] - tot
    geo = f"자가대전 PFSP {lg.share.get('pfsp')} (처음 {st['seat0'][1]})"
    m0 = L["main_L"].model
    ec = float(m0.ent_coef)
    xs = [float(x.model.ent_coef) for x in L["exps"]]
    if 4 <= n <= 6:
        ok_ent = ec == 1e-4 and getattr(m0, "_ent_fixed", False)
    elif 7 <= n <= 9:
        ok_ent = (not getattr(m0, "_ent_fixed", False)) and getattr(m0, "_live_ent_target", None) == 5.0
        if n == 9:
            ok_ent = ok_ent and ec > 1e-4           # 목표 제어로 올라갔다
    elif 10 <= n <= 13:                             # 다시 고정 -- 안전장치 창 (5 이터) 이 아직 안 찼다
        ok_ent = ec == 1e-4 and getattr(m0, "_ent_fixed", False)
    elif n >= 14:                                   # 안전장치 발동 -- 목표 제어 0.4, H 가 올라가도 그대로
        ok_ent = (not getattr(m0, "_ent_fixed", False)) and getattr(m0, "_live_ent_target", None) == 0.4
    else:
        ok_ent = True
    ok_x = all(not getattr(x.model, "_live_ent", False) for x in L["exps"])
    good = ok_seats and ok_f and same and ok_ent and ok_x
    line = (f"  [시험] 롤아웃 {n}: 봇 {dict(lg.script_seats) or '없음'} (구간 {len(spans)}, 환경 "
            f"{sum(hi - lo for _k, (lo, hi, _b) in spans)})  {geo}  델타 = 봇 출력 {same}  고도 명령 {alt}  "
            f"Main ent_coef {ec:.3g} 고정 {getattr(m0, '_ent_fixed', False)} 목표 {getattr(m0, '_live_ent_target', None)}  "
            f"착취자 {[f'{x:.2g}' for x in xs]}  -> {'맞다' if good else '틀리다'}")
    _print(line, flush=True)
    if not good:
        bad.append(line)
    if n == 10:
        back = (lg.seat_line(), int(lg.share.get("pfsp", 0))) == st["seat0"]
        _print(f"  [시험] 끈 뒤 좌석표가 처음과 {'같다' if back else '다르다'}: {lg.seat_line()}", flush=True)
        if not back:
            bad.append("끈 뒤 좌석표가 다르다")
    if n in PLAN:
        (run_dir / "live.json").write_text(json.dumps(PLAN[n], ensure_ascii=False), encoding="utf-8")
        _print(f"  [시험] 롤아웃 {n} 뒤 live.json <- {PLAN[n]}", flush=True)
    if n >= ITERS:
        applied = [s for s in log if "학습 중 제어" in s]
        guard = [s for s in log if "엔트로피 안전장치" in s]
        _print(f"\n=== 학습 중 제어 시험 {n} 롤아웃: 실린 줄 {len(applied)} (3 이어야 한다), 안전장치 줄 {len(guard)} "
               f"(1 이어야 한다), 걸린 것 {len(bad)}")
        for s in guard + bad[:20]:
            _print("   ", s)
        ok = not bad and len(applied) == 3 and len(guard) == 1
        _print("통과" if ok else "실패", flush=True)
        os._exit(0 if ok else 1)
    return r


T.collect_multi = cm
T.main(rest)
