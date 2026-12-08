"""train.sh 기본값을 live.json (지금 쓰는 값) 에 맞춘다 (12-02 사용자 "디폴트 설정도 매번 기본으로 -- 자꾸 바뀌니까 그게 문제").

학습은 train.sh 의 시작 인자 · 환경 변수로 뜬 뒤 첫 이터에 live.json 을 덮는다.  둘이 다르면 재시작마다 그 사이에 설정이 출렁이고,
학습이 죽어 바깥 루프가 혼자 다시 띄울 때도 옛 값으로 뜬다.  그래서 재시작 (restart.sh) 마다 루프가 멈춘 동안 이것을 돌린다.

맞추는 것: 학습률 (--lr-decay 1:lr) · 엔트로피 목표 (AIRCOMBAT_ENT_TARGET) · 상대 풀 크기 · 리플레이 (AIRCOMBAT_RIVAL_ACTIVE · _REPLAY) ·
고정 · 3 배 무게 목록 (AIRCOMBAT_RIVAL_PIN · _HEAVY) · 봇 좌석 (--bot-seats) · 라이벌 좌석 (--rival-seats, self_seats 가 되게)

    python sync_defaults.py          # 고치고 바뀐 것을 찍는다
    python sync_defaults.py --check  # 고치지 않고 다른 것만 찍는다 (다르면 종료 코드 1)
"""
import json
import re
import sys
from pathlib import Path

R = Path("C:/aircombat-ab/hunt/s68")
TRAIN = R / "train.sh"
LIVE = R / "s68" / "live.json"
POOL = R / "s68" / "pool_w.json"


def main(check: bool) -> int:
    live = json.loads(LIVE.read_text(encoding="utf-8"))
    s = TRAIN.read_text(encoding="utf-8")
    s0 = s
    notes = []

    def arg(name: str, val: str):
        nonlocal s
        m = re.search(rf"--{name} (\S+)", s)
        if m is None:
            notes.append(f"⚠ --{name} 자리가 없다")
            return
        if m.group(1) != val:
            notes.append(f"--{name} {m.group(1)} -> {val}")
            s = s[:m.start(1)] + val + s[m.end(1):]

    def env(name: str, val: str, after: str):
        nonlocal s
        line = f"export {name}={val}"
        m = re.search(rf"^export {name}=(\S*)(.*)$", s, re.M)
        if m is None:
            k = s.index(after)
            k = s.index("\n", k) + 1
            s = s[:k] + line + "   # live.json 과 같게 (sync_defaults.py)\n" + s[k:]
            notes.append(f"{name} (없음) -> {val}")
        elif m.group(1) != val:
            notes.append(f"{name} {m.group(1)} -> {val}")
            s = s[:m.start(1)] + val + s[m.end(1):]

    if "lr" in live and live["lr"] not in (None, "off"):
        arg("lr-decay", f"1:{float(live['lr']):g}")
    if "ent_target" in live:
        env("AIRCOMBAT_ENT_TARGET", f"{float(live['ent_target']):g}", "export AIRCOMBAT_REST_SEATS")
    if "exp_rest_opp_w" in live:
        env("AIRCOMBAT_EXP_REST_OPP_W", f"{float(live['exp_rest_opp_w']):g}", "export AIRCOMBAT_REST_SEATS")
    if "exp_release_loss" in live:
        env("AIRCOMBAT_EXP_RELEASE_LOSS", f"{float(live['exp_release_loss']):g}", "export AIRCOMBAT_REST_SEATS")
    if "rival_active" in live:
        env("AIRCOMBAT_RIVAL_ACTIVE", str(int(live["rival_active"])), "export AIRCOMBAT_RIVAL_BF16")
    if "rival_replay" in live:
        env("AIRCOMBAT_RIVAL_REPLAY", f"{float(live['rival_replay']):g}", "export AIRCOMBAT_RIVAL_SWAP_IT")
    if "rival_pin" in live:
        env("AIRCOMBAT_RIVAL_PIN", "'" + ",".join(live["rival_pin"] or []) + "'", "export AIRCOMBAT_RIVAL_PFSP")
    if "rival_heavy" in live:
        env("AIRCOMBAT_RIVAL_HEAVY", "'" + ",".join(live["rival_heavy"] or []) + "'", "export AIRCOMBAT_RIVAL_PFSP")
    bots = {k: int(v) for k, v in (live.get("bots") or {}).items() if int(v) > 0}
    if "bots" in live:
        arg("bot-seats", ",".join(f"{k}={v}" for k, v in bots.items()) if bots else "none")
    if "self_seats" in live and POOL.is_file():
        share = json.loads(POOL.read_text(encoding="utf-8")).get("league", {}).get("share", {})
        seats = int(re.search(r"--seats (\d+)", s).group(1))
        n_exp = len(re.search(r"--exploiters (\S+)", s).group(1).split(","))
        exp_seats = int(re.search(r"--exp-seats (\d+)", s).group(1))
        ace = int(re.search(r"--ace-seats (\d+)", s).group(1))
        m_opp = re.search(r"^export AIRCOMBAT_EXP_OPP_EACH=(\d+)", s, re.M)
        exploit = int(m_opp.group(1)) * n_exp if m_opp else int(share.get("exploit", 0))   # 착취자 상대 좌석 = 착취자마다 x 수 (train.sh 값)
        rival = seats - n_exp * exp_seats - ace - exploit - sum(bots.values()) - int(live["self_seats"])
        if rival >= 1:
            arg("rival-seats", str(rival))
        else:
            notes.append(f"⚠ 라이벌 좌석이 {rival} 석이 된다 -- 그대로 둠")
    if not notes:
        print("train.sh 기본값 = live.json (다른 것 없음)")
        return 0
    print(("다른 것: " if check else "train.sh 고침: ") + " | ".join(notes))
    if not check and s != s0:
        TRAIN.write_text(s, encoding="utf-8", newline="\n")
    return 1 if check else 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv))
