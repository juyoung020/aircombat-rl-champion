"""`gpu/league.py` 의 `--league-mix` 길 CPU 시험 (가중치 파일 없이 구성원 · 창만으로).

    python test/test_league_mix.py

보는 것: 승무패 창 저장 · 이어받기, 승무패 구간 하한이 은퇴를 정한다, 현역 선발 몫 (못 이기는 · 비슷한 · 잊은 · 모르는),
좌석 몫이 1위식 (최신 20 % 상한, 못 이기는 상대가 더 받는다), mix 를 끄면 옛 길 그대로.
"""
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "gpu"))
import league as LG  # noqa: E402


def make(mix=True, active=8):
    d = Path(tempfile.mkdtemp(prefix="lgmix_"))
    lg = LG.League(d, n_envs=4800, device="cpu", seats=48, mix=mix, active_selves=active, perm_every=0,
                   share=dict(fixed=0))
    for k in range(14):
        lg.add_member(f"self@{k * 100}", "self", sd=None)
    return lg


def push(lg, mid, w, mu, to, l):
    n = w + mu + to + l
    s = w + 0.5 * mu + LG.TIMEOUT_SCORE * to
    lg._form_push(mid, s, n, [w, mu, to, l] if lg.mix else None)


def test_retire_and_select():
    lg = make()
    # 0 = 최신.  1~3 쉬운 상대 (본체 95 %), 4~5 못 이기는 (30 %), 6~7 반반, 8 은 잊은 (최고 0.9 -> 지금 0.6), 9~13 판 없음
    for mid in (1, 2, 3):
        push(lg, mid, 1900, 50, 0, 50)
    for mid in (4, 5):
        push(lg, mid, 600, 0, 200, 1200)
    for mid in (6, 7):
        push(lg, mid, 1000, 0, 0, 1000)
    push(lg, 8, 1200, 0, 0, 800)
    lg.members[8].peak = 0.90
    lg.it = 1000
    for m in lg.members:                                  # 방금 붙어 본 것으로 (보관 재측정 `recheck_archive` 이 창을 비우지 않게)
        m.seen_it = lg.it
    info = lg.rebuild_pool()
    retired = {m.mid for m in lg.members if m.retired}
    assert retired == {1, 2, 3}, retired                  # 하한 > 0.80 인 쉬운 상대만 은퇴
    act = lg.pool["latest"] + lg.pool["active"]
    assert act[0] == 13 and len(act) == 8, act            # 최신 (가장 큰 mid) + 7
    # 정원 7 의 몫: 못 이기는 2 · 반반 1 · 잊은 1 · 나머지 3 (하한 낮은 순 = 아직 모르는 상대)
    for mid in (4, 5, 8):
        assert mid in act, (mid, act)
    assert (6 in act) != (7 in act), act
    assert sum(i in act for i in (9, 10, 11, 12)) == 3, act
    plan = lg.seat_plan()
    seats = {i: plan.member.count(i) for i in set(plan.member)}
    main = lg.main_seats
    assert seats.get(13, 0) <= round(0.20 * main) + 1, (seats, main)   # 최신 20 % 상한
    half = 6 if 6 in act else 7
    assert seats[4] >= seats[half], seats                 # 못 이기는 상대가 반반보다 덜 받지 않는다
    print("  현역", [lg.members[i].tag for i in act], " 좌석", seats, " 정보", info)


def test_save_load():
    lg = make()
    push(lg, 4, 600, 0, 200, 1200)
    lg.members[4].peak = 0.5
    lg.save()
    lg2 = LG.League(lg.dir, n_envs=4800, device="cpu", seats=48, mix=True, active_selves=8, perm_every=0,
                    share=dict(fixed=0))
    assert lg2.load()
    assert lg2.form_counts(4) == [600.0, 0.0, 200.0, 1200.0]
    assert lg2.members[4].peak == 0.5
    assert abs(lg2.lcb(4) - lg.lcb(4)) < 1e-12


def test_off_is_old():
    lg = make(mix=False, active=LG.ACTIVE_SELVES)
    push(lg, 4, 600, 0, 200, 1200)
    assert len(lg.form[4][0]) == 2                        # 옛 창 모양
    s, n = lg.form_stat(4)
    assert lg.lcb(4) == LG.wilson(s, n)[1]


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn()
            print("통과", k)
