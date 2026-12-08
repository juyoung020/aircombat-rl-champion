"""바둑판 실험 기록 -> 약점 리포트 (12-01 사용자 "거기서 찾은 약점, 모든 판 리포트").

    python board_weakness.py <sim_lab/0013.json> [0018.json ...] [--side red|blue]   (기본: 이름에 s68 이 든 쪽 = 우리 모델)

기록을 여럿 주면 (상대 여럿 -- 같은 바둑판을 상대마다 돌린 것) 합쳐서 보고, 상대별 승 · 무 · 패를 따로 적는다.
판마다 출발 기하를 교범 출발 상황으로 가른다 (우리 모델 기준, 12-01 Neon High 자문 3-4 -- 옛 "중립" 이 62 % 를 한 덩어리로 묶었다):
  공세 출발     우리가 상대 뒤 반구에서 겨눔 (AA < 60 · ATA < 60)
  방어 출발     상대가 우리 뒤 반구에서 겨눔 (상대 AA < 60 · 상대 ATA < 60)
  정면 출발     서로 기수를 마주 (ATA < 60 · 상대 ATA < 60)
  측면 위협     상대만 우리를 겨눔 (상대 ATA < 45 · ATA >= 60) -- 우리 옆구리
  측면 선제     우리만 상대를 겨눔 (ATA < 45 · 상대 ATA >= 60)
  등짐 출발     서로 등짐 (ATA > 120 · 상대 ATA > 120)
  기타 중립     그 밖 (엇갈림)
거리 띠 1.5 km 안 · 1.5 ~ 3 km · 3 km 밖.  리포트 코드는 **판 수** (한 판에 여러 번 떠도 한 번) 로 세고 이벤트 수를 옆에 적는다.
같은 출발을 여러 번 돌린 기록 (칸의 `rep`) 이면 출발마다 반복 결과를 모아 "반복해도 지는 출발" 과 결과가 갈리는 비율 (잡음) 을 낸다.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "viewer"))
import sim_report as R  # noqa: E402

KO = {"release": "공세 포기", "noclose": "추격 실패", "turnrate": "선회율 열세", "bugout": "완전 이탈", "extend": "이격",
      "reversal": "체력 우위 역전", "overshoot": "오버슈트", "defensive": "방어 장기화", "noshot": "사격 기회 미전환",
      "altitude": "고도 띠 위험", "altcrit": "고도 실격선 근접", "headon": "정면 사격 교환", "headon_loss": "정면 교환 손해",
      "lufbery": "원 돌기 교착", "noengage": "교전 없음", "hit6": "6 시에서 맞음", "snapshot": "옆 · 앞에서 맞음",
      "brakedump": "고속 우위 포기", "fastwide": "고속 과선회", "lowenergy": "저속 피격 · 에너지 고갈", "farorbit": "원거리 헛선회"}
ORDER = ["공세 출발", "측면 선제", "정면 출발", "등짐 출발", "기타 중립", "측면 위협", "방어 출발"]
BANDS = ("1.5 km 안", "1.5~3 km", "3 km 밖")


def norm(a):
    return (a + 540.0) % 360.0 - 180.0


def geom(me, op):
    dx, dy = op["x"] - me["x"], op["y"] - me["y"]
    r = math.hypot(dx, dy)
    los = math.degrees(math.atan2(dx, dy))
    ata = abs(norm(los - me["hdg"]))                 # 내 기수와 상대 사이
    aa = abs(norm(los - op["hdg"]))                  # 상대 꼬리 방향과 나 사이 (0 = 내가 정6시)
    oata = abs(norm(los + 180.0 - op["hdg"]))        # 상대 기수와 나 사이
    oaa = abs(norm(los + 180.0 - me["hdg"]))         # 내 꼬리 방향과 상대 사이
    return r, ata, aa, oata, oaa


def situation(me, op):
    r, ata, aa, oata, oaa = geom(me, op)
    if ata < 60 and aa < 60:
        s = "공세 출발"
    elif oata < 60 and oaa < 60:
        s = "방어 출발"
    elif ata < 60 and oata < 60:
        s = "정면 출발"
    elif oata < 45 and ata >= 60:
        s = "측면 위협"
    elif ata < 45 and oata >= 60:
        s = "측면 선제"
    elif ata > 120 and oata > 120:
        s = "등짐 출발"
    else:
        s = "기타 중립"
    band = BANDS[0] if r < 1500 else BANDS[1] if r < 3000 else BANDS[2]
    return s, band, r


def how_kind(res: dict, o: str) -> str:
    """결과 갈래 -- 승 (격추 · 판정 · 상대 고도 실격) · 무 (동시 격추 · 시간초과 · 0.02 · 동시 실격) · 패 (격추 · 판정 · 고도 실격)."""
    h = res.get("how", "")
    return h if o == "무" else f"{o} {h}"


def spawn_of(m: dict, c: dict) -> tuple:
    if m.get("layout") == "board":
        return R.board_spawn(m, c)
    return c["red"], c["blue"]


def main():
    args = list(sys.argv[1:])
    side_arg = None
    if "--side" in args:
        i = args.index("--side")
        side_arg = args[i + 1]
        del args[i:i + 2]
    files = [Path(a) for a in args]
    tab = defaultdict(Counter)
    gcodes = defaultdict(Counter)
    all_g, all_ev = Counter(), Counter()
    kinds = Counter()
    losses = []
    tot = Counter()
    per_file = []
    reps = defaultdict(list)
    n = 0
    me_lab = None
    for f in files:
        m = json.loads(f.read_text(encoding="utf-8"))["meta"]
        side = side_arg or ("red" if "s68" in (m["red"].get("label", "") + m["red"].get("spec", "")) else "blue")
        opp = "blue" if side == "red" else "red"
        me_lab = m[side].get("label") or m[side]["spec"]
        op_lab = m[opp].get("label") or m[opp]["spec"]
        win, loss = ("win", "loss") if side == "red" else ("loss", "win")
        ft = Counter()
        for c in m["cells"]:
            rp, bp = spawn_of(m, c)
            pos = {"red": rp, "blue": bp}
            s, band, r = situation(pos[side], pos[opp])
            res = c["result"]["red"]
            o = "승" if res == win else "패" if res == loss else "무"
            n += 1
            tot[o] += 1
            ft[o] += 1
            kinds[how_kind(c["result"], o)] += 1
            tab[(s, band)][o] += 1
            seen = set()
            for sd, code, sev in c.get("codes", []):
                who = "우리" if sd == side else "상대" if sd == opp else "양쪽"
                name = f"{who} {KO.get(code, code)}"
                all_ev[name] += 1
                seen.add(name)
            for name in seen:
                all_g[name] += 1
                gcodes[(s, band)][name] += 1
            reps[(f.stem, c.get("i"), c.get("j"), c.get("hrel"), c.get("swap"), s, band, round(r))].append((o, c["k"]))
            if o == "패":
                losses.append((s, band, r, c, f.stem, sorted(seen)))
        per_file.append((f.stem, op_lab, ft))
    print(f"# 약점 리포트 -- 기록 {', '.join('#' + p[0] for p in per_file)} 합 {n} 판, 우리 = {me_lab}")
    print(f"전체: 승 {tot['승']} ({tot['승'] / n:.0%}) · 무 {tot['무']} ({tot['무'] / n:.0%}) · 패 {tot['패']} ({tot['패'] / n:.0%})")
    if len(per_file) > 1:
        for stem, op_lab, ft in per_file:
            k = sum(ft.values())
            print(f"- #{stem} vs {op_lab}: 승 {ft['승'] / k:.0%} · 무 {ft['무'] / k:.0%} · 패 {ft['패'] / k:.0%} ({k} 판)")
    print("결과 갈래: " + " · ".join(f"{k} {v}" for k, v in sorted(kinds.items(), key=lambda x: (x[0][0], -x[1]))))
    print("\n## 출발 상황 x 거리 (승 / 무 / 패, 많이 나온 리포트 -- 판 수)")
    for s in ORDER:
        for band in BANDS:
            t = tab.get((s, band))
            if not t:
                continue
            k = sum(t.values())
            top = ", ".join(f"{name} {v}" for name, v in gcodes[(s, band)].most_common(4))
            print(f"- {s} {band:8s} {k:4d} 판: 승 {t['승'] / k:4.0%} · 무 {t['무'] / k:4.0%} · 패 {t['패'] / k:4.0%}  | {top}")
    print("\n## 리포트 코드 (뜬 판 수 / 전체 판, 괄호 = 이벤트 수)")
    for name, v in all_g.most_common(16):
        print(f"- {name}: {v} 판 ({v / n:.0%}) ({all_ev[name]} 번)")
    multi = {k: v for k, v in reps.items() if len(v) > 1}
    if multi:
        mixed = sum(1 for v in multi.values() if len({o for o, _ in v}) > 1)
        nrep = max(len(v) for v in multi.values())
        print(f"\n## 같은 출발 반복 -- 출발 {len(multi)} 개 (출발당 {nrep} 번), 결과가 갈린 출발 {mixed} ({mixed / len(multi):.0%})")
        hard = sorted(((sum(o == "패" for o, _ in v) / len(v), key, v) for key, v in multi.items()), key=lambda x: (-x[0], x[1][7]))
        robust = [h for h in hard if h[0] >= 2 / 3]
        rc = Counter((key[5], key[6]) for _, key, _ in robust)
        print(f"반복의 2/3 이상 지는 출발 {len(robust)} 개 -- 상황별: " + ", ".join(f"{s} {b} {v}" for (s, b), v in rc.most_common()))
        for fr, key, v in robust[:15]:
            stem, i, j, hrel, swap, s, band, r = key
            print(f"- #{stem} k={v[0][1]:5d} {s} {r / 1000:.1f} km (오른쪽 {i} · 앞 {j}, 파랑 기수 +{hrel:.0f}°, "
                  f"{'자리 바꿈' if swap else '그대로'}) 패 {fr:.0%}")
    print(f"\n## 진 판 {len(losses)} 개 -- 상황별")
    lc = Counter((s, b) for s, b, *_ in losses)
    for (s, b), v in lc.most_common():
        print(f"- {s} {b}: {v}")
    print("\n## 진 판 예 (칸 번호 k -- 뷰어에서 바둑판 그 자리 · 방향)")
    for s, b, r, c, stem, cs in sorted(losses, key=lambda x: x[2])[:15]:
        print(f"- #{stem} k={c['k']:4d} {s} {r / 1000:.1f} km (오른쪽 {c.get('i')} · 앞 {c.get('j')} 칸, 파랑 기수 +{c.get('hrel', 0):.0f}°, "
              f"{'자리 바꿈' if c.get('swap') else '그대로'}) {c['result']['how']} {c['result']['t']:.0f} 초 | {', '.join(cs[:4])}")


if __name__ == "__main__":
    main()
