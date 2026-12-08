"""넓은 GPU 검증 조합 -- gpu_gauntlet.sh 결과 (<이름>.txt.games.json · <이름>.txt.starts.json) 에서 출발마다 다른 zip 의 판을 골라
하이브리드 성적을 맞추고 제출본 (첫 zip) 과 같은 판끼리 비교한다.

    python gpu_compose.py <이름> <나란히 zip 번호> <쫓음 번호> <쫓김 번호> <정면 번호> [이름표]      (번호 = gpu_gauntlet.sh 에 준 zip 순서, 0 부터)

출발 글자 (val_kernel.START_CODES): a 나란히 · b 나란히 바꿈 · c 추격 우리가 쫓음 · d 추격 우리가 쫓김 · h 정면 · r 그 밖 (나란히 몫).
"""
import json
import sys
from collections import Counter
from pathlib import Path

O = Path("C:/aircombat-ab/hunt/sft/gpu_gauntlet")


def group(name: str) -> str:
    if name.startswith("team"):
        return "팀6"
    if name.startswith("bt"):
        return "룰베이스 봇"
    if name.startswith("고정_"):
        return "고정 착취자"
    if name == "ext_team":
        return "ext_team"
    return "풀리그"


def main():
    nm, *idx = sys.argv[1:6]
    label = sys.argv[6] if len(sys.argv) > 6 else "하이브리드"
    ia, ic, id_, ih = (int(x) for x in idx)
    g = json.loads(Path(O / f"{nm}.txt.games.json").read_text(encoding="utf-8"))
    st = json.loads(Path(O / f"{nm}.txt.starts.json").read_text(encoding="utf-8"))["starts"]
    zips = list(g)
    pick = {"a": ia, "b": ia, "r": ia, "c": ic, "d": id_, "h": ih}
    base = zips[0]
    tot = {k: Counter() for k in ("제출본", label)}
    grp = {}
    per_start = {k: Counter() for k in ("제출본", label)}
    for opp in g[base]:
        s0 = g[base][opp]
        hy = "".join(g[zips[pick[st[i]]]][opp][i] for i in range(len(s0)))
        for k, s in (("제출본", s0), (label, hy)):
            c = Counter(s)
            tot[k].update(c)
            grp.setdefault(group(opp), {"제출본": Counter(), label: Counter()})[k].update(c)
            for i, ch in enumerate(s):
                per_start[k][(st[i], ch)] += 1
    n = sum(tot["제출본"].values())
    print(f"상대 {len(g[base])} 개, {n} 판 (개체 {len(zips)}: {', '.join(Path(z).stem for z in zips)})")
    print(f"조합: 나란히 {Path(zips[ia]).stem} · 쫓음 {Path(zips[ic]).stem} · 쫓김 {Path(zips[id_]).stem} · 정면 {Path(zips[ih]).stem}")
    for k in tot:
        t = tot[k]
        print(f"  {k:10s} 승 {t['W']} ({100*t['W']/n:.1f}%) 패 {t['L']} ({100*t['L']/n:.1f}%) 무 {t['D']} ({100*t['D']/n:.1f}%)")
    print("묶음별 (승/패/무): 제출본 -> " + label)
    for gname, d in grp.items():
        a, b = d["제출본"], d[label]
        print(f"  {gname:12s} {a['W']}/{a['L']}/{a['D']} -> {b['W']}/{b['L']}/{b['D']}")
    print("출발별 (승/패/무): 제출본 -> " + label)
    for code, kname in (("a", "나란히"), ("b", "나란히바꿈"), ("c", "쫓음"), ("d", "쫓김"), ("h", "정면"), ("r", "그 밖")):
        a = [per_start["제출본"][(code, ch)] for ch in "WLD"]
        b = [per_start[label][(code, ch)] for ch in "WLD"]
        if sum(a):
            print(f"  {kname:8s} {a[0]}/{a[1]}/{a[2]} -> {b[0]}/{b[1]}/{b[2]}")


if __name__ == "__main__":
    main()
