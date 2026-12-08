#!/bin/bash
# 출발별 전문 모델 판정 (12-03 사용자 "같은 신경망을 각자 분야로 학습시켜 와서 하이브리드") -- 공식 match.py 로, 그 출발 판만.
#
#   bash spawn_judge.sh <체크포인트 | gh:<자산> | gh:<태그>/<자산>> <출발: abeam | behind | ahead | headon> [이름]
#     예: bash spawn_judge.sh gh:s68ad_it1110.zip headon
#
# 1. 체크포인트를 단독 제출 형식으로 (my_submit.py, 체크포인트 안 자기 격자) -> hunt/single/<이름>
# 2. 64 상대 공식 대진 (match5/gauntlet_c64.sh, 씨앗 4,000,000 · 상대마다 5 대진) -- 다섯 출발을 다 두지만
# 3. 그 출발 판만 떼어 지금 제출본 (hybH) 의 같은 출발 판과 같은 상대끼리 비교 (승/패/무 · 끝 방식 · 우리 도주)
#    출발 이름 -> match.py starts: abeam = abeam + abeam swapped (나란히 두 좌석), behind = chase (우리가 쫓음), ahead = chase swapped (쫓김), headon = head-on
# 하이브리드는 만들지 않는다 -- 고른 뒤 make_hyb_merge.sh 로.
set -u
SRC=${1:?체크포인트}; SP=${2:?출발}; NM=${3:-}
H=/c/aircombat-ab/hunt; PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
if [[ $SRC == gh:* ]]; then
  spec=${SRC#gh:}; tag=models-1203
  if [[ $spec == */* ]]; then tag=${spec%%/*}; asset=${spec#*/}; else asset=$spec; fi
  mkdir -p $H/legend; gh release download "$tag" -R juyoung020/aircombat-rl-private -p "$asset" -D $H/legend --clobber || exit 1
  SRC=$H/legend/$asset
fi
[ -f "$SRC" ] || { echo "파일 없음: $SRC"; exit 1; }
NM=${NM:-$(basename "$SRC" .zip)}
cd /c/aircombat-rl-private/student
G=$(PYTHONUTF8=1 "$PY" -c "import sys; sys.path.insert(0,'.'); from my_submit_hybrid import ckpt_grid; g=ckpt_grid(r'$(cygpath -m "$SRC")'); print(g[0] if g else '')")
rm -rf $H/single/$NM
AIRCOMBAT_ACTION_GRID="$G" AIRCOMBAT_ACTION_FACTOR=1 PYTHONUTF8=1 "$PY" my_submit.py "$(cygpath -m "$SRC")" C:/aircombat-ab/hunt/single/$NM 2>&1 | tail -2
[ -f $H/single/$NM/policy_net.zip ] || { echo "== 단독 제출 내보내기 실패"; exit 1; }
cd $H/match5
"$PY" - "$NM" "$SP" <<'EOF'
import json, sys, pathlib
p = pathlib.Path("gauntlet_c64_models.json"); d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
d.setdefault(sys.argv[1], f"{sys.argv[1]} 단독 ({sys.argv[2]} 판정)"); p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
EOF
echo "== $(date +%T) $NM ($SP) 64 상대 공식 대진"
GPAR=${GPAR:-12} bash gauntlet_c64.sh C:/aircombat-ab/hunt/single/$NM
PYTHONUTF8=1 "$PY" - "$NM" "$SP" <<'EOF'
import json, re, sys
from pathlib import Path
from collections import Counter
sys.path.insert(0, ".")
from gauntlet_c64_viewer import classify
nm, sp = sys.argv[1:]
want = {"abeam": ("abeam", "abeam swapped"), "behind": ("chase",), "ahead": ("chase swapped",), "headon": ("head-on",)}[sp]
def load(m):
    out = {}
    for f in Path("gauntlet_c64", m).glob("*.txt"):
        t = f.read_text(encoding="utf-8", errors="replace"); mm = re.search(r"wrote (.+\.json)", t)
        if "points (win" in t and mm: out[f.stem] = json.loads(Path(mm.group(1).strip()).read_text(encoding="utf-8"))
    return out
A, B = load(nm), load("hybH")
common = sorted(set(A) & set(B))
def grp(o): return "팀6" if o.startswith("team") else "무리대표51" if o[:1] == "c" and o[1:4].isdigit() else "교수님7"
for lab, D in ((f"{nm} 단독", A), ("지금 제출본 hybH", B)):
    c, how, fled, g = Counter(), Counter(), 0, {}
    for o in common:
        for e in D[o]["engagements"]:
            if e.get("starts") not in want: continue
            r, h = classify(e); c[r] += 1; how[r + h] += 1
            g.setdefault(grp(o), Counter())[r] += 1
            fled += e.get("fled") in ("red", "both")
    n = sum(c.values()) or 1
    print(f"  {lab:24s} {sp} {n} 판  승 {c['W']} 패 {c['L']} 무 {c['D']}  ({100*c['W']/n:.0f}/{100*c['L']/n:.0f}/{100*c['D']/n:.0f} %)  우리 도주 {fled}")
    print("     묶음별: " + "  ".join(f"{k} {v['W']}/{v['L']}/{v['D']}" for k, v in sorted(g.items())))
    print("     끝 방식: " + "  ".join(f"{k} {v}" for k, v in sorted(how.items())))
print(f"  (같은 상대 {len(common)} 개)")
EOF
echo "== $(date +%T) 끝"
