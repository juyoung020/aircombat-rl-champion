"""정면 전문 모델이 지는 상대 찾기 (12-03 사용자 "헤드온 모델 토너먼트 돌려서 걔가 지는 모델 찾아서 깃허브로").

    python headon_hunt.py <정면 모델 zip> [--pool top300|all] [--games 32] [--chunk 60] [--out 이름]

GPU 검증 커널 (`gpu.val_kernel.Gauntlet`, 학습 GPU 시뮬 · 결정론) 로 정면 출발만 (대회 정면 배치, 공식 출발값 50 % · 좌석 반반) 상대마다
`games` 판.  상대 = 스위스 모델 목록 (`hunt/swiss_1202/cat_*.jsonl`, 상태 파일 `sd/<id>.pt`) 의 상위 300 (기본) 또는 전부 +
팀6 · 고정 착취자 · ext_team.  관측 판이 맞지 않는 상대 (판 10 등) 는 뺀다.
결과: hunt/hybrid/headon_hunt_<이름>.tsv (상대 · 승 · 패 · 무 · 원본 zip), 화면에 진 상대 순위.
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

S = Path("C:/aircombat-rl-private/student")
sys.path[:0] = [str(S), str(S / "gpu")]
H = Path("C:/aircombat-ab/hunt")
import re as _re
#: 실험용 (스위스와 같은 거르기 -- 시험 · 진단 · 가중치 수술 · 중단 실행 · 초기화)
EXCL = _re.compile(r"^(hunt/)?(_smoke|dn_test|zw_test|v13test|cpu_val|chase_diag|obs9|eh|surgery)/|^hunt/v10/_aborted|_init_|/init$|_init$")


def env():
    """학습 규칙 (s68 train.sh) + 그 모델 격자 + 정면만."""
    import re
    import subprocess
    for line in (H / "s68" / "train.sh").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^export (AIRCOMBAT_[A-Z0-9_]+)=(.*?)(\s+#.*)?$", line)
        if m and not re.search(r"RIVAL_|MATCH5_|REST_|EXP_|CONT_FIT|ACTION_GRID", m.group(1)):
            v = m.group(2).strip().strip("'\"")
            os.environ[m.group(1)] = v
    SP = os.environ.get("SPAWN", "headon")
    os.environ.update(**{"abeam": dict(AIRCOMBAT_MATCH5_P="0"), "behind": dict(AIRCOMBAT_MATCH5_P="1", AIRCOMBAT_MATCH5_HEADON_P="0", AIRCOMBAT_MATCH5_SIDE_P="0"), "ahead": dict(AIRCOMBAT_MATCH5_P="1", AIRCOMBAT_MATCH5_HEADON_P="0", AIRCOMBAT_MATCH5_SIDE_P="1"), "headon": dict(AIRCOMBAT_MATCH5_P="1", AIRCOMBAT_MATCH5_HEADON_P="1", AIRCOMBAT_MATCH5_SIDE_P="0.5")}[SP])
    os.environ.update(AIRCOMBAT_MATCH5_EXACT_P="0.5",
                      AIRCOMBAT_TAIL_START_P="0", AIRCOMBAT_RAND_START_P="0", AIRCOMBAT_START_POS_M="0", AIRCOMBAT_SPAWN_SPEED_P="0",
                      AIRCOMBAT_REWARD_FILE=str(H / "reward_v105" / "reward.yaml"), AIRCOMBAT_REWARD_PLUGIN=str(H / "reward_v105" / "plugin_v10.py"))
    os.environ.setdefault("VAL_MEM_CAP_MB", "1500")   # 학습 (14.5 GB 상한) 과 같이 돌 때 GPU 를 넘치지 않게 (12-03 두 번 학습이 같이 죽었다)


def grid_of(ck: str):
    """체크포인트 안 행동 격자 표 -> (AIRCOMBAT_ACTION_GRID, ACTION_FACTOR) -- `my_submit_hybrid.ckpt_grid` 와 같은 식, 시뮬 모듈을 안 불러온다."""
    import io
    import zipfile
    import torch
    with zipfile.ZipFile(ck) as z:
        sd = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=False)
    t = next((v for k, v in sd.items() if k.endswith("act_table")), None)
    if t is None:
        return None
    t = t.float().numpy()
    fmt = lambda x: f"{round(float(x), 4):g}"   # noqa: E731
    h = sorted({round(float(x) * 30.0, 4) for x in t[:, 0]}); v = sorted({round(float(x) * 20.0, 4) for x in t[:, 1]})
    return "h=" + ",".join(map(fmt, h)) + ";v=" + ",".join(map(fmt, v)), ("1" if "act_factor" in sd else "0")


def worker(jf: str, of: str) -> None:
    """묶음 하나 (부모가 env 를 이미 맞춘 상태로 이 프로세스를 띄운다)."""
    r = json.loads(Path(jf).read_text(encoding="utf-8"))
    from gpu import val_kernel as VK
    gnt = VK.Gauntlet([r["me"]], [tuple(o) for o in r["opps"]], r["games"], "cuda")
    out = gnt.run([r["me"]], 12345)
    Path(of).write_text(json.dumps({k: list(v) for k, v in out[r["me"]].items()}, ensure_ascii=False), encoding="utf-8")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        return worker(sys.argv[2], sys.argv[3])
    ap = argparse.ArgumentParser()
    ap.add_argument("me")
    ap.add_argument("--pool", default="top300")
    ap.add_argument("--games", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=60)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    g = grid_of(a.me)                 # 시뮬 모듈 (격자를 불러올 때 읽는다) 보다 먼저 -- my_submit_hybrid 를 불러오면 격자 없이 초기화된다
    env()
    if g:
        os.environ["AIRCOMBAT_ACTION_GRID"], os.environ["AIRCOMBAT_ACTION_FACTOR"] = g
    import league as LG
    cat = [json.loads(l) for f in sorted(glob.glob(str(H / "swiss_1202" / "cat_*.jsonl"))) for l in open(f, encoding="utf-8")]
    cat = {c["id"]: c for c in cat if "err" not in c}
    ids = json.load(open(H / "swiss_1202" / "top300_ids.json", encoding="utf-8")) if a.pool == "top300" else sorted(cat)
    opps, src = [], {}
    for i in ids:
        c = cat.get(i)
        if not c or LG.rival_accepts(int(c["v"]), 11) is not None or not (H / "swiss_1202" / "sd" / f"{i}.pt").exists():
            continue                          # 관측 판이 안 맞거나 상태 파일이 없는 (12-02 하위 50 % · 실험용으로 뺀) 모델
        if EXCL.search(c["name"]):
            continue
        nm = f"c{i}_" + c["name"].replace("hunt/", "").replace("/", "_")[-60:]
        opps.append((nm, str(H / "swiss_1202" / "sd" / f"{i}.pt").replace("\\", "/"))); src[nm] = c["src"]
    for z in sorted(glob.glob("C:/aircombat-ab/comp/results/round3.zips/*.zip")):
        nm = Path(z).stem; opps.append((nm, z.replace("\\", "/"))); src[nm] = z
    for z in sorted(glob.glob(str(H / "x512" / "rivals" / "*.zip"))):
        nm = "고정_" + Path(z).stem; opps.append((nm, z.replace("\\", "/"))); src[nm] = z
    opps.append(("ext_team", "team:" + str(H / "ext_models" / "ext_team").replace("\\", "/"))); src["ext_team"] = str(H / "ext_models" / "ext_team")
    me = a.me.replace("\\", "/")
    print(f"정면만 · 상대 {len(opps)} · 상대마다 {a.games} 판 · 묶음 {a.chunk} (묶음마다 따로 프로세스 -- CUDA 오류가 다음 묶음에 안 번지게)", flush=True)
    res, bad = {}, []
    t0 = time.time()
    work = Path(os.environ.get("TEMP", ".")) / f"headon_hunt_{os.getpid()}"
    work.mkdir(exist_ok=True)

    def run(part, depth=0):
        """묶음 하나를 따로 프로세스로.  실패하면 반으로 나눠 다시, 하나짜리도 실패하면 그 상대는 뺀다."""
        jf, of = work / f"req_{len(res)}_{depth}.json", work / f"out_{len(res)}_{depth}.json"
        jf.write_text(json.dumps(dict(me=me, opps=part, games=a.games), ensure_ascii=False), encoding="utf-8")
        of.unlink(missing_ok=True)
        r = subprocess.run([sys.executable, __file__, "--worker", str(jf), str(of)], capture_output=True, text=True, encoding="utf-8")
        if r.returncode == 0 and of.exists():
            res.update(json.loads(of.read_text(encoding="utf-8")))
            return
        if len(part) == 1:
            bad.append(part[0][0]); print(f"    뺌 (오류): {part[0][0]}", flush=True)
            return
        h = len(part) // 2
        run(part[:h], depth + 1); run(part[h:], depth + 1)

    import subprocess
    for k in range(0, len(opps), a.chunk):
        run(opps[k:k + a.chunk])
        print(f"  {min(k + a.chunk, len(opps))}/{len(opps)}  {time.time() - t0:.0f} 초  (뺀 상대 {len(bad)})", flush=True)
    name = a.out or Path(a.me).stem
    f = H / "hybrid" / f"spawn_hunt_{os.environ.get('SPAWN','headon')}_{name}.tsv"
    rows = sorted(((w, d, l, o) for o, (w, d, l) in res.items()), key=lambda r: (-(r[2] - r[0]), -r[2]))
    with open(f, "w", encoding="utf-8") as fh:
        fh.write("# 상대\t승\t패\t무\t판\t원본\n")
        for w, d, l, o in rows:
            fh.write(f"{o}\t{w}\t{l}\t{d}\t{w + l + d}\t{src.get(o, '')}\n")
    W = sum(r[0] for r in rows); D = sum(r[1] for r in rows); L = sum(r[2] for r in rows); n = W + D + L
    print(f"전체 {n} 판: 승 {100 * W / n:.1f} % 패 {100 * L / n:.1f} % 무 {100 * D / n:.1f} %   -> {f}")
    print("진 판이 많은 상대 (패 - 승 순):")
    for w, d, l, o in rows[:30]:
        print(f"  {o:<64s} 승 {w:2d} 패 {l:2d} 무 {d:2d}")


if __name__ == "__main__":
    main()
