"""GPU 메모리 증가 재현 -- 본학습 (v10pbt) 이 이어받은 뒤 약 11,000 이터마다 OOM 으로 죽던 것 (11-27).

`train_gpu._step_graph_setup` (리그 + Main · 착취자 둘, v2 융합) 위에서 학습 루프 한 이터 (롤아웃 -> 갱신 -> 정규화)
를 돌리며, 본학습에서 자주 일어나는 일을 빠르게 많이 일으킨다:
  - 좌석 재배치 (`_replan`, 착취자 aggro 휴식 <-> 복귀)       `--replan-every`
  - 리그가 상대를 새 텐서로 다시 묶기 (`bind_actors`, 스냅샷 · 착취자 사본 · 되돌리기 뒤)  `--bind-every`
이터마다 `memory_allocated` · `memory_reserved` · 그래프 풀 (private pool) 예약 합을 찍는다.

    cd student
    PYTHONUTF8=1 python C:/aircombat-wt/gpurun.py tools/mem_replan_probe.py --iters 120
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))

ap = argparse.ArgumentParser()
ap.add_argument("--iters", type=int, default=120)
ap.add_argument("--replan-every", type=int, default=3)
ap.add_argument("--bind-every", type=int, default=2)
ap.add_argument("--seats", type=int, default=12)
ap.add_argument("--blk", type=int, default=96)
ap.add_argument("--T", type=int, default=24)
ap.add_argument("--version", type=int, default=2)
ap.add_argument("--print-every", type=int, default=10)
ap.add_argument("--gc", action="store_true", help="이터마다 gc.collect() (고리 쓰레기를 빼고 재기)")
ap.add_argument("--trace", action="store_true", help="할당 기록 -- 끝에 그래프 풀에 살아 남은 블록의 할당 자리")
a = ap.parse_args()

import torch  # noqa: E402

import gpu.train_gpu as T  # noqa: E402

MB = 2 ** 20


def pools():
    """풀별 예약 (MiB): 기본 풀 · 그래프 풀 합 · 그래프 풀 수."""
    d, p, ids = 0, 0, set()
    for s in torch.cuda.memory_snapshot():
        pid = tuple(s.get("segment_pool_id", (0, 0)))
        if pid == (0, 0):
            d += s["total_size"]
        else:
            p += s["total_size"]
            ids.add(pid)
    return d / MB, p / MB, len(ids)


root = Path(tempfile.mkdtemp(prefix="aircombat_mem_"))
if a.trace:
    torch.cuda.memory._record_memory_history(max_entries=200000)
try:
    vec, lg, Ls = T._step_graph_setup("cuda", a.seats, a.blk, a.T, root, a.version)
    for L, nm in zip(Ls[1:], lg.exp_names):
        L.name = nm
    acts = torch.zeros(vec.n, device="cuda", dtype=torch.int64)
    rest = False
    hist = []
    for it in range(1, a.iters + 1):
        if a.replan_every and it % a.replan_every == 0:
            rest = not rest
            lg.set_exp_rest({"aggro"} if rest else set())
            T._replan(lg, vec, Ls[0], Ls[1:])
        if a.bind_every and it % a.bind_every == 0:
            for L in Ls[1:]:
                if L.n > 0:
                    lg.publish_exploiter(L.name, L.model)
            lg.set_main_sd(Ls[0].model)
            lg.bind_actors()
            vec.mark_tainted()
        live = [L for L in Ls if L.n > 0]
        T.collect_multi(vec, live, acts)
        T.train_multi([(L.model, L.aux) for L in live])
        T._norm_graph(live)()
        vec.drain_episodes()                # 학습 루프처럼 판 기록 · 리그 전적을 비운다 (안 비우면 그것이 쌓인다)
        vec.drain_exp_episodes()
        lg.drain()
        vec.take_exp_stats()
        if a.gc:
            import gc
            gc.collect()
        torch.cuda.synchronize()
        al, rs = torch.cuda.memory_allocated() / MB, torch.cuda.memory_reserved() / MB
        dp, pp, npool = pools()
        hist.append((it, al, rs, dp, pp, npool))
        if it % a.print_every == 0 or it <= 3:
            print(f"  it {it:4d}  allocated {al:8.1f}  reserved {rs:8.1f}  (기본 풀 {dp:8.1f} / 그래프 풀 {pp:8.1f}"
                  f" x {npool})  MiB", flush=True)
    if a.trace:
        import collections
        snap = torch.cuda.memory._snapshot()
        cnt = collections.Counter()
        for seg in snap["segments"]:
            pid = tuple(seg.get("segment_pool_id", (0, 0)))
            if pid == (0, 0):
                continue
            for b in seg["blocks"]:
                if b["state"] != "active_allocated":
                    continue
                fr = [f"{Path(f['filename']).name}:{f['line']}:{f['name']}" for f in b.get("frames", [])
                      if "aircombat" in f["filename"] or "gpu" in f["filename"].lower()][:6]
                cnt[(pid, " < ".join(fr))] += b["size"]
        for (pid, fr), sz in sorted(cnt.items(), key=lambda x: -x[1])[:40]:
            print(f"    pool {pid}  {sz / MB:7.1f} MiB  {fr}")
    k = max(1, len(hist) // 4)
    a0 = sum(h[1] for h in hist[k:2 * k]) / k
    a1 = sum(h[1] for h in hist[-k:]) / k
    r0 = sum(h[2] for h in hist[k:2 * k]) / k
    r1 = sum(h[2] for h in hist[-k:]) / k
    n = len(hist) - 1.5 * k
    print(f"증가 (둘째 1/4 평균 -> 마지막 1/4 평균, {n:.0f} 이터): allocated {a1 - a0:+.1f} MiB ({(a1 - a0) / n:+.2f}/이터)  "
          f"reserved {r1 - r0:+.1f} MiB ({(r1 - r0) / n:+.2f}/이터)")
    del vec, lg, Ls
finally:
    shutil.rmtree(root, ignore_errors=True)
