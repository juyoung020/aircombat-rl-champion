"""롤아웃 그래프 풀 재현 -- 11-26 본학습이 좌석 재배치 뒤 녹화 시작에서 `use_count > 0` 내부 단언으로 죽던 것.

torch `CUDACachingAllocator` 의 private pool 은 쓰는 그래프 (와 `MemPool`) 수 `use_count` 를 센다.  그래프가 다
사라져 0 이 되면 "풀어도 되는 풀" 이 될 뿐 바로 지워지지 않는다 -- `empty_cache` (또는 상한에 걸린 할당의 캐시
비우기) 가 그 풀의 블록을 **전부** 돌려줄 때만 지워진다.  풀 안에 살아 있는 텐서가 하나라도 있으면 (그래프 안에서
만들어져 파이썬이 쥔 것) 풀은 `use_count == 0` 으로 남고, 같은 풀 id 로 녹화를 시작하면 `create_or_incref_pool`
의 `TORCH_INTERNAL_ASSERT(it->second->use_count > 0)` 이 터진다.

    cd student
    PYTHONUTF8=1 python tools/graph_pool_repro.py            # 지금 코드 (`train_gpu._shared_pool`) -- 통과해야 한다
    PYTHONUTF8=1 python tools/graph_pool_repro.py --handle   # 옛 코드 (`graph_pool_handle`) -- 단언으로 죽어야 한다

통과 = 재배치 흉내 (그래프 전부 지움 + empty_cache + 같은 풀로 새 녹화) 를 `--rounds` 번 하고 값이 eager 와 같다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_cap  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--handle", action="store_true", help="옛 코드: 풀을 graph_pool_handle() 로만 든다")
ap.add_argument("--rounds", type=int, default=50)
a = ap.parse_args()
gpu_cap.cap(0.5, 2.0)

import torch  # noqa: E402

import gpu.train_gpu as T  # noqa: E402

if a.handle:
    _h: list = []

    def _old_pool():
        if not _h:
            _h.append(torch.cuda.graph_pool_handle())
        return _h[0]
    T._shared_pool = _old_pool

x = torch.randn(4096, device="cuda")
y = torch.empty_like(x)
keep: list = []          # 그래프 안에서 만들어져 살아남는 텐서 (본학습: 녹화 중 처음 만든 캐시 · 지연 할당 버퍼)


def fn():
    t = x * 2.0 + 1.0                 # 풀에서 잡는 임시 텐서
    y.copy_(t.sin())
    if torch.cuda.is_current_stream_capturing() and not keep:
        keep.append(torch.zeros(1024, device="cuda"))   # 녹화 중 처음 만든 버퍼 -- 풀에 남는다


ref = (x * 2.0 + 1.0).sin()
for r in range(a.rounds):
    calls = [T._GraphCall(fn, lambda: (x.data_ptr(), y.data_ptr())) for _ in range(3)]  # 스텝 · 끝 · 정규화
    for c in calls:
        c()          # 첫 호출: eager + 녹화
        c()          # 재생
    torch.cuda.synchronize()
    assert torch.equal(y, ref), f"회차 {r}: 값이 eager 와 다르다"
    del calls, c     # 재배치: 옛 그래프 전부 지움 (`_replan` 의 d.clear())
    T._renew_roll_pool()   # `_replan` 과 같이 (옛 코드 흉내에선 아무 일 안 함)
    torch.cuda.empty_cache()
    if r % 10 == 0:
        print(f"  회차 {r}: 재녹화 · 재생 · 값 같음 (예약 {torch.cuda.memory_reserved() / 2**20:.0f} MiB)", flush=True)
print(f"통과 -- 재배치 흉내 {a.rounds} 번 ({'graph_pool_handle' if a.handle else '지금 _shared_pool'})")
