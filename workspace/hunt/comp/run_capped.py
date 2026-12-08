"""학습 실행기 (어느 PC 에서나) -- GPU 메모리 상한을 걸고 student/gpu/train_gpu.py 를 그대로 돌린다.

    python hunt/comp/run_capped.py [--team auto|M15|...] -- <train_gpu.py 인자들>

- 저장소 뿌리는 이 파일 위치에서 찾는다 (hunt/comp/ 의 두 단계 위).  다른 곳이면 `AIRCOMBAT_REPO`.
- 상한: `AIRCOMBAT_MEM_GB` 가 있으면 그 값, `--team` 이 표에 있으면 그 값, `auto` (기본) 면 GPU 전체 - 1 GB.
  상한이 GPU 보다 크면 GPU 전체로 줄인다 (12 GB 카드에서 M15 14.5 GB 를 줘도 죽지 않게).
- 원본 (윈도 이 PC 전용) 은 C:/aircombat-ab/comp/run_capped.py -- 하는 일은 같다.
"""
import os
import runpy
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
MEM_GB = {"A": 3.8, "B": 3.8, "C": 3.8, "H": 5.5, "M": 13.0, "M2": 7.5, "S": 13.0, "M15": 14.5}
a = sys.argv[1:]
team = a[a.index("--team") + 1].upper() if "--team" in a else "AUTO"
rest = a[a.index("--") + 1:] if "--" in a else a
repo = Path(os.environ.get("AIRCOMBAT_REPO", Path(__file__).resolve().parents[2]))
student = repo / "student"

import torch  # noqa: E402

tot = torch.cuda.get_device_properties(0).total_memory / 2**30
cap = float(os.environ["AIRCOMBAT_MEM_GB"]) if os.environ.get("AIRCOMBAT_MEM_GB") else MEM_GB.get(team, tot - 1.0)
cap = min(cap, tot)
torch.cuda.set_per_process_memory_fraction(cap / tot, 0)
print(f"    팀 {team} GPU 상한 {cap:.1f} GB / {tot:.1f} GB  (저장소 {repo})", flush=True)
os.chdir(student)
sys.path[:0] = [str(student), str(student / "gpu")]
sys.argv = [str(student / "gpu" / "train_gpu.py")] + rest
runpy.run_path(sys.argv[0], run_name="__main__")
