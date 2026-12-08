"""GPU 시험 도구의 VRAM 상한 -- 본학습과 GPU 를 같이 쓴다 (11-26 본학습이 시험 프로세스 때문에 GPU 여유 0 으로 죽었다).

시작할 때 부른다: 여유가 `need_gb` 이상 될 때까지 기다리고, 이 프로세스의 할당 상한을 `cap_gb` 로 건다.
"""
from __future__ import annotations

import subprocess
import time

CAP_GB = 1.5
NEED_GB = 2.0


def _free_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


def cap(cap_gb: float = CAP_GB, need_gb: float = NEED_GB) -> None:
    while _free_mib() < need_gb * 1024:
        print(f"  [gpu_cap] GPU 여유 {_free_mib():,} MiB < {need_gb} GB -- 기다린다", flush=True)
        time.sleep(30)
    import torch
    tot = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gb * 2**30 / tot))
    print(f"  [gpu_cap] 이 프로세스 VRAM 상한 {cap_gb} GB (여유 {_free_mib():,} MiB)", flush=True)
