"""s68 실행을 관측 판 11 -> 13 으로 (12-02 사용자 "출발 번호 상태").  학습 루프를 멈춘 뒤에 돈다.

    python switch_v13.py <실행 폴더> <백업 폴더>

- last.zip · exp_*.zip -> `tools_v11/to_v13.convert` (정책 클래스 V13Policy, 입력 129, 옵티마이저 모멘트 이어 감)
- league/*.pt 중 우리 계보 (self@ · exp · expsnap -- 라이벌이 아닌 것) 에서 입력 폭 122 텐서를 129 로 (108 뒤 7 칸, 가중치 0)
  -- 같은 몸통 묶음 (`StackedActor`) 에 Main 과 같이 쌓이므로.  라이벌 (rival_*) 은 판 11 그대로 (앞 108 칸 prefix)
- run.json obs_version 13
원본은 백업 폴더로 옮긴다 (되돌리기 = 백업을 그대로 되돌려 놓기).
"""
import json
import shutil
import sys
from pathlib import Path

sys.path[:0] = ["C:/aircombat-rl-private/student/tools_v11", "C:/aircombat-rl-private/student/gpu",
                "C:/aircombat-rl-private/student"]
import torch  # noqa: E402
import to_v13 as T  # noqa: E402

run, bak = Path(sys.argv[1]), Path(sys.argv[2])
(bak / "league").mkdir(parents=True, exist_ok=True)

for f in [run / "last.zip"] + sorted(run.glob("exp_*.zip")):
    shutil.copy2(f, bak / f.name)
    T.convert(str(bak / f.name), str(f))

n = skip = 0
for f in sorted((run / "league").glob("*.pt")):
    tag = f.stem.split("_", 1)[1] if "_" in f.stem else f.stem
    if tag.startswith("rival"):
        continue
    sd = torch.load(str(f), map_location="cpu", weights_only=False)
    if not isinstance(sd, dict):
        skip += 1
        continue
    hit = any(hasattr(v, "shape") and ((v.dim() == 1 and v.shape[0] == T.W11) or (v.dim() == 2 and v.shape[1] == T.W11))
              for v in sd.values())
    if not hit:
        skip += 1
        continue
    shutil.copy2(f, bak / "league" / f.name)
    torch.save({k: T.widen(k, v) if hasattr(v, "shape") else v for k, v in sd.items()}, str(f))
    n += 1
print(f"league: 넓힘 {n}, 건너뜀 {skip}")

rj = run / "run.json"
shutil.copy2(rj, bak / "run.json")
meta = json.loads(rj.read_text(encoding="utf-8"))
print("run.json obs_version", meta.get("obs_version"), "-> 13")
meta["obs_version"] = 13
rj.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
