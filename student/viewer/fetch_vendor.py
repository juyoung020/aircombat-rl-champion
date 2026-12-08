"""three.js 를 한 번 내려받아 `static/vendor/` 에 둔다.

    python student/viewer/fetch_vendor.py

재생 탭은 three.js 가 있어야 돈다.  받아 두면 오프라인에서도 열리고, 없으면
페이지가 CDN 으로 한 번 더 시도한다.  둘 다 안 되면 재생 탭만 비활성이고
곡선과 전적 표는 그대로 동작한다.

three.js 는 MIT 다 -- 라이선스 전문도 같이 받아 둔다.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

VERSION = "0.160.0"
BASE = f"https://cdn.jsdelivr.net/npm/three@{VERSION}"
FILES = {
    "three.module.min.js": f"{BASE}/build/three.module.min.js",
    "LICENSE-three.txt": f"{BASE}/LICENSE",
}
OUT = Path(__file__).resolve().parent / "static" / "vendor"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        dst = OUT / name
        print(f"  {url}")
        with urllib.request.urlopen(url, timeout=30) as r:
            dst.write_bytes(r.read())
        print(f"  -> {dst}  ({dst.stat().st_size / 1024:.0f} KB)")
    print(f"\nthree.js {VERSION} 준비됨")


if __name__ == "__main__":
    main()
