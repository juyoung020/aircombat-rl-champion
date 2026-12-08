"""상대 알아보기 자료: 공통 서두 (params 로 준 봇) 를 상대 전부와 T 초까지 돌려 상대의 서두 궤적을 모은다.
    python opening.py '<params json>' [games] [T] [seed0] [out.pkl]"""
import json
import pickle
import sys
import time

import numpy as np

import fast2

if __name__ == "__main__":
    params = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    games = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    T = float(sys.argv[3]) if len(sys.argv) > 3 else 14.0
    seed0 = int(sys.argv[4]) if len(sys.argv) > 4 else 63000
    out = sys.argv[5] if len(sys.argv) > 5 else "opening.pkl"
    t0 = time.time()
    res = fast2.evaluate("v2", params, games=games, seed0=seed0, t_stop=T, trace=True)
    data = {o: [r["tr"] for r in rows] for o, rows in res.items()}
    pickle.dump(data, open(out, "wb"))
    print(f"{out}: 상대 {len(data)} x 판 {2 * games} x {T} 초  [{time.time() - t0:.0f}s]")
