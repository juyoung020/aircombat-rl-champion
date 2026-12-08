"""못 이긴 판만 골라 봇의 사건 기록을 본다: python noeng.py '<params>' 상대 [games] [seed0]"""
import json
import sys

import fast2

if __name__ == "__main__":
    params = json.loads(sys.argv[1])
    for opp in sys.argv[2].split(","):
        res = fast2.evaluate("dv", params, opps=[opp], games=int(sys.argv[3]) if len(sys.argv) > 3 else 10, seed0=int(sys.argv[4]) if len(sys.argv) > 4 else 70000)[opp]
        print(opp)
        for g in res:
            d = g["hb"] - g["ho"]
            if g["out"] == "win" or d > 0.01:
                continue
            ev = " ".join(f"{e[0]:.1f}:{e[1]}{list(e[2:])}" for e in g["ev"])
            print(f"  시드 {g['seed']}{'s' if g['swapped'] else ' '} {str(g['out']):5s} 봇 {g['hb']:.2f} 상대 {g['ho']:.2f} 최근접 {g['rmin']:5.0f} 교차 {g['t_pass'] or 0:5.1f} 봇최저 {g['bmin']:.0f} 상대최저 {g['omin']:.0f} | {ev}")
