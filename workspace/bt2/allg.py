"""모든 판을 한 줄씩: python allg.py '<params>' 상대 [games] [seed0]"""
import json
import sys

import fast2

if __name__ == "__main__":
    params = json.loads(sys.argv[1])
    opp = sys.argv[2]
    res = fast2.evaluate(__import__("os").environ.get("BOT", "dv"), params, opps=[opp], games=int(sys.argv[3]) if len(sys.argv) > 3 else 10, seed0=int(sys.argv[4]) if len(sys.argv) > 4 else 70000)[opp]
    for g in res:
        ev = " ".join(f"{e[0]:.1f}:{e[1]}{list(e[2:])}" for e in g["ev"])
        print(f"  시드 {g['seed']}{'s' if g['swapped'] else ' '} {str(g['out']):5s} 봇 {g['hb']:.2f} 상대 {g['ho']:.2f} 끝 {g['t']:5.1f} 최근접 {g['rmin']:5.0f} 교차 {g['t_pass'] or 0:5.1f} 봇최저 {g['bmin']:.0f} 상대최저 {g['omin']:.0f} | {ev}")
