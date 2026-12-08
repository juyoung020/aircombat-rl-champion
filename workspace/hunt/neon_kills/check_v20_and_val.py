import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

def classify_ep(r):
    oc = r.get('outcome', '')
    oh = float(r.get('own_health', 1.0))
    ph = float(r.get('opp_health', 1.0))
    t = float(r.get('t', 0.0))
    lead = oh - ph
    if oc == 'mutual': return 'mutual'
    if oc == 'timeout': return 'timeout_draw'
    if oc == 'kill':
        if ph <= 1e-6: return 'true_kill'
        if t < 119.85: return 'opp_dq'
        if lead > 0.02 + 1e-6: return 'timeout_win'
        return 'small_draw_w'
    if oc == 'died':
        if oh <= 1e-6: return 'loss_kill'
        if t < 119.85: return 'loss_dq_or_flee'
        if lead < -0.02 - 1e-6: return 'timeout_loss'
        return 'small_draw_l'
    return oc

def classify_opp(k):
    if not k: return 'other'
    if k.startswith('self@') or k == 'self': return 'self'
    if k in ('bt2', 'bt3', 'bt4'): return k
    if k.startswith('exp/') or k.startswith('expsnap_'): return 'exp'
    if k.startswith('rival_') or k.startswith('rivals'): return 'rival'
    if k == 'ace': return 'ace'
    return 'other'

p = Path('C:/aircombat-ab/hunt/s68/s68/episodes_0.jsonl')
phases = [
    ('P1_v105_pre_kf (it24970-25700)', 96_550_000_000, 99_310_000_000),
    ('P2_v105_kf_lowH (it25701-25792)', 99_310_000_000, 99_660_000_000),
    ('P3_v105_ent1.8 (it25793-25936)', 99_660_000_000, 100_130_000_000),
    ('P4_v20_clean (it25937-now)', 100_130_000_000, 10**15),
]
stats = {name: Counter() for name, _, _ in phases}
by_opp_p4 = defaultdict(Counter)
rew_p4 = defaultdict(list)
hp_p4 = defaultdict(list)
wez_p4 = defaultdict(list)
with p.open('r', encoding='utf-8') as fh:
    for line in fh:
        try:
            r = json.loads(line)
        except Exception:
            continue
        st = int(r.get('step', 0))
        if st < 96_550_000_000: continue
        cat = classify_ep(r)
        for name, lo, hi in phases:
            if lo <= st < hi:
                stats[name][cat] += 1
                if name.startswith('P4'):
                    og = classify_opp(r.get('opp_key', r.get('opponent', '')))
                    by_opp_p4[og][cat] += 1
                    rew_p4[cat].append(float(r.get('reward', 0.0)))
                    hp_p4[cat].append((float(r.get('own_health', 1.0)), float(r.get('opp_health', 1.0))))
                    wez_p4[cat].append((float(r.get('wez_time', 0.0)), float(r.get('longest_track', 0.0))))
                break

print('=== EPISODES BY PHASE (including reward_v20 P4) ===')
for name, _, _ in phases:
    cnt = stats[name]
    n = sum(cnt.values())
    if not n: continue
    tk = cnt['true_kill'] + cnt['opp_dq']
    tw = cnt['timeout_win']
    dr = cnt['small_draw_w'] + cnt['small_draw_l'] + cnt['timeout_draw'] + cnt['mutual']
    ls = cnt['loss_kill'] + cnt['loss_dq_or_flee'] + cnt['timeout_loss']
    kl = cnt['loss_kill']
    tl = cnt['timeout_loss']
    print(f'  {name:34s} N={n:5d} | Kill+DQ {100*tk/n:5.1f}% | TO_Win {100*tw/n:5.1f}% (TO/Win={100*tw/max(1,tk+tw):4.1f}%) | Draw {100*dr/n:5.1f}% | Loss {100*ls/n:5.1f}% (KillL {100*kl/n:4.1f}%, TOL {100*tl/n:4.1f}%)')

print()
print('--- P4 (reward_v20) by opponent group ---')
for og, cnt in sorted(by_opp_p4.items(), key=lambda kv: -sum(kv[1].values())):
    n = sum(cnt.values())
    tk = cnt['true_kill'] + cnt['opp_dq']
    tw = cnt['timeout_win']
    dr = cnt['small_draw_w'] + cnt['small_draw_l'] + cnt['timeout_draw'] + cnt['mutual']
    ls = cnt['loss_kill'] + cnt['loss_dq_or_flee'] + cnt['timeout_loss']
    print(f'  {og:8s} N={n:5d} | Kill+DQ {100*tk/n:5.1f}% | TO_Win {100*tw/n:5.1f}% | Draw {100*dr/n:5.1f}% | Loss {100*ls/n:5.1f}%')

print()
print('--- P4 (reward_v20) reward & HP ---')
for c in ('true_kill', 'timeout_win', 'timeout_draw', 'timeout_loss', 'loss_kill'):
    if not rew_p4[c]: continue
    a = np.array(rew_p4[c]); h = np.array(hp_p4[c]); w = np.array(wez_p4[c])
    print(f'  {c:13s} N={len(a):4d} | rew mean={a.mean():+.3f} med={np.median(a):+.3f} | own={h[:,0].mean():.2f} opp={h[:,1].mean():.2f} | wez_t={w[:,0].mean():.1f}s max_trk={w[:,1].mean():.2f}s')

print()
print('=== VAL_GAMES SNAPSHOT COMPARISON ===')
vdir = Path('C:/aircombat-ab/hunt/s68/val_games')
for it in (25710, 25800, 25900, 26000, 26110):
    gf = vdir / f's68_it{it}.games.json'
    sf = vdir / f's68_it{it}.starts.json'
    if not gf.exists(): continue
    gd = json.loads(gf.read_text(encoding='utf-8'))
    gmap = next(iter(gd.values()))
    sd = json.loads(sf.read_text(encoding='utf-8')) if sf.exists() else {}
    smap = next(iter(sd.values())) if sd else {}
    tot = Counter()
    team6 = Counter()
    by_st = defaultdict(Counter)
    for opp, res in gmap.items():
        st_s = smap.get(opp, '')
        for i, ch in enumerate(res):
            tot[ch] += 1
            if opp.startswith('team'):
                team6[ch] += 1
            if i < len(st_s):
                by_st[st_s[i]][ch] += 1
    nt = sum(tot.values()); n6 = max(1, sum(team6.values()))
    tw_, tl_, td_ = tot['W'], tot['L'], tot['D']
    w6, l6, d6 = team6['W'], team6['L'], team6['D']
    print(f'  it{it}: ALL(N={nt}) W={100*tw_/nt:4.1f}% L={100*tl_/nt:4.1f}% D={100*td_/nt:4.1f}% | team6(N={n6}) W={100*w6/n6:4.1f}% L={100*l6/n6:4.1f}% D={100*d6/n6:4.1f}%')
    if it in (25900, 26110):
        for sc, cnt in sorted(by_st.items()):
            ns = sum(cnt.values())
            sw, sl, sd2 = cnt['W'], cnt['L'], cnt['D']
            print(f'      start={sc}: N={ns:4d} W={100*sw/ns:4.1f}% L={100*sl/ns:4.1f}% D={100*sd2/ns:4.1f}%')
