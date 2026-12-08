import json, math, os
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

S68 = Path('C:/aircombat-ab/hunt/s68')
EP_FILE = S68 / 's68/episodes_0.jsonl'
REP_DIR = S68 / 's68/replays'
VAL_DIR = S68 / 'val_games'
OUT = Path('C:/aircombat-ab/hunt/neon_kills')

# 1. episodes_0.jsonl by era (including P4_v20 it>=25940 and P5_v20_ent25 it>=26104)
eras = defaultdict(list)
for line in EP_FILE.read_text(encoding='utf-8').splitlines():
    if not line.strip():
        continue
    try:
        r = json.loads(line)
    except Exception:
        continue
    it = r.get('it', r.get('iter', 0))
    st = r.get('steps', 0)
    if it == 0 and st > 0:
        # approximate it from steps: it 25856 = 99868403712, step/it = 3801600
        it = 25856 + int(round((st - 99868403712) / 3801600.0))
    r['_it'] = it
    if it < 25701:
        eras['P1_v105_preKF (<25701)'].append(r)
    elif it < 25793:
        eras['P2_v105_KF_H114 (25701-25792)'].append(r)
    elif it < 25940:
        eras['P3_v105_KF_H18 (25793-25939)'].append(r)
    elif it < 26104:
        eras['P4_v20_H18 (25940-26103)'].append(r)
    else:
        eras['P5_v20_H25 (26104+)'].append(r)

def classify_ep(r):
    oc = str(r.get('outcome', '')).lower()
    t = float(r.get('t', r.get('dur', 0)))
    oh = float(r.get('own_health', r.get('own_hp', 1.0)))
    eh = float(r.get('opp_health', r.get('opp_hp', 1.0)))
    if oc == 'kill':
        if eh <= 1e-6:
            return 'true_kill'
        elif t < 119.5:
            return 'opp_dq'
        else:
            return 'small_draw' if (oh - eh) <= 0.02 + 1e-6 else 'timeout_win'
    elif oc == 'died':
        if oh <= 1e-6:
            return 'loss_kill'
        elif t < 119.5:
            return 'loss_dq_flee'
        else:
            return 'small_draw' if (eh - oh) <= 0.02 + 1e-6 else 'timeout_loss'
    elif oc in ('timeout', 'draw', 'mutual'):
        return 'draw_timeout'
    return oc

print('=== 1. EPISODES_0.JSONL BY ERA ===')
for name in sorted(eras.keys()):
    rows = eras[name]
    c = Counter(classify_ep(r) for r in rows)
    n = len(rows)
    if n == 0:
        continue
    kill = c['true_kill'] + c['opp_dq']
    tw = c['timeout_win']
    dr = c['draw_timeout'] + c['small_draw']
    lo = c['loss_kill'] + c['loss_dq_flee'] + c['timeout_loss']
    # Also split by opponent family
    by_opp = defaultdict(Counter)
    for r in rows:
        ok = str(r.get('opp_key', r.get('opp', '')))
        fam = 'bt' if ok.startswith('bt') else ('exp' if 'exp' in ok else ('self' if 'self' in ok or 's68' in ok or 'active' in ok or 'main' in ok.lower() else 'other'))
        by_opp[fam][classify_ep(r)] += 1
    print('%s N=%d | Kill=%.1f%% (true=%.1f%% dq=%.1f%%) | TO_Win=%.1f%% | Draw=%.1f%% | Loss=%.1f%% (tkill=%.1f%% tlo=%.1f%%)' % (
        name, n, 100*kill/n, 100*c['true_kill']/n, 100*c['opp_dq']/n, 100*tw/n, 100*dr/n, 100*lo/n, 100*c['loss_kill']/n, 100*c['timeout_loss']/n))
    for fam in ('self', 'exp', 'bt', 'other'):
        fc = by_opp[fam]
        fn = sum(fc.values())
        if fn < 20:
            continue
        fk = fc['true_kill'] + fc['opp_dq']
        ftw = fc['timeout_win']
        fdr = fc['draw_timeout'] + fc['small_draw']
        print('    %-5s N=%4d | Kill=%5.1f%% | TO_Win=%5.1f%% | Draw=%5.1f%% | Kill/(Kill+TOW)=%5.1f%%' % (
            fam, fn, 100*fk/fn, 100*ftw/fn, 100*fdr/fn, 100*fk/max(1, fk+ftw)))

# 2. Val games progression (s68_it25710 .. s68_it26200)
print()
print('=== 2. VAL_GAMES PROGRESSION (6 COMP TEAMS + BT3/BT4) ===')
TEAMS = ['teamA_aggro', 'teamA_turtle', 'teamB_hitrun', 'teamB_turnfight', 'teamC_energy', 'teamC_headon']
snaps = sorted(VAL_DIR.glob('s68_it*.games.json'))[-8:]
for gp in snaps:
    tag = gp.name.replace('.games.json', '')
    sp = VAL_DIR / (tag + '.starts.json')
    if not sp.exists():
        continue
    games = json.loads(gp.read_text(encoding='utf-8'))
    starts = json.loads(sp.read_text(encoding='utf-8'))
    # overall 6 teams
    tot = Counter()
    by_s = defaultdict(Counter)
    per_t = {}
    for tname in TEAMS:
        arr = games.get(tname, [])
        tc = Counter(arr)
        per_t[tname] = (tc['W'], tc['L'], tc['D'])
        tot.update(tc)
        for g, sk in zip(arr, starts):
            by_s[sk][g] += 1
    bt3 = Counter(games.get('bt3', []))
    bt4 = Counter(games.get('bt4', []))
    bt_c = Counter()
    bt_d = Counter()
    for bname in ('bt3', 'bt4'):
        for g, sk in zip(games.get(bname, []), starts):
            if sk == 'c': bt_c[g] += 1
            if sk == 'd': bt_d[g] += 1
    print('%s | 6teams(600): %3dW/%3dL/%3dD (W=%.1f%% D=%.1f%%) | bt3:%dW/%dL/%dD bt4:%dW/%dL/%dD | bt_c:%dW/%dD bt_d:%dW/%dD' % (
        tag, tot['W'], tot['L'], tot['D'], 100*tot['W']/max(1,sum(tot.values())), 100*tot['D']/max(1,sum(tot.values())),
        bt3['W'], bt3['L'], bt3['D'], bt4['W'], bt4['L'], bt4['D'], bt_c['W'], bt_c['D'], bt_d['W'], bt_d['D']))
    parts = []
    for sk in ('a', 'b', 'c', 'd', 'h', 'r'):
        sc = by_s[sk]
        sn = sum(sc.values())
        if sn:
            parts.append('%s:%dW/%dL/%dD' % (sk, sc['W'], sc['L'], sc['D']))
    print('    6teams by start: ' + ' | '.join(parts))
    print('    per team: ' + ' | '.join('%s:%d/%d/%d' % (k.split('_')[1][:4], *per_t[k]) for k in TEAMS))

# 3. Replays from reward_v20 era (steps >= 100187738112 ~ it 25940)
print()
print('=== 3. REPLAYS IN REWARD_V20 ERA (it>=25940) ===')
import sys
sys.path.insert(0, 'C:/aircombat-rl-private/student')
sys.path.insert(0, 'C:/aircombat-rl-private/student/viewer')
from server import _start_kind

V20_STEP = 99868403712 + (25940 - 25856) * 3801600
v20_reps = []
v105_reps = []
for p in sorted(REP_DIR.glob('ep_*.json')):
    if '_kill_pin' in p.name:
        continue
    try:
        d = json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        continue
    m = d.get('meta', {})
    st = int(m.get('steps', 0))
    if st < 99310000000:
        continue
    fr = d.get('frames', [])
    if len(fr) < 5:
        continue
    cols = d.get('cols', [])
    ci = {c: i for i, c in enumerate(cols)}
    sk = _start_kind(fr, cols)
    oc = classify_ep(m)
    rec = dict(file=p.name, steps=st, sk=sk, oc=oc, meta=m, cols=ci, fr=fr)
    if st >= V20_STEP:
        v20_reps.append(rec)
    else:
        v105_reps.append(rec)

for label, recs in [('v105_KF (99.31B..v20)', v105_reps), ('v20 (it>=25940)', v20_reps)]:
    print('%s: N=%d' % (label, len(recs)))
    c = Counter(r['oc'] for r in recs)
    print('  outcomes:', dict(c))
    by_sk = defaultdict(Counter)
    for r in recs:
        by_sk[r['sk']][r['oc']] += 1
    for sk in ('abeam', 'abeam_sw', 'chase', 'chase_sw', 'headon', 'board', 'other'):
        sc = by_sk[sk]
        sn = sum(sc.values())
        if sn == 0:
            continue
        k = sc['true_kill'] + sc['opp_dq']
        tw = sc['timeout_win']
        dr = sc['draw_timeout'] + sc['small_draw']
        lo = sn - k - tw - dr
        print('  %-9s N=%3d | Kill=%5.1f%% | TO_Win=%5.1f%% | Draw=%5.1f%% | Loss=%5.1f%%' % (sk, sn, 100*k/sn, 100*tw/sn, 100*dr/sn, 100*lo/sn))

# 4. Post-lead behavior in v20 timeout_win vs true_kill
print()
print('=== 4. POST-LEAD BEHAVIOR IN V20 REPLAYS ===')
def norm180(a):
    return (a + 180.0) % 360.0 - 180.0

for label, recs in [('v105_KF', v105_reps), ('v20', v20_reps)]:
    for target in ('timeout_win', 'true_kill'):
        sub = [r for r in recs if r['oc'] == target]
        if not sub:
            continue
        r_means, r_maxs, frac3k, away_fracs, wez_fracs, aa_hits, dps_hits, t_leads, extra_dmgs, own_kts, opp_kts = ([] for _ in range(11))
        for r in sub:
            ci = r['cols']
            A = np.array(r['fr'], dtype=float)
            t = A[:, ci['t']]
            ox, oy = A[:, ci['ox']], A[:, ci['oy']]
            ex, ey = A[:, ci['ex']], A[:, ci['ey']]
            ohdg, ehdg = A[:, ci['ohdg']], A[:, ci['ehdg']]
            ohp, ehp = A[:, ci['ohp']], A[:, ci['ehp']]
            okt, ekt = A[:, ci['okt']], A[:, ci['ekt']]
            owe = A[:, ci['owe']] if 'owe' in ci else np.zeros(len(t))
            dx, dy = ex - ox, ey - oy
            dist = np.hypot(dx, dy)
            los = np.degrees(np.arctan2(dx, dy))
            ata_o = np.abs(norm180(los - ohdg))
            aa_o = np.abs(norm180(los - ehdg))
            # damaging frames
            de = -np.diff(ehp, prepend=ehp[0])
            dt = np.diff(t, prepend=t[0]-0.05)
            dt = np.where(dt > 1e-4, dt, 0.05)
            hit = de > 1e-5
            if hit.any():
                aa_hits.extend(aa_o[hit].tolist())
                dps_hits.extend((de[hit] / dt[hit]).tolist())
            lead = ohp - ehp
            idx = np.where(lead > 0.02)[0]
            if len(idx) == 0:
                continue
            i0 = int(idx[0])
            if len(t) - i0 < 5:
                continue
            t_leads.append(float(t[i0]))
            r_means.append(float(dist[i0:].mean()))
            r_maxs.append(float(dist[i0:].max()))
            frac3k.append(float((dist[i0:] > 3000.0).mean()))
            away_fracs.append(float((ata_o[i0:] > 90.0).mean()))
            wez_fracs.append(float((owe[i0:] > 0.5).mean()))
            extra_dmgs.append(float(ehp[i0] - ehp[-1]))
            own_kts.append(float(okt[i0:].mean()))
            opp_kts.append(float(ekt[i0:].mean()))
        print('%s %-12s N=%3d (lead_n=%3d) | t_lead=%.1fs | r_mean=%.0fm r_max=%.0fm r>3k=%.1f%% | away=%.1f%% | wez=%.1f%% | extra_dmg=%.2f | hit_AA_med=%.1f deg (AA<45=%.1f%%) DPS_med=%.3f | kt=%.0f vs %.0f' % (
            label, target, len(sub), len(r_means),
            np.median(t_leads) if t_leads else 0,
            np.mean(r_means) if r_means else 0, np.mean(r_maxs) if r_maxs else 0,
            100*np.mean(frac3k) if frac3k else 0, 100*np.mean(away_fracs) if away_fracs else 0,
            100*np.mean(wez_fracs) if wez_fracs else 0, np.mean(extra_dmgs) if extra_dmgs else 0,
            np.median(aa_hits) if aa_hits else 0, 100*np.mean(np.array(aa_hits) < 45) if aa_hits else 0,
            np.median(dps_hits) if dps_hits else 0,
            np.mean(own_kts) if own_kts else 0, np.mean(opp_kts) if opp_kts else 0))
