import json, glob, math, os, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

sys.path.insert(0, 'C:/aircombat-rl-private/student')
sys.path.insert(0, 'C:/aircombat-rl-private/student/viewer')

# 1. Episodes JSONL full phase analysis including latest P4 up to it 26220+
print('=== 1. EPISODES_0.JSONL PHASES (including latest P4) ===')
ep_path = Path('C:/aircombat-ab/hunt/s68/s68/episodes_0.jsonl')
phases = [
    ('P1_v105_pre_kf (24970-25700)', 24970, 25700),
    ('P2_v105_kf_lowH (25701-25792)', 25701, 25792),
    ('P3_v105_ent1.8 (25793-25936)', 25793, 25936),
    ('P4a_v20_early (25937-26100)', 25937, 26100),
    ('P4b_v20_late (26101-27000)', 26101, 27000),
]
pdata = {name: [] for name, _, _ in phases}
with ep_path.open('r', encoding='utf-8') as f:
    for line in f:
        if not line.strip():
            continue
        d = json.loads(line)
        it = d.get('it', 0)
        if it < 24970:
            continue
        for name, lo, hi in phases:
            if lo <= it <= hi:
                pdata[name].append(d)
                break

for name, _, _ in phases:
    rows = pdata[name]
    n = len(rows)
    if n == 0:
        continue
    c = Counter()
    to_own_hp, to_opp_hp, to_wez = [], [], []
    k_own_hp, k_wez, k_t = [], [], []
    for r in rows:
        oc = r.get('outcome', '')
        t = float(r.get('t', 0))
        oh = float(r.get('own_health', 1.0))
        ph = float(r.get('opp_health', 1.0))
        wez = float(r.get('wez_t', 0.0))
        is_to = t >= 119.8
        if oc == 'win':
            if is_to and ph > 0.001:
                c['to_win'] += 1
                to_own_hp.append(oh); to_opp_hp.append(ph); to_wez.append(wez)
            else:
                c['kill_win'] += 1
                k_own_hp.append(oh); k_wez.append(wez); k_t.append(t)
        elif oc == 'loss':
            if is_to and oh > 0.001:
                c['to_loss'] += 1
            else:
                c['kill_loss'] += 1
        else:
            c['draw'] += 1
    wins = c['kill_win'] + c['to_win']
    to_share = (100.0 * c['to_win'] / wins) if wins else 0.0
    print(f'{name:32s} N={n:5d} | Kill={100*c["kill_win"]/n:5.1f}% TO_Win={100*c["to_win"]/n:5.1f}% (TO/Win={to_share:4.1f}%) | Draw={100*c["draw"]/n:5.1f}% | TO_Loss={100*c["to_loss"]/n:5.1f}% Kill_Loss={100*c["kill_loss"]/n:5.1f}%')
    if to_own_hp:
        print(f'   TO_Win: ownHP={np.mean(to_own_hp):.2f} oppHP={np.mean(to_opp_hp):.2f} dmg={1-np.mean(to_opp_hp):.2f} wez_t={np.mean(to_wez):.1f}s | Kill: ownHP={np.mean(k_own_hp):.2f} t={np.mean(k_t):.1f}s wez_t={np.mean(k_wez):.1f}s')

# Also breakdown P4b by opponent group
print('
--- P4 (all it>=25937) by opp group ---')
p4_all = pdata['P4a_v20_early (25937-26100)'] + pdata['P4b_v20_late (26101-27000)']
def opp_grp(k):
    if not k: return 'other'
    if k.startswith('bt') or k == 'ace': return k
    if 'exp' in k or any(x in k for x in ('mirror','cautious','aggro','h_dense','h_cont','c_press')):
        return 'exploiter'
    if k.startswith('self') or k.startswith('s68') or 'main' in k.lower(): return 'self'
    return k[:12]
by_opp = defaultdict(list)
for r in p4_all:
    by_opp[opp_grp(str(r.get('opp_key', '')))].append(r)
for grp, rows in sorted(by_opp.items(), key=lambda x: -len(x[1])):
    n = len(rows)
    kw = sum(1 for r in rows if r.get('outcome')=='win' and not (float(r.get('t',0))>=119.8 and float(r.get('opp_health',1))>0.001))
    tw = sum(1 for r in rows if r.get('outcome')=='win' and (float(r.get('t',0))>=119.8 and float(r.get('opp_health',1))>0.001))
    dr = sum(1 for r in rows if r.get('outcome') not in ('win','loss'))
    ls = sum(1 for r in rows if r.get('outcome')=='loss')
    print(f'  {grp:14s} N={n:5d} | Kill={100*kw/n:5.1f}% TO_Win={100*tw/n:5.1f}% Draw={100*dr/n:5.1f}% Loss={100*ls/n:5.1f}%')

# 2. Replay geometry: v105_kf (25701-25936) vs v20 (25937+)
print('
=== 2. REPLAYS GEOMETRY: v105_kf vs v20 ===')
rep_dir = Path('C:/aircombat-ab/hunt/s68/s68/replays')
from server import _start_kind

def parse_replay_stats(p):
    d = json.loads(p.read_text(encoding='utf-8'))
    meta = d.get('meta', {})
    it = int(meta.get('it', 0))
    if it < 25701:
        return None
    cols = d.get('cols', [])
    fr = d.get('frames', [])
    if len(fr) < 5:
        return None
    arr = np.asarray(fr, dtype=np.float64)
    ci = {c: i for i, c in enumerate(cols)}
    oc = meta.get('outcome', '')
    t_end = float(meta.get('t', arr[-1, ci['t']]))
    oh = float(meta.get('own_health', arr[-1, ci['own_health']]))
    ph = float(meta.get('opp_health', arr[-1, ci['opp_health']]))
    if oc == 'win':
        if t_end >= 119.8 and ph > 0.001:
            cat = 'to_win'
        elif ph <= 0.001:
            cat = 'true_kill'
        else:
            cat = 'dq_win'
    elif oc == 'loss':
        cat = 'to_loss' if (t_end >= 119.8 and oh > 0.001) else 'kill_loss'
    else:
        cat = 'draw'
    sk = _start_kind(fr[0], cols)
    # geometry
    ox, oy, ohz = arr[:, ci['own_x']], arr[:, ci['own_y']], arr[:, ci['own_z']]
    px, py, phz = arr[:, ci['opp_x']], arr[:, ci['opp_y']], arr[:, ci['opp_z']]
    dx, dy, dz = px - ox, py - oy, phz - ohz
    r = np.sqrt(dx*dx + dy*dy + dz*dz) + 1e-9
    ux, uy, uz = dx/r, dy/r, dz/r
    ovx, ovy, ovz = arr[:, ci['own_vx']], arr[:, ci['own_vy']], arr[:, ci['own_vz']]
    pvx, pvy, pvz = arr[:, ci['opp_vx']], arr[:, ci['opp_vy']], arr[:, ci['opp_vz']]
    ov = np.sqrt(ovx*ovx + ovy*ovy + ovz*ovz) + 1e-9
    pv = np.sqrt(pvx*pvx + pvy*pvy + pvz*pvz) + 1e-9
    cos_ata = np.clip((ovx*ux + ovy*uy + ovz*uz)/ov, -1, 1)
    ata_deg = np.degrees(np.arccos(cos_ata))
    # AA = angle between opp velocity and vector from opp to own (0=on opp tail, 180=headon)
    cos_aa = np.clip((pvx*(-ux) + pvy*(-uy) + pvz*(-uz))/pv, -1, 1)
    aa_deg = np.degrees(np.arccos(cos_aa))
    # damaging frames: opp_health drops
    php = arr[:, ci['opp_health']]
    ohp = arr[:, ci['own_health']]
    dphp = -np.diff(php, prepend=php[0])
    dmg_mask = dphp > 1e-5
    dt_arr = np.diff(arr[:, ci['t']], prepend=arr[0, ci['t']])
    dt_arr = np.where(dt_arr > 1e-4, dt_arr, 0.05)
    dmg_aa = float(np.mean(aa_deg[dmg_mask])) if np.any(dmg_mask) else np.nan
    dmg_tail = float(np.mean(aa_deg[dmg_mask] < 60.0)) if np.any(dmg_mask) else np.nan
    dmg_dps = float(np.sum(dphp[dmg_mask]) / np.sum(dt_arr[dmg_mask])) if np.any(dmg_mask) else np.nan
    # post-lead stats
    lead = ohp - php
    idx = np.where(lead > 0.02)[0]
    pl_r, pl_ata, pl_away = np.nan, np.nan, np.nan
    if len(idx) > 0 and (len(arr) - idx[0]) >= 60:
        s0 = idx[0]
        pl_r = float(np.mean(r[s0:]))
        pl_ata = float(np.mean(ata_deg[s0:]))
        pl_away = float(np.mean(ata_deg[s0:] > 90.0))
    return dict(it=it, phase='v20' if it >= 25937 else 'v105_kf', cat=cat, sk=sk,
                t=t_end, oh=oh, ph=ph, dmg_aa=dmg_aa, dmg_tail=dmg_tail, dmg_dps=dmg_dps,
                pl_r=pl_r, pl_ata=pl_ata, pl_away=pl_away)

recs = []
for p in sorted(rep_dir.glob('ep_*.json')):
    try:
        res = parse_replay_stats(p)
        if res: recs.append(res)
    except Exception:
        pass

for ph in ('v105_kf', 'v20'):
    sub = [r for r in recs if r['phase'] == ph]
    print(f'
Phase {ph}: N={len(sub)} replays')
    for cat in ('true_kill', 'to_win', 'dq_win', 'draw', 'to_loss', 'kill_loss'):
        csub = [r for r in sub if r['cat'] == cat]
        if not csub: continue
        aa = [r['dmg_aa'] for r in csub if not math.isnan(r['dmg_aa'])]
        tl = [r['dmg_tail'] for r in csub if not math.isnan(r['dmg_tail'])]
        dp = [r['dmg_dps'] for r in csub if not math.isnan(r['dmg_dps'])]
        pr = [r['pl_r'] for r in csub if not math.isnan(r['pl_r'])]
        pa = [r['pl_ata'] for r in csub if not math.isnan(r['pl_ata'])]
        aw = [r['pl_away'] for r in csub if not math.isnan(r['pl_away'])]
        print(f'  {cat:10s} n={len(csub):3d} | dmgAA={np.mean(aa) if aa else 0:5.1f}deg tail<60={100*np.mean(tl) if tl else 0:4.1f}% DPS={np.mean(dp) if dp else 0:.3f} | postLead r={np.mean(pr) if pr else 0:5.0f}m ATA={np.mean(pa) if pa else 0:4.1f}deg away={100*np.mean(aw) if aw else 0:4.1f}%')
    # start kind breakdown
    print(f'  Start-kind breakdown ({ph}):')
    by_sk = defaultdict(list)
    for r in sub: by_sk[r['sk']].append(r)
    for sk, ssub in sorted(by_sk.items()):
        n = len(ssub)
        tk = sum(1 for r in ssub if r['cat']=='true_kill')
        tw = sum(1 for r in ssub if r['cat']=='to_win')
        dr = sum(1 for r in ssub if r['cat']=='draw')
        ls = sum(1 for r in ssub if r['cat'] in ('to_loss','kill_loss'))
        print(f'    {sk:12s} n={n:3d} | TrueKill={100*tk/n:5.1f}% TO_Win={100*tw/n:5.1f}% Draw={100*dr/n:5.1f}% Loss={100*ls/n:5.1f}%')

# 3. val_games deterministic check (s68_it25700..26200)
print('
=== 3. VAL_GAMES DETERMINISTIC BREAKDOWN (it25700..26200) ===')
vdir = Path('C:/aircombat-ab/hunt/s68/val_games')
for gpath in sorted(vdir.glob('s68_it2*.games.json')):
    stem = gpath.name.replace('.games.json', '')
    it_num = int(stem.split('_it')[1])
    if it_num < 25700:
        continue
    spath = vdir / (stem + '.starts.json')
    gdata = json.loads(gpath.read_text(encoding='utf-8'))
    sdata = json.loads(spath.read_text(encoding='utf-8')) if spath.exists() else {}
    # handle both nested and flat
    if len(gdata) == 1 and isinstance(next(iter(gdata.values())), dict):
        gdata = next(iter(gdata.values()))
    if len(sdata) == 1 and isinstance(next(iter(sdata.values())), dict):
        sdata = next(iter(sdata.values()))
    tot = Counter()
    by_sk = defaultdict(Counter)
    team6_tot = Counter()
    team6_names = {'teamA_aggro','teamA_turtle','teamB_hitrun','teamB_turnfight','teamC_energy','teamC_headon'}
    for opp, res_str in gdata.items():
        if not isinstance(res_str, str): continue
        st_str = sdata.get(opp, '') if isinstance(sdata.get(opp, ''), str) else ''
        for i, ch in enumerate(res_str):
            tot[ch] += 1
            if opp in team6_names:
                team6_tot[ch] += 1
            sk_ch = st_str[i] if i < len(st_str) else '?'
            by_sk[sk_ch][ch] += 1
    n = sum(tot.values())
    tn = sum(team6_tot.values())
    # In val_games: W=kill win? w=timeout win? Let's print exact char counts!
    print(f'{stem} (N={n}): ALL={dict(tot)} | team6(N={tn})={dict(team6_tot)}')
    if it_num in (25900, 26000, 26100, 26110, 26200):
        for sk_ch, cc in sorted(by_sk.items()):
            sn = sum(cc.values())
            print(f'   start={sk_ch} (n={sn}): {dict(cc)}')
