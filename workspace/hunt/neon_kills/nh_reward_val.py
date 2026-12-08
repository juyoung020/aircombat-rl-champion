import json, math, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, 'C:/aircombat-rl-private/student')
sys.path.insert(0, 'C:/aircombat-rl-private/student/gpu')
os.environ['AIRCOMBAT_REWARD_PLUGIN'] = 'C:/aircombat-ab/hunt/reward_v105/plugin_v10.py'
os.environ['AIRCOMBAT_REWARD_CONF'] = 'C:/aircombat-ab/hunt/reward_v105/reward.yaml'
os.environ['AIRCOMBAT_DAMAGE_MODE'] = 'aim_aspect'

import yaml
from gpu import combat as C
from gpu import reward_t as RT

OUT = Path('C:/aircombat-ab/hunt/neon_kills')
PLUGIN = RT.PLUGIN
PLUGIN.DEBUG = True
w_cfg = yaml.safe_load(Path('C:/aircombat-ab/hunt/reward_v105/reward.yaml').read_text(encoding='utf-8'))
rw_eval = RT.BatchReward(1, device='cpu', dtype=torch.float32, weights=w_cfg)

print('=== 1. VAL_GAMES s68_it26000 BY START KIND ===')
vg = json.loads(Path('C:/aircombat-ab/hunt/s68/val_games/s68_it26000.games.json').read_text(encoding='utf-8'))
vs = json.loads(Path('C:/aircombat-ab/hunt/s68/val_games/s68_it26000.starts.json').read_text(encoding='utf-8'))
starts = vs['starts']
codes = vs['codes']
model_key = next(iter(vg.keys()))
res_map = vg[model_key]
key_opps = ['teamA_aggro', 'teamA_turtle', 'teamB_hitrun', 'teamB_turnfight', 'teamC_energy', 'teamC_headon', 'bt3', 'bt4', 'bt2', 'ext_team']
print('Start counts in 100 val games:', dict(Counter(starts)))
for opp in key_opps:
    if opp not in res_map:
        continue
    s = res_map[opp]
    parts = []
    for ch in ['a', 'b', 'c', 'd', 'h', 'r']:
        sub = [s[i] for i in range(len(s)) if starts[i] == ch]
        parts.append('%s:%dW/%dL/%dD' % (ch, sub.count('W'), sub.count('L'), sub.count('D')))
    print('  %-16s (%2dW/%2dL/%2dD): %s' % (opp, s.count('W'), s.count('L'), s.count('D'), ' | '.join(parts)))

print('  --- 6 comp teams combined (600 games) ---')
for ch in ['a', 'b', 'c', 'd', 'h', 'r']:
    sub = [res_map[o][i] for o in key_opps[:6] for i in range(100) if starts[i] == ch]
    n = len(sub)
    w, l, d = sub.count('W'), sub.count('L'), sub.count('D')
    print('    %s (%s) n=%3d: W=%3d (%4.1f%%) L=%3d (%4.1f%%) D=%3d (%4.1f%%)' % (ch, codes[ch], n, w, 100*w/n, l, 100*l/n, d, 100*d/n))

print()
print('=== 2. EXACT REWARD DECOMPOSITION & POST-LEAD FORENSICS (>=99.31B) ===')
rdir = Path('C:/aircombat-ab/hunt/s68/s68/replays')
pat_step = re.compile('step.:([0-9]+)')
files = sorted(rdir.glob('ep_*.json'))
cands = []
for f in files:
    if '_kill_pin' in f.name:
        continue
    head = f.open('rb').read(1200).decode('utf-8', 'ignore')
    m = pat_step.search(head)
    if m and int(m.group(1)) >= 99_310_000_000:
        cands.append((int(m.group(1)), f))

def start_kind(cols, fr):
    g = dict(zip(cols, fr))
    if float(g.get('t', 0.0)) > 0.3:
        return 'other'
    ox, oy, px, py = (float(g[k]) for k in ('own_x', 'own_y', 'opp_x', 'opp_y'))
    oh, ph = (math.degrees(float(g[k])) % 360.0 for k in ('own_psi', 'opp_psi'))
    def near(a, b, tol):
        return abs((a - b + 180.0) % 360.0 - 180.0) <= tol
    if math.hypot(ox, oy) < 40.0 or math.hypot(px, py) < 40.0:
        return 'other'
    if abs(oy) < 450 and abs(py) < 450 and ox * px < 0:
        if 550 <= abs(ox) <= 1450 and 550 <= abs(px) <= 1450 and near(oh, 90, 16) and near(ph, 90, 16):
            return 'chase' if ox < px else 'chase_sw'
        if 4550 <= abs(ox) <= 5450 and 4550 <= abs(px) <= 5450:
            wh, eh = (oh, ph) if ox < px else (ph, oh)
            if near(wh, 90, 6) and near(eh, 270, 6):
                return 'headon'
            if near(wh, 0, 16) and near(eh, 180, 16):
                return 'abeam' if ox < px else 'abeam_sw'
    return 'board'

def classify(meta):
    oc = meta.get('outcome', '')
    oh, ph = float(meta.get('own_health', 1.0)), float(meta.get('opp_health', 1.0))
    t = float(meta.get('t', 0.0))
    lead = oh - ph
    if oc == 'kill':
        if ph <= 1e-4: return 'true_kill'
        if t < 119.5: return 'opp_dq'
        return 'draw_small' if abs(lead) <= 0.02 else 'timeout_win'
    if oc == 'died':
        if oh <= 1e-4: return 'loss_kill'
        if t < 119.5:
            ma = float(meta.get('min_alt_ft', 20000.0))
            xa = float(meta.get('max_alt_ft', 20000.0))
            return 'loss_alt' if (ma < 19010 or xa > 20990) else 'loss_flee'
        return 'draw_small' if abs(lead) <= 0.02 else 'timeout_loss'
    if oc in ('timeout', 'mutual'): return 'draw_' + oc
    return oc

tkeys = ('win_loss', 'damage_dealt', 'damage_taken', 'wez_only', 'wez_both', 'lead_headon', 'six_taken', 'flee', 'plugin')
pkeys = ('kb', 'tw', 'draw', 'margin', 'phi', 'floor')
gamma = 0.9995
oc_map = {'kill': C.KILL, 'died': C.DIED, 'timeout': C.TIMEOUT, 'mutual': C.MUTUAL}
oc_z = torch.zeros(1, dtype=torch.int64)

recs = []
for step_val, fp in cands:
    data = json.loads(fp.read_text(encoding='utf-8'))
    meta, cols, fr = data['meta'], data['cols'], data['frames']
    if len(fr) < 10:
        continue
    idx = {c: i for i, c in enumerate(cols)}
    arr = np.asarray(fr, dtype=np.float64)
    if arr[0, idx['t']] > 0.3:
        continue
    T = len(arr)
    ts = arr[:, idx['t']]
    dt = np.diff(ts)
    dt_safe = np.where(dt > 1e-4, dt, 0.05)
    sk = start_kind(cols, fr[0])
    cls = classify(meta)

    S = np.zeros((T, 2, 9), dtype=np.float32)
    for side, pfx in [(0, 'own_'), (1, 'opp_')]:
        x, y, h = arr[:, idx[pfx+'x']], arr[:, idx[pfx+'y']], arr[:, idx[pfx+'h']]
        vx = np.empty(T); vy = np.empty(T); vz = np.empty(T)
        vx[1:] = np.diff(x)/dt_safe; vx[0] = vx[1]
        vy[1:] = np.diff(y)/dt_safe; vy[0] = vy[1]
        vz[1:] = np.diff(h)/dt_safe; vz[0] = vz[1]
        S[:, side, 0] = x; S[:, side, 1] = y; S[:, side, 2] = h
        S[:, side, 3] = arr[:, idx[pfx+'phi']]
        S[:, side, 4] = arr[:, idx[pfx+'theta']]
        S[:, side, 5] = arr[:, idx[pfx+'psi']]
        S[:, side, 6] = vx; S[:, side, 7] = vy; S[:, side, 8] = vz
    H = np.stack([arr[:, idx['own_health']], arr[:, idx['opp_health']]], axis=1).astype(np.float32)
    S_t = torch.from_numpy(S); H_t = torch.from_numpy(H)
    g = C.look_batch(S_t)
    r = g['r'][:, 0].numpy(); rdot = g['r_dot'][:, 0].numpy()
    ata_o = np.degrees(g['ata'][:, 0].numpy()); ata_p = np.degrees(g['ata'][:, 1].numpy())
    aa_o = np.degrees(g['aa'][:, 0].numpy()); lead_o = np.degrees(g['ata_lead'][:, 0].numpy())

    lead_arr = H[:, 0] - H[:, 1]
    lidx = np.where(lead_arr > 0.02)[0]
    il = int(lidx[0]) if len(lidx) else T

    rw_eval.reset()
    foc = oc_map.get(meta.get('outcome', ''), C.TIMEOUT)
    oc_f = torch.tensor([foc], dtype=torch.int64)
    tsum = {k: 0.0 for k in tkeys}; tdisc = {k: 0.0 for k in tkeys}
    tpl = {k: 0.0 for k in tkeys}; tpld = {k: 0.0 for k in tkeys}
    psum = {k: 0.0 for k in pkeys}; pdisc = {k: 0.0 for k in pkeys}
    ppl = {k: 0.0 for k in pkeys}; ppld = {k: 0.0 for k in pkeys}
    tot_sum = tot_disc = tot_pl = tot_pld = 0.0
    phi_jump = 0.0
    for t in range(T):
        oc_t = oc_f if t == T - 1 else oc_z
        tot, trms = rw_eval.step(S_t[t:t+1], H_t[t:t+1], None, oc_t)
        v = float(tot[0].item())
        g0 = gamma ** t
        tot_sum += v; tot_disc += g0 * v
        if t == il: phi_jump = float(PLUGIN.LAST['phi'][0].item())
        for k in tkeys:
            tv = float(trms[k][0].item())
            tsum[k] += tv; tdisc[k] += g0 * tv
            if t >= il:
                gl = gamma ** (t - il)
                tpl[k] += tv; tpld[k] += gl * tv
        for k in pkeys:
            pv = float(PLUGIN.LAST[k][0].item())
            psum[k] += pv; pdisc[k] += g0 * pv
            if t >= il:
                gl = gamma ** (t - il)
                ppl[k] += pv; ppld[k] += gl * pv
        if t >= il:
            gl = gamma ** (t - il)
            tot_pl += v; tot_pld += gl * v

    flee_cond = (r > 3000.0) & (rdot > 0.0) & (ata_o > 90.0) & (ata_p < 90.0)
    flee_s = max_flee = grace = 0.0
    for t in range(T):
        if flee_cond[t]:
            flee_s += 0.05; grace = 0.0
            if flee_s > max_flee: max_flee = flee_s
        else:
            grace += 0.05
            if grace <= 2.0 and flee_s > 0: flee_s += 0.05
            else: flee_s = 0.0
    post = None
    if il < T - 20:
        sl = slice(il, T)
        hd = np.arctan2(S[sl, 0, 6], S[sl, 0, 7])
        dhd = np.abs((np.diff(hd) + np.pi) % (2*np.pi) - np.pi) / 0.05 * (180.0/np.pi)
        post = dict(
            dur=float(ts[-1]-ts[il]), r_mean=float(r[sl].mean()), r_max=float(r[sl].max()),
            frac_r3k=float((r[sl]>3000).mean()), frac_away=float((ata_o[sl]>90).mean()),
            frac_opp_away=float((ata_p[sl]>90).mean()), frac_opp_chase=float((ata_p[sl]<90).mean()),
            frac_flee_cond=float(flee_cond[sl].mean()), max_flee=float(max_flee),
            frac_straight=float((dhd<6.0).mean()) if len(dhd) else 0.0,
            turn_dps=float(dhd.mean()) if len(dhd) else 0.0, phi_jump=float(phi_jump),
        )
    recs.append(dict(file=fp.name, step=step_val, opp=meta.get('opp_key',''), start=sk, cls=cls,
                     t=float(meta['t']), own_h=float(meta['own_health']), opp_h=float(meta['opp_health']),
                     meta_rew=float(meta['reward']), calc_rew=tot_sum, calc_disc=tot_disc,
                     calc_pl=tot_pl, calc_pld=tot_pld, tsum=tsum, tdisc=tdisc, tpl=tpl, tpld=tpld,
                     psum=psum, pdisc=pdisc, ppl=ppl, ppld=ppld, post=post))

print('Evaluated %d full-start unpinned replays (>=99.31B)' % len(recs))
diffs = [abs(r['calc_rew'] - r['meta_rew']) for r in recs if r['step'] >= 99_870_000_000]
if diffs:
    print('R56 (>=99.87B) |calc - meta|: n=%d med=%.4f mean=%.4f' % (len(diffs), np.median(diffs), np.mean(diffs)))
diffs_all = [abs(r['calc_rew'] - r['meta_rew']) for r in recs]
print('All (>=99.31B) |calc - meta|: n=%d med=%.4f mean=%.4f' % (len(diffs_all), np.median(diffs_all), np.mean(diffs_all)))

for cls in ['true_kill', 'timeout_win', 'draw_timeout', 'timeout_loss', 'loss_kill']:
    ds = [r for r in recs if r['cls'] == cls]
    if not ds: continue
    print()
    print('[%s] N=%d | t=%.1fs | hp=%.2f/%.2f | meta=%+.3f calc=%+.3f disc0=%+.3f' % (
        cls, len(ds), np.mean([r['t'] for r in ds]), np.mean([r['own_h'] for r in ds]),
        np.mean([r['opp_h'] for r in ds]), np.mean([r['meta_rew'] for r in ds]),
        np.mean([r['calc_rew'] for r in ds]), np.mean([r['calc_disc'] for r in ds])))
    print('  SUM : ' + ' '.join('%s=%+.3f' % (k, np.mean([r['tsum'][k] for r in ds])) for k in tkeys))
    print('  DISC: ' + ' '.join('%s=%+.3f' % (k, np.mean([r['tdisc'][k] for r in ds])) for k in tkeys))
    print('  PLUG_SUM : ' + ' '.join('%s=%+.3f' % (k, np.mean([r['psum'][k] for r in ds])) for k in pkeys))
    print('  PLUG_DISC: ' + ' '.join('%s=%+.3f' % (k, np.mean([r['pdisc'][k] for r in ds])) for k in pkeys))
    pl = [r for r in ds if r['post'] is not None]
    if pl:
        print('  POST-LEAD (N=%d, dur=%.1fs): pl_sum=%+.3f pl_disc=%+.3f' % (
            len(pl), np.mean([r['post']['dur'] for r in pl]),
            np.mean([r['calc_pl'] for r in pl]), np.mean([r['calc_pld'] for r in pl])))
        print('  PL_SUM : ' + ' '.join('%s=%+.3f' % (k, np.mean([r['tpl'][k] for r in pl])) for k in tkeys) + ' | ' + ' '.join('%s=%+.3f' % (k, np.mean([r['ppl'][k] for r in pl])) for k in pkeys))
        print('  PL_DISC: ' + ' '.join('%s=%+.3f' % (k, np.mean([r['tpld'][k] for r in pl])) for k in tkeys) + ' | ' + ' '.join('%s=%+.3f' % (k, np.mean([r['ppld'][k] for r in pl])) for k in pkeys))
        p = lambda k: np.mean([r['post'][k] for r in pl])
        print('  POST-LEAD GEOM: r=%.0fm r>3k=%.1f%% away=%.1f%% opp_away=%.1f%% opp_chase=%.1f%% flee_cond=%.1f%% max_flee=%.1fs str=%.1f%% turn=%.1fdps phi_jump=%+.3f' % (
            p('r_mean'), 100*p('frac_r3k'), 100*p('frac_away'), 100*p('frac_opp_away'),
            100*p('frac_opp_chase'), 100*p('frac_flee_cond'), p('max_flee'),
            100*p('frac_straight'), p('turn_dps'), p('phi_jump')))

(OUT / 'nh_reward_diag.json').write_text(json.dumps(recs, ensure_ascii=False), encoding='utf-8')
print('Saved nh_reward_diag.json')
