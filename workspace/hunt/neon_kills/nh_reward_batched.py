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
print('=== 2. BATCHED EXACT REWARD DECOMPOSITION & POST-LEAD FORENSICS (>=99.31B) ===')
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
    if float(g.get('t', 0.0)) > 0.3: return 'other'
    ox, oy, px, py = (float(g[k]) for k in ('own_x', 'own_y', 'opp_x', 'opp_y'))
    oh, ph = (math.degrees(float(g[k])) % 360.0 for k in ('own_psi', 'opp_psi'))
    def near(a, b, tol): return abs((a - b + 180.0) % 360.0 - 180.0) <= tol
    if math.hypot(ox, oy) < 40.0 or math.hypot(px, py) < 40.0: return 'other'
    if abs(oy) < 450 and abs(py) < 450 and ox * px < 0:
        if 550 <= abs(ox) <= 1450 and 550 <= abs(px) <= 1450 and near(oh, 90, 16) and near(ph, 90, 16):
            return 'chase' if ox < px else 'chase_sw'
        if 4550 <= abs(ox) <= 5450 and 4550 <= abs(px) <= 5450:
            wh, eh = (oh, ph) if ox < px else (ph, oh)
            if near(wh, 90, 6) and near(eh, 270, 6): return 'headon'
            if near(wh, 0, 16) and near(eh, 180, 16): return 'abeam' if ox < px else 'abeam_sw'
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

loaded = []
for step_val, fp in cands:
    data = json.loads(fp.read_text(encoding='utf-8'))
    meta, cols, fr = data['meta'], data['cols'], data['frames']
    if len(fr) < 10: continue
    idx = {c: i for i, c in enumerate(cols)}
    arr = np.asarray(fr, dtype=np.float64)
    if arr[0, idx['t']] > 0.3: continue
    T = len(arr)
    ts = arr[:, idx['t']]
    dt = np.diff(ts)
    dt_safe = np.where(dt > 1e-4, dt, 0.05)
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
    loaded.append(dict(file=fp.name, step=step_val, meta=meta, start=start_kind(cols, fr[0]), cls=classify(meta), T=T, ts=ts, S=S, H=H))

B = len(loaded)
Tmax = max(x['T'] for x in loaded)
print('Loaded %d full-start unpinned replays (>=99.31B), Tmax=%d' % (B, Tmax))

S_pad = np.zeros((Tmax, B, 2, 9), dtype=np.float32)
H_pad = np.ones((Tmax, B, 2), dtype=np.float32)
T_arr = np.array([x['T'] for x in loaded], dtype=np.int64)
oc_map = {'kill': C.KILL, 'died': C.DIED, 'timeout': C.TIMEOUT, 'mutual': C.MUTUAL}
foc_arr = np.array([oc_map.get(x['meta'].get('outcome', ''), C.TIMEOUT) for x in loaded], dtype=np.int64)
il_arr = np.full(B, Tmax, dtype=np.int64)
for i, x in enumerate(loaded):
    T = x['T']
    S_pad[:T, i] = x['S']
    H_pad[:T, i] = x['H']
    S_pad[T:, i] = x['S'][-1]
    H_pad[T:, i] = x['H'][-1]
    lidx = np.where((x['H'][:, 0] - x['H'][:, 1]) > 0.02)[0]
    if len(lidx): il_arr[i] = int(lidx[0])

tkeys = ('win_loss', 'damage_dealt', 'damage_taken', 'wez_only', 'wez_both', 'lead_headon', 'six_taken', 'flee', 'plugin')
pkeys = ('kb', 'tw', 'draw', 'margin', 'phi', 'floor')

rw_eval = RT.BatchReward(B, device='cpu', dtype=torch.float32, weights=w_cfg)
rw_eval.reset()
gamma = 0.9995

tsum = {k: np.zeros(B) for k in tkeys}; tdisc = {k: np.zeros(B) for k in tkeys}
tpl = {k: np.zeros(B) for k in tkeys}; tpld = {k: np.zeros(B) for k in tkeys}
psum = {k: np.zeros(B) for k in pkeys}; pdisc = {k: np.zeros(B) for k in pkeys}
ppl = {k: np.zeros(B) for k in pkeys}; ppld = {k: np.zeros(B) for k in pkeys}
tot_sum = np.zeros(B); tot_disc = np.zeros(B); tot_pl = np.zeros(B); tot_pld = np.zeros(B)
phi_jump = np.zeros(B)

S_t = torch.from_numpy(S_pad)
H_t = torch.from_numpy(H_pad)
foc_t = torch.from_numpy(foc_arr)

with torch.no_grad():
    for t in range(Tmax):
        alive = (t < T_arr)
        is_last = (t == (T_arr - 1))
        oc_step = torch.where(torch.from_numpy(is_last), foc_t, torch.zeros_like(foc_t))
        tot, trms = rw_eval.step(S_t[t], H_t[t], None, oc_step)
        m = alive.astype(np.float64)
        g0 = (gamma ** t) * m
        in_pl = alive & (t >= il_arr)
        gl = np.where(in_pl, gamma ** np.maximum(0, t - il_arr), 0.0)
        mp = in_pl.astype(np.float64)

        v = tot.numpy().astype(np.float64)
        tot_sum += v * m; tot_disc += v * g0
        tot_pl += v * mp; tot_pld += v * gl
        at_il = (t == il_arr) & alive
        if at_il.any():
            phi_jump[at_il] = PLUGIN.LAST['phi'].numpy()[at_il]
        for k in tkeys:
            tv = trms[k].numpy().astype(np.float64)
            tsum[k] += tv * m; tdisc[k] += tv * g0
            tpl[k] += tv * mp; tpld[k] += tv * gl
        for k in pkeys:
            pv = PLUGIN.LAST[k].numpy().astype(np.float64)
            psum[k] += pv * m; pdisc[k] += pv * g0
            ppl[k] += pv * mp; ppld[k] += pv * gl

recs = []
for i, x in enumerate(loaded):
    T = x['T']
    S_i = torch.from_numpy(x['S'])
    g = C.look_batch(S_i)
    r = g['r'][:, 0].numpy(); rdot = g['r_dot'][:, 0].numpy()
    ata_o = np.degrees(g['ata'][:, 0].numpy()); ata_p = np.degrees(g['ata'][:, 1].numpy())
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
    il = int(il_arr[i])
    post = None
    if il < T - 20:
        sl = slice(il, T)
        hd = np.arctan2(x['S'][sl, 0, 6], x['S'][sl, 0, 7])
        dhd = np.abs((np.diff(hd) + np.pi) % (2*np.pi) - np.pi) / 0.05 * (180.0/np.pi)
        r3 = r[sl] > 3000.0
        post = dict(
            dur=float(x['ts'][-1]-x['ts'][il]), r_mean=float(r[sl].mean()), r_max=float(r[sl].max()),
            frac_r3k=float(r3.mean()), frac_away=float((ata_o[sl]>90).mean()),
            frac_opp_away=float((ata_p[sl]>90).mean()), frac_opp_chase=float((ata_p[sl]<90).mean()),
            frac_opening=float((rdot[sl]>0).mean()),
            frac_flee_cond=float(flee_cond[sl].mean()), max_flee=float(max_flee),
            frac_straight=float((dhd<6.0).mean()) if len(dhd) else 0.0,
            turn_dps=float(dhd.mean()) if len(dhd) else 0.0, phi_jump=float(phi_jump[i]),
            r3_opp_away=float((r3 & (ata_p[sl]>90)).mean()),
            r3_closing=float((r3 & (rdot[sl]<=0)).mean()),
            r3_ata_lt90=float((r3 & (ata_o[sl]<=90)).mean()),
        )
    recs.append(dict(file=x['file'], step=x['step'], opp=x['meta'].get('opp_key',''), start=x['start'], cls=x['cls'],
                     t=float(x['meta']['t']), own_h=float(x['meta']['own_health']), opp_h=float(x['meta']['opp_health']),
                     meta_rew=float(x['meta']['reward']), calc_rew=float(tot_sum[i]), calc_disc=float(tot_disc[i]),
                     calc_pl=float(tot_pl[i]), calc_pld=float(tot_pld[i]),
                     tsum={k: float(tsum[k][i]) for k in tkeys}, tdisc={k: float(tdisc[k][i]) for k in tkeys},
                     tpl={k: float(tpl[k][i]) for k in tkeys}, tpld={k: float(tpld[k][i]) for k in tkeys},
                     psum={k: float(psum[k][i]) for k in pkeys}, pdisc={k: float(pdisc[k][i]) for k in pkeys},
                     ppl={k: float(ppl[k][i]) for k in pkeys}, ppld={k: float(ppld[k][i]) for k in pkeys},
                     post=post))

diffs56 = [abs(r['calc_rew'] - r['meta_rew']) for r in recs if r['step'] >= 99_870_000_000]
if diffs56:
    print('R56 (>=99.87B) |calc - meta|: n=%d med=%.4f mean=%.4f' % (len(diffs56), np.median(diffs56), np.mean(diffs56)))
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
        print('  POST-LEAD FLEE/GEOM: r=%.0fm r>3k=%.1f%% away=%.1f%% opp_away=%.1f%% opp_chase=%.1f%% open=%.1f%% flee_cond=%.1f%% max_flee=%.1fs str=%.1f%% turn=%.1fdps phi_jump=%+.3f' % (
            p('r_mean'), 100*p('frac_r3k'), 100*p('frac_away'), 100*p('frac_opp_away'),
            100*p('frac_opp_chase'), 100*p('frac_opening'), 100*p('frac_flee_cond'), p('max_flee'),
            100*p('frac_straight'), p('turn_dps'), p('phi_jump')))
        print('    when r>3k: opp_away=%.1f%% closing=%.1f%% my_ata<=90=%.1f%%' % (100*p('r3_opp_away'), 100*p('r3_closing'), 100*p('r3_ata_lt90')))

(OUT / 'nh_reward_diag.json').write_text(json.dumps(recs, ensure_ascii=False), encoding='utf-8')
print('Saved nh_reward_diag.json')
