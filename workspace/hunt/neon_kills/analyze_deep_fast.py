import json, math, os, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, 'C:/aircombat-rl-private/student')
sys.path.insert(0, 'C:/aircombat-rl-private/student/gpu')
os.environ['AIRCOMBAT_REWARD_PLUGIN'] = 'C:/aircombat-ab/hunt/reward_v105/plugin_v10.py'
os.environ['AIRCOMBAT_REWARD_CONF'] = 'C:/aircombat-ab/hunt/reward_v105/reward.yaml'
os.environ['AIRCOMBAT_DAMAGE_MODE'] = 'aim_aspect'
os.environ['AIRCOMBAT_WEZ_ONLY_MODE'] = 'aim_aspect'
os.environ['AIRCOMBAT_SIX_MODE'] = 'aim_aspect'

from gpu import combat as C
from gpu import reward_t as RT
import my_network as MN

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

def classify_opp(opp_key):
    if not opp_key: return 'other'
    if opp_key.startswith('self@') or opp_key == 'self': return 'self'
    if opp_key in ('bt2', 'bt3', 'bt4'): return opp_key
    if opp_key.startswith('exp/') or opp_key.startswith('expsnap_'): return 'exp'
    if opp_key.startswith('rival_') or opp_key.startswith('rivals'): return 'rival'
    if opp_key == 'ace': return 'ace'
    return 'other'

def reconstruct_S(cols, frames):
    idx = {c: i for i, c in enumerate(cols)}
    F = np.asarray(frames, dtype=np.float64)
    t = F[:, idx['t']]
    dt = np.diff(t)
    dt_safe = np.where(dt > 1e-4, dt, 0.1)
    def grad(a):
        g = np.empty_like(a)
        if len(a) >= 2:
            g[0] = (a[1] - a[0]) / dt_safe[0]
            g[-1] = (a[-1] - a[-2]) / dt_safe[-1]
            if len(a) >= 3:
                g[1:-1] = (a[2:] - a[:-2]) / np.where(t[2:] - t[:-2] > 1e-4, t[2:] - t[:-2], 0.2)
        else:
            g[:] = 0.0
        return g
    ox, oy, oh = F[:, idx['own_x']], F[:, idx['own_y']], F[:, idx['own_h']]
    px, py, ph = F[:, idx['opp_x']], F[:, idx['opp_y']], F[:, idx['opp_h']]
    ovx, ovy, ovz = grad(ox), grad(oy), grad(oh)
    pvx, pvy, pvz = grad(px), grad(py), grad(ph)
    S = np.zeros((len(F), 2, 9), dtype=np.float32)
    S[:, 0, 0] = ox; S[:, 0, 1] = oy; S[:, 0, 2] = oh
    S[:, 0, 3] = F[:, idx['own_phi']]; S[:, 0, 4] = F[:, idx['own_theta']]; S[:, 0, 5] = F[:, idx['own_psi']]
    S[:, 0, 6] = ovx; S[:, 0, 7] = ovy; S[:, 0, 8] = ovz
    S[:, 1, 0] = px; S[:, 1, 1] = py; S[:, 1, 2] = ph
    S[:, 1, 3] = F[:, idx['opp_phi']]; S[:, 1, 4] = F[:, idx['opp_theta']]; S[:, 1, 5] = F[:, idx['opp_psi']]
    S[:, 1, 6] = pvx; S[:, 1, 7] = pvy; S[:, 1, 8] = pvz
    H = np.stack([F[:, idx['own_health']], F[:, idx['opp_health']]], axis=1).astype(np.float32)
    owe = F[:, idx['in_wez']] > 0.5
    pwe = F[:, idx['opp_in_wez']] > 0.5
    trk = F[:, idx['track_time']]
    return t, S, H, owe, pwe, trk

def interp_20hz(t, S, H, stride):
    T_f = len(t)
    if stride == 2 and T_f >= 2:
        n_out = 2 * T_f - 1
        S2 = np.empty((n_out, 2, 9), dtype=np.float32)
        H2 = np.empty((n_out, 2), dtype=np.float32)
        S2[0::2] = S
        H2[0::2] = H
        S2[1::2] = 0.5 * (S[:-1] + S[1:])
        for k in (3, 5):
            d = (S[1:, :, k] - S[:-1, :, k] + np.pi) % (2*np.pi) - np.pi
            S2[1::2, :, k] = S[:-1, :, k] + 0.5 * d
        H2[1::2] = 0.5 * (H[:-1] + H[1:])
        t2 = np.linspace(t[0], t[-1], n_out)
        return t2, S2, H2
    return t, S, H

def batch_reward_decomp(batch_items):
    B = len(batch_items)
    if B == 0:
        return [], {}, {}, {}, {}
    T_max = max(len(x[2]) for x in batch_items)
    S_pad = np.zeros((T_max, B, 2, 9), dtype=np.float32)
    H_pad = np.ones((T_max, B, 2), dtype=np.float32)
    oc_pad = np.zeros((T_max, B), dtype=np.int64)
    lens = np.zeros(B, dtype=np.int64)
    oc_map = {'kill': C.KILL, 'died': C.DIED, 'mutual': C.MUTUAL, 'timeout': C.TIMEOUT}
    for b, (cat, meta, t2, S2, H2) in enumerate(batch_items):
        L = len(t2)
        lens[b] = L
        S_pad[:L, b] = S2
        H_pad[:L, b] = H2
        S_pad[L:, b] = S2[-1]
        H_pad[L:, b] = H2[-1]
        oc_pad[L - 1, b] = oc_map.get(meta.get('outcome', ''), C.RUNNING)

    rw = RT.BatchReward(B, device='cpu')
    rw.reset()
    RT.PLUGIN.DEBUG = True
    gamma = float(MN.GAMMA)

    base_keys = ('win_loss', 'damage_dealt', 'damage_taken', 'wez_only', 'wez_both', 'lead_headon', 'six_taken', 'flee')
    plug_keys = ('kb', 'tw', 'draw', 'margin', 'phi', 'floor')
    all_keys = ['total'] + list(base_keys) + ['p_' + k for k in plug_keys]

    step_vals = {k: np.zeros((T_max, B), dtype=np.float32) for k in all_keys}
    S_t = torch.from_numpy(S_pad)
    H_t = torch.from_numpy(H_pad)
    oc_t = torch.from_numpy(oc_pad)

    with torch.no_grad():
        for i in range(T_max):
            tot, terms = rw.step(S_t[i], H_t[i], outcome=oc_t[i])
            step_vals['total'][i] = tot.numpy()
            for k in base_keys:
                step_vals[k][i] = terms[k].numpy()
            for pk in plug_keys:
                step_vals['p_' + pk][i] = RT.PLUGIN.LAST[pk].numpy()

    decomp_sum = defaultdict(lambda: defaultdict(list))
    decomp_disc = defaultdict(lambda: defaultdict(list))
    decomp_postlead_disc = defaultdict(lambda: defaultdict(list))
    decomp_postlead_sum = defaultdict(lambda: defaultdict(list))
    logged_vs_recon = []

    for b, (cat, meta, t2, S2, H2) in enumerate(batch_items):
        L = int(lens[b])
        pw = gamma ** np.arange(L, dtype=np.float64)
        tot_sum = float(step_vals['total'][:L, b].sum())
        logged_vs_recon.append((cat, float(meta.get('reward', 0.0)), tot_sum))
        for k in all_keys:
            arr = step_vals[k][:L, b].astype(np.float64)
            decomp_sum[cat][k].append(float(arr.sum()))
            decomp_disc[cat][k].append(float(np.dot(pw, arr)))
        li2 = np.where((H2[:, 0] - H2[:, 1]) > 0.02)[0]
        if len(li2) > 0 and L - li2[0] >= 40:
            i0 = int(li2[0])
            pw2 = gamma ** np.arange(L - i0, dtype=np.float64)
            for k in all_keys:
                arr = step_vals[k][i0:L, b].astype(np.float64)
                decomp_postlead_disc[cat][k].append(float(np.dot(pw2, arr)))
                decomp_postlead_sum[cat][k].append(float(arr.sum()))
    return logged_vs_recon, decomp_sum, decomp_disc, decomp_postlead_disc, decomp_postlead_sum

def main():
    files = sorted(Path('C:/aircombat-ab/hunt/s68/s68/replays').glob('ep_*.json'))
    fair_kinds = {'abeam', 'abeam_sw', 'headon'}
    fair_stats = defaultdict(lambda: defaultdict(list))
    to_archetypes = Counter()
    to_archetypes_by_opp = defaultdict(Counter)
    to_examples = defaultdict(list)
    batch_items = []

    for f in files:
        try:
            d = json.loads(f.read_text(encoding='utf-8'))
        except Exception:
            continue
        meta = d.get('meta', {})
        st = int(meta.get('step', 0))
        if st < 96_550_000_000:
            continue
        cols = d.get('cols', [])
        frames = d.get('frames', [])
        if len(frames) < 10:
            continue
        sk = start_kind(cols, frames[0])
        cat = classify_ep(meta)
        opp_g = classify_opp(meta.get('opp_key', meta.get('opponent', '')))
        t, S, H, owe, pwe, trk = reconstruct_S(cols, frames)
        eng = C.look_batch(torch.from_numpy(S))
        r = eng['r'][:, 0].numpy()
        ata_o = np.degrees(eng['ata'][:, 0].numpy())
        ata_p = np.degrees(eng['ata'][:, 1].numpy())
        aa_o = np.degrees(eng['aa'][:, 0].numpy())
        lead_o = np.degrees(eng['ata_lead'][:, 0].numpy())
        dps = np.maximum(0.0, 1.0 - lead_o / 30.0) * (0.15 + 0.85 * np.maximum(0.0, np.cos(np.radians(aa_o))))

        if sk in fair_kinds and cat in ('true_kill', 'timeout_win'):
            dmg_idx = np.where(owe & (trk >= 1.0))[0]
            fair_stats[cat]['opp'].append(opp_g)
            fair_stats[cat]['sk'].append(sk)
            fair_stats[cat]['final_t'].append(float(t[-1]))
            fair_stats[cat]['dmg_dealt'].append(1.0 - float(H[-1, 1]))
            fair_stats[cat]['dmg_taken'].append(1.0 - float(H[-1, 0]))
            fair_stats[cat]['min_r'].append(float(np.min(r)))
            fair_stats[cat]['n_merges'].append(int(np.sum(np.diff((r < 1500).astype(int)) == 1)))
            if len(dmg_idx):
                fair_stats[cat]['dmg_aa_mean'].append(float(np.mean(aa_o[dmg_idx])))
                fair_stats[cat]['dmg_aa_min'].append(float(np.min(aa_o[dmg_idx])))
                fair_stats[cat]['dmg_dps_mean'].append(float(np.mean(dps[dmg_idx])))
                fair_stats[cat]['dmg_lead_mean'].append(float(np.mean(lead_o[dmg_idx])))
                fair_stats[cat]['dmg_mutual'].append(float(np.mean(pwe[dmg_idx])))
                fair_stats[cat]['dmg_tail_frac'].append(float(np.mean(aa_o[dmg_idx] < 60)))
                fair_stats[cat]['dmg_sec'].append(len(dmg_idx) * float(d.get('stride', 2)) * 0.05)
            got_six = np.mean((aa_o < 60) & (ata_o < 60) & (r < 2500))
            fair_stats[cat]['got_six_frac'].append(float(got_six))

        if cat == 'timeout_win':
            lead_arr = H[:, 0] - H[:, 1]
            li = np.where(lead_arr > 0.02)[0]
            if len(li) > 0 and t[-1] - t[li[0]] >= 5.0:
                iL = li[0]
                sl = slice(iL, len(t))
                r_p = r[sl]; ao_p = ata_o[sl]; ap_p = ata_p[sl]
                own_away = float(np.mean(ao_p > 90))
                both_away = float(np.mean((ao_p > 90) & (ap_p > 90)))
                own_runs_opp_chases = float(np.mean((ao_p > 90) & (ap_p < 90) & (r_p > 2000)))
                opp_runs_own_chases = float(np.mean((ao_p < 70) & (ap_p > 100) & (r_p > 1500)))
                far_frac = float(np.mean(r_p > 3000))
                if own_runs_opp_chases > 0.35:
                    arch = 'A_own_runs_opp_chases'
                elif both_away > 0.30 or (far_frac > 0.60 and own_away > 0.45):
                    arch = 'B_mutual_separate_or_wide_orbit'
                elif opp_runs_own_chases > 0.35:
                    arch = 'C_opp_runs_own_cannot_catch'
                elif float(np.mean((r_p < 3000) & (ao_p < 90))) > 0.40:
                    arch = 'D_close_fight_highAA_no_tail'
                else:
                    arch = 'E_mixed_midrange_stall'
                to_archetypes[arch] += 1
                to_archetypes_by_opp[opp_g][arch] += 1
                if len(to_examples[arch]) < 3:
                    to_examples[arch].append((f.name, opp_g, sk, round(float(t[iL]),1), round(float(H[-1,0]),2), round(float(H[-1,1]),2), round(float(np.mean(r_p)),0), round(float(np.mean(ao_p)),1), round(float(np.mean(ap_p)),1)))

        if st >= 99_660_000_000 and cat in ('true_kill', 'timeout_win', 'timeout_draw', 'timeout_loss', 'loss_kill'):
            t2, S2, H2 = interp_20hz(t, S, H, int(d.get('stride', 2)))
            batch_items.append((cat, meta, t2, S2, H2))

    print('=== 1. FAIR STARTS (abeam + abeam_sw + headon): true_kill vs timeout_win ===')
    for cat in ('true_kill', 'timeout_win'):
        fs = fair_stats[cat]
        n = len(fs['final_t'])
        print()
        opps_d = dict(Counter(fs['opp']))
        sks_d = dict(Counter(fs['sk']))
        print(f'[{cat}] N={n}  opps={opps_d}  starts={sks_d}')
        for k in ('final_t', 'dmg_dealt', 'dmg_taken', 'min_r', 'n_merges', 'got_six_frac',
                  'dmg_sec', 'dmg_aa_mean', 'dmg_aa_min', 'dmg_lead_mean', 'dmg_dps_mean', 'dmg_tail_frac', 'dmg_mutual'):
            arr = np.array(fs[k])
            if len(arr):
                print(f'  {k:16s}: mean={arr.mean():7.3f}  med={np.median(arr):7.3f}  p25={np.percentile(arr,25):7.3f}  p75={np.percentile(arr,75):7.3f}')

    print()
    print('=== 2. TIMEOUT_WIN POST-LEAD ARCHETYPES (all aim-aspect replays) ===')
    nt = sum(to_archetypes.values())
    for arch, c in to_archetypes.most_common():
        print(f'  {arch:34s}: {c:4d} ({100*c/nt:5.1f}%)')
        for ex in to_examples[arch]:
            print(f'      ex: {ex[0]} opp={ex[1]} sk={ex[2]} t_lead={ex[3]}s hp={ex[4]}/{ex[5]} r_mean={ex[6]}m ata_o={ex[7]} ata_p={ex[8]}')
    print()
    print('  By opponent group:')
    for og, cnt in sorted(to_archetypes_by_opp.items(), key=lambda kv: -sum(kv[1].values())):
        s = sum(cnt.values())
        parts = ', '.join(f'{k[0]}:{100*v/s:.0f}%' for k, v in sorted(cnt.items()))
        print(f'    {og:8s} (N={s:3d}): {parts}')

    print()
    print('=== 3. EXACT REWARD DECOMPOSITION (P3 replays step >= 99.66B) ===')
    logged_vs_recon, decomp_sum, decomp_disc, decomp_postlead_disc, decomp_postlead_sum = batch_reward_decomp(batch_items)
    if logged_vs_recon:
        diffs = [abs(a - b) for _, a, b in logged_vs_recon]
        print(f'Reconstructed {len(logged_vs_recon)} replays. |logged - recon| med={np.median(diffs):.3f}, mean={np.mean(diffs):.3f}')
    keys = ['total', 'win_loss', 'p_kb', 'p_tw', 'p_draw', 'p_margin', 'damage_dealt', 'damage_taken',
            'wez_only', 'wez_both', 'lead_headon', 'six_taken', 'flee', 'p_phi', 'p_floor']
    c5 = ('true_kill', 'timeout_win', 'timeout_draw', 'timeout_loss', 'loss_kill')
    lbl_term = 'term'
    dash = '-'
    print()
    print('--- 3a. UNDISCOUNTED per-episode means ---')
    hdr = f'{lbl_term:14s}' + ''.join(f'{c:>13s}' for c in c5)
    print(hdr)
    for k in keys:
        row = f'{k:14s}'
        for c in c5:
            arr = decomp_sum[c][k]
            row += f'{np.mean(arr):+13.3f}' if arr else f'{dash:>13s}'
        print(row)
    print('Counts:', {c: len(decomp_sum[c]['total']) for c in c5})

    print()
    print('--- 3b. DISCOUNTED from t=0 (gamma=0.9995) ---')
    print(hdr)
    for k in keys:
        row = f'{k:14s}'
        for c in c5:
            arr = decomp_disc[c][k]
            row += f'{np.mean(arr):+13.3f}' if arr else f'{dash:>13s}'
        print(row)

    print()
    print('--- 3c. DISCOUNTED RETURN FROM t_lead (moment lead > 0.02, rem >= 2s) ---')
    c2 = ('true_kill', 'timeout_win')
    hdr2 = f'{lbl_term:14s}' + ''.join(f'{c:>13s}' for c in c2)
    print(hdr2)
    for k in keys:
        row = f'{k:14s}'
        for c in c2:
            arr = decomp_postlead_disc[c][k]
            row += f'{np.mean(arr):+13.3f}' if arr else f'{dash:>13s}'
        print(row)
    print('Post-lead counts:', {c: len(decomp_postlead_disc[c]['total']) for c in c2})

    print()
    print('--- 3d. UNDISCOUNTED RETURN FROM t_lead (moment lead > 0.02, rem >= 2s) ---')
    print(hdr2)
    for k in keys:
        row = f'{k:14s}'
        for c in c2:
            arr = decomp_postlead_sum[c][k]
            row += f'{np.mean(arr):+13.3f}' if arr else f'{dash:>13s}'
        print(row)

if __name__ == '__main__':
    main()
