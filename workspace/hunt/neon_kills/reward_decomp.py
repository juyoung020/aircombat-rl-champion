import json, math, os, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import torch
import yaml

sys.path.insert(0, 'C:/aircombat-rl-private/student')
sys.path.insert(0, 'C:/aircombat-rl-private/student/gpu')
os.environ['AIRCOMBAT_REWARD_PLUGIN'] = 'C:/aircombat-ab/hunt/reward_v105/plugin_v10.py'
os.environ['AIRCOMBAT_DAMAGE_MODE'] = 'aim_aspect'
os.environ['AIRCOMBAT_WEZ_ONLY_MODE'] = 'aim_aspect'
os.environ['AIRCOMBAT_SIX_MODE'] = 'aim_aspect'

from gpu import combat as C
from gpu import reward_t as RT
import my_network as MN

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
    return t, S, H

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

def main():
    w = yaml.safe_load(Path('C:/aircombat-ab/hunt/reward_v105/reward.yaml').read_text(encoding='utf-8'))
    print('Loaded weights:', w)
    files = sorted(Path('C:/aircombat-ab/hunt/s68/s68/replays').glob('ep_*.json'))
    batch_items = []
    for f in files:
        try:
            d = json.loads(f.read_text(encoding='utf-8'))
        except Exception:
            continue
        meta = d.get('meta', {})
        st = int(meta.get('step', 0))
        if st < 99_660_000_000:
            continue
        cat = classify_ep(meta)
        if cat not in ('true_kill', 'timeout_win', 'timeout_draw', 'timeout_loss', 'loss_kill'):
            continue
        frames = d.get('frames', [])
        if len(frames) < 10:
            continue
        t, S, H = reconstruct_S(d['cols'], frames)
        t2, S2, H2 = interp_20hz(t, S, H, int(d.get('stride', 2)))
        batch_items.append((cat, meta, t2, S2, H2, f.name))

    B = len(batch_items)
    T_max = max(len(x[2]) for x in batch_items)
    S_pad = np.zeros((T_max, B, 2, 9), dtype=np.float32)
    H_pad = np.ones((T_max, B, 2), dtype=np.float32)
    oc_pad = np.zeros((T_max, B), dtype=np.int64)
    lens = np.zeros(B, dtype=np.int64)
    oc_map = {'kill': C.KILL, 'died': C.DIED, 'mutual': C.MUTUAL, 'timeout': C.TIMEOUT}
    for b, (cat, meta, t2, S2, H2, fn) in enumerate(batch_items):
        L = len(t2)
        lens[b] = L
        S_pad[:L, b] = S2
        H_pad[:L, b] = H2
        S_pad[L:, b] = S2[-1]
        H_pad[L:, b] = H2[-1]
        oc_pad[L - 1, b] = oc_map.get(meta.get('outcome', ''), C.RUNNING)

    rw = RT.BatchReward(B, device='cpu', weights=w)
    rw.reset()
    RT.PLUGIN.DEBUG = True
    gamma = float(MN.GAMMA)

    base_keys = ('win_loss', 'damage_dealt', 'damage_taken', 'wez_only', 'wez_both', 'lead_headon', 'six_taken', 'flee')
    plug_keys = ('kb', 'tw', 'draw', 'margin', 'phi', 'floor')
    all_keys = ['total'] + list(base_keys) + ['p_' + k for k in plug_keys]

    step_vals = {k: np.zeros((T_max, B), dtype=np.float32) for k in all_keys}
    phi_val = np.zeros((T_max, B), dtype=np.float32)
    S_t = torch.from_numpy(S_pad)
    H_t = torch.from_numpy(H_pad)
    oc_t = torch.from_numpy(oc_pad)

    with torch.no_grad():
        for i in range(T_max):
            tot, terms = rw.step(S_t[i], H_t[i], outcome=oc_t[i])
            step_vals['total'][i] = tot.numpy()
            phi_val[i] = rw._pstate[:, 0].numpy()
            for k in base_keys:
                step_vals[k][i] = terms[k].numpy()
            for pk in plug_keys:
                step_vals['p_' + pk][i] = RT.PLUGIN.LAST[pk].numpy()

    decomp_sum = defaultdict(lambda: defaultdict(list))
    decomp_disc = defaultdict(lambda: defaultdict(list))
    post_disc = defaultdict(lambda: defaultdict(list))
    post_sum = defaultdict(lambda: defaultdict(list))
    phi_at_lead = defaultdict(list)
    phi_jump_at_lead = defaultdict(list)
    diffs = []
    # Also track how often flee timer gets close to 30s in timeout_win
    flee_max_run = defaultdict(list)
    for b, (cat, meta, t2, S2, H2, fn) in enumerate(batch_items):
        L = int(lens[b])
        pw = gamma ** np.arange(L, dtype=np.float64)
        tot_sum = float(step_vals['total'][:L, b].sum())
        diffs.append(abs(float(meta.get('reward', 0.0)) - tot_sum))
        for k in all_keys:
            arr = step_vals[k][:L, b].astype(np.float64)
            decomp_sum[cat][k].append(float(arr.sum()))
            decomp_disc[cat][k].append(float(np.dot(pw, arr)))
        li2 = np.where((H2[:, 0] - H2[:, 1]) > 0.02)[0]
        if len(li2) > 0 and L - li2[0] >= 40:
            i0 = int(li2[0])
            phi_at_lead[cat].append(float(phi_val[i0, b]))
            if i0 >= 1:
                phi_jump_at_lead[cat].append(float(phi_val[i0, b] - phi_val[i0-1, b]))
            pw2 = gamma ** np.arange(L - i0, dtype=np.float64)
            for k in all_keys:
                arr = step_vals[k][i0:L, b].astype(np.float64)
                post_disc[cat][k].append(float(np.dot(pw2, arr)))
                post_sum[cat][k].append(float(arr.sum()))
        # Measure professor 30s flee timer on this trajectory
        eng = C.look_batch(torch.from_numpy(S2[:L]))
        r = eng['r'][:, 0].numpy()
        rdot = eng['r_dot'][:, 0].numpy()
        ao = np.degrees(eng['ata'][:, 0].numpy())
        ap = np.degrees(eng['ata'][:, 1].numpy())
        fleeing = (r > 3000.0) & (rdot > 0.0) & (ao > 90.0) & (ap < 90.0)
        run_s = 0.0; gap_s = 0.0; max_run = 0.0
        for fl in fleeing:
            if fl:
                if run_s > 0 and gap_s > 0:
                    run_s += gap_s
                    gap_s = 0.0
                run_s += 0.05
                if run_s > max_run: max_run = run_s
            else:
                if run_s > 0:
                    gap_s += 0.05
                    if gap_s > 2.0:
                        run_s = 0.0; gap_s = 0.0
        flee_max_run[cat].append(max_run)

    print(f'Reconstructed B={B} P3 replays. |logged - recon| med={np.median(diffs):.3f} mean={np.mean(diffs):.3f}')
    c5 = ('true_kill', 'timeout_win', 'timeout_draw', 'timeout_loss', 'loss_kill')
    lbl = 'term'; dash = '-'
    hdr = f'{lbl:14s}' + ''.join(f'{c:>13s}' for c in c5)
    print()
    print('=== 1. UNDISCOUNTED per-episode mean (EXACT reward_v105 weights) ===')
    print(hdr)
    for k in all_keys:
        row = f'{k:14s}'
        for c in c5:
            a = decomp_sum[c][k]
            row += f'{np.mean(a):+13.3f}' if a else f'{dash:>13s}'
        print(row)
    print('Counts:', {c: len(decomp_sum[c]['total']) for c in c5})

    print()
    print('=== 2. DISCOUNTED from t=0 (gamma=0.9995) ===')
    print(hdr)
    for k in all_keys:
        row = f'{k:14s}'
        for c in c5:
            a = decomp_disc[c][k]
            row += f'{np.mean(a):+13.3f}' if a else f'{dash:>13s}'
        print(row)

    c2 = ('true_kill', 'timeout_win')
    hdr2 = f'{lbl:14s}' + ''.join(f'{c:>13s}' for c in c2)
    print()
    print('=== 3. DISCOUNTED RETURN FROM t_lead (lead > 0.02, rem >= 2s) ===')
    print(hdr2)
    for k in all_keys:
        row = f'{k:14s}'
        for c in c2:
            a = post_disc[c][k]
            row += f'{np.mean(a):+13.3f}' if a else f'{dash:>13s}'
        print(row)
    print('Post-lead counts:', {c: len(post_disc[c]['total']) for c in c2})
    print('Phi at t_lead:', {c: round(float(np.mean(phi_at_lead[c])), 3) for c in c2})
    print('Phi jump at crossing lead>0.02:', {c: round(float(np.mean(phi_jump_at_lead[c])), 3) for c in c2})

    print()
    print('=== 4. UNDISCOUNTED RETURN FROM t_lead ===')
    print(hdr2)
    for k in all_keys:
        row = f'{k:14s}'
        for c in c2:
            a = post_sum[c][k]
            row += f'{np.mean(a):+13.3f}' if a else f'{dash:>13s}'
        print(row)

    print()
    print('=== 5. PROFESSOR 30s FLEE TIMER MAX DURATION ===')
    for c in c5:
        a = np.array(flee_max_run[c])
        if len(a):
            print(f'  {c:13s} N={len(a):3d} | mean={a.mean():5.1f}s med={np.median(a):5.1f}s p75={np.percentile(a,75):5.1f}s p90={np.percentile(a,90):5.1f}s >15s:{100*np.mean(a>15):4.1f}% >25s:{100*np.mean(a>25):4.1f}%')

if __name__ == '__main__':
    main()
