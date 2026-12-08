import json, math, os, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

def classify_opp(opp_key):
    if not opp_key:
        return 'other'
    if opp_key.startswith('self@') or opp_key == 'self':
        return 'self'
    if opp_key in ('bt2', 'bt3', 'bt4'):
        return opp_key
    if opp_key.startswith('exp/') or opp_key.startswith('expsnap_'):
        return 'exp'
    if opp_key.startswith('rival_') or opp_key.startswith('rivals'):
        return 'rival'
    if opp_key == 'ace':
        return 'ace'
    return 'other'

def classify_ep(r):
    oc = r.get('outcome', '')
    oh = float(r.get('own_health', 1.0))
    ph = float(r.get('opp_health', 1.0))
    t = float(r.get('t', 0.0))
    lead = oh - ph
    if oc == 'mutual':
        return 'mutual'
    if oc == 'timeout':
        return 'timeout_draw'
    if oc == 'kill':
        if ph <= 1e-6:
            return 'true_kill'
        if t < 119.85:
            return 'opp_dq'
        if lead > 0.02 + 1e-6:
            return 'timeout_win'
        return 'small_draw_w'
    if oc == 'died':
        if oh <= 1e-6:
            return 'loss_kill'
        if t < 119.85:
            return 'loss_dq_or_flee'
        if lead < -0.02 - 1e-6:
            return 'timeout_loss'
        return 'small_draw_l'
    return oc

def analyze_episodes():
    p = Path('C:/aircombat-ab/hunt/s68/s68/episodes_0.jsonl')
    phases = {
        'P1_pre_killfirst (it24970-25700)': (96_550_000_000, 99_310_000_000),
        'P2_killfirst_lowH (it25701-25792)': (99_310_000_000, 99_660_000_000),
        'P3_recent_ent1.8 (it25793-now)': (99_660_000_000, 10**15),
    }
    stats = {k: Counter() for k in phases}
    by_opp_p3 = defaultdict(Counter)
    rew_by_cat_p2 = defaultdict(list)
    rew_by_cat_p3 = defaultdict(list)
    wez_by_cat_p3 = defaultdict(list)
    hp_by_cat_p3 = defaultdict(list)
    t_by_cat_p3 = defaultdict(list)
    total_lines = 0
    with p.open('r', encoding='utf-8') as fh:
        for line in fh:
            total_lines += 1
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            st = int(r.get('step', 0))
            if st < 96_550_000_000:
                continue
            cat = classify_ep(r)
            for pname, (lo, hi) in phases.items():
                if lo <= st < hi:
                    stats[pname][cat] += 1
                    if pname.startswith('P2'):
                        rew_by_cat_p2[cat].append(float(r.get('reward', 0.0)))
                    if pname.startswith('P3'):
                        og = classify_opp(r.get('opp_key', r.get('opponent', '')))
                        by_opp_p3[og][cat] += 1
                        rew_by_cat_p3[cat].append(float(r.get('reward', 0.0)))
                        wez_by_cat_p3[cat].append((float(r.get('wez_time', 0.0)), float(r.get('longest_track', 0.0)), float(r.get('first_wez') or -1.0)))
                        hp_by_cat_p3[cat].append((float(r.get('own_health', 1.0)), float(r.get('opp_health', 1.0))))
                        t_by_cat_p3[cat].append(float(r.get('t', 0.0)))
                    break

    print(f'=== EPISODES_0.JSONL (total lines {total_lines}) ===')
    cats = ['true_kill', 'opp_dq', 'timeout_win', 'small_draw_w', 'small_draw_l', 'timeout_draw', 'mutual', 'loss_kill', 'loss_dq_or_flee', 'timeout_loss']
    for pname, cnt in stats.items():
        n = sum(cnt.values())
        print()
        print(f'[{pname}] N={n}')
        if n == 0:
            continue
        for c in cats:
            v = cnt[c]
            if v:
                print(f'  {c:16s}: {v:6d} ({100*v/n:5.1f}%)')
        w_all = cnt['true_kill'] + cnt['opp_dq'] + cnt['timeout_win']
        k_all = cnt['true_kill'] + cnt['opp_dq']
        tw_v = cnt['timeout_win']
        d_all = cnt['small_draw_w'] + cnt['small_draw_l'] + cnt['timeout_draw'] + cnt['mutual']
        l_all = cnt['loss_kill'] + cnt['loss_dq_or_flee'] + cnt['timeout_loss']
        print(f'  SUMMARY: Win={100*w_all/n:.1f}% (Kill+DQ={100*k_all/n:.1f}%, TimeoutWin={100*tw_v/n:.1f}%) | Draw={100*d_all/n:.1f}% | Loss={100*l_all/n:.1f}%')

    print()
    print('--- P3 by opponent group ---')
    for og, cnt in sorted(by_opp_p3.items(), key=lambda kv: -sum(kv[1].values())):
        n = sum(cnt.values())
        tk = cnt['true_kill'] + cnt['opp_dq']
        tw = cnt['timeout_win']
        dr = cnt['small_draw_w'] + cnt['small_draw_l'] + cnt['timeout_draw'] + cnt['mutual']
        ls = cnt['loss_kill'] + cnt['loss_dq_or_flee'] + cnt['timeout_loss']
        tl = cnt['timeout_loss']
        kl = cnt['loss_kill']
        print(f'  {og:8s} N={n:5d} | Kill+DQ {100*tk/n:5.1f}% | TO_Win {100*tw/n:5.1f}% | Draw {100*dr/n:5.1f}% | Loss {100*ls/n:5.1f}% (TO_Loss {100*tl/n:4.1f}%, KillLoss {100*kl/n:4.1f}%)')

    print()
    print('--- P2 & P3 Reward (undiscounted total logged) by outcome ---')
    for label, d in [('P2_killfirst_lowH', rew_by_cat_p2), ('P3_recent_ent1.8', rew_by_cat_p3)]:
        print(f'  [{label}]')
        for c in ['true_kill', 'timeout_win', 'small_draw_w', 'timeout_draw', 'timeout_loss', 'loss_kill']:
            arr = np.array(d[c])
            if len(arr):
                print(f'    {c:14s} N={len(arr):5d} | mean={arr.mean():+.3f} med={np.median(arr):+.3f} p10={np.percentile(arr,10):+.3f} p90={np.percentile(arr,90):+.3f}')

    print()
    print('--- P3 WEZ & HP stats by outcome ---')
    for c in ['true_kill', 'timeout_win', 'timeout_draw', 'timeout_loss', 'loss_kill']:
        if not wez_by_cat_p3[c]:
            continue
        w = np.array(wez_by_cat_p3[c])
        h = np.array(hp_by_cat_p3[c])
        tt = np.array(t_by_cat_p3[c])
        fw = w[:,2][w[:,2] >= 0]
        fw_m = float(np.median(fw)) if len(fw) else -1.0
        print(f'  {c:13s} N={len(w):5d} | t_med={np.median(tt):5.1f}s | own_hp={h[:,0].mean():.2f} opp_hp={h[:,1].mean():.2f} lead={(h[:,0]-h[:,1]).mean():+.2f} | wez_t={w[:,0].mean():4.1f}s (med {np.median(w[:,0]):4.1f}s) | max_trk={w[:,1].mean():4.2f}s (med {np.median(w[:,1]):4.2f}s) | first_wez_med={fw_m:5.1f}s')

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

def compute_frame_geom(cols, frames):
    idx = {c: i for i, c in enumerate(cols)}
    F = np.asarray(frames, dtype=np.float64)
    t = F[:, idx['t']]
    dt = np.diff(t)
    dt_safe = np.where(dt > 1e-4, dt, 0.1)
    ox, oy, oh = F[:, idx['own_x']], F[:, idx['own_y']], F[:, idx['own_h']]
    px, py, ph = F[:, idx['opp_x']], F[:, idx['opp_y']], F[:, idx['opp_h']]
    othi, opsi = F[:, idx['own_theta']], F[:, idx['own_psi']]
    pthi, ppsi = F[:, idx['opp_theta']], F[:, idx['opp_psi']]
    ohp, php = F[:, idx['own_health']], F[:, idx['opp_health']]
    owe = F[:, idx['in_wez']] > 0.5
    pwe = F[:, idx['opp_in_wez']] > 0.5
    trk = F[:, idx['track_time']]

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
    ovx, ovy, ovz = grad(ox), grad(oy), grad(oh)
    pvx, pvy, pvz = grad(px), grad(py), grad(ph)
    ov = np.sqrt(ovx**2 + ovy**2 + ovz**2)
    pv = np.sqrt(pvx**2 + pvy**2 + pvz**2)

    onx, ony, onz = np.sin(opsi), np.cos(opsi), np.sin(othi)
    onorm = np.sqrt(onx**2 + ony**2 + onz**2)
    pnx, pny, pnz = np.sin(ppsi), np.cos(ppsi), np.sin(pthi)
    pnorm = np.sqrt(pnx**2 + pny**2 + pnz**2)

    dx, dy, dz = px - ox, py - oy, ph - oh
    r = np.sqrt(dx**2 + dy**2 + dz**2)
    rs = np.maximum(r, 1e-6)

    cos_ata_o = np.clip((dx*onx + dy*ony + dz*onz) / (rs * onorm), -1.0, 1.0)
    ata_o = np.degrees(np.arccos(cos_ata_o))
    cos_ata_p = np.clip((-dx*pnx - dy*pny - dz*pnz) / (rs * pnorm), -1.0, 1.0)
    ata_p = np.degrees(np.arccos(cos_ata_p))

    cos_aa_o = np.clip((dx*pnx + dy*pny + dz*pnz) / (rs * pnorm), -1.0, 1.0)
    aa_o = np.degrees(np.arccos(cos_aa_o))
    dvx, dvy, dvz = pvx - ovx, pvy - ovy, pvz - ovz
    r_dot = (dx*dvx + dy*dvy + dz*dvz) / rs
    tof = rs / 1000.0
    ax, ay, az = dx + dvx*tof, dy + dvy*tof, dz + dvz*tof
    anorm = np.maximum(np.sqrt(ax**2 + ay**2 + az**2), 1e-6)
    cos_lead_o = np.clip((ax*onx + ay*ony + az*onz) / (anorm * onorm), -1.0, 1.0)
    lead_o = np.degrees(np.arccos(cos_lead_o))

    f_aspect = 0.15 + 0.85 * np.maximum(0.0, cos_aa_o)
    dps = np.maximum(0.0, 1.0 - lead_o / 30.0) * f_aspect

    return dict(t=t, r=r, r_dot=r_dot, ata_o=ata_o, ata_p=ata_p, aa_o=aa_o, lead_o=lead_o,
                dps=dps, f_aspect=f_aspect, ohp=ohp, php=php, owe=owe, pwe=pwe, trk=trk,
                ov_kt=ov/0.514444, pv_kt=pv/0.514444, oh_ft=oh/0.3048, ph_ft=ph/0.3048)

def analyze_replays():
    files = sorted(Path('C:/aircombat-ab/hunt/s68/s68/replays').glob('ep_*.json'))
    print()
    print(f'=== REPLAYS (total files {len(files)}) ===')
    by_sk = defaultdict(Counter)
    by_sk_kf = defaultdict(Counter)
    wez_stats = defaultdict(lambda: defaultdict(list))
    post_lead = defaultdict(lambda: defaultdict(list))
    first_hit_stats = defaultdict(list)
    n_aim = 0
    n_kf = 0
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
        if len(frames) < 5:
            continue
        n_aim += 1
        is_kf = st >= 99_310_000_000
        if is_kf:
            n_kf += 1
        sk = start_kind(cols, frames[0])
        cat = classify_ep(meta)
        by_sk[sk][cat] += 1
        if is_kf:
            by_sk_kf[sk][cat] += 1

        if cat not in ('true_kill', 'timeout_win', 'timeout_draw', 'timeout_loss', 'loss_kill'):
            continue
        g = compute_frame_geom(cols, frames)
        t, r, ata_o, ata_p, aa_o, lead_o, dps = g['t'], g['r'], g['ata_o'], g['ata_p'], g['aa_o'], g['lead_o'], g['dps']
        ohp, php, owe, pwe, trk = g['ohp'], g['php'], g['owe'], g['pwe'], g['trk']

        wez_idx = np.where(owe)[0]
        dmg_idx = np.where(owe & (trk >= 1.0))[0]
        entries = np.where(np.diff(np.r_[0, owe.astype(int)]) == 1)[0]
        exits = np.where(np.diff(np.r_[owe.astype(int), 0]) == -1)[0]
        n_wez_ep = len(entries)
        n_locked_ep = 0
        for a, b in zip(entries, exits):
            if np.max(trk[a:b+1]) >= 1.0:
                n_locked_ep += 1
        wez_stats[cat]['n_wez_ep'].append(n_wez_ep)
        wez_stats[cat]['n_locked_ep'].append(n_locked_ep)
        wez_stats[cat]['total_dmg_dealt'].append(1.0 - float(php[-1]))
        wez_stats[cat]['total_dmg_taken'].append(1.0 - float(ohp[-1]))
        wez_stats[cat]['final_t'].append(float(t[-1]))
        if len(wez_idx):
            wez_stats[cat]['wez_lead'].extend(lead_o[wez_idx].tolist())
            wez_stats[cat]['wez_aa'].extend(aa_o[wez_idx].tolist())
            wez_stats[cat]['wez_dps'].extend(dps[wez_idx].tolist())
            wez_stats[cat]['wez_r'].extend(r[wez_idx].tolist())
            wez_stats[cat]['wez_mutual'].append(float(np.mean(pwe[wez_idx])))
            wez_stats[cat]['wez_lock_frac'].append(float(np.mean(trk[wez_idx] >= 1.0)))
        if len(dmg_idx):
            wez_stats[cat]['dmg_lead'].extend(lead_o[dmg_idx].tolist())
            wez_stats[cat]['dmg_aa'].extend(aa_o[dmg_idx].tolist())
            wez_stats[cat]['dmg_dps'].extend(dps[dmg_idx].tolist())
            wez_stats[cat]['dmg_r'].extend(r[dmg_idx].tolist())
            wez_stats[cat]['dmg_mutual'].append(float(np.mean(pwe[dmg_idx])))
            i0 = dmg_idx[0]
            first_hit_stats[cat].append((float(t[i0]), float(r[i0]), float(aa_o[i0]), float(lead_o[i0]), float(dps[i0]), int(pwe[i0])))

        lead_arr = ohp - php
        li = np.where(lead_arr > 0.02)[0]
        if len(li) > 0:
            iL = li[0]
            if t[-1] - t[iL] >= 3.0:
                sl = slice(iL, len(t))
                r_p = r[sl]; ao_p = ata_o[sl]; ap_p = ata_p[sl]; aa_p = aa_o[sl]
                rd_p = g['r_dot'][sl]; ov_p = g['ov_kt'][sl]; owe_p = owe[sl]
                post_lead[cat]['t_lead'].append(float(t[iL]))
                post_lead[cat]['rem_s'].append(float(t[-1] - t[iL]))
                post_lead[cat]['r_mean'].append(float(np.mean(r_p)))
                post_lead[cat]['r_max'].append(float(np.max(r_p)))
                post_lead[cat]['frac_r_lt1500'].append(float(np.mean(r_p < 1500)))
                post_lead[cat]['frac_r_1500_3000'].append(float(np.mean((r_p >= 1500) & (r_p < 3000))))
                post_lead[cat]['frac_r_gt3000'].append(float(np.mean(r_p >= 3000)))
                post_lead[cat]['frac_r_gt5000'].append(float(np.mean(r_p >= 5000)))
                post_lead[cat]['ata_o_mean'].append(float(np.mean(ao_p)))
                post_lead[cat]['ata_p_mean'].append(float(np.mean(ap_p)))
                post_lead[cat]['frac_away_gt90'].append(float(np.mean(ao_p > 90)))
                post_lead[cat]['frac_offensive'].append(float(np.mean((ao_p < 60) & (aa_p < 60) & (r_p < 3500))))
                post_lead[cat]['frac_tail_wez'].append(float(np.mean((ao_p < 30) & (aa_p < 60) & (r_p < 1500))))
                post_lead[cat]['frac_wez'].append(float(np.mean(owe_p)))
                post_lead[cat]['frac_headon_zone'].append(float(np.mean((r_p < 4000) & (ao_p < 45) & (ap_p < 45))))
                post_lead[cat]['ov_kt_mean'].append(float(np.mean(ov_p)))
                post_lead[cat]['rdot_mean'].append(float(np.mean(rd_p)))
                post_lead[cat]['dmg_after_lead'].append(float(php[iL] - php[-1]))
                post_lead[cat]['wez_entries_after'].append(int(np.sum(np.diff(np.r_[0, owe_p.astype(int)]) == 1)))
                dphp = np.where(np.diff(php) < -1e-5)[0]
                post_lead[cat]['t_last_dmg'].append(float(t[dphp[-1]+1]) if len(dphp) else -1.0)

    print(f'Aim-aspect replays: {n_aim} (Kill-first era >=99.31B: {n_kf})')
    for title, tbl in [('all aim-aspect era', by_sk), ('kill-first era >=99.31B', by_sk_kf)]:
        print()
        print(f'--- Replays by Start Kind ({title}) ---')
        for sk in ['abeam', 'abeam_sw', 'chase', 'chase_sw', 'headon', 'board', 'other']:
            cnt = tbl[sk]
            n = sum(cnt.values())
            if n == 0:
                continue
            tk = cnt['true_kill'] + cnt['opp_dq']
            tw = cnt['timeout_win']
            dr = cnt['small_draw_w'] + cnt['small_draw_l'] + cnt['timeout_draw'] + cnt['mutual']
            ls = cnt['loss_kill'] + cnt['loss_dq_or_flee'] + cnt['timeout_loss']
            print(f'  {sk:10s} N={n:4d} | Kill+DQ {100*tk/n:5.1f}% | TO_Win {100*tw/n:5.1f}% | Draw {100*dr/n:5.1f}% | Loss {100*ls/n:5.1f}%')

    print()
    print('--- WEZ & Firing Quality: true_kill vs timeout_win ---')
    for cat in ['true_kill', 'timeout_win', 'timeout_draw', 'loss_kill']:
        ws = wez_stats[cat]
        n_ep = len(ws['n_wez_ep'])
        if not n_ep:
            continue
        ft_m = np.median(ws['final_t'])
        dd_m = np.mean(ws['total_dmg_dealt'])
        dt_m = np.mean(ws['total_dmg_taken'])
        print()
        print(f'  [{cat}] replays={n_ep} | final_t_med={ft_m:.1f}s | dmg_dealt={dd_m:.2f} dmg_taken={dt_m:.2f}')
        nw = np.mean(ws['n_wez_ep'])
        nl = np.mean(ws['n_locked_ep'])
        lf = 100*np.mean(ws['wez_lock_frac']) if ws['wez_lock_frac'] else 0.0
        mu = 100*np.mean(ws['wez_mutual']) if ws['wez_mutual'] else 0.0
        print(f'    WEZ entries/ep={nw:.2f} | locked(>=1s)/ep={nl:.2f} | lock_frame_frac={lf:.1f}% | mutual_in_wez={mu:.1f}%')
        if ws['wez_lead']:
            wl, wa, wd, wr = np.array(ws['wez_lead']), np.array(ws['wez_aa']), np.array(ws['wez_dps']), np.array(ws['wez_r'])
            print(f'    ALL WEZ frames ({len(wl)}): lead_err mean={wl.mean():.1f}deg med={np.median(wl):.1f}deg | AA mean={wa.mean():.1f}deg med={np.median(wa):.1f}deg (<45: {100*np.mean(wa<45):.1f}%, >90: {100*np.mean(wa>90):.1f}%) | DPS mean={wd.mean():.3f} med={np.median(wd):.3f} | r_mean={wr.mean():.0f}m')
        if ws['dmg_lead']:
            dl, da, dd, dr_ = np.array(ws['dmg_lead']), np.array(ws['dmg_aa']), np.array(ws['dmg_dps']), np.array(ws['dmg_r'])
            dm = 100*np.mean(ws['dmg_mutual'])
            print(f'    DAMAGING frames (trk>=1s, {len(dl)}): lead_err mean={dl.mean():.1f}deg med={np.median(dl):.1f}deg | AA mean={da.mean():.1f}deg med={np.median(da):.1f}deg (<45: {100*np.mean(da<45):.1f}%, >90: {100*np.mean(da>90):.1f}%) | DPS mean={dd.mean():.3f} med={np.median(dd):.3f} | mutual={dm:.1f}%')
        if first_hit_stats[cat]:
            fh = np.array(first_hit_stats[cat])
            print(f'    FIRST HIT ({len(fh)}): t_med={np.median(fh[:,0]):.1f}s | r_med={np.median(fh[:,1]):.0f}m | AA_med={np.median(fh[:,2]):.1f}deg (>90: {100*np.mean(fh[:,2]>90):.1f}%) | lead_med={np.median(fh[:,3]):.1f}deg | DPS_med={np.median(fh[:,4]):.3f} | mutual={100*np.mean(fh[:,5]):.1f}%')

    print()
    print('--- Behavior AFTER Taking HP Lead (own_hp - opp_hp > 0.02, rem >= 3s) ---')
    for cat in ['true_kill', 'timeout_win']:
        pl = post_lead[cat]
        n = len(pl['t_lead'])
        if not n:
            continue
        print()
        print(f'  [{cat}] N={n}')
        for k in ['t_lead', 't_last_dmg', 'rem_s', 'dmg_after_lead', 'wez_entries_after',
                  'r_mean', 'r_max', 'frac_r_lt1500', 'frac_r_1500_3000', 'frac_r_gt3000', 'frac_r_gt5000',
                  'ata_o_mean', 'ata_p_mean', 'frac_away_gt90', 'frac_offensive', 'frac_tail_wez', 'frac_wez', 'frac_headon_zone', 'ov_kt_mean', 'rdot_mean']:
            arr = np.array(pl[k])
            print(f'    {k:18s}: mean={arr.mean():8.3f}  med={np.median(arr):8.3f}  p75={np.percentile(arr,75):8.3f}')

if __name__ == '__main__':
    analyze_episodes()
    analyze_replays()
