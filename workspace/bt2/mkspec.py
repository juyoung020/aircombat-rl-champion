import json, sys
name, opps, start = sys.argv[1], sys.argv[2].split(","), json.loads(sys.argv[3])
sig = dict(t_dive=0.8, b_dive=7, b_far=5, phi_ret=2.5, floor_tgt=35, m_span=30, r_dive=400, r_bottom=250, k_h=6, tau=0.25, w_h=0.3, v0=1.5, v_in=3, gain=0.6)
lo = dict(t_dive=7, b_dive=10, b_far=40, phi_ret=112, floor_tgt=19040, m_span=60, r_dive=4000, r_bottom=0, k_h=4, tau=0, w_h=0.2, v0=-4, v_in=466, gain=1.5)
hi = dict(t_dive=17, b_dive=90, b_far=90, phi_ret=131, floor_tgt=19400, m_span=400, r_dive=8000, r_bottom=2500, k_h=60, tau=2.0, w_h=4, v0=12, v_in=486, gain=8)
base = dict(v_in=477.0, t_dive=11.07, b_dive=83.0, b_far=75.9, phi_ret=119.9, gain=4.6, floor_tgt=19064, m_span=191, r_dive=6311, r_bottom=1531, k_h=20.7, tau=0.34, w_h=0.96, v0=2.35)
base.update(start)
spec = dict(opps=opps, fixed={"module": "bt12", "tactic": "dive_h", "h_floor": float(start.get("floor", 19150))}, lam=10, mu=3,
            space={"h_" + k: [base[k], sig[k], lo[k], hi[k]] for k in sig})
json.dump(spec, open(name, "w", encoding="utf-8"), ensure_ascii=False)
print(name, opps)
