// 실험 탭 "신경망" 칸 (12-01) -- 재생 중인 판의 스텝마다 우리 (빨강) 정책망 안: 출력 분포 · 입력 기여 (Captum) · 1 · 2 층 활성 · 결정을 민 뉴런 · SAE 특징.
// 판을 열면 그 판 전체 스텝을 한 번에 받고 (`/api/sim_nn?all=1`, `interp_net.game_report`), 재생하며 지금 스텝을 그린다.
// `sim.js` 의 draw 가 `window.__simNow` = {id, k, f, n, playing} 를 적는다.
import { OBS_KO } from "/obs_ko.js";
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const S = { game: null, gkey: "", loading: "", f: -1, which: "h", el: null, pre: false };

function b64(s, Ty) {
  const bin = atob(s), u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  return new Ty(u.buffer);
}

function f16(s) {
  // float16 -> float32
  const h = b64(s, Uint16Array), out = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const x = h[i], sg = x & 0x8000 ? -1 : 1, e = (x >> 10) & 0x1f, m = x & 0x3ff;
    out[i] = sg * (e === 0 ? m * 2 ** -24 : e === 31 ? (m ? NaN : Infinity) : (1 + m / 1024) * 2 ** (e - 15));
  }
  return out;
}

async function loadGame(now) {
  const key = `${now.id}:${now.k}`;
  if (S.loading === key) return;
  S.loading = key;
  $("sim-nn-status").textContent = `#${Number(now.id)}${now.k ? "-" + now.k : ""} 판 전체 스텝의 신경망을 계산하는 중... (처음 여는 판은 기록대로 다시 밟느라 10 ~ 60 초)`;
  try {
    const r = await fetch(`/api/sim_nn?id=${encodeURIComponent(now.id)}&k=${now.k}&all=1`);
    const d = await r.json();
    if (d.error) throw new Error(d.error);
    const T = d.T, nf = d.nf;
    S.game = {
      d, T, nf, h1: b64(d.h1, Int8Array), h2: b64(d.h2, Int8Array), a1: d.a1 ? b64(d.a1, Int8Array) : null, a2: d.a2 ? b64(d.a2, Int8Array) : null, ph: b64(d.ph, Uint8Array), pv: b64(d.pv, Uint8Array),
      ch: b64(d.ch, Int16Array), sp: f16(d.sp), igh: f16(d.ig_h), igv: f16(d.ig_v), obs: f16(d.obs), obz: f16(d.obs_z),
      top: b64(d.top, Int16Array), topc: f16(d.topc),
      sae_i: d.sae_i ? b64(d.sae_i, Int16Array) : null, sae_v: d.sae_v ? f16(d.sae_v) : null,
    };
    // 판 내내 같은 부호로 포화된 뉴런 (|tanh| > 0.95) -- 화면에서 흐리게
    for (const nm of ["h1", "h2"]) {
      const h = S.game[nm], fix = new Uint8Array(512).fill(1);
      for (let j = 0; j < 512; j++) {
        const s0 = Math.sign(h[j]);
        for (let t = 0; t < T; t++) { const v = h[t * 512 + j]; if (Math.abs(v) < 121 || Math.sign(v) !== s0) { fix[j] = 0; break; } }
      }
      S.game[nm + "fix"] = fix;
    }
    S.gkey = key;
    S.f = -1;
    $("sim-nn-status").textContent = "";
    build();
  } catch (e) {
    $("sim-nn-status").textContent = `못 했어요: ${e.message}`;
  } finally {
    S.loading = "";
  }
}

function canvas(w, h) {
  const d = window.devicePixelRatio || 1, cv = document.createElement("canvas");
  cv.width = w * d; cv.height = h * d; cv.style.width = w + "px"; cv.style.height = h + "px";
  const g = cv.getContext("2d");
  g.setTransform(d, 0, 0, d, 0, 0);
  return [cv, g];
}

function build() {
  // 판이 바뀌면 칸 뼈대를 한 번 만든다 -- 스텝마다는 `frame` 이 안만 다시 그린다
  const G = S.game, d = G.d, el = $("sim-nn-body");
  el.innerHTML = "";
  const head = document.createElement("div"); head.className = "sim-rep-sum"; el.appendChild(head);
  const out = document.createElement("div");
  Object.assign(out.style, { display: "flex", gap: "10px", flexWrap: "wrap" });
  const mk = (lab, w, h) => {
    const wrap = document.createElement("div"); wrap.className = "hint"; wrap.textContent = lab;
    wrap.appendChild(document.createElement("br"));
    const [cv, g] = canvas(w, h); wrap.appendChild(cv); out.appendChild(wrap); return g;
  };
  const gh = mk("기수 명령 확률 (도, 노랑 = 고른 칸)", 230, 60), gv = mk("속도 명령 확률 (kt, 노랑 = 평균)", 230, 60);
  el.appendChild(out);
  const bar = document.createElement("div");
  bar.className = "hint";
  bar.innerHTML = `입력 기여 (Captum Integrated Gradients, 평균 상태 대비) -- <button type="button" data-w="h">고른 기수 근거</button> `
    + `<button type="button" data-w="v">속도 근거</button> · 빨강 = 그 결정 쪽으로 민 칸, 파랑 = 반대 · 괄호 = 원시값 (정규화 z)`;
  bar.querySelectorAll("button").forEach(b => { b.onclick = () => { S.which = b.dataset.w; S.f = -1; }; });
  el.appendChild(bar);
  const att = document.createElement("div"); el.appendChild(att);
  const neu = document.createElement("div"); neu.className = "hint"; el.appendChild(neu);
  const pair = document.createElement("div");
  Object.assign(pair.style, { display: "flex", gap: "10px", flexWrap: "wrap" });
  const strip = lab => {
    const w = document.createElement("div"); w.className = "hint"; w.textContent = lab;
    w.appendChild(document.createElement("br"));
    const [cv, g] = canvas(32 * 7, 16 * 7); cv.title = "뉴런 활성 (tanh): 빨강 +1 · 파랑 -1, 왼쪽 위부터 0 번"; w.appendChild(cv); pair.appendChild(w); return g;
  };
  const g1 = strip("1 층 512"), g2 = strip("2 층 512");
  const mode = document.createElement("div");
  mode.className = "hint";
  mode.innerHTML = `<button type="button" data-p="0">tanh 뒤 (실제 출력)</button> <button type="button" data-p="1">tanh 앞 (얼마나 세게, +-16 눈금)</button>`
    + ` · 노란 테두리 = 이번 스텝에 부호가 바뀐 뉴런 · 흐림 = 이 판 내내 같은 쪽으로 포화 (안 바뀜)`;
  mode.querySelectorAll("button").forEach(b => { b.onclick = () => { S.pre = b.dataset.p === "1"; S.f = -1; }; });
  el.appendChild(pair);
  el.appendChild(mode);
  const sae = document.createElement("div"); sae.className = "hint"; el.appendChild(sae);
  S.el = { head, gh, gv, att, neu, g1, g2, sae, bar, mode };
}

function drawBars(g, w, h, vals, pick, col, lo, hi) {
  g.fillStyle = "#0b0e12"; g.fillRect(0, 0, w, h);
  let mx = 1e-6;
  for (const v of vals) mx = Math.max(mx, v);
  const bw = w / vals.length;
  vals.forEach((v, i) => {
    const bh = (v / mx) * (h - 14);
    g.fillStyle = i === pick ? "#fde047" : col;
    g.fillRect(i * bw, h - 12 - bh, Math.max(1, bw - 0.3), bh);
  });
  g.fillStyle = "#94a3b8"; g.font = "9px Segoe UI, sans-serif";
  g.fillText(String(lo), 1, h - 2); g.fillText(String(hi), w - 18, h - 2); g.fillText("0", w / 2 - 2, h - 2);
}

function drawStrip(g, arr, off, post, prevOff, fix) {
  // arr = 이번에 그릴 값 (tanh 뒤 또는 앞, int8), post = tanh 뒤 (부호 바뀜 판단), fix = 판 내내 고정
  const cs = 7;
  g.clearRect(0, 0, 32 * cs, 16 * cs);
  for (let i = 0; i < 512; i++) {
    const t = Math.max(-1, Math.min(1, arr[off + i] / 127));
    const c = t >= 0 ? [40 + 208 * t, 44 + 69 * t, 52 + 61 * t] : [40, 44 - 121 * t, 52 - 198 * t];
    const x = (i % 32) * cs, y = Math.floor(i / 32) * cs;
    g.globalAlpha = fix && fix[i] ? 0.25 : 1;
    g.fillStyle = `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`;
    g.fillRect(x, y, cs - 1, cs - 1);
    g.globalAlpha = 1;
    if (prevOff >= 0 && Math.sign(post[off + i]) !== Math.sign(post[prevOff + i])) {
      g.strokeStyle = "#fde047"; g.lineWidth = 1.2; g.strokeRect(x + 0.6, y + 0.6, cs - 2.2, cs - 2.2);
    }
  }
}

function frame(f) {
  const G = S.game, d = G.d, E = S.el;
  if (!G || !E) return;
  f = Math.max(0, Math.min(G.T - 1, f));
  if (f === S.f) return;
  S.f = f;
  const nh = d.nh, nv = d.nv, nf = G.nf;
  const ph = Array.from(G.ph.subarray(f * nh, f * nh + nh)), pv = Array.from(G.pv.subarray(f * nv, f * nv + nv));
  const ch = G.ch[f], hd = d.hd_grid[ch], sp = G.sp[f];
  let vbest = 0;
  for (let i = 1; i < nv; i++) if (Math.abs(d.sp_grid[i] - sp) < Math.abs(d.sp_grid[vbest] - sp)) vbest = i;
  const rec = d.rec_hd ? d.rec_hd[f] : null;
  E.head.innerHTML = `<b>${esc(d.model)}</b> · #${Number(d.id)}${d.k ? "-" + d.k : ""} · ${(f * 0.05).toFixed(2)} 초 (스텝 ${f + 1} / ${G.T})`
    + ` -- 고른 기수 <b>${hd >= 0 ? "+" : ""}${hd.toFixed(1)} 도</b> (확률 ${Math.round(ph[ch] / 2.55)} %) · 속도 <b>${sp >= 0 ? "+" : ""}${sp.toFixed(1)} kt</b>`
    + (rec !== null ? ` · 기록 ${rec >= 0 ? "+" : ""}${rec}` : "")
    + `<br><span class="hint">복원 확인: 망이 고른 기수 = 기록된 기수 명령인 스텝 ${Math.round(d.match * 100)} %</span>`
    + spawnLine(G, f)
    + (d.drift > 1 ? ` <span class="warn">되밟기 오차 ${d.drift} m</span>` : "");
  drawBars(E.gh, 230, 60, ph, ch, "#f87171", d.hd_grid[0], d.hd_grid[nh - 1]);
  drawBars(E.gv, 230, 60, pv, vbest, "#60a5fa", d.sp_grid[0], d.sp_grid[nv - 1]);
  const ig = (S.which === "h" ? G.igh : G.igv).subarray(f * nf, f * nf + nf);
  E.bar.querySelectorAll("button").forEach(b => { b.style.outline = b.dataset.w === S.which ? "2px solid #fde047" : ""; });
  const order = Array.from(ig, (v, i) => [Math.abs(v), i]).sort((a, b) => b[0] - a[0]).slice(0, 14).map(x => x[1]);
  let mx = 1e-6;
  for (const i of order) mx = Math.max(mx, Math.abs(ig[i]));
  E.att.innerHTML = order.map(i => {
    const v = ig[i];
    const ko = OBS_KO[d.names[i]] || "";
    return `<div style="display:flex;align-items:center;gap:6px;font-size:11px" title="${esc(ko)}"><span style="min-width:150px;font-family:monospace">${esc(d.names[i])}</span>`
      + `<span style="display:inline-block;height:9px;width:${Math.round(120 * Math.abs(v) / mx)}px;background:${v >= 0 ? "#f87171" : "#60a5fa"}"></span>`
      + `<span class="hint">${v >= 0 ? "+" : ""}${v.toFixed(2)} (${G.obs[f * nf + i].toFixed(3)} · z ${G.obz[f * nf + i].toFixed(2)}) ${esc(ko)}</span></div>`;
  }).join("");
  const tops = [];
  for (let j = 0; j < 8; j++) tops.push([G.top[f * 8 + j], G.topc[f * 8 + j]]);
  E.neu.innerHTML = "고른 기수를 가장 크게 민 (+) · 막은 (-) 2 층 뉴런: "
    + tops.map(([n, c]) => `<b style="color:${c >= 0 ? "#f87171" : "#60a5fa"}">#${n}</b> ${c >= 0 ? "+" : ""}${c.toFixed(2)}`).join(" · ");
  const pv_ = f > 0 ? (f - 1) * 512 : -1;
  const pre = S.pre && G.a1;
  E.mode.querySelectorAll("button").forEach(b => { b.style.outline = (b.dataset.p === "1") === !!pre ? "2px solid #fde047" : ""; });
  drawStrip(E.g1, pre ? G.a1 : G.h1, f * 512, G.h1, pv_, G.h1fix);
  drawStrip(E.g2, pre ? G.a2 : G.h2, f * 512, G.h2, pv_, G.h2fix);
  if (G.sae_i) {
    const k = d.sae_k, items = [];
    for (let j = 0; j < k; j++) {
      const v = G.sae_v[f * k + j];
      if (v > 0) items.push(`<b>#${G.sae_i[f * k + j]}</b> ${v.toFixed(2)} ${esc(d.sae_labels[G.sae_i[f * k + j]] || "")}`);
    }
    E.sae.innerHTML = "SAE 특징 (2 층을 쪼갠 특징, 켜진 것 큰 순): " + (items.join(" · ") || "없음");
  } else {
    E.sae.textContent = "";
  }
}

const SP_KO = ["나란히서", "나란히동", "쫓음", "쫓김", "정면", "그 외"];
const pct = (v, k = 1) => `${(100 * v).toFixed(k)} %`;

function spawnLine(G, f) {
  // 판 13 (출발 7 칸, 12-02) -- 이 판 출발 · 이번 스텝 기수 근거 중 출발 칸 몫 · 판 전체 "지우면 / 바꾸면 기수가 바뀌는 스텝"
  const d = G.d, i0 = d.names.indexOf("spawn_abeam_w");
  if (i0 < 0) return "";
  const nf = G.nf, row = f * nf;
  let c = 0;
  for (let j = 1; j < 6; j++) if (G.obs[row + i0 + j] > G.obs[row + i0 + c]) c = j;
  let tot = 0, sp = 0;
  for (let j = 0; j < nf; j++) { if (d.keep && !d.keep[j]) continue; const a = Math.abs(G.igh[row + j]); tot += a; if (j >= i0 && j < i0 + 7) sp += a; }
  const r = d.spawn;
  return `<br><span class="hint">출발 <b>${SP_KO[c]}</b>${G.obs[row + i0 + 6] ? (G.obs[row + i0 + 6] > 0 ? " (상대 오른쪽)" : " (상대 왼쪽)") : ""}`
    + ` · 이번 스텝 기수 근거 중 출발 7 칸 몫 <b>${tot > 0 ? pct(sp / tot) : "-"}</b>`
    + (r ? ` · 이 판 전체: 출발 칸을 지우면 기수가 바뀌는 스텝 <b>${pct(r.zero)}</b>, 다른 출발로 바꾸면 <b>${pct(r.swap)}</b> (평균 ${r.dhd.toFixed(1)} 도 · 속도 ${r.dv.toFixed(1)} kt)` : "")
    + `</span>`;
}

async function loadSpawnRef() {
  // 학습 따라 출발 칸 참조 (`tools_v11/spawn_ref.py loop` -> /api/sim_spawn_ref) -- 같은 잣대 입력 (대회 다섯 출발 실제 판) 으로 스냅샷마다
  const el = $("sim-nn-spawn");
  if (!el) return;
  try {
    const rows = (await (await fetch("/api/sim_spawn_ref")).json()).rows || [];
    if (!rows.length) { el.innerHTML = "출발 칸 참조 (학습 따라): 아직 판 13 스냅샷이 없어요"; return; }
    const W = 300, H = 90, P = 22;
    const its = rows.map(r => r.it), x0 = Math.min(...its), x1 = Math.max(...its, x0 + 1);
    const X = it => P + (W - P - 4) * (it - x0) / (x1 - x0);
    const ser = [["zero", "#f87171", "지우면 기수 바뀜"], ["swap", "#fbbf24", "바꾸면 기수 바뀜"], ["ig", "#60a5fa", "기수 근거 중 출발 칸 몫"]];
    let mx = 0.02;
    for (const r of rows) for (const [k] of ser) mx = Math.max(mx, r[k] || 0);
    const Y = v => H - 14 - (H - 22) * v / mx;
    const lines = ser.map(([k, col]) => `<polyline fill="none" stroke="${col}" stroke-width="1.6" points="${rows.map(r => `${X(r.it).toFixed(1)},${Y(r[k] || 0).toFixed(1)}`).join(" ")}"/>`).join("");
    const last = rows[rows.length - 1];
    const per = Object.entries(last.per || {}).map(([k, v]) => `${k} ${pct(v, 0)}`).join(" · ");
    el.innerHTML = `<div><b>출발 칸 참조 (학습 따라)</b> -- 같은 입력 묶음 (대회 다섯 출발 실제 판 ${last.n.toLocaleString()} 스텝) 으로 스냅샷마다 잼`
      + `<svg width="${W}" height="${H}" style="display:block;background:#0b0e12;margin:3px 0">`
      + `<text x="2" y="10" fill="#94a3b8" font-size="9">${pct(mx, 0)}</text><text x="2" y="${H - 14}" fill="#94a3b8" font-size="9">0</text>`
      + `<text x="${P}" y="${H - 2}" fill="#94a3b8" font-size="9">이터 ${x0.toLocaleString()}</text><text x="${W - 70}" y="${H - 2}" fill="#94a3b8" font-size="9">${x1.toLocaleString()}</text>`
      + lines + `</svg>`
      + ser.map(([k, col, lab]) => `<span style="color:${col}">■</span> ${lab} <b>${pct(last[k] || 0)}</b>`).join(" · ")
      + ` · 첫 층 가중치 (출발 칸 / 나머지 중앙값) <b>${(last.w || 0).toFixed(2)}</b>`
      + (per ? `<br>출발별 "바꾸면 기수 바뀜" (이터 ${last.it.toLocaleString()}): ${per}` : "") + `</div>`;
  } catch (e) {
    el.textContent = `출발 칸 참조: 못 읽었어요 (${e.message})`;
  }
}

function place() {
  // 재생하며 보게 위로 -- 넓은 화면은 오른쪽 열 맨 위 (지도 옆), 좁은 화면 (900 px 아래, 오른쪽 열이 아래 시트) 은 재생 막대 바로 아래
  const host = $("sim-nn"), side = $("sim-side"), status = $("sim-status");
  if (!host || !side || !status) return;
  if (window.matchMedia("(max-width: 900px)").matches) {
    if (host.previousElementSibling !== status) status.after(host);
  } else {
    const anchor = side.querySelector(".sim-sheet-h");
    if (host.parentElement !== side || host.previousElementSibling !== anchor) (anchor ? anchor.after(host) : side.prepend(host));
  }
}

function setup() {
  const host = $("sim-nn");
  if (!host || host.dataset.ready) return;
  host.dataset.ready = "1";
  place();
  window.addEventListener("resize", place);
  $("sim-nn-go").onclick = () => { const now = window.__simNow; if (now) { S.gkey = ""; loadGame(now); } };
  // 결정은 20 Hz (0.05 초 스텝) -- 화면 갱신 (requestAnimationFrame) 마다 보고 스텝이 바뀌면 그린다.  1 배속이면 스텝 하나도 안 건너뛴다
  const loop = () => {
    const now = window.__simNow;
    if (now && !host.hidden && $("sim-nn-auto").checked) {
      const key = `${now.id}:${now.k}`;
      if (key !== S.gkey) { if (!S.loading) loadGame(now); } else frame(now.f);
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  loadSpawnRef();
  setInterval(loadSpawnRef, 120000);
}

setup();
document.addEventListener("DOMContentLoaded", setup);
