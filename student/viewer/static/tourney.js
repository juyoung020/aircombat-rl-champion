// 토너먼트 탭 (12-02) -- 스위스 토너먼트 (`tools_v11/swiss/swiss.py`) 진행 · 순위를 10 초마다 (`/api/tourney`, `tourney_api.py`).
//
// 위: 진행 카드 (라운드 · 경과 · 남은 예상 · 결과 없음 · 서버 대기 요청).
// 출발별 1 등 (그 모델 쪽에서 본 출발, (승 + 무/2) / 판) · 끝 방식별 · 폴더별 최고 순위.
// 아래: 전체 순위 -- 열 머리를 누르면 정렬, 검색은 3,297 개 전체에서 이름으로.
const $ = id => document.getElementById(id);
const SPAWNS = ["나란히", "나란히바꿈", "추격(쫓음)", "추격(쫓김)", "정면"];
const st = { inited: false, timer: null, sort: "rank", dir: 1, find: "", data: null };

export function open() {
  if (!st.inited) init();
  load();
  if (!st.timer) st.timer = setInterval(() => { if ($("panel-tourney")?.classList.contains("on")) load(); }, 10000);
}

function init() {
  st.inited = true;
  $("tn-dir").onchange = e => { st.dir = e.target.value; load(); };
  $("tn-find").oninput = e => { st.find = e.target.value.trim(); clearTimeout(st._ft); st._ft = setTimeout(load, 300); };
}

function load() {
  const q = new URLSearchParams({ top: "300" });
  if (st.find) q.set("find", st.find);
  if (st.dir) q.set("dir", st.dir);
  fetch(`/api/tourney?${q}`).then(r => r.json()).then(d => { st.data = d; render(); })
    .catch(e => { $("tn-cards").innerHTML = `<div class="hint">불러오기 실패: ${e}</div>`; });
}

const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const short = n => n.replace(/^hunt\//, "").replace(/\/snaps\//, "/");
const pct = x => `${Math.round(100 * x)}%`;
const fmtS = s => s >= 3600 ? `${Math.floor(s / 3600)}시간 ${Math.round((s % 3600) / 60)}분` : s >= 60 ? `${Math.round(s / 60)}분` : `${Math.round(s)}초`;

function card(k, v, sub = "") {
  return `<div class="card"><div class="k">${k}</div><div class="v">${v}</div>${sub ? `<div class="hint">${sub}</div>` : ""}</div>`;
}

function render() {
  const d = st.data;
  if (!d) return;
  const sel = $("tn-dir");
  const opts = (d.dirs || []).map(r => `<option value="${esc(r.name)}"${r.name === d.dir ? " selected" : ""}>${esc(r.name)}${r.done ? " (끝)" : " (진행 중)"}</option>`).join("");
  if (sel.dataset.v !== opts && document.activeElement !== sel) { sel.innerHTML = opts; sel.dataset.v = opts; }
  const p = d.progress || {};
  const lv = p.live || {};
  const inRound = lv.phase === "경기" || lv.phase === "채점";
  const rt = inRound ? d.now - lv.round_t0 : 0;
  const eta = inRound && lv.pairs_done ? rt * (lv.pairs - lv.pairs_done) / lv.pairs_done : null;
  const rs = p.round_s || [];
  const done = rs.reduce((a, r) => a + r.s, 0);
  const avg = rs.length ? done / rs.length : 0;
  const left = p.rounds && rs.length ? avg * (p.rounds - p.round) - (lv.phase === "경기" ? Math.min(avg, d.now - lv.round_t0) : 0) : null;
  const last = Math.max(lv.t || 0, p.mtime || 0);                 // 드라이버가 마지막으로 쓴 때 (진행 파일 · 로그)
  const running = !p.done && last && (d.now - last) < 900;
  const miss = rs.reduce((a, r) => a + r.miss, 0);
  const pend = (p.servers || []).reduce((a, s) => a + s.pending, 0);
  $("tn-cards").innerHTML =
    (inRound ? card(`라운드 ${lv.round} 진행`, `${lv.pairs_done.toLocaleString()} / ${lv.pairs.toLocaleString()} 경기`,
      `<span class="tn-bar"><u style="width:${100 * lv.pairs_done / Math.max(1, lv.pairs)}%"></u></span>요청 ${lv.jobs_done}/${lv.jobs} · ` +
      `${fmtS(rt)} 경과${eta != null ? ` · 남은 ${fmtS(eta)}` : ""}${lv.phase === "채점" ? " · 채점 중" : ""}`) : "") +
    card("라운드", `${p.round || 0} / ${p.rounds || "?"}`,
      `<span class="tn-bar"><u style="width:${p.rounds ? 100 * (p.round || 0) / p.rounds : 0}%"></u></span>`) +
    card("상태", p.done ? "끝" : (running ? "도는 중" : "멈춤?"), p.done ? "" : `마지막 기록 ${fmtS(d.now - (last || d.now))} 전`) +
    card("참가", (p.n || 0).toLocaleString(), `경기 ${(rs[0]?.matches || 0).toLocaleString()} / 라운드`) +
    card("라운드 평균", avg ? fmtS(avg) : "-", rs.length ? `마지막 ${fmtS(rs[rs.length - 1].s)} · 요청 ${rs[rs.length - 1].reqs}` : "") +
    card("남은 예상", left == null ? "-" : fmtS(left), `경과 ${fmtS(done)}`) +
    card("결과 없음", miss, miss ? "재시도에도 실패한 경기" : "") +
    card("서버 대기 요청", pend, `${(p.servers || []).length} 서버`);
  const sv = Object.entries(lv.servers || {}).map(([q, v]) => `${q} ${v[1]}/${v[0]}`).join(" · ");
  $("tn-log").innerHTML = (inRound && sv ? `<span class="tn-srv">서버별 요청 끝/맡음: ${esc(sv)}</span>` : "") +
    (p.log_tail || []).map(l => `<div>${esc(l.slice(0, 200))}</div>`).join("");
  $("tn-src").textContent = d.csv ? `${d.csv} · ${new Date(d.csv_mtime * 1000).toLocaleTimeString()}` : "아직 라운드 결과 없음 (1 라운드가 끝나면 나온다)";

  // 최근 끝난 경기 (요청 하나가 끝날 때마다 채점, red = 개체 쪽) -- 판 칸: 출발 · 끝 까닭 (격추 K · 판정 T · 고도 Q · 도주 F)
  const rec = (lv.recent || []).slice().reverse().slice(0, 25);
  const SPK = ["나란히", "나란히바꿈", "추격", "추격바꿈", "정면"], WHY = { K: "격추", T: "판정", Q: "고도", F: "도주", "?": "?" };
  $("tn-recent").innerHTML = rec.length ? `<table><tr><th>빨강 (개체)</th><th>결과</th><th style="text-align:left">파랑</th>${SPK.map(k => `<th>${k}</th>`).join("")}</tr>${
    rec.map(m => {
      const res = m.w > m.l ? "win" : m.w < m.l ? "loss" : "";
      return `<tr><td style="text-align:left" title="${esc(m.red)}">${esc(short(m.red))}</td><td class="${res}">${m.w}-${m.d}-${m.l}</td>` +
        `<td style="text-align:left" title="${esc(m.blue)}">${esc(short(m.blue))}</td>` +
        m.g.map(([r, why]) => `<td class="tn-g tn-${r}">${r === "W" ? "승" : r === "L" ? "패" : "무"} ${WHY[why] || why}</td>`).join("") + "</tr>";
    }).join("")}</table>` : `<div class="hint">아직 없음 -- 요청 하나 (경기 100 ~ 200 개) 가 끝나면 나온다</div>`;
  const prov = lv.phase === "경기" && d.csv && d.csv.includes(`all_r${String(lv.round).padStart(2, "0")}`);
  $("tn-prov").textContent = prov ? `라운드 ${lv.round} 진행 중 -- 끝난 경기만 반영한 중간 순위` : "";
  // 출발별 1 등
  $("tn-leaders").innerHTML = SPAWNS.map(s => {
    const L = (d.leaders || {})[s] || [];
    return `<div class="tn-box"><h4>${s}</h4><table><tr><th>모델</th><th>승</th><th>패</th><th>무</th><th>순위</th></tr>${
      L.map(r => `<tr><td title="${esc(r.name)}">${esc(short(r.name))}</td><td class="win">${r.w}</td><td class="loss">${r.l}</td><td>${r.d}</td><td>${r.rank}</td></tr>`).join("")
    }</table></div>`;
  }).join("");
  // 끝 방식별
  $("tn-ends").innerHTML = Object.entries(d.ends || {}).map(([k, L]) =>
    `<div class="tn-box"><h4>${k}</h4><table><tr><th>모델</th><th>판</th><th>순위</th></tr>${
      L.map(r => `<tr><td title="${esc(r.name)}">${esc(short(r.name))}</td><td>${r.n}</td><td>${r.rank}</td></tr>`).join("")
    }</table></div>`).join("");
  // 폴더별
  $("tn-folders").innerHTML = `<table><tr><th>폴더</th><th>모델</th><th>최고 순위</th><th style="text-align:left">그 모델</th><th>중앙 순위</th><th>100 위 안</th></tr>${
    (d.folders || []).map(f => `<tr><td>${esc(f.folder)}</td><td>${f.n}</td><td>${f.best}</td><td style="text-align:left" title="${esc(f.best_name)}">${esc(short(f.best_name))}</td><td>${f.median}</td><td>${f.top100}</td></tr>`).join("")
  }</table>`;
  renderTable();
}

const COLS = [
  ["rank", "순위", r => r.rank], ["name", "모델", r => r.name], ["pts", "승점", r => r.pts],
  ["m", "경기 승-무-패", r => r.m[0] - r.m[2]], ["g", "판 승-무-패", r => r.g[0] - r.g[2]],
  ...SPAWNS.map((s, i) => [`sp${i}`, s, r => rate(r.sp[i])]),
  ["kill", "격추 승/패", r => r.kill[0] - r.kill[1]], ["dec", "판정 승/패", r => r.dec[0] - r.dec[1]],
  ["alt", "고도실격 승/패", r => r.alt[0] - r.alt[1]], ["flee", "도주실격 승/패", r => r.flee[0] - r.flee[1]],
  ["forg", "도주 봐줌", r => r.forg], ["v", "관측", r => +r.v],
];
function rate(a) { const n = a[0] + a[1] + a[2]; return n ? (a[0] + 0.5 * a[2]) / n : -1; }
function spCell(a) {
  const n = a[0] + a[1] + a[2];
  if (!n) return `<td class="tn-sp">-</td>`;
  const x = (a[0] + 0.5 * a[2]) / n;
  const bg = x >= 0.5 ? `rgba(74,222,128,${(x - 0.5) * 0.9})` : `rgba(248,113,113,${(0.5 - x) * 0.9})`;
  return `<td class="tn-sp" style="background:${bg}" title="승 ${a[0]} · 패 ${a[1]} · 무 ${a[2]} (${pct(x)})">${a[0]}/${a[1]}/${a[2]}</td>`;
}

function renderTable() {
  const d = st.data;
  const col = COLS.find(c => c[0] === st.sort) || COLS[0];
  const rows = [...(d.rows || [])].sort((a, b) => {
    const x = col[2](a), y = col[2](b);
    return (x < y ? -1 : x > y ? 1 : a.rank - b.rank) * (st.sort === "rank" || st.sort === "name" ? st.dir : -st.dir);
  });
  const head = COLS.map(c => `<th data-sort="${c[0]}" class="${c[0] === st.sort ? "sorted" : ""}" data-dir="${st.dir > 0 ? "desc" : "asc"}">${c[1]}</th>`).join("");
  const body = rows.map(r => `<tr><td>${r.rank}</td><td style="text-align:left" title="${esc(r.name)}">${esc(short(r.name))}</td><td>${r.pts}</td>` +
    `<td>${r.m.join("-")}</td><td>${r.g.join("-")}</td>${r.sp.map(spCell).join("")}` +
    `<td>${r.kill.join("/")}</td><td>${r.dec.join("/")}</td><td>${r.alt.join("/")}</td><td>${r.flee.join("/")}</td><td>${r.forg}</td><td>${esc(r.v)}</td></tr>`).join("");
  $("tn-table").innerHTML = `<table><tr>${head}</tr>${body}</table>`;
  $("tn-count").textContent = st.find ? `"${st.find}" ${rows.length} 개 (최대 500)` : `상위 ${rows.length} / ${(d.total || 0).toLocaleString()}`;
  $("tn-table").querySelectorAll("th[data-sort]").forEach(th => th.onclick = () => {
    if (st.sort === th.dataset.sort) st.dir = -st.dir; else { st.sort = th.dataset.sort; st.dir = 1; }
    renderTable();
  });
}
