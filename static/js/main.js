/* AnomalyNarrator · Frontend — Professional Clean */

const $  = id => document.getElementById(id);
const dropZone     = $('dropZone');
const fileInput    = $('fileInput');
const analyzeBtn   = $('analyzeBtn');
const progressCard = $('progressCard');
const resultCard   = $('resultCard');

let selectedFile = null;
let selectedDs   = 'UCF-Crime';

// ── Dataset selector ─────────────────────────────
function setDataset(btn) {
  document.querySelectorAll('.ds-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  selectedDs = btn.dataset.ds;
}

// ── Stats refresh (called after analysis) ────────
async function refreshStats() {
  try {
    const r = await fetch('/api/stats');
    const s = await r.json();
    const t = $('st-total');    if (t) t.textContent = s.total;
    const a = $('st-anomalies');if (a) a.textContent = s.anomalies;
    const n = $('st-normal');   if (n) n.textContent = s.normal;
    const c = $('st-top');      if (c) c.textContent = s.top_class || 'N/A';
  } catch(e) {}
}

// Load stats on page load too
window.addEventListener('DOMContentLoaded', refreshStats);

// ── Drag & drop ───────────────────────────────────
dropZone.addEventListener('dragover',  e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave', ()  => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault(); dropZone.classList.remove('drag-over');
  if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]);
});
dropZone.addEventListener('click', e => {
  if (e.target.closest('#dropPreview')) return;
  fileInput.click();
});
fileInput.addEventListener('change', () => { if (fileInput.files[0]) setFile(fileInput.files[0]); });

function setFile(f) {
  selectedFile = f;
  const url = URL.createObjectURL(f);
  const vid  = $('previewVideo');
  vid.src = url;

  vid.onloadedmetadata = () => {
    const w = vid.videoWidth, h = vid.videoHeight;
    const label = h >= 2160 ? '4K' : h >= 1440 ? '2K' : h >= 1080 ? '1080p' : h >= 720 ? '720p' : `${w}×${h}`;
    const sizeMB = (f.size / 1024 / 1024).toFixed(1);
    const dur    = vid.duration;
    const durStr = isFinite(dur)
      ? `${Math.floor(dur/60)}:${String(Math.floor(dur%60)).padStart(2,'0')}`
      : '';
    $('previewRes').textContent = [label, durStr, sizeMB + ' MB'].filter(Boolean).join('  ');
  };

  $('dropContent').style.display = 'none';
  $('dropPreview').style.display = 'block';
  $('previewName').textContent   = f.name;
  dropZone.classList.add('has-video');
  analyzeBtn.disabled = false;
  $('btnTxt').textContent = 'Analyze Video';
  resultCard.style.display    = 'none';
  progressCard.style.display  = 'none';
}

function clearFile() {
  selectedFile = null; fileInput.value = '';
  $('previewVideo').src  = '';
  $('previewRes').textContent = '';
  $('dropContent').style.display = 'block';
  $('dropPreview').style.display = 'none';
  dropZone.classList.remove('has-video');
  analyzeBtn.disabled = true;
  $('btnTxt').textContent = 'Select a video to analyze';
  resultCard.style.display   = 'none';
  progressCard.style.display = 'none';
}

// ── Progress ──────────────────────────────────────
const STAGES  = ['ps1','ps2','ps3','ps4'];
const DELAYS  = [0, 2500, 7000, 13000];
let stageTimers = [];

function startProgress() {
  progressCard.style.display = 'block';
  STAGES.forEach(id => { const el=$(id); el.classList.remove('active','done'); });
  stageTimers.forEach(clearTimeout); stageTimers = [];
  DELAYS.forEach((delay, i) => {
    stageTimers.push(setTimeout(() => {
      if (i > 0) { $(STAGES[i-1]).classList.remove('active'); $(STAGES[i-1]).classList.add('done'); }
      if (i < STAGES.length) $(STAGES[i]).classList.add('active');
    }, delay));
  });
}

function endProgress() {
  stageTimers.forEach(clearTimeout);
  STAGES.forEach(id => { const el=$(id); el.classList.remove('active'); el.classList.add('done'); });
  setTimeout(() => { progressCard.style.display = 'none'; }, 500);
}

// ── Analyze ───────────────────────────────────────
async function analyzeVideo() {
  if (!selectedFile) return;
  analyzeBtn.disabled = true;
  $('btnTxt').style.display    = 'none';
  $('btnSpinner').style.display = 'flex';
  resultCard.style.display = 'none';
  startProgress();

  const fd = new FormData();
  fd.append('video',   selectedFile);
  fd.append('dataset', selectedDs);

  try {
    const res  = await fetch('/analyze', { method:'POST', body:fd });
    const data = await res.json();
    endProgress();
    if (data.error) { showError(data.error); return; }
    renderResult(data);
    refreshStats();        // ← update counters after analysis
    loadRecentList();      // ← update recent panel
  } catch(err) {
    endProgress();
    showError('Server error — make sure Flask is running on port 5000.');
  } finally {
    analyzeBtn.disabled = false;
    $('btnTxt').style.display    = 'inline';
    $('btnSpinner').style.display = 'none';
  }
}

// ── Load recent detections ────────────────────────
async function loadRecentList() {
  try {
    const r = await fetch('/api/history');
    const h = await r.json();
    const recent = h.slice(0, 5);
    if (!recent.length) return;

    const wrap = $('recentWrap');
    const list = $('recentList');
    wrap.style.display = 'block';
    list.innerHTML = recent.map(h => `
      <div class="recent-item ${h.is_anomaly ? 'ri-anom' : 'ri-ok'}">
        <div class="rec-dot"></div>
        <div class="rec-info">
          <span class="rec-cls">${h.anomaly_class}</span>
          <span class="rec-file">${h.filename.substring(0,40)}${h.filename.length>40?'…':''}</span>
        </div>
        <div class="rec-r">
          <span class="rec-conf">${h.confidence_pct}%</span>
          <span class="rec-time">${h.timestamp.substring(11,16)}</span>
        </div>
      </div>`).join('');
  } catch(e) {}
}

// Load recent on page load
window.addEventListener('DOMContentLoaded', loadRecentList);

// ── Render result ─────────────────────────────────
function renderResult(d) {
  resultCard.style.display = 'block';
  resultCard.scrollIntoView({ behavior:'smooth', block:'nearest' });

  // Header
  const hdr = $('resHeader');
  hdr.className = 'res-header ' + (d.is_anomaly ? 'anomaly' : 'normal');
  $('resEmoji').textContent = d.is_anomaly ? '⚠️' : '✅';
  $('resClass').textContent = d.is_anomaly ? d.anomaly_class : 'Normal';

  const incCount = d.incident_count || 0;
  if (!d.is_anomaly) {
    $('resConf').textContent = d.raw_top_class && d.raw_top_class !== 'Normal'
      ? `No anomaly detected (closest: ${d.raw_top_class} at ${d.confidence_pct}%)`
      : 'No anomaly detected';
  } else {
    $('resConf').textContent = `${d.confidence_pct}% confidence · ${incCount} incident${incCount!==1?'s':''} found`;
  }
  $('resDs').textContent      = d.dataset || selectedDs;
  $('resMdl').textContent     = d.explanation?.model || 'LLM Decoder';
  $('modelLabel').textContent = `via ${d.explanation?.model || 'LLM Decoder'}`;

  // Confidence bar
  $('confVal').textContent = `${d.confidence_pct}%`;
  const fill = $('confFill');
  fill.className = 'conf-fill ' + d.severity;
  fill.style.width = '0%';
  requestAnimationFrame(() => { fill.style.width = d.confidence_pct + '%'; });

  // Info grid
  $('iDur').textContent    = d.duration_sec + 's';
  $('iFrames').textContent = (d.frame_count||0).toLocaleString();
  $('iMotion').textContent = (d.avg_motion||0).toFixed(2);
  $('iTime').textContent   = d.processing_time + 's';

  // Severity
  const sev = $('sevBanner');
  sev.className = 'sev-banner ' + d.severity;
  const icons = { high:'🔴', medium:'🟠', low:'🔵', none:'🟢' };
  $('sevIcon').textContent = icons[d.severity] || '⚪';
  $('sevTxt').textContent  = d.explanation?.severity_label || '';

  // Narrative + action
  $('narr').textContent = d.explanation?.narrative || '';
  $('actionTxt').textContent = d.is_anomaly
    ? (d.explanation?.action || '')
    : 'No action required. Continue routine monitoring.';

  // Scores + motion
  renderScores(d.class_scores || {});
  renderMotion(d.motion_scores || []);

  // Incidents
  renderIncidents(d.incidents || [], d.is_anomaly);
}

// ── Incidents ─────────────────────────────────────
function renderIncidents(incidents, is_anomaly) {
  const wrap = $('incidentsWrap');
  if (!wrap) return;
  if (!is_anomaly || !incidents.length) { wrap.style.display='none'; return; }
  wrap.style.display = 'block';
  $('incidentCount').textContent = incidents.length;

  const list = $('incidentList');
  list.innerHTML = '';
  const sevColors = {
    high:   { bg:'#FEF2F2', border:'#FECACA', text:'#DC2626', badge:'#FEE2E2' },
    medium: { bg:'#FFFBEB', border:'#FDE68A', text:'#D97706', badge:'#FEF3C7' },
    low:    { bg:'#EFF6FF', border:'#BFDBFE', text:'#2563EB', badge:'#DBEAFE' },
  };

  incidents.forEach(inc => {
    const sev = inc.severity || 'medium';
    const col = sevColors[sev] || sevColors.medium;
    const card = document.createElement('div');
    card.style.cssText = `border:1.5px solid ${col.border};border-radius:12px;overflow:hidden;margin-bottom:1rem;background:${col.bg};box-shadow:0 1px 3px rgba(0,0,0,.06)`;
    card.innerHTML = `
      <div style="display:flex;align-items:center;gap:.75rem;padding:.9rem 1.1rem;border-bottom:1px solid ${col.border}">
        <div style="width:26px;height:26px;border-radius:50%;background:${col.badge};display:flex;align-items:center;justify-content:center;font-weight:700;font-size:.78rem;color:${col.text};flex-shrink:0">#${inc.incident_id}</div>
        <div style="flex:1;min-width:0">
          <div style="font-weight:600;font-size:.95rem;color:${col.text}">${inc.anomaly_class}</div>
          <div style="font-size:.73rem;color:#64748b;margin-top:.1rem">${inc.confidence_pct}% confidence &nbsp;·&nbsp; ⏱ ${inc.start_ts} → ${inc.end_ts} &nbsp;·&nbsp; Peak at ${inc.peak_ts}</div>
        </div>
        <span style="font-size:.68rem;font-weight:600;text-transform:uppercase;letter-spacing:.07em;padding:.18rem .55rem;border-radius:20px;background:${col.badge};color:${col.text};border:1px solid ${col.border};white-space:nowrap">${sev.toUpperCase()}</span>
      </div>
      ${inc.screenshot_b64 ? `
      <div style="position:relative;background:#000">
        <img src="data:image/jpeg;base64,${inc.screenshot_b64}" style="width:100%;height:220px;object-fit:cover;display:block;opacity:.92"/>
        <div style="position:absolute;bottom:.5rem;left:.5rem;background:rgba(0,0,0,.6);color:#fff;font-size:.7rem;padding:.18rem .5rem;border-radius:5px">📸 Frame at ${inc.peak_ts}</div>
      </div>` : ''}
      <div style="padding:1rem 1.1rem;display:flex;flex-direction:column;gap:.85rem">
        <div>
          <div style="font-size:.68rem;font-weight:600;text-transform:uppercase;letter-spacing:.08em;color:#94a3b8;margin-bottom:.4rem">Incident Report</div>
          <p style="font-size:.875rem;color:#1e293b;line-height:1.7;margin:0">${inc.narrative || inc.description}</p>
        </div>
        <div style="background:rgba(255,255,255,.65);border:1px solid ${col.border};border-radius:8px;padding:.75rem 1rem">
          <div style="font-size:.68rem;font-weight:600;text-transform:uppercase;letter-spacing:.08em;color:#94a3b8;margin-bottom:.3rem">Recommended Action</div>
          <p style="font-size:.84rem;color:#334155;margin:0;line-height:1.6">${inc.action}</p>
        </div>
        ${miniScores(inc.class_scores, col)}
      </div>`;
    list.appendChild(card);
  });
}

function miniScores(scores, col) {
  if (!scores) return '';
  const bars = Object.entries(scores).sort((a,b)=>b[1]-a[1]).slice(0,4).map(([cls,pct],i)=>`
    <div style="display:flex;align-items:center;gap:.5rem;margin-bottom:.3rem">
      <span style="font-size:.75rem;min-width:100px;color:#475569">${cls}</span>
      <div style="flex:1;height:5px;background:#e2e8f0;border-radius:4px;overflow:hidden">
        <div style="height:100%;border-radius:4px;width:${pct}%;background:${i===0?col.text:'#94a3b8'}"></div>
      </div>
      <span style="font-size:.72rem;color:#94a3b8;min-width:36px;text-align:right">${pct.toFixed(1)}%</span>
    </div>`).join('');
  return `<div><div style="font-size:.68rem;font-weight:600;text-transform:uppercase;letter-spacing:.08em;color:#94a3b8;margin-bottom:.5rem">Class Probabilities</div>${bars}</div>`;
}

function renderScores(scores) {
  const wrap = $('scoresBars');
  wrap.innerHTML = '';
  Object.entries(scores).sort((a,b)=>b[1]-a[1]).forEach(([cls,pct],i) => {
    const row = document.createElement('div');
    row.className = 'score-row';
    row.innerHTML = `
      <span class="score-name">${cls}</span>
      <div class="score-track"><div class="score-fill ${i===0?'top':'rest'}" style="width:0%"></div></div>
      <span class="score-pct">${pct.toFixed(1)}%</span>`;
    wrap.appendChild(row);
    requestAnimationFrame(() => { row.querySelector('.score-fill').style.width = pct+'%'; });
  });
}

function renderMotion(scores) {
  const wrap = $('motionBars');
  wrap.innerHTML = '';
  if (!scores.length) { wrap.textContent='No motion data'; return; }
  const mx      = Math.max(...scores, 0.01);
  const palette = ['#DBEAFE','#BFDBFE','#93C5FD','#60A5FA','#3B82F6','#2563EB','#1D4ED8','#1E40AF'];
  scores.forEach((v, i) => {
    const b = document.createElement('div');
    b.className = 'motion-bar';
    const pct = Math.max((v/mx)*100, 5);
    const ci  = Math.min(Math.floor((v/mx)*(palette.length-1)), palette.length-1);
    b.style.cssText = `height:0%;background:${palette[ci]}`;
    b.title = `Frame ${i+1}: ${v.toFixed(2)}`;
    wrap.appendChild(b);
    setTimeout(() => { b.style.height = pct+'%'; }, 80 + i*35);
  });
}

function showError(msg) {
  resultCard.style.display = 'block';
  resultCard.innerHTML = `
    <div style="padding:2.5rem;text-align:center">
      <div style="font-size:2rem;margin-bottom:.6rem">⚠️</div>
      <div style="font-weight:600;margin-bottom:.4rem;color:var(--red)">Analysis Failed</div>
      <div style="font-size:.86rem;color:var(--text2)">${msg}</div>
    </div>`;
}
