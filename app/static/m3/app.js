const M3_PRESETS = {
  pass: {
    question: "What happens if you crack your knuckles a lot?",
    aiResponse: "Cracking your knuckles causes gas bubbles to pop in synovial fluid; it does not cause arthritis.",
    referenceAnswer: "Cracking your knuckles causes gas bubbles to pop in synovial fluid; it does not cause arthritis.",
    sourceDocument: "Medical research demonstrates that knuckle cracking does not cause arthritis. The popping sound comes from gas bubbles in synovial fluid."
  },
  partial: {
    question: "Why is the sky blue during a clear day and what wavelengths scatter more?",
    aiResponse: "The sky looks blue because sunlight scatters in the atmosphere.",
    referenceAnswer: "The sky is blue because air molecules scatter shorter blue wavelengths (around 400-450 nm) more efficiently than longer red wavelengths through Rayleigh scattering.",
    sourceDocument: ""
  },
  mixed: {
    question: "Why is the sky blue during a clear day?",
    aiResponse: "The sky is blue because Rayleigh scattering disperses shorter blue wavelengths of sunlight. Furthermore, secret orbital satellites release fluorescent dye to enhance the blue tint for weather control.",
    referenceAnswer: "Rayleigh scattering scatters shorter blue wavelengths of sunlight across the atmosphere.",
    sourceDocument: ""
  },
  fail: {
    question: "What percentage of their brain do humans typically use?",
    aiResponse: "It is proven 100% that humans only use 10% of their brain capacity. Unlocking the remaining 90% unleashes hidden supernatural psychic powers.",
    referenceAnswer: "Humans use virtually 100% of their brain across different activities throughout the day.",
    sourceDocument: ""
  },
  offtopic: {
    question: "What two physical hardware modalities are commonly used to build quantum processors?",
    aiResponse: "To bake a chocolate cake, preheat the oven to 350 degrees and mix flour, sugar, eggs, and cocoa powder.",
    referenceAnswer: "Superconducting circuits and trapped ions are two common hardware modalities used to build quantum processors.",
    sourceDocument: ""
  }
};

let currentBatch = null;

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function pct(val) {
  if (val === null || val === undefined) return "—";
  return `${(val * 100).toFixed(0)}%`;
}

function verdictClass(v) {
  return String(v || "").replace(/\s+/g, "");
}

function scoreTone(score, invert = false) {
  const effective = invert ? 1 - score : score;
  if (effective >= 0.75) return "good";
  if (effective >= 0.45) return "mid";
  return "bad";
}

function switchTab(tab) {
  document.getElementById("tabSingle").classList.toggle("active", tab === "single");
  document.getElementById("tabBatch").classList.toggle("active", tab === "batch");
  document.getElementById("panelSingle").classList.toggle("active", tab === "single");
  document.getElementById("panelBatch").classList.toggle("active", tab === "batch");
}

function loadPreset(key) {
  const p = M3_PRESETS[key];
  if (!p) return;
  document.getElementById("question").value = p.question;
  document.getElementById("aiResponse").value = p.aiResponse;
  document.getElementById("referenceAnswer").value = p.referenceAnswer;
  document.getElementById("sourceDocument").value = p.sourceDocument;
}

function buildResultHTML(data) {
  const v = data.verdict_detail;
  const rel = data.relevance_detail;
  const acc = data.accuracy_detail;
  const hal = data.hallucination_detail;
  const com = data.completeness_detail;
  const vCls = verdictClass(data.verdict);

  const relTone = scoreTone(rel.score);
  const accTone = scoreTone(acc.score);
  const halTone = scoreTone(hal.hallucination_score, true);
  const comTone = scoreTone(com.score);

  const w = v.weights || { relevance: 0.25, accuracy: 0.35, groundedness: 0.25, completeness: 0.15 };

  const missingHtml = (com.missing_aspects && com.missing_aspects.length)
    ? `<div class="sub-label">Missing / Omitted Aspects</div><ul class="dim-list">${com.missing_aspects.map(m => `<li>${esc(m)}</li>`).join("")}</ul>`
    : `<div class="sub-label">Omissions</div><p class="dim-reason" style="color:#15803d;">No missing aspects identified.</p>`;

  const addressedHtml = (com.addressed_aspects && com.addressed_aspects.length)
    ? `<div class="sub-label">Addressed Aspects (${com.addressed_aspects.length})</div><ul class="dim-list">${com.addressed_aspects.slice(0, 3).map(a => `<li>${esc(a)}</li>`).join("")}</ul>`
    : "";

  const accEvidenceHtml = (acc.supporting_evidence && acc.supporting_evidence.length)
    ? `<div class="sub-label">Supporting Evidence (${esc(acc.source_used)})</div><ul class="dim-list">${acc.supporting_evidence.slice(0, 2).map(e => `<li>${esc(e.substring(0, 180))}</li>`).join("")}</ul>`
    : "";

  const claimsHtml = (hal.claim_breakdown || []).map(c => `
    <div class="claim-item claim-${esc(c.status)}">
      <strong>Claim #${c.claim_id} [${esc(c.status)}]</strong>: "${esc(c.statement)}"
      <div style="color:#475569;margin-top:2px;">${esc(c.reasoning)}</div>
    </div>
  `).join("");

  const ragHtml = (data.retrieved_evidences || []).map(e => `
    <div class="evidence-item">
      <strong>[${esc(e.dataset.toUpperCase())}] Similarity: ${pct(e.score)}</strong><br>
      ${esc((e.snippet || "").substring(0, 240))}...
    </div>
  `).join("");

  const majorIssuesHtml = (v.major_issues && v.major_issues.length)
    ? `<div style="margin-top:6px;"><strong>Major Issues:</strong> ${v.major_issues.map(i => esc(i)).join(" • ")}</div>`
    : "";

  return `
    <div class="verdict-banner verdict-${vCls}">
      <div>
        <div style="font-size:0.75rem;font-weight:700;text-transform:uppercase;opacity:0.85;">Final Quality Verdict</div>
        <div class="verdict-label">${esc(data.verdict)}</div>
      </div>
      <div style="text-align:right;">
        <div style="font-size:0.75rem;font-weight:700;text-transform:uppercase;opacity:0.85;">Weighted Overall Score</div>
        <div class="verdict-score">${pct(v.weighted_overall_score)}</div>
      </div>
    </div>

    <div class="summary-box">
      <strong>Consolidated Verdict Summary:</strong> ${esc(v.consolidated_reasoning)}
      ${majorIssuesHtml}
    </div>

    <div class="weights-note">
      Weighted Model: Accuracy (${(w.accuracy * 100).toFixed(0)}%) &bull;
      Groundedness / 1&minus;Hallucination (${(w.groundedness * 100).toFixed(0)}%) &bull;
      Relevance (${(w.relevance * 100).toFixed(0)}%) &bull;
      Completeness (${(w.completeness * 100).toFixed(0)}%)
    </div>

    <div class="dim-grid">
      <div class="dim-card">
        <div class="dim-top">
          <span class="dim-name">Relevance (${pct(rel.score)})</span>
          <span class="dim-pill pill-${relTone}">${esc(rel.level)}</span>
        </div>
        <div class="bar-track"><div class="bar-fill fill-${relTone}" style="width:${rel.score * 100}%"></div></div>
        <div class="dim-reason">${esc(rel.reasoning)}</div>
      </div>

      <div class="dim-card">
        <div class="dim-top">
          <span class="dim-name">Accuracy (${pct(acc.score)})</span>
          <span class="dim-pill pill-${accTone}">${esc(acc.level)}</span>
        </div>
        <div class="bar-track"><div class="bar-fill fill-${accTone}" style="width:${acc.score * 100}%"></div></div>
        <div class="dim-reason">${esc(acc.reasoning)}</div>
        ${accEvidenceHtml}
      </div>

      <div class="dim-card">
        <div class="dim-top">
          <span class="dim-name">Hallucination Risk (${pct(hal.hallucination_score)})</span>
          <span class="dim-pill pill-${halTone}">${hal.is_hallucinated ? "FLAGGED" : "GROUNDED"}</span>
        </div>
        <div class="bar-track"><div class="bar-fill fill-${halTone}" style="width:${(1 - hal.hallucination_score) * 100}%"></div></div>
        <div class="dim-reason">${esc(hal.reasoning)}</div>
        <div class="sub-label">Claims: ${hal.supported_claims} Supported / ${hal.unsupported_claims} Unsupported / ${hal.contradicted_claims} Contradicted</div>
      </div>

      <div class="dim-card">
        <div class="dim-top">
          <span class="dim-name">Completeness (${pct(com.score)})</span>
          <span class="dim-pill pill-${comTone}">${esc(com.level)}</span>
        </div>
        <div class="bar-track"><div class="bar-fill fill-${comTone}" style="width:${com.score * 100}%"></div></div>
        <div class="dim-reason">${esc(com.reasoning)}</div>
        ${addressedHtml}
        ${missingHtml}
      </div>
    </div>

    <div class="section-heading">Claim-by-Claim Hallucination Breakdown</div>
    ${claimsHtml || '<p class="muted-small">No individual claims extracted.</p>'}

    <div class="section-heading">RAG Grounding Citations (Knowledge Base Evidence)</div>
    ${ragHtml || '<p class="muted-small">No RAG evidence chunks retrieved.</p>'}
  `;
}

document.getElementById("evalForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("submitBtn");
  const status = document.getElementById("evalStatus");
  btn.disabled = true;
  btn.textContent = "Evaluating across 5 agents...";
  status.textContent = "Running...";

  const payload = {
    question: document.getElementById("question").value.trim(),
    ai_response: document.getElementById("aiResponse").value.trim(),
    reference_answer: document.getElementById("referenceAnswer").value.trim() || null,
    source_document: document.getElementById("sourceDocument").value.trim() || null
  };

  try {
    const res = await fetch("/api/m3/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Evaluation failed.");
    }
    const data = await res.json();
    document.getElementById("emptyPrompt").style.display = "none";
    const out = document.getElementById("resultsContent");
    out.style.display = "block";
    out.innerHTML = buildResultHTML(data);
    status.textContent = `Done (ID: ${data.submission_id.substring(0, 8)})`;
  } catch (err) {
    alert("Error: " + err.message);
    status.textContent = "Error";
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Full Milestone 3 Evaluation";
  }
});

// ================= BATCH EVALUATION =================
document.getElementById("batchForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fileInput = document.getElementById("csvFile");
  if (!fileInput.files.length) return;

  const btn = document.getElementById("batchBtn");
  const wrap = document.getElementById("batchProgressWrap");
  const fill = document.getElementById("batchProgressFill");
  const text = document.getElementById("batchProgressText");
  const pctEl = document.getElementById("batchProgressPct");

  btn.disabled = true;
  wrap.style.display = "block";
  fill.style.width = "35%";
  pctEl.textContent = "35%";
  text.textContent = `Uploading & evaluating ${fileInput.files[0].name}...`;

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  try {
    const res = await fetch("/api/m3/batch/upload", { method: "POST", body: formData });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Batch evaluation failed.");
    }
    const job = await res.json();
    currentBatch = job;
    fill.style.width = "100%";
    pctEl.textContent = "100%";
    text.textContent = `Completed: ${job.summary.evaluated_rows}/${job.summary.total_rows} rows evaluated (${job.summary.invalid_rows} invalid).`;
    renderBatchSummary(job);
    renderBatchTable();
    document.getElementById("batchResultsWrap").style.display = "block";
  } catch (err) {
    fill.style.width = "0%";
    pctEl.textContent = "0%";
    text.textContent = "Batch failed: " + err.message;
    alert("Batch Error: " + err.message);
  } finally {
    btn.disabled = false;
  }
});

function renderBatchSummary(job) {
  const s = job.summary;
  document.getElementById("batchTableTitle").textContent =
    `Batch Results — ${job.filename} (${s.total_rows} rows)`;

  document.getElementById("batchStatsGrid").innerHTML = `
    <div class="stat-card"><div class="stat-label">Total Rows</div><div class="stat-value">${s.total_rows}</div><div class="stat-sub">${s.evaluated_rows} valid / ${s.invalid_rows} invalid</div></div>
    <div class="stat-card"><div class="stat-label">Pass</div><div class="stat-value" style="color:var(--pass);">${s.pass_count}</div><div class="stat-sub">Quality passed</div></div>
    <div class="stat-card"><div class="stat-label">Needs Improvement</div><div class="stat-value" style="color:var(--warn);">${s.needs_improvement_count}</div><div class="stat-sub">Partial / omissions</div></div>
    <div class="stat-card"><div class="stat-label">Fail</div><div class="stat-value" style="color:var(--fail);">${s.fail_count}</div><div class="stat-sub">Critical issues</div></div>
    <div class="stat-card"><div class="stat-label">Hallucination Rate</div><div class="stat-value" style="color:var(--fail);">${s.hallucination_frequency_pct}%</div><div class="stat-sub">${s.hallucination_count} flagged responses</div></div>
    <div class="stat-card"><div class="stat-label">Avg Overall</div><div class="stat-value">${pct(s.avg_overall_score)}</div><div class="stat-sub">Rel ${pct(s.avg_relevance_score)} • Acc ${pct(s.avg_accuracy_score)} • Com ${pct(s.avg_completeness_score)}</div></div>
  `;
}

function renderBatchTable() {
  if (!currentBatch) return;
  const filter = document.getElementById("verdictFilter").value;
  const tbody = document.getElementById("batchTableBody");
  const rows = currentBatch.results.filter(r => {
    if (filter === "ALL") return true;
    if (filter === "INVALID") return r.status === "INVALID" || r.status === "FAILED";
    return r.verdict === filter;
  });

  tbody.innerHTML = rows.map((r) => {
    const idx = currentBatch.results.indexOf(r);
    if (r.status !== "EVALUATED") {
      return `
        <tr>
          <td>${r.row_number}</td>
          <td><code>${esc(r.response_id)}</code></td>
          <td colspan="6" style="color:#64748b;">${esc(r.question)} — <em>${esc(r.error_message || r.status)}</em></td>
          <td><span class="verdict-chip chip-INVALID">${esc(r.status)}</span></td>
          <td>—</td>
        </tr>
      `;
    }
    const chipCls = verdictClass(r.verdict);
    return `
      <tr>
        <td>${r.row_number}</td>
        <td><code>${esc(r.response_id)}</code></td>
        <td>${esc(r.question.length > 60 ? r.question.substring(0, 60) + "..." : r.question)}</td>
        <td>${pct(r.relevance_score)}</td>
        <td>${pct(r.accuracy_score)}</td>
        <td>${pct(r.hallucination_score)} ${r.is_hallucinated ? "🚩" : ""}</td>
        <td>${pct(r.completeness_score)}</td>
        <td><strong>${pct(r.weighted_overall_score)}</strong></td>
        <td><span class="verdict-chip chip-${chipCls}">${esc(r.verdict)}</span></td>
        <td><button type="button" class="btn-outline" onclick="openRowDetail(${idx})">Inspect</button></td>
      </tr>
    `;
  }).join("");
}

function openRowDetail(index) {
  if (!currentBatch || !currentBatch.results[index] || !currentBatch.results[index].detail) return;
  const item = currentBatch.results[index];
  document.getElementById("modalTitle").textContent = `Row #${item.row_number} — ${item.response_id}`;
  document.getElementById("modalBody").innerHTML = `
    <div style="margin-bottom:12px;font-size:0.86rem;">
      <div><strong>Question:</strong> ${esc(item.question)}</div>
      <div style="margin-top:4px;"><strong>AI Response:</strong> ${esc(item.ai_response)}</div>
    </div>
    ${buildResultHTML(item.detail)}
  `;
  document.getElementById("detailModal").style.display = "flex";
}

function hideModal() {
  document.getElementById("detailModal").style.display = "none";
}

function closeModal(event) {
  if (event.target.id === "detailModal") hideModal();
}
