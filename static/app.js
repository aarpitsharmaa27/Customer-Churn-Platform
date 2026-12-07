/* ChurnLens Frontend Application */

const state = {
  overview: null,
  explore: {
    page: 1,
    page_size: 25,
    sort_by: "CustomerID",
    sort_dir: "asc",
    total_pages: 1,
  },
};

function escapeHtml(val) {
  return String(val)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

/* ---------- Tabs (Roving Tabindex + Arrow Navigation) ---------- */
function initTabs() {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  function selectTab(targetTab, focusTab = false) {
    const panelId = targetTab.dataset.panel;
    tabs.forEach((tab) => {
      const active = tab === targetTab;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
    });
    panels.forEach((panel) => {
      panel.hidden = panel.id !== panelId;
    });
    if (focusTab) targetTab.focus();
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => selectTab(tab));
    tab.addEventListener("keydown", (e) => {
      let nextIdx = null;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = tabs.length - 1;

      if (nextIdx !== null) {
        e.preventDefault();
        selectTab(tabs[nextIdx], true);
      }
    });
  });
}

/* ---------- Bar Chart Renderer ---------- */
function renderBarChart(container, items, maxValOverride = null) {
  if (!items || items.length === 0) {
    container.innerHTML = '<p class="muted-text">No data available.</p>';
    return;
  }
  const maxVal = maxValOverride ?? Math.max(...items.map((i) => Number(i.value) || 0), 1);
  container.innerHTML = items
    .map((item) => {
      const val = Number(item.value) || 0;
      const pct = Math.min(100, Math.max(0, (val / maxVal) * 100));
      let tone = "";
      if (item.suffix === "%") {
        tone = val >= 65 ? "high" : val >= 40 ? "medium" : "low";
      }
      const suffix = item.suffix ?? "";
      return `
        <div class="bar-row">
          <span class="bar-label" title="${escapeHtml(item.label)}">${escapeHtml(item.label)}</span>
          <div class="bar-track" aria-hidden="true">
            <div class="bar-fill ${tone}" style="inline-size: ${pct.toFixed(1)}%"></div>
          </div>
          <span class="bar-val">${escapeHtml(val)}${escapeHtml(suffix)}</span>
        </div>
      `;
    })
    .join("");
}

/* ---------- Overview & Analytics ---------- */
async function loadOverview() {
  const statusEl = document.getElementById("dataset-status");
  try {
    const res = await fetch("/api/overview");
    if (!res.ok) throw new Error("Failed to load overview");
    const data = await res.json();
    state.overview = data;

    const ds = data.dataset;
    const model = data.model;

    statusEl.textContent = `${ds.total_rows.toLocaleString()} records loaded`;
    document.getElementById("kpi-total").textContent = ds.total_rows.toLocaleString();
    document.getElementById("kpi-splits").textContent =
      `Train: ${ds.files[0].rows.toLocaleString()} | Test: ${ds.files[1].rows.toLocaleString()}`;
    document.getElementById("kpi-churn").textContent = `${ds.overall_churn_rate}%`;
    document.getElementById("kpi-churn-counts").textContent =
      `${ds.churned_count.toLocaleString()} churned / ${ds.retained_count.toLocaleString()} retained`;
    document.getElementById("kpi-spend").textContent = `$${ds.avg_total_spend.toLocaleString()}`;
    document.getElementById("kpi-tenure").textContent = `Avg Tenure: ${ds.avg_tenure} mo`;
    document.getElementById("kpi-acc").textContent = `${model.accuracy}%`;
    document.getElementById("kpi-auc").textContent = `ROC-AUC: ${model.roc_auc} | F1: ${model.f1_score}%`;

    renderBarChart(
      document.getElementById("chart-contract"),
      ds.segments["Contract Length"].map((s) => ({ label: s.label, value: s.churn_rate, suffix: "%" })),
      100
    );
    renderBarChart(
      document.getElementById("chart-support"),
      ds.segments["Support Calls"].map((s) => ({ label: `${s.label} calls`, value: s.churn_rate, suffix: "%" })),
      100
    );
    renderBarChart(
      document.getElementById("chart-delay"),
      ds.segments["Payment Delay"].map((s) => ({ label: s.label, value: s.churn_rate, suffix: "%" })),
      100
    );
    renderBarChart(
      document.getElementById("chart-importance"),
      model.feature_importances.slice(0, 7).map((f) => ({
        label: f.feature,
        value: Number((f.importance * 100).toFixed(2)),
        suffix: "%",
      }))
    );

    const tbody = document.getElementById("numeric-summary-body");
    tbody.innerHTML = ds.numeric_summary
      .map(
        (r) => `
      <tr>
        <th>${escapeHtml(r.column)}</th>
        <td>${r.min}</td>
        <td>${r.max}</td>
        <td>${r.mean}</td>
        <td>${r.median}</td>
        <td>${r.churned_mean}</td>
        <td>${r.retained_mean}</td>
      </tr>`
      )
      .join("");

    // Populate suggested questions
    const chipsEl = document.getElementById("suggested-questions");
    chipsEl.innerHTML = data.suggested_questions
      .map((q) => `<button type="button" class="chip-btn">${escapeHtml(q)}</button>`)
      .join("");
    chipsEl.querySelectorAll(".chip-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.getElementById("ask-input").value = btn.textContent;
        submitQuestion(btn.textContent);
      });
    });
  } catch (err) {
    statusEl.textContent = "Error loading dataset";
    console.error(err);
  }
}

/* ---------- Ask Data (Q&A) ---------- */
async function submitQuestion(questionText) {
  const errEl = document.getElementById("ask-error");
  const submitBtn = document.getElementById("ask-submit");
  const resultsEl = document.getElementById("qa-results");
  const split = document.getElementById("ask-split").value;

  const trimmed = questionText.trim();
  if (trimmed.length < 2) {
    errEl.textContent = "Please enter a question (at least 2 characters).";
    errEl.hidden = false;
    return;
  }
  errEl.hidden = true;
  submitBtn.disabled = true;
  submitBtn.textContent = "Analyzing…";

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: trimmed, split }),
    });
    if (!res.ok) throw new Error("Failed to process question");
    const data = await res.json();

    let tableHtml = "";
    if (data.table && data.table.rows && data.table.rows.length > 0) {
      tableHtml = `
        <div tabindex="0" role="region" aria-label="Query result table" class="table-wrapper" style="margin-block-start: 1rem;">
          <table>
            <thead>
              <tr>${data.table.columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr>
            </thead>
            <tbody>
              ${data.table.rows
                .map((row) => `<tr>${row.map((cell) => `<td>${escapeHtml(cell)}</td>`).join("")}</tr>`)
                .join("")}
            </tbody>
          </table>
        </div>`;
    }

    const chartId = `qa-chart-${Date.now()}`;
    const chartHtml = data.chart
      ? `<div style="margin-block-start: 1rem;"><h3 style="font-size:0.92rem;margin:0 0 0.5rem;">${escapeHtml(
          data.chart.title
        )}</h3><div id="${chartId}" class="bar-chart"></div></div>`
      : "";

    const reasoningHtml =
      data.reasoning && data.reasoning.length > 0
        ? `<div class="qa-reasoning">
            <h3>Analytical Reasoning</h3>
            <ul>${data.reasoning.map((r) => `<li>${escapeHtml(r)}</li>`).join("")}</ul>
          </div>`
        : "";

    const card = document.createElement("article");
    card.className = "card";
    card.innerHTML = `
      <header class="card-header">
        <h2>${escapeHtml(data.question)}</h2>
      </header>
      <p class="qa-answer-text">${escapeHtml(data.answer)}</p>
      ${reasoningHtml}
      <div class="qa-logic"><strong>Method:</strong> ${escapeHtml(data.logic)}</div>
      ${chartHtml}
      ${tableHtml}
    `;

    // Replace empty state if present, otherwise prepend newest answer
    if (resultsEl.querySelector(".empty-state")) {
      resultsEl.innerHTML = "";
    }
    resultsEl.prepend(card);

    if (data.chart) {
      const maxVal = data.chart.items.every((i) => i.suffix === "%") ? 100 : null;
      renderBarChart(document.getElementById(chartId), data.chart.items, maxVal);
    }
  } catch (err) {
    errEl.textContent = "Could not analyze that question. Please try again.";
    errEl.hidden = false;
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Ask";
  }
}

function initAskForm() {
  const form = document.getElementById("ask-form");
  const input = document.getElementById("ask-input");

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.isComposing) {
      e.preventDefault();
      submitQuestion(input.value);
    }
  });

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    submitQuestion(input.value);
  });
}

/* ---------- Predict Churn ---------- */
const PRESETS = {
  high: {
    age: 56,
    tenure: 6,
    usage_frequency: 4,
    support_calls: 8,
    payment_delay: 22,
    total_spend: 240,
    last_interaction: 25,
    gender: "Female",
    subscription_type: "Basic",
    contract_length: "Monthly",
  },
  medium: {
    age: 38,
    tenure: 18,
    usage_frequency: 12,
    support_calls: 4,
    payment_delay: 14,
    total_spend: 540,
    last_interaction: 14,
    gender: "Male",
    subscription_type: "Standard",
    contract_length: "Quarterly",
  },
  low: {
    age: 31,
    tenure: 42,
    usage_frequency: 24,
    support_calls: 1,
    payment_delay: 3,
    total_spend: 890,
    last_interaction: 5,
    gender: "Male",
    subscription_type: "Premium",
    contract_length: "Annual",
  },
};

function applyPreset(key) {
  const p = PRESETS[key];
  if (!p) return;
  const form = document.getElementById("predict-form");
  form.elements.age.value = p.age;
  form.elements.tenure.value = p.tenure;
  form.elements.usage_frequency.value = p.usage_frequency;
  form.elements.support_calls.value = p.support_calls;
  form.elements.payment_delay.value = p.payment_delay;
  form.elements.total_spend.value = p.total_spend;
  form.elements.last_interaction.value = p.last_interaction;
  form.elements.gender.value = p.gender;
  form.elements.subscription_type.value = p.subscription_type;
  form.elements.contract_length.value = p.contract_length;
}

function initPredictForm() {
  const form = document.getElementById("predict-form");
  const statusEl = document.getElementById("predict-status");
  const submitBtn = document.getElementById("predict-submit");
  const resultEl = document.getElementById("predict-result");

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyPreset(btn.dataset.preset);
      form.requestSubmit();
    });
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!form.checkValidity()) {
      form.reportValidity();
      return;
    }

    const fd = new FormData(form);
    const payload = {
      age: Number(fd.get("age")),
      gender: fd.get("gender"),
      tenure: Number(fd.get("tenure")),
      usage_frequency: Number(fd.get("usage_frequency")),
      support_calls: Number(fd.get("support_calls")),
      payment_delay: Number(fd.get("payment_delay")),
      subscription_type: fd.get("subscription_type"),
      contract_length: fd.get("contract_length"),
      total_spend: Number(fd.get("total_spend")),
      last_interaction: Number(fd.get("last_interaction")),
    };

    submitBtn.disabled = true;
    statusEl.textContent = "Running prediction…";

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error("Prediction failed");
      const data = await res.json();

      const pillClass =
        data.risk_level === "High"
          ? "pill-rose"
          : data.risk_level === "Medium"
          ? "pill-amber"
          : "pill-emerald";
      const fillColor =
        data.risk_level === "High"
          ? "var(--rose)"
          : data.risk_level === "Medium"
          ? "var(--amber)"
          : "var(--emerald)";

      resultEl.innerHTML = `
        <header class="card-header" style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;">
          <h2>Prediction Output</h2>
          <span class="pill ${pillClass}">${escapeHtml(data.risk_level)} Risk</span>
        </header>
        <div style="display:flex;justify-content:space-between;align-items:baseline;">
          <strong style="font-size:2rem;line-height:1.1;">${data.churn_probability}%</strong>
          <span style="font-weight:600;">${escapeHtml(data.prediction_label)}</span>
        </div>
        <div class="prob-meter">
          <div class="prob-track" aria-hidden="true">
            <div class="prob-fill" style="inline-size:${data.churn_probability}%;background:${fillColor};"></div>
          </div>
          <div class="muted-text">Retention probability: ${data.retain_probability}%</div>
        </div>
        <h3 style="font-size:0.92rem;margin:0.75rem 0 0.25rem;">Key Risk Drivers</h3>
        <ul class="factor-list">
          ${data.key_risk_factors
            .map(
              (f) =>
                `<li><strong>${escapeHtml(f.factor)}:</strong> ${escapeHtml(f.detail)}</li>`
            )
            .join("")}
        </ul>
        <h3 style="font-size:0.92rem;margin:0.75rem 0 0.25rem;">Recommended Actions</h3>
        <ul class="rec-list">
          ${data.recommendations.map((r) => `<li>${escapeHtml(r)}</li>`).join("")}
        </ul>
      `;
      statusEl.textContent = "Prediction updated.";
    } catch (err) {
      statusEl.textContent = "Error running prediction.";
    } finally {
      submitBtn.disabled = false;
    }
  });
}

/* ---------- Data Explorer ---------- */
async function loadExplore() {
  const form = document.getElementById("explore-form");
  const fd = new FormData(form);
  const params = new URLSearchParams();
  for (const [k, v] of fd.entries()) {
    if (v !== "") params.set(k, v);
  }
  params.set("sort_by", state.explore.sort_by);
  params.set("sort_dir", state.explore.sort_dir);
  params.set("page", String(state.explore.page));
  params.set("page_size", String(state.explore.page_size));

  const metaEl = document.getElementById("explorer-meta");
  const tbody = document.getElementById("explorer-body");

  try {
    const res = await fetch(`/api/explore?${params.toString()}`);
    if (!res.ok) throw new Error("Failed to load rows");
    const data = await res.json();

    state.explore.page = data.page;
    state.explore.total_pages = data.total_pages;

    metaEl.textContent = `Showing ${data.rows.length} of ${data.total_matches.toLocaleString()} matching rows (Filtered Churn Rate: ${data.filtered_churn_rate}%)`;
    document.getElementById("exp-page-info").textContent = `Page ${data.page} of ${data.total_pages.toLocaleString()}`;
    document.getElementById("exp-prev").disabled = data.page <= 1;
    document.getElementById("exp-next").disabled = data.page >= data.total_pages;

    tbody.innerHTML = data.rows
      .map(
        (r) => `
      <tr>
        <td data-label="CustomerID">${r.CustomerID}</td>
        <td data-label="Age">${r.Age}</td>
        <td data-label="Gender">${escapeHtml(r.Gender)}</td>
        <td data-label="Tenure">${r.Tenure}</td>
        <td data-label="Usage Freq">${r["Usage Frequency"]}</td>
        <td data-label="Support Calls">${r["Support Calls"]}</td>
        <td data-label="Payment Delay">${r["Payment Delay"]}</td>
        <td data-label="Subscription">${escapeHtml(r["Subscription Type"])}</td>
        <td data-label="Contract">${escapeHtml(r["Contract Length"])}</td>
        <td data-label="Total Spend">$${Number(r["Total Spend"]).toFixed(0)}</td>
        <td data-label="Last Inter.">${r["Last Interaction"]}</td>
        <td data-label="Churn">
          <span class="pill ${r.Churn === 1 ? "pill-rose" : "pill-emerald"}">
            ${r.Churn === 1 ? "Churned (1)" : "Retained (0)"}
          </span>
        </td>
      </tr>`
      )
      .join("");
  } catch (err) {
    metaEl.textContent = "Error loading dataset rows.";
  }
}

function initExplorer() {
  const form = document.getElementById("explore-form");
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    state.explore.page = 1;
    loadExplore();
  });

  document.querySelectorAll(".explorer-table th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      const col = th.dataset.sort;
      if (state.explore.sort_by === col) {
        state.explore.sort_dir = state.explore.sort_dir === "asc" ? "desc" : "asc";
      } else {
        state.explore.sort_by = col;
        state.explore.sort_dir = "asc";
      }
      state.explore.page = 1;
      loadExplore();
    });
  });

  document.getElementById("exp-prev").addEventListener("click", () => {
    if (state.explore.page > 1) {
      state.explore.page -= 1;
      loadExplore();
    }
  });

  document.getElementById("exp-next").addEventListener("click", () => {
    if (state.explore.page < state.explore.total_pages) {
      state.explore.page += 1;
      loadExplore();
    }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  initAskForm();
  initPredictForm();
  initExplorer();
  loadOverview();
  loadExplore();
});

