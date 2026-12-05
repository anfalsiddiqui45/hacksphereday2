(function () {
  const state = {
    selectedArea: "all",
    data: {
      catalog: [],
      orders: [],
      decisions_queue: [],
      flagged_messages: [],
      trace_calls: [],
      full_run_tokens: 0,
      latest_update_tokens: 0
    }
  };

  async function refreshState() {
    const res = await fetch("/api/state");
    if (res.ok) {
      state.data = await res.json();
      renderAll();
    }
  }

  function showBotReply(payload) {
    const box = document.getElementById("bot-reply-text");
    if (!box || !payload) return;
    const r = payload.result || {};
    const parts = [];
    if (payload.transcript) parts.push(`Transcript: "${payload.transcript}"`);
    if (payload.ocr_text) parts.push(`OCR: "${payload.ocr_text}"`);
    if (r.question) parts.push(`Question: ${r.question}`);
    if (r.order && r.order.whatsapp_summary) parts.push(`WhatsApp: ${r.order.whatsapp_summary}`);
    if (r.flagged && r.flagged.reason) parts.push(`Flagged (${r.flagged.status}): ${r.flagged.reason}`);
    if (r.decision && r.decision.question) parts.push(`Owner Queue: ${r.decision.question}`);
    box.textContent = parts.length ? parts.join(" | ") : JSON.stringify(r);
  }

  async function setOrderStatus(orderId, status, decisionId = null) {
    const res = await fetch("/api/order/status", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ order_id: orderId, status, decision_id: decisionId })
    });
    if (res.ok) {
      const json = await res.json();
      state.data = json.state;
      renderAll();
    }
  }

  window.handleOrderStatus = setOrderStatus;

  function renderHeader() {
    document.getElementById("total-run-tokens").textContent = state.data.full_run_tokens || 0;
    document.getElementById("latest-update-tokens").textContent = state.data.latest_update_tokens || 0;
  }

  function renderTabs() {
    const tabs = [
      { id: "all", label: "All Views" },
      { id: "orders", label: "Orders" },
      { id: "stock", label: "Live Stock" },
      { id: "guardrails", label: "Guardrails" },
      { id: "trace", label: "Trace" }
    ];
    const el = document.getElementById("area-tabs");
    if (!el) return;
    el.innerHTML = "";
    tabs.forEach((t) => {
      const btn = document.createElement("button");
      btn.className = `tab-btn ${state.selectedArea === t.id ? "active" : ""}`;
      btn.textContent = t.label;
      btn.onclick = () => {
        state.selectedArea = t.id;
        renderAll();
      };
      el.appendChild(btn);
    });
  }

  function renderCards() {
    const grid = document.getElementById("area-cards");
    if (!grid) return;
    grid.innerHTML = "";
    const orders = state.data.orders || [];
    const totalSales = orders.reduce((acc, o) => acc + (Number(o.total) || 0), 0);
    const lowStockCount = (state.data.catalog || []).filter((p) => Number(p.stock) <= 5).length;
    const pendingDecisions = (state.data.decisions_queue || []).length;

    const cards = [
      { title: "Active Orders", tag: "orders", metric: `${orders.length} Orders`, desc: "Tracked across new, clarification, packed & delivered." },
      { title: "Daily Sales Total", tag: "revenue", metric: `Rs ${totalSales.toLocaleString()}`, desc: "Deterministic calculation with bulk & unit rules." },
      { title: "Low / Out Stock SKUs", tag: "stock", metric: `${lowStockCount} SKUs`, desc: "Live inventory after confirmed packing." },
      { title: "Owner Decisions", tag: "queue", metric: `${pendingDecisions} Pending`, desc: "One-tap approvals, complaints & packed edit alerts." }
    ];

    cards.forEach((c) => {
      const card = document.createElement("article");
      card.className = "area-card";
      card.innerHTML = `
        <div class="top-row"><span>${c.title}</span><code>${c.tag}</code></div>
        <div class="metric">${c.metric}</div>
        <p class="muted">${c.desc}</p>
      `;
      grid.appendChild(card);
    });
  }

  function renderOrdersAndDecisions() {
    const list = document.getElementById("decisions-list");
    if (!list) return;
    document.getElementById("active-area-badge").textContent = state.selectedArea;
    list.innerHTML = "";

    (state.data.decisions_queue || []).forEach((d) => {
      const box = document.createElement("div");
      box.className = "item-box flagged";
      box.innerHTML = `
        <div class="item-meta">OWNER DECISION · ${d.type} (${d.id})</div>
        <strong>${d.question}</strong>
        <p class="muted">From: ${d.sender} — ${d.message || ""}</p>
        <div style="display:flex;gap:8px;margin-top:6px;">
          <button class="tab-btn active" type="button" onclick="window.handleOrderStatus('${d.order_id || ""}', 'packed', '${d.id}')">One-Tap Approve</button>
        </div>
      `;
      list.appendChild(box);
    });

    const orders = state.data.orders || [];
    if (!orders.length && !(state.data.decisions_queue || []).length) {
      list.innerHTML = `<div class="item-box"><span class="muted">No orders yet. Send a customer message above to start.</span></div>`;
      return;
    }

    orders.slice().reverse().forEach((o) => {
      const linesHtml = (o.lines || [])
        .map((l) => `<li>${l.qty} ${l.unit} <strong>${l.name}</strong> — Rs ${l.line_total} ${l.changed ? "<code>UPDATED</code>" : ""}</li>`)
        .join("");

      const box = document.createElement("div");
      box.className = "item-box";
      box.innerHTML = `
        <div class="item-meta">${o.order_id} · v${o.version || 1} · STATUS: ${String(o.status).toUpperCase()} · TOTAL: Rs ${o.total}</div>
        <strong>${o.customer_name} (${o.phone})</strong>
        <ul style="padding-left:18px;font-size:0.86rem;color:#cbd5e1;">${linesHtml}</ul>
        ${o.question ? `<p class="reason-text">Clarification: ${o.question}</p>` : ""}
        <p class="muted" style="font-size:0.8rem;">WhatsApp: ${o.whatsapp_summary || ""}</p>
        <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:6px;">
          <button class="tab-btn" type="button" onclick="window.handleOrderStatus('${o.order_id}', 'packed')">Mark Packed</button>
          <button class="tab-btn" type="button" onclick="window.handleOrderStatus('${o.order_id}', 'delivered')">Mark Delivered</button>
          <a class="tab-btn active" href="/api/export/pdf/${o.order_id}" target="_blank">Download PDF</a>
        </div>
      `;
      list.appendChild(box);
    });
  }

  function renderFlaggedAndStock() {
    const list = document.getElementById("flagged-list");
    if (!list) return;
    list.innerHTML = "";

    (state.data.flagged_messages || []).slice().reverse().forEach((msg) => {
      const box = document.createElement("div");
      box.className = "item-box flagged";
      box.innerHTML = `
        <div class="item-meta">${msg.status} · ${msg.sender} (${msg.id})</div>
        <p>${msg.text}</p>
        <p class="reason-text">Reason: ${msg.reason}</p>
      `;
      list.appendChild(box);
    });

    (state.data.catalog || []).forEach((prod) => {
      const box = document.createElement("div");
      box.className = "item-box";
      box.innerHTML = `
        <div class="item-meta">${prod.sku} · STOCK: ${prod.stock} ${prod.unit}</div>
        <strong>${prod.name} — Rs ${prod.price} / ${prod.unit}</strong>
        <p class="muted">Aliases: ${(prod.aliases || []).join(", ")}</p>
      `;
      list.appendChild(box);
    });
  }

  function renderTrace() {
    const tbody = document.getElementById("trace-body");
    if (!tbody) return;
    tbody.innerHTML = "";
    (state.data.trace_calls || []).forEach((t) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>#${t.callNumber}</td>
        <td><code>${t.model}</code></td>
        <td><code>${t.area}</code></td>
        <td>
          <div><strong>In:</strong> ${t.inputPreview}</div>
          <div class="muted"><strong>Out:</strong> <code>${t.outputPreview}</code></div>
        </td>
        <td><strong>${t.totalTokens}</strong> <span class="muted">(${t.inputTokens} / ${t.outputTokens})</span></td>
      `;
      tbody.appendChild(tr);
    });
  }

  function renderAll() {
    renderHeader();
    renderTabs();
    renderCards();
    renderOrdersAndDecisions();
    renderFlaggedAndStock();
    renderTrace();
  }

  const formEl = document.getElementById("msg-form");
  if (formEl) {
    formEl.addEventListener("submit", async (e) => {
      e.preventDefault();
      const phone = document.getElementById("phone-input").value.trim();
      const text = document.getElementById("text-input").value.trim();
      const is_update = document.getElementById("is-update-check").checked;
      if (!text) return;

      const res = await fetch("/api/message", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ phone, text, is_update })
      });
      if (res.ok) {
        const json = await res.json();
        state.data = json.state;
        showBotReply(json);
        renderAll();
      } else {
        const errText = await res.text();
        document.getElementById("bot-reply-text").textContent = `Error (${res.status}): ${errText}`;
      }
    });
  }

  const voiceBtn = document.getElementById("send-voice-btn");
  if (voiceBtn) {
    voiceBtn.addEventListener("click", async () => {
      const fileInput = document.getElementById("voice-file");
      if (!fileInput || !fileInput.files.length) return;
      const fd = new FormData();
      fd.append("file", fileInput.files[0]);
      fd.append("phone", document.getElementById("phone-input").value.trim());
      fd.append("is_update", String(document.getElementById("is-update-check").checked));
      const res = await fetch("/api/voice", { method: "POST", body: fd });
      if (res.ok) {
        const json = await res.json();
        state.data = json.state;
        showBotReply(json);
        renderAll();
      }
    });
  }

  const imageBtn = document.getElementById("send-image-btn");
  if (imageBtn) {
    imageBtn.addEventListener("click", async () => {
      const fileInput = document.getElementById("image-file");
      if (!fileInput || !fileInput.files.length) return;
      const fd = new FormData();
      fd.append("file", fileInput.files[0]);
      fd.append("phone", document.getElementById("phone-input").value.trim());
      fd.append("is_update", String(document.getElementById("is-update-check").checked));
      const res = await fetch("/api/image", { method: "POST", body: fd });
      if (res.ok) {
        const json = await res.json();
        state.data = json.state;
        showBotReply(json);
        renderAll();
      }
    });
  }

  const resetBtn = document.getElementById("reset-btn");
  if (resetBtn) {
    resetBtn.addEventListener("click", async () => {
      const res = await fetch("/api/reset", { method: "POST" });
      if (res.ok) {
        const json = await res.json();
        state.data = json.state;
        renderAll();
      }
    });
  }

  renderAll();
  refreshState();
})();
