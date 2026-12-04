import {el, post, request} from "./api.js";

const SVG_NS = "http://www.w3.org/2000/svg";

function apiPatch(path, body) {
  return request(path, {
    method: "PATCH",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
  });
}

function fmtNum(n) {
  return Number(n || 0).toLocaleString();
}

function fmtBytes(bytes) {
  const b = Number(bytes || 0);
  if (b < 1024) return b + " B";
  if (b < 1024 * 1024) return (b / 1024).toFixed(1) + " KB";
  return (b / (1024 * 1024)).toFixed(2) + " MB";
}

function fmtTime(ts) {
  if (!ts) return "—";
  return String(ts).replace("T", " ").slice(0, 16);
}

function makeTable(headers, rows) {
  const wrap = el("div", undefined, "admin-table-wrap");
  const table = el("table", undefined, "admin-table");
  const thead = document.createElement("thead");
  const hr = document.createElement("tr");
  for (const h of headers) hr.append(el("th", h));
  thead.append(hr);
  const tbody = document.createElement("tbody");
  if (!rows.length) {
    const tr = document.createElement("tr");
    const td = el("td", "No records found.", "admin-empty");
    td.colSpan = headers.length;
    tr.append(td);
    tbody.append(tr);
  } else {
    for (const cells of rows) {
      const tr = document.createElement("tr");
      for (const cell of cells) {
        const td = document.createElement("td");
        if (cell instanceof Node) td.append(cell);
        else td.textContent = cell ?? "—";
        tr.append(td);
      }
      tbody.append(tr);
    }
  }
  table.append(thead, tbody);
  wrap.append(table);
  return wrap;
}

function renderDailyChart(daily) {
  const card = el("div", undefined, "admin-card");
  card.append(el("h3", "14-Day AI Activity & Tokens"));
  const w = 680, h = 150, padL = 28, padR = 12, padT = 14, padB = 26;
  const maxCalls = Math.max(1, ...daily.map(d => d.calls));
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.setAttribute("class", "admin-chart");
  const slotW = (w - padL - padR) / Math.max(1, daily.length);
  const barW = Math.max(10, slotW * 0.56);

  daily.forEach((d, idx) => {
    const cx = padL + idx * slotW + (slotW - barW) / 2;
    const bh = Math.round(((d.calls || 0) / maxCalls) * (h - padT - padB));
    const y = h - padB - bh;
    const rect = document.createElementNS(SVG_NS, "rect");
    rect.setAttribute("x", String(cx.toFixed(1)));
    rect.setAttribute("y", String(y));
    rect.setAttribute("width", String(barW.toFixed(1)));
    rect.setAttribute("height", String(Math.max(2, bh)));
    rect.setAttribute("rx", "3");
    rect.setAttribute("class", d.errors > 0 && d.calls === d.errors ? "bar-err" : "bar-ok");
    const tip = document.createElementNS(SVG_NS, "title");
    tip.textContent = `${d.day}: ${d.calls} calls · ${fmtNum(d.tokens)} tokens · ${d.errors} errors`;
    rect.append(tip);
    svg.append(rect);

    if (idx === 0 || idx === daily.length - 1 || idx % 3 === 0) {
      const lbl = document.createElementNS(SVG_NS, "text");
      lbl.setAttribute("x", String((cx + barW / 2).toFixed(1)));
      lbl.setAttribute("y", String(h - 7));
      lbl.setAttribute("text-anchor", "middle");
      lbl.textContent = d.day.slice(5);
      svg.append(lbl);
    }
  });
  card.append(svg);
  return card;
}

export function openAdmin(container, {onConfigChanged} = {}) {
  let activeTab = "overview";
  let userSearch = "";
  let activityFilter = {user_id: "", event_type: "", status: "", offset: 0, limit: 50};
  let statusNotice = "";
  let inlineEditor = null;

  const root = el("div", undefined, "admin-inner");
  const banner = el("div", "", "admin-banner");
  banner.hidden = true;
  const body = el("div", undefined, "admin-body");

  function setStatus(msg, isErr = false) {
    statusNotice = msg || "";
    banner.textContent = statusNotice;
    banner.className = "admin-banner" + (isErr ? " error" : "");
    banner.hidden = !statusNotice;
  }

  const head = el("div", undefined, "admin-header");
  const titleWrap = el("div");
  titleWrap.append(el("h2", "Admin Workstation"), el("p", "Users, telemetry, API key rotation & failover, and quotas", "admin-sub"));
  const tabs = el("div", undefined, "seg admin-tabs");
  const tabDefs = [
    ["overview", "Overview"],
    ["users", "Users"],
    ["activity", "Activity"],
    ["keys", "Providers & Keys"],
  ];
  const tabButtons = {};
  for (const [id, label] of tabDefs) {
    const btn = el("button", label);
    btn.type = "button";
    btn.onclick = () => {
      activeTab = id;
      inlineEditor = null;
      setStatus("");
      renderTab();
    };
    tabButtons[id] = btn;
    tabs.append(btn);
  }
  head.append(titleWrap, tabs);
  root.append(head, banner, body);
  container.replaceChildren(root);

  function syncTabState() {
    for (const [id, btn] of Object.entries(tabButtons)) {
      btn.classList.toggle("active", id === activeTab);
    }
  }

  async function renderOverview() {
    const data = await request("/admin/overview");
    const kpis = el("div", undefined, "admin-kpis");
    const cards = [
      ["Users", fmtNum(data.total_users), `${fmtNum(data.active_24h)} active 24h · ${fmtNum(data.suspended_users)} suspended`],
      ["Workspaces", fmtNum(data.total_sessions), `${fmtNum(data.total_datasets)} datasets`],
      ["DB Storage", fmtBytes(data.storage_bytes), "Turso / SQLite footprint"],
      ["AI Calls Today", fmtNum(data.calls_today), `${fmtNum(data.tokens_today)} tokens today`],
      ["Error Rate Today", `${data.error_rate_pct}%`, `${fmtNum(data.errors_today)} errors · ${fmtNum(data.active_keys)} active key(s)`],
    ];
    for (const [lbl, val, sub] of cards) {
      const c = el("div", undefined, "admin-kpi");
      c.append(el("span", lbl, "admin-kpi-lbl"), el("strong", val, "admin-kpi-val tabular"), el("small", sub, "admin-kpi-sub"));
      kpis.append(c);
    }

    const modelsCard = el("div", undefined, "admin-card");
    modelsCard.append(el("h3", "Usage by Model"));
    const mRows = data.top_models.map(m => [
      m.model,
      fmtNum(m.calls),
      fmtNum(m.tokens),
      `${fmtNum(m.avg_latency_ms)} ms`,
      fmtNum(m.errors),
    ]);
    modelsCard.append(makeTable(["Model", "Calls", "Tokens", "Avg Latency", "Errors"], mRows));
    body.replaceChildren(kpis, renderDailyChart(data.daily), modelsCard);
  }

  async function renderUsers() {
    const data = await request("/admin/users?q=" + encodeURIComponent(userSearch));
    const toolbar = el("div", undefined, "admin-filters");
    const search = el("input");
    search.type = "search";
    search.placeholder = "Search users by email or name…";
    search.value = userSearch;
    const goBtn = el("button", "Search", "btn btn-subtle");
    goBtn.type = "button";
    const runSearch = () => { userSearch = search.value.trim(); renderTab(); };
    goBtn.onclick = runSearch;
    search.onkeydown = e => { if (e.key === "Enter") runSearch(); };
    toolbar.append(search, goBtn);

    const panel = el("div", undefined, "admin-card");
    panel.append(toolbar);
    if (inlineEditor) panel.append(inlineEditor);

    const rows = data.items.map(u => {
      const who = el("div", undefined, "admin-cell-stack");
      who.append(el("strong", u.email), el("small", u.name || "—"));

      const badges = el("div", undefined, "admin-badges");
      badges.append(el("span", u.role, "admin-badge " + (u.role === "admin" ? "role-admin" : "")));
      badges.append(el("span", u.status, "admin-badge " + (u.status === "suspended" ? "status-bad" : "status-ok")));
      badges.append(el("span", u.email_verified ? "verified" : "unverified", "admin-badge " + (u.email_verified ? "status-ok" : "")));

      const quotaText = u.rate_limit_day !== null && u.rate_limit_day !== undefined ? `${u.rate_limit_day}/day` : "Global default";

      const actions = el("div", undefined, "admin-actions");
      const actBtn = el("button", "Activity", "btn btn-subtle");
      actBtn.onclick = () => {
        activityFilter.user_id = u.id;
        activityFilter.offset = 0;
        activeTab = "activity";
        renderTab();
      };
      const quotaBtn = el("button", "Quota", "btn btn-subtle");
      quotaBtn.onclick = () => {
        const box = el("form", undefined, "admin-inline-edit");
        box.append(el("span", `Daily request limit for ${u.email} (blank = global default):`));
        const inp = el("input");
        inp.type = "number";
        inp.min = "0";
        inp.max = "10000";
        inp.value = u.rate_limit_day ?? "";
        const save = el("button", "Save", "btn btn-primary");
        save.type = "submit";
        const cancel = el("button", "Cancel", "btn btn-subtle");
        cancel.type = "button";
        cancel.onclick = () => { inlineEditor = null; renderTab(); };
        box.onsubmit = async ev => {
          ev.preventDefault();
          const val = inp.value.trim();
          try {
            await apiPatch(`/admin/users/${u.id}`, val === "" ? {clear_rate_limit: true} : {rate_limit_day: Number(val)});
            inlineEditor = null;
            setStatus(`Updated daily quota for ${u.email}.`);
            renderTab();
          } catch (err) { setStatus(err.message, true); }
        };
        box.append(inp, save, cancel);
        inlineEditor = box;
        renderTab();
      };
      const suspBtn = el("button", u.status === "suspended" ? "Activate" : "Suspend", "btn btn-subtle");
      suspBtn.onclick = async () => {
        try {
          await apiPatch(`/admin/users/${u.id}`, {status: u.status === "suspended" ? "active" : "suspended"});
          setStatus(`Updated status for ${u.email}.`);
          renderTab();
        } catch (err) { setStatus(err.message, true); }
      };
      const outBtn = el("button", "Force sign-out", "btn btn-subtle");
      outBtn.onclick = async () => {
        try {
          await apiPatch(`/admin/users/${u.id}`, {force_logout: true});
          setStatus(`Revoked active sessions for ${u.email}.`);
          renderTab();
        } catch (err) { setStatus(err.message, true); }
      };
      const roleBtn = el("button", u.role === "admin" ? "Demote" : "Make Admin", "btn btn-subtle");
      roleBtn.onclick = async () => {
        try {
          await apiPatch(`/admin/users/${u.id}`, {role: u.role === "admin" ? "user" : "admin"});
          setStatus(`Updated role for ${u.email}.`);
          renderTab();
        } catch (err) { setStatus(err.message, true); }
      };
      const pwBtn = el("button", "Reset PW", "btn btn-subtle");
      pwBtn.onclick = () => {
        const box = el("form", undefined, "admin-inline-edit");
        box.append(el("span", `Set temporary password for ${u.email} (min 8 chars):`));
        const inp = el("input");
        inp.type = "password";
        inp.required = true;
        inp.minLength = 8;
        inp.maxLength = 128;
        inp.placeholder = "New password";
        const save = el("button", "Save PW", "btn btn-primary");
        save.type = "submit";
        const cancel = el("button", "Cancel", "btn btn-subtle");
        cancel.type = "button";
        cancel.onclick = () => { inlineEditor = null; renderTab(); };
        box.onsubmit = async ev => {
          ev.preventDefault();
          try {
            await apiPatch(`/admin/users/${u.id}`, {new_password: inp.value});
            inlineEditor = null;
            setStatus(`Password reset and sessions revoked for ${u.email}.`);
            renderTab();
          } catch (err) { setStatus(err.message, true); }
        };
        box.append(inp, save, cancel);
        inlineEditor = box;
        renderTab();
      };
      actions.append(actBtn, quotaBtn, suspBtn, outBtn, roleBtn, pwBtn);
      if (!u.email_verified) {
        const verBtn = el("button", "Verify", "btn btn-subtle");
        verBtn.onclick = async () => {
          try {
            await apiPatch(`/admin/users/${u.id}`, {verify_email: true});
            setStatus(`Verified ${u.email}.`);
            renderTab();
          } catch (err) { setStatus(err.message, true); }
        };
        actions.append(verBtn);
      }
      return [
        who,
        badges,
        `${fmtNum(u.workspaces)} ws · ${fmtNum(u.datasets)} ds · ${fmtBytes(u.storage_bytes)}`,
        `${fmtNum(u.calls_today)} today / ${fmtNum(u.calls_total)} total`,
        fmtNum(u.tokens_total),
        quotaText,
        fmtTime(u.last_seen),
        actions,
      ];
    });
    panel.append(makeTable(["User", "Status", "Data", "AI Calls", "Tokens", "Quota", "Last Active", "Actions"], rows));
    body.replaceChildren(panel);
  }

  async function renderActivity() {
    const qs = new URLSearchParams();
    if (activityFilter.user_id) qs.set("user_id", activityFilter.user_id);
    if (activityFilter.event_type) qs.set("event_type", activityFilter.event_type);
    if (activityFilter.status) qs.set("status", activityFilter.status);
    qs.set("limit", String(activityFilter.limit));
    qs.set("offset", String(activityFilter.offset));

    const [act, usersRes] = await Promise.all([
      request("/admin/activity?" + qs.toString()),
      request("/admin/users"),
    ]);

    const bar = el("div", undefined, "admin-filters");
    const uSel = document.createElement("select");
    uSel.add(new Option("All users", ""));
    for (const u of usersRes.items) uSel.add(new Option(u.email, u.id));
    uSel.value = activityFilter.user_id;
    uSel.onchange = () => { activityFilter.user_id = uSel.value; activityFilter.offset = 0; renderTab(); };

    const tSel = document.createElement("select");
    tSel.add(new Option("All events", ""));
    for (const ev of ["register", "email_verified", "login", "upload", "chat", "dashboard_built", "dataset_edit", "dataset_edit_applied", "repair", "rate_limited", "llm_error", "admin_user_update", "admin_key_add", "admin_key_update", "admin_limits_update"]) {
      tSel.add(new Option(ev, ev));
    }
    tSel.value = activityFilter.event_type;
    tSel.onchange = () => { activityFilter.event_type = tSel.value; activityFilter.offset = 0; renderTab(); };

    const errLbl = el("label", undefined, "admin-check");
    const errChk = document.createElement("input");
    errChk.type = "checkbox";
    errChk.checked = activityFilter.status === "error";
    errChk.onchange = () => { activityFilter.status = errChk.checked ? "error" : ""; activityFilter.offset = 0; renderTab(); };
    errLbl.append(errChk, document.createTextNode(" Errors only"));

    const refBtn = el("button", "Refresh", "btn btn-subtle");
    refBtn.onclick = () => renderTab();

    const expQs = new URLSearchParams();
    if (activityFilter.user_id) expQs.set("user_id", activityFilter.user_id);
    if (activityFilter.event_type) expQs.set("event_type", activityFilter.event_type);
    if (activityFilter.status) expQs.set("status", activityFilter.status);
    const expLink = el("a", "Export CSV", "btn btn-subtle");
    expLink.href = "/api/admin/activity/export?" + expQs.toString();

    bar.append(uSel, tSel, errLbl, refBtn, expLink);

    const rows = act.items.map(a => {
      const badge = el("span", a.status, "admin-badge " + (a.status === "error" ? "status-bad" : "status-ok"));
      const tok = a.prompt_tokens || a.completion_tokens ? `${fmtNum(a.prompt_tokens)} + ${fmtNum(a.completion_tokens)}` : "—";
      return [
        fmtTime(a.created),
        a.user_email,
        a.event_type,
        badge,
        a.model || "—",
        tok,
        a.latency_ms ? `${a.latency_ms} ms` : "—",
        a.detail || "—",
      ];
    });

    const pager = el("div", undefined, "admin-pager");
    pager.append(el("span", `Showing ${act.items.length} of ${fmtNum(act.total)}`));
    const prev = el("button", "Previous", "btn btn-subtle");
    prev.disabled = activityFilter.offset === 0;
    prev.onclick = () => { activityFilter.offset = Math.max(0, activityFilter.offset - activityFilter.limit); renderTab(); };
    const next = el("button", "Next", "btn btn-subtle");
    next.disabled = activityFilter.offset + act.items.length >= act.total;
    next.onclick = () => { activityFilter.offset += activityFilter.limit; renderTab(); };
    pager.append(prev, next);

    const panel = el("div", undefined, "admin-card");
    panel.append(bar, makeTable(["Time", "User", "Event", "Status", "Model", "Tokens (P+C)", "Latency", "Detail"], rows), pager);
    body.replaceChildren(panel);
  }

  async function renderKeys() {
    const [keysData, limitsData, emailData] = await Promise.all([
      request("/admin/keys"),
      request("/admin/limits"),
      request("/admin/email"),
    ]);

    const vaultCard = el("div", undefined, "admin-card");
    vaultCard.append(el("h3", "API Key Rotation & Failover Vault"));
    vaultCard.append(el("p", `Active requests use the highest-priority enabled key and automatically fail over on 429/503/504 errors. Fallback env/single key: ${keysData.fallback.base_url} (${keysData.fallback.model}${keysData.fallback.has_api_key ? ", " + keysData.fallback.api_key_hint : ", no key"}).`, "admin-sub"));
    if (inlineEditor) vaultCard.append(inlineEditor);

    let seenPrimary = false;
    const keyRows = keysData.items.map(k => {
      const badges = el("div", undefined, "admin-badges");
      if (k.enabled && !seenPrimary) {
        seenPrimary = true;
        badges.append(el("span", "PRIMARY", "admin-badge role-admin"));
      } else {
        badges.append(el("span", k.enabled ? "Standby" : "Disabled", "admin-badge " + (k.enabled ? "status-ok" : "")));
      }
      const actions = el("div", undefined, "admin-actions");
      const priBtn = el("button", "Set primary", "btn btn-subtle");
      priBtn.onclick = async () => {
        try {
          await apiPatch(`/admin/keys/${k.id}`, {make_primary: true});
          if (onConfigChanged) await onConfigChanged();
          setStatus(`Promoted ${k.label} to primary.`);
          renderTab();
        } catch (err) { setStatus(err.message, true); }
      };
      const rotBtn = el("button", "Rotate key", "btn btn-subtle");
      rotBtn.onclick = () => {
        const box = el("form", undefined, "admin-inline-edit");
        box.append(el("span", `New API key for ${k.label}:`));
        const inp = el("input");
        inp.type = "password";
        inp.required = true;
        inp.placeholder = "Paste rotated API key";
        const save = el("button", "Save key", "btn btn-primary");
        save.type = "submit";
        const cancel = el("button", "Cancel", "btn btn-subtle");
        cancel.type = "button";
        cancel.onclick = () => { inlineEditor = null; renderTab(); };
        box.onsubmit = async ev => {
          ev.preventDefault();
          try {
            await apiPatch(`/admin/keys/${k.id}`, {api_key: inp.value.trim()});
            inlineEditor = null;
            if (onConfigChanged) await onConfigChanged();
            setStatus(`Rotated API key for ${k.label}.`);
            renderTab();
          } catch (err) { setStatus(err.message, true); }
        };
        box.append(inp, save, cancel);
        inlineEditor = box;
        renderTab();
      };
      const testBtn = el("button", "Test", "btn btn-subtle");
      testBtn.onclick = async () => {
        testBtn.disabled = true;
        try {
          const res = await post(`/admin/keys/${k.id}/test`, {});
          setStatus(res.ok ? `${k.label}: OK (${res.latency_ms} ms)` : `${k.label} failed: ${res.detail}`, !res.ok);
          renderTab();
        } catch (err) { setStatus(err.message, true); }
        finally { testBtn.disabled = false; }
      };
      const togBtn = el("button", k.enabled ? "Disable" : "Enable", "btn btn-subtle");
      togBtn.onclick = async () => {
        try {
          await apiPatch(`/admin/keys/${k.id}`, {enabled: !k.enabled});
          if (onConfigChanged) await onConfigChanged();
          renderTab();
        } catch (err) { setStatus(err.message, true); }
      };
      const delBtn = el("button", "Delete", "btn btn-subtle");
      delBtn.dataset.confirm = "";
      delBtn.onclick = async () => {
        if (!delBtn.dataset.confirm) {
          delBtn.dataset.confirm = "1";
          delBtn.textContent = "Confirm delete?";
          setTimeout(() => {
            if (delBtn.isConnected) { delBtn.dataset.confirm = ""; delBtn.textContent = "Delete"; }
          }, 4000);
          return;
        }
        try {
          await request(`/admin/keys/${k.id}`, {method: "DELETE"});
          if (onConfigChanged) await onConfigChanged();
          setStatus(`Removed ${k.label}.`);
          renderTab();
        } catch (err) { setStatus(err.message, true); }
      };
      actions.append(priBtn, rotBtn, testBtn, togBtn, delBtn);
      return [
        k.label,
        badges,
        k.base_url,
        k.model,
        k.api_key_hint,
        `${fmtNum(k.requests_count)} req · ${fmtNum(k.tokens_total)} tok`,
        k.last_error || "—",
        actions,
      ];
    });
    vaultCard.append(makeTable(["Label", "Role", "Base URL", "Model", "Key", "Usage", "Last Error", "Actions"], keyRows));

    const addForm = el("form", undefined, "admin-card admin-form-grid");
    addForm.append(el("h3", "Add Provider Key"));
    const grid = el("div", undefined, "admin-grid-inputs");
    const fLabel = el("input"); fLabel.required = true; fLabel.placeholder = "Label (e.g. Groq Primary)";
    const fBase = el("input"); fBase.type = "url"; fBase.required = true; fBase.value = "https://api.groq.com/openai/v1";
    const fModel = el("input"); fModel.required = true; fModel.value = "openai/gpt-oss-120b";
    const fKey = el("input"); fKey.type = "password"; fKey.required = true; fKey.placeholder = "API Key";
    const fPri = el("input"); fPri.type = "number"; fPri.min = "1"; fPri.max = "10000"; fPri.value = "10";
    grid.append(fLabel, fBase, fModel, fKey, fPri);
    const addBtn = el("button", "Add Key", "btn btn-primary");
    addBtn.type = "submit";
    addForm.append(grid, addBtn);
    addForm.onsubmit = async ev => {
      ev.preventDefault();
      try {
        await post("/admin/keys", {
          label: fLabel.value.trim(),
          base_url: fBase.value.trim(),
          model: fModel.value.trim(),
          api_key: fKey.value.trim(),
          priority: Number(fPri.value || 100),
          enabled: true,
        });
        if (onConfigChanged) await onConfigChanged();
        setStatus("Added key to vault.");
        renderTab();
      } catch (err) { setStatus(err.message, true); }
    };

    const limCard = el("form", undefined, "admin-card admin-form-grid");
    limCard.append(el("h3", "Global Quotas & Upload Limit"));
    const lGrid = el("div", undefined, "admin-grid-inputs");
    const lMin = el("label", "Requests / min", "auth-field"), iMin = el("input");
    iMin.type = "number"; iMin.min = "0"; iMin.max = "120"; iMin.value = limitsData.rate_limit_per_min; lMin.append(iMin);
    const lDay = el("label", "Requests / day", "auth-field"), iDay = el("input");
    iDay.type = "number"; iDay.min = "0"; iDay.max = "5000"; iDay.value = limitsData.rate_limit_per_day; lDay.append(iDay);
    const lUp = el("label", "Max upload (MB)", "auth-field"), iUp = el("input");
    iUp.type = "number"; iUp.min = "1"; iUp.max = "50"; iUp.value = limitsData.max_upload_mb; lUp.append(iUp);
    lGrid.append(lMin, lDay, lUp);
    const lBtn = el("button", "Save Quotas", "btn btn-primary");
    lBtn.type = "submit";
    limCard.append(lGrid, lBtn);
    limCard.onsubmit = async ev => {
      ev.preventDefault();
      try {
        await post("/admin/limits", {
          rate_limit_per_min: Number(iMin.value),
          rate_limit_per_day: Number(iDay.value),
          max_upload_mb: Number(iUp.value),
        });
        if (onConfigChanged) await onConfigChanged();
        setStatus("Saved global quotas & upload limit.");
      } catch (err) { setStatus(err.message, true); }
    };

    const mailCard = el("form", undefined, "admin-card admin-form-grid");
    mailCard.append(el("h3", "Email OTP Verification"));
    mailCard.append(el("p", (emailData.verification_enabled ? "Status: ACTIVE on sign-up. " : "Status: OFF (users sign in immediately). ") + "Render Free blocks outbound SMTP (ports 465/587), so use Brevo (free 300/day HTTPS API) or Resend.", "admin-sub"));
    const mGrid = el("div", undefined, "admin-grid-inputs");
    const eBrevo = el("input"); eBrevo.type = "password"; eBrevo.placeholder = emailData.brevo_hint ? `Brevo (${emailData.brevo_hint})` : "Brevo API Key (Recommended)";
    const eResend = el("input"); eResend.type = "password"; eResend.placeholder = emailData.resend_hint ? `Resend (${emailData.resend_hint})` : "Or Resend API Key";
    const eFrom = el("input"); eFrom.placeholder = "From Address (mail.sohamjadhav@gmail.com)"; eFrom.value = emailData.email_from || "";
    const eHost = el("input"); eHost.placeholder = "Optional SMTP Host"; eHost.value = emailData.smtp_host || "";
    const ePort = el("input"); ePort.type = "number"; ePort.placeholder = "SMTP Port (587)"; ePort.value = emailData.smtp_port || 587;
    const eUser = el("input"); eUser.placeholder = "Optional SMTP User"; eUser.value = emailData.smtp_user || "";
    const ePass = el("input"); ePass.type = "password"; ePass.placeholder = emailData.smtp_pass_hint ? `SMTP (${emailData.smtp_pass_hint})` : "Optional SMTP Password";
    mGrid.append(eBrevo, eResend, eFrom, eHost, ePort, eUser, ePass);
    const reqLbl = el("label", undefined, "admin-check");
    const reqChk = document.createElement("input");
    reqChk.type = "checkbox";
    reqChk.checked = Boolean(emailData.verification_enabled);
    reqLbl.append(reqChk, document.createTextNode(" Require 6-digit email verification for new accounts"));
    const mActions = el("div", undefined, "admin-actions");
    const mBtn = el("button", "Save Email Settings", "btn btn-primary");
    mBtn.type = "submit";
    const mTest = el("button", "Send Test Email", "btn btn-subtle");
    mTest.type = "button";
    mTest.onclick = async () => {
      mTest.disabled = true;
      try {
        const res = await post("/admin/email/test", {});
        setStatus(res.ok ? `Sent test verification email to ${res.to}.` : `Test email failed: ${res.detail}`, !res.ok);
      } catch (err) { setStatus(err.message, true); }
      finally { mTest.disabled = false; }
    };
    mActions.append(mBtn, mTest);
    mailCard.append(mGrid, reqLbl, mActions);
    mailCard.onsubmit = async ev => {
      ev.preventDefault();
      try {
        await post("/admin/email", {
          brevo_api_key: eBrevo.value.trim() || null,
          smtp_host: eHost.value.trim(),
          smtp_port: Number(ePort.value || 587),
          smtp_user: eUser.value.trim(),
          smtp_pass: ePass.value.trim() || null,
          resend_api_key: eResend.value.trim() || null,
          email_from: eFrom.value.trim(),
          require_verification: reqChk.checked,
        });
        setStatus("Saved email verification settings.");
        renderTab();
      } catch (err) { setStatus(err.message, true); }
    };

    body.replaceChildren(vaultCard, addForm, limCard, mailCard);
  }

  async function renderTab() {
    syncTabState();
    body.replaceChildren(el("p", "Loading…", "admin-sub"));
    try {
      if (activeTab === "overview") await renderOverview();
      else if (activeTab === "users") await renderUsers();
      else if (activeTab === "activity") await renderActivity();
      else await renderKeys();
    } catch (err) {
      setStatus(err.message, true);
      body.replaceChildren();
    }
  }

  renderTab();
}
