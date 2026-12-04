/* Copilot for DS · In-Frame Visualization & UI Kit (window.DS) */
(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const themeRenderers = new Map();
  const resizeObservers = new WeakMap();
  const themeCallbacks = new Set();

  function resolve(target) {
    if (!target) return null;
    return typeof target === "string" ? document.querySelector(target) : target;
  }

  function clear(el) {
    while (el.firstChild) el.removeChild(el.firstChild);
  }

  function dom(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function svgEl(tag, attrs = {}, text) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== undefined && v !== null) node.setAttribute(k, String(v));
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function getVal(row, accessor) {
    if (typeof accessor === "function") return accessor(row);
    return row ? row[accessor] : undefined;
  }

  function toNum(v) {
    if (v === null || v === undefined || v === "") return NaN;
    const n = Number(v);
    return Number.isFinite(n) ? n : NaN;
  }

  function colors() {
    const cs = getComputedStyle(document.documentElement);
    const pick = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
    const c1 = pick("--c1", "#1e293b");
    const c2 = pick("--c2", "#2563eb");
    const c3 = pick("--c3", "#0f766e");
    const c4 = pick("--c4", "#d97706");
    const c5 = pick("--c5", "#94a3b8");
    return {
      ink: pick("--ink", "#0f172a"),
      sec: pick("--sec", "#475569"),
      muted: pick("--muted", "#64748b"),
      paper: pick("--paper", "#ffffff"),
      subtle: pick("--subtle", "#f7f8fa"),
      well: pick("--well", "#e6e8ec"),
      track: pick("--track", "#eef2f6"),
      line: pick("--line", "rgba(15,23,42,0.08)"),
      lineStrong: pick("--line-strong", "rgba(15,23,42,0.14)"),
      accent: pick("--accent", "#2563eb"),
      pos: pick("--pos", "#0f766e"),
      neg: pick("--neg", "#be123c"),
      c1, c2, c3, c4, c5,
      palette: [c1, c2, c3, c4, c5],
    };
  }

  function bindResponsive(el, drawFn) {
    themeRenderers.set(el, drawFn);
    if (!resizeObservers.has(el) && typeof ResizeObserver !== "undefined") {
      let lastW = Math.round(el.getBoundingClientRect().width);
      const ro = new ResizeObserver(entries => {
        const w = Math.round(entries[0]?.contentRect?.width || 0);
        if (w > 0 && Math.abs(w - lastW) > 4) {
          lastW = w;
          const fn = themeRenderers.get(el);
          if (fn) fn();
        }
      });
      ro.observe(el);
      resizeObservers.set(el, ro);
    }
    drawFn();
  }

  if (typeof MutationObserver !== "undefined") {
    const mo = new MutationObserver(() => {
      for (const [el, fn] of themeRenderers.entries()) {
        if (document.contains(el)) fn();
        else themeRenderers.delete(el);
      }
      for (const cb of themeCallbacks) cb(document.documentElement.dataset.theme || "light");
    });
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  }

  function safeDecimals(d, fallback = 0) {
    if (typeof d !== "number" || !Number.isFinite(d)) return fallback;
    return Math.max(0, Math.min(20, Math.trunc(d)));
  }

  function formatLabelValue(val) {
    if (val instanceof Date && !Number.isNaN(val.getTime())) {
      return val.toISOString().slice(0, 10);
    }
    return String(val ?? "");
  }

  // Formatting helpers
  const fmt = {
    num(v, decimals = 0) {
      const n = toNum(v);
      if (Number.isNaN(n)) return "—";
      const d = safeDecimals(decimals, 0);
      return n.toLocaleString("en-US", {
        minimumFractionDigits: d,
        maximumFractionDigits: d,
      });
    },
    currency(v, symbol = "$", decimals = null) {
      const n = toNum(v);
      if (Number.isNaN(n)) return "—";
      const decArg = typeof symbol === "number" ? symbol : decimals;
      const sym = typeof symbol === "string" && symbol !== "," ? symbol : "$";
      const abs = Math.abs(n);
      const autoD = abs > 0 && abs < 100 && !Number.isInteger(n) ? 2 : 0;
      const d = typeof decArg === "number" && Number.isFinite(decArg) ? safeDecimals(decArg, autoD) : autoD;
      const locale = sym === "₹" ? "en-IN" : "en-US";
      const sign = n < 0 ? "-" : "";
      return sign + sym + abs.toLocaleString(locale, {
        minimumFractionDigits: d,
        maximumFractionDigits: d,
      });
    },
    compact(v, symbol = "") {
      const n = toNum(v);
      if (Number.isNaN(n)) return "—";
      const sym = typeof symbol === "string" ? symbol : "";
      const sign = n < 0 ? "-" : "";
      const abs = Math.abs(n);
      if (abs >= 1e9) return sign + sym + (abs / 1e9).toFixed(abs >= 1e10 ? 0 : 1).replace(/\.0$/, "") + "B";
      if (abs >= 1e6) return sign + sym + (abs / 1e6).toFixed(abs >= 1e7 ? 0 : 1).replace(/\.0$/, "") + "M";
      if (abs >= 1e3) return sign + sym + (abs / 1e3).toFixed(abs >= 1e4 ? 0 : 1).replace(/\.0$/, "") + "k";
      if (abs === 0) return sym + "0";
      const d = abs < 10 && !Number.isInteger(abs) ? 1 : 0;
      return sign + sym + abs.toFixed(d);
    },
    pct(v, decimals = 1) {
      const n = toNum(v);
      if (Number.isNaN(n)) return "—";
      const d = safeDecimals(decimals, 1);
      return n.toFixed(d) + "%";
    },
    signed(v, formatter) {
      const n = toNum(v);
      if (Number.isNaN(n)) return "—";
      const fn = typeof formatter === "function" ? formatter : null;
      const rendered = fn ? fn(n) : fmt.num(n);
      return n > 0 && !String(rendered).startsWith("+") ? "+" + rendered : rendered;
    },
    shortDate(val) {
      if (val instanceof Date && !Number.isNaN(val.getTime())) {
        const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
        return `${months[val.getUTCMonth()]} ${val.getUTCDate()}`;
      }
      const s = String(val ?? "");
      const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(s);
      if (m) {
        const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
        const mi = Number(m[2]) - 1;
        if (mi >= 0 && mi < 12) return `${months[mi]} ${Number(m[3])}`;
      }
      const ym = /^(\d{4})-(\d{2})$/.exec(s);
      if (ym) {
        const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
        const mi = Number(ym[2]) - 1;
        if (mi >= 0 && mi < 12) return `${months[mi]} '${ym[1].slice(2)}`;
      }
      return s.length > 14 ? s.slice(0, 13) + "…" : s;
    },
    delta(cur, base, opts = {}) {
      const c = toNum(cur);
      const b = toNum(base);
      if (Number.isNaN(c) || Number.isNaN(b)) return null;
      const mode = opts.mode || "pct";
      const label = opts.label || "vs v1";
      const decimals = opts.decimals ?? 1;
      const symbol = opts.symbol || "";
      let diff = 0;
      if (mode === "pct") {
        if (b === 0) return c === 0 ? { matched: true, label } : null;
        diff = ((c - b) / Math.abs(b)) * 100;
      } else {
        diff = c - b;
      }
      if (Math.abs(diff) < 0.05) {
        return { matched: true, label: `Matches ${label.replace(/^vs\s+/i, "")} baseline` };
      }
      const good = opts.invert ? diff < 0 : diff > 0;
      const cls = good ? "ds-pos" : "ds-neg";
      const sign = diff > 0 ? "+" : "";
      let valueText = "";
      if (mode === "pct") valueText = `${sign}${diff.toFixed(decimals)}%`;
      else if (mode === "pts") valueText = `${sign}${diff.toFixed(decimals)} pts`;
      else valueText = symbol ? fmt.signed(diff, x => fmt.currency(x, symbol, decimals)) : `${sign}${fmt.num(diff, decimals)}`;
      return { matched: false, valueText, label, cls, diff };
    },
  };

  // Singleton Popover
  let popEl = null;
  function ensurePopover() {
    if (!popEl || !document.body.contains(popEl)) {
      popEl = dom("div", "ds-popover tabular");
      document.body.appendChild(popEl);
    }
    return popEl;
  }

  const popover = {
    show(event, title, rows = []) {
      const el = ensurePopover();
      clear(el);
      if (title) el.appendChild(dom("div", "ds-pop-title", title));
      for (const r of rows) {
        if (!r) continue;
        const [lbl, val] = Array.isArray(r) ? r : [r.label, r.value];
        const rowNode = dom("div", "ds-pop-row");
        rowNode.appendChild(dom("span", "", lbl));
        rowNode.appendChild(dom("span", "ds-pop-val", val));
        el.appendChild(rowNode);
      }
      el.style.opacity = "1";
      const rect = el.getBoundingClientRect();
      const vw = window.innerWidth || 800;
      const vh = window.innerHeight || 600;
      const cx = event?.clientX ?? vw / 2;
      const cy = event?.clientY ?? vh / 2;
      const left = Math.max(8, Math.min(vw - rect.width - 10, cx + 14));
      const top = Math.max(8, Math.min(vh - rect.height - 10, cy - Math.min(44, rect.height / 2)));
      el.style.left = `${left}px`;
      el.style.top = `${top}px`;
    },
    hide() {
      if (popEl) popEl.style.opacity = "0";
    },
  };

  function normalizeOption(o) {
    if (typeof o === "object" && o !== null) {
      const val = o.value ?? o.id ?? o.key ?? o.label ?? "";
      return { value: val, label: String(o.label ?? val) };
    }
    return { value: o, label: String(o) };
  }

  // Controls
  function segmented(target, { options = [], value, onChange, id } = {}) {
    const host = resolve(target);
    if (!host) return null;
    clear(host);
    const wrap = host.classList.contains("ds-seg") ? host : dom("div", "ds-seg");
    if (id && wrap !== host) wrap.id = id;
    let current = value;
    const normalized = options.map(normalizeOption);
    if (current === undefined && normalized.length) current = normalized[0].value;
    const buttons = normalized.map(opt => {
      const btn = dom("button", "", opt.label);
      btn.type = "button";
      const active = String(opt.value) === String(current);
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
      btn.dataset.value = String(opt.value);
      btn.addEventListener("click", () => {
        if (String(current) === String(opt.value)) return;
        current = opt.value;
        for (const b of buttons) {
          const isAct = b === btn;
          b.classList.toggle("active", isAct);
          b.setAttribute("aria-pressed", isAct ? "true" : "false");
        }
        if (onChange) onChange(current);
      });
      wrap.appendChild(btn);
      return btn;
    });
    if (wrap !== host) host.appendChild(wrap);
    return wrap;
  }

  function select(target, { options = [], value, onChange, id, ariaLabel } = {}) {
    const host = resolve(target);
    if (!host) return null;
    const sel = host.tagName === "SELECT" ? host : dom("select", "ds-select");
    sel.classList.add("ds-select");
    if (id && sel !== host) sel.id = id;
    if (ariaLabel) sel.setAttribute("aria-label", ariaLabel);
    clear(sel);
    const normalized = options.map(normalizeOption);
    for (const opt of normalized) {
      const o = dom("option", "", opt.label);
      o.value = String(opt.value);
      if (value !== undefined && String(opt.value) === String(value)) o.selected = true;
      sel.appendChild(o);
    }
    sel.onchange = () => {
      if (onChange) onChange(sel.value);
    };
    if (sel !== host) {
      clear(host);
      host.appendChild(sel);
    }
    return sel;
  }

  // Unboxed KPI Strip
  function kpis(target, items = []) {
    const host = resolve(target);
    if (!host) return;
    clear(host);
    host.classList.add("ds-kpis");
    const count = Math.max(1, Math.min(5, items.length));
    host.style.setProperty("--kpi-cols", String(count));
    for (const item of items) {
      if (!item) continue;
      const cell = dom("div", "ds-kpi");
      cell.appendChild(dom("div", "ds-kpi-label", item.label || ""));
      let valCls = "ds-kpi-value tabular";
      if (item.tone === "pos") valCls += " ds-pos";
      else if (item.tone === "neg") valCls += " ds-neg";
      const valNode = dom("div", valCls, item.value ?? "—");
      if (item.id) valNode.id = item.id;
      if (item.metric) valNode.dataset.metric = item.metric;
      cell.appendChild(valNode);

      if (item.delta || item.sub) {
        const subNode = dom("div", "ds-kpi-sub tabular");
        if (item.delta) {
          if (item.delta.matched) {
            subNode.appendChild(dom("span", "", item.delta.label));
          } else {
            subNode.appendChild(dom("span", item.delta.cls || "", item.delta.valueText));
            if (item.delta.label) subNode.appendChild(dom("span", "", item.delta.label));
          }
        } else if (item.sub) {
          subNode.appendChild(dom("span", "", item.sub));
        }
        cell.appendChild(subNode);
      }
      host.appendChild(cell);
    }
  }

  function niceStep(maxVal, targetTicks = 4) {
    if (!(maxVal > 0)) return 1;
    const rough = maxVal / targetTicks;
    const pow = Math.pow(10, Math.floor(Math.log10(rough)));
    const norm = rough / pow;
    const mult = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10;
    return mult * pow;
  }

  // Bar Chart (vertical single/paired/diverging or horizontal ranked)
  function bars(target, opts = {}) {
    const host = resolve(target);
    if (!host) return;
    const orientation = opts.orientation || "vertical";

    bindResponsive(host, () => {
      clear(host);
      const data = Array.isArray(opts.data) ? opts.data : [];
      if (!data.length) {
        host.appendChild(dom("div", "ds-panel-note", "No rows for this selection."));
        return;
      }
      const c = colors();
      const xKey = opts.xKey || opts.labelKey || Object.keys(data[0])[0];
      const series = opts.series && opts.series.length
        ? opts.series
        : [{ key: opts.yKey || opts.valueKey || Object.keys(data[0])[1], label: opts.yLabel || "", color: opts.color || c.c1, axis: "left", format: opts.formatY || opts.formatValue }];

      const W = Math.max(280, Math.round(host.getBoundingClientRect().width || 520));

      if (orientation === "horizontal") {
        const s0 = series[0];
        const fmtV = s0.format || (v => fmt.num(v));
        const vals = data.map(d => toNum(getVal(d, s0.key))).map(n => (Number.isNaN(n) ? 0 : n));
        const hasNeg = vals.some(v => v < 0);
        const maxPos = Math.max(0, ...vals);
        const minNeg = Math.min(0, ...vals);
        const span = (maxPos - minNeg) || 1;
        const domMin = hasNeg ? minNeg - span * 0.12 : 0;
        const domMax = maxPos + span * 0.14;
        const labels = data.map(d => String(getVal(d, xKey) ?? ""));
        const valTexts = vals.map(v => fmtV(v));
        const maxLblChars = Math.min(20, Math.max(4, ...labels.map(s => s.length)));
        const maxValChars = Math.max(4, ...valTexts.map(s => String(s).length));
        const padL = Math.min(Math.round(W * 0.34), Math.max(58, maxLblChars * 6.8 + 12));
        const padR = Math.min(Math.round(W * 0.28), Math.max(52, maxValChars * 7.0 + 16));
        const padT = 10, padB = 26;
        const rowH = Math.max(26, Math.min(38, opts.rowHeight || 32));
        const H = padT + padB + data.length * rowH;
        const plotW = Math.max(80, W - padL - padR);
        const xScale = v => padL + ((v - domMin) / ((domMax - domMin) || 1)) * plotW;
        const zeroX = xScale(0);

        const svg = svgEl("svg", { class: "ds-svg", viewBox: `0 0 ${W} ${H}`, height: H });
        const ticks = 4;
        for (let i = 0; i <= ticks; i++) {
          const tv = domMin + (i / ticks) * (domMax - domMin);
          const tx = xScale(tv);
          svg.appendChild(svgEl("line", {
            x1: tx.toFixed(1), y1: padT, x2: tx.toFixed(1), y2: H - padB,
            stroke: Math.abs(tv) < 1e-9 ? c.lineStrong : c.line,
            "stroke-dasharray": Math.abs(tv) < 1e-9 ? "" : "3 3",
          }));
          const anchor = i === 0 ? "start" : i === ticks ? "end" : "middle";
          svg.appendChild(svgEl("text", {
            x: tx.toFixed(1), y: H - 7, "text-anchor": anchor,
            fill: c.muted, "font-size": "10.5", class: "tabular",
          }, (opts.formatTick || fmt.compact)(tv)));
        }
        if (hasNeg) {
          svg.appendChild(svgEl("line", {
            x1: zeroX.toFixed(1), y1: padT, x2: zeroX.toFixed(1), y2: H - padB,
            stroke: c.lineStrong,
          }));
        }

        data.forEach((d, idx) => {
          const v = vals[idx];
          const cy = padT + idx * rowH + rowH / 2;
          const bh = Math.min(20, rowH * 0.58);
          const x0 = Math.min(zeroX, xScale(v));
          const bw = Math.max(2, Math.abs(xScale(v) - zeroX));
          const fill = opts.signedColors || hasNeg ? (v >= 0 ? c.pos : c.neg) : (typeof s0.color === "function" ? s0.color(d, idx) : (s0.color || c.c1));

          const hit = svgEl("rect", {
            class: "ds-col-hit", x: 0, y: (padT + idx * rowH + 1).toFixed(1),
            width: W, height: (rowH - 2).toFixed(1), rx: 5,
          });
          const rawLbl = labels[idx];
          const shortLbl = rawLbl.length > 20 ? rawLbl.slice(0, 19) + "…" : rawLbl;
          svg.appendChild(hit);
          svg.appendChild(svgEl("text", {
            x: padL - 8, y: (cy + 4).toFixed(1), "text-anchor": "end",
            fill: c.sec, "font-size": "11.5", "font-weight": "500",
          }, shortLbl));
          svg.appendChild(svgEl("rect", {
            x: x0.toFixed(1), y: (cy - bh / 2).toFixed(1),
            width: bw.toFixed(1), height: bh.toFixed(1), rx: 3.5,
            fill, "pointer-events": "none",
          }));
          const vx = v >= 0 ? x0 + bw + 6 : Math.max(padL + 4, x0 - 6);
          const vAnchor = v >= 0 ? "start" : "end";
          svg.appendChild(svgEl("text", {
            x: vx.toFixed(1), y: (cy + 4).toFixed(1), "text-anchor": vAnchor,
            fill: hasNeg ? (v >= 0 ? c.pos : c.neg) : c.ink,
            "font-size": "11.5", "font-weight": "500", class: "tabular", "pointer-events": "none",
          }, valTexts[idx]));

          hit.addEventListener("mousemove", ev => {
            const rows = opts.tooltipRows ? opts.tooltipRows(d, idx) : [[s0.label || s0.key, valTexts[idx]]];
            popover.show(ev, rawLbl, rows);
          });
          hit.addEventListener("mouseleave", () => popover.hide());
          if (opts.onSelect) hit.addEventListener("click", () => opts.onSelect(d, idx));
        });
        host.appendChild(svg);
        return;
      }

      // Vertical column chart (supports 1+ series and optional right axis)
      const H = opts.height || 256;
      const leftSeries = series.filter(s => (s.axis || "left") === "left");
      const rightSeries = series.filter(s => s.axis === "right");
      const leftVals = data.flatMap(d => leftSeries.map(s => toNum(getVal(d, s.key)))).filter(n => !Number.isNaN(n));
      const rightVals = data.flatMap(d => rightSeries.map(s => toNum(getVal(d, s.key)))).filter(n => !Number.isNaN(n));

      const hasNeg = leftVals.some(v => v < 0) || rightVals.some(v => v < 0);
      const lMaxRaw = Math.max(0, ...leftVals, hasNeg ? 0 : 1);
      const lMinRaw = Math.min(0, ...leftVals);
      const ticks = 4;

      let lMin = 0, lMax = 1;
      if (hasNeg) {
        const absM = Math.max(Math.abs(lMaxRaw), Math.abs(lMinRaw), 1) * 1.16;
        const step = niceStep(absM, 2);
        lMax = Math.ceil(absM / step) * step;
        lMin = -lMax;
      } else {
        const step = niceStep(lMaxRaw * 1.12, ticks);
        lMax = Math.max(step, Math.ceil((lMaxRaw * 1.08) / step) * step);
      }

      let rMin = 0, rMax = 100;
      if (rightSeries.length) {
        const rMaxRaw = Math.max(0, ...rightVals, 1);
        const rMinRaw = Math.min(0, ...rightVals);
        if (hasNeg) {
          const absR = Math.max(Math.abs(rMaxRaw), Math.abs(rMinRaw), 1) * 1.16;
          const stepR = niceStep(absR, 2);
          rMax = Math.ceil(absR / stepR) * stepR;
          rMin = -rMax;
        } else {
          const stepR = niceStep(rMaxRaw * 1.12, ticks);
          rMax = Math.max(stepR, Math.ceil((rMaxRaw * 1.08) / stepR) * stepR);
        }
      }

      const fmtLeftTick = opts.formatTick || leftSeries[0]?.formatTick || (v => fmt.compact(v, opts.symbol || ""));
      const fmtRightTick = rightSeries[0]?.formatTick || rightSeries[0]?.format || (v => fmt.compact(v));

      const leftTickLabels = Array.from({ length: ticks + 1 }, (_, i) => fmtLeftTick(lMin + (i / ticks) * (lMax - lMin)));
      const rightTickLabels = rightSeries.length
        ? Array.from({ length: ticks + 1 }, (_, i) => fmtRightTick(rMin + (i / ticks) * (rMax - rMin)))
        : [];

      const padL = Math.max(44, Math.max(...leftTickLabels.map(s => String(s).length)) * 6.6 + 14);
      const padR = rightSeries.length
        ? Math.max(40, Math.max(...rightTickLabels.map(s => String(s).length)) * 6.6 + 14)
        : 14;
      const padT = 14;
      const xRaw = data.map(d => formatLabelValue(getVal(d, xKey)));
      const xDisplay = data.map(d => {
        const raw = getVal(d, xKey);
        return opts.formatX ? opts.formatX(raw) : fmt.shortDate(raw);
      });
      const padB = 30;
      const plotW = Math.max(100, W - padL - padR);
      const plotH = Math.max(100, H - padT - padB);

      const yLeft = v => padT + plotH - ((v - lMin) / ((lMax - lMin) || 1)) * plotH;
      const yRight = v => padT + plotH - ((v - rMin) / ((rMax - rMin) || 1)) * plotH;
      const zLeft = yLeft(0);
      const zRight = yRight(0);

      const svg = svgEl("svg", { class: "ds-svg", viewBox: `0 0 ${W} ${H}`, height: H });

      for (let i = 0; i <= ticks; i++) {
        const lv = lMin + (i / ticks) * (lMax - lMin);
        const y = yLeft(lv);
        const isZero = Math.abs(lv) < 1e-9;
        svg.appendChild(svgEl("line", {
          x1: padL, y1: y.toFixed(1), x2: W - padR, y2: y.toFixed(1),
          stroke: isZero ? c.lineStrong : c.line,
          "stroke-dasharray": isZero ? "" : "3 3",
        }));
        svg.appendChild(svgEl("text", {
          x: padL - 8, y: (y + 3.5).toFixed(1), "text-anchor": "end",
          fill: c.muted, "font-size": "10.5", class: "tabular",
        }, leftTickLabels[i]));
        if (rightSeries.length) {
          svg.appendChild(svgEl("text", {
            x: W - padR + 8, y: (y + 3.5).toFixed(1), "text-anchor": "start",
            fill: c.muted, "font-size": "10.5", class: "tabular",
          }, rightTickLabels[i]));
        }
      }

      const colW = plotW / data.length;
      const maxLabelW = Math.max(...xDisplay.map(s => s.length * 6.8 + 12), 42);
      const maxVisibleLabels = Math.max(2, Math.floor(plotW / maxLabelW));
      const labelStep = Math.max(1, Math.ceil(data.length / maxVisibleLabels));

      data.forEach((d, idx) => {
        const cx = padL + idx * colW + colW / 2;
        const hit = svgEl("rect", {
          class: "ds-col-hit",
          x: (padL + idx * colW + Math.min(4, colW * 0.08)).toFixed(1),
          y: padT,
          width: Math.max(4, colW - Math.min(8, colW * 0.16)).toFixed(1),
          height: plotH,
          rx: 5,
        });
        svg.appendChild(hit);

        const sCount = series.length;
        const gap = sCount > 1 ? Math.min(5, colW * 0.06) : 0;
        const barW = Math.max(4, Math.min(28, (colW * (sCount > 1 ? 0.58 : 0.48) - gap * (sCount - 1)) / sCount));
        const totalGroupW = sCount * barW + (sCount - 1) * gap;
        const startX = cx - totalGroupW / 2;

        series.forEach((s, si) => {
          const val = toNum(getVal(d, s.key));
          if (Number.isNaN(val)) return;
          const isRight = s.axis === "right";
          const yScale = isRight ? yRight : yLeft;
          const zY = isRight ? zRight : zLeft;
          const yVal = yScale(val);
          const top = Math.min(zY, yVal);
          const bh = Math.max(2.5, Math.abs(zY - yVal));
          let fill = s.color || c.palette[si % c.palette.length];
          if (typeof fill === "function") fill = fill(d, idx);
          else if (sCount === 1 && (opts.signedColors || hasNeg)) fill = val >= 0 ? c.pos : c.neg;

          svg.appendChild(svgEl("rect", {
            x: (startX + si * (barW + gap)).toFixed(1),
            y: top.toFixed(1),
            width: barW.toFixed(1),
            height: bh.toFixed(1),
            rx: Math.min(3.5, barW / 2),
            fill,
            "pointer-events": "none",
          }));
        });

        if (idx % labelStep === 0) {
          const maxChars = Math.max(4, Math.floor((colW * labelStep - 6) / 6.6));
          const lbl = xDisplay[idx].length > maxChars ? xDisplay[idx].slice(0, maxChars - 1) + "…" : xDisplay[idx];
          svg.appendChild(svgEl("text", {
            x: cx.toFixed(1), y: H - 8, "text-anchor": "middle",
            fill: c.sec, "font-size": "11.5", "font-weight": "500",
          }, lbl));
        }

        hit.addEventListener("mousemove", ev => {
          const rows = opts.tooltipRows
            ? opts.tooltipRows(d, idx)
            : series.map(s => {
                const v = getVal(d, s.key);
                const f = s.format || opts.formatY || opts.formatValue || (x => fmt.num(x));
                return [s.label || s.key, f(v)];
              });
          popover.show(ev, xRaw[idx], rows);
        });
        hit.addEventListener("mouseleave", () => popover.hide());
        if (opts.onSelect) hit.addEventListener("click", () => opts.onSelect(d, idx));
      });

      host.appendChild(svg);
    });
  }

  // Zero-Centered Diverging Horizontal Bars (HTML/CSS track list)
  function divergingBars(target, opts = {}) {
    const host = resolve(target);
    if (!host) return;
    bindResponsive(host, () => {
      clear(host);
      const raw = Array.isArray(opts.data) ? opts.data : [];
      const data = opts.maxItems ? raw.slice(0, opts.maxItems) : raw;
      if (!data.length) {
        host.appendChild(dom("div", "ds-panel-note", "No rows for this selection."));
        return;
      }
      const c = colors();
      const labelKey = opts.labelKey || opts.xKey || Object.keys(data[0])[0];
      const valueKey = opts.valueKey || opts.yKey || Object.keys(data[0])[1];
      const fmtV = opts.formatValue || (v => fmt.signed(v, x => fmt.num(x)));
      const vals = data.map(d => toNum(getVal(d, valueKey))).map(n => (Number.isNaN(n) ? 0 : n));
      const maxAbs = Math.max(...vals.map(v => Math.abs(v)), 1);

      const list = dom("div", "ds-div-list");
      data.forEach((d, idx) => {
        const v = vals[idx];
        const isPos = v >= 0;
        const pct = Math.max(2, (Math.abs(v) / maxAbs) * 48);
        const left = isPos ? 50 : 50 - pct;
        const row = dom("div", "ds-div-row");
        if (opts.onSelect) row.style.cursor = "pointer";

        const lblWrap = dom("div", "ds-div-lbl");
        const lblText = String(getVal(d, labelKey) ?? "");
        lblWrap.appendChild(dom("span", "", lblText));
        if (opts.badge) {
          const b = opts.badge(d, idx);
          if (b) {
            const bObj = typeof b === "string" ? { text: b, tone: "" } : b;
            lblWrap.appendChild(dom("span", `ds-badge ${bObj.tone || ""}`.trim(), bObj.text));
          }
        }
        row.appendChild(lblWrap);

        const track = dom("div", "ds-track");
        track.appendChild(dom("div", "ds-zero"));
        const fill = dom("div", "ds-fill");
        fill.style.left = `${left.toFixed(1)}%`;
        fill.style.width = `${pct.toFixed(1)}%`;
        fill.style.background = isPos ? c.pos : c.neg;
        track.appendChild(fill);
        row.appendChild(track);

        const valNode = dom("div", `tabular ${isPos ? "ds-pos" : "ds-neg"}`, fmtV(v));
        valNode.style.textAlign = "right";
        valNode.style.fontSize = "12.5px";
        row.appendChild(valNode);

        row.addEventListener("mousemove", ev => {
          const rows = opts.tooltipRows ? opts.tooltipRows(d, idx) : [[opts.valueLabel || valueKey, fmtV(v)]];
          popover.show(ev, lblText, rows);
        });
        row.addEventListener("mouseleave", () => popover.hide());
        if (opts.onSelect) row.addEventListener("click", () => opts.onSelect(d, idx));
        list.appendChild(row);
      });
      host.appendChild(list);
    });
  }

  // Compact Top-N + Other Ring Donut
  function groupTopSlices(raw, labelKey, valueKey, secondaryKey, topN = 5) {
    const clean = (Array.isArray(raw) ? raw : [])
      .map(d => ({
        raw: d,
        label: String(getVal(d, labelKey) ?? "Missing"),
        value: toNum(getVal(d, valueKey)),
        secondary: secondaryKey ? toNum(getVal(d, secondaryKey)) : NaN,
      }))
      .filter(d => d.value > 0)
      .sort((a, b) => b.value - a.value);

    const total = clean.reduce((s, d) => s + d.value, 0) || 1;
    let items = clean;
    if (clean.length > topN) {
      const head = clean.slice(0, topN - 1);
      const tail = clean.slice(topN - 1);
      items = [
        ...head,
        {
          raw: null,
          label: `Other (${tail.length})`,
          value: tail.reduce((s, d) => s + d.value, 0),
          secondary: secondaryKey ? tail.reduce((s, d) => s + (Number.isNaN(d.secondary) ? 0 : d.secondary), 0) : NaN,
          isOther: true,
        },
      ];
    }
    const pal = colors().palette;
    return items.map((item, i) => ({
      ...item,
      share: (item.value / total) * 100,
      color: pal[i % pal.length],
    }));
  }

  function donut(target, opts = {}) {
    const host = resolve(target);
    const labelKey = opts.labelKey || opts.xKey || (opts.data?.[0] ? Object.keys(opts.data[0])[0] : "label");
    const valueKey = opts.valueKey || opts.yKey || (opts.data?.[0] ? Object.keys(opts.data[0])[1] : "value");
    const topN = opts.topN || 5;
    const size = opts.size || 228;
    const computeSlices = () => groupTopSlices(opts.data, labelKey, valueKey, opts.secondaryKey, topN);

    if (host) {
      bindResponsive(host, () => {
        clear(host);
        const slices = computeSlices();
        if (!slices.length) {
          host.appendChild(dom("div", "ds-panel-note", "No positive values to plot."));
          return;
        }
        const c = colors();
        const total = slices.reduce((s, x) => s + x.value, 0);
        const cx = size / 2, cy = size / 2;
        const sw = Math.round(size * 0.125);
        const rad = Math.round(size / 2 - sw / 2 - 4);
        const circ = 2 * Math.PI * rad;

        const svg = svgEl("svg", {
          width: size, height: size, viewBox: `0 0 ${size} ${size}`,
          style: `display:block;margin:0 auto;max-width:100%;height:auto;`,
        });
        svg.appendChild(svgEl("circle", {
          cx, cy, r: rad, fill: "none", stroke: c.track, "stroke-width": sw,
        }));

        let offset = 0;
        const fmtV = opts.formatValue || (v => fmt.num(v));
        slices.forEach((s, idx) => {
          const frac = s.value / (total || 1);
          const gap = slices.length > 1 ? 2 : 0;
          const dash = Math.max(0.5, frac * circ - gap);
          const arc = svgEl("circle", {
            cx, cy, r: rad, fill: "none",
            stroke: c.palette[idx % c.palette.length],
            "stroke-width": sw,
            "stroke-dasharray": `${dash.toFixed(2)} ${circ.toFixed(2)}`,
            "stroke-dashoffset": (-offset).toFixed(2),
            transform: `rotate(-90 ${cx} ${cy})`,
            style: "cursor:pointer",
          });
          offset += frac * circ;
          arc.addEventListener("mousemove", ev => {
            const rows = opts.tooltipRows
              ? opts.tooltipRows(s, idx)
              : [
                  [opts.valueLabel || "Count", `${fmtV(s.value)} (${s.share.toFixed(1)}%)`],
                  ...(!Number.isNaN(s.secondary) && opts.formatSecondary
                    ? [[opts.secondaryLabel || opts.secondaryKey, opts.formatSecondary(s.secondary)]]
                    : []),
                ];
            popover.show(ev, s.label, rows);
          });
          arc.addEventListener("mouseleave", () => popover.hide());
          if (opts.onSelect) arc.addEventListener("click", () => opts.onSelect(s, idx));
          svg.appendChild(arc);
        });

        const cVal = opts.centerValue !== undefined ? String(opts.centerValue) : fmtV(total);
        svg.appendChild(svgEl("text", {
          x: cx, y: cy - 3, "text-anchor": "middle",
          fill: c.ink, "font-size": "24", "font-weight": "600", class: "tabular",
        }, cVal));
        if (opts.centerLabel !== null) {
          svg.appendChild(svgEl("text", {
            x: cx, y: cy + 15, "text-anchor": "middle",
            fill: c.muted, "font-size": "11",
          }, opts.centerLabel || "Total"));
        }
        host.appendChild(svg);
      });
    }
    return computeSlices();
  }

  // Single or Multi-Series Line / Area Chart
  function line(target, opts = {}) {
    const host = resolve(target);
    if (!host) return;
    bindResponsive(host, () => {
      clear(host);
      const data = Array.isArray(opts.data) ? opts.data : [];
      if (!data.length) {
        host.appendChild(dom("div", "ds-panel-note", "No rows for this selection."));
        return;
      }
      const c = colors();
      const xKey = opts.xKey || opts.labelKey || Object.keys(data[0])[0];
      const series = opts.series && opts.series.length
        ? opts.series
        : [{ key: opts.yKey || opts.valueKey || Object.keys(data[0])[1], label: opts.yLabel || "", color: opts.color || c.accent, area: opts.area !== false }];

      const W = Math.max(280, Math.round(host.getBoundingClientRect().width || 520));
      const H = opts.height || 248;
      const allVals = data.flatMap(d => series.map(s => toNum(getVal(d, s.key)))).filter(n => !Number.isNaN(n));
      if (!allVals.length) {
        host.appendChild(dom("div", "ds-panel-note", "No numeric series values."));
        return;
      }

      const rawMin = Math.min(...allVals);
      const rawMax = Math.max(...allVals);
      const includeZero = opts.includeZero !== false;
      let yMin = includeZero ? Math.min(0, rawMin) : rawMin;
      let yMax = includeZero ? Math.max(0, rawMax) : rawMax;
      const span = (yMax - yMin) || Math.abs(yMax) || 1;
      const ticks = 4;
      const step = niceStep((span * 1.12), ticks);
      yMin = yMin < 0 ? Math.floor((yMin - span * 0.08) / step) * step : (includeZero ? 0 : Math.floor(yMin / step) * step);
      yMax = Math.max(yMin + step, Math.ceil((yMax + span * 0.1) / step) * step);

      const fmtTick = opts.formatTick || opts.formatY || (v => fmt.compact(v, opts.symbol || ""));
      const tickLabels = Array.from({ length: ticks + 1 }, (_, i) => fmtTick(yMin + (i / ticks) * (yMax - yMin)));
      const padL = Math.max(44, Math.max(...tickLabels.map(s => String(s).length)) * 6.6 + 14);
      const padR = 16, padT = 14, padB = 30;
      const plotW = Math.max(100, W - padL - padR);
      const plotH = Math.max(100, H - padT - padB);

      const xPos = i => (data.length === 1 ? padL + plotW / 2 : padL + (i / (data.length - 1)) * plotW);
      const yPos = v => padT + plotH - ((v - yMin) / ((yMax - yMin) || 1)) * plotH;

      const svg = svgEl("svg", { class: "ds-svg", viewBox: `0 0 ${W} ${H}`, height: H });
      for (let i = 0; i <= ticks; i++) {
        const tv = yMin + (i / ticks) * (yMax - yMin);
        const y = yPos(tv);
        const isZero = Math.abs(tv) < 1e-9;
        svg.appendChild(svgEl("line", {
          x1: padL, y1: y.toFixed(1), x2: W - padR, y2: y.toFixed(1),
          stroke: isZero ? c.lineStrong : c.line,
          "stroke-dasharray": isZero ? "" : "3 3",
        }));
        svg.appendChild(svgEl("text", {
          x: padL - 8, y: (y + 3.5).toFixed(1), "text-anchor": "end",
          fill: c.muted, "font-size": "10.5", class: "tabular",
        }, tickLabels[i]));
      }

      const xRaw = data.map(d => formatLabelValue(getVal(d, xKey)));
      const xDisplay = data.map(d => {
        const raw = getVal(d, xKey);
        return opts.formatX ? opts.formatX(raw) : fmt.shortDate(raw);
      });
      const maxLabelW = Math.max(...xDisplay.map(s => s.length * 6.8 + 14), 48);
      const maxVisible = Math.max(2, Math.floor(plotW / maxLabelW));
      const labelStep = Math.max(1, Math.ceil(data.length / maxVisible));
      let lastTickX = -Infinity;
      xDisplay.forEach((lbl, i) => {
        if (i % labelStep !== 0 && i !== data.length - 1) return;
        const tx = xPos(i);
        if (tx - lastTickX < maxLabelW * 0.85) return;
        lastTickX = tx;
        const anchor = i === 0 ? "start" : i === data.length - 1 ? "end" : "middle";
        svg.appendChild(svgEl("text", {
          x: tx.toFixed(1), y: H - 8, "text-anchor": anchor,
          fill: c.sec, "font-size": "11",
        }, lbl));
      });

      series.forEach((s, si) => {
        const stroke = s.color || c.palette[si % c.palette.length];
        const pts = [];
        data.forEach((d, i) => {
          const v = toNum(getVal(d, s.key));
          if (!Number.isNaN(v)) pts.push([xPos(i), yPos(v), v, i]);
        });
        if (!pts.length) return;
        const pathD = pts.map((p, k) => `${k === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
        if (s.area && series.length === 1 && pts.length > 1) {
          const baseY = yPos(Math.max(yMin, Math.min(0, yMax)));
          const areaD = `${pathD} L${pts[pts.length - 1][0].toFixed(1)},${baseY.toFixed(1)} L${pts[0][0].toFixed(1)},${baseY.toFixed(1)} Z`;
          svg.appendChild(svgEl("path", { d: areaD, fill: stroke, "fill-opacity": "0.08", "pointer-events": "none" }));
        }
        svg.appendChild(svgEl("path", {
          d: pathD, fill: "none", stroke, "stroke-width": "2",
          "stroke-linejoin": "round", "stroke-linecap": "round", "pointer-events": "none",
        }));
        if (data.length <= 24) {
          for (const p of pts) {
            svg.appendChild(svgEl("circle", {
              cx: p[0].toFixed(1), cy: p[1].toFixed(1), r: "3",
              fill: stroke, stroke: c.paper, "stroke-width": "1.5", "pointer-events": "none",
            }));
          }
        }
      });

      const guide = svgEl("line", {
        x1: padL, y1: padT, x2: padL, y2: padT + plotH,
        stroke: c.lineStrong, "stroke-dasharray": "2 2", opacity: "0", "pointer-events": "none",
      });
      svg.appendChild(guide);

      const bandW = plotW / data.length;
      data.forEach((d, idx) => {
        const bx = data.length === 1 ? padL : Math.max(padL, xPos(idx) - bandW / 2);
        const bw = data.length === 1 ? plotW : Math.min(W - padR - bx, bandW);
        const hit = svgEl("rect", {
          x: bx.toFixed(1), y: padT, width: Math.max(4, bw).toFixed(1), height: plotH,
          fill: "transparent", style: "cursor:crosshair",
        });
        hit.addEventListener("mousemove", ev => {
          const gx = xPos(idx);
          guide.setAttribute("x1", gx.toFixed(1));
          guide.setAttribute("x2", gx.toFixed(1));
          guide.setAttribute("opacity", "1");
          const rows = opts.tooltipRows
            ? opts.tooltipRows(d, idx)
            : series.map(s => {
                const v = getVal(d, s.key);
                const f = s.format || opts.formatY || (x => fmt.num(x));
                return [s.label || s.key, f(v)];
              });
          popover.show(ev, xRaw[idx], rows);
        });
        hit.addEventListener("mouseleave", () => {
          guide.setAttribute("opacity", "0");
          popover.hide();
        });
        svg.appendChild(hit);
      });

      host.appendChild(svg);
    });
  }

  // Proportion Split Card (e.g., Buy vs Sell Direction)
  function splitBar(target, { segments = [] } = {}) {
    const host = resolve(target);
    if (!host) return;
    bindResponsive(host, () => {
      clear(host);
      const valid = segments.filter(s => s && toNum(s.value) >= 0);
      const total = valid.reduce((s, x) => s + toNum(x.value), 0) || 1;
      const c = colors();
      const box = dom("div", "ds-split");
      const topMeta = dom("div", "ds-split-meta tabular");
      const bar = dom("div", "ds-split-bar");
      const botMeta = dom("div", "ds-split-meta tabular");

      valid.forEach((seg, i) => {
        const v = toNum(seg.value);
        const pct = (v / total) * 100;
        const topItem = dom("span");
        topItem.appendChild(dom("strong", "", seg.label));
        topItem.appendChild(document.createTextNode(` · ${seg.countText ?? fmt.num(v)} (${pct.toFixed(0)}%)`));
        topMeta.appendChild(topItem);

        const segBar = dom("div");
        segBar.style.width = `${Math.max(1, pct).toFixed(1)}%`;
        segBar.style.background = seg.color || c.palette[i % c.palette.length];
        bar.appendChild(segBar);

        if (seg.sub !== undefined) {
          const cls = seg.subTone === "pos" ? "ds-pos" : seg.subTone === "neg" ? "ds-neg" : "";
          botMeta.appendChild(dom("span", cls, seg.sub));
        }
      });

      box.appendChild(topMeta);
      box.appendChild(bar);
      if (botMeta.childNodes.length) box.appendChild(botMeta);
      host.appendChild(box);
    });
  }

  // Publication-Grade Breakdown Table
  function table(target, { columns = [], rows = [], maxRows = 15, onRowClick } = {}) {
    const host = resolve(target);
    if (!host) return;
    bindResponsive(host, () => {
      clear(host);
      const slice = maxRows ? (rows || []).slice(0, maxRows) : (rows || []);
      if (!slice.length) {
        host.appendChild(dom("div", "ds-panel-note", "No rows to display."));
        return;
      }
      const c = colors();
      const wrap = dom("div", "ds-table-wrap");
      const tbl = dom("table", "ds-table");
      const thead = dom("thead");
      const trHead = dom("tr");

      const colMeta = columns.map((col, ci) => {
        const sample = slice.find(r => getVal(r, col.key) !== null && getVal(r, col.key) !== undefined);
        const sampleVal = sample ? getVal(sample, col.key) : null;
        const isNum = col.align === "right" || (col.align !== "left" && ci > 0 && (typeof sampleVal === "number" || Boolean(col.shareOf) || Boolean(col.signed)));
        const th = dom("th", isNum ? "num" : "", col.label ?? col.key);
        trHead.appendChild(th);
        return { ...col, isNum };
      });
      thead.appendChild(trHead);
      tbl.appendChild(thead);

      const tbody = dom("tbody");
      slice.forEach((row, ri) => {
        const tr = dom("tr");
        if (onRowClick) {
          tr.style.cursor = "pointer";
          tr.addEventListener("click", () => onRowClick(row, ri));
        }
        colMeta.forEach((col, ci) => {
          const rawVal = getVal(row, col.key);
          const nVal = toNum(rawVal);
          let cls = col.isNum ? "num tabular" : "";
          if (col.signed && !Number.isNaN(nVal) && nVal !== 0) {
            cls += nVal > 0 ? " ds-pos" : " ds-neg";
          }
          const td = dom("td", cls.trim());

          if (col.swatch) {
            const sw = dom("span", "ds-swatch");
            sw.style.background = typeof col.swatch === "function" ? col.swatch(row, ri) : (row.color || c.palette[ri % c.palette.length]);
            td.appendChild(sw);
          }

          if (col.shareOf) {
            const denom = Math.abs(Number(col.shareOf));
            const pct = col.shareOf === true
              ? (Number.isNaN(nVal) ? 0 : Math.abs(nVal))
              : (denom > 0 && !Number.isNaN(nVal) ? (Math.abs(nVal) / denom) * 100 : 0);
            const trk = dom("span", "ds-share-track");
            const fil = dom("span", "ds-share-fill");
            fil.style.width = `${Math.max(0, Math.min(100, pct)).toFixed(0)}%`;
            if (row.color) fil.style.background = row.color;
            else if (typeof col.barColor === "function") fil.style.background = col.barColor(row, ri);
            trk.appendChild(fil);
            td.appendChild(trk);
            const txt = col.format ? col.format(rawVal, row) : `${pct.toFixed(1)}%`;
            td.appendChild(dom("span", "tabular", txt));
          } else {
            const txt = col.format
              ? col.format(rawVal, row)
              : (rawVal === null || rawVal === undefined ? "—" : String(rawVal));
            td.appendChild(document.createTextNode(String(txt)));
          }
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });
      tbl.appendChild(tbody);
      wrap.appendChild(tbl);
      host.appendChild(wrap);
    });
  }

  function appendFormattedText(parent, str) {
    const parts = String(str).split(/(<(?:b|strong)>.*?<\/(?:b|strong)>)/gi);
    for (const chunk of parts) {
      const m = /^<(?:b|strong)>(.*?)<\/(?:b|strong)>$/i.exec(chunk);
      if (m) parent.appendChild(dom("strong", "", m[1]));
      else if (chunk) parent.appendChild(document.createTextNode(chunk));
    }
  }

  // Footer Observation Bar
  function takeaway(target, content) {
    const host = resolve(target);
    if (!host) return;
    clear(host);
    host.classList.add("ds-takeaway", "tabular");
    if (Array.isArray(content)) {
      let inBold = false;
      for (const part of content) {
        if (part === null || part === undefined) continue;
        if (typeof part === "string" || typeof part === "number") {
          const s = String(part);
          if (/^<(?:b|strong)>$/i.test(s.trim())) { inBold = true; continue; }
          if (/^<\/(?:b|strong)>$/i.test(s.trim())) { inBold = false; continue; }
          if (inBold) host.appendChild(dom("strong", "", s));
          else appendFormattedText(host, s);
        } else if (typeof part === "object") {
          const cls = part.tone === "pos" ? "ds-pos" : part.tone === "neg" ? "ds-neg" : "";
          const el = dom(part.bold ? "strong" : "span", cls, part.text ?? part.bold ?? "");
          host.appendChild(el);
        }
      }
    } else if (content !== null && content !== undefined) {
      appendFormattedText(host, String(content));
    }
  }

  window.DS = {
    colors,
    palette: () => colors().palette,
    onThemeChange(fn) {
      if (typeof fn === "function") themeCallbacks.add(fn);
    },
    fmt,
    popover,
    segmented,
    select,
    kpis,
    bars,
    divergingBars,
    donut,
    groupTopSlices,
    line,
    splitBar,
    table,
    takeaway,
  };
})();
