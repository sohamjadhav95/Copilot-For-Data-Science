window.ANALYSIS = JSON.parse(document.getElementById("analysis-results").textContent);
window.verifyReport = strict => {
  const body = document.body;
  if (!body.innerText.trim() && !body.querySelector("canvas,svg")) {
    throw Error("The page is empty.");
  }
  const svgs = [...body.querySelectorAll("svg")];
  for (const svg of svgs) {
    const rect = svg.getBoundingClientRect();
    if (rect.width < 90 || rect.height < 60) continue;
    const marks = [...svg.querySelectorAll("path,rect,circle,ellipse,line,polyline,polygon,use,text")].filter(
      n => !n.closest("defs,mask,clipPath,symbol")
    );
    if (!marks.some(n => { const b = n.getBBox(); return b.width || b.height; })) {
      throw Error("The chart SVG contains no visible marks. Initialize the chart after the markup.");
    }
  }

  // Geometric QA on initial pending generation so the repair pass can fix clipping/overflow/overlaps.
  if (!strict || window.__DS_STATE === "retry") return;

  const vw = window.innerWidth || 0;
  if (vw >= 360 && document.documentElement.scrollWidth > vw + 6) {
    throw Error(
      `Horizontal layout overflow (${document.documentElement.scrollWidth}px exceeds ${vw}px viewport). Use responsive widths or window.DS components.`
    );
  }

  for (const svg of svgs) {
    const sr = svg.getBoundingClientRect();
    if (sr.width < 90 || sr.height < 60) continue;
    const shapes = [...svg.querySelectorAll("rect,circle,text")].filter(
      n => !n.closest("defs,mask,clipPath,symbol")
    );
    for (const m of shapes) {
      const st = getComputedStyle(m);
      if (st.display === "none" || st.visibility === "hidden" || st.opacity === "0") continue;
      if (m.tagName.toLowerCase() === "rect" && (st.fill === "none" || st.fill === "transparent" || st.fill === "rgba(0, 0, 0, 0)")) continue;
      const r = m.getBoundingClientRect();
      if (r.width === 0 && r.height === 0) continue;
      const out = Math.max(sr.left - r.left, r.right - sr.right, sr.top - r.top, r.bottom - sr.bottom);
      if (out > 8) {
        const label = (m.textContent || m.tagName).trim().slice(0, 28);
        throw Error(
          `Chart element (${label}) clips outside its SVG by ${Math.round(out)}px. Use DS.bars/DS.line/DS.donut or widen SVG margins and domain headroom.`
        );
      }
    }

    const texts = [...svg.querySelectorAll("text")]
      .filter(n => !n.closest("defs,mask,clipPath,symbol") && (n.textContent || "").trim())
      .slice(0, 200)
      .map(n => {
        const r = n.getBoundingClientRect();
        return { t: n.textContent.trim().slice(0, 20), l: r.left, r: r.right, top: r.top, b: r.bottom, a: r.width * r.height };
      })
      .filter(x => x.a > 0);

    let overlaps = 0;
    let samplePair = "";
    for (let i = 0; i < texts.length; i++) {
      for (let j = i + 1; j < texts.length; j++) {
        const a = texts[i], b = texts[j];
        const iw = Math.max(0, Math.min(a.r, b.r) - Math.max(a.l, b.l));
        const ih = Math.max(0, Math.min(a.b, b.b) - Math.max(a.top, b.top));
        if (iw > 0 && ih > 0 && (iw * ih) / Math.min(a.a, b.a) > 0.32) {
          overlaps++;
          if (!samplePair) samplePair = `'${a.t}' and '${b.t}'`;
        }
      }
    }
    if (overlaps >= 2) {
      throw Error(
        `Chart has ${overlaps} overlapping SVG text labels (${samplePair}). Use DS.bars/DS.line or thin axis ticks.`
      );
    }
  }
};
