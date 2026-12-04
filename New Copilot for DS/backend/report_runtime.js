(() => {
  const record = JSON.parse(document.getElementById("ds-report").textContent);
  const metrics = new Map(record.spec.metrics.map(m => [m.key, m]));
  addEventListener("message",e=>{
    if(e.source===parent && e.data?.channel==="ds-theme" && ["dark","light"].includes(e.data.theme))
      document.documentElement.dataset.theme=e.data.theme;
  });
  const listeners = [];
  let view = record.all;
  const columnNames = window.DATA.columns;
  const filterIndex = columnNames.indexOf(record.spec.filter);
  // Materialize row objects only for a visualization that actually consumes them.
  function exposeRows(target, option) {
    target.rowCount = target.rows;
    Object.defineProperty(target,"records",{get(){
      const rows = option ? window.DATA.rows.filter(row=>row[filterIndex]===option.label) : window.DATA.rows;
      return rows.map(row=>Object.fromEntries(columnNames.map((key,i)=>[key,row[i]])));
    }});
  }
  exposeRows(record.all,null);
  for (const option of record.options) exposeRows(option.view,option);
  const label = value => value == null ? "(Missing)" : String(value);

  function format(key, value) {
    if (value == null || !Number.isFinite(value)) return "—";
    const m = metrics.get(key);
    const abs = Math.abs(value);
    const options = {maximumFractionDigits: m.currency && abs >= 1000 ? 0 : (m.format !== "number" ? 1 : 2)};
    if (m.currency) Object.assign(options, {style:"currency", currency:m.currency});
    if (m.format !== "number") options.style = "percent";
    return new Intl.NumberFormat("en-US", options).format(m.format === "percent_points" ? value / 100 : value);
  }

  function deltaInfo(key) {
    const m = metrics.get(key), current = view.values[key], base = view.baseline?.[key];
    if (base == null || current == null) return {text:"", sign:"flat"};
    const diff = current - base;
    const isPercent = m.format !== "number";
    if (!isPercent && base === 0) return {text: diff === 0 ? "Unchanged from v1" : "v1 baseline was 0", sign: diff > 0 ? "pos" : diff < 0 ? "neg" : "flat"};
    const change = isPercent ? diff * (m.format === "fraction" ? 100 : 1) : diff / Math.abs(base) * 100;
    const digits = new Intl.NumberFormat("en-US", {maximumFractionDigits:1, signDisplay:"exceptZero"});
    const sign = Math.abs(change) < 0.05 ? "flat" : (change > 0 ? "pos" : "neg");
    return {text: digits.format(change) + (isPercent ? " pts" : "%") + " vs v1", sign};
  }

  // Crisp floating tooltip for [data-bar] hover inspection
  let tipEl = document.getElementById("ds-bar-tip");
  if (!tipEl) {
    tipEl = document.createElement("div");
    tipEl.id = "ds-bar-tip";
    document.body.appendChild(tipEl);
  }

  const lists = [...document.querySelectorAll("[data-report-rows]")].map(host => {
    const template = host.querySelector(":scope > template");
    if (!template || !template.content.querySelector("[data-label]") || !template.content.querySelector("[data-value]"))
      throw Error("Each grouped template needs a category and a displayed measure");
    const limit = Math.max(1, Math.min(30, Number(host.dataset.limit) || 30));
    return {host,template,limit};
  });

  function drawLists() {
    for (const {host,template,limit} of lists) {
      const items = view.groups[host.dataset.reportRows].items.slice(0,limit);
      const ranges = new Map();
      const sums = new Map();
      for (const node of template.content.querySelectorAll("[data-bar]")) {
        const key = node.dataset.bar;
        if (!metrics.has(key)) throw Error("Unknown chart measure");
        const numbers = items.map(item => item.values[key]).filter(Number.isFinite);
        ranges.set(key, [Math.min(0,...numbers),Math.max(0,...numbers)]);
        sums.set(key, numbers.reduce((a,b) => a + Math.max(0,b), 0));
      }
      const children = items.map(item => {
        const row = template.content.firstElementChild.cloneNode(true);
        for (const n of row.querySelectorAll("[data-label]")) n.textContent = label(item.label);
        for (const n of row.querySelectorAll("[data-value]")) {
          if (!metrics.has(n.dataset.value)) throw Error("Unknown table measure");
          n.textContent = format(n.dataset.value,item.values[n.dataset.value]);
        }
        for (const n of row.querySelectorAll("[data-bar]")) {
          const key = n.dataset.bar, value = item.values[key], [min,max] = ranges.get(key);
          const span = max-min || 1, start = (Math.min(0,value ?? 0)-min)/span;
          const pctSize = value == null ? 0 : Math.max(2, 100*Math.abs(value)/span);
          n.style.setProperty("--bar-start",100*start+"%");
          n.style.setProperty("--bar-size",pctSize+"%");
          const total = sums.get(key) || 0;
          const shareText = (total > 0 && value > 0 && metrics.get(key).op === "sum")
            ? " · " + ((value / total) * 100).toFixed(1) + "%"
            : "";
          const tipText = label(item.label)+" · "+metrics.get(key).label+": "+format(key,value)+shareText;
          n.title = tipText;
          n.addEventListener("mousemove", ev => {
            tipEl.textContent = tipText;
            tipEl.style.left = Math.min(window.innerWidth - 220, ev.clientX + 12) + "px";
            tipEl.style.top = Math.max(8, ev.clientY - 34) + "px";
            tipEl.style.opacity = "1";
          });
          n.addEventListener("mouseleave", () => { tipEl.style.opacity = "0"; });
        }
        return row;
      });
      host.replaceChildren(template,...children);
    }
  }

  for (const node of document.querySelectorAll("[data-report-source]")) node.textContent = record.name+" · Dataset v"+record.version;
  function sync() {
    for (const node of document.querySelectorAll("[data-metric]")) node.textContent = format(node.dataset.metric, view.values[node.dataset.metric]);
    for (const node of document.querySelectorAll("[data-delta]")) {
      const info = deltaInfo(node.dataset.delta);
      node.textContent = info.text;
      node.dataset.sign = info.sign;
    }
  }

  for (const container of document.querySelectorAll("[data-metric]")) {
    const key = container.dataset.metric, metric = metrics.get(key);
    if (!metric) throw Error("Unknown metric binding");
    let number = container;
    if (container.children.length) {
      number = container.querySelector("[data-metric-value],.kpi-value,.metric-value,.value") || document.createElement("output");
      if (!number.parentElement) container.append(number);
      delete container.dataset.metric; number.dataset.metric = key;
    }
    number.setAttribute("aria-label", metric.label);
  }

  const controls = [...document.querySelectorAll("[data-report-filter]")];
  function select(index) {
    view = index < 0 ? record.all : record.options[index].view;
    for (const control of controls) {
      if (control.tagName === "SELECT") control.value = String(index);
      else for (const button of control.querySelectorAll("button")) button.setAttribute("aria-pressed", String(Number(button.value) === index));
    }
    drawLists();
    for (const listener of listeners.slice()) listener(view);
    sync();
  }
  for (const control of controls) {
    const choices = ["All", ...record.options.map(o => label(o.label))];
    if (control.tagName === "SELECT") {
      control.replaceChildren(...choices.map((text,i) => new Option(text, String(i-1))));
      control.onchange = () => select(Number(control.value));
    } else {
      control.replaceChildren(...choices.map((text,i) => {
        const button = document.createElement("button");
        button.textContent = text; button.value = i-1; button.onclick = () => select(i-1);
        return button;
      }));
    }
  }
  window.REPORT = Object.freeze({format, label, onChange(fn) { listeners.push(fn); fn(view); sync(); }});
  function verifyView() {
    sync();
    for (const [key] of metrics) {
      const node = [...document.querySelectorAll("[data-metric]")].find(n => n.dataset.metric === key && n.textContent === format(key, view.values[key]));
      if (!node || !node.getClientRects().length || getComputedStyle(node).visibility === "hidden") throw Error("Missing metric " + key);
    }
    if (Object.keys(view.groups).length && !listeners.length && !lists.length) throw Error("No report drawing callback");
    if (view.rows && !document.documentElement.classList.contains("analytical")) {
      for (const plot of document.querySelectorAll("svg")) {
        const box=plot.getBoundingClientRect();
        if(box.width<90 || box.height<60) continue;
        const marks=Array.from(plot.querySelectorAll("path,rect,circle,ellipse,line,polyline,polygon,image,use,text"))
          .filter(n=>!n.closest("defs,clipPath,mask,symbol"));
        if(!marks.some(n=>{const size=n.getBBox();return size.width>0 || size.height>0}))
          throw Error("The chart SVG is empty. Draw the data marks inside draw(view, format, label).");
      }
    }
    for (const {host,limit} of lists) {
      const expected=view.groups[host.dataset.reportRows].items.slice(0,limit);
      const children=[...host.children].filter(n=>n.tagName!=="TEMPLATE");
      if(children.length!==expected.length) throw Error("Incomplete breakdown");
      children.forEach((row,i)=>{
        const item=expected[i];
        if(row.querySelector("[data-label]")?.textContent!==label(item.label)) throw Error("Wrong category");
        for(const n of row.querySelectorAll("[data-value]")) {
          if(n.textContent!==format(n.dataset.value,item.values[n.dataset.value])) throw Error("Wrong grouped value");
        }
      });
    }
  }
  window.verifyReport = testFilter => {
    verifyView();
    if (testFilter && record.options.length) { select(0); verifyView(); select(-1); verifyView(); }
  };
  select(-1);
})();
