const byId = id => document.getElementById(id);
const source = DATA.rows.map(row => Object.fromEntries(DATA.columns.map((key, i) => [key, row[i]])));
const currency = new Intl.NumberFormat("en-US", {style:"currency",currency:"USD",maximumFractionDigits:0});
const precise = new Intl.NumberFormat("en-US", {style:"currency",currency:"USD"});
const months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
const regionSelect = byId("region");
for (const name of [...new Set(source.map(row => row.Region))]) regionSelect.add(new Option(name,name));
let quarterly = false;
function sumBy(rows, key) {
  const values = new Map();
  for (const row of rows) {
    const label = key(row);
    values.set(label,(values.get(label) || 0) + row.Revenue);
  }
  return [...values];
}
function bars(id, values, colors) {
  const container = byId(id);
  container.replaceChildren();
  const total = values.reduce((sum,item) => sum+item[1],0);
  for (const [index,[name,amount]] of values.sort((a,b)=>b[1]-a[1]).entries()) {
    const box = document.createElement("div"), label = document.createElement("div");
    label.className = "bar-label"; label.append(document.createTextNode(name));
    const value = document.createElement("b"); value.textContent = currency.format(amount); label.append(value);
    const track = document.createElement("div"), fill = document.createElement("div");
    track.className = "track"; fill.className = "fill";
    fill.style.width = (100*amount/total)+"%"; fill.style.background = colors[index%colors.length];
    track.append(fill); box.append(label,track); container.append(box);
  }
}
function paintChart(values) {
  const wrap = byId("chart"), svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS,"svg");
  const width = Math.max(wrap.clientWidth,280), height = Math.max(Math.min(width*.29,210),145);
  svg.setAttribute("viewBox","0 0 "+width+" "+height);
  svg.setAttribute("role","img"); svg.setAttribute("aria-label","Revenue by "+(quarterly?"quarter":"month"));
  function el(tag, attrs, parent=svg) {
    const n=document.createElementNS(svgNS,tag);
    for(const [k,v] of Object.entries(attrs)) n.setAttribute(k,v);
    parent.append(n); return n;
  }
  const left=43,right=width-15,top=13,bottom=height-23;
  const max=Math.ceil(Math.max(...values.map(v=>v[1]))/10000)*10000 || 10000;
  const point = (v,i) => [left+(right-left)*i/Math.max(values.length-1,1),bottom-(bottom-top)*v/max];
  for(let i=0;i<=3;i++) {
    const y=bottom-(bottom-top)*i/3;
    el("line",{x1:left,x2:right,y1:y,y2:y,stroke:"#dddde2","stroke-dasharray":"3 4"});
    el("text",{x:left-9,y:y+3,"text-anchor":"end"}).textContent="$"+Math.round(max*i/3000)+"k";
  }
  const gradient=el("linearGradient",{id:"wash",x1:"0",x2:"0",y1:"0",y2:"1"},el("defs",{}));
  el("stop",{offset:"0%","stop-color":"#65abef","stop-opacity":".37"},gradient);
  el("stop",{offset:"100%","stop-color":"#65abef","stop-opacity":".035"},gradient);
  const points=values.map((v,i)=>point(v[1],i));
  const line=points.map((p,i)=>(i?"L":"M")+p.join(" ")).join(" ");
  el("path",{d:line+" L"+right+" "+bottom+" L"+left+" "+bottom+" Z",fill:"url(#wash)"});
  el("path",{d:line,fill:"none",stroke:"#0873ce","stroke-width":"2.8","stroke-linejoin":"round"});
  values.forEach(([label,amount],i)=>{
    const [x,y]=points[i];
    if(width>460 || i%2===0 || quarterly) el("text",{x,y:height-4,"text-anchor":"middle"}).textContent=label;
    const mark=el("circle",{cx:x,cy:y,r:i===points.length-1?5:3,fill:i===points.length-1?"#0873ce":"#fff",stroke:"#0873ce","stroke-width":"1.5"});
    el("title",{},mark).textContent=label+" · "+currency.format(amount);
  });
  wrap.replaceChildren(svg);
}
function render() {
  const rows=source.filter(r=>regionSelect.value==="All regions" || r.Region===regionSelect.value);
  const revenue=rows.reduce((s,r)=>s+r.Revenue,0), orders=rows.reduce((s,r)=>s+r.Orders,0);
  byId("revenue").textContent=currency.format(revenue); byId("orders").textContent=orders.toLocaleString("en-US");
  byId("average").textContent=orders?precise.format(revenue/orders):"—";
  byId("month").setAttribute("aria-pressed",String(!quarterly)); byId("quarter").setAttribute("aria-pressed",String(quarterly));
  byId("trend-period").textContent=quarterly?"Quarterly gross sales":"Monthly gross sales";
  paintChart(sumBy(rows,r=>{const m=Number(r.Month.slice(-2));return quarterly?"Q"+Math.ceil(m/3):months[m-1]}));
  bars("categories",sumBy(rows,r=>r.Category),["#1677cb","#539bd8","#8ab9de","#99a9bd"]);
  bars("regions",sumBy(rows,r=>r.Region),["#218665","#56a288","#86b9a5","#b6c8bd"]);
}
regionSelect.onchange=render; byId("month").onclick=()=>{quarterly=false;render()};
byId("quarter").onclick=()=>{quarterly=true;render()}; window.addEventListener("resize",render); render();
