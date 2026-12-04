const paths = {
  panel:"M3 5h18v14H3z M9 5v14", layers:"m3 8 9-5 9 5-9 5z M3 12l9 5 9-5 M3 16l9 5 9-5",
  plus:"M12 5v14 M5 12h14", upload:"M12 15V3 M7 8l5-5 5 5 M4 15v5h16v-5",
  moon:"M20 14A8 8 0 0 1 10 4a8.5 8.5 0 1 0 10 10z",sun:"M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8 M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5",
  table:"M3 4h18v16H3z M3 9h18 M9 9v11", clip:"m9 15 7-7a2.1 2.1 0 0 1 3 3l-9 9a4.3 4.3 0 0 1-6-6L14 4",
  "arrow-up":"M12 20V4 M5 11l7-7 7 7",chart:"M4 3v17h17 M8 16v-4 M13 16V6 M18 16V9",
  search:"M15 15l5 5 M10 3a7 7 0 1 0 0 14 7 7 0 1 0 0-14",
  file:"M5 3h9l5 5v13H5z M14 3v6h5 M8 13h8 M8 16h6",compare:"M4 7h15m-4-4 4 4-4 4 M20 17H5m4-4-4 4 4 4",
  focus:"M8 3H3v5 M16 3h5v5 M21 16v5h-5 M3 16v5h5",
  chat:"M4 4h16v12H9l-5 4z", history:"M3 11a9 9 0 1 1 2 7 M3 5v6h6 M12 7v5l3 2",
  down:"m6 9 6 6 6-6",download:"M12 3v12 M7 10l5 5 5-5 M4 16v5h16v-5","right-panel":"M3 4h18v16H3z M15 4v16",
  database:"M3 5c0-4 18-4 18 0s-18 4-18 0z M3 5v14c0 4 18 4 18 0V5 M3 12c0 4 18 4 18 0",next:"m9 5 7 7-7 7"
};
export function icon(name) {
  const ns="http://www.w3.org/2000/svg", svg=document.createElementNS(ns,"svg"), path=document.createElementNS(ns,"path");
  for(const [k,v] of Object.entries({viewBox:"0 0 24 24",width:"15",height:"15",fill:"none",stroke:"currentColor","stroke-width":"1.7","stroke-linecap":"round","stroke-linejoin":"round","aria-hidden":"true"})) svg.setAttribute(k,v);
  path.setAttribute("d",paths[name]);svg.append(path);return svg;
}
export function mountIcons(){for(const i of document.querySelectorAll("[data-icon]")) i.replaceWith(icon(i.dataset.icon))}
