import {$, el, post, request, setUnauthorizedHandler} from "./api.js";
import {openAdmin} from "./admin.js";
import {Sheet} from "./dataset.js";
import {icon,mountIcons} from "./icons.js";
import {reviewProposal} from "./review.js";

let ws, dataset, activeOutput="", activeTab="output", busy=false, provider, pending=null;
let liveFrame=null, outputKey="", navToken=0, noticeTimer=null;
let sourceMode=false, requestedRefresh=null, allSessions=[], authInfo={auth_required:false,user:null,is_admin:true};
const sheet=new Sheet(notice,manualEdit,restoreVersion,updateContext);
mountIcons();
function applyTheme(theme){
  document.documentElement.dataset.theme=theme;
  for(const frame of document.querySelectorAll("#stage iframe"))frame.contentWindow?.postMessage({channel:"ds-theme",theme},"*");
  $("theme").replaceChildren(icon(theme==="dark"?"sun":"moon"));
}
applyTheme(localStorage.getItem("ds-theme") || "light");
$("theme").onclick=()=>{const next=document.documentElement.dataset.theme==="dark"?"light":"dark";localStorage.setItem("ds-theme",next);applyTheme(next)};
function updateContext(){
  renderPicker();
  if(!dataset)return;
  const version=activeTab==="dataset" ? dataset.history.find(v=>v.id===sheet.version)?.number : dataset.number;
  $("context-name").textContent=dataset.name+" · v"+(version??dataset.number);
  $("float-context").textContent=$("context-name").textContent;
}
async function openReview(pid){
  const path=route();
  await reviewProposal(path,pid,showDialog,async(did,action)=>{
    if(path!==route())return;
    setBusy(true);
    try{
      await refresh(did);
      if(action==="apply" && activeTab!=="dataset")$("updated-dot").hidden=false;
      notice();
    }finally{setBusy(false)}
  });
}
async function manualEdit(plan,base){
  if(busy || !dataset)return;
  setBusy(true);
  try{
    const r=await post(route("/datasets/"+dataset.id+"/proposals"),{base,plan});
    await refresh(dataset.id);await openReview(r.proposal);notice();
  }catch(e){notice(e.message)}finally{setBusy(false)}
}
async function restoreVersion(target){
  if(busy || !dataset)return;
  setBusy(true);
  try{const r=await post(route("/datasets/"+dataset.id+"/restore"),{base:dataset.revision,target});
      await refresh(dataset.id);await openReview(r.proposal);notice()}
  catch(e){notice(e.message)}finally{setBusy(false)}
}
function notice(message="", autoHideMs=0) {
  clearTimeout(noticeTimer);
  $("notice").textContent=message;
  $("notice").hidden=!message;
  if(message && autoHideMs>0) noticeTimer=setTimeout(()=>notice(), autoHideMs);
}
function route(suffix="") {return "/sessions/"+ws.id+suffix}
function activeRevision() {return ws?.revisions.find(r=>r.id===activeOutput)}
function setBusy(value) {
  busy=value;
  for(const id of ["new-workspace","workspaces","import","revision-picker","dataset-select","ref-session"]) $(id).disabled=value;
  $("send").disabled=value || !$("prompt").value.trim();
  if($("float-send"))$("float-send").disabled=value;
  if($("redesign-output"))$("redesign-output").disabled=value;
  $("prompt").setAttribute("aria-busy",String(value));
}
function chooseTab(tab) {
  activeTab=tab==="dataset" && dataset ? "dataset":"output";
  const viewingSheet=activeTab==="dataset";
  $("dataset-modes").hidden=!viewingSheet;
  $("output-modes").hidden=viewingSheet || !activeRevision();
  if(viewingSheet)$("updated-dot").hidden=true;
  updateContext();
  for(const name of ["dataset","output"]) {
    $(name+"-tab").setAttribute("aria-selected",String(activeTab===name));
    $(name+"-view").hidden=activeTab!==name;
  }
}
function showDialog(title,content,review=false) {
  $("dialog").classList.toggle("review",review);
  $("dialog-title").textContent=title; $("dialog-content").replaceChildren(content);
  if(!$("dialog").open) $("dialog").showModal();
}
$("close").onclick=()=>$("dialog").close();
$("dialog").onclick=e=>{if(e.target===$("dialog")) $("dialog").close()};
$("output-tab").onclick=()=>chooseTab("output");
$("dataset-tab").onclick=()=>chooseTab("dataset");
async function syncStatus(){
  const status=await request("/status");
  provider=status;
  $("provider-status").textContent=status.configured?"AI configured":"Connect AI";
  $("connection").classList.toggle("connected",status.configured);
  return status;
}
$("connection").onclick=async()=>{
  if(!authInfo.is_admin){
    const box=el("div",undefined,"dialog-help");
    box.append(el("p",provider?.configured ? "Configured model: "+provider.model+". Connection is checked when you send a message." :
      "The workspace administrator has not configured an AI provider yet."));
    box.append(el("p","For generation the provider receives your request, column profiles, up to three sample rows, and relevant output context. Dashboard design also uses computed totals and complete result tables computed locally for the requested page."));
    showDialog("AI connection",box);
    return;
  }
  const box=el("div",undefined,"dialog-help");
  try{
    const cfg=await request("/admin/llm");
    const statusLine=el("p","Source: "+(cfg.source==="database"?"Database override":"Environment defaults")+(cfg.has_api_key?" · Key: "+cfg.api_key_hint:" · No API key set"));
    const form=el("form",undefined,"auth-form");
    const lUrl=el("label","Provider Base URL","auth-field"), iUrl=el("input");
    iUrl.type="url";iUrl.required=true;iUrl.value=cfg.base_url;iUrl.placeholder="https://api.groq.com/openai/v1";lUrl.append(iUrl);
    const lModel=el("label","Model","auth-field"), iModel=el("input");
    iModel.type="text";iModel.required=true;iModel.value=cfg.model;iModel.placeholder="openai/gpt-oss-120b";lModel.append(iModel);
    const lKey=el("label","API Key","auth-field"), iKey=el("input");
    iKey.type="password";iKey.autocomplete="off";
    iKey.placeholder=cfg.has_api_key?"Leave blank to keep ("+cfg.api_key_hint+")":"Paste provider API key";
    lKey.append(iKey);
    const errEl=el("p","","auth-error");errEl.hidden=true;
    const actions=el("div",undefined,"dialog-actions");
    const save=el("button","Save settings","primary");save.type="submit";
    const reset=el("button","Reset to env");reset.type="button";
    actions.append(save,reset);
    form.append(lUrl,lModel,lKey,errEl,actions);
    form.onsubmit=async ev=>{
      ev.preventDefault();errEl.hidden=true;save.disabled=true;reset.disabled=true;
      try{
        const payload={base_url:iUrl.value.trim(),model:iModel.value.trim()};
        if(iKey.value.trim())payload.api_key=iKey.value.trim();
        await post("/admin/llm",payload);
        await syncStatus();$("dialog").close();notice("AI provider settings saved.",3500);
      }catch(e){errEl.textContent=e.message;errEl.hidden=false}
      finally{save.disabled=false;reset.disabled=false}
    };
    reset.onclick=async()=>{
      errEl.hidden=true;save.disabled=true;reset.disabled=true;
      try{
        await post("/admin/llm/reset",{});
        await syncStatus();$("dialog").close();notice("Reverted AI settings to environment defaults.",3500);
      }catch(e){errEl.textContent=e.message;errEl.hidden=false}
      finally{save.disabled=false;reset.disabled=false}
    };
    box.append(statusLine,form);
  }catch(e){
    box.append(el("p",e.message));
  }
  showDialog("AI connection",box);
};
$("new-workspace").onclick=()=>{
  const form=el("form"), label=el("label","Workspace name"), input=el("input");
  input.required=true;input.maxLength=100;input.placeholder="Untitled analysis";label.append(input);
  const submit=el("button","Create workspace","primary");submit.type="submit";form.append(label,submit);
  form.onsubmit=async event=>{
    event.preventDefault();if(!input.value.trim()) return;submit.disabled=true;
    try{const s=await post("/sessions",{name:input.value.trim()});$("dialog").close();toggleRail(false);allSessions=await request("/sessions");await navigate(s.id)}
    catch(error){notice(error.message)}finally{submit.disabled=false}
  };showDialog("New workspace",form);input.focus();
};
function toggleRail(open){
  $("rail").hidden=!open;$("workspaces").setAttribute("aria-expanded",String(open));
}
document.addEventListener("click",e=>{
  if($("rail").hidden || $("dialog").open)return;
  if(!$("rail").contains(e.target) && !$("workspaces").contains(e.target))toggleRail(false);
});
document.addEventListener("keydown",e=>{
  if(e.key==="Escape" && !$("rail").hidden && !$("dialog").open)toggleRail(false);
});
function syncRefOptions(){
  const sel=$("ref-session");
  if(!sel)return;
  const current=sel.value;
  const others=allSessions.filter(s=>s.id!==ws?.id);
  sel.hidden=others.length===0;
  sel.replaceChildren(new Option("@ Reference",""));
  for(const s of others)sel.add(new Option("@"+s.name,s.id));
  if(others.some(s=>s.id===current))sel.value=current;
  sel.classList.toggle("active",Boolean(sel.value));
}
$("ref-session").onchange=()=>{$("ref-session").classList.toggle("active",Boolean($("ref-session").value))};
function renameWorkspaceDialog(item){
  const form=el("form"), label=el("label","Workspace name"), input=el("input");
  input.required=true;input.maxLength=100;input.value=item.name;label.append(input);
  const submit=el("button","Save name","primary");submit.type="submit";form.append(label,submit);
  form.onsubmit=async event=>{
    event.preventDefault();const nextName=input.value.trim();if(!nextName)return;submit.disabled=true;
    try{
      await request("/sessions/"+item.id,{method:"PATCH",headers:{"Content-Type":"application/json"},body:JSON.stringify({name:nextName})});
      $("dialog").close();
      if(ws?.id===item.id){ws.name=nextName;$("workspace-name").textContent=nextName}
      await listSessions();
      notice("Renamed workspace.",3500);
    }catch(error){notice(error.message)}finally{submit.disabled=false}
  };
  showDialog("Rename workspace",form);input.focus();input.select();
}
function deleteWorkspaceDialog(item){
  const box=el("div",undefined,"dialog-help");
  box.append(el("p",`Delete workspace "${item.name}" and all of its datasets, versions, dashboards, and chat history? This cannot be undone.`));
  const actions=el("div",undefined,"dialog-actions");
  const cancel=el("button","Cancel","button"), del=el("button","Delete workspace","primary");
  cancel.type="button";del.type="button";
  cancel.onclick=()=>$("dialog").close();
  del.onclick=async()=>{
    del.disabled=true;
    try{
      await request("/sessions/"+item.id,{method:"DELETE"});
      $("dialog").close();
      for(const k of ["ds-output-"+item.id,"ds-dataset-"+item.id])localStorage.removeItem(k);
      let sessions=await request("/sessions");
      if(!sessions.length){const created=await post("/sessions",{name:"My Workspace"});sessions=[created]}
      allSessions=sessions;
      if(ws?.id===item.id)await navigate(sessions[0].id);
      else await listSessions();
      notice("Deleted workspace.",3500);
    }catch(error){notice(error.message)}finally{del.disabled=false}
  };
  actions.append(cancel,del);box.append(actions);
  showDialog("Delete workspace",box);
}
async function listSessions(){
  const sessions=await request("/sessions");
  allSessions=sessions;syncRefOptions();
  const rows=sessions.map(item=>{
    const wrap=el("div",undefined,"session-row");
    const button=el("button",undefined,"session-option");
    button.setAttribute("aria-label",item.name);
    button.setAttribute("aria-current",String(item.id===ws?.id));
    const body=el("span",undefined,"session-opt-body");
    body.append(el("span",item.name,"session-opt-title"));
    const meta=item.dataset_name?`${item.dataset_name} · ${item.version_count} ${item.version_count===1?"version":"versions"}`:"No dataset";
    const sub=el("small",meta,"session-opt-meta");sub.setAttribute("aria-hidden","true");
    body.append(sub);
    button.append(icon("file"),body);
    button.onclick=()=>{if(!busy)navigate(item.id).then(()=>{if(innerWidth<850)toggleRail(false)}).catch(e=>notice(e.message))};
    const rowActions=el("div",undefined,"session-row-actions");
    const renBtn=el("button","✎","session-row-btn");renBtn.type="button";renBtn.title="Rename workspace";renBtn.setAttribute("aria-label","Rename workspace");
    renBtn.onclick=e=>{e.stopPropagation();if(!busy)renameWorkspaceDialog(item)};
    const delBtn=el("button","×","session-row-btn danger");delBtn.type="button";delBtn.title="Delete workspace";delBtn.setAttribute("aria-label","Delete workspace");
    delBtn.onclick=e=>{e.stopPropagation();if(!busy)deleteWorkspaceDialog(item)};
    rowActions.append(renBtn,delBtn);
    wrap.append(button,rowActions);
    return wrap;
  });$("session-list").replaceChildren(...rows);
}
$("workspaces").onclick=()=>{const open=$("rail").hidden;toggleRail(open);if(open)listSessions().catch(e=>notice(e.message))};
$("close-rail").onclick=()=>toggleRail(false);
function outputItems() {
  const latest=new Map();
  for(const rev of ws.revisions) latest.set(rev.artifact_id,rev);
  const items=[...latest.values()].map(r=>({key:r.artifact_id,title:r.title,id:r.id}));
  for(const m of ws.messages.filter(m=>m.role==="assistant" && !m.revision_id)) {
    const title=m.body.replace(/[#*_]/g,"").split("\n").find(Boolean)?.slice(0,52) || "Analysis";
    items.push({key:"m"+m.id,title,id:"m"+m.id});
  }
  return items;
}
function selectOutput(id,focus=true) {
  activeOutput=id;
  localStorage.setItem("ds-output-"+ws.id,id);
  const linked=ws.datasets.find(d=>d.id===activeRevision()?.dataset_id);
  if(linked && linked.id!==dataset?.id) {setDataset(linked.id);renderChat()}
  if(focus) chooseTab("output");
  sourceMode=false;renderOutput();markSelection();
}
function markSelection(){
  for(const card of $("messages").querySelectorAll("[data-output]"))card.classList.toggle("selected",card.dataset.output===activeOutput);
}
let sourceKey="";
function renderModes(){
  const rev=activeRevision(),code=Boolean(sourceMode && rev);
  $("output-modes").hidden=activeTab==="dataset" || !rev;
  $("show-preview").setAttribute("aria-pressed",String(!code));$("show-code").setAttribute("aria-pressed",String(code));
  $("source-view").hidden=!code;$("stage").hidden=code;
  if(code && sourceKey!==rev.id){
    const id=rev.id;sourceKey=id;$("source-view").textContent="Loading source…";
    request(route("/outputs/"+id+"/code")).then(parts=>{
      if(sourceKey===id){
        const sections=["HTML",parts.html,"CSS",parts.css,"JavaScript",parts.javascript];
        if(parts.report)sections.push("Measures",JSON.stringify(parts.report,null,2));
        if(parts.analysis)sections.push("Executed queries",JSON.stringify(parts.analysis.plan.queries,null,2),"Result tables",JSON.stringify(parts.analysis.data.tables,null,2));
        $("source-view").textContent=sections.join("\n\n");
      }
    }).catch(e=>{if(sourceKey===id){sourceKey="";$("source-view").textContent=e.message}});
  }
}
$("show-preview").onclick=()=>{sourceMode=false;renderModes()};
$("show-code").onclick=()=>{sourceMode=true;renderModes()};
$("update-output").onclick=()=>{
  if(busy)return;
  const rev=activeRevision();if(!rev)return;
  setDataset(rev.dataset_id);
  requestedRefresh=rev.id;
  $("prompt").value="Update this dashboard to use the current dataset version. Keep its title, layout and interactive controls.";
  $("composer").requestSubmit();
};
function renderOutput() {
  const rev=activeRevision();
  const linked=ws.datasets.find(d=>d.id===rev?.dataset_id);
  const latest=rev && !ws.revisions.some(r=>r.artifact_id===rev.artifact_id && r.version>rev.version);
  $("update-output").hidden=!linked || !latest || linked.revision===rev?.data_revision;
  if(linked)$("update-output").textContent="Update to v"+linked.number;
  $("output-foot").textContent=rev ? (linked ? linked.name+" · Dataset v"+rev.data_number : "No linked dataset")+"  /  Saved" : (activeOutput ? "Analysis saved" : "No saved output");
  if(rev && latest){
    const redesign=el("button","Redesign","link-button measure-link");
    redesign.title="Generate a new visual design for this saved output";
    redesign.disabled=busy;
    redesign.id="redesign-output";
    redesign.onclick=()=>{
      if(busy)return;
      $("prompt").value="Redesign this dashboard. Keep the analytical question, measures and filters. Choose a different visual approach.";
      $("composer").requestSubmit();
    };
    $("output-foot").append(redesign);
  }
  if(rev?.has_report){
    const button=el("button","Calculations","link-button measure-link");
    button.onclick=async()=>{
      try {
        const {report,analysis}=await request(route("/outputs/"+rev.id+"/code"));
        if(analysis){
          const panel=el("div",undefined,"measure-info");
          panel.append(el("p",analysis.data.dataset+" · Dataset v"+analysis.data.version+" · "+analysis.data.source_rows+" source rows"));
          for(const q of analysis.plan.queries){
            const details=el("details"), result=analysis.data.tables[q.name];
            details.append(el("summary",q.name+" · "+result.rows.length+" result rows"),el("pre",q.sql),el("pre",JSON.stringify(result,null,2)));
            panel.append(details);
          }
          showDialog("Executed analysis",panel,true);return;
        }
        const box=el("div",undefined,"measure-info");
        box.append(el("p",(linked?.name || "Dataset")+" · Version "+rev.data_number));
        for(const m of report.metrics){
          const formula=m.op==="count"?"Count of rows":m.op==="ratio"?"Sum of "+m.column+" ÷ sum of "+m.denominator:
            m.op==="weighted_mean"?"Mean of "+m.column+", weighted by "+m.denominator:
            ({sum:"Sum",mean:"Mean",min:"Minimum",max:"Maximum",median:"Median",distinct:"Distinct nonempty values"}[m.op]+" of "+m.column);
          const item=el("div");item.append(el("b",m.label),el("span",formula));box.append(item);
        }
        if(report.groups.length)box.append(el("p","Grouped by "+report.groups.join(" and ")+"."));
        showDialog("Dashboard calculations",box);
      }catch(error){notice(error.message)}
    };
    $("output-foot").append(button);
  }
  renderPicker();
  renderModes();
  const renderKey=ws.id+"/"+activeOutput;
  if(renderKey===outputKey) return;
  outputKey=renderKey;liveFrame=null;
  const stage=$("stage");stage.replaceChildren();
  if(rev) {
    liveFrame=makeFrame(rev.id,rev.title);stage.append(liveFrame);
  }else if(activeOutput) {
    const item=ws.messages.find(m=>"m"+m.id===activeOutput);
    if(item?.rendered){const article=el("article",undefined,"markdown-output");article.innerHTML=item.rendered;stage.append(article)}
  }else{
    const empty=el("div",undefined,"empty");
    empty.append(el("span","▥","tile"),el("h2","Your output appears here"),
      el("p",dataset ? "Ask the analyst for a chart, dashboard or summary." : "Import a dataset to start exploring."));
    if(!dataset){const button=el("button","Import data","primary");button.onclick=()=>{if(!busy)$("file").click()};empty.append(button)}
    stage.append(empty);
  }
}
function renderPicker(){
  if(!ws)return;
  const select=$("revision-picker"),onSheet=activeTab==="dataset";
  const items=onSheet ? ws.datasets.flatMap(d=>d.history.map(v=>({id:v.id,title:"v"+v.number+" · "+v.title+(ws.datasets.length>1?" · "+d.name:"")}))) :
    [...ws.revisions].reverse().map(r=>({id:r.id,title:r.display_label || "v"+r.version+" · "+r.title}))
      .concat(outputItems().filter(i=>i.key.startsWith("m")).map(i=>({id:i.id,title:i.title})));
  select.replaceChildren(...items.map(item=>new Option(item.title,item.id,false,item.id===(onSheet?sheet.version:activeOutput))));
  if(!items.length)select.add(new Option("Workspace output",""));
  const rev=activeRevision();
  $("lineage").textContent=onSheet?(sheet.compare?"Full-sheet diff":"Deterministic grid"):rev?.data_number?"Dataset v"+rev.data_number:"";
  if(!onSheet && rev?.data_number)$("lineage").prepend(icon("database"));
}
$("revision-picker").onchange=()=>{
  const id=$("revision-picker").value;
  if(activeTab==="output")selectOutput(id);
  else {
    const data=ws.datasets.find(d=>d.history.some(v=>v.id===id));if(!data)return;
    setDataset(data.id);sheet.setVersion(id);renderPicker();
  }
};
$("done-compare").onclick=()=>{sheet.setMode(false);renderPicker()};
function makeFrame(rid,title) {
  const frame=el("iframe");frame.setAttribute("sandbox","allow-scripts");frame.referrerPolicy="no-referrer";
  frame.title=title;frame.dataset.revision=rid;
  frame.addEventListener("load",()=>frame.contentWindow?.postMessage({channel:"ds-theme",theme:document.documentElement.dataset.theme},"*"));
  frame.src="/api"+route("/frames/"+rid);return frame;
}
window.addEventListener("message",event=>{
  const data=event.data;
  if(event.origin!=="null" || !data || data.channel!=="ds-frame" || !["ready","error"].includes(data.status)) return;
  if(pending && event.source===pending.frame.contentWindow && data.revision===pending.id) pending.resolve({status:data.status,detail:String(data.detail || "").slice(0,200)});
  else if(liveFrame && event.source===liveFrame.contentWindow && data.revision===liveFrame.dataset.revision && data.status==="error")
    notice("This output encountered a runtime error. Select a saved version or ask the analyst to revise it.");
});
async function preview(id,repairable=false) {
  const frame=makeFrame(id,"Checking new output");frame.className="preview-frame";frame.setAttribute("aria-hidden","true");
  let timeout,result;
  try {
    result=await new Promise(resolve=>{
      pending={id,frame,resolve};timeout=setTimeout(()=>resolve({status:"error",detail:"Timed out drawing the preview."}),10000);document.body.append(frame);
    });
  }finally{clearTimeout(timeout);pending=null;frame.remove()}
  if(result.status==="error" && repairable){
    notice("Correcting a chart rendering error…");
    const fixed=await post(route("/frames/"+id+"/repair"),{detail:result.detail});
    return preview(fixed.revision);
  }
  const ack=await post(route("/frames/"+id+"/"+result.status),{});
  if(ack.state==="ready")return id;
  throw new Error("The generated output failed to initialize."+(result.detail?" "+result.detail:""));
}
function renderChat() {
  renderHistory();
  const list=$("messages");list.replaceChildren();
  if(!ws.messages.length) {
    const intro=el("div",undefined,"intro");
    intro.append(el("h2","Start an analysis"),el("p","Import a dataset, then ask a question about its columns, patterns or trends."));list.append(intro);
  }
  for(const m of ws.messages) {
    const card=el("article",undefined,"message "+m.role);
    if(m.role==="user"){card.className="msg-user";card.textContent=m.body;list.append(card);continue}
    if(m.role==="assistant")card.className="msg-assistant";
    if(m.role==="event") card.append(icon("file"),document.createTextNode(m.body));
    else if(m.role==="proposal"){
      const proposal=ws.proposals.find(p=>p.id===m.revision_id);
      if(!proposal)continue;
      const state=proposal.state==="applied"?"Saved as v"+proposal.saved_number:proposal.state==="pending"?"Review changes":"Discarded";
      const link=el("button",undefined,"ref-card"), words=el("span"), tile=el("span",undefined,"tile");
      tile.append(icon("compare"));words.append(el("b",proposal.title),el("small",state+" · "+proposal.affected+" affected "+(proposal.affected===1?"row":"rows")));
      link.append(tile,words);link.disabled=proposal.state==="discarded";
      link.onclick=()=>{if(!busy)openReview(proposal.id).catch(e=>notice(e.message))};
      card.append(el("div","Dataset change","message-top"),link);
    }else {
      const line=el("div",undefined,"message-top");
      if(m.role==="assistant") line.classList.add("assistant-label");
      line.append(el("span",m.role==="user"?"You":m.role==="error"?"Request issue":"Workspace analyst"));
      const bubble=el("div",undefined,m.role==="assistant"?"msg-prose":"bubble");
      if(m.role==="assistant"){
        bubble.innerHTML=m.rendered;
        for(const table of bubble.querySelectorAll("table")){
          table.classList.add("md-tbl","tabular");
          for(const cell of table.querySelectorAll("td:last-child")){
            const value=cell.textContent.trim();
            if(/^[+-]₹/.test(value))cell.classList.add(value.startsWith("-")?"neg":"pos");
          }
        }
      }else bubble.textContent=m.body;
      if(m.role==="assistant")card.append(bubble);else card.append(line,bubble);
      if(m.role==="assistant") {
        const rev=ws.revisions.find(r=>r.id===m.revision_id);
        const link=el("button",undefined,"artifact-card"), text=el("span");
        const tile=el("span",undefined,"tile");tile.append(icon(rev?"chart":"file"));
        text.append(el("div",rev?rev.title+" (v"+rev.version+")":"Open analysis","art-title"),
          el("div",rev?"Pinned to Dataset v"+rev.data_number+" · Click to open":"Markdown analysis","art-meta"));
        link.dataset.output=rev?.id || "m"+m.id;
        const arrow=el("span",undefined,"open-arrow");arrow.append(icon("next"));
        link.append(text,arrow);
        link.onclick=()=>{if(!busy) selectOutput(rev?.id || "m"+m.id)};
        if(rev?.data_number>1){
          const diff=el("button",undefined,"diff-pill-btn");
          const removed=ws.id==="trading-reference" && rev.version===5?" (9 rows removed)":"";
          diff.append(icon("compare"),el("span","Dataset updated → v"+rev.data_number+removed+" · View full-sheet diff"));
          diff.onclick=()=>{if(dataset?.id!==rev.dataset_id)setDataset(rev.dataset_id);chooseTab("dataset");sheet.openCompare(rev.data_revision);renderPicker()};
          card.append(diff);
        }
        if(rev || !ws.revisions.length)card.append(link);
        if(m.references?.length){
          const row=el("div",undefined,"ref-used-row");
          for(const ref of m.references){
            const pill=el("button",undefined,"ref-used-pill");
            pill.append(icon("layers"),el("span","Referenced: "+ref.name));
            pill.onclick=()=>{if(!busy)navigate(ref.id).catch(e=>notice(e.message))};
            row.append(pill);
          }
          card.append(row);
        }
      }
    }list.append(card);
  }
  markSelection();list.scrollTop=list.scrollHeight;
}
const pane=$("chat-pane");
let showHistory=false, focused=false;
function sideView(history) {
  showHistory=history;
  if(history && ws)renderHistory();
  $("chat-tab").classList.toggle("active",!history);
  $("history-tab").classList.toggle("active",history);
  $("chat-tab").setAttribute("aria-pressed",String(!history));
  $("history-tab").setAttribute("aria-pressed",String(history));
  $("rail-chat").hidden=history;$("rail-history").hidden=!history;
  if(!history)$("messages").scrollTop=$("messages").scrollHeight;
}
function toggleFocus() {
  focused=!focused;pane.hidden=focused;$("focus").setAttribute("aria-pressed",String(focused));
  $("focus-dock").hidden=!focused;$("focus-dock").classList.toggle("visible",focused);
  $("railLabel").textContent=focused?"Inspector":"Focus";
  if(focused){$("float-prompt").value=$("prompt").value;$("float-prompt").focus()}
  else{$("prompt").value=$("float-prompt").value;$("prompt").dispatchEvent(new Event("input"))}
}
$("focus").onclick=toggleFocus;
$("open-inspector").onclick=()=>{toggleFocus();sideView(false)};
$("float-send").onclick=()=>{$("prompt").value=$("float-prompt").value;$("composer").requestSubmit();$("float-prompt").value=$("prompt").value};
$("float-prompt").onkeydown=e=>{if(e.key==="Enter"&&!e.isComposing){e.preventDefault();$("float-send").click()}};
document.addEventListener("keydown",e=>{if((e.ctrlKey||e.metaKey)&&e.code==="Backslash"&&!adminOpen){e.preventDefault();toggleFocus()}});
$("chat-tab").onclick=()=>sideView(false);$("history-tab").onclick=()=>sideView(true);
function renderHistory() {
  const root=$("history");root.replaceChildren();
  function section(title){const panel=el("div");panel.append(el("div",title,"hist-label"));root.append(panel);return panel}
  function entry(panel,title,tag,detail,actions,current){
    const card=el("div",undefined,"hist-card"+(current?" current":"")),head=el("div",undefined,"history-head"),buttons=el("div",undefined,"history-buttons");
    head.append(el("strong",title),el("span",tag,"pill"));card.append(head,el("small",detail),buttons);
    for(const [name,action] of actions){const b=el("button",name,"btn btn-subtle");b.onclick=()=>{if(!busy)action()};buttons.append(b)}
    panel.append(card);
  }
  const artifacts=section("Artifact Revisions ("+ws.revisions.length+")");
  for(const r of [...ws.revisions].reverse())entry(artifacts,r.title,"v"+r.version,"Pinned to Dataset v"+(r.data_number||"—"),[["Open",()=>selectOutput(r.id)]],r.id===activeOutput);
  const checkpoints=section("Dataset Checkpoints");
  for(const d of ws.datasets)for(const v of d.history){
    const open=()=>{if(dataset?.id!==d.id)setDataset(d.id);chooseTab("dataset");sheet.setVersion(v.id);renderPicker()};
    const actions=[["Inspect",open]];
    if(v.number>1)actions.push(["Compare vs v1",()=>{if(dataset?.id!==d.id)setDataset(d.id);chooseTab("dataset");sheet.openCompare(v.id,d.history.at(-1).id);renderPicker()}]);
    entry(checkpoints,"v"+v.number+" · "+v.title,v.row_count+" rows",d.name,actions,v.id===sheet.version);
  }
}
$("export-data").onclick=()=>{
  if(!dataset || !sheet.version)return;
  const download=el("a");download.href="/api"+route("/datasets/"+dataset.id+"/export?revision="+encodeURIComponent(sheet.version));
  download.download="";download.click();
};
function setDataset(id,force=false) {
  const next=ws.datasets.find(d=>d.id===id) || ws.datasets.at(-1);
  const changed=force || dataset?.id!==next?.id || dataset?.revision!==next?.revision;
  dataset=next;
  if(changed) sheet.open(ws.id,next);
  if(dataset) localStorage.setItem("ds-dataset-"+ws.id,dataset.id);
  const select=$("dataset-select");select.replaceChildren();
  select.hidden=ws.datasets.length===0;
  for(const d of ws.datasets) select.add(new Option(d.name,d.id,false,d.id===dataset?.id));
  if(dataset)updateContext();else{$("context-name").textContent="No dataset";$("float-context").textContent="No dataset"}
  $("dataset-tab").disabled=!dataset;
}
$("dataset-select").onchange=()=>{setDataset($("dataset-select").value);renderChat()};
async function navigate(id) {
  const token=++navToken;
  setBusy(true);
  let next;
  try{next=await request("/sessions/"+id)}catch(error){if(token===navToken)setBusy(false);throw error}
  if(token!==navToken)return;
  ws=next;localStorage.setItem("ds-workspace",id);$("workspace-name").textContent=ws.name;
  $("prompt").value="";$("send").disabled=true;setBusy(false);notice();
  const latest=ws.messages.filter(m=>m.role==="assistant").at(-1);
  const savedOutput=localStorage.getItem("ds-output-"+ws.id);
  const exists=ws.revisions.some(r=>r.id===savedOutput) || ws.messages.some(m=>m.role==="assistant" && !m.revision_id && "m"+m.id===savedOutput);
  activeOutput=exists ? savedOutput : latest ? latest.revision_id || "m"+latest.id : "";
  const savedDataset=localStorage.getItem("ds-dataset-"+ws.id);
  const linked=ws.datasets.find(d=>d.id===activeRevision()?.dataset_id);
  setDataset(ws.datasets.some(d=>d.id===savedDataset) ? savedDataset : linked?.id,true);
  outputKey="";
  sourceMode=false;chooseTab("output");renderChat();renderOutput();syncRefOptions();
  $("updated-dot").hidden=!(dataset?.number>1);sideView(false);
  $("prompt").placeholder=ws.id==="trading-reference"?"Ask about your trades, filter a symbol, or compare versions...":"Ask about your data, refine a chart, or compare versions…";
  if(!$("rail").hidden)await listSessions();
}
async function refresh(selectedDataset) {
  const id=ws.id,token=navToken;
  const current=await request(route());
  if(token!==navToken || id!==ws.id)return;
  ws=current;setDataset(selectedDataset || dataset?.id);renderChat();renderOutput();
}
$("import").onclick=()=>$("file").click();
$("file").onchange=async()=>{
  const file=$("file").files[0];if(!file || busy)return;
  setBusy(true);notice("Importing "+file.name+"…");
  try {
    const limit=provider?.max_upload_bytes || 10*1024*1024;
    if(file.size>limit)throw new Error("Choose a file no larger than "+Math.round(limit/(1024*1024))+" MiB.");
    const result=await request(route("/datasets?name="+encodeURIComponent(file.name)),{method:"POST",body:file,headers:{"Content-Type":"application/octet-stream"}});
    await refresh(result.id);chooseTab("dataset");toggleRail(false);notice();
  }catch(error){notice(error.message)}finally{$("file").value="";setBusy(false)}
};
$("prompt").oninput=()=>{$("send").disabled=busy || !$("prompt").value.trim()};
$("prompt").onkeydown=e=>{if(e.key==="Enter" && !e.shiftKey && !e.isComposing){e.preventDefault();$("composer").requestSubmit()}};
$("composer").onsubmit=async event=>{
  event.preventDefault();const prompt=$("prompt").value.trim();if(!prompt || busy)return;
  const rev=activeRevision(), selected=dataset?.id;
  const refreshOutput=Boolean(requestedRefresh && requestedRefresh===rev?.id);
  const refSid=$("ref-session")?.value || null;
  requestedRefresh=null;
  setBusy(true);notice("Analyst is working…");$("prompt").value="";
  const user=el("article",prompt,"msg-user");
  $("messages").append(user);$("messages").scrollTop=$("messages").scrollHeight;
  try {
    const payload={prompt,dataset_id:selected,dataset_revision:activeTab==="dataset"?sheet.version:dataset?.revision,revision_id:rev?.id,refresh_output:refreshOutput};
    if(refSid)payload.reference_session_id=refSid;
    const response=await post(route("/chat"),payload);
    if($("ref-session")){$("ref-session").value="";$("ref-session").classList.remove("active")}
    if(response.type==="edit"){
      await refresh(selected);notice();await openReview(response.proposal);return;
    }
    let id;
    if(response.type==="preview"){notice("Checking dashboard…");id=await preview(response.revision,response.repairable)}
    await refresh(selected);
    const latest=ws.messages.filter(m=>m.role==="assistant").at(-1);
    if(id || latest)selectOutput(id || "m"+latest.id);
    notice();
  }catch(error){
    try{await refresh(selected)}catch{}
    notice(error.message);if(!$("prompt").value)$("prompt").value=prompt;
  }finally{setBusy(false)}
};

let authMode="login", pendingVerifyEmail="", adminOpen=false;
function setAuthMode(mode){
  authMode=mode==="register"?"register":"login";
  const reg=authMode==="register";
  $("auth-form").hidden=false;
  $("verify-form").hidden=true;
  $("auth-tab-login").parentElement.hidden=false;
  $("auth-tab-login").classList.toggle("active",!reg);
  $("auth-tab-register").classList.toggle("active",reg);
  $("auth-tab-login").setAttribute("aria-selected",String(!reg));
  $("auth-tab-register").setAttribute("aria-selected",String(reg));
  $("auth-name-wrap").hidden=!reg;
  $("auth-password").autocomplete=reg?"new-password":"current-password";
  $("auth-submit").textContent=reg?"Create account":"Sign in";
  $("auth-error").hidden=true;
}
function showVerifyStep(email){
  pendingVerifyEmail=email;
  $("auth-form").hidden=true;
  $("auth-tab-login").parentElement.hidden=true;
  $("verify-form").hidden=false;
  $("verify-hint").textContent=`We sent a 6-digit verification code to ${email}. Enter it below (expires in 10 minutes).`;
  $("verify-code").value="";
  $("verify-error").hidden=true;
  $("verify-code").focus();
}
$("auth-tab-login").onclick=()=>setAuthMode("login");
$("auth-tab-register").onclick=()=>setAuthMode("register");
$("verify-back").onclick=()=>setAuthMode("login");

function toggleAdminView(forceOpen){
  adminOpen=forceOpen!==undefined?Boolean(forceOpen):!adminOpen;
  if(adminOpen){
    toggleRail(false);
    if(focused)toggleFocus();
  }
  const studio=document.querySelector(".studio");
  if(studio)studio.hidden=adminOpen;
  const center=document.querySelector(".topbar-center");
  if(center)center.hidden=adminOpen;
  if($("focus"))$("focus").hidden=adminOpen;
  $("admin-view").hidden=!adminOpen;
  $("admin-toggle").textContent=adminOpen?"Back to Studio":"Admin";
  if(adminOpen)openAdmin($("admin-view"),{onConfigChanged:syncStatus});
}
$("admin-toggle").onclick=()=>toggleAdminView();

function clearWorkspaceView(){
  ws=null;dataset=null;activeOutput="";outputKey="";allSessions=[];
  $("messages").replaceChildren();
  $("stage").replaceChildren();
  $("history").replaceChildren();
  $("session-list").replaceChildren();
  $("workspace-name").textContent="Workspace";
  $("context-name").textContent="No dataset";
  $("float-context").textContent="No dataset";
  $("dataset-select").hidden=true;
  toggleRail(false);
  toggleAdminView(false);
  showAccount(null);
}

setUnauthorizedHandler(()=>{
  if(!authInfo?.auth_required)return;
  clearWorkspaceView();
  $("auth-gate").hidden=false;
  setAuthMode("login");
  $("auth-error").textContent="Your session has ended. Please sign in again.";
  $("auth-error").hidden=false;
});

function showAccount(auth){
  authInfo=auth||{auth_required:true,user:null,is_admin:false};
  const active=Boolean(auth?.auth_required && auth?.user);
  $("account-email").textContent=active?(auth.user.name||auth.user.email):"";
  $("account-email").hidden=!active;
  $("sign-out").hidden=!active;
  $("admin-toggle").hidden=!(active && auth.is_admin);
  if(!(active && auth.is_admin) && adminOpen)toggleAdminView(false);
}

$("auth-form").onsubmit=async event=>{
  event.preventDefault();
  $("auth-error").hidden=true;
  const email=$("auth-email").value.trim(), password=$("auth-password").value, name=$("auth-name").value.trim();
  $("auth-submit").disabled=true;
  try{
    const path=authMode==="register"?"/auth/register":"/auth/login";
    const body=authMode==="register"?{email,password,name}:{email,password};
    const res=await post(path,body);
    if(res.verification_required){
      showVerifyStep(res.email || email);
      return;
    }
    $("auth-password").value="";
    $("auth-gate").hidden=true;
    const me=await request("/auth/me");
    showAccount(me);
    await loadWorkspace();
  }catch(error){
    if(error.data?.verification_required){
      showVerifyStep(error.data.email || email);
      return;
    }
    $("auth-error").textContent=error.message;
    $("auth-error").hidden=false;
  }finally{$("auth-submit").disabled=false}
};

$("verify-form").onsubmit=async event=>{
  event.preventDefault();
  $("verify-error").hidden=true;
  $("verify-submit").disabled=true;
  try{
    await post("/auth/verify-email",{email:pendingVerifyEmail,code:$("verify-code").value.trim()});
    $("auth-password").value="";
    $("auth-gate").hidden=true;
    const me=await request("/auth/me");
    showAccount(me);
    await loadWorkspace();
  }catch(error){
    $("verify-error").textContent=error.message;
    $("verify-error").hidden=false;
  }finally{$("verify-submit").disabled=false}
};

$("verify-resend").onclick=async()=>{
  $("verify-error").hidden=true;
  $("verify-resend").disabled=true;
  try{
    await post("/auth/resend-code",{email:pendingVerifyEmail});
    $("verify-hint").textContent=`Sent a fresh verification code to ${pendingVerifyEmail}.`;
  }catch(error){
    $("verify-error").textContent=error.message;
    $("verify-error").hidden=false;
  }finally{$("verify-resend").disabled=false}
};

$("sign-out").onclick=async()=>{
  try{await post("/auth/logout",{})}catch{}
  for(const key of Object.keys(localStorage)){
    if(key==="ds-workspace" || key.startsWith("ds-output-") || key.startsWith("ds-dataset-"))localStorage.removeItem(key);
  }
  clearWorkspaceView();
  $("auth-gate").hidden=false;
  setAuthMode("login");
};

async function loadWorkspace(){
  const [status,sessions]=await Promise.all([syncStatus(),request("/sessions")]);
  let list=sessions;
  if(!list.length){
    const created=await post("/sessions",{name:"Untitled analysis"});
    list=[created];
  }
  allSessions=list;
  const saved=localStorage.getItem("ds-workspace");
  const linked=new URLSearchParams(location.search).get("workspace");
  await navigate([linked,saved,"trading-reference"].find(id=>list.some(s=>s.id===id))||list[0].id);
  if(matchMedia("(max-width: 600px)").matches)toggleFocus();
}

async function start() {
  const auth=await request("/auth/me");
  if(auth.auth_required && !auth.user){
    showAccount(null);
    $("auth-gate").hidden=false;
    setAuthMode("login");
    $("auth-email").focus();
    return;
  }
  $("auth-gate").hidden=true;
  showAccount(auth);
  await loadWorkspace();
}
start().catch(error=>notice(error.message));
