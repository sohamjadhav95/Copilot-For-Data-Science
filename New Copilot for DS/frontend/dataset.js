import {$,el,request} from "./api.js";
import {diffTable,displayCell} from "./review.js";

function columnLabel(i) {
  let text="";
  for(let n=i+1;n>0;n=Math.floor((n-1)/26))text=String.fromCharCode(65+(n-1)%26)+text;
  return text;
}
function inputValue(raw,type) {
  if(raw==="")return null;
  if(type==="number"){
    if(!raw.trim() || !Number.isFinite(Number(raw))) throw new Error("Enter a finite number or clear the cell.");
    return Number(raw);
  }
  if(type==="boolean"){
    if(!/^(true|false)$/i.test(raw))throw new Error("Enter true or false, or clear the cell.");
    return raw.toLowerCase()==="true";
  }
  return raw;
}

export class Sheet {
  constructor(onError, onEdit, onRestore, onContext) {
    Object.assign(this,{onError,onEdit,onRestore,onContext,size:60,token:0,compare:false});
    $("search").oninput=()=>{this.offset=0;this.token++;clearTimeout(this.timer);this.timer=setTimeout(()=>this.load(),150)};
    $("prev").onclick=()=>{this.offset=Math.max(0,this.offset-this.size);this.load()};
    $("next").onclick=()=>{this.offset+=this.size;this.load()};
    $("compare-base").onchange=()=>{this.offset=0;this.load()};
    $("compare-only").onchange=()=>{this.offset=0;this.load()};
    $("show-sheet").onclick=()=>this.setMode(false);
    $("show-compare").onclick=()=>this.setMode(true);
    $("restore").onclick=()=>this.onRestore(this.version);
    $("cell-value").oninput=()=>{$("review-cell").hidden=!this.cell || $("cell-value").value===String(this.cell.value??"")};
    $("value-bar").onsubmit=e=>{
      e.preventDefault();
      if(!this.cell || this.version!==this.dataset.revision || this.compare)return;
      try{
        const {column,row,type}=this.cell;
        this.onEdit({title:"Edit "+column+" in row "+row,operations:[{action:"set",row,column,value:inputValue($("cell-value").value,type)}]},this.version);
      }catch(error){this.onError(error.message)}
    };
  }
  clearCell() {
    this.cell=null;$("cell-ref").textContent="—";$("cell-value").value="";$("cell-value").disabled=true;$("review-cell").hidden=true;
  }
  open(session,dataset) {
    this.session=session;this.dataset=dataset;this.compare=false;this.token++;
    if($("compare-only"))$("compare-only").checked=false;
    clearTimeout(this.timer);this.clearCell();$("grid").replaceChildren();$("sheet-size").textContent="";
    if(!dataset)return;
    this.setVersion(dataset.revision);
  }
  openCompare(versionId, baseId=null) {
    this.setVersion(versionId, {load:true, compare:true, baseId});
  }
  setVersion(id, {load=true, compare=null, baseId=null}={}) {
    this.version=id;
    const current=this.dataset.history.find(v=>v.id===id);
    const choices=this.dataset.history.filter(v=>v.id!==id);
    $("compare-base").replaceChildren(...choices.map(v=>new Option("v"+v.number+" · "+v.title,v.id)));
    if(baseId && choices.some(v=>v.id===baseId)) $("compare-base").value=baseId;
    else {
      const prior=current ? choices.filter(v=>v.number<current.number).sort((a,b)=>b.number-a.number)[0] : null;
      if(prior || choices[0]) $("compare-base").value=(prior || choices[0]).id;
    }
    $("restore").hidden=id===this.dataset.revision;
    $("show-compare").disabled=!choices.length;
    $("show-compare").title=choices.length?"Compare dataset versions":"Edit the dataset to create a second version to compare";
    $("search").value="";this.sort=null;this.desc=false;
    const nextCompare=compare!==null?(compare && choices.length>0):(this.compare && choices.length>0);
    this.setMode(nextCompare, load);this.onContext();
  }
  setMode(compare, load=true) {
    this.compare=compare;this.offset=0;this.clearCell();
    if(!compare && $("compare-only"))$("compare-only").checked=false;
    $("show-sheet").setAttribute("aria-pressed",String(!compare));$("show-compare").setAttribute("aria-pressed",String(compare));
    $("compare-strip").hidden=!compare;$("value-bar").hidden=compare;$("search").disabled=compare;
    if(load)this.load();
    this.onContext();
  }
  async load() {
    if(!this.dataset)return;
    const token=++this.token;
    const base="/sessions/"+this.session+"/datasets/"+this.dataset.id;
    const query=new URLSearchParams({offset:this.offset,limit:this.size});
    this.clearCell();
    try {
      let page;
      if(this.compare){
        query.set("before",$("compare-base").value);query.set("after",this.version);
        query.set("changes_only",String(Boolean($("compare-only")?.checked)));
        page=await request(base+"/compare?"+query);if(token!==this.token)return;
        const old=this.dataset.history.find(v=>v.id===$("compare-base").value);
        const selected=this.dataset.history.find(v=>v.id===this.version);
        if(!old || !selected)return;
        $("diff-count").textContent="Comparing v"+selected.number+" ("+selected.row_count+" rows) vs v"+old.number+" ("+old.row_count+" rows) · "+
          (page.affected ? page.affected+" affected "+(page.affected===1?"row":"rows") : "No differences");
        $("grid").replaceChildren(diffTable(page));
      }else{
        query.set("revision",this.version);query.set("search",$("search").value);query.set("descending",this.desc);
        if(this.sort!==null)query.set("sort",this.sort);
        page=await request(base+"/rows?"+query);if(token!==this.token)return;
        $("sheet-size").textContent=page.row_count.toLocaleString()+(page.row_count===1?" row":" rows")+" · "+page.columns.length+(page.columns.length===1?" column":" columns");
        $("grid").replaceChildren(this.table(page));
      }
      if(!page.rows.length)$("grid").append(el("p",this.compare?"No differences between these versions.":"No matching rows.","dialog-help"));
      $("range").textContent=page.total?(this.offset+1)+"–"+(this.offset+page.rows.length)+" of "+page.total.toLocaleString()+" rows":"0 rows";
      $("prev").disabled=this.offset===0;$("next").disabled=this.offset+page.rows.length>=page.total;
    }catch(error){if(token===this.token)this.onError(error.message)}
  }
  table(page) {
    const table=el("table"),head=table.createTHead().insertRow();
    head.append(el("th","#"));
    for(const col of page.columns){
      const cell=el("th"),active=this.sort===col.name;
      if(col.type==="number")cell.classList.add("num");
      cell.setAttribute("aria-sort",active?(this.desc?"descending":"ascending"):"none");
      const sort=el("button",col.name+(active?(this.desc?" ↓":" ↑"):""));sort.title="Sort by "+col.name;
      sort.onclick=()=>{this.desc=active && !this.desc;this.sort=col.name;this.offset=0;this.load()};
      cell.append(sort);head.append(cell);
    }
    const body=table.createTBody();
    for(const [r,record] of page.rows.entries()){
      const tr=body.insertRow(),number=el("th",record.index);number.scope="row";tr.append(number);
      record.cells.forEach((value,i)=>{
        const cell=tr.insertCell(),column=page.columns[i];
        cell.textContent=displayCell(column.name,value);cell.title=value===null?"Missing value":String(value);
        if(column.name==="ticket")cell.classList.add("mono");
        cell.tabIndex=r===0 && i===0?0:-1;if(column.type==="number")cell.className="num";
        const select=()=>{
          table.querySelector(".selected")?.classList.remove("selected");cell.classList.add("selected");
          this.cell={value,column:column.name,type:column.type,row:record.index};
          $("cell-ref").textContent=columnLabel(i)+record.index;$("cell-value").value=value??"";
          $("cell-value").disabled=this.version!==this.dataset.revision;$("review-cell").hidden=true;
        };
        cell.onfocus=select;cell.onclick=()=>{cell.focus();select()};
        cell.ondblclick=()=>{$("cell-value").focus();$("cell-value").select()};
        cell.onkeydown=e=>{
          if(e.key==="Enter" || e.key==="F2"){e.preventDefault();cell.ondblclick();return}
          const move={ArrowUp:[-1,0],ArrowDown:[1,0],ArrowLeft:[0,-1],ArrowRight:[0,1]}[e.key];
          if(move){e.preventDefault();const target=body.rows[r+move[0]]?.cells[i+move[1]+1];if(target?.tagName==="TD")target.focus()}
        };
      });
    }
    return table;
  }
}
