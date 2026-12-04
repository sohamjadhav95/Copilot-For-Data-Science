import {$,el,request,post} from "./api.js";

export function displayCell(column,value){
  if(value===null)return "—";
  if(typeof value==="number" && column==="profit_inr")return (value<0?"-":"")+"₹"+Math.abs(value).toFixed(2);
  if(typeof value==="number" && column==="lots")return value.toFixed(2);
  return String(value);
}

export function diffTable(result) {
  const table=el("table",undefined,"diff-table"), head=table.createTHead().insertRow();
  head.append(el("th","Row"),...result.columns.map(name=>el("th",name)));
  const body=table.createTBody();
  for(const record of result.rows) {
    const row=body.insertRow(), old=record.old_row, next=record.new_row;
    row.dataset.status=record.status;
    const label=record.status==="moved" ? old+" → "+next : (next ?? old);
    row.append(el("th",label));
    result.columns.forEach((name,i)=>{
      const cell=row.insertCell(), before=record.before[i], after=record.after[i];
      const had=old!==null && result.old_columns.includes(name), has=next!==null && result.new_columns.includes(name);
      if(typeof (after??before)==="number")cell.classList.add("num");
      if(had && has && before===after){cell.textContent=displayCell(name,after);return}
      if(had)cell.append(el("del",displayCell(name,before)));
      if(has)cell.append(el("ins",displayCell(name,after)));
      if(i===0 && old!==null && next===null)cell.append(el("span","removed","del-tag"));
    });
  }
  return table;
}

export async function reviewProposal(path, pid, showDialog, onChange) {
  const base=path+"/proposals/"+pid;
  const render=async(offset=0)=>{
    const detail=await request(base+"?offset="+offset), box=el("div");
    const meta=el("div",undefined,"review-meta");
    meta.append(el("span",detail.name+" · Based on v"+detail.base_number),
      el("span",detail.affected.toLocaleString()+" affected "+(detail.affected===1?"row":"rows")));
    const scroll=el("div",undefined,"review-scroll");
    scroll.append(diffTable(detail));
    const actions=el("div",undefined,"dialog-actions"), paging=el("div",undefined,"review-page");
    const error=el("p",undefined,"review-note");error.hidden=true;
    const fail=e=>{error.hidden=false;error.textContent=e.message};
    const first=el("button","‹","button"), last=el("button","›","button");
    first.setAttribute("aria-label","Previous changes");last.setAttribute("aria-label","Next changes");
    first.disabled=offset===0;last.disabled=offset+detail.rows.length>=detail.total;
    first.onclick=()=>render(Math.max(0,offset-30)).catch(fail);last.onclick=()=>render(offset+30).catch(fail);
    paging.append(first,el("span",detail.total?(offset+1)+"–"+(offset+detail.rows.length)+" of "+detail.total:"0 rows"),last);actions.append(paging);
    if(detail.state==="pending"){
      const discard=el("button","Discard","button"),apply=el("button","Apply changes","primary");
      const decide=async(action)=>{
        discard.disabled=true;apply.disabled=true;
        try{await post(base+"/"+action,{});$("dialog").close();await onChange(detail.dataset_id,action)}
        catch(e){fail(e);discard.disabled=false;apply.disabled=detail.stale}
      };
      discard.onclick=()=>decide("discard");apply.onclick=()=>decide("apply");apply.disabled=detail.stale;
      actions.append(discard,apply);
      if(detail.stale){error.hidden=false;error.textContent="The sheet changed since this preview. Start a new edit from the current version."}
    }
    box.append(meta,scroll,error,actions);showDialog(detail.title,box,true);
  };
  await render();
}
