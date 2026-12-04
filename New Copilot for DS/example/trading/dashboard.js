const ROWS=DATA.rows.map(r=>Object.fromEntries(DATA.columns.map((c,i)=>[c,r[i]])));
          const BASE=ORIGINAL;
          const MODE=ART_MODE;
          const DVER=ART_VERSION;
          const PAL=["#1e293b","#2563eb","#0f766e","#d97706","#94a3b8"];
          let tf='ALL';
          const fmt=(v,d=0)=>{const s=v<0?'-':'',a=Math.abs(v),dd=a<100&&d===0?2:d;return s+'₹'+a.toLocaleString('en-IN',{minimumFractionDigits:dd,maximumFractionDigits:dd});};
          const med=a=>{if(!a.length)return 0;const s=[...a].sort((x,y)=>x-y),m=Math.floor(s.length/2);return s.length%2?s[m]:(s[m-1]+s[m])/2;};
          const grp=(r,k)=>{const m={};r.forEach(x=>{(m[x[k]]=m[x[k]]||[]).push(x.profit_inr)});return Object.entries(m).map(([key,v])=>({key,count:v.length,total:v.reduce((a,b)=>a+b,0),avg:v.reduce((a,b)=>a+b,0)/v.length,med:med(v),wins:v.filter(n=>n>0).length})).sort((a,b)=>b.total-a.total);};
          const pop=document.getElementById('pop');
          const showP=(e,h)=>{pop.innerHTML=h;pop.style.left=Math.min(window.innerWidth-190,e.clientX+12)+'px';pop.style.top=Math.max(10,e.clientY-42)+'px';pop.style.opacity='1';};
          const hideP=()=>{pop.style.opacity='0';};

          function render(){
            const r=tf==='ALL'?ROWS:ROWS.filter(x=>x.type===tf);
            const b=tf==='ALL'?BASE:BASE.filter(x=>x.type===tf);
            document.getElementById('src').textContent='01_01_2007-03_07_2025.csv · Dataset '+DVER+' · '+r.length+' trades'+(tf!=='ALL'?' ('+tf+')':'');
            const net=r.reduce((a,x)=>a+x.profit_inr,0), bnet=b.reduce((a,x)=>a+x.profit_inr,0);
            const wins=r.filter(x=>x.profit_inr>0).length, wr=r.length?wins/r.length*100:0, bwr=b.length?b.filter(x=>x.profit_inr>0).length/b.length*100:0;
            const md=med(r.map(x=>x.profit_inr)), bmd=med(b.map(x=>x.profit_inr));
            const k1=document.getElementById('k1'); k1.textContent=(net>0?'+':'')+fmt(net,2); k1.className='kval tabular '+(net>=0?'pos':'neg');
            document.getElementById('k2').textContent=wr.toFixed(1)+'%';
            document.getElementById('k3').textContent=fmt(md,2);
            document.getElementById('k4').textContent=String(r.length);
            if(DVER==='v2'){
              const dn=net-bnet,dw=wr-bwr,dm=md-bmd;
              document.getElementById('k1s').innerHTML='<span class="'+(dn>=0?'pos':'neg')+'">'+(dn>=0?'+':'')+fmt(dn,0)+'</span> vs v1';
              document.getElementById('k2s').innerHTML='<span class="'+(dw>=0?'pos':'neg')+'">'+(dw>=0?'+':'')+dw.toFixed(1)+' pts</span> vs v1';
              document.getElementById('k3s').innerHTML='<span class="'+(dm>=0?'pos':'neg')+'">'+(dm>=0?'+':'')+fmt(dm,2)+'</span> vs v1';
              document.getElementById('k4s').textContent=(b.length-r.length)+' tail SL rows removed';
            } else {
              document.getElementById('k1s').textContent='Avg '+fmt(r.length?net/r.length:0,2)+' / trade';
              document.getElementById('k2s').textContent=wins+' win · '+(r.length-wins)+' loss';
              document.getElementById('k3s').textContent='50th percentile P&L';
              document.getElementById('k4s').textContent='Pinned to Dataset v1';
            }

            const body=document.getElementById('body');
            if(MODE==='donut'){
              const syms=grp(r,'symbol').sort((a,b)=>b.count-a.count);
              const sl=[...syms.slice(0,4)];
              if(syms.length>4) sl.push({key:'Other ('+(syms.length-4)+')',count:syms.slice(4).reduce((a,x)=>a+x.count,0),total:syms.slice(4).reduce((a,x)=>a+x.total,0)});
              const tot=r.length||1, cx=116, cy=116, rad=86, sw=28, circ=2*Math.PI*rad; let off=0;
              let svg='<circle cx="'+cx+'" cy="'+cy+'" r="'+rad+'" fill="none" stroke="#eef2f6" stroke-width="'+sw+'"/>';
              sl.forEach((s,i)=>{const f=s.count/tot,len=Math.max(0,f*circ-2);svg+='<circle class="ds" data-i="'+i+'" cx="'+cx+'" cy="'+cy+'" r="'+rad+'" fill="none" stroke="'+PAL[i%5]+'" stroke-width="'+sw+'" stroke-dasharray="'+len.toFixed(2)+' '+circ.toFixed(2)+'" stroke-dashoffset="'+(-off).toFixed(2)+'" transform="rotate(-90 '+cx+' '+cy+')" style="cursor:pointer"/>';off+=f*circ;});
              svg+='<text x="'+cx+'" y="'+(cy-4)+'" text-anchor="middle" style="font-size:26px;font-weight:600;fill:#0f172a" class="tabular">'+r.length+'</text><text x="'+cx+'" y="'+(cy+16)+'" text-anchor="middle" style="font-size:11px;fill:#64748b">Total trades</text>';
              body.innerHTML='<div style="display:flex;flex-direction:column;align-items:center"><div class="phead" style="width:100%"><span class="ptitle">Trade Volume Share</span><span class="pnote">Top 4 + Other</span></div><svg id="dsvg" width="232" height="232" viewBox="0 0 232 232">'+svg+'</svg></div><div><div class="phead"><span class="ptitle">Ranked Symbol Share</span><span class="pnote">Share &amp; Net P&amp;L</span></div><table><thead><tr><th>Symbol</th><th>Trades</th><th>Share</th><th>Net P&amp;L</th></tr></thead><tbody>'+sl.map((s,i)=>'<tr><td><span class="sw" style="background:'+PAL[i%5]+'"></span>'+s.key+'</td><td class="tabular">'+s.count+'</td><td class="tabular"><span class="strk"><span class="sfil" style="width:'+(s.count/tot*100).toFixed(0)+'%;background:'+PAL[i%5]+'"></span></span>'+(s.count/tot*100).toFixed(1)+'%</td><td class="tabular '+(s.total>=0?'pos':'neg')+'">'+(s.total>=0?'+':'')+fmt(s.total,2)+'</td></tr>').join('')+'</tbody></table></div>';
              document.querySelectorAll('.ds').forEach(el=>{const s=sl[Number(el.dataset.i)];el.addEventListener('mousemove',ev=>showP(ev,'<div style="font-weight:600;margin-bottom:3px">'+s.key+'</div><div class="pr"><span>Trades</span><span class="pv">'+s.count+' ('+(s.count/tot*100).toFixed(1)+'%)</span></div><div class="pr"><span>Net P&amp;L</span><span class="pv">'+fmt(s.total,2)+'</span></div>'));el.addEventListener('mouseleave',hideP);});
              document.getElementById('take').innerHTML='<strong>Observation:</strong> <strong>'+sl[0].key+'</strong> accounts for <strong>'+(sl[0].count/tot*100).toFixed(1)+'%</strong> of all trades ('+sl[0].count+' of '+r.length+').';
            } else if(MODE==='reason'){
              const rs=grp(r,'close_reason');
              const W=520,H=260,pL=54,pR=44,pT=20,pB=32,pW=W-pL-pR,pH=H-pT-pB,zY=pT+pH/2;
              const mT=Math.max(...rs.map(x=>Math.abs(x.total)),500)*1.18, mA=Math.max(...rs.map(x=>Math.abs(x.avg)),50)*1.18;
              let svg='';
              [-1,-0.5,0,0.5,1].forEach(t=>{const y=zY-t*(pH/2);svg+='<line x1="'+pL+'" y1="'+y.toFixed(1)+'" x2="'+(W-pR)+'" y2="'+y.toFixed(1)+'" stroke="rgba(15,23,42,0.08)" stroke-dasharray="'+(t===0?'':'3 3')+'"/><text x="'+(pL-8)+'" y="'+(y+3.5).toFixed(1)+'" text-anchor="end" class="albl tabular">'+fmt(Math.round(t*mT),0)+'</text><text x="'+(W-pR+8)+'" y="'+(y+3.5).toFixed(1)+'" text-anchor="start" class="albl tabular">'+fmt(Math.round(t*mA),0)+'</text>';});
              const cW=pW/Math.max(rs.length,1);
              rs.forEach((x,i)=>{const cx=pL+i*cW+cW/2,bW=Math.min(32,cW*0.24),g=6,h1=Math.abs(x.total)/mT*(pH/2),h2=Math.abs(x.avg)/mA*(pH/2),y1=x.total>=0?zY-h1:zY,y2=x.avg>=0?zY-h2:zY;svg+='<rect class="col-hit" data-i="'+i+'" x="'+(pL+i*cW+8)+'" y="'+pT+'" width="'+(cW-16)+'" height="'+pH+'" rx="6"/><rect x="'+(cx-bW-g/2)+'" y="'+y1+'" width="'+bW+'" height="'+Math.max(3,h1)+'" rx="3.5" fill="'+PAL[0]+'" pointer-events="none"/><rect x="'+(cx+g/2)+'" y="'+y2+'" width="'+bW+'" height="'+Math.max(3,h2)+'" rx="3.5" fill="'+PAL[1]+'" pointer-events="none"/><text x="'+cx+'" y="'+(H-10)+'" text-anchor="middle" class="xlbl">'+x.key.toUpperCase()+'</text>';});
              body.innerHTML='<div><div class="phead"><span class="ptitle">Total vs Avg P&amp;L by Close Reason</span><div style="font-size:11px;color:#475569"><span class="sw" style="background:'+PAL[0]+'"></span>Total &nbsp;<span class="sw" style="background:'+PAL[1]+'"></span>Avg</div></div><svg class="vchart" viewBox="0 0 520 260" preserveAspectRatio="none">'+svg+'</svg></div><div><div class="phead"><span class="ptitle">Execution Exit Summary</span></div><table><thead><tr><th>Reason</th><th>Trades</th><th>Avg P&amp;L</th><th>Total P&amp;L</th></tr></thead><tbody>'+rs.map(x=>'<tr><td>'+x.key.toUpperCase()+'</td><td class="tabular">'+x.count+'</td><td class="tabular '+(x.avg>=0?'pos':'neg')+'">'+(x.avg>=0?'+':'')+fmt(x.avg,2)+'</td><td class="tabular '+(x.total>=0?'pos':'neg')+'">'+(x.total>=0?'+':'')+fmt(x.total,2)+'</td></tr>').join('')+'</tbody></table></div>';
              document.querySelectorAll('.col-hit').forEach(el=>{const x=rs[Number(el.dataset.i)];el.addEventListener('mousemove',ev=>showP(ev,'<div style="font-weight:600;margin-bottom:3px">'+x.key.toUpperCase()+'</div><div class="pr"><span>Total</span><span class="pv">'+fmt(x.total,2)+'</span></div><div class="pr"><span>Average</span><span class="pv">'+fmt(x.avg,2)+'</span></div><div class="pr"><span>Trades</span><span class="pv">'+x.count+'</span></div>'));el.addEventListener('mouseleave',hideP);});
              document.getElementById('take').innerHTML='<strong>Observation:</strong> Take-profit (<strong>TP</strong>) and manual (<strong>USER</strong>) exits generate strong positive averages, while <strong>SL</strong> exits drive the drawdown.';
            } else {
              const syms=grp(r,'symbol'), maxA=Math.max(...syms.map(s=>Math.abs(s.total)),1), worst=syms.length?syms[syms.length-1].key:'';
              const showPlus=MODE==='overview_plus';
              const buys=r.filter(x=>x.type==='buy'), sells=r.filter(x=>x.type==='sell');
              const bN=buys.reduce((a,x)=>a+x.profit_inr,0), sN=sells.reduce((a,x)=>a+x.profit_inr,0), tot=r.length||1;
              const splitHtml=showPlus?'<div class="phead"><span class="ptitle">Buy vs Sell Direction</span></div><div class="split"><div class="smeta tabular"><span><strong>Buy</strong> · '+buys.length+' ('+(buys.length/tot*100).toFixed(0)+'%)</span><span><strong>Sell</strong> · '+sells.length+' ('+(sells.length/tot*100).toFixed(0)+'%)</span></div><div class="sbar"><div style="width:'+(buys.length/tot*100).toFixed(1)+'%;background:'+PAL[1]+'"></div><div style="width:'+(sells.length/tot*100).toFixed(1)+'%;background:'+PAL[0]+'"></div></div><div class="smeta tabular"><span class="'+(bN>=0?'pos':'neg')+'">'+(bN>=0?'+':'')+fmt(bN,2)+'</span><span class="'+(sN>=0?'pos':'neg')+'">'+(sN>=0?'+':'')+fmt(sN,2)+'</span></div></div>':'';
              body.innerHTML='<div><div class="phead"><span class="ptitle">Net P&amp;L by Symbol (Diverging)</span><span class="pnote">Zero-centered · Hover for stats</span></div>'+syms.map((s,i)=>{const p=Math.max(2.5,Math.abs(s.total)/maxA*48),isP=s.total>=0,l=isP?50:50-p;return '<div class="div-row" data-i="'+i+'"><div class="div-lbl"><span>'+s.key+'</span>'+(showPlus&&s.key===worst&&s.total<0?'<span class="wtag">Worst</span>':'')+'</div><div class="track"><div class="zero"></div><div class="fill" style="left:'+l.toFixed(1)+'%;width:'+p.toFixed(1)+'%;background:'+(isP?'#0f766e':'#be123c')+'"></div></div><div class="tabular '+(isP?'pos':'neg')+'" style="text-align:right;font-size:12.5px">'+(isP?'+':'')+fmt(s.total,0)+'</div></div>';}).join('')+'</div><div>'+splitHtml+'<div class="phead"><span class="ptitle">Symbol Summary</span></div><table><thead><tr><th>Symbol</th><th>Trades</th><th>Median</th><th>Net P&amp;L</th></tr></thead><tbody>'+syms.map(s=>'<tr><td>'+s.key+'</td><td class="tabular">'+s.count+'</td><td class="tabular">'+fmt(s.med,2)+'</td><td class="tabular '+(s.total>=0?'pos':'neg')+'">'+(s.total>=0?'+':'')+fmt(s.total,2)+'</td></tr>').join('')+'</tbody></table></div>';
              document.querySelectorAll('.div-row').forEach(el=>{const s=syms[Number(el.dataset.i)];el.addEventListener('mousemove',ev=>showP(ev,'<div style="font-weight:600;margin-bottom:3px">'+s.key+'</div><div class="pr"><span>Net P&amp;L</span><span class="pv">'+fmt(s.total,2)+'</span></div><div class="pr"><span>Trades</span><span class="pv">'+s.count+' ('+(s.wins/s.count*100).toFixed(0)+'% win)</span></div><div class="pr"><span>Median</span><span class="pv">'+fmt(s.med,2)+'</span></div>'));el.addEventListener('mouseleave',hideP);});
              document.getElementById('take').innerHTML=syms.length?'<strong>Key finding:</strong> <strong>'+syms[0].key+'</strong> leads at <span class="pos">+'+fmt(syms[0].total,2)+'</span>, while <strong>'+syms[syms.length-1].key+'</strong> trails at <span class="neg">'+fmt(syms[syms.length-1].total,2)+'</span>.':'';
            }
          }
          document.querySelectorAll('.tf').forEach(b=>b.addEventListener('click',()=>{tf=b.dataset.t;document.querySelectorAll('.tf').forEach(x=>x.classList.toggle('active',x===b));render();}));
          render();