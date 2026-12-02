/* 胶片冲印「现代数字暗房」界面脚本（Protocol v1.1 + 1440P 按需冲印 + 4 段式控制舱）。
   在照片工具一体窗口里运行时（地址带 shell=1）：页头换成 照片筛选｜胶片冲印｜照片编辑 切换，
   支持接收 {pc:"open", path}、{pc:"open_batch"|"open-batch", paths/items/file}、{pc:"theme", theme}、{pc:"lang", lang}。 */
const Q=new URLSearchParams(location.search);const TOKEN=Q.get("t")||"";const $=id=>document.getElementById(id);
const IN_SHELL=Q.get("shell")=="1"&&window.parent!==window;
const api=(p,b)=>fetch(p,{method:b?"POST":"GET",headers:{"X-Token":TOKEN,"Content-Type":"application/json"},body:b?JSON.stringify(b):undefined})
 .then(async r=>{const j=await r.json().catch(()=>({}));if(!r.ok)throw new Error(j.error||r.statusText);return j});
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
let S={},D={},R={},CAT=null,PATH="",POS=new Set(),seq=0,openSeq=0,timer=null,fastT=null,fullT=null,jobTimer=null;
let DEV_DONE=false,DEV_DIRTY=false,DEVELOPING=false,LAST_BUSY=false,NOTIFIED_JOBS=new Set();
const CLIENT=Math.random().toString(36).slice(2,10);
const NUM=["exposure_ev","couplers","grain_size","grain_chroma","halation_amount","print_exposure","cct_shift","tint_shift","y_shift","m_shift","preflash","diff_strength","diff_warmth","raw_chroma_nr"];
const BOOL=["auto_exposure","grain","halation","sharpen","lens_correction","fast_lut"];
const SEL=["tier","film","paper","ae_method","format","wb","raw_decode","grain_model","diffusion","diff_family"];let TIERS=[],DECL={};

const tr=s=>(window.L?window.L(s):s);
function pill(t,c){const p=$("pill");if(!p)return;p.textContent=tr(t);p.className="pill "+(c||"")}

// ───── 主题、4 段式页签、暗房专注与胶卷色标卡片 ─────
function applyTheme(theme){
 const t=theme=="light"?"light":"dark";
 document.documentElement.setAttribute("data-theme",t);
 const b=$("themeBtn");if(b)b.textContent=tr(t=="dark"?"浅色":"暗房");
 try{if(!IN_SHELL)localStorage.setItem("pcf-theme",t)}catch(e){}
 if(PATH)syncViewer()}
function initTheme(){
 const qTheme=Q.get("theme");
 if(qTheme=="light"||qTheme=="dark"){applyTheme(qTheme);return}
 try{const saved=localStorage.getItem("pcf-theme");if(saved=="light"||saved=="dark"){applyTheme(saved);return}}catch(e){}
 applyTheme("dark")}

let CUR_TAB="stock";
function switchTab(tab){
 if(!tab)return;CUR_TAB=tab;
 document.querySelectorAll("#panelTabs button").forEach(b=>b.classList.toggle("on",b.dataset.tab==tab));
 document.querySelectorAll(".tab-pane").forEach(p=>p.classList.toggle("hidden",p.dataset.pane!=tab));
 try{localStorage.setItem("pcf-tab",tab)}catch(e){}}

function toggleFocus(force){
 const on=typeof force=="boolean"?force:!document.body.classList.contains("darkroom-focus");
 document.body.classList.toggle("darkroom-focus",on);
 const b=$("focusBtn");if(b)b.classList.toggle("active",on)}

const STOCK_SWATCHES=[
 {id:"kodak_portra_400",name:"Portra 400",sub:"ISO 400 · 专业负片",dot:"#d99b52"},
 {id:"kodak_portra_160",name:"Portra 160",sub:"ISO 160 · 柔和肤色",dot:"#e2b578"},
 {id:"kodak_gold_200",name:"Gold 200",sub:"ISO 200 · 暖黄日光",dot:"#e5b73b"},
 {id:"kodak_ektar_100",name:"Ektar 100",sub:"ISO 100 · 高饱和细腻",dot:"#d85b4a"},
 {id:"fujifilm_pro_400h",name:"Pro 400H",sub:"ISO 400 · 清透青绿",dot:"#4cb58a"},
 {id:"fujifilm_c200",name:"Fuji C200",sub:"ISO 200 · 日系清爽",dot:"#52a866"},
 {id:"kodak_vision3_500t",name:"Vision3 500T",sub:"500T · 电影灯光片",dot:"#5689d9"},
 {id:"fujifilm_velvia_100",name:"Velvia 100",sub:"ISO 100 · 风光反转片",dot:"#c65ea6"},
];
function buildStockCards(){
 const box=$("filmCards");if(!box||!CAT)return;
 const avail=new Set(CAT.films.flatMap(g=>g.items.map(it=>it.id)));
 const list=STOCK_SWATCHES.filter(x=>avail.has(x.id));
 box.innerHTML=list.map(x=>`<button type="button" class="stock-card" data-film="${esc(x.id)}">
  <span class="stock-dot" style="background:${x.dot}"></span>
  <span style="min-width:0"><b>${esc(x.name)}</b><small>${esc(x.sub)}</small></span></button>`).join("");
 box.querySelectorAll(".stock-card").forEach(b=>b.onclick=()=>{
  S.film=b.dataset.film;$("film").value=S.film;schedule(false)})}
function syncStockCards(){
 document.querySelectorAll("#filmCards .stock-card").forEach(b=>b.classList.toggle("on",b.dataset.film==S.film))}
function buildTierPills(){
 const box=$("tierPills");if(!box)return;
 box.innerHTML=TIERS.map(t=>`<button type="button" data-tier="${esc(t.id)}" title="${esc(tr(t.note))}">${esc(tr(t.label))}</button>`).join("");
 box.querySelectorAll("button").forEach(b=>b.onclick=()=>{
  S.tier=b.dataset.tier;$("tier").value=S.tier;if(S.tier=="sport")snapAll();fill();fillPresets();schedule(false)})}
function syncTierPills(){
 document.querySelectorAll("#tierPills button").forEach(b=>b.classList.toggle("on",b.dataset.tier==S.tier))}

// ───── 预设、体育纪实档的分档滑块 ─────
let PRESETS=[],SPORT={},STEPV={},STEPN={},CUR_PRESET="",CUR_BASE=null;
function stepped(k){return S.tier=="sport"&&!!STEPV[k]}
function snapVal(k,v){return STEPV[k].reduce((a,b)=>Math.abs(b-v)<Math.abs(a-v)?b:a)}
function initSteps(steps){SPORT=steps||{};STEPV={};STEPN={};
 Object.values(SPORT).forEach(st=>st.values.forEach((v,i)=>Object.entries(v).forEach(([k,x])=>{if(typeof x!="number")return;
  (STEPV[k]=STEPV[k]||[]).includes(x)||STEPV[k].push(x);(STEPN[k]=STEPN[k]||{})[x]=st.names[i]})));
 Object.values(STEPV).forEach(a=>a.sort((x,y)=>x-y))}
function snapAll(){Object.keys(STEPV).forEach(k=>{if(typeof S[k]=="number")S[k]=snapVal(k,S[k])})}
function syncStepped(){document.querySelectorAll(".sl").forEach(el=>{const k=el.dataset.k,on=stepped(k),inp=el.querySelector("input");
 el.classList.toggle("stepped",on);
 if(on){let dl=document.getElementById("dl-"+k);if(!dl){dl=document.createElement("datalist");dl.id="dl-"+k;dl.innerHTML=STEPV[k].map(v=>`<option value="${v}">`).join("");document.body.appendChild(dl)}
  inp.setAttribute("list",dl.id);inp.step="any"}else{inp.removeAttribute("list");inp.step=el.dataset.step}})}
function presetById(id){return PRESETS.find(p=>p.id==id)}
function presetApply(p){const keep={};CMP_SKIP.forEach(k=>{if(S[k]!==undefined)keep[k]=S[k]});
 let s={...D,...keep,...(p.settings||{})};if(p.tier)s.tier=p.tier;
 Object.values(p.steps||{}).forEach(st=>Object.assign(s,st.values[st.default||0]));return s}
function fillPresets(){const sel=$("preset");if(!sel)return;const t=TIERS.find(x=>x.id==S.tier),tl=t?t.label:"";
 const mine=PRESETS.filter(p=>!p.builtin),fit=PRESETS.filter(p=>p.builtin&&p.tier==S.tier),other=PRESETS.filter(p=>p.builtin&&p.tier!=S.tier);
 const grp=(list,title)=>{if(!list.length)return"";const by={};list.forEach(p=>(by[p.group||""]=by[p.group||""]||[]).push(p));
  return Object.entries(by).map(([g,ps])=>`<optgroup label="${esc(title+(g?" · "+g:""))}">${ps.map(p=>`<option value="${esc(p.id)}">${esc(p.name)}</option>`).join("")}</optgroup>`).join("")};
 sel.innerHTML=`<option value="">（不用预设，自由调整）</option>`+grp(fit,"适合「"+tl+"」")+grp(mine,"我的预设")+grp(other,"其他档位");
 sel.value=presetById(CUR_PRESET)?CUR_PRESET:"";syncPresetNote()}
const CMP_SKIP=new Set(["fast_lut","tier","raw_decode","wb","lens_correction","raw_chroma_nr","grain_model","auto_exposure","ae_method"]);
function presetModified(){if(!CUR_BASE)return false;return Object.keys(CUR_BASE).some(k=>!CMP_SKIP.has(k)&&CUR_BASE[k]!==S[k])}
function syncPresetNote(){const p=presetById(CUR_PRESET),n=$("presetNote");if(!n)return;
 $("presetDel").disabled=!p||p.builtin;$("presetExport").disabled=!p;
 if(!p){n.textContent=S.tier=="sport"?"体育纪实档：滑块按档位调整（带刻度）。":"";return}
 const mod=presetModified(),f=CAT?CAT.films.flatMap(g=>g.items).find(x=>x.id==(p.settings||{}).film):null;
 n.textContent=(mod?"已修改（可「另存为」）· ":"")+(f?f.name:"")+(p.tier=="sport"&&S.tier=="sport"?" · 滑块按档位调整":"")+(p.note?" · "+p.note:"")}
async function loadPresets(sel){try{const r=await api("/api/presets",{all_tiers:true});PRESETS=r.presets||[];initSteps(r.sport_steps);if(sel)CUR_PRESET=sel;fillPresets();syncStepped()}catch(e){}}
function bindPresets(){
 $("preset").onchange=()=>{const id=$("preset").value;CUR_PRESET=id;const p=presetById(id);
  if(p){S=presetApply(p);if(S.tier=="sport")snapAll();CUR_BASE={...S};fill();fillPresets();schedule(false)}else{CUR_BASE=null;syncPresetNote()}};
 $("presetSave").onclick=async()=>{const p=presetById(CUR_PRESET);const name=prompt("预设名称",p&&!p.builtin?p.name:(p?p.name+"（我的）":"我的预设"));if(!name)return;
  try{const r=await api("/api/presets/save",{name,settings:S,tier:S.tier,parent:CUR_PRESET||"",id:p&&!p.builtin&&name==p.name?p.id:"",all_tiers:true});
   PRESETS=r.presets;CUR_PRESET=r.saved.id;CUR_BASE={...S};fillPresets()}catch(e){alert(e.message)}};
 $("presetDel").onclick=async()=>{const p=presetById(CUR_PRESET);if(!p||p.builtin||!confirm(`删除预设「${p.name}」？`))return;
  try{const r=await api("/api/presets/delete",{id:p.id,all_tiers:true});PRESETS=r.presets;CUR_PRESET="";CUR_BASE=null;fillPresets()}catch(e){alert(e.message)}};
 $("presetExport").onclick=async()=>{if(!CUR_PRESET)return;try{const r=await api("/api/presets/export",{id:CUR_PRESET,start:$("folder").value});if(r.path)alert("已导出："+r.path)}catch(e){alert(e.message)}};
 $("presetImport").onclick=()=>$("presetFile").click();
 $("presetFile").onchange=async()=>{const f=$("presetFile").files[0];if(!f)return;
  try{const r=await api("/api/presets/import",{text:await f.text(),all_tiers:true});PRESETS=r.presets;CUR_PRESET=r.saved.id;const p=presetById(CUR_PRESET);
   S=presetApply(p);CUR_BASE={...S};fill();fillPresets();schedule(false)}catch(e){alert(e.message)}finally{$("presetFile").value=""}}}

// 分档时显示档位名（「暖 2」「标准」），不再接单位
function fmtU(el,k,v){const f=fmt(k,v);return stepped(k)&&STEPN[k]&&STEPN[k][v]!==undefined?f:f+(el.dataset.unit||"")}
function fmt(k,v){if(stepped(k)&&STEPN[k]&&STEPN[k][v]!==undefined)return STEPN[k][v];if(k=="grain_chroma"||k=="raw_chroma_nr")return Math.round(v*100)+"%";if(k=="exposure_ev")return (v>0?"+":"")+v.toFixed(1);if(k=="y_shift"||k=="m_shift"||k=="cct_shift"||k=="tint_shift")return (v>0?"+":"")+v.toFixed(0);
 if(k=="preflash")return v.toFixed(3);if(k=="diff_warmth")return (v>0?"+":"")+v.toFixed(2);return v.toFixed(2)}
function buildSliders(){document.querySelectorAll(".sl").forEach(el=>{const k=el.dataset.k,[lo,hi]=R[k]||[0,1];
 el.innerHTML=`<div class="h"><span>${el.dataset.label}</span><b title="双击恢复默认">${fmt(k,D[k])}${el.dataset.unit||""}</b></div><input type="range" min="${lo}" max="${hi}" step="${el.dataset.step}" value="${D[k]}">`;
 const inp=el.querySelector("input"),lab=el.querySelector("b");
 inp.oninput=()=>{let v=parseFloat(inp.value);if(stepped(k)){v=snapVal(k,v);inp.value=v}S[k]=v;lab.textContent=fmtU(el,k,S[k]);schedule(true)};
 inp.onchange=()=>schedule(false);
 lab.ondblclick=()=>{S[k]=D[k];fill();schedule(false)}})}
function options(sel,groups){sel.innerHTML=groups.map(g=>`<optgroup label="${esc(g.group)}">${g.items.map(it=>`<option value="${it.id}">${esc(it.name)}</option>`).join("")}</optgroup>`).join("")}
function note(id,groups,v){const it=groups.flatMap(g=>g.items).find(x=>x.id==v);$(id).textContent=it?it.note:""}
function fill(){SEL.forEach(k=>$(k).value=S[k]);BOOL.forEach(k=>$(k).checked=!!S[k]);
 document.querySelectorAll(".sl").forEach(el=>{const k=el.dataset.k;el.querySelector("input").value=S[k];el.querySelector("b").textContent=fmtU(el,k,S[k])});
 syncState()}
function syncState(){const t=TIERS.find(x=>x.id==S.tier);$("tierNote").textContent=t?t.note:"";syncTierPills();syncStockCards();
 const eff=S.raw_decode=="auto"&&t?t.decode:S.raw_decode;
 $("decodeNote").textContent=(S.raw_decode=="auto"&&t?`本档位用：${DECL[eff]||eff}。`:"")+({fast:"只影响富士 X-Trans，拜耳传感器不变。",apple:"色彩和 LibRaw 略有不同（亮度已对齐）；按相机的有效区域输出，边缘比 LibRaw 少几十像素。只在相机白平衡时生效，支持与镜头校正同用。",fine:""}[eff]||"")+" 预览始终用半尺寸快速解码。";
 $("grainNote").textContent=S.tier=="darkroom"?"暗房档导出用原版 float64 颗粒，同样支持纯银盐彩噪控制（设为 100% 即原版独立彩粒）。":(S.grain_model=="classic"?"拒绝抽样（numpy 的算法）：颗粒结构基本稳定，但拖动曝光时约 2% 的像素粒子数不单调，会有细微闪动。":"晶体位置固定、曝光决定显影多少：粒子数随曝光严格单调，拖动滑块时颗粒结构稳定；0% 颗粒彩噪仅保留纯银盐亮度质感。");
 document.querySelector('#grain_model').closest('.field').classList.toggle("off",!S.grain);
 const pos=POS.has(S.film);$("paper").disabled=pos;$("enlargerBox").style.opacity=pos?.45:1;
 $("paperNote").textContent=pos?"反转片直接扫描胶片本身，不经过相纸":"";if(!pos)note("paperNote",CAT.papers,S.paper);note("filmNote",CAT.films,S.film);
 document.querySelector('.sl[data-k="grain_size"]').classList.toggle("off",!S.grain);
 document.querySelector('.sl[data-k="grain_chroma"]').classList.toggle("off",!S.grain);
 document.querySelector('.sl[data-k="halation_amount"]').classList.toggle("off",!S.halation);
 document.querySelectorAll(".sl.rawf").forEach(e=>e.style.display=S.tier=="sport"?"none":"");
 document.querySelector('.sl[data-k="exposure_ev"] .h span').textContent=S.auto_exposure?"曝光补偿（在自动曝光基础上）":"曝光（档）";
 $("ae_method").disabled=!S.auto_exposure;syncStepped();syncPresetNote();
 const dOn=S.diffusion!="off";$("diff_family").disabled=!dOn;
 document.querySelectorAll('.sl[data-k="diff_strength"],.sl[data-k="diff_warmth"]').forEach(e=>e.classList.toggle("off",!dOn));
 $("diffNote").textContent=!dOn?"":(S.diffusion=="enlarger"&&pos?"反转片没有放大机：按镜头前处理。":
  (S.diffusion=="camera"?"拍摄时加在镜头前：光晕先进入负片，再经过冲洗和颗粒。":"印放时加在放大机镜头下：只影响相纸，负片不变（改它不用重算负片）。"))}

// ───── 列表（普通文件夹 / Protocol v1.1 精选卷轴）与留样对照 ─────
let AB_REF=null,LIVE_URL="",LIVE_LABEL="",CLIP_SET=null;
let FOLDER_ITEMS=[],BATCH_ITEMS=[],BATCH_TITLE="",LIST_MODE="folder",CARD_SAFE=false;
function activeItems(){return LIST_MODE=="batch"&&BATCH_ITEMS.length?BATCH_ITEMS:FOLDER_ITEMS}

function clearAB(){if(AB_REF&&AB_REF.url&&AB_REF.url!==LIVE_URL)URL.revokeObjectURL(AB_REF.url);AB_REF=null;
 const b=$("abBtn");if(b){b.textContent="留样对照";b.classList.remove("active");b.disabled=!PATH||!LIVE_URL}$("abBadge").classList.add("hidden")}
function lockAB(){if(!PATH||!LIVE_URL)return;if(AB_REF&&AB_REF.url&&AB_REF.url!==LIVE_URL)URL.revokeObjectURL(AB_REF.url);
 AB_REF={url:LIVE_URL,label:LIVE_LABEL||"留样 A",path:PATH};
 const b=$("abBtn");b.textContent="按住看留样 A（\\）";b.classList.add("active")}
function showAB(on){if(!AB_REF||!LIVE_URL)return;const img=$("pv"),bg=$("abBadge");
 if(on){img.src=AB_REF.url;bg.textContent="留样 A · "+AB_REF.label;bg.classList.remove("hidden")}
 else{img.src=LIVE_URL;bg.classList.add("hidden")}}

function syncNav(){
 const items=activeItems(),idx=items.findIndex(x=>x.path==PATH);
 $("idxInfo").textContent=items.length?`${idx>=0?idx+1:0} / ${items.length}`:"0 / 0";
 $("prevBtn").disabled=!(idx>0);
 $("nextBtn").disabled=!(idx>=0&&idx+1<items.length)}
function stepPhoto(delta){
 const items=activeItems();if(!items.length)return;
 const idx=items.findIndex(x=>x.path==PATH);
 const nxt=idx<0?0:Math.max(0,Math.min(items.length-1,idx+delta));
 if(items[nxt]&&items[nxt].path!==PATH)openPhoto(items[nxt].path)}

function syncReelBar(){
 const hasBatch=BATCH_ITEMS.length>0;
 $("reelBar").classList.toggle("hidden",!hasBatch&&!CARD_SAFE);
 $("reelBatchBtn").classList.toggle("hidden",!hasBatch);
 $("reelFolderBtn").classList.toggle("hidden",!hasBatch);
 $("reelBatchBtn").textContent=`精选卷轴 (${BATCH_ITEMS.length})`;
 $("reelBatchBtn").classList.toggle("on",LIST_MODE=="batch");
 $("reelFolderBtn").classList.toggle("on",LIST_MODE!="batch");
 $("cardBadge").classList.toggle("hidden",!CARD_SAFE)}

function renderList(){
 const items=activeItems();
 syncReelBar();syncBatchBtn();syncNav();
 $("list").innerHTML=items.length?items.map(it=>{
  const badge=it.score!=null?`<em class="score-tag">★${esc(it.score)}</em>`:(it.label?`<em class="score-tag">${esc(it.label)}</em>`:"");
  return `<div class="item" data-path="${esc(it.path)}" title="${esc(it.name+(it.pair&&it.pair.length?" + "+it.pair.join(" + "):""))}">
   <img loading="lazy" onerror="this.style.visibility='hidden'" src="/api/thumb?t=${encodeURIComponent(TOKEN)}&path=${encodeURIComponent(it.path)}" alt="">${badge}${it.edited?"<i title='有胶片冲印设置'></i>":""}<span>${esc(it.name)}</span></div>`}).join("")
  :`<p class="hint pad">这个列表里没有可用的照片。</p>`;
 document.querySelectorAll(".item").forEach(x=>{x.onclick=()=>openPhoto(x.dataset.path);x.classList.toggle("on",x.dataset.path==PATH)})}

function syncBatchBtn(){const b=$("exportBatch");if(!b)return;
 const n=activeItems().filter(x=>x.edited).length;
 b.disabled=n===0;b.textContent=n?`批量导出已调照片（${n} 张）`:"批量导出已调照片"}
function markEdited(path){
 [FOLDER_ITEMS,BATCH_ITEMS].forEach(arr=>{const it=arr.find(x=>x.path==path);if(it)it.edited=true});
 document.querySelectorAll(".item").forEach(el=>{if(el.dataset.path==path&&!el.querySelector("i")){const i=document.createElement("i");i.title="有胶片冲印设置";el.appendChild(i)}});
 syncBatchBtn()}

async function openContactSheet(){if(!PATH)return;const box=$("contactBox"),grid=$("contactGrid"),info=$("contactInfo"),sc=$("contactScope").value;
 box.classList.remove("hidden");grid.innerHTML="";info.textContent="正在冲洗接触印相小样…";pill("接触印相","run");
 try{const r=await api("/api/contact_sheet",{path:PATH,settings:S,scope:sc,side:360});
  const items=r.items||[];
  if(!items.length){grid.innerHTML=`<p class="hint pad">${sc=="mine"?"还没有保存过「我的预设」。":"没有可用的小样。"}</p>`;info.textContent="0 张小样";pill(DEV_DONE?"就绪":"待冲印");return}
  info.textContent=`共 ${items.length} 张小样 · 总耗时 ${(r.total_ms/1000).toFixed(2)} 秒 · 点选任一张即套用并冲印`;
  grid.innerHTML=items.map((it,idx)=>`<div class="contact-card" data-idx="${idx}">
   <img src="${it.image}" alt="${esc(it.name)}">
   <div class="meta"><b>${esc(it.name)}${it.group?` <span class="mut">· ${esc(it.group)}</span>`:""}</b>
    <span class="sub">${esc(it.label)}${it.ms?` · ${it.ms} ms`:""}</span>
    ${it.note?`<span class="sub">${esc(it.note)}</span>`:""}</div></div>`).join("");
  grid.querySelectorAll(".contact-card").forEach(card=>{card.onclick=()=>{const it=items[+card.dataset.idx];if(!it)return;
   S={...S,...it.settings};if(presetById(it.id)){CUR_PRESET=it.id;CUR_BASE={...S}}else{CUR_PRESET="";CUR_BASE=null}
   fill();fillPresets();box.classList.add("hidden");developNow()}});
  pill(DEV_DONE?"就绪":"待冲印")}catch(e){pill("出错","err");info.textContent=e.message}}
function closeContactSheet(){$("contactBox").classList.add("hidden")}

// ───── 1440P 按需冲印控制 ─────
function syncDevUI(){
 const b=$("developBtn"),h=$("devHint"),m=$("stageMode");if(!b||!h||!m)return;
 if(!PATH){b.disabled=true;b.textContent=tr("冲印（1440P 渲染）");b.classList.remove("done");h.textContent=tr("点选照片先看快览，点「冲印」再渲染");m.classList.add("hidden");return}
 if(DEVELOPING){b.disabled=true;b.textContent=tr("冲印渲染中…");b.classList.remove("done");h.textContent=tr("正在生成 1440P 缩略渲染预览…");m.classList.add("hidden");return}
 if(!DEV_DONE){b.disabled=false;b.textContent=tr("冲印（1440P 渲染）");b.classList.remove("done");h.textContent=tr("当前为原片快览 · 点「冲印」或按回车渲染");
  m.textContent=tr("原片快览（未冲印） · 选好胶片与参数后点右上「冲印」渲染");m.classList.remove("hidden");return}
 if(DEV_DIRTY){b.disabled=false;b.textContent=tr("重新冲印（1440P）");b.classList.remove("done");h.textContent=tr("参数已更改 · 点「重新冲印」或按回车更新");
  m.textContent=tr("参数已修改 · 点右上「重新冲印」（或按回车）更新画面");m.classList.remove("hidden");return}
 b.disabled=false;b.textContent=tr("已冲印 ✓（点此重算）");b.classList.add("done");h.textContent=tr("当前显示 1440P 胶片缩略渲染预览");m.classList.add("hidden")}

function schedule(fast=false){syncState();syncViewer();if(!PATH)return;
 if(!DEV_DONE){syncDevUI();return}
 if(!$("autoDev")||!$("autoDev").checked){DEV_DIRTY=true;pill("待重冲");syncDevUI();return}
 if(fast){clearTimeout(fastT);clearTimeout(fullT);fastT=setTimeout(()=>render(true),22);fullT=setTimeout(()=>render(false),240)}
 else{clearTimeout(fastT);clearTimeout(fullT);clearTimeout(timer);timer=setTimeout(()=>render(false),25)}}
function developNow(){if(!PATH||DEVELOPING)return;clearTimeout(timer);clearTimeout(fastT);clearTimeout(fullT);render(false)}

async function render(fast=false){if(!PATH)return;const my=++seq;
 if(!fast){DEVELOPING=true;syncDevUI()}
 $("busy").classList.remove("hidden");$("busy").textContent=fast?"实时预览…":"1440P 冲印中…";pill("冲印中","run");
 const items=activeItems(),idx=items.findIndex(x=>x.path==PATH);
 const next_path=(!fast&&idx>=0&&idx+1<items.length)?items[idx+1].path:"";
 try{const r=await fetch("/api/preview",{method:"POST",headers:{"X-Token":TOKEN,"Content-Type":"application/json"},body:JSON.stringify({path:PATH,settings:S,grain:$("pgrain").checked,fast:!!fast,seq:my,client:CLIENT,next_path})});
  if(r.status===204)return;
  if(!r.ok){const j=await r.json().catch(()=>({}));throw new Error(j.error||r.statusText)}
  const blob=await r.blob();if(my!=seq)return;
  const url=URL.createObjectURL(blob),img=$("pv");const old=LIVE_URL;LIVE_URL=url;img.src=url;img.classList.remove("hidden","stale");$("empty").classList.add("hidden");$("abBadge").classList.add("hidden");
  if(old&&old.startsWith("blob:")&&(!AB_REF||AB_REF.url!==old))setTimeout(()=>URL.revokeObjectURL(old),2000);
  const lms=+r.headers.get("X-Load-Ms"),ms=+r.headers.get("X-Render-Ms"),pf=r.headers.get("X-Preview-From")||"half",lb=decodeURIComponent(r.headers.get("X-Label")||"");
  LIVE_LABEL=lb;DEV_DONE=true;if(!fast)DEV_DIRTY=false;DEVELOPING=false;
  $("abBtn").disabled=false;syncDevUI();
  $("ms").textContent=(fast?`实时 ${ms} ms`:`1440P 冲印 · `+(lms?`读图 ${lms} ms · `:"")+(ms?`渲染 ${ms} ms`:"缓存命中"))+(lb?" · "+lb:"")+(pf!="half"?" · 来自完整解码":"");
  pill("就绪")}catch(e){if(my==seq){DEVELOPING=false;syncDevUI();pill("出错","err");$("ms").textContent=e.message}}
 finally{if(my==seq){DEVELOPING=false;syncDevUI();$("busy").classList.add("hidden")}}}

async function openPhoto(path){const myOpen=++openSeq;++seq;clearTimeout(timer);clearTimeout(fastT);clearTimeout(fullT);
 try{const oldLive=LIVE_URL;LIVE_URL="";LIVE_LABEL="";if(oldLive&&oldLive.startsWith("blob:")&&(!AB_REF||AB_REF.url!==oldLive))setTimeout(()=>URL.revokeObjectURL(oldLive),1500);
  if(PATH!==path)clearAB();closeContactSheet();PATH=path;DEV_DONE=false;DEV_DIRTY=false;DEVELOPING=false;
  let thumbSrc="";document.querySelectorAll(".item").forEach(x=>{const on=x.dataset.path==path;x.classList.toggle("on",on);
   if(on){const im=x.querySelector("img");if(im&&im.complete&&im.naturalWidth)thumbSrc=im.src}});
  const baseName=path.split(/[\\/]/).pop()||path;$("title").textContent=baseName;$("title").classList.remove("mut");
  const pv=$("pv");
  if(thumbSrc){pv.src=thumbSrc;pv.classList.remove("hidden","stale");$("empty").classList.add("hidden")}
  const hiThumb=`/api/thumb?t=${encodeURIComponent(TOKEN)}&path=${encodeURIComponent(path)}&side=2560`;
  const preImg=new Image();preImg.onload=()=>{if(myOpen===openSeq&&!DEV_DONE){pv.src=hiThumb;pv.classList.remove("hidden","stale");$("empty").classList.add("hidden")}};preImg.src=hiThumb;
  $("busy").classList.add("hidden");pill("待冲印");syncDevUI();syncNav();
  const r=await api("/api/open",{path,settings:S,defer:true});
  if(myOpen!==openSeq)return;
  PATH=r.path;S=r.settings;fill();
  if(r.card_safe!==undefined){CARD_SAFE=!!r.card_safe;syncReelBar()}
  if(r.export_dir)$("exportNote").textContent=r.card_safe?`相机存储卡只读保护：成品将安全导出到本机 ${r.export_dir}，绝不写入存储卡。`:`导出到照片旁边的 photo-cull-film-export 文件夹，带颗粒和全部效果，在后台逐张处理。`;
  $("title").textContent=r.name;$("title").classList.remove("mut");
  $("info").textContent=`${r.size[0]}×${r.size[1]}`+(r.kind=="raw"?" · RAW":r.kind=="linear"?" · 线性中间图":" · 显示用图片")+(r.card_safe?" · 存储卡只读":"")+(r.saved?" · 已载入上次设置":"")+(r.note?" · "+r.note:"");
  $("export").disabled=false;$("viewer").disabled=false;$("contactBtn").disabled=false;$("abBtn").disabled=true;$("copySet").disabled=false;$("pasteSet").disabled=!CLIP_SET;
  if($("lockAeBtn"))$("lockAeBtn").disabled=false;
  document.querySelectorAll(".item").forEach(x=>x.classList.toggle("on",x.dataset.path==PATH));
  $("ms").textContent="原片快览（1440P 级别） · 点右上「冲印」开始渲染胶片效果";
  syncDevUI();syncNav();syncViewer();if(IN_SHELL)window.parent.postMessage({pc:"film-path",path:PATH},"*")}
 catch(e){if(myOpen===openSeq){pill("出错","err");$("busy").classList.add("hidden");syncDevUI();alert(e.message)}}}

let _vsyncT=null;
function pushViewerSync(immediate){if(!PATH)return;
 const payload={path:PATH,settings:S,theme:document.documentElement.getAttribute("data-theme")||"dark"};
 try{localStorage.setItem("pcf-viewer",JSON.stringify({...payload,ts:Date.now()}))}catch(e){}
 if(immediate){clearTimeout(_vsyncT);return api("/api/view/sync",payload).catch(()=>{})}
 clearTimeout(_vsyncT);_vsyncT=setTimeout(()=>{api("/api/view/sync",payload).catch(()=>{})},120)}
function syncViewer(){pushViewerSync(false)}
async function openViewer(){if(!PATH)return;await pushViewerSync(true);
 const theme=document.documentElement.getAttribute("data-theme")||"dark";
 const u=`/viewer?t=${encodeURIComponent(TOKEN)}&theme=${encodeURIComponent(theme)}`;
 if(IN_SHELL){window.parent.postMessage({pc:"open-window",url:u,title:tr("放大查看"),width:1100,height:800},"*");return}
 const w=window.open(u,"pcf-viewer","popup=yes,width=1100,height=800");if(!w)alert("浏览器拦截了弹出窗口，请允许后重试")}

async function loadFolder(folder,quiet){if(!folder)return;try{const r=await api("/api/list?folder="+encodeURIComponent(folder));
 FOLDER_ITEMS=r.items||[];CARD_SAFE=!!r.card_safe;if(LIST_MODE!="batch"||!BATCH_ITEMS.length)LIST_MODE="folder";
 renderList()}
 catch(e){if(quiet)$("folder").value="";else alert(e.message)}}

async function loadBatch(payload){
 try{
  const r=payload?await api("/api/batch",payload):await api("/api/batch");
  if(!r.items||!r.items.length)return false;
  BATCH_ITEMS=r.items;BATCH_TITLE=r.title||`精选卷轴（${r.items.length} 张）`;CARD_SAFE=!!r.card_safe;
  LIST_MODE="batch";
  if(r.folder){$("folder").value=r.folder;loadFolder(r.folder,true)}
  renderList();
  openPhoto(BATCH_ITEMS[0].path);
  return true}
 catch(e){alert(e.message);return false}}

async function pollJobs(){try{const r=await api("/api/jobs");const running=r.jobs.some(j=>j.state=="running"||j.state=="waiting");
 if(IN_SHELL&&running!==LAST_BUSY){LAST_BUSY=running;window.parent.postMessage({pc:"busy",app:"film",busy:running,kind:"export"},"*")}
 r.jobs.forEach(j=>{if(j.state=="done"&&j.out&&!NOTIFIED_JOBS.has(j.id)){NOTIFIED_JOBS.add(j.id);
  if(IN_SHELL)window.parent.postMessage({pc:"film-exported",src_path:j.path,out_path:j.out,recipe_label:j.label},"*")}});
 $("jobs").innerHTML=r.jobs.slice().reverse().slice(0,6).map(j=>`<div class="job ${j.state}" title="${j.times?esc(Object.entries(j.times).map(([k,v])=>({read:"读取",simulate:"模拟",write:"保存"}[k]||k)+" "+v+" 秒").join("，")):""}"><span class="st">${{waiting:"排队中",running:esc(j.stage||"处理中"),done:`完成 · ${j.seconds} 秒${j.backend?(j.backend=="metal"?" · GPU":" · CPU"):""}${j.tier?" · "+esc(j.tier):""}`,error:"失败"}[j.state]}</span>
  ${esc(j.name)}<br><span class="mut">${esc(j.label)}</span>${j.state=="done"?`<br><a data-out="${esc(j.out)}">在访达中显示</a>${IN_SHELL?` · <a data-edit="${esc(j.out)}" title="工作流下一步：把这张成品送到照片编辑">送到照片编辑 →</a>`:""}`:""}${j.state=="error"?`<br><span class="mut">${esc(j.error)}</span>`:""}</div>`).join("");
 $("jobs").querySelectorAll("a[data-out]").forEach(a=>a.onclick=()=>api("/api/reveal",{path:a.dataset.out}));
 $("jobs").querySelectorAll("a[data-edit]").forEach(a=>a.onclick=()=>window.parent.postMessage({pc:"open-edit",path:a.dataset.edit},"*"));
 clearTimeout(jobTimer);if(running)jobTimer=setTimeout(pollJobs,1000)}catch(e){}}

function perfText(p){const d=p.derived||{},c=p.calibrated||{},mb=b=>b?(b/2**30).toFixed(1)+" GB":"";
 const hw=[p.chip,p.memory_gb?p.memory_gb+" GB 内存":"",p.gpu_cores?"GPU "+p.gpu_cores+" 核":""].filter(Boolean).join(" · ");
 let t=`<b>${esc(p.backend_label||"")}</b>${hw?"<br>"+esc(hw):""}`;
 if(p.backend=="metal")t+=`<br>GPU 预算 ${mb(d.budget_bytes)} · 分块 ${Math.round((d.band_px||0)/1e4)} 万像素 · 导出流水线 ${d.pipeline}`;
 t+=c.gpu_mpx_per_s?`<br>实测 ${c.gpu_mpx_per_s} 百万像素/秒，6000 万像素约 ${d.est_60mp_seconds} 秒（不含读写）`:(p.backend=="metal"?"<br>首次校准在空闲后台进行，完成后显示速度":"");
 if(p.gpu_error)t+=`<br><span class="err">GPU 出错：${esc(p.gpu_error)}</span>`;return t}
function showPerf(p){$("perfInfo").innerHTML=perfText(p);
 $("perfProfile").innerHTML=Object.entries(p.profiles||{}).map(([k,n])=>`<option value="${k}">${esc(n)}</option>`).join("");$("perfProfile").value=p.profile||"auto";
 const o=p.override||{};$("perfBackend").value=o.backend||"";$("perfBand").value=o.band_px||"";$("perfPipe").value=o.pipeline||"";
 const gpu=p.metal;$("perfProfile").disabled=!gpu;$("perfBand").disabled=!gpu}
async function setPerf(body){try{showPerf(await api("/api/perf",body));if(DEV_DONE)developNow()}catch(e){alert(e.message)}}
function showCache(c,speed){const r=c.recommend||{};
 let t=`已用 <b>${c.used_gb} GB</b>（${c.files} 个文件）· 上限 ${c.limit_gb} GB`+(c.effective_limit_gb<c.limit_gb?`（硬盘空间不足，实际 ${c.effective_limit_gb} GB）`:"");
 if(r.disk_total_gb)t+=`<br>所在硬盘 ${r.disk_total_gb} GB，空闲 ${r.disk_free_gb} GB · 推荐上限：最小 ${r.min_gb} / <b>推荐 ${r.recommended_gb}</b> / 充裕 ${r.max_gb} GB`;
 t+=`<br><span class="mut">${esc(c.root)}</span>`;
 if(speed)t+=`<br>测速：写 ${speed.write_gbps} GB/s，读 ${speed.read_gbps} GB/s`+(speed.warning?`<br><span class="err">${esc(speed.warning)}</span>`:"");
 $("cacheInfo").innerHTML=t;
 $("cacheMode").innerHTML=Object.entries(c.modes||{}).map(([k,n])=>`<option value="${k}">${esc(n)}</option>`).join("");$("cacheMode").value=c.mode;
 const ch=(c.choices_gb||[]).slice();if(!ch.includes(c.limit_gb))ch.push(c.limit_gb);ch.sort((a,b)=>a-b);
 $("cacheLimit").innerHTML=ch.map(g=>`<option value="${g}">${g} GB${g==r.recommended_gb?"（推荐）":""}</option>`).join("");$("cacheLimit").value=c.limit_gb;
 $("cacheRoot").value=c.root==c.default_root?"":c.root}
async function cacheCall(p,b){try{const c=await api(p,b);showCache(c,c.speed)}catch(e){alert(e.message)}}

// 一体窗口（作为插件）页头与 Protocol v1.1 双向通信
function shellHeader(){document.documentElement.classList.add("in-shell");const seg=document.createElement("div");seg.className="appswitch";
 let apps=[{id:"cull",name:"照片筛选"},{id:"film",name:"胶片冲印"},{id:"edit",name:"照片编辑"}],me="film";
 const draw=()=>{seg.innerHTML=apps.map((a,i)=>`<button data-app="${esc(a.id)}" class="${a.id==me?"on":""}" title="⌘${i+1}">${esc(a.name)}</button>`).join("");
  seg.querySelectorAll("button").forEach(b=>b.onclick=()=>{if(b.dataset.app!=me)window.parent.postMessage({pc:"switch",to:b.dataset.app},"*")})};
 draw();document.querySelector("header h1").textContent="照片工具";$("hright").prepend(seg);
 addEventListener("keydown",e=>{const i="123456789".indexOf(e.key);if((e.metaKey||e.ctrlKey)&&i>=0&&apps[i]&&apps[i].id!=me){e.preventDefault();window.parent.postMessage({pc:"switch",to:apps[i].id},"*")}});
 addEventListener("message",e=>{if(e.source!==window.parent)return;const d=e.data||{};
  if(d.pc=="open"&&d.path){const dir=d.path.replace(/[\\/][^\\/]*$/,"");if(dir&&$("folder").value!=dir){$("folder").value=dir;loadFolder(dir,true)}openPhoto(d.path)}
  else if((d.pc=="open_batch"||d.pc=="open-batch")&&(d.file||(Array.isArray(d.items)&&d.items.length)||(Array.isArray(d.paths)&&d.paths.length))){
   loadBatch({file:d.file||"",items:d.items||undefined,paths:d.paths||undefined,title:d.title||""})}
  else if(d.pc=="theme"&&d.theme){applyTheme(d.theme)}
  else if(d.pc=="lang"&&d.lang){if(window.setFilmLang)window.setFilmLang(d.lang);else document.documentElement.lang=d.lang}
  else if(d.pc=="apps"&&Array.isArray(d.apps)&&d.apps.length){apps=d.apps;me=d.current||me;draw()}});
 window.parent.postMessage({pc:"apps?"},"*")}

window.onFilmLangChange=function(lang,opts){
 if(TIERS.length)buildTierPills();
 if(CAT){options($("film"),CAT.films);options($("paper"),CAT.papers);if(window.applyDomI18n){window.applyDomI18n($("film"));window.applyDomI18n($("paper"))}}
 if(Object.keys(DECL).length){$("raw_decode").innerHTML=Object.entries(DECL).map(([k,n])=>`<option value="${k}">${esc(tr(n))}</option>`).join("")}
 if(Object.keys(S).length){fill();fillPresets();syncDevUI();syncReelBar()}
 applyTheme(document.documentElement.getAttribute("data-theme"));
};

async function init(){initTheme();if(IN_SHELL)shellHeader();
 let st;try{st=await api("/api/status")}catch(e){document.body.innerHTML="<p style='padding:40px'>链接已过期，请重新打开胶片冲印。</p>";return}
 if(window.initFilmLang)window.initFilmLang(st.lang);
 else if(Q.get("lang"))document.documentElement.lang=Q.get("lang");
 const lsel=$("langSel");
 if(lsel){
  if(IN_SHELL)lsel.classList.add("hidden");
  lsel.onchange=async()=>{
   const v=window.setFilmLang?window.setFilmLang(lsel.value,{user:true}):lsel.value;
   try{await api("/api/lang",{lang:v})}catch(e){}
   if(IN_SHELL)window.parent.postMessage({pc:"lang",lang:v},"*");
  };
 }
 D=st.defaults;R=st.ranges;CAT=st.catalog;POS=new Set(CAT.positive);S={...D,...(st.last||{})};
 const sf=st.spektrafilm;$("sfver").textContent=sf.ok?`spektrafilm ${sf.version||""}`:"";
 if(!sf.ok){$("banner").classList.remove("hidden");pill("未安装","err");
  $("banner").innerHTML=`<b>spektrafilm 还没有装好</b>，现在只能浏览文件，不能出片。请双击工具文件夹里的 <code>安装环境.command</code>（需要联网，第一次约 5–10 分钟），装好后重新打开。\n原因：${esc(sf.error)}`}
 TIERS=st.tiers||[];DECL=st.decode_labels||{};
 const grp={};TIERS.forEach(t=>(grp[t.group||""]=grp[t.group||""]||[]).push(t));
 $("tier").innerHTML=Object.entries(grp).map(([g,ts])=>`<optgroup label="${esc(g?g+"模式":"")}">${ts.map(t=>`<option value="${t.id}">${esc(t.label)}</option>`).join("")}</optgroup>`).join("");
 $("raw_decode").innerHTML=Object.entries(DECL).map(([k,n])=>`<option value="${k}">${esc(n)}</option>`).join("");
 options($("film"),CAT.films);options($("paper"),CAT.papers);
 buildTierPills();buildStockCards();buildSliders();fill();
 if(window.applyDomI18n)window.applyDomI18n(document.body);

 // 独立欢迎卡信息
 const p=st.perf||{};const stockCount=CAT.films.reduce((n,g)=>n+g.items.length,0);
 $("welcomeHw").textContent=[p.chip||"本机",p.backend=="metal"?"Metal GPU 就绪":"CPU 管线",`${stockCount} 款胶片光谱已加载`,st.peer_busy?"照片筛选运行中（自动省内存）":""].filter(Boolean).join(" · ");
 if(st.recent_batch&&st.recent_batch.count){const wb=$("welcomeBatch");wb.classList.remove("hidden");wb.textContent=`载入照片工具最近的精选（${st.recent_batch.count} 张）`;wb.onclick=()=>loadBatch(null)}
 if(Array.isArray(st.recent_folders)&&st.recent_folders.length){const wr=$("welcomeRecent");wr.classList.remove("hidden");
  wr.innerHTML=st.recent_folders.slice(0,3).map(f=>`<button type="button" data-f="${esc(f)}" title="${esc(f)}">最近：${esc(f.split(/[\\/]/).pop()||f)}</button>`).join("");
  wr.querySelectorAll("button").forEach(b=>b.onclick=()=>{$("folder").value=b.dataset.f;loadFolder(b.dataset.f)})}
 $("welcomePick").onclick=()=>$("pick").click();

 // 4 段式控制舱页签
 document.querySelectorAll("#panelTabs button").forEach(b=>b.onclick=()=>switchTab(b.dataset.tab));
 try{const savedTab=localStorage.getItem("pcf-tab");if(savedTab&&document.querySelector(`.tab-pane[data-pane="${savedTab}"]`))switchTab(savedTab)}catch(e){}

 // 顶栏与侧栏控制
 $("themeBtn").onclick=()=>applyTheme(document.documentElement.getAttribute("data-theme")=="dark"?"light":"dark");
 $("focusBtn").onclick=()=>toggleFocus();
 $("focusExit").onclick=()=>toggleFocus(false);
 $("toggleLeft").onclick=()=>$("appGrid").classList.toggle("hide-left");
 $("toggleRight").onclick=()=>$("appGrid").classList.toggle("hide-right");
 $("prevBtn").onclick=()=>stepPhoto(-1);
 $("nextBtn").onclick=()=>stepPhoto(1);
 $("reelBatchBtn").onclick=()=>{if(BATCH_ITEMS.length){LIST_MODE="batch";renderList()}};
 $("reelFolderBtn").onclick=()=>{LIST_MODE="folder";renderList()};

 SEL.forEach(k=>$(k).onchange=()=>{S[k]=$(k).value;if(k=="tier"){if(S.tier=="sport")snapAll();fill();fillPresets()}schedule(false)});
 bindPresets();loadPresets();BOOL.forEach(k=>$(k).onchange=()=>{S[k]=$(k).checked;schedule(false)});
 $("pgrain").onchange=()=>schedule(false);
 $("developBtn").onclick=()=>developNow();
 $("autoDev").onchange=()=>{try{localStorage.setItem("pcf-autodev",$("autoDev").checked?"1":"0")}catch(e){}if($("autoDev").checked&&DEV_DONE&&DEV_DIRTY)developNow()};
 try{if(localStorage.getItem("pcf-autodev")==="1")$("autoDev").checked=true}catch(e){}
 syncDevUI();
 if(st.perf)showPerf(st.perf);
 showFormats(st);
 $("perfProfile").onchange=()=>setPerf({profile:$("perfProfile").value});
 $("perfApply").onclick=()=>setPerf({override:{backend:$("perfBackend").value,band_px:$("perfBand").value?+$("perfBand").value:"",pipeline:$("perfPipe").value?+$("perfPipe").value:""}});
 $("perfCal").onclick=async()=>{$("perfInfo").textContent="校准中（几秒）…";try{showPerf(await api("/api/perf/calibrate",{}))}catch(e){alert(e.message)}};
 $("perfBox").ontoggle=async()=>{if($("perfBox").open){try{showPerf(await api("/api/perf"))}catch(e){}}};
 $("cacheBox").ontoggle=()=>{if($("cacheBox").open)cacheCall("/api/cache")};
 $("cacheApply").onclick=()=>cacheCall("/api/cache",{mode:$("cacheMode").value,limit_gb:+$("cacheLimit").value,root:$("cacheRoot").value});
 $("cacheSpeed").onclick=()=>{$("cacheInfo").textContent="测速中（写读 256 MB）…";cacheCall("/api/cache/speedtest",{})};
 $("cacheClear").onclick=()=>{if(confirm("清空磁盘缓冲区？（只删缓存，不影响照片和成品）"))cacheCall("/api/cache/clear",{})};
 $("reset").onclick=()=>{const keep={film:S.film,paper:S.paper,tier:S.tier};S={...D,...keep};fill();schedule(false)};
 $("pick").onclick=async()=>{try{const r=await api("/api/choose",{start:$("folder").value});if(r.folder){$("folder").value=r.folder;LIST_MODE="folder";loadFolder(r.folder)}}catch(e){alert(e.message)}};
 $("folder").onkeydown=e=>{if(e.key=="Enter"){LIST_MODE="folder";loadFolder($("folder").value.trim())}};
 function showFormats(st){const f=st.export_formats||{};if(!Object.keys(f).length)return;const sel=$("fmt"),v=sel.value;
 sel.innerHTML=Object.entries(f).map(([k,n])=>`<option value="${k}">${esc(n)}</option>`).join("");sel.value=f[v]?v:"jpeg";
 const upd=()=>{const hdr=sel.value=="hdr";$("space").disabled=hdr;if($("subsampling"))$("subsampling").disabled=hdr;if(hdr)$("space").value="p3";
  $("fmtNote").textContent=hdr?"自适应 HDR：基础图是普通成品（Display P3），支持 HDR 的屏幕上高光更亮（最多 +2 档）":""};sel.onchange=upd;upd()}
 $("export").onclick=async()=>{if(!PATH)return;try{await api("/api/export",{path:PATH,settings:S,fmt:$("fmt").value,space:$("space").value,subsampling:$("subsampling")?$("subsampling").value:"444",long_edge:+$("edge").value});markEdited(PATH);switchTab("export");pollJobs()}catch(e){alert(e.message)}};
 $("exportBatch").onclick=async()=>{const folder=$("folder").value.trim();if(!folder)return;
  try{if(PATH){await api("/api/save",{path:PATH,settings:S});markEdited(PATH)}
   const r=await api("/api/export/batch",{folder,mode:"edited",settings:S,fmt:$("fmt").value,space:$("space").value,subsampling:$("subsampling")?$("subsampling").value:"444",long_edge:+$("edge").value});
   if(r.queued){switchTab("export");pollJobs()}else alert("当前列表里还没有已调过设置的照片。")}catch(e){alert(e.message)}};
 $("copySet").onclick=()=>{if(!PATH)return;CLIP_SET={...S};$("pasteSet").disabled=false;$("copySet").textContent=tr("已复制 ✓");setTimeout(()=>{$("copySet").textContent=tr("复制设置")},1200)};
 if($("lockAeBtn"))$("lockAeBtn").onclick=async()=>{
  if(!PATH)return;
  const b=$("lockAeBtn");b.disabled=true;
  try{
   const r=await api("/api/lock_exposure",{path:PATH,settings:S});
   S={...S,...r.settings};fill();syncPresetNote();schedule(false);
   b.textContent=tr("已锁定 ✓")+" ("+(r.locked_ev>0?"+":"")+r.locked_ev.toFixed(1)+")";
   setTimeout(()=>{b.textContent=tr("锁定当前测光");b.disabled=!PATH},1600);
  }catch(e){b.disabled=!PATH;alert(e.message)}
 };
 $("pasteSet").onclick=async()=>{if(!PATH||!CLIP_SET)return;S={...S,...CLIP_SET};fill();fillPresets();schedule(false);
  try{await api("/api/save",{path:PATH,settings:S});markEdited(PATH)}catch(e){}};
 $("contactBtn").onclick=()=>{if(!PATH)return;$("contactBox").classList.contains("hidden")?openContactSheet():closeContactSheet()};
 $("contactScope").onchange=()=>openContactSheet();
 $("contactClose").onclick=()=>closeContactSheet();
 const ab=$("abBtn");
 ab.onclick=()=>{if(!AB_REF)lockAB()};
 ab.ondblclick=e=>{e.preventDefault();clearAB()};
 ab.onpointerdown=()=>{if(AB_REF)showAB(true)};
 ab.onpointerup=()=>showAB(false);
 ab.onpointerleave=()=>showAB(false);

 // 全套暗房快捷键
 addEventListener("keydown",e=>{
  const mod=e.metaKey||e.ctrlKey;
  if(e.key=="Enter"&&mod&&PATH){e.preventDefault();developNow();return}
  if(mod&&e.key.toLowerCase()=="e"&&PATH&&!e.altKey){e.preventDefault();$("export").click();return}
  if(e.target&&/INPUT|SELECT|TEXTAREA/.test(e.target.tagName)){
   if(e.key=="Enter"&&e.target.type=="range"&&PATH){e.preventDefault();developNow()}
   return}
  if(e.key=="Enter"&&PATH&&$("contactBox").classList.contains("hidden")){e.preventDefault();developNow();return}
  if(e.key=="Escape"){
   if(!$("contactBox").classList.contains("hidden")){closeContactSheet();return}
   if(document.body.classList.contains("darkroom-focus")){toggleFocus(false);return}}
  if(e.key=="\\"&&AB_REF&&!e.repeat){showAB(true);return}
  if(mod&&e.altKey&&e.key.toLowerCase()=="c"&&PATH){e.preventDefault();$("copySet").click();return}
  if(mod&&e.altKey&&e.key.toLowerCase()=="v"&&PATH&&CLIP_SET){e.preventDefault();$("pasteSet").click();return}
  if(mod||e.altKey)return;
  const k=e.key.toLowerCase();
  if(e.key=="ArrowLeft"){e.preventDefault();stepPhoto(-1)}
  else if(e.key=="ArrowRight"){e.preventDefault();stepPhoto(1)}
  else if(k=="c"&&PATH){e.preventDefault();$("contactBtn").click()}
  else if(k=="z"&&PATH){e.preventDefault();openViewer()}
  else if(k=="g"&&PATH){e.preventDefault();$("pgrain").checked=!$("pgrain").checked;schedule(false)}
  else if(k=="f"){e.preventDefault();toggleFocus()}
  else if(e.key=="["){e.preventDefault();$("appGrid").classList.toggle("hide-left")}
  else if(e.key=="]"){e.preventDefault();$("appGrid").classList.toggle("hide-right")}
  else if(k=="1"){switchTab("stock")}
  else if(k=="2"){switchTab("film")}
  else if(k=="3"){switchTab("enlarger")}
  else if(k=="4"){switchTab("export")}});
 addEventListener("keyup",e=>{if(e.key=="\\"&&AB_REF)showAB(false)});
 $("viewer").onclick=()=>openViewer();

 const wantBatch=Q.get("batch"),want=Q.get("path");
 if(wantBatch){await loadBatch({file:wantBatch})}
 else{
  $("folder").value=want?want.replace(/[\\/][^\\/]*$/,""):st.folder||"";
  if($("folder").value)await loadFolder($("folder").value,!want);
  if(want)openPhoto(want)}
 pollJobs()}
init();
