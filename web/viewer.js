/* 放大查看：独立窗口。主窗口通过 localStorage 键 pcf-viewer 同步 path + settings。
   两种模式（记在 localStorage 键 pcf-viewer-prefs）：
   · 冲洗（默认）：按「冲洗」（回车）按原图分辨率整张生成一次成片（/api/view/develop），之后缩放、拖动只从成片裁切缩放
     （/api/view mode=developed；缩小到 100% 以下时服务端按面积平均真实缩小）。主窗口改了设置时显示「设置已更改」，
     保留旧画面，等你冲洗（或打开「自动冲洗」：停手 1.5 秒后自动冲洗）。冲洗时先出当前视口（约 4 秒），再补整张。
   · 实时：每次调整、拖动都只算看得见的一块（engine.Viewer 负片缓存），单块最大边 4096 像素。 */
const Q=new URLSearchParams(location.search);const TOKEN=Q.get("t")||"";
const $=id=>document.getElementById(id);
const STORE="pcf-viewer",PREFS="pcf-viewer-prefs";
const api=(p,b)=>fetch(p,{method:"POST",headers:{"X-Token":TOKEN,"Content-Type":"application/json"},body:JSON.stringify(b||{})})
 .then(async r=>{const j=await r.json().catch(()=>({}));if(!r.ok)throw new Error(j.error||r.statusText);return j});

let PATH="",S={},W=0,H=0,MAX=4096;
let scale=1,ox=0,oy=0;          // 屏幕像素 = 图坐标 * scale + offset
let seq=0,timer=null,drag=null,tileUrl="",autoTimer=null;
let tileMeta={x0:0,y0:0,x1:0,y1:0};
let MODE="develop",AUTO=false,DEVELOPED=false,DEVELOPING=false,DEV_S=0;
let SYNC_SEQ=0,LAST_TS=0;

const tr=s=>(window.L?window.L(s):s);
let _syncFail=0;
function applyTheme(t){document.documentElement.setAttribute("data-theme",t=="light"?"light":"dark")}
function pill(t,c){const p=$("vpill");p.textContent=tr(t);p.className="pill "+(c||"")}
function readStore(){try{return JSON.parse(localStorage.getItem(STORE)||"null")}catch{return null}}
function readPrefs(){try{const p=JSON.parse(localStorage.getItem(PREFS)||"{}");MODE=p.mode=="live"?"live":"develop";AUTO=!!p.auto}catch{}}
function savePrefs(){try{localStorage.setItem(PREFS,JSON.stringify({mode:MODE,auto:AUTO}))}catch{}}
async function fetchServerSync(){
  try{
    const r=await fetch(`/api/view/sync?since=${SYNC_SEQ}`,{headers:{"X-Token":TOKEN}});
    _syncFail=0;
    if(r.status===204||!r.ok)return null;
    const j=await r.json().catch(()=>null);
    if(!j)return null;
    if(j.theme)applyTheme(j.theme);
    if(j.seq)SYNC_SEQ=j.seq;
    return j.path?j:null;
  }catch{
    _syncFail++;
    if(_syncFail===3&&!PATH){
      pill("已断开","err");
      const em=$("vemptyMsg");
      if(em)em.textContent=tr("与胶片冲印服务连接已断开：请从主窗口重新打开「放大查看」。");
    }
    return null}}
function acceptState(st){
  if(!st||!st.path)return false;
  const ts=Number(st.ts||0);
  if(ts&&ts<LAST_TS&&st.path===PATH)return false;
  if(ts)LAST_TS=ts;
  if(st.theme)applyTheme(st.theme);
  load(st);
  return true}

function screenView(){            // 屏幕上看得见的原图范围（不受 4096 限制）
  const sw=$("vstage").clientWidth,sh=$("vstage").clientHeight;
  let x0=Math.max(0,(-ox)/scale),y0=Math.max(0,(-oy)/scale),x1=Math.min(W,(sw-ox)/scale),y1=Math.min(H,(sh-oy)/scale);
  return {x0:Math.floor(x0),y0:Math.floor(y0),x1:Math.ceil(x1),y1:Math.ceil(y1)}}
function clampView(){             // 实时模式：单块最大边 MAX
  let v=screenView(),vw=v.x1-v.x0,vh=v.y1-v.y0;
  if(vw>MAX){const m=Math.ceil((vw-MAX)/2);v.x0+=m;v.x1-=m}
  if(vh>MAX){const m=Math.ceil((vh-MAX)/2);v.y0+=m;v.y1-=m}
  return v}

function placeTile(meta){
  tileMeta=meta;
  const img=$("vtile");
  img.style.left=(meta.x0*scale+ox)+"px";
  img.style.top=(meta.y0*scale+oy)+"px";
  img.style.width=((meta.x1-meta.x0)*scale)+"px";
  img.style.height=((meta.y1-meta.y0)*scale)+"px"}

function setStale(on){$("vstale").classList.toggle("hidden",!on);$("vstage").classList.toggle("stale",on)}
function syncUI(){$("vmode").value=MODE;$("vauto").checked=AUTO;$("vauto").closest("label").style.display=MODE=="develop"?"":"none";
  $("vdev").style.display=MODE=="develop"?"":"none";$("vdev").disabled=!PATH||DEVELOPING}

function schedule(){clearTimeout(timer);timer=setTimeout(render,MODE=="develop"?60:120)}

async function fetchTile(body,my){
  const r=await fetch("/api/view",{method:"POST",headers:{"X-Token":TOKEN,"Content-Type":"application/json"},body:JSON.stringify(body)});
  if(r.status==409){const j=await r.json().catch(()=>({}));if(j.need_develop)return {need:true}}
  if(!r.ok){const j=await r.json().catch(()=>({}));throw new Error(j.error||r.statusText)}
  const blob=await r.blob();if(my!=seq)return {stale:true};
  let meta={x0:body.x0,y0:body.y0,x1:body.x1,y1:body.y1};
  try{meta={...meta,...JSON.parse(decodeURIComponent(r.headers.get("X-View-Meta")||"%7B%7D"))}}catch{}
  const url=URL.createObjectURL(blob),img=$("vtile");
  const old=tileUrl;tileUrl=url;img.src=url;img.classList.remove("hidden");$("vempty").classList.add("hidden");
  placeTile(meta);if(old.startsWith("blob:"))setTimeout(()=>URL.revokeObjectURL(old),2000);
  return {meta}}

function footer(meta){
  const pct=Math.round(scale*100);
  const bits=[`${pct}%`,`${W}×${H}`];
  if(meta.developed)bits.push("成片"+(DEV_S?`（冲洗 ${DEV_S.toFixed(1)} 秒）`:"")+(meta.out&&meta.out[0]<meta.x1-meta.x0?` · 缩小到 ${meta.out[0]}×${meta.out[1]}`:""));
  else{bits.push(meta.backend==="metal"?"GPU":(meta.backend?"CPU":""));
    if(meta.reused==="clean")bits.push("负片·内存");else if(meta.reused==="disk")bits.push("负片·磁盘");
    else if(meta.reused==="full")bits.push("整图缓存");else if(meta.clean_ms)bits.push(`负片 ${meta.clean_ms} ms`);
    if(meta.source_from==="disk")bits.push("原图·磁盘")}
  if(meta.total_ms!=null)bits.push(`${meta.total_ms} ms`);
  $("vms").textContent=bits.filter(Boolean).join(" · ");
  $("vinfo").textContent=`视口 ${meta.x0},${meta.y0} – ${meta.x1},${meta.y1}`+(meta.label?" · "+meta.label:"")}

async function render(){
  if(!PATH||!W)return;
  const my=++seq;
  try{
    if(MODE=="develop"){
      if(!DEVELOPED){if(!DEVELOPING)setStale(true);return}
      const v=screenView();if(v.x1<=v.x0||v.y1<=v.y0)return;
      const ow=Math.max(1,Math.round((v.x1-v.x0)*Math.min(scale,1)*devicePixelRatio)),oh=Math.max(1,Math.round((v.y1-v.y0)*Math.min(scale,1)*devicePixelRatio));
      const res=await fetchTile({path:PATH,settings:S,mode:"developed",x0:v.x0,y0:v.y0,x1:v.x1,y1:v.y1,out_w:ow,out_h:oh},my);
      if(res.need){DEVELOPED=false;setStale(true);return}
      if(res.meta){footer(res.meta);pill("就绪")}
      return}
    const v=clampView();if(v.x1<=v.x0||v.y1<=v.y0)return;
    $("vbusy").classList.remove("hidden");pill("渲染中","run");
    const res=await fetchTile({path:PATH,settings:S,x0:v.x0,y0:v.y0,x1:v.x1,y1:v.y1},my);
    if(res.meta){footer(res.meta);pill("就绪")}}
  catch(e){if(my==seq){pill("出错","err");$("vms").textContent=e.message}}
  finally{if(my==seq&&MODE=="live")$("vbusy").classList.add("hidden")}}

// 冲洗：先出当前视口（实时路径，约 4 秒，第一次要算负片），再整张生成成片
async function develop(){
  if(!PATH||!W||DEVELOPING)return;
  DEVELOPING=true;syncUI();setStale(false);clearTimeout(autoTimer);
  const my=++seq,want=JSON.stringify(S);
  $("vbusy").textContent="冲洗中…";$("vbusy").classList.remove("hidden");pill("冲洗中","run");
  try{
    const v=clampView();
    const first=await fetchTile({path:PATH,settings:S,x0:v.x0,y0:v.y0,x1:v.x1,y1:v.y1},my);
    if(first.meta)footer(first.meta);
    $("vbusy").textContent="整张冲洗中…";
    const t0=performance.now();
    await api("/api/view/develop",{path:PATH,settings:S});
    if(JSON.stringify(S)!==want){DEVELOPED=false;setStale(true);return}      // 冲洗期间又改了设置
    DEVELOPED=true;DEV_S=(performance.now()-t0)/1000;pill("就绪");$("vms").textContent=`冲洗完成 ${DEV_S.toFixed(1)} 秒`;
    seq++;render()}
  catch(e){pill("出错","err");$("vms").textContent=e.message}
  finally{DEVELOPING=false;syncUI();$("vbusy").classList.add("hidden");$("vbusy").textContent="渲染中…"}}

function fit(){
  if(!W)return;
  const sw=$("vstage").clientWidth,sh=$("vstage").clientHeight;
  let s=Math.min(sw/W,sh/H);
  if(MODE=="live"&&(sw/s>MAX||sh/s>MAX))s=Math.max(sw/Math.min(W,MAX),sh/Math.min(H,MAX));
  scale=s;ox=(sw-W*scale)/2;oy=(sh-H*scale)/2;schedule()}

function zoom100(){
  if(!W)return;
  const sw=$("vstage").clientWidth,sh=$("vstage").clientHeight;
  const cx=(-ox+sw/2)/scale,cy=(-oy+sh/2)/scale;
  scale=1;ox=sw/2-cx*scale;oy=sh/2-cy*scale;schedule()}

async function settingsChanged(){
  if(MODE=="live"){schedule();return}
  try{const st=await api("/api/view/state",{path:PATH,settings:S});DEVELOPED=!!st.developed}catch{DEVELOPED=false}
  if(DEVELOPED){setStale(false);schedule();return}
  setStale(true);
  if(AUTO){clearTimeout(autoTimer);autoTimer=setTimeout(develop,1500)}}

async function load(state){
  if(!state||!state.path){
    PATH="";W=0;$("vempty").classList.remove("hidden");$("vtile").classList.add("hidden");setStale(false);
    const em=$("vemptyMsg");if(em)em.textContent=tr("当前主窗口尚未打开照片：请先在胶片冲印左侧列表点选一张照片，本窗口会自动同步并开始全分辨率冲洗。");
    $("vlabel").textContent="";$("vinfo").textContent=tr("在主窗口打开照片后点「放大查看」");pill("无照片");syncUI();return}
  const samePhoto=state.path===PATH&&W;
  PATH=state.path;S=state.settings||{};syncUI();
  if(samePhoto){settingsChanged();return}                                   // 同一张照片只是改了设置
  pill("读取原图","run");$("vbusy").classList.remove("hidden");$("vbusy").textContent=tr("正在完整解码原图并准备负片…");
  try{
    const info=await api("/api/view/info",{path:PATH,settings:S});
    W=info.width;H=info.height;MAX=info.max_side||4096;
    const name=info.path.split(/[\\/]/).pop();
    $("vlabel").textContent=name+" · "+info.label;
    document.title="放大查看 · "+name;
    $("vbusy").classList.add("hidden");$("vbusy").textContent="渲染中…";
    fit();
    if(MODE=="develop"){const st=await api("/api/view/state",{path:PATH,settings:S});DEVELOPED=!!st.developed;
      if(!DEVELOPED)develop();else schedule()}}                              // 打开时自动冲洗一次
  catch(e){
    pill("出错","err");$("vms").textContent=e.message;$("vbusy").classList.add("hidden");$("vbusy").textContent="渲染中…";
    $("vempty").classList.remove("hidden");
    const em=$("vemptyMsg");if(em)em.textContent="放大查看加载失败："+e.message+"（请确认原片或外接存储盘仍在线，重新在主窗口点选照片即可恢复）"}}

function onWheel(e){
  if(!W)return;e.preventDefault();
  const st=$("vstage"),rect=st.getBoundingClientRect();
  const sw=st.clientWidth,sh=st.clientHeight;
  const mx=e.clientX-rect.left,my=e.clientY-rect.top;
  const ix=(mx-ox)/scale,iy=(my-oy)/scale;
  const factor=e.deltaY<0?1.12:1/1.12;
  const minFit=Math.min(sw/W,sh/H);
  const minS=MODE=="live"?Math.max(minFit*0.5,Math.max(sw/Math.min(W,MAX),sh/Math.min(H,MAX))*0.5):Math.min(minFit,0.2)*0.9;
  scale=Math.min(8,Math.max(minS,scale*factor));
  ox=mx-ix*scale;oy=my-iy*scale;
  if($("vtile").complete&&!$("vtile").classList.contains("hidden"))placeTile(tileMeta);
  schedule()}

function bind(){
  const st=$("vstage");
  st.addEventListener("wheel",onWheel,{passive:false});
  st.addEventListener("pointerdown",e=>{
    if(e.button!==0||!W)return;st.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,ox,oy};st.classList.add("dragging")});
  st.addEventListener("pointermove",e=>{
    if(!drag)return;ox=drag.ox+(e.clientX-drag.x);oy=drag.oy+(e.clientY-drag.y);
    if($("vtile").complete&&!$("vtile").classList.contains("hidden"))placeTile(tileMeta)});
  st.addEventListener("pointerup",()=>{if(!drag)return;drag=null;st.classList.remove("dragging");schedule()});
  st.addEventListener("pointercancel",()=>{drag=null;st.classList.remove("dragging")});
  st.addEventListener("dblclick",e=>{e.preventDefault();Math.abs(scale-1)<0.02?fit():zoom100()});
  $("vfit").onclick=()=>fit();$("v100").onclick=()=>zoom100();
  $("vdev").onclick=()=>develop();
  $("vmode").onchange=()=>{MODE=$("vmode").value;savePrefs();syncUI();setStale(false);
    if(MODE=="develop")settingsChanged();else{seq++;render()}};
  $("vauto").onchange=()=>{AUTO=$("vauto").checked;savePrefs();if(AUTO&&MODE=="develop"&&!DEVELOPED)develop()};
  addEventListener("keydown",e=>{if(e.key=="Enter"&&MODE=="develop"){e.preventDefault();develop()}});
  addEventListener("storage",e=>{if(e.key===STORE)acceptState(readStore())});
  addEventListener("resize",()=>{if(W)schedule()});
  let last=localStorage.getItem(STORE);
  setInterval(async()=>{
    const cur=localStorage.getItem(STORE);
    if(cur&&cur!==last){last=cur;acceptState(readStore())}
    const srv=await fetchServerSync();
    if(srv)acceptState(srv);
  },700)}

if(Q.get("theme"))applyTheme(Q.get("theme"));
if(window.initFilmLang)window.initFilmLang();
readPrefs();syncUI();bind();
(async()=>{
  const srv=await fetchServerSync();
  const loc=readStore();
  if(srv&&(!loc||Number(srv.ts||0)>=Number(loc.ts||0))){acceptState(srv)}
  else if(loc&&loc.path){acceptState(loc)}
  else{load(null)}
})();
