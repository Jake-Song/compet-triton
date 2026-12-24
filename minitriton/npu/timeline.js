"use strict";
const el=id=>document.getElementById(id), fmt=x=>x.toLocaleString("en-US"), pct=x=>(100*x).toFixed(1)+"%";
function add(parent,tag,text,cls){
  const n=document.createElement(tag);
  if(text!==undefined)n.textContent=text;
  if(cls)n.className=cls;
  parent.append(n);
  return n;
}
function option(parent,text,value){add(parent,"option",text).value=value}
const paths={
  folder:"M3 6V4h7l2 3h9v3M2 9h20l-3 11H5z",
  download:"M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5",
  sliders:"M3 6h4m4 0h10M3 18h10m4 0h4M7 4h4v4H7zM13 16h4v4h-4z",
  reset:"M3 11a9 9 0 1 1 2 7M3 4v7h7",
  play:"M6 4v16l13-8z",
  history:"M3 11a9 9 0 1 1 2 7M3 5v6h6m3-4v6l3 2",
  timeline:"M3 4v16h18M7 7h7m-3 5h9M6 16h4",
  bars:"M4 20V9h3v11zM11 20V4h3v16zM18 20v-7h3v7z",
  grid:"M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  compare:"M3 7h18l-4-4m4 14H3l4 4",
  expand:"M3 9V3h6m6 0h6v6m0 6v6h-6M9 21H3v-6",
  clock:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v5l4 2",
  chip:"M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3",
  memory:"M3 5h18v14H3zM7 10v4m5-4v4m5-4v4"
};
function icons(root){
  for(const item of root.querySelectorAll("[data-icon]")){
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
    const path=document.createElementNS(svg.namespaceURI,"path");
    svg.setAttribute("viewBox","0 0 24 24");
    svg.setAttribute("class","icon");
    svg.setAttribute("aria-hidden","true");
    path.setAttribute("d",paths[item.dataset.icon]);
    path.setAttribute("fill",item.dataset.icon==="play"?"currentColor":"none");
    path.setAttribute("stroke","currentColor");
    path.setAttribute("stroke-width","1.8");
    path.setAttribute("stroke-linejoin","round");
    path.setAttribute("stroke-linecap","round");
    svg.append(path);
    item.prepend(svg);
  }
}

const colors={SCALAR:"#c3a6ff",CONTROL:"#f0ae74",MXU:"var(--mxu)",VPU:"var(--vpu)",DMA_LD:"var(--load)",DMA_ST:"var(--store)",
  HBM:"#ed91c3",LINK:"#58c8f1",INTERCONNECT:"#58c8f1",SHARED_DMA:"#93d98d",CTRL:"var(--wait)"};
const order=Object.keys(colors);
const kind=unit=>unit.split(".")[0], color=unit=>colors[kind(unit)]||"var(--wait)";
const label=core=>core===null?"공유":"C"+core;
const key=e=>label(e.core)+"/"+e.resource;
const tag=e=>e.tile?e.tile.join(", "):e.block==null?undefined:String(e.block);
const initial=JSON.parse(el("data").textContent), live=initial===null;
const runs=[], form=el("config");
let current, serial=0;
function title(d){
  if(d.raw)return "MiniNPU trace";
  if(d.config)return d.matrix?"MatMul + ReLU":d.config.parallel_math?"exp(x) + abs(y)":"Vector Add";
  if(d.matrix)return "MatMul";
  if(d.kind==="graph")return "NPU Graph";
  if(d.kind==="tile")return "Tile Program";
  return d.profile.pe?"MXU + VPU":"Vector";
}
function error(message){
  el("error").hidden=!message;
  el("error").textContent=message;
}
function workload(){
  const matrix=form.elements.kind.value==="matrix";
  form.elements.outputs.disabled=el("outputs").hidden=!matrix;
  form.elements.vector_forwarding.disabled=form.elements.sram_access_model.value!=="cycle";
  form.elements.vpu_out_of_order.disabled=!form.elements.vpu_pipelining.checked;
  const home=form.elements.home;
  home.max=Number(form.elements.cores.value)-1;
  if(Number(home.value)>Number(home.max))home.value=0;
  for(const id of ["matrix","options","vector"]){
    el(id).hidden=el(id).disabled=id==="vector"?matrix:!matrix;
  }
}
function selectRun(run){
  const old=el("report");
  const view=old.cloneNode(false);
  view.append(el("view").content.cloneNode(true));
  old.replaceWith(view);
  try{
    renderReport(run);
    icons(view);
  }catch(err){
    view.replaceWith(old);
    throw err;
  }
  current=run;
  error("");
  el("save").disabled=false;
  const history=el("history");
  history.replaceChildren();
  for(const r of runs){
    option(el("current"),r.name,r.id);
    const button=add(history,"button");
    button.setAttribute("aria-pressed",String(run===r));
    add(button,"span",r.name);
    add(button,"b",fmt(r.data.profile.total_cycles)+" cy");
    button.onclick=()=>selectRun(r);
  }
  el("current").value=run.id;
  el("current").onchange=()=>selectRun(runs.find(r=>r.id===Number(el("current").value)));
  if(live&&run.data.config){
    form.reset();
    form.elements.startup.value=run.data.dmaStartup??form.elements.startup.defaultValue;
    form.elements.cores.value=String(run.data.profile.cores.length);
    for(const [key,value] of Object.entries(run.data.contention??{})){
      if(form.elements[key]?.type==="checkbox")form.elements[key].checked=value===true;
    }
    for(const input of form.elements){
      if(!input.name||!Object.hasOwn(run.data.config,input.name))continue;
      const value=run.data.config[input.name];
      if(input.type==="checkbox")input.checked=value===true;
      else if(input.type==="radio")input.checked=input.value===String(value);
      else input.value=String(value);
    }
    workload();
  }
}
function record(data,name=title(data)){
  const id=++serial, run={id,data,name:"#"+String(id).padStart(2,"0")+"  "+name};
  runs.unshift(run);
  const removed=runs.length>8?runs.pop():null;
  try{selectRun(run)}
  catch(err){runs.shift();if(removed)runs.push(removed);serial--;throw err}
}
async function simulate(){
  const config={};
  for(const [key,value] of new FormData(form)){
    config[key]=["kind","tile","flow","sram_access_model","mxu_input_model","dma_access_model"].includes(key)?value:Number(value);
  }
  for(const box of form.querySelectorAll("input[type=checkbox]:enabled"))config[box.name]=box.checked;
  error("");
  el("run").disabled=true;
  el("status").textContent="시뮬레이션 중";
  el("status").classList.add("busy");
  try{
    const response=await fetch("/api/run",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify(config)});
    if(!response.headers.get("content-type")?.includes("application/json"))throw Error("프로파일러 서버 연결을 확인하세요.");
    const data=await response.json();
    if(!response.ok)throw Error(data.error);
    record(data);
  }catch(err){error("실행 실패 · "+err.message)}
  finally{
    el("run").disabled=false;
    el("status").textContent="로컬 시뮬레이터";
    el("status").classList.remove("busy");
  }
}

// A CLI --trace file has no simulator counters. Only derive observable lane
// statistics, keeping them separate from complete profile reports.
function traceData({events,critical_path,profile,contention,sramAccessModel,mxuInputModel,dmaAccessModel,vectorForwarding,vpuOutOfOrder,vpuPipelining,vpuCoissued,vpuOverlap}){
  critical_path??=profile?.critical_path;
  const units=new Map(), cores=new Set();
  let total=0;
  const available=new Map();
  for(const e of [...events].sort((a,b)=>a.start_cycle-b.start_cycle)){
    if(e.core!=null)cores.add(e.core);
    total=Math.max(total,e.end_cycle,e.ready_cycle);
    if(!units.has(key(e)))units.set(key(e),{core:e.core,resource:e.resource,operations:0,
      busy_cycles:0,queue_cycles:0,bank_stall_cycles:0,port_stall_cycles:0,transferred_bytes:0});
    const r=units.get(key(e));
    r.operations++;
    const released=available.get(r)??0;
    r.busy_cycles+=Math.max(0,e.end_cycle-Math.max(e.start_cycle,released));
    available.set(r,Math.max(released,e.end_cycle));
    r.queue_cycles+=e.start_cycle-e.issue_cycle;
    r.bank_stall_cycles+=e.bank_stall_cycles;
    r.port_stall_cycles+=e.port_stall_cycles||0;
    r.transferred_bytes+=e.nbytes;
  }
  const resources=Array.from(units.values());
  for(const r of resources)r.idle_cycles=total-r.busy_cycles;
  return {events,raw:true,contention,sramAccessModel,mxuInputModel,dmaAccessModel,vectorForwarding,vpuOutOfOrder,vpuPipelining,vpuCoissued,vpuOverlap,profile:{total_cycles:total,resources,critical_path,cores:Array.from(cores,core=>({core}))}};
}
el("open").onclick=()=>el("file").click();
el("file").onchange=async event=>{
  const file=event.target.files[0];
  if(!file)return;
  event.target.value="";
  try{
    // Read only embedded JSON. Never mount imported HTML or execute its scripts.
    const text=await file.text();
    const embedded=text.match(/<script type="application\/json" id="data">([\s\S]*?)<\/script>/);
    const data=JSON.parse(embedded?embedded[1]:text);
    if(!Array.isArray(data.events)||!data.events.length||!data.events.every(e=>
      typeof e.resource==="string"&&typeof e.opcode==="string"&&
      [e.start_cycle,e.end_cycle,e.issue_cycle,e.ready_cycle,e.nbytes,e.bank_stall_cycles].every(Number.isSafeInteger)&&
      e.start_cycle>=0&&e.start_cycle<=e.end_cycle))throw Error();
    const report=data.profile&&!data.raw?data:traceData(data);
    if(!Number.isSafeInteger(report.profile.total_cycles)||report.profile.total_cycles<=0)throw Error();
    record(report,file.name);
  }catch{error("파일을 열 수 없습니다. MiniTriton 보고서 또는 MiniNPU 이벤트 JSON을 선택하세요.")}
};
el("save").onclick=()=>{
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([JSON.stringify(current.data)],{type:"application/json"}));
  a.download="minitriton-"+current.id+".json";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};

function table(id,names,rows,highlight=false){
  const t=add(el(id),"table"),heading=add(t,"tr");
  for(const name of names)add(heading,"th",name);
  rows.forEach((row,i)=>{
    const tr=add(t,"tr",undefined,highlight&&i===0?"winner":"");
    for(const v of row)add(tr,"td",typeof v==="number"?fmt(v):v);
  });
}

function renderReport(run){
  const d=run.data, p=d.profile;
  const peIssues=d.events.filter(e=>e.pe_shape);
  const lanes=p.resources.slice().sort((a,b)=>((a.core??-1)-(b.core??-1))||
    (order.indexOf(kind(a.resource))-order.indexOf(kind(b.resource)))||a.resource.localeCompare(b.resource));
  for(const b of document.querySelectorAll("nav button")){
    if(b.dataset.panel==="tuning")b.hidden=!d.tuning;
    if(b.dataset.panel==="array")b.hidden=!peIssues.length;
    b.onclick=()=>{
      for(const x of document.querySelectorAll("nav button")){
        x.setAttribute("aria-pressed",String(b===x));el(x.dataset.panel).hidden=b!==x;
      }
      el("instructions").hidden=b.dataset.panel!=="trace";
    };
  }
  renderSummary(d,lanes);
  renderCounters(d,lanes);
  renderComparison(run);
  if(peIssues.length)renderArray(peIssues,p.pe);
  renderTimeline(d,lanes,peIssues);
}

function renderSummary(d,lanes){
  const p=d.profile, total=p.total_cycles;
  el("heading").textContent=title(d);
  if(d.config)add(el("heading"),"small","FP32");
  el("meta").textContent=[
    d.shape&&"M × N × K = "+d.shape.join(" × "),d.config?.size&&"N = "+fmt(d.config.size),
    d.tile&&"타일 "+d.tile.join(" × "),d.kind==="graph"&&d.stageCount+"개 단계",
    d.grid&&"Grid "+d.grid.join(" × "),p.cores.length+"코어",
    d.dim&&"MXU "+d.dim+" × "+d.dim,d.flow&&d.flow.replace("_"," "),
    !d.matrix&&!d.kind&&d.blocks&&d.blocks+"블록",d.raw&&"마지막 종료·준비 시각 기준"
  ].filter(Boolean).join("   ·   ");
  function card(name,value,unit,note,icon,tone,use){
    const a=add(el("cards"),"article");
    a.style.setProperty("--tone",tone);
    add(a,"div",name,"metric").dataset.icon=icon;
    add(add(a,"strong",value),"span",unit);
    add(a,"small",note);
    if(use!=null)add(a,"div",undefined,"ring").style.setProperty("--use",pct(use));
  }
  card(d.raw?"관측 구간":"총 실행 시간",fmt(total),"cycles",fmt(d.events.length)+"개 이벤트","clock","var(--accent)");
  if(d.raw){
    card("자원 수",lanes.length,"","공유 자원 포함","bars",colors.MXU);
    card("대기열 합계",fmt(lanes.reduce((v,r)=>v+r.queue_cycles,0)),"cycles","모든 요청 합산","history",colors.VPU);
    card("뱅크 지연",fmt(lanes.reduce((v,r)=>v+r.bank_stall_cycles,0)),"cycles","모든 요청 합산","memory",colors.DMA_ST);
  }else{
    if(d.matrix)card("MXU 가동률",pct(d.mxu),"","전체 코어 · 뱅크 지연 제외","chip",colors.MXU,d.mxu);
    else if(p.pe){
      const use=p.pe.executed_macs/(p.pe.executed_macs+p.pe.idle_slots);
      card("PE 가동률",pct(use),"","MXU 연산 사이클 기준","chip",colors.MXU,use);
    }else if(d.kind)card("자원 수",lanes.length,"","공유 자원 포함","bars",colors.MXU);
    else card("VLIW 실행 속도",d.speedup.toFixed(2)+"×","","순차 실행 대비","bars",colors.MXU);
    const bytes=p.hbm_bytes_read+p.hbm_bytes_written;
    card("HBM 전송량",bytes<1024?fmt(bytes):fmt(bytes/1024),bytes<1024?"B":"KiB",
      "읽기 "+fmt(p.hbm_bytes_read)+" · 쓰기 "+fmt(p.hbm_bytes_written)+" B","compare",colors.VPU);
    card("VMEM 사용률",pct(d.vmem/d.capacity),"",fmt(d.vmem)+" / "+fmt(d.capacity)+" B · 코어당","memory",colors.DMA_ST,d.vmem/d.capacity);
  }
}

function renderCounters(d,lanes){
  const p=d.profile, total=p.total_cycles;
  const hw=[];
  if(d.dmaBandwidth)hw.push("DMA "+d.dmaBandwidth+" B/사이클","시작 "+d.dmaStartup+" cy");
  else if(d.config)hw.push("DMA "+d.config.bandwidth+" B/사이클");
  if(d.raw){
    hw.push("이벤트 파일에는 코어별 실행 통계와 메모리 용량이 없습니다.");
    el("coreCounters").hidden=true;
  }
  if(d.dmaChannels)hw.push("입력 DMA "+d.dmaChannels+"채널","큐 깊이 "+(d.queueDepth||"무제한"));
  if(d.sram)hw.push("SRAM "+d.sram.banks+"뱅크","뱅크당 읽기 "+d.sram.read_ports+" / 쓰기 "+d.sram.write_ports+"포트");
  if(d.contention){
    for(const [key,label] of Object.entries({hbm_contention:"HBM 경합",noc_contention:"NoC 경합",
      sram_bank_conflicts:"뱅크 충돌",sram_port_contention:"포트 경합"})){
      hw.push(label+(d.contention[key]?" 켜짐":" 꺼짐"));
    }
  }else if(d.sram)hw.push("유닛 간 포트 경합 "+(d.sram.port_contention?"켜짐":"꺼짐"));
  if(d.fabric)hw.push("메시 "+d.fabric.mesh_cols+"열","메모리 노드 C"+d.fabric.memory_node,
    "HBM "+fmt(d.fabric.hbm_bytes_per_cycle)+" B/사이클","링크 "+fmt(d.fabric.link_bytes_per_cycle)+" B/사이클",
    "홉 "+d.fabric.hop_cycles+" cy","물리 코어 순서 "+d.order.join(" → "));
  el("hardware").textContent=hw.join(" · ");
  function metrics(title,rows){
    const panel=add(el("metrics"),"div");
    add(panel,"strong",title);
    for(const [k,v] of rows){
      const row=add(panel,"p");
      add(row,"span",k);add(row,"b",typeof v==="number"?fmt(v):v);
    }
  }
  const units=new Map();
  for(const e of d.events){
    if(e.resource!=="VPU"||!e.execution_unit)continue;
    const cycles=e.vpu_compute_cycles||e.end_cycle-e.start_cycle-e.bank_stall_cycles;
    units.set(e.execution_unit,(units.get(e.execution_unit)??0)+cycles);
  }
  if(units.size)metrics("VPU 계산 합계 (사이클)",[...units]);
  const sum=field=>d.events.reduce((n,e)=>n+(e[field]||0),0);
  if(d.mxuInputModel==="cycle"&&d.events.some(e=>e.mxu_ticks?.length))
    metrics("MXU 입력 공급",[["배열 정지 (cy)",sum("mxu_input_stall_cycles")],
      ["SRAM 읽기 (B)",sum("mxu_sram_read_bytes")],["SRAM 쓰기 (B)",sum("mxu_sram_write_bytes")]]);
  if(d.dmaAccessModel==="cycle")
    metrics("DMA 전송",[["FIFO 대기 (cy)",sum("dma_fifo_stall_cycles")],
      ["SRAM 읽기 (B)",sum("dma_sram_read_bytes")],["SRAM 쓰기 (B)",sum("dma_sram_write_bytes")]]);
  if(d.sramAccessModel==="cycle"&&d.events.some(e=>e.vpu_groups?.length)){
    metrics("사이클별 VPU SRAM",[
      ["읽기 (B)",sum("vpu_sram_read_bytes")],["쓰기 (B)",sum("vpu_sram_write_bytes")],
      ["입력 대기 (cy)",sum("vpu_input_wait_cycles")],["결과 버퍼 대기 (cy)",sum("vpu_output_stall_cycles")]]);
  }
  if(units.size&&d.vpuPipelining!=null){
    const rows=[["파이프라인",d.vpuPipelining?"켜짐":"꺼짐"],["동시 발행 추가 명령",d.vpuCoissued],
      ["중첩 합계 (사이클)",d.vpuOverlap]];
    if(d.control?.vpu_issue_width)rows.splice(1,0,["코어당 발행 폭",d.control.vpu_issue_width]);
    metrics("VPU 발행",rows);
    if(d.vpuOutOfOrder!=null)metrics("VPU 스케줄링",[
      ["발행 방식",d.vpuOutOfOrder?"비순차":"순차"],["앞서 발행한 명령",sum("vpu_reordered")],
      ["큐 대기 (cy)",sum("vpu_queue_stall_cycles")],["스코어보드 대기 (cy)",sum("vpu_scoreboard_stall_cycles")],
      ["직접 전달 (B)",sum("vpu_forwarded_bytes")],["레지스터 대기 (cy)",sum("vpu_register_stall_cycles")]]);

  }
  if(!d.raw){
    metrics("VMEM과 입력 큐 (사이클)",[
      ["뱅크 읽기 지연",p.bank_read_stall_cycles],["뱅크 쓰기 지연",p.bank_write_stall_cycles],
      ["유닛 간 포트 대기",p.port_stall_cycles??"—"],["DMA 큐 포화",p.dma_queue_stall_cycles]]);
    if(!d.matrix&&d.hbmWait!=null)metrics("전송 대기 (사이클)",[["HBM 포트",d.hbmWait],["NoC 링크",d.linkWait]]);
    if(d.matrix){
      metrics("행렬곱 스케줄",[["Split-K",d.split],["입력 / 출력 슬롯",d.stages+" / "+d.outputs],
        ["배치 / 스위즐",d.mapping+" / "+(d.xor?"XOR":"선형")],["상주 / 입력 경로",d.reuse+" / "+d.policy]]);
      metrics("전송 대기 (사이클)",[["입력 DMA 완료",d.dmaWait],["출력 슬롯 반환",d.outputWait],
        ["HBM 포트",d.hbmWait],["NoC 링크",d.linkWait]]);
      metrics("전송과 재사용",[["A / B 로드 횟수",fmt(d.aLoads)+" / "+fmt(d.bLoads)],
        ["VMEM 재사용 (B)",d.reused],["공유 SRAM 읽기 (B)",d.shared],["NoC (B·홉)",d.noc]]);
      metrics("선택한 스케줄",[["유효 MAC 비율",pct(d.useful)],["뱅크 패딩 (B)",d.padding],
        ["예측 사이클",d.estimated??"—"],["실행 사이클",total]]);
    }else if(!d.kind){
      metrics("입력과 연산",[["입력 재전송 (B)",d.reread],["벡터 명령 수",d.vpuOps]]);
      metrics("스필",[["쓰기 (B)",d.spillWritten],["다시 읽기 (B)",d.spillRead],["점유 사이클",d.spill]]);
    }
    if(p.pe){
      metrics("PE 배열 전체",[["실행 MAC",p.pe.executed_macs],["유휴 PE 슬롯",p.pe.idle_slots],
        ["배열 조각",p.pe.mxu_tiles],["가중치 적재 사이클",p.pe.preload_cycles],["채움·비움 추가 사이클",p.pe.wavefront_cycles]]);
    }
  }
  if(!d.raw)table("cores",["코어","활성","유휴","DMA ∩ 연산","MXU ∩ VPU","MXU ∩ VPU ∩ 저장"],
    p.cores.map(c=>[label(c.core),c.active_cycles,c.idle_cycles,c.dma_compute_overlap_cycles,c.mxu_vpu_overlap_cycles,c.mxu_vpu_store_overlap_cycles]));
  table("resources",["자원","이벤트","점유율","점유","유휴","대기열","포트 대기","뱅크 지연","전송량 (B)"],
    lanes.map(r=>[key(r),r.operations,pct(r.busy_cycles/total),r.busy_cycles,r.idle_cycles,r.queue_cycles,r.port_stall_cycles??"—",r.bank_stall_cycles,r.transferred_bytes]));
  if(d.tuning){
    const a=d.tuning;
    el("summary").textContent="전체 "+fmt(a.candidate_count)+"개 중 "+fmt(a.evaluated_count)+"개 실행 · 정적 1위 대비 "+
      fmt(a.baseline_cycles)+" → "+fmt(a.winner_cycles)+"사이클 · 평균 절대 백분율 오차 "+a.mean_absolute_error_pct.toFixed(2)+"%";
    table("trials",["실행 순위","예측 순위","예측","실행","오차","타일","입력","출력","Split-K","배치","상주","메모리","XOR","VMEM (B)"],
      d.trials.map((t,i)=>[i+1,t.rank,t.estimated,t.measured,t.error.toFixed(1)+"%",t.tile.join("×"),t.stages,t.outputs,
        t.split,t.mapping,t.reuse,t.policy,t.swizzle?"Y":"N",t.vmem]),true);
  }
}

function renderComparison(run){
  const d=run.data, p=d.profile, total=p.total_cycles;
  const baseline=el("baseline");
  for(const r of runs)if(r!==run)option(baseline,r.name,r.id);
  baseline.hidden=!baseline.options.length;
  function compare(){
    const base=runs.find(r=>r.id===Number(baseline.value));
    const note=el("comparisonNote");
    if(!base){
      note.textContent="한 번 더 실행하거나 저장한 프로파일을 열면 두 실행의 차이를 확인할 수 있습니다.";
      return;
    }
    const a=base.data, b=a.profile;
    const matched=d.config&&a.config&&d.config.kind===a.config.kind&&
      !!d.config.parallel_math===!!a.config.parallel_math&&["m","n","k","size"].every(k=>d.config[k]===a.config[k]);
    note.textContent=matched?"동일 입력 · 기준 대비 실행 속도 "+(b.total_cycles/total).toFixed(2)+"×":
      "입력 또는 연산이 서로 다르거나 동일 여부를 확인할 수 없습니다.";
    const rows=[];
    function diff(name,x,y){
      if(x==null||y==null)return;
      const delta=y-x;
      rows.push([name,x,y,(delta>0?"+":"")+fmt(delta),x?(delta>0?"+":"")+(100*delta/x).toFixed(2)+"%":"—"]);
    }
    diff(a.raw||d.raw?"관측 구간 (cycles)":"실행 시간 (cycles)",b.total_cycles,total);
    diff("VPU 동시 발행 추가 명령",a.vpuCoissued,d.vpuCoissued);
    diff("VPU 중첩 합계 (cycles)",a.vpuOverlap,d.vpuOverlap);
    diff("이벤트",a.events.length,d.events.length);
    diff("HBM 읽기 (B)",b.hbm_bytes_read,p.hbm_bytes_read);
    diff("HBM 쓰기 (B)",b.hbm_bytes_written,p.hbm_bytes_written);
    diff("VMEM (B)",a.vmem,d.vmem);
    diff("DMA 큐 포화",b.dma_queue_stall_cycles,p.dma_queue_stall_cycles);
    diff("뱅크 읽기 지연",b.bank_read_stall_cycles,p.bank_read_stall_cycles);
    diff("뱅크 쓰기 지연",b.bank_write_stall_cycles,p.bank_write_stall_cycles);
    diff("유닛 간 SRAM 포트 대기",b.port_stall_cycles,p.port_stall_cycles);
    diff("HBM 포트 대기",a.hbmWait,d.hbmWait);
    diff("NoC 링크 대기",a.linkWait,d.linkWait);
    diff("입력 DMA 대기",a.dmaWait,d.dmaWait);
    if(a.config&&d.config){
      for(const k of new Set([...Object.keys(a.config),...Object.keys(d.config)])){
        if(a.config[k]!==d.config[k])rows.push([k,String(a.config[k]??"—"),String(d.config[k]??"—"),"—","—"]);
      }
    }
    el("comparison").replaceChildren();
    table("comparison",["지표 / 변경 설정","기준 · "+base.name,"현재 · "+run.name,"차이","증감률"],rows);
  }
  baseline.onchange=compare;
  compare();
}

// Invert the row-major microtile schedule at the requested local cycle.
// No tensor values or per-cycle records are embedded in the report.
function peFrame(e,tick){
  const [m,n,k]=e.pe_shape, dim=e.pe_dim, ws=e.pe_dataflow==="weight_stationary";
  const height=ws?k:m, length=ws?m:k, bands=Math.ceil(n/dim);
  const rowTicks=bands*(length+dim-2+(ws?dim:0))+n;
  const y=Math.floor(tick/rowTicks)*dim, rows=Math.min(dim,height-y);
  const colTicks=length+rows+dim-2+(ws?rows:0);
  const x=Math.floor(tick%rowTicks/colTicks)*dim, cols=Math.min(dim,n-x);
  const local=tick%rowTicks%colTicks, t=local-(ws?rows:0);
  // Count active diagonals without scanning a potentially large array.
  const tri=s=>s<0?0:(s+1)*(s+2)/2;
  const prefix=s=>tri(s)-tri(s-rows)-tri(s-cols)+tri(s-rows-cols);
  const active=prefix(t)-prefix(t-length);
  function cell(i,j){
    if(i>=rows||j>=cols)return ["outside","","현재 조각 밖"];
    const s=t-i-j;
    if(t<0&&i<=local){
      const q=y+rows-1-local+i;
      return ["shift","k"+q,"B["+q+", "+(x+j)+"] ↓ 가중치 적재"];
    }
    if(s<0||s>=length)return ["bubble","","대기"];
    const r=ws?s:y+i, c=x+j, q=ws?y+i:s;
    return ["mac",ws?"m"+r:"k"+q,"A["+r+", "+q+"] × B["+q+", "+c+"] → C["+r+", "+c+"] 누산"];
  }
  return {dim,ws,rows,cols,x,y,t,local,active,cell};
}

function renderArray(issues,pe){
  const issue=el("peIssue"), tick=el("peTick"), grid=el("peGrid"), row=el("peRow"), col=el("peCol");
  if(pe){
    const use=pe.executed_macs/(pe.executed_macs+pe.idle_slots);
    el("peTotals").textContent="전체 PE 가동률 "+pct(use)+" · "+fmt(pe.executed_macs)+" MAC · 유휴 "+
      fmt(pe.idle_slots)+" 슬롯 · 가중치 적재 "+fmt(pe.preload_cycles)+"사이클 · 채움·비움 추가 "+fmt(pe.wavefront_cycles)+"사이클";
  }
  issues.forEach((e,i)=>option(issue,[
    label(e.core),"PC "+e.pc,e.tile?"타일 ("+tag(e)+")":"블록 "+e.block,e.k_tile!=null?"K "+e.k_tile:"",
    e.instruction,"시작 "+fmt(e.start_cycle)
  ].filter(Boolean).join(" · "),i));
  function draw(){
    const e=issues[issue.value], cycle=Number(tick.value), ticks=e.mxu_ticks;
    const logical=ticks?.length?ticks.indexOf(cycle):cycle;
    const frame=logical<0?ticks.findLastIndex(t=>t<cycle):logical;
    const f=peFrame(e,Math.max(0,frame));
    const pause=ticks?.length&&cycle>ticks.at(-1)?"결과 쓰기":"입력 대기";
    if(logical<0)f.cell=()=>["bubble","",pause];
    const size=Math.min(24,f.dim), span=v=>Math.max(0,Math.min(f.dim-size,v-Math.floor(size/2)));
    const pos=input=>Number(input.value=Math.max(0,Math.min(f.dim-1,Math.trunc(Number(input.value)))));
    const r=pos(row), c=pos(col), top=span(r), left=span(c);
    grid.replaceChildren();grid.style.gridTemplateColumns="repeat("+size+",1fr)";
    for(let i=top;i<top+size;i++)for(let j=left;j<left+size;j++){
      const [state,text,note]=f.cell(i,j);
      const btn=add(grid,"button",size<=8?text:"",state);
      btn.title="PE ("+i+", "+j+") · "+note;
      btn.setAttribute("aria-label",btn.title);btn.setAttribute("aria-pressed",String(i===r&&j===c));
      btn.onclick=()=>{row.value=i;col.value=j;draw();grid.querySelector('[aria-pressed="true"]').focus()};
    }
    el("peFlow").textContent=f.dim+" × "+f.dim+" · "+(f.ws?
      "가중치 고정　A →　부분합 ↓":"출력 고정　A →　B ↓");
    const count=logical<0?pause:f.t<0?"가중치 이동 "+fmt((f.local+1)*f.cols)+"개":"MAC "+fmt(f.active)+"개";
    el("peState").textContent="사이클 "+fmt(cycle)+" / "+fmt(Number(tick.max))+" · "+count;
    el("peShape").textContent="M × N × K = "+e.pe_shape.join(" × ")+" · "+(f.ws?"K":"M")+" "+f.y+
      ", N "+f.x+"에서 시작하는 "+f.rows+" × "+f.cols+" 조각";
    el("peCell").textContent="PE ("+r+", "+c+") · "+f.cell(r,c)[2];
    el("peNote").textContent=ticks?.length?"명령 내 실제 사이클 · 입력 공급에 따른 배열 정지 "+fmt(e.mxu_input_stall_cycles)+"사이클":
      "명령 안의 좌표와 사이클은 0부터 셉니다. 뱅크 지연 "+fmt(e.bank_stall_cycles)+
      "사이클은 제외했습니다. "+(size<f.dim?"선택한 PE 주변 "+size+" × "+size+" 영역을 표시합니다. ":"")+
      (f.t<0?"B를 마지막 행부터 위쪽에 주입합니다.":f.ws?"m은 A의 행 번호입니다.":"k는 누산 중인 K축 위치입니다.");
    el("peBack").disabled=cycle===0;el("peNext").disabled=cycle===Number(tick.max);
  }
  issue.onchange=()=>{
    const e=issues[issue.value];
    tick.max=e.end_cycle-e.start_cycle-(e.mxu_ticks?.length?0:e.bank_stall_cycles)-1;
    tick.value=0;row.max=col.max=e.pe_dim-1;draw();
  };
  el("peNext").onclick=()=>{tick.stepUp();draw()};
  el("peBack").onclick=()=>{tick.stepDown();draw()};
  tick.oninput=row.onchange=col.onchange=draw;
  issue.onchange();
}

// Follow the same latest-arrival rule as mininpu.events. A release edge can
// precede the producer's ready time (pipelined DMA and SRAM data beats).
function waitSegments(event,index){
  const steps=[];
  const start=event.issue_cycle;
  let end=event.resource==="CTRL"?event.end_cycle:event.start_cycle;
  let next=event;
  while(next&&end>start){
    const ids=next.dependency_ids||[], cycles=next.dependency_cycles||[];
    let best=-1;
    for(let i=0;i<ids.length;i++){
      if(best<0||cycles[i]>cycles[best]||(cycles[i]===cycles[best]&&ids[i]<ids[best]))best=i;
    }
    if(best<0||!(ids[best]<next.event_id))break;
    end=Math.min(end,cycles[best]);
    next=index.get(ids[best]);
    if(!next||next.resource==="CTRL")continue;
    const lo=Math.max(start,next.start_cycle);
    if(end>next.end_cycle)steps.push([next,Math.max(start,next.end_cycle),end,"준비 지연"]);
    const hi=Math.min(end,next.end_cycle);
    if(hi>lo)steps.push([next,lo,hi,""]);
    end=lo;
  }
  return steps.reverse();
}

function renderPath(profile,index,jump){
  const steps=profile.critical_path||[];
  const path=el("path"), toggle=el("highlightPath");
  const ids=new Set();
  if(!steps.length)return ids;
  path.hidden=toggle.hidden=false;
  const totals=new Map();
  let sum=0;
  for(const step of steps){
    const e=index.get(step.event_id);
    if(!e)throw Error("임계 경로에 없는 이벤트가 있습니다.");
    ids.add(e.event_id);
    const unit=step.reason==="latency"?"준비 지연":kind(e.resource);
    const cycles=step.end_cycle-step.start_cycle;
    totals.set(unit,(totals.get(unit)||0)+cycles);
    sum+=cycles;
  }
  el("pathTotal").textContent=fmt(sum)+" cycles · "+fmt(steps.length)+"개 구간";
  for(const [unit,value] of totals){
    const item=add(el("pathSummary"),"span",unit+" "+fmt(value)+" cy");
    item.style.borderColor=color(unit);
  }
  path.ontoggle=()=>{
    if(!path.open||el("pathList").childElementCount)return;
    for(const step of steps){
      const e=index.get(step.event_id);
      const row=add(el("pathList"),"button");
      add(row,"span","#"+e.event_id+" "+key(e));
      add(row,"span",step.reason==="latency"?"준비 지연":e.opcode);
      add(row,"span",fmt(step.start_cycle)+" → "+fmt(step.end_cycle));
      add(row,"b",fmt(step.end_cycle-step.start_cycle)+" cy");
      row.onclick=()=>jump(e);
    }
  };
  return ids;
}

const reasons={dma_input:"입력 DMA 완료",output_slot:"출력 슬롯 반환",dma_queue:"DMA 큐 포화",
  vpu_forward:"벡터 결과 전달",vpu_scoreboard:"스코어보드 포화",vpu_queue:"명령 큐 포화",
  vpu_dependency:"VMEM 데이터 의존성",vpu_pipeline:"VPU 발행 간격",vpu_issue_order:"선행 명령 발행 대기",
  vpu_issue_width:"VPU 발행 폭 제한",resource_busy:"자원 사용 중",bank_conflict:"명령 내부 뱅크 충돌",sram_port:"SRAM 포트 경합",latency:"결과 준비 지연"};

function explain(info,e,index,jump){
  if(!e.event_id)return;
  const row=add(info,"div",undefined,"causes");
  if(e.stall_reason)add(row,"b",reasons[e.stall_reason]||e.stall_reason);
  if(e.port_stall_cycles)add(row,"span","뱅크 "+e.port_bank+" · "+(e.port_access==="W"?"쓰기":"읽기")+" 포트 대기 "+fmt(e.port_stall_cycles)+" cy");
  if(e.dependency_ids?.length)add(row,"span","선행 이벤트");
  for(const id of e.dependency_ids||[]){
    const prior=index.get(id);
    if(prior)add(row,"button","#"+id+" "+key(prior)).onclick=()=>jump(prior);
  }
  const steps=waitSegments(e,index);
  if(!steps.length)return;
  const chain=add(info,"div",undefined,"causes");
  add(chain,"b","대기 구간 분석");
  for(const [prior,lo,hi,reason] of steps){
    const owner=prior.core==null&&prior.peer!=null?" C"+prior.peer:"";
    const button=add(chain,"button","#"+prior.event_id+" "+(reason||key(prior)+owner)+" · "+fmt(hi-lo)+" cy");
    button.title=fmt(lo)+" → "+fmt(hi)+"  "+prior.opcode;
    button.onclick=()=>jump(prior);
  }
}

function renderTimeline(d,lanes,peIssues){
  const p=d.profile, total=p.total_cycles;
  const core=el("core"), work=el("work"), chart=el("chart"), info=el("info"), scroll=el("scroll");
  const events=new Map();
  for(const e of d.events){
    if(!events.has(key(e)))events.set(key(e),[]);
    events.get(key(e)).push(e);
  }
  // Preserve aggregate VPU utilization in the report. Assign overlapping
  // instructions to separate display rows even within one pipelined unit.
  const tracks=lanes.flatMap(lane=>{
    if(lane.resource!=="VPU"||!d.vpuPipelining)return [lane];
    const rows=[];
    for(const e of events.get(key(lane))||[]){
      const unit=e.execution_unit||"VPU";
      let row=rows.find(r=>r.unit===unit&&r.end<=e.start_cycle);
      if(!row){
        const index=rows.filter(r=>r.unit===unit).length+1;
        row={...lane,unit,title:unit+(index>1?"·"+index:""),items:[],busy_cycles:0};
        rows.push(row);
      }
      row.items.push(e);
      row.end=e.end_cycle;
      row.busy_cycles+=e.end_cycle-e.start_cycle;
    }
    return rows;
  });
  const tiled=d.events.some(e=>e.tile);
  option(core,"모든 코어","all");
  if(lanes.some(r=>r.core===null))option(core,"공유 자원","shared");
  for(const c of p.cores)option(core,"코어 "+c.core,String(c.core));
  option(work,tiled?"전체 타일":"전체 블록","all");
  const seen=new Set();
  for(const e of d.events){
    const t=tag(e);
    if(t!==undefined&&!seen.has(t)){
      seen.add(t);
      option(work,tiled?"타일 ("+t+")":"블록 "+t,t);
    }
  }
  for(const name of order.filter(n=>lanes.some(r=>kind(r.resource)===n))){
    const item=add(el("legend"),"span");
    add(item,"i",undefined,"dot").style.background=color(name);
    add(item,"span",name==="CTRL"?"대기":name);
  }
  let zoom=1,selected=null,onlyPath=false;
  const index=new Map(d.events.map(e=>[e.event_id,e]));
  function jump(e){
    selected=e;
    core.value=work.value="all";
    render();
    const bar=chart.querySelector(".selected");
    (bar||info).scrollIntoView({block:"center",inline:"center"});
  }
  const pathIds=renderPath(p,index,jump);
  const pathButton=el("highlightPath");
  pathButton.onclick=()=>{
    onlyPath=!onlyPath;
    pathButton.setAttribute("aria-pressed",String(onlyPath));
    selected=null;
    render();
  };
  const search=el("search");
  const opName=e=>e.instruction||e.opcode;
  const operations=new Map();
  for(const e of d.events){
    const name=opName(e);
    if(!operations.has(name))operations.set(name,{name,count:0,busy:0,queue:0,stall:0,bytes:0});
    const op=operations.get(name);
    op.count++;
    op.busy+=e.end_cycle-e.start_cycle;
    op.queue+=e.start_cycle-e.issue_cycle;
    op.stall+=e.bank_stall_cycles;
    op.bytes+=e.nbytes;
  }
  const ranked=Array.from(operations.values()).sort((a,b)=>b.busy-a.busy);
  let highlighted=null;
  function showOps(){
    const query=search.value.trim().toLowerCase();
    const visible=ranked.filter(op=>op.name.toLowerCase().includes(query));
    el("opcodes").replaceChildren();
    table("opcodes",["명령","횟수","총 점유 (cycles)","평균 점유","대기열","뱅크 지연","전송 (B)"],
      visible.map(o=>[o.name,o.count,o.busy,(o.busy/o.count).toFixed(1),o.queue,o.stall,o.bytes]));
    if(!visible.length)add(el("opcodes"),"p","일치하는 명령이 없습니다.");
    el("opcodes").querySelectorAll("tr:has(td)").forEach((row,i)=>{
      const op=visible[i];
      row.style.setProperty("--share",pct(op.busy/Math.max(1,ranked[0].busy)));
      row.classList.toggle("selected",highlighted===op.name);
      row.tabIndex=0;
      row.onkeydown=event=>{if(event.key==="Enter")row.click()};
      row.onclick=()=>{
        highlighted=highlighted===op.name?null:op.name;
        selected=null;
        showOps();
        render();
        el("trace").scrollIntoView({block:"nearest"});
      };
    });
  }
  search.oninput=showOps;
  showOps();

  function detail(e){
    info.replaceChildren();
    if(!e){
      add(info,"strong","실행 구간을 선택하세요");
      add(info,"div","막대를 클릭하면 발행과 결과 준비 시각, 대기 및 전송량을 확인할 수 있습니다. 소요 시간이 0인 이벤트는 막대에서 생략합니다.");
      return;
    }
    const context=[key(e),e.opcode];
    if(e.execution_unit){
      context.push("실행 유닛 "+e.execution_unit);
      const unit=d.vpuUnits?.[e.execution_unit];
      if(unit)context.push(unit.width+"레인 × "+unit.count+"개","지연 "+unit.latency+" cy",
                           "발행 간격 "+unit.initiation_interval+" cy");
    }
    if(e.event_id)context.unshift("#"+e.event_id);
    if(pathIds.has(e.event_id))context.push("임계 경로");
    if(e.tile)context.push("타일 ("+tag(e)+")");
    if(e.block!=null)context.push("블록 "+e.block);
    if(e.bundle!=null)context.push("번들 "+e.bundle);
    if(e.pc!=null)context.push("PC "+e.pc+" "+e.instruction);
    for(const [mode,lo,hi] of e.accesses||[]) context.push(mode+" VMEM [0x"+lo.toString(16)+", 0x"+hi.toString(16)+")");
    if(e.k_tile!=null)context.push("K "+e.k_tile);
    if(e.slot!=null)context.push("입력 슬롯 "+e.slot);
    if(e.output_slot!=null)context.push("출력 슬롯 "+e.output_slot);
    if(e.peer!=null)context.push("연결 코어 "+e.peer);
    add(info,"strong",context.join("  /  "));
    if(e.pe_shape)add(info,"button","PE 배열 보기").onclick=()=>{
      el("peIssue").value=peIssues.indexOf(e);el("peIssue").onchange();el("peTab").click();
    };
    const values=add(info,"div");
    for(const [k,v] of [["요청",e.issue_cycle],[e.resource==="VPU"?"발행":"시작",e.start_cycle],["종료",e.end_cycle],["결과 준비",e.ready_cycle],
      ["점유",e.end_cycle-e.start_cycle],["대기열",e.start_cycle-e.issue_cycle],["뱅크 지연",e.bank_stall_cycles],
      ["전송 B",e.nbytes],["공유 SRAM 읽기 B",e.shared_bytes],["VMEM 재사용 B",e.reused_bytes]]){
      if(v==null)continue;
      const part=add(values,"span",k+" ");add(part,"b",fmt(v));
    }
    if(e.vpu_reordered)add(info,"strong","대기 중인 선행 명령보다 먼저 발행");
    if(e.vpu_forwarded_bytes)add(info,"div","레지스터에서 직접 전달 "+fmt(e.vpu_forwarded_bytes)+" B");
    if(e.vpu_groups?.length||e.sram_transfers?.length){

      const details=add(info,"details");
      add(details,"summary",e.vpu_groups?.length?"VPU 그룹과 사이클별 SRAM 전송":"사이클별 SRAM 전송");
      if(e.vpu_groups?.length){
        const group=add(details,"pre","그룹  읽기 요청  계산 시작  쓰기 요청  준비 완료");
        group.textContent+="\n"+e.vpu_groups.map((row,i)=>[i,...row.map(t=>t+e.start_cycle)].join("      ")).join("\n");
      }
      const transfers=add(details,"pre","사이클  읽기 (B)  쓰기 (B)");
      transfers.textContent+="\n"+e.sram_transfers.map(([t,r,w])=>[t+e.start_cycle,r*4,w*4].join("      ")).join("\n");
    }
    explain(info,e,index,jump);
  }
  function render(){
    chart.replaceChildren();chart.style.width=zoom*100+"%";
    el("zoom").textContent=zoom+"×";
    el("less").disabled=zoom===1;el("more").disabled=zoom===32;
    const top=add(chart,"div",undefined,"row");
    const axis=add(top,"div","자원","axis");
    const readout=add(axis,"span","점유율");
    const scale=add(top,"div",undefined,"scale");
    const width=scale.clientWidth;
    const ticks=Math.min(8*zoom,total);
    for(let i=0;i<ticks;i++){
      const tick=add(scale,"span",fmt(Math.round(total*i/ticks)));
      tick.style.left=i*100/ticks+"%";
      if(!i)tick.style.transform="translateX(6px)";
    }
    let prev;
    for(const lane of tracks){
      if(core.value==="shared"&&lane.core!==null)continue;
      if(core.value!=="all"&&core.value!=="shared"&&lane.core!==null&&String(lane.core)!==core.value)continue;
      const row=add(chart,"div",undefined,prev===lane.core?"row":"row group");
      prev=lane.core;
      const title=add(row,"div",undefined,"lane");
      add(title,"span",label(lane.core));add(title,"b",lane.title||lane.resource);add(title,"em",pct(lane.busy_cycles/total));
      const track=add(row,"div",undefined,"track");
      track.style.backgroundSize=100/ticks+"% 100%";
      for(const e of lane.items||events.get(key(lane))||[]){
        const length=e.end_cycle-e.start_cycle;
        if(!length)continue;
        const dim=(onlyPath&&!pathIds.has(e.event_id))||(highlighted&&opName(e)!==highlighted)||(work.value!=="all"&&tag(e)!==work.value)||
          (lane.core===null&&core.value!=="all"&&core.value!=="shared"&&e.peer!==null&&String(e.peer)!==core.value);
        const text=tag(e)?.replace(" ","")||"";
        const bar=add(track,"button",length/total*width>text.length*7+9?text:"",dim?"bar dim":"bar");
        bar.style.left=100*e.start_cycle/total+"%";
        bar.style.width=100*length/total+"%";
        bar.style.background=color(e.resource);
        bar.title=key(e)+"  "+e.opcode+"  ["+e.start_cycle+", "+e.end_cycle+")  ·  "+length+" cycles";
        bar.setAttribute("aria-label",bar.title);
        bar.onclick=()=>{
          const old=chart.querySelector(".selected");
          if(old)old.classList.remove("selected");
          selected=selected===e?null:e;
          if(selected)bar.classList.add("selected");
          detail(selected);
        };
        if(e===selected)bar.classList.add("selected");
      }
    }
    const cursor=add(chart,"div",undefined,"cursor");
    cursor.hidden=true;
    function hideCursor(){cursor.hidden=true;readout.textContent="점유율"}
    chart.onpointerleave=hideCursor;
    chart.onpointermove=event=>{
      const rect=scale.getBoundingClientRect(), x=event.clientX-rect.left;
      if(x<0||x>=rect.width||event.target.closest(".lane,.axis"))return hideCursor();
      cursor.hidden=false;
      cursor.style.left=scale.offsetLeft+x+"px";
      readout.textContent=fmt(Math.floor(x*total/rect.width))+" cy";
    };
    detail(selected);
  }
  function resize(factor){
    const center=()=>scroll.scrollLeft+(scroll.clientWidth-chart.querySelector(".axis").offsetWidth)/2;
    const anchor=center()/chart.querySelector(".scale").offsetWidth;
    zoom*=factor;render();
    scroll.scrollLeft+=anchor*chart.querySelector(".scale").offsetWidth-center();
  }
  el("more").onclick=()=>resize(2);
  el("less").onclick=()=>resize(.5);
  core.onchange=work.onchange=()=>{selected=null;render()};
  el("reset").onclick=()=>{
    zoom=1;selected=highlighted=null;search.value="";showOps();
    onlyPath=false;pathButton.setAttribute("aria-pressed","false");
    work.value=core.value="all";render();scroll.scrollTo(0,0);
  };
  render();
}

icons(document);
if(live){
  document.querySelector("aside").hidden=false;
  form.onchange=workload;
  form.onreset=()=>queueMicrotask(workload);
  workload();
  form.onsubmit=event=>{event.preventDefault();simulate()};
  simulate();
}else{
  el("status").textContent="오프라인 보고서";
  record(initial);
}
