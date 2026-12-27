(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const {colors,makeScene,draw}=LabDiagram;
  const {limits,defaults}=LabPhysics;
  const tabs=[...document.querySelectorAll('[role=tab]')];
  const modes={
    linear:{
      title:"匀速平移",parameter:"水平速度 v",unit:" c",
      summary:"直连看到的三个顶点，再用重心处的切平面构造第二个三角形。真实曲边位于两者的凸包内。",
      links:[["过去光锥与两个三角形","past_light_cone_3d.html"],["曲边越过包围盒的反例","curved_edge_counterexample.html"],["六点推导 · PDF","output/pdf/six_point_derivation.pdf"]]
    },
    coordinate:{
      title:"直线匀加速",parameter:"坐标加速度 a",
      summary:"直接求三角形进入和离开过去光锥的时刻，取两张极限快照形成六点凸包，再逐像素判断。",
      links:[["两张快照之间漏掉的像素","figures/acceleration_six_points.png"],["如何判断曲边内外","figures/acceleration_inside_test.png"],["过去光锥与加速世界线","coordinate_acceleration_spacetime.html"]]
    },
    proper:{
      title:"恒定固有加速",parameter:"中心固有加速度 a",
      summary:"中心的固有加速度恒定。为保持共动系中的长度，各点的固有加速度随位置改变。",
      links:[["运动模型与几何推导","output/pdf/lightcone-study.pdf"],["五种运动对比","motion-comparison.png"]]
    },
    spin:{
      title:"定轴匀速旋转",parameter:"角速度 ω",unit:"",
      summary:"三角形绕 Y 轴旋转，角速度以每单位时间的弧度计。靠近和远离观察者的点发光时间不同，屏幕上会出现弯曲甚至折叠。",
      links:[["旋转圆弧的候选区域","figures/rotation_arc_candidate_region.png"],["旋转实验与几何推导","output/pdf/lightcone-study.pdf"]]
    },
    combined:{
      title:"平移 + 旋转",parameter:"共动系角速度 ω",unit:"",
      summary:"转轴沿 X 方向以 0.60 c 平移。先在共动系中计算绕 Y 轴旋转的发光事件，再变换到相机系。",
      links:[["光栅化与光追同帧对比","motion-viewer.png"],["五种运动对比","motion-comparison.png"]]
    }
  };
  const eye='<ellipse cx="12" cy="12" rx="9" ry="6"/><circle cx="12" cy="12" r="2.5"/>';
  const hiddenEye='<path d="m4 4 16 16M7 7q-3 1-5 5 5 8 14 5M10 6q8-1 12 6l-2 3"/>';
  const icon=path=>'<svg viewBox="0 0 24 24" aria-hidden="true">'+path+'</svg>';
  const canvas=$("canvas"), stage=canvas.parentElement;
  const initialCamera=()=>({zoom:1,x:0,y:0,yaw:.69,pitch:.73});
  const initialState=mode=>({
    mode,rate:defaults[mode],time:mode==="coordinate" || mode==="proper" ? .6 : 0,
    space:false,candidate:"hull",timeSource:"triangle",
    layers:{surface:true,first:true,second:true,region:true,tracks:true},
    camera:initialCamera()
  });
  const sessions={};
  let state,scene,run=0,last=0,pointer;
  const signed=n=>(n>0?"+":"")+n.toFixed(2);
  const pressed=(id,on)=>$(id).setAttribute("aria-pressed",String(on));
  function paint() {
    draw(canvas,scene,state,state.camera);
    $("scale").textContent=Math.round(state.camera.zoom*100)+"%";
  }
  function slider(el,n,center) {
    el.value=n;
    const p=(n-Number(el.min))/(el.max-el.min)*100;
    el.style.setProperty("--from",Math.min(p,center)+"%");
    el.style.setProperty("--to",Math.max(p,center)+"%");
  }
  function render() {
    const {mode,rate,time,candidate,space}=state;
    slider($("rate"),rate,50);slider($("time"),time,0);
    $("rateValue").textContent=signed(rate)+(modes[mode].unit||"");
    $("timeValue").textContent=signed(time);
    scene=makeScene(state);
    if (mode==="coordinate") {
      if (space) {
        $("interval").textContent="t ∈ ["+scene.interval.map(x=>x.toFixed(2)).join(", ")+"]";
      } else {
        const saved=(100*(1-scene.region.ratio)).toFixed(1);
        $("area").innerHTML=rate===0 ? "加速度为零，两张快照重合。" :
          candidate==="hull" ? "比原矩形少检查约 <strong>"+saved+"%</strong> 的投影面积。" :
          "矩形包含六点凸包，角落也要检查。";
      }
      pressed("triangleTime",state.timeSource==="triangle");
      pressed("sphereTime",state.timeSource==="sphere");
      // Keep the two measured windows separate.  `scene.interval` is the
      // currently selected window, so using it for the comparison would
      // make the sphere mode report its own width as the triangle width.
      const triangleSpan=scene.triangleInterval[1]-scene.triangleInterval[0];
      const sphereSpan=scene.sphereInterval[1]-scene.sphereInterval[0];
      $("timeArea").innerHTML=state.timeSource==="triangle"
        ? "当前时段长度 <strong>"+triangleSpan.toFixed(3)+"</strong>，包围球为 "+sphereSpan.toFixed(3)+"。"
        : "对照时段长度 <strong>"+sphereSpan.toFixed(3)+"</strong>，直接三角形为 "+triangleSpan.toFixed(3)+"。";
      for (const [i,key] of ["first","second"].entries())
        $(key+"Stamp").textContent=rate===0 ? "" : "t = "+scene.times[i].toFixed(2);
    }
    paint();
  }
  function setCandidate(name) {
    state.candidate=name;
    pressed("hull",name==="hull");
    pressed("box",name==="box");
  }
  function layer(key,label,kind="",stamp=false) {
    const button=document.createElement("button");
    button.type="button";
    function refresh() {
      const active=state.layers[key];
      button.setAttribute("aria-pressed",String(active));
      button.innerHTML='<span class="key '+kind+'" style="--key:'+colors[key]+'"></span>'+label+
        (stamp?'<span id="'+key+'Stamp" class="stamp"></span>':'')+icon(active?eye:hiddenEye);
    }
    button.onclick=()=>{
      state.layers[key]=!state.layers[key];
      refresh();render();
    };
    refresh();$("layers").append(button);
  }
  function controls() {
    const {mode,space}=state, config=modes[mode];
    const accel=mode==="coordinate",linear=mode==="linear";
    $("title").textContent=config.title;
    $("summary").textContent=config.summary;
    $("rateLabel").textContent=config.parameter;
    $("low").textContent=$("rate").min=-limits[mode];
    $("rate").max=limits[mode];
    $("high").textContent=signed(limits[mode]);
    $("candidate").hidden=!accel||space;
    $("timeSource").hidden=!accel;
    $("emission").hidden=!accel||!space;
    setCandidate(state.candidate);
    pressed("space",space);pressed("screen",!space);
    $("layers").replaceChildren();
    layer("surface","真实曲边");
    layer("first",accel?"Ⅰ  最左三角形":"直连三个顶点","dashed",accel);
    if (accel||linear) {
      layer("second",accel?"Ⅱ  最右三角形":"切平面三角形","dashed",accel);
      if (!space) layer("region",accel?"候选区域":"六点凸包","fill");
    }
    if (space&&accel) layer("tracks","顶点世界线","dashed");
    $("links").replaceChildren();
    for (const [name,href] of config.links) {
      const link=document.createElement("a");
      link.href=href;link.target="_blank";link.rel="noopener";
      link.innerHTML=name+icon('<path d="M6 18 18 6M7 6h11v11"/>');
      $("links").append(link);
    }
    const touch=matchMedia("(pointer: coarse)").matches;
    $("hint").textContent=(space?"拖动旋转":"拖动平移")+(touch?"":"  ·  滚轮缩放");
    $("note").textContent=(space?"显示 x、y 和相对发光时间 t，省略深度 z。":"坐标以 480 × 480 画面为基准，曲边由采样点连成。")+
      (accel?"快照时间 t 以接收为零点。":"接收时刻与桌面版一致。");
    canvas.setAttribute("aria-label",config.title+(space?"的三维时空图":"的屏幕投影"));
    render();
  }
  function tick(now) {
    const dt=Math.min((now-last)/1000,.1);last=now;
    state.time+=dt*.65;
    if(state.time>2.5) state.time-=5;
    render();
    run=requestAnimationFrame(tick);
  }
  function play(on) {
    cancelAnimationFrame(run);run=0;
    if (on) {last=performance.now();run=requestAnimationFrame(tick)}
    $("play").setAttribute("aria-label",on?"暂停":"播放");
    $("playIcon").toggleAttribute("hidden",on);
    $("pauseIcon").toggleAttribute("hidden",!on);
  }
  function activate() {
    play(false);
    const hash=location.hash.slice(1);
    const mode=Object.hasOwn(modes,hash)?hash:"linear";
    state=sessions[mode]??=initialState(mode);
    document.title=modes[mode].title+" · Relativity Lab";
    for(const tab of tabs) {
      const selected=tab.id==="tab-"+mode;
      tab.tabIndex=selected?0:-1;
      tab.setAttribute("aria-selected",String(selected));
      if(selected) tab.parentElement.scrollLeft=tab.offsetLeft-(tab.parentElement.clientWidth-tab.offsetWidth)/2;
    }
    $("experiment").setAttribute("aria-labelledby","tab-"+mode);
    controls();
  }
  tabs.forEach((tab,i)=>{
    tab.onclick=()=>{location.hash=tab.id.slice(4)};
    tab.onkeydown=e=>{
      const index={ArrowLeft:i-1,ArrowRight:i+1,Home:0,End:tabs.length-1}[e.key];
      if (index==null) return;
      e.preventDefault();
      const next=tabs[(index+tabs.length)%tabs.length];
      next.focus();next.click();
    };
  });
  window.addEventListener("hashchange",activate);
  $("time").oninput=e=>{play(false);state.time=+e.target.value;render()};
  $("rate").oninput=e=>{state.rate=+e.target.value;render()};
  $("play").onclick=()=>play(!run);
  $("reset").onclick=()=>{
    play(false);
    state=sessions[state.mode]=initialState(state.mode);
    controls();
  };
  for (const name of ["box","hull"]) $(name).onclick=()=>{
    setCandidate(name);state.layers.region=true;controls();
  };
  $("triangleTime").onclick=()=>{state.timeSource="triangle";controls()};
  $("sphereTime").onclick=()=>{state.timeSource="sphere";controls()};
  for (const name of ["screen","space"]) $(name).onclick=()=>{
    if (state.space===(name==="space")) return;
    state.space=!state.space;
    state.camera=initialCamera();controls();
  };
  document.addEventListener("keydown",e=>{
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.code==="Space" && !e.target.closest("input,button,a")) {e.preventDefault();play(!run)}
    if (e.code==="KeyH" && state.mode==="coordinate" && !state.space)
      $(state.candidate==="hull"?"box":"hull").click();
  });
  $("save").onclick=()=>{
    const a=document.createElement("a");
    a.download=state.mode+"-"+(state.space?"spacetime":state.mode==="coordinate"?state.candidate:"screen")+".png";
    a.href=canvas.toDataURL("image/png");a.click();
  };
  $("full").hidden=!document.fullscreenEnabled;
  $("full").onclick=()=>document.fullscreenElement?document.exitFullscreen():stage.requestFullscreen();
  document.addEventListener("fullscreenchange",()=>{
    $("full").title=document.fullscreenElement?"退出全屏":"全屏";
    $("full").setAttribute("aria-label",$("full").title);
  });
  $("fit").onclick=()=>{state.camera=initialCamera();paint()};
  function zoom(factor,dx=0,dy=0) {
    const cam=state.camera;
    const z=Math.min(8,Math.max(.4,cam.zoom*factor)), r=z/cam.zoom;
    cam.x=dx-(dx-cam.x)*r;cam.y=dy-(dy-cam.y)*r;
    cam.zoom=z;paint();
  }
  $("in").onclick=()=>zoom(1.2);
  $("out").onclick=()=>zoom(1/1.2);
  $("scale").onclick=()=>zoom(1/state.camera.zoom);
  canvas.onwheel=e=>{
    e.preventDefault();
    zoom(Math.exp(-Math.sign(e.deltaY)*.12),e.offsetX-canvas.clientWidth/2,e.offsetY-canvas.clientHeight/2-6);
  };
  canvas.onpointerdown=e=>{
    if (pointer) return;
    canvas.setPointerCapture(e.pointerId);
    pointer=e;
  };
  canvas.onpointermove=e=>{
    if (e.pointerId!==pointer?.pointerId) return;
    const dx=e.clientX-pointer.clientX,dy=e.clientY-pointer.clientY;
    const cam=state.camera;pointer=e;
    if (state.space) {
      cam.yaw+=dx*.009;
      cam.pitch=Math.max(-1.55,Math.min(1.55,cam.pitch+dy*.009));
    } else {cam.x+=dx;cam.y+=dy}
    paint();
  };
  canvas.onlostpointercapture=e=>{if (pointer?.pointerId===e.pointerId) pointer=null};
  activate();
  new ResizeObserver(paint).observe(canvas);
})();
