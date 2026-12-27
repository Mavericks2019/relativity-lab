// The browser diagram samples the original triangle in material space.
// The desktop shaders perform full per-pixel intersection and GPU timings.
const LabDiagram = (() => {
  "use strict";
  const {vertices, distance: D, fov} = LabPhysics;
  const colors = {surface:"#52efcf", first:"#85abff", second:"#ffbb65", region:"#c0b4ff", tracks:"#b6c9ea"};
  const mix = (a,b,f) => a.map((v,i) => v + (b[i]-v)*f);
  const linspace = (n,fn) => Array.from({length:n+1},(_,i) => fn(i/n));
  const flat = ([x,y,z]) => [D*x/z,-D*y/z];
  const bounds = points => {
    const x=points.map(p=>p[0]), y=points.map(p=>p[1]);
    return [Math.min(...x),Math.min(...y),Math.max(...x),Math.max(...y)];
  };
  function hull(points) {
    const sorted=points.slice().sort((a,b)=>a[0]-b[0] || a[1]-b[1]);
    function chain(list) {
      const out=[];
      for (const p of list) {
        while (out.length>1) {
          const a=out.at(-2), b=out.at(-1);
          if ((b[0]-a[0])*(p[1]-a[1]) > (b[1]-a[1])*(p[0]-a[0])) break;
          out.pop();
        }
        out.push(p);
      }
      return out.slice(0,-1);
    }
    return chain(sorted).concat(chain(sorted.reverse()));
  }
  function regions(pair) {
    const points=pair.flat().map(flat);
    const [l,t,r,b]=bounds(points);
    const outline=hull(points);
    const twice=outline.reduce((sum,[x,y],i) => {
      const [u,v]=outline[(i+1)%outline.length];
      return sum + x*v-y*u;
    },0);
    return {hull:outline,box:[[l,t],[r,t],[r,b],[l,b]],ratio:Math.abs(twice)/(2*(r-l)*(b-t))};
  }
  // Relative time t = 0 at reception. Only the display origin is shifted by D.
  // Snapshots share an epoch. Linear support points use the tangent delay.
  function makeScene(state) {
    const {mode,rate,time}=state, T=D+time;
    const model=LabPhysics.makeModel(mode,rate,time,{timeSource:state.timeSource});
    const event=p=>[p[0],p[1],p[2],D-Math.hypot(...p)];
    const sample=q=>event(model.emit(q));
    const points=vertices.map(sample);
    let pair;
    if (model.times) {
      pair=model.bounds.map((tri,k)=>tri.map(p=>[...p,model.times[k]-time]));
    } else if (model.bounds) {
      const m=model.emit(vertices.reduce((s,p)=>s.map((v,j)=>v+p[j]/3),[0,0,0]));
      const den=Math.hypot(...m)+rate*m[0];
      pair=[points,model.bounds[1].map((p,i)=>{
        const [x,y]=vertices[i];
        const s=((rate*T+x*Math.sqrt(1-rate*rate))*m[0]+y*m[1]+D*m[2])/den;
        return [...p,D-s];
      })];
    } else pair=[points];
    const tracks=mode==="coordinate" ? vertices.map(([x,y]) => linspace(64,f=>{
      const [lo,hi]=model.interval, u=lo+f*(hi-lo);
      return [x+rate*u*u/2,y,D,u-time];
    })) : [];
    // All grid curves, including the outermost three, use independent light times.
    const grid=[], edge=[];
    vertices.forEach((a,i)=>{
      const b=vertices[(i+1)%3], c=vertices[(i+2)%3];
      edge.push(...linspace(100,f=>sample(mix(a,b,f))));
      for (let j=1;j<12;j++) {
        const from=mix(a,c,j/12), to=mix(b,c,j/12);
        grid.push(linspace(24,f=>sample(mix(from,to,f))));
      }
    });
    // The projection can fold, especially for a nearly edge-on rotor. A
    // single closed edge path would cancel the doubly covered part.
    const rows=[];
    if (mode==="spin" || mode==="combined" || state.space) {
      const [a,b,c]=vertices, n=36;
      for(let j=0;j<n;j++) {
        const left=mix(a,c,j/n),right=mix(b,c,j/n);
        rows.push(linspace(n-j,f=>sample(mix(left,right,f))));
      }
      rows.push([points[2]]);
    }
    return {pair,tracks,edge,grid,points,rows,times:model.times?.map(u=>u-T),
            interval:model.interval?.map(u=>u-T),
            triangleInterval:model.triangleInterval?.map(u=>u-T),
            sphereInterval:model.sphereInterval?.map(u=>u-T),
            region:model.bounds && regions(pair)};
  }

  function draw(canvas,scene,state,camera) {
    const {x,y,zoom,yaw,pitch}=camera, {layers,space,mode}=state;
    const {clientWidth:w,clientHeight:h}=canvas;
    if (!w || !h) return;
    const dpi=Math.min(window.devicePixelRatio||1,2);
    if (canvas.width!==Math.round(w*dpi) || canvas.height!==Math.round(h*dpi)) {
      canvas.width=Math.round(w*dpi);canvas.height=Math.round(h*dpi);
    }
    const ctx=canvas.getContext("2d");
    ctx.setTransform(dpi,0,0,dpi,0,0);
    const midX=w/2+x, midY=h/2+y+6;
    const co=Math.cos(yaw),si=Math.sin(yaw),s=Math.sin(pitch),c=Math.cos(pitch);
    const view=space ? ([x,y,z,t])=>[co*x+si*y, -c*t-s*(co*y-si*x)] : flat;
    const all=scene.edge.concat(scene.rows.flat(),scene.pair.flat(),space ? scene.tracks.flat() : []).map(view);
    const [l,t,r,b]=bounds(all);
    // Keep a fixed scale while playing, only zoom out if the geometry outgrows it.
    const diameter=2*D*Math.tan(Math.PI*fov/360);
    const padding=w<500 ? 38 : 66;
    const frameScale=Math.min((w-padding)/Math.max(r-l,diameter),(h-134)/Math.max(b-t,3.22));
    const scale=zoom*frameScale;
    // Leave the camera fixed during translation until an edge would leave the frame.
    const clamp=(n,lo,hi)=>Math.max(lo,Math.min(n,hi));
    const pan=!space ? clamp(0,-(w-padding)/2/frameScale-l,(w-padding)/2/frameScale-r) : 0;
    const ox=midX+(!space ? pan : -(l+r)/2)*scale,oy=midY-(t+b)*scale/2;
    const px=([a,b])=>[ox+a*scale,oy+b*scale];
    const project=p=>px(view(p));
    function stroke(list,color,width=1,dash=[],close=false,fill=null) {
      ctx.beginPath();
      for (const p of list) ctx.lineTo(...p);
      if (close) ctx.closePath();
      if (fill) {ctx.fillStyle=fill;ctx.fill()}
      if (!color) return;
      ctx.lineWidth=width;ctx.strokeStyle=color;ctx.setLineDash(dash);ctx.stroke();
    }
    function dot([x,y],col,radius=4) {
      ctx.beginPath();ctx.arc(x,y,radius,0,Math.PI*2);
      ctx.fillStyle=col;ctx.fill();ctx.lineWidth=1.5;ctx.strokeStyle="#0c1623";ctx.setLineDash([]);ctx.stroke();
    }
    function label(x,y,str,col,align="center",size=12) {
      ctx.font=size+'px "Segoe UI", "Microsoft YaHei", sans-serif';
      ctx.fillStyle=col;ctx.textAlign=align;ctx.textBaseline="middle";ctx.fillText(str,x,y);
    }
    const sky=ctx.createRadialGradient(w*.49,h*.46,0,w*.49,h*.46,Math.max(w,h)*.7);
    sky.addColorStop(0,"#14273a");sky.addColorStop(1,"#0b1420");
    ctx.fillStyle=sky;ctx.fillRect(0,0,w,h);
    ctx.lineJoin="round";ctx.lineCap="round";
    if (!space) {
      // Tick labels use the original 480 x 480 viewport, even when zoomed.
      let step=40;
      while (step*scale*diameter/480 < 48) step*=2;
      while (step*scale*diameter/480 > 125) step/=2;
      for (const vertical of [true,false]) {
        const sign=vertical ? 1 : -1, offset=vertical ? ox : oy, extent=vertical?w:h;
        const gap=step*scale*diameter/480/4;
        for(let n=Math.ceil(-offset/gap); n<=(extent-offset)/gap; n++) {
          const j=offset+n*gap;
          const line=vertical ? [[j,0],[j,h]] : [[0,j],[w,j]];
          stroke(line, !n ? "#384e64" : n%4 ? "#8ebfff09" : "#8ebfff15");
          if (n%4===0 && j>32 && j<extent-24 && (vertical || j>76 && j<h-62)) {
            const value=240+sign*n*step/4;
            if (vertical && j>Math.min(280,w-160) && j<w-155) label(j,29,value,"#7088a0");
            if (!vertical) label(25,j,value,"#7088a0");
          }
        }
      }
    } else {
      const floor=Math.min(...scene.tracks.flat().concat(scene.edge,scene.pair.flat()).map(p=>p[3]))-.28;
      for (let n=-10;n<=10;n++) {
        const i=n*.4;
        stroke([[i,-4,D,floor],[i,4,D,floor]].map(project),n===0?"#476079":"#26394d");
        stroke([[-4,i,D,floor],[4,i,D,floor]].map(project),n===0?"#476079":"#26394d");
      }
      const anchor=[54,h-96],o=view([0,0,0,0]);
      for (const [v,name,col] of [[[1,0,0,0],"x","#ffab86"],[[0,1,0,0],"y","#8cb4ff"],[[0,0,0,1],"t","#57ead1"]]) {
        const vec=view(v);
        const off=k=>anchor.map((a,i)=>a+k*(vec[i]-o[i]));
        stroke([anchor,off(30)],col,1.8);label(...off(43),name,col);
      }
    }

    if (!space && scene.region && layers.region) {
      const region=scene.region[state.candidate].map(px);
      stroke(region,colors.region,1.65,[4,4],true,"#ac94ff1e");
      // Hatch the candidate so any area left outside the real surface is visible.
      ctx.save();ctx.clip();
      for(let i=-h;i<w;i+=10) stroke([[i,h],[i+h,0]],"#c2afff24");
      ctx.restore();
    }
    if (space && layers.tracks) for (const path of scene.tracks)
      stroke(path.map(project),colors.tracks+"ad",1.4,[4,5]);
    const outlines=scene.pair.map(tri=>tri.map(project));
    if (layers.surface) {
      const path=scene.edge.map(project);
      const fill=ctx.createLinearGradient(ox-scale,oy+scale,ox+scale,oy-scale);
      fill.addColorStop(0,"#0f575e");fill.addColorStop(.6,"#117d79");fill.addColorStop(1,"#12a998");
      if (scene.rows.length) {
        // Consistent screen winding makes the nonzero fill rule draw the
        // union of the sampled faces without seams on shared edges.
        ctx.beginPath();
        function face(a,b,c) {
          if ((b[0]-a[0])*(c[1]-a[1]) < (b[1]-a[1])*(c[0]-a[0])) [b,c]=[c,b];
          ctx.moveTo(...a);ctx.lineTo(...b);ctx.lineTo(...c);ctx.closePath();
        }
        let prev=scene.rows[0].map(project);
        for (const line of scene.rows.slice(1)) {
          const row=line.map(project);
          for(let j=0;j<row.length;j++) {
            face(prev[j],prev[j+1],row[j]);
            if (j>0) face(row[j-1],row[j],prev[j]);
          }
          prev=row;
        }
        ctx.fillStyle=fill;ctx.fill();
      } else stroke(path,null,1,[],true,fill);
      for(const points of scene.grid) stroke(points.map(project),"#73fbe54a",1);
      stroke(path,colors.surface,2.4,[],true);
    }
    outlines.forEach((points,i)=>{
      const key=i?"second":"first";
      if (!layers[key]) return;
      const col=colors[key];
      stroke(points,col,2.1,i?[8,5]:[5,4],true,space ? col+"18" : null);
      for(const p of points) dot(p,col,5.3);
    });
    if (layers.surface) for(const p of scene.points) dot(project(p),colors.surface,3.7);
    // Label the top corners on opposite sides to keep coincident positions readable.
    if (!space && scene.pair.length===2 && state.rate!==0) {
      const order=outlines[0][1][0]<=outlines[1][1][0] ? 1 : -1;
      for(let i=0;i<2;i++) {
        const key=i?"second":"first";
        if (!layers[key]) continue;
        const [x,y]=outlines[i][1], dir=(i?1:-1)*order;
        const name=mode==="coordinate" ? (i?"最右快照":"最左快照") : (i?"切平面三角形":"直连顶点");
        const room=dir>0?w-x:x;
        const col=colors[key];
        if (room>144 && y>63 && w>520) {
          const dy=dir>0 ? -10 : 17;
          stroke([[x,y],[x+dir*21,y+dy],[x+dir*46,y+dy]],col,1.3);
          label(x+dir*54,y+dy,name,col,dir>0?"left":"right",14);
        } else if (room>12 && y>83) {
          label(x+dir*8,y-12,i?"Ⅱ":"Ⅰ",col,"center",15);
        }
      }
    }
    if (layers.surface && !space && scene.pair.length===1) {
      scene.points.forEach((p,i)=>{
        const [x,y]=project(p);
        label(x,y+(i===1?-16:18),"P"+(i+1),colors.surface,"center",14);
      });
    }
  }
  return {colors,makeScene,draw};
})();
