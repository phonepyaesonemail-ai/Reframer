import { useRef } from 'react'
import type { PointerEvent, RefObject } from 'react'
import { box, clamp, transforms } from './model'
import type { Entry, Plan, Pose, Rect, Track } from './model'
import { current, placement, useStudio } from './store'

export function surface(canvas: HTMLCanvasElement) {
  const dpr=window.devicePixelRatio||1, w=canvas.clientWidth, h=canvas.clientHeight
  if (canvas.width!==Math.round(w*dpr) || canvas.height!==Math.round(h*dpr)) {
    canvas.width=Math.round(w*dpr); canvas.height=Math.round(h*dpr)
  }
  const ctx=canvas.getContext('2d')!
  ctx.setTransform(dpr,0,0,dpr,0,0)
  ctx.clearRect(0,0,w,h)
  return {ctx,w,h}
}
export function fit(w:number,h:number,aspect:number): Rect {
  const width=Math.min(w,h*aspect),height=width/aspect
  return {x:(w-width)/2,y:(h-height)/2,w:width,h:height}
}
function project(r:Rect,f:Rect,plan:Plan):Rect {
  return { x:f.x+r.x/plan.width*f.w, y:f.y+r.y/plan.height*f.h,
    w:r.w/plan.width*f.w, h:r.h/plan.height*f.h }
}
export function drawSource(canvas:HTMLCanvasElement,video:HTMLVideoElement,plan:Plan,e:Entry|undefined,
                           points:Pose[],tracks:Track[],frame:number,selected:number) {
  const {ctx,w,h}=surface(canvas), viewport=fit(w,h,plan.width/plan.height)
  if(video.readyState>=2) ctx.drawImage(video,viewport.x,viewport.y,viewport.w,viewport.h)
  const area=project({x:0,y:plan.active_y,w:plan.width,h:plan.active_h},viewport,plan)
  ctx.setLineDash([4,4]);ctx.strokeStyle='#ffffff50';ctx.strokeRect(area.x,area.y,area.w,area.h);ctx.setLineDash([])
  if (!e || !points.length) return
  const boxes=points.map(p=>project(box(plan,p,e.mode==='split_stack'?9/8:9/16),viewport,plan))
  ctx.fillStyle='#080b12a0';ctx.beginPath();ctx.rect(viewport.x,viewport.y,viewport.w,viewport.h)
  if(boxes.length===1) {ctx.rect(boxes[0].x,boxes[0].y,boxes[0].w,boxes[0].h);ctx.fill('evenodd')}
  if(tracks.length) {
    const nearest=new Map<number,Track>()
    tracks.forEach((d,i)=>{if(Math.abs(d.frame-frame)<=1) nearest.set((d as Track & {id?:number}).id??i,d)})
    ctx.font='10px monospace';ctx.strokeStyle='#10b981';ctx.fillStyle='#b1f8db'
    for(const d of nearest.values()) {
      const r=project({x:(d.x-d.w/2)*plan.width,y:plan.active_y+(d.y-d.h/2)*plan.active_h,w:d.w*plan.width,h:d.h*plan.active_h},viewport,plan)
      ctx.strokeRect(r.x,r.y,r.w,r.h)
      ctx.fillText(`${d.cast_id??'Face'}  D${Math.round((d.depth_foreground_score??0)*100)} S${Math.round((d.sharpness_score??0)*100)}`,r.x,r.y-4)
    }
  }
  const active=useStudio.getState().draft
  if(active) {
    ctx.strokeStyle='#00d4ff45';ctx.setLineDash([3,5])
    for(const t of [.25,.5,.75]) {
      ctx.beginPath();ctx.moveTo(viewport.x+t*viewport.w,area.y);ctx.lineTo(viewport.x+t*viewport.w,area.y+area.h);ctx.stroke()
    }
    ctx.setLineDash([])
  }
  boxes.forEach((r,i)=>{
    const color=i?'#af8cff':'#00d4ff'
    ctx.strokeStyle=color;ctx.lineWidth=i===selected?1.8:1;ctx.strokeRect(r.x,r.y,r.w,r.h)
    ctx.lineWidth=1;ctx.strokeStyle=i?'#af8cff60':'#00d4ff60'
    for(const t of [1/3,2/3]) {
      ctx.beginPath(); ctx.moveTo(r.x+t*r.w,r.y);ctx.lineTo(r.x+t*r.w,r.y+r.h)
      ctx.moveTo(r.x,r.y+t*r.h);ctx.lineTo(r.x+r.w,r.y+t*r.h);ctx.stroke()
    }
    ctx.fillStyle=color
    for(const x of [r.x,r.x+r.w]) for(const y of [r.y,r.y+r.h]) ctx.fillRect(x-2.5,y-2.5,5,5)
    if(boxes.length===2) {ctx.font='bold 10px sans-serif';ctx.fillText(i?'BOTTOM (B)':'TOP (A)',r.x+6,r.y+15)}
  })
}

export default function SourceCanvas({canvas}:{canvas:RefObject<HTMLCanvasElement>}) {
  const drag=useRef<{index:number;point:Pose;start:{x:number;y:number};resize:boolean;distance:number;center:{x:number;y:number}}>()
  const locate=(ev:PointerEvent<HTMLCanvasElement>)=>{
    const r=ev.currentTarget.getBoundingClientRect()
    const s=useStudio.getState(),p=s.project?.plan
    if(!p) return
    return {s,p,f:fit(r.width,r.height,p.width/p.height),x:ev.clientX-r.x,y:ev.clientY-r.y}
  }
  function down(ev:PointerEvent<HTMLCanvasElement>) {
    const found=locate(ev)
    if(!found || ev.button!==0)return
    const {s,p,f,x,y}=found,e=current(s)
    if(!e || e.mode==='blur_fit')return
    const points=transforms(e,s.frame)
    const boxes=points.map(point=>project(box(p,point,e.mode==='split_stack'?9/8:9/16),f,p))
    const distances=boxes.map(b=>Math.hypot(x-(b.x+b.w/2),y-(b.y+b.h/2)))
    const preferred=boxes[s.boxIndex]
    const corner=(b:Rect)=>Math.min(...[b.x,b.x+b.w].flatMap(px=>[b.y,b.y+b.h].map(py=>Math.hypot(x-px,y-py))))
    let index=distances.indexOf(Math.min(...distances))
    if(preferred && corner(preferred)<11)index=s.boxIndex
    const b=boxes[index], center={x:b.x+b.w/2,y:b.y+b.h/2}
    ev.currentTarget.setPointerCapture(ev.pointerId)
    useStudio.setState({boxIndex:index,playing:false})
    drag.current={index,point:points[index],start:{x,y},resize:corner(b)<11,distance:Math.max(1,distances[index]),center}
  }
  function move(ev:PointerEvent<HTMLCanvasElement>,final=false) {
    const d=drag.current,v=locate(ev)
    if(!d||!v)return
    const {p,f,x,y}=v
    let point:Pose
    if(d.resize)point={...d.point,zoom:clamp(d.point.zoom*d.distance/Math.max(1,Math.hypot(x-d.center.x,y-d.center.y)),1,1.4)}
    else {
      const suggested=d.point.x+(x-d.start.x)/f.w
      const snap=[.25,.5,.75].find(t=>Math.abs(t-suggested)<.013)
      point={...d.point,x:snap??suggested,y:d.point.y+(y-d.start.y)/(f.h*p.active_h/p.height)}
    }
    if(final && Math.hypot(x-d.start.x,y-d.start.y)<1) useStudio.setState({draft:undefined})
    else placement(point,d.index,!final)
    if(final)drag.current=undefined
  }
  return <canvas aria-label="Source framing canvas" ref={canvas} onPointerDown={down}
    onPointerMove={e=>move(e)} onPointerUp={e=>move(e,true)} onPointerCancel={()=>{drag.current=undefined;useStudio.setState({draft:undefined})}} />
}
