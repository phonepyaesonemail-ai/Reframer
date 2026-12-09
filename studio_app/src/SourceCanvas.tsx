import { useRef } from 'react'
import type { PointerEvent, RefObject } from 'react'
import { activeArea, box, clamp, pose, transforms } from './model'
import type { Entry, Plan, Pose, Rect, Track } from './model'
import { current, editNode, go, placement, trackObject, useStudio } from './store'

function nodePosition(p:Pose,area:Rect) {
  return {x:area.x+area.w*p.x,y:area.y+area.h*p.y}
}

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
function panelEntry(entry:Entry,index:number):Entry {
  const panel=index?entry.bottom_panel:entry.top_panel
  return panel?{...entry,...panel,...panel.box,active_rect:panel.active_rect}:entry
}
export function drawSource(canvas:HTMLCanvasElement,video:HTMLVideoElement,plan:Plan,e:Entry|undefined,
                           points:Pose[],tracks:Track[],frame:number,selected:number,
                           previous?:Entry,staged=false) {
  const {ctx,w,h}=surface(canvas), viewport=fit(w,h,plan.width/plan.height)
  if(video.readyState>=2) ctx.drawImage(video,viewport.x,viewport.y,viewport.w,viewport.h)
  const activeRect=activeArea(plan,e&&panelEntry(e,selected)),area=project(activeRect,viewport,plan)
  ctx.setLineDash([4,4]);ctx.strokeStyle='#ffffff50';ctx.strokeRect(area.x,area.y,area.w,area.h);ctx.setLineDash([])
  if (!e) return
  const boxes=points.map((p,i)=>project(box(plan,p,e.mode==='split_stack'?9/8:9/16,panelEntry(e,i)),viewport,plan))
  ctx.fillStyle='#080b12a0';ctx.beginPath();ctx.rect(viewport.x,viewport.y,viewport.w,viewport.h)
  if(boxes.length===1) {ctx.rect(boxes[0].x,boxes[0].y,boxes[0].w,boxes[0].h);ctx.fill('evenodd')}
  if(previous){
    const sid=panelEntry(e,selected).shot_id
    ctx.strokeStyle='#e5edf980';ctx.lineWidth=1.4;ctx.setLineDash([6,4])
    const ghosts=previous.mode==='blur_fit'?[project(activeArea(plan,previous),viewport,plan)]:
      previous.mode==='crop'?[project(box(plan,pose(previous,frame),9/16,previous),viewport,plan)]:
      [0,1].flatMap(i=>{
        const prior=panelEntry(previous,i)
        if(prior.shot_id!==sid)return []
        const point=previous.split_kind==='cross_shot'?pose(prior,frame):i?previous.bottom_box:previous.top_box
        return point?[project(box(plan,point,9/8,prior),viewport,plan)]:[]
      })
    for(const r of ghosts)ctx.strokeRect(r.x,r.y,r.w,r.h)
    ctx.setLineDash([]);ctx.lineWidth=1
  }
  if(staged && e.mode==='blur_fit'){
    ctx.strokeStyle='#00d4ff';ctx.lineWidth=2;ctx.strokeRect(area.x,area.y,area.w,area.h);ctx.lineWidth=1
  }
  if(tracks.length) {
    const nearest=new Map<number,Track>()
    tracks.forEach((d,i)=>{if(Math.abs(d.frame-frame)<=1) nearest.set((d as Track & {id?:number}).id??i,d)})
    ctx.font='10px monospace';ctx.strokeStyle='#10b981';ctx.fillStyle='#b1f8db'
    for(const d of nearest.values()) {
      const r=project({x:activeRect.x+(d.x-d.w/2)*activeRect.w,y:activeRect.y+(d.y-d.h/2)*activeRect.h,
        w:d.w*activeRect.w,h:d.h*activeRect.h},viewport,plan)
      ctx.strokeRect(r.x,r.y,r.w,r.h)
      ctx.fillText(`${d.cast_id??'Face'}  D${Math.round((d.depth_foreground_score??0)*100)} S${Math.round((d.sharpness_score??0)*100)}`,r.x,r.y-4)
    }
  }
  const active=useStudio.getState().draft
  if(active) {
    ctx.strokeStyle='#00d4ff45';ctx.setLineDash([3,5])
    for(const t of [.25,.5,.75]) {
      ctx.beginPath();ctx.moveTo(area.x+t*area.w,area.y);ctx.lineTo(area.x+t*area.w,area.y+area.h);ctx.stroke()
    }
    ctx.setLineDash([])
  }
  boxes.forEach((r,i)=>{
    if(e.split_kind==='cross_shot'&&i!==selected)return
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
  if(e.mode==='crop' && e.keyframes?.length && useStudio.getState().motionTrail) {
    const nodes=e.keyframes.map(k=>nodePosition(active?.node===k.t_norm?active.point:k,area))
    ctx.strokeStyle='#fbbf24';ctx.lineWidth=1.6;ctx.beginPath()
    nodes.forEach((p,i)=>i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y));ctx.stroke()
    ctx.lineWidth=1
    nodes.forEach((p,i)=>{
      const key=e.keyframes![i], now=Math.abs(e.start+key.t_norm*(e.end-e.start)-frame)<.51
      ctx.fillStyle=now?'#fff0b9':'#fbbf24'
      ctx.beginPath();ctx.arc(p.x,p.y,now?4.5:2.7,0,2*Math.PI);ctx.fill()
    })
  }
}

export default function SourceCanvas({canvas}:{canvas:RefObject<HTMLCanvasElement>}) {
  const drag=useRef<{index:number;point:Pose;start:{x:number;y:number};resize:boolean;distance:number;center:{x:number;y:number};node?:number}>()
  const trackMode=useStudio(s=>s.trackMode),working=useStudio(s=>s.working),trackHint=useStudio(s=>s.trackHint)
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
    if(!e || s.working || s.aiPreview)return
    const area=project(activeArea(p,panelEntry(e,s.boxIndex)),f,p)
    if(s.trackMode) {
      if(x>=area.x&&x<=area.x+area.w&&y>=area.y&&y<=area.y+area.h) {
        void trackObject((x-area.x)/area.w,(y-area.y)/area.h)
      }
      return
    }
    if(e.mode==='blur_fit')return
    if(s.motionTrail&&e.mode==='crop') {
      let nearest=9
      let match=e.keyframes?.find(k=>Math.abs(e.start+k.t_norm*(e.end-e.start)-s.frame)<.51 &&
        Math.hypot(nodePosition(k,area).x-x,nodePosition(k,area).y-y)<9)
      if(!match)for(const k of e.keyframes??[]) {
        const p=nodePosition(k,area), distance=Math.hypot(p.x-x,p.y-y)
        if(distance<nearest){nearest=distance;match=k}
      }
      if(match) {
        go(e.start+match.t_norm*(e.end-e.start))
        useStudio.setState({playing:false})
        ev.currentTarget.setPointerCapture(ev.pointerId)
        drag.current={index:0,point:match,start:{x,y},resize:false,distance:0,
          center:nodePosition(match,area),node:match.t_norm}
        return
      }
    }
    const points=transforms(e,s.frame)
    const boxes=points.map((point,i)=>project(box(p,point,e.mode==='split_stack'?9/8:9/16,panelEntry(e,i)),f,p))
    const distances=boxes.map(b=>Math.hypot(x-(b.x+b.w/2),y-(b.y+b.h/2)))
    const preferred=boxes[s.boxIndex]
    const corner=(b:Rect)=>Math.min(...[b.x,b.x+b.w].flatMap(px=>[b.y,b.y+b.h].map(py=>Math.hypot(x-px,y-py))))
    let index=distances.indexOf(Math.min(...distances))
    if(e.split_kind==='cross_shot')index=s.boxIndex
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
      const entry=current(v.s)
      const area=project(activeArea(p,entry&&panelEntry(entry,d.index)),f,p)
      const suggested=d.point.x+(x-d.start.x)/area.w
      const snap=[.25,.5,.75].find(t=>Math.abs(t-suggested)<.013)
      point={...d.point,x:snap??suggested,y:d.point.y+(y-d.start.y)/area.h}
    }
    if(final && Math.hypot(x-d.start.x,y-d.start.y)<1) useStudio.setState({draft:undefined})
    else if(d.node!==undefined) {
      if(final)editNode(d.node,point)
      else {
        const entry=current(v.s)
        if(entry)useStudio.setState({draft:{id:entry.id,index:0,point,node:d.node}})
      }
    }
    else placement(point,d.index,!final)
    if(final)drag.current=undefined
  }
  return <div className="source-surface">
    <canvas aria-label="Source framing canvas" ref={canvas} className={trackMode?'tracking-cursor':''} onPointerDown={down}
      onPointerMove={e=>move(e)} onPointerUp={e=>move(e,true)} onPointerCancel={()=>{drag.current=undefined;useStudio.setState({draft:undefined})}} />
    {(trackMode||working==='Tracking object…')&&<div className="track-hint" role="status">
      {working?<><i/>{working}</>:trackHint??'Choose the object in the source frame'}
    </div>}
  </div>
}
