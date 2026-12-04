import { useEffect, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, DiamondPlus, Maximize, Scissors } from 'lucide-react'
import { api, clamp, timecode, words } from './model'
import { current, go, keyframe, navigate, split, useStudio } from './store'
import { surface } from './SourceCanvas'

type Waveform = { hz:number; peaks:number[] }
const gutter=82
export default function TimelinePanel() {
  const canvas=useRef<HTMLCanvasElement>(null)
  const view=useRef({start:0,span:1}),drag=useRef(false)
  const project=useStudio(s=>s.project),ready=useStudio(s=>s.media?.waveform)
  const [zoom,setZoom]=useState(1),wave=useRef<Waveform>({hz:25,peaks:[]}),invalidate=useRef(()=>{})
  const total=project?.plan.source_frames??(project?project.plan.first+project.plan.frames:1)
  useEffect(()=>{
    if(ready==='ready'&&project)void api<Waveform>(project.waveform_url).then(w=>{wave.current=w;invalidate.current()})
  },[ready,project])
  useEffect(()=>{view.current={start:0,span:total};invalidate.current()},[total])
  useEffect(()=>{
    if(!canvas.current||!project)return
    const element=canvas.current
    let pending=0
    const draw=()=>{
      pending=0
      const {ctx,w,h}=surface(element),s=useStudio.getState(),{start,span}=view.current,stop=start+span
      if(w<=gutter||h<30)return
      const usable=w-gutter, scale=usable/span, x=(frame:number)=>gutter+(frame-start)*scale
      const waveTop=Math.min(106,h*.58),middle=(waveTop+h)/2
      ctx.fillStyle='#0d1017';ctx.fillRect(0,0,w,h)
      ctx.fillStyle='#151925';ctx.fillRect(0,0,w,25)
      const candidates=[1,2,5,10,15,30,60,120,300,600,1800]
      const seconds=candidates.find(i=>i*project.fps*scale>=73)??3600
      const step=Math.max(1,Math.round(seconds*project.fps))
      ctx.strokeStyle='#303748';ctx.fillStyle='#a4afc2';ctx.font='10px monospace'
      for(let frame=Math.ceil(start/step)*step;frame<=stop;frame+=step){
        const left=x(frame)
        ctx.beginPath();ctx.moveTo(left,16);ctx.lineTo(left,h);ctx.stroke()
        ctx.fillText(timecode(frame,project.fps),left+4,13)
      }
      ctx.save();ctx.beginPath();ctx.rect(gutter,25,usable,h-25);ctx.clip()
      for(const [i,e] of s.entries.entries()){
        if(e.end<start||e.start>stop)continue
        const left=x(e.start),width=Math.max(1,(e.end+1-e.start)*scale-1),height=waveTop-33
        const color=e.mode==='split_stack'?'#124047':e.mode==='blur_fit'?'#302345':e.source==='manual_ui'?'#163a48':'#212c40'
        ctx.fillStyle=color;ctx.fillRect(left,31,width,height)
        ctx.strokeStyle=e.needs_review?(e.qc_score!==undefined&&e.qc_score<80?'#f43f5e':'#f59e0b'):e.id===s.selected?'#00d4ff':'#37435a'
        ctx.strokeRect(left+.5,31.5,Math.max(0,width-1),height-1)
        if(e.approved){ctx.fillStyle='#10b981';ctx.fillRect(left,31,width,2)}
        if(width>27){
          ctx.font='bold 11px monospace';ctx.fillStyle='#e8ecf6';ctx.fillText(String(i+1).padStart(2,'0'),left+5,47)
          if(width>60){ctx.font='10px sans-serif';ctx.fillStyle='#b2c0d7';ctx.fillText(words(e.direction?.shot_intent),left+5,60,width-10)}
        }
        if(e.id===s.selected)for(const k of e.keyframes??[]){
          const px=x(e.start+k.t_norm*(e.end-e.start)), y=waveTop-13
          ctx.fillStyle='#00d4ff';ctx.beginPath();ctx.moveTo(px,y-4);ctx.lineTo(px+4,y);ctx.lineTo(px,y+4);ctx.lineTo(px-4,y);ctx.fill()
        }
      }
      ctx.strokeStyle='#4b8faa';ctx.beginPath()
      const {hz,peaks}=wave.current,amplitude=Math.max(2,(h-waveTop)/2-7)
      for(let i=0;i<usable;i++){
        const from=Math.floor((start+i/scale)*hz/project.fps),to=Math.max(from+1,Math.ceil((start+(i+1)/scale)*hz/project.fps))
        let peak=0
        for(let j=from;j<Math.min(to,peaks.length);j++)peak=Math.max(peak,peaks[j]??0)
        ctx.moveTo(gutter+i+.5,middle-peak*amplitude);ctx.lineTo(gutter+i+.5,middle+peak*amplitude)
      }
      ctx.stroke();ctx.restore()
      ctx.fillStyle='#151925';ctx.fillRect(0,0,gutter,h)
      ctx.strokeStyle='#252b3b';ctx.strokeRect(0,24.5,w,waveTop-24.5);ctx.strokeRect(gutter-.5,0,1,h)
      ctx.fillStyle='#a4afc2';ctx.font='11px sans-serif'
      ctx.fillText('Shots',12,48);ctx.fillText('Source audio',12,middle)
      if(s.frame>=start&&s.frame<=stop){
        const px=x(s.frame);ctx.strokeStyle='#00d4ff';ctx.fillStyle='#00d4ff';ctx.lineWidth=1.4
        ctx.beginPath();ctx.moveTo(px,4);ctx.lineTo(px,h);ctx.stroke()
        ctx.beginPath();ctx.moveTo(px-4,4);ctx.lineTo(px+4,4);ctx.lineTo(px,11);ctx.fill()
      }
    }
    const request=()=>{if(!pending)pending=requestAnimationFrame(draw)}
    invalidate.current=request
    const sub=useStudio.subscribe(request),observer=new ResizeObserver(request)
    observer.observe(element);request()
    const wheel=(event:WheelEvent)=>{
      event.preventDefault()
      const {start,span}=view.current
      if(event.ctrlKey){
        const factor=Math.exp(-event.deltaY*.003)
        const ratio=clamp((event.offsetX-gutter)/(element.clientWidth-gutter))
        const next=clamp(span/factor,Math.min(total,project.fps*2),total)
        view.current={start:clamp(start+(span-next)*ratio,0,total-next),span:next}
        setZoom(total/next)
      }else view.current.start=clamp(start+(event.deltaX||event.deltaY)/element.clientWidth*span,0,total-span)
      request()
    }
    element.addEventListener('wheel',wheel,{passive:false})
    return()=>{sub();observer.disconnect();cancelAnimationFrame(pending);element.removeEventListener('wheel',wheel)}
  },[project,total])
  const level=(z:number)=>{const span=total/z
    view.current={start:clamp(useStudio.getState().frame-span/2,0,total-span),span};setZoom(z);invalidate.current()}
  function zoomShot(){
    const e=current(useStudio.getState())
    if(e){const span=Math.min(total,e.end-e.start+1+8);view.current={start:clamp(e.start-4,0,total-span),span};setZoom(total/span);invalidate.current()}
  }
  function scrub(x:number, y:number, hit=false) {
    if(!canvas.current||x<gutter)return
    const f=view.current.start+(x-gutter)/(canvas.current.clientWidth-gutter)*view.current.span
    const s=useStudio.getState(),e=current(s)
    useStudio.setState({playing:false})
    if(hit&&e&&y>26&&y<106){
      const k=e.keyframes?.map(k=>e.start+k.t_norm*(e.end-e.start)).find(p=>Math.abs(p-f)*canvas.current!.clientWidth/view.current.span<6)
      if(k!==undefined){go(k);return}
    }
    go(f)
  }
  return <section className="timeline pane">
    <div className="timeline-bar"><b>Timeline</b>
      <button onClick={split}><Scissors size={14}/> Split</button><button onClick={keyframe}><DiamondPlus size={14}/> Keyframe</button>
      <button aria-label="Previous flag" onClick={()=>navigate(-1,true)}><ChevronLeft size={15}/> Flag</button>
      <button aria-label="Next flag" onClick={()=>navigate(1,true)}>Flag <ChevronRight size={15}/></button>
      <span className="flex-1"/><button onClick={zoomShot}>Zoom to Shot</button>
      <input aria-label="Timeline zoom" type="range" min="0" max={Math.log(Math.max(1,total/(project?.fps??30)*.5))}
        step=".01" value={Math.log(zoom)} onChange={e=>level(Math.exp(+e.target.value))}/>
      <button onClick={()=>level(1)}><Maximize size={13}/> Fit Timeline</button></div>
    <canvas aria-label="Timeline and source audio waveform" ref={canvas}
      onPointerDown={ev=>{drag.current=true;ev.currentTarget.setPointerCapture(ev.pointerId);scrub(ev.nativeEvent.offsetX,ev.nativeEvent.offsetY,true)}}
      onPointerMove={ev=>{if(drag.current)scrub(ev.nativeEvent.offsetX,ev.nativeEvent.offsetY)}}
      onPointerUp={()=>{drag.current=false}} onPointerCancel={()=>{drag.current=false}}/>
  </section>
}
