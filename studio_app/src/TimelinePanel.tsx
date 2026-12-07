import { useEffect, useMemo, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, DiamondPlus, Maximize, Scissors, Trash2 } from 'lucide-react'
import { api, at, clamp, timecode, words } from './model'
import { canDeleteShot, current, deleteShot, go, keyframe, navigate, split, useStudio } from './store'
import { surface } from './SourceCanvas'

type Waveform = { hz:number; peaks:number[]; first?:number }
const gutter=82
export default function TimelinePanel() {
  const canvas=useRef<HTMLCanvasElement>(null)
  const view=useRef({start:0,span:1}),drag=useRef(false)
  const project=useStudio(s=>s.project),ready=useStudio(s=>s.media?.waveform)
  const entries=useStudio(s=>s.entries), deletable=useStudio(canDeleteShot)
  const [zoom,setZoom]=useState(1),wave=useRef<Waveform>({hz:25,peaks:[]}),invalidate=useRef(()=>{})
  const clips=useMemo(()=>{
    let offset=0
    return entries.map(e=>{
      const length=e.end-e.start+1
      const clip={...e,start:offset,end:offset+length-1,sourceStart:e.start}
      offset+=length
      return clip
    })
  },[entries])
  const total=(clips.at(-1)?.end??0)+1
  useEffect(()=>{
    if(ready==='ready'&&project)void api<Waveform>(project.waveform_url).then(w=>{wave.current=w;invalidate.current()})
  },[ready,project])
  useEffect(()=>{view.current={start:0,span:total};setZoom(1);invalidate.current()},[total])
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
      for(const [i,e] of clips.entries()){
        if(e.end<start||e.start>stop)continue
        const left=x(e.start),width=Math.max(1,(e.end+1-e.start)*scale-1),height=waveTop-33
        const color=e.mode==='split_stack'?'#124047':e.mode==='blur_fit'?'#302345':e.source==='manual_ui'?'#163a48':'#212c40'
        ctx.fillStyle=color;ctx.fillRect(left,31,width,height)
        ctx.strokeStyle=e.needs_review?(e.qc_score!==undefined&&e.qc_score<80?'#f43f5e':'#f59e0b'):e.id===s.selected?'#00d4ff':'#37435a'
        ctx.strokeRect(left+.5,31.5,Math.max(0,width-1),height-1)
        if(e.approved){ctx.fillStyle='#10b981';ctx.fillRect(left,31,width,2)}
        if(i>0&&e.scene_id!==undefined&&e.scene_id!==clips[i-1].scene_id) {
          ctx.fillStyle='#6a92d6';ctx.fillRect(left,25,2,waveTop-25)
        }
        if(e.transcript) {
          ctx.fillStyle='#bda7d9';ctx.fillRect(left,28,Math.min(8,width),2)
        }
        for(const span of e.audio_speakers??[]) {
          const voiceStart=Math.max(e.start,e.start+span.start-e.sourceStart)
          const voiceEnd=Math.min(e.end+1,e.start+span.end+1-e.sourceStart)
          if(voiceEnd>voiceStart) {
            const hue=[...span.speaker].reduce((n,c)=>(n*31+c.charCodeAt(0))%360,0)
            ctx.fillStyle=`hsl(${hue} 50% 59%)`;ctx.fillRect(x(voiceStart),waveTop-5,(voiceEnd-voiceStart)*scale,3)
          }
        }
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
      const {hz,peaks,first:origin=0}=wave.current,amplitude=Math.max(2,(h-waveTop)/2-7)
      for(const e of clips) {
        if(e.end<start||e.start>stop)continue
        const first=Math.max(0,Math.floor(x(e.start)-gutter))
        const end=Math.min(usable,Math.ceil(x(e.end+1)-gutter))
        for(let i=first;i<end;i++){
          const a=Math.max(e.start,start+i/scale), b=Math.min(e.end+1,start+(i+1)/scale)
          const from=Math.max(0,Math.floor((e.sourceStart+a-e.start-origin)*hz/project.fps))
          const to=Math.ceil((e.sourceStart+b-e.start-origin)*hz/project.fps)
          let peak=0
          for(let j=from;j<Math.min(to,peaks.length);j++)peak=Math.max(peak,peaks[j]??0)
          ctx.moveTo(gutter+i+.5,middle-peak*amplitude)
          ctx.lineTo(gutter+i+.5,middle+peak*amplitude)
        }
      }
      ctx.stroke();ctx.restore()
      ctx.fillStyle='#151925';ctx.fillRect(0,0,gutter,h)
      ctx.strokeStyle='#252b3b';ctx.strokeRect(0,24.5,w,waveTop-24.5);ctx.strokeRect(gutter-.5,0,1,h)
      ctx.fillStyle='#a4afc2';ctx.font='11px sans-serif'
      ctx.fillText('Shots',12,48);ctx.fillText('Audio',12,middle)
      const selected=clips.find(e=>e.id===s.selected)
      const frame=selected?selected.start+s.frame-selected.sourceStart:-1
      if(frame>=start&&frame<=stop){
        const px=x(frame);ctx.strokeStyle='#00d4ff';ctx.fillStyle='#00d4ff';ctx.lineWidth=1.4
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
  },[project,total,clips])
  const level=(z:number)=>{const span=total/z
    const s=useStudio.getState(),clip=clips.find(e=>e.id===s.selected)
    const frame=clip?clip.start+s.frame-clip.sourceStart:0
    view.current={start:clamp(frame-span/2,0,total-span),span};setZoom(z);invalidate.current()}
  function zoomShot(){
    const e=clips.find(clip=>clip.id===useStudio.getState().selected)
    if(e){const span=Math.min(total,e.end-e.start+1+8);view.current={start:clamp(e.start-4,0,total-span),span};setZoom(total/span);invalidate.current()}
  }
  function scrub(x:number, y:number, hit=false) {
    if(!canvas.current||x<gutter)return
    const f=clamp(Math.round(view.current.start+(x-gutter)/(canvas.current.clientWidth-gutter)*view.current.span),0,total-1)
    const clip=at(clips,f)
    if(!clip)return
    const source=clip.sourceStart+f-clip.start
    const e=current(useStudio.getState())
    useStudio.setState({playing:false})
    if(hit&&e&&y>26&&y<106){
      const k=e.id===clip.id?e.keyframes?.map(k=>e.start+k.t_norm*(e.end-e.start))
        .find(p=>Math.abs(p-source)*canvas.current!.clientWidth/view.current.span<6):undefined
      if(k!==undefined){go(k);return}
    }
    go(source)
  }
  return <section className="timeline pane">
    <div className="timeline-bar"><b>Timeline</b>
      <button onClick={split}><Scissors size={14}/> Split</button><button onClick={keyframe}><DiamondPlus size={14}/> Keyframe</button>
      <button className="delete-shot" disabled={!deletable} onClick={deleteShot} title="Delete Shot (Delete)">
        <Trash2 size={14}/> Delete Shot
      </button>
      <button aria-label="Previous flag" onClick={()=>navigate(-1,true)}><ChevronLeft size={15}/> Flag</button>
      <button aria-label="Next flag" onClick={()=>navigate(1,true)}>Flag <ChevronRight size={15}/></button>
      <span className="flex-1"/><button onClick={zoomShot}>Zoom to Shot</button>
      <input aria-label="Timeline zoom" type="range" min="0" max={Math.log(Math.max(1,total/(project?.fps??30)*.5))}
        step=".01" value={Math.log(zoom)} onChange={e=>level(Math.exp(+e.target.value))}/>
      <button onClick={()=>level(1)}><Maximize size={13}/> Fit Timeline</button></div>
    <canvas aria-label="Timeline and audio waveform" ref={canvas}
      onPointerDown={ev=>{drag.current=true;ev.currentTarget.setPointerCapture(ev.pointerId);scrub(ev.nativeEvent.offsetX,ev.nativeEvent.offsetY,true)}}
      onPointerMove={ev=>{if(drag.current)scrub(ev.nativeEvent.offsetX,ev.nativeEvent.offsetY)}}
      onPointerUp={()=>{drag.current=false}} onPointerCancel={()=>{drag.current=false}}/>
  </section>
}
