import { useEffect, useRef, useState } from 'react'
import { AudioLines, ChevronLeft, ChevronRight, Crosshair, Pause, Play, Repeat, Route, ScanFace, Volume2, VolumeX } from 'lucide-react'
import { api, projectUrl, timecode, transforms } from './model'
import type { Track } from './model'
import { current, go, tick, useStudio } from './store'
import SourceCanvas, { drawSource } from './SourceCanvas'
import { drawProgram } from './ProgramCanvas'

export default function MonitorStage() {
  const video=useRef<HTMLVideoElement>(null),source=useRef<HTMLCanvasElement>(null),program=useRef<HTMLCanvasElement>(null)
  const project=useStudio(s=>s.project),media=useStudio(s=>s.media)
  const origin=media?.frame_origin??0
  const seek=useStudio(s=>s.seek),playing=useStudio(s=>s.playing),loop=useStudio(s=>s.loop)
  const speed=useStudio(s=>s.speed),volume=useStudio(s=>s.volume),muted=useStudio(s=>s.muted)
  const overlay=useStudio(s=>s.overlay),safe=useStudio(s=>s.safe),frame=useStudio(s=>s.frame)
  const hasShots=useStudio(s=>s.entries.length>0)
  const motionTrail=useStudio(s=>s.motionTrail), entryId=useStudio(s=>current(s)?.id)
  const committed=useStudio(s=>s.committed),saving=useStudio(s=>s.saving)
  const sharpening=useStudio(s=>s.sharpenZoom)
  const [still,setStill]=useState<{frame:number;rev:string;project:string;image:HTMLImageElement}>()
  const selected=useStudio(s=>current(s)?.shot_id), [tracks,setTracks]=useState<Track[]>([])
  const requested=useRef<number>()
  useEffect(()=>{
    let alive=true
    if(overlay && selected!==undefined)void api<Track[]>(`/api/overlay/${selected}`).then(x=>{if(alive)setTracks(x)}).catch(()=>{})
    else setTracks([])
    return()=>{alive=false}
  },[selected,overlay,project?.id])
  useEffect(()=>{
    if(playing||entryId===undefined||!project||!committed||saving!=='Saved')return
    let active=true
    const image=new Image()
    const timer=window.setTimeout(()=>{
      image.onload=()=>{if(active)setStill({frame,rev:committed,project:project.id,image})}
      image.src=projectUrl(`/api/program/${entryId}/${frame}?rev=${committed}&sharpen=${sharpening}`,project.id)
    },140)
    return()=>{active=false;clearTimeout(timer);image.onload=null}
  },[playing,entryId,project,frame,committed,saving,sharpening])
  useEffect(()=>{
    const v=video.current
    if(v){v.playbackRate=speed;v.volume=volume;v.muted=muted}
  },[speed,volume,muted,media?.proxy])
  useEffect(()=>{
    const v=video.current
    if(!v||!project||!seek)return
    requested.current=seek.frame
    if(v.readyState>0)v.currentTime=(seek.frame-origin+.2)/project.fps
  },[seek,project,media?.proxy,origin])
  useEffect(()=>{
    if(!video.current)return
    if(playing && media?.proxy==='ready')void video.current.play().catch(()=>useStudio.setState({playing:false}))
    else video.current.pause()
  },[playing,media?.proxy])
  useEffect(()=>{
    if(!project)return
    let id=0,lastKey='',loopShot:number|undefined,dirty=true
    const sub=useStudio.subscribe(()=>{dirty=true})
    const observer=new ResizeObserver(()=>{dirty=true})
    if(source.current)observer.observe(source.current)
    if(program.current)observer.observe(program.current)
    const repaint=()=>{
      id=requestAnimationFrame(repaint)
      const v=video.current,a=source.current,b=program.current
      if(!v||!a||!b)return
      const s=useStudio.getState()
      if(!v.seeking && requested.current!==undefined && Math.abs(v.currentTime*project.fps+origin-requested.current)<.75)
        requested.current=undefined
      if(!s.playing||!s.loop)loopShot=undefined
      if(s.playing && s.loop && loopShot===undefined)loopShot=s.selected
      if(!v.seeking && !v.paused && requested.current===undefined){
        const active=origin+Math.floor(v.currentTime*project.fps + .0001)
        const e=s.entries.find(e=>e.id===loopShot)
        if(e && active>e.end)go(e.start)
        else tick(active)
      }
      const state=useStudio.getState()
      const token=`${v.currentTime}:${v.readyState}:${state.frame}`
      if(!dirty && token===lastKey)return
      dirty=false;lastKey=token
      const entry=current(state),points=entry?transforms(entry,state.frame):[]
      if(state.draft?.id===entry?.id && state.draft)points[state.draft.index]=state.draft.point
      drawSource(a,v,project.plan,entry,points,overlay?tracks:[],state.frame,state.boxIndex)
      const native=!state.playing&&!state.draft&&state.saving==='Saved'&&still?.frame===state.frame&&
        still.rev===state.committed&&still.project===project.id?still.image:undefined
      drawProgram(b,v,project.plan,entry,points,state.safe,native)
    }
    repaint()
    return()=>{cancelAnimationFrame(id);sub();observer.disconnect()}
  },[project,tracks,overlay,still,origin])
  if(!project)return null
  return <section className="monitor-panel">
    <video ref={video} className="decode-video" hidden={false} playsInline preload="auto"
      src={media?.proxy==='ready'?project.proxy_url:undefined}
      onLoadedMetadata={()=>{if(video.current)video.current.currentTime=(useStudio.getState().frame-origin+.2)/project.fps}}
      onSeeked={()=>{requested.current=undefined}}
      onEnded={()=>useStudio.setState({playing:false})}
      onError={()=>useStudio.setState({playing:false,error:'WebView could not decode the edit proxy.'})}/>
    <div className="monitor-grid">
      <div className="monitor"><header><span className="light" /> Source <span>16:9</span></header><SourceCanvas canvas={source} /></div>
      <div className="monitor"><header><span className="light cyan" /> Program <span>9:16</span></header>
        <canvas aria-label="Vertical program preview" ref={program}/></div>
      {media?.proxy!=='ready' && <div className="proxy-notice"><AudioLines size={17}/>
        {media?.proxy==='error'?media.proxy_error||'Edit proxy failed':'Preparing NVENC edit proxy…'}</div>}
    </div>
    <div className="transport">
      <button aria-label="Back one frame" onClick={()=>{useStudio.setState({playing:false});go(frame-1)}}><ChevronLeft size={16}/></button>
      <button className="play" title="Play / Pause (P)" disabled={!hasShots||media?.proxy!=='ready'} aria-label={playing?'Pause':'Play'}
        onClick={()=>useStudio.setState({playing:!playing})}>{playing?<Pause size={17}/>:<Play size={17}/>}</button>
      <button aria-label="Forward one frame" onClick={()=>{useStudio.setState({playing:false});go(frame+1)}}><ChevronRight size={16}/></button>
      <button className={loop?'selected':''} title="Loop shot (L)" aria-label="Loop shot" onClick={()=>useStudio.setState({loop:!loop})}><Repeat size={15}/></button>
      <output className="time" title="Source timecode">{timecode(frame,project.fps)}</output>
      <select aria-label="Playback speed" value={speed} onChange={e=>useStudio.setState({speed:Number(e.target.value)})}>
        {[.5,1,1.5,2].map(v=><option key={v} value={v}>{v}×</option>)}</select>
      <button title="Mute" aria-label={muted?'Unmute':'Mute'} onClick={()=>useStudio.setState({muted:!muted})}>{muted?<VolumeX size={16}/>:<Volume2 size={16}/>}</button>
      <input aria-label="Volume" className="volume" type="range" min="0" max="1" step=".01" value={volume} onChange={e=>useStudio.setState({volume:+e.target.value,muted:false})}/>
      <button className={overlay?'selected':''} title="AI tracks" aria-label="AI tracks" onClick={()=>useStudio.setState({overlay:!overlay})}><ScanFace size={16}/></button>
      <button className={motionTrail?'selected':''} title="Motion path trail" aria-label="Motion path trail" onClick={()=>useStudio.setState({motionTrail:!motionTrail})}><Route size={16}/></button>
      <button className={safe?'selected':''} title="Social safe zone" aria-label="Social safe zone" onClick={()=>useStudio.setState({safe:!safe})}><Crosshair size={16}/></button>
    </div>
  </section>
}
