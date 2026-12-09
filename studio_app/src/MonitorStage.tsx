import { useEffect, useRef, useState } from 'react'
import { AudioLines, ChevronLeft, ChevronRight, Crosshair, Pause, Play, Repeat, Route, ScanFace, Volume2, VolumeX } from 'lucide-react'
import { api, at, projectUrl, resolvePanelFrame, timecode, transforms } from './model'
import type { Track } from './model'
import { current, go, playbackEntries, playbackEntry, tick, useStudio } from './store'
import SourceCanvas, { drawSource } from './SourceCanvas'
import { drawProgram } from './ProgramCanvas'

export default function MonitorStage() {
  const video=useRef<HTMLVideoElement>(null),source=useRef<HTMLCanvasElement>(null),program=useRef<HTMLCanvasElement>(null)
  const second=useRef<HTMLVideoElement>(null),sound=useRef<HTMLAudioElement>(null)
  const cross=useStudio(s=>playbackEntry(s)?.split_kind==='cross_shot')
  const staged=useStudio(s=>!!s.aiPreview)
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
    if(staged||playing||entryId===undefined||!project||!committed||saving!=='Saved')return
    let active=true
    const image=new Image()
    const timer=window.setTimeout(()=>{
      image.onload=()=>{if(active)setStill({frame,rev:committed,project:project.id,image})}
      image.src=projectUrl(`/api/program/${entryId}/${frame}?rev=${committed}&sharpen=${sharpening}`,project.id)
    },140)
    return()=>{active=false;clearTimeout(timer);image.onload=null}
  },[staged,playing,entryId,project,frame,committed,saving,sharpening])
  useEffect(()=>{
    const v=video.current
    if(v){v.playbackRate=speed;v.volume=volume;v.muted=cross||muted}
    if(sound.current){sound.current.volume=volume;sound.current.muted=muted;sound.current.playbackRate=speed}
  },[speed,volume,muted,media?.proxy,cross])
  useEffect(()=>{
    const v=cross?sound.current:video.current
    if(!v||!project||!seek)return
    requested.current=seek.frame
    if(v.readyState>0)v.currentTime=(seek.frame-origin+.2)/project.fps
  },[seek,project,media?.proxy,origin,cross])
  useEffect(()=>{
    const master=cross?sound.current:video.current
    if(!master||!project)return
    const position=(useStudio.getState().frame-origin+.25)/project.fps
    if(Math.abs(master.currentTime-position)>.08)master.currentTime=position
    if(playing && media?.proxy==='ready')void master.play().catch(()=>useStudio.setState({playing:false}))
    else master.pause()
  },[playing,media?.proxy,cross,project,origin])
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
      const master=sound.current??v
      if(!master.seeking && requested.current!==undefined && Math.abs(master.currentTime*project.fps+origin-requested.current)<.75)
        requested.current=undefined
      if(!s.playing||!s.loop)loopShot=undefined
      if(s.playing && s.loop && loopShot===undefined)loopShot=playbackEntry(s)?.id
      if(s.playing && !master.seeking && !master.paused && requested.current===undefined){
        const active=origin+Math.floor(master.currentTime*project.fps + .0001)
        const e=playbackEntries(s).find(e=>e.id===loopShot)
        if(e && active>e.end)go(e.start)
        else tick(active)
      }
      const state=useStudio.getState()
      const entry=playbackEntry(state)
      if(entry?.split_kind==='cross_shot'){
        for(const [key,decoder] of [['top_panel',v],['bottom_panel',second.current]] as const){
          if(!decoder||decoder.readyState<1)continue
          const now=resolvePanelFrame(entry,key,state.frame),pos=(now-origin+.25)/project.fps
          const next=Math.min(entry.end,state.frame+6)
          const slope=(resolvePanelFrame(entry,key,next)-now)/Math.max(1,next-state.frame)
          if(!decoder.seeking && Math.abs(decoder.currentTime-pos)>(state.playing&&slope>0?.075:.45/project.fps))decoder.currentTime=pos
          if(state.playing&&slope>0){
            decoder.playbackRate=Math.max(.0625,Math.min(16,state.speed*slope))
            if(decoder.paused)void decoder.play().catch(()=>{})
          }else decoder.pause()
        }
      }
      const token=`${v.currentTime}:${v.readyState}:${second.current?.currentTime}:${second.current?.readyState}:${state.frame}`
      if(!dirty && token===lastKey)return
      dirty=false;lastKey=token
      const points=entry?transforms(entry,state.frame):[]
      if(state.draft?.id===entry?.id && state.draft)points[state.draft.index]=state.draft.point
      const hover=state.aiPreview?undefined:state.hoverEntry
      const overlayEntry=hover??entry
      const panelKey=state.boxIndex===1?'bottom_panel':'top_panel'
      const selectedPanel=overlayEntry?.mode==='split_stack'?state.boxIndex:0
      const displayed=entry?.split_kind==='cross_shot'?resolvePanelFrame(entry,panelKey,state.frame):state.frame
      const previous=state.aiPreview?(at(state.entries,displayed)??at(state.entries,state.frame)):undefined
      drawSource(a,entry?.split_kind==='cross_shot'&&state.boxIndex===1&&second.current?second.current:v,
        project.plan,overlayEntry,hover?transforms(hover,state.frame):points,overlay?tracks:[],displayed,selectedPanel,
        previous,!!state.aiPreview)
      const native=!state.aiPreview&&!state.playing&&!state.draft&&state.saving==='Saved'&&still?.frame===state.frame&&
        still.rev===state.committed&&still.project===project.id?still.image:undefined
      drawProgram(b,v,project.plan,entry,points,state.safe,native,second.current??undefined)
    }
    repaint()
    return()=>{cancelAnimationFrame(id);sub();observer.disconnect()}
  },[project,tracks,overlay,still,origin])
  if(!project)return null
  return <section className="monitor-panel">
    {cross&&media?.proxy==='ready'&&<>
      <video ref={second} className="decode-video" muted playsInline preload="auto" src={project.proxy_url}/>
      <audio ref={sound} preload="auto" src={project.proxy_url} onLoadedMetadata={event=>{
        event.currentTarget.currentTime=(useStudio.getState().frame-origin+.25)/project.fps
      }} onSeeked={()=>{requested.current=undefined}}/>
    </>}
    <video ref={video} className="decode-video" hidden={false} playsInline preload="auto"
      src={media?.proxy==='ready'?project.proxy_url:undefined}
      onLoadedMetadata={()=>{if(video.current)video.current.currentTime=(useStudio.getState().frame-origin+.2)/project.fps}}
      onSeeked={()=>{requested.current=undefined}}
      onEnded={()=>useStudio.setState({playing:false})}
      onError={()=>useStudio.setState({playing:false,error:'WebView could not decode the edit proxy.'})}/>
    <div className="monitor-grid">
      <div className="monitor"><header><span className="light" /> Source <span>16:9</span></header><SourceCanvas canvas={source} /></div>
      <div className="monitor"><header><span className="light cyan" /> {staged?'Program · AI Preview':'Program'} <span>9:16</span></header>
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
      <TrackingStatus/>
    </div>
  </section>
}

function TrackingStatus() {
  const armed=useStudio(s=>s.trackMode)
  return <span className={`tracking-status ${armed?'armed':''}`} title="Object tracking picker (T)"><i/>T {armed?'ON':'OFF'}</span>
}
