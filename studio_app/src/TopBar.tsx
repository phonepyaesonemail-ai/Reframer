import { ArrowRight, Download, FolderOpen, Redo2, Save, Undo2, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api } from './model'
import { flush, history, navigate, useStudio } from './store'

type Job = {state:string;percent?:number;fps?:number;eta?:number|null;error?:string;output?:string}
type Bridge = Window & { pywebview?: {api?: {open_output?:()=>Promise<unknown>}} }
export default function TopBar() {
  const project=useStudio(s=>s.project),saving=useStudio(s=>s.saving),h=useStudio(s=>s.history)
  const count=useStudio(s=>s.entries.length),flagged=useStudio(s=>s.entries.filter(e=>e.needs_review).length)
  const [open,setOpen]=useState(false),[quality,setQuality]=useState('mezzanine'),[normalize,setNormalize]=useState(false)
  const [job,setJob]=useState<Job>({state:'idle'}),[error,setError]=useState(''),[starting,setStarting]=useState(false)
  const busy=starting || ['running','cancelling'].includes(job.state)
  useEffect(()=>{
    if(!open&&!busy)return
    let alive=true
    const refresh=()=>void api<Job>('/api/export/status').then(j=>{if(alive)setJob(j)}).catch(()=>{})
    refresh();const timer=window.setInterval(refresh,550)
    return()=>{alive=false;clearInterval(timer)}
  },[open,busy])
  async function start(){
    setError('');setStarting(true)
    try {await flush();setJob(await api<Job>('/api/export','POST',{quality,normalize_audio:normalize}))}
    catch(e){setError(String(e))}
    finally{setStarting(false)}
  }
  async function folder(){
    setError('')
    try {
      const bridge=(window as Bridge).pywebview?.api?.open_output
      if(bridge)await bridge()
      else await api('/api/os/open-output','POST',{})
    }catch(e){setError(String(e))}
  }
  return <>
    <header className="topbar">
      <div className="brand-icon"><span/><span/><span/></div><strong>Reframer <span>Pro Studio</span></strong>
      <span className="divider"/><span className="movie-title">{project?.title}</span>
      {project&&<span className="meta-pill time">{project.plan.width}×{project.plan.height} · {Number(project.fps.toFixed(3))} fps</span>}
      <span className="flex-1"/>
      <span className={`status-pill ${flagged?'warn':'green'}`}><i/> Flagged: {flagged} remaining / {count} shots</span>
      <button onClick={()=>navigate(1,true)} disabled={!flagged}>Next Flag <ArrowRight size={14}/></button>
      <span className="divider"/>
      <button aria-label="Undo" title="Undo (Ctrl+Z)" disabled={!h.past.length} onClick={()=>history(true)}><Undo2 size={16}/></button>
      <button aria-label="Redo" title="Redo (Ctrl+Y)" disabled={!h.future.length} onClick={()=>history(false)}><Redo2 size={16}/></button>
      <span className={`saved ${saving==='Save failed'?'warn':''}`}><Save size={13}/>{saving}</span>
      <button className="primary" onClick={()=>setOpen(true)}><Download size={15}/> Export 9:16</button>
    </header>
    {open&&<div className="drawer-backdrop" onMouseDown={e=>{if(e.currentTarget===e.target)setOpen(false)}}>
      <aside role="dialog" aria-modal="true" aria-label="Export 9:16" className="drawer">
        <div className="drawer-heading"><div><h2>Export 9:16</h2><span className="muted">1080×1920 H.264 · NVIDIA NVENC</span></div>
          <button aria-label="Close export" onClick={()=>setOpen(false)}><X size={19}/></button></div>
        <fieldset disabled={busy}><legend>Quality</legend>
          {[['mezzanine','Mezzanine CQ 18','8-bit H.264 · Suggested for review and delivery'],
            ['high','High Quality','CQ 14 · Larger file with higher fidelity'],
            ['lossless','Lossless','RGB H.264 · Largest output']].map(([id,title,description])=>
              <label className={`preset ${id===quality?'checked':''}`} key={id}>
                <input type="radio" name="quality" value={id} checked={quality===id} onChange={()=>setQuality(id)}/>
                <span><strong>{title}</strong><small>{description}</small></span></label>)}
          <label className="normalize"><input type="checkbox" checked={normalize} onChange={e=>setNormalize(e.target.checked)}/> Normalize audio to −16 LUFS</label>
        </fieldset>
        {(busy||job.state!=='idle')&&<div className="export-status"><progress max="100" value={job.percent??0}/>
          <div><b>{job.state==='complete'?'Export complete':job.state}</b><span className="time">{Math.round(job.percent??0)}% · {job.fps??0} fps · ETA {job.eta==null?'—':`${job.eta}s`}</span></div>
          {job.output&&<p>{job.output}</p>}</div>}
        {(error||job.error)&&<p role="alert" className="warn">{error||job.error}</p>}
        <div className="drawer-actions">
          {busy?<button onClick={()=>void api<Job>('/api/export/cancel','POST',{}).then(setJob).catch(e=>setError(String(e)))}>Cancel</button>:
            <button className="primary" onClick={()=>void start()}><Download size={15}/> Start Export</button>}
          <button disabled={job.state!=='complete'} onClick={()=>void folder()}><FolderOpen size={15}/> Open Folder</button>
        </div>
      </aside>
    </div>}
  </>
}
