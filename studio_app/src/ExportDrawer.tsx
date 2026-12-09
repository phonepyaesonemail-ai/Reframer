import { Download, FolderOpen, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api } from './model'
import { flush, useStudio } from './store'

type Size = { bytes:number; low_bytes:number; high_bytes:number; actual_bytes?:number }
type Job = {state:string;percent?:number;fps?:number;eta?:number|null;error?:string;output?:string;
  estimate?:Size;quality?:string;normalize_audio?:boolean;sharpen_zoom?:boolean;revision?:string}
type ExportName = {suggested:string;filename:string;exists:boolean;replaceable:boolean}

function format(bytes:number) {
  return bytes>=1e9?`${(bytes/1e9).toFixed(2)} GB`:`${Math.round(bytes/1e6)} MB`
}

export default function ExportDrawer() {
  const open=useStudio(s=>s.exportOpen),quality=useStudio(s=>s.exportPreset)
  const project=useStudio(s=>s.project?.id),revision=useStudio(s=>s.committed)
  const editedAudio=useStudio(s=>!!s.project?.plan.audio&&
    s.entries.reduce((n,e)=>n+e.end-e.start+1,0)!==s.project.plan.frames)
  const hasShots=useStudio(s=>s.entries.length>0)
  const sharpen=useStudio(s=>s.sharpenZoom)
  const [normalize,setNormalize]=useState(false),[starting,setStarting]=useState(false)
  const [job,setJob]=useState<Job>({state:'idle'}),[estimate,setEstimate]=useState<Size>(),[error,setError]=useState('')
  const [customName,setCustomName]=useState<string>(),[overwrite,setOverwrite]=useState(false)
  const [nameInfo,setNameInfo]=useState<{key:string;name:ExportName}>(),[nameError,setNameError]=useState('')
  const [refreshName,setRefreshName]=useState(0)
  const nameKey=JSON.stringify([project,quality,customName,refreshName,job.output])
  const checked=nameInfo?.key===nameKey?nameInfo.name:undefined
  const busy=starting || ['running','cancelling'].includes(job.state)
  const options={quality,normalize_audio:normalize,sharpen_zoom:sharpen}
  useEffect(()=>{
    setJob({state:'idle'});setEstimate(undefined);setError('')
    setCustomName(undefined);setOverwrite(false);setNameInfo(undefined)
  },[project])
  useEffect(()=>{
    if(!open||!project)return
    setNameError('')
    const abort=new AbortController()
    const params=new URLSearchParams({quality})
    if(customName!==undefined)params.set('filename',customName)
    const timer=window.setTimeout(()=>{
      void api<ExportName>(`/api/export/suggest-name?${params}`,'GET',undefined,project,abort.signal)
        .then(name=>{if(!abort.signal.aborted)setNameInfo({key:nameKey,name})})
        .catch(e=>{if(!abort.signal.aborted)setNameError(String(e))})
    },customName===undefined?0:160)
    return()=>{abort.abort();clearTimeout(timer)}
  },[open,project,quality,customName,nameKey])
  useEffect(()=>{
    if(!open||!project)return
    let alive=true
    const refresh=()=>void api<Job>('/api/export/status','GET',undefined,project)
      .then(j=>{if(alive)setJob(j)}).catch(()=>{})
    refresh();const timer=window.setInterval(refresh,450)
    return()=>{alive=false;clearInterval(timer)}
  },[open,project])
  useEffect(()=>{
    if(!open||!project)return
    let alive=true
    void api<Size>('/api/export/estimate','POST',options,project)
      .then(value=>{if(alive)setEstimate(value)}).catch(e=>{if(alive)setError(String(e))})
    return()=>{alive=false}
  },[open,project,revision,quality,normalize,sharpen])
  const exact=job.state==='complete'&&job.revision===revision&&job.quality===quality&&
    job.normalize_audio===normalize&&job.sharpen_zoom===sharpen
  const size=(busy||exact)?job.estimate??estimate:estimate
  const close=()=>useStudio.setState({exportOpen:false})
  const nextVersion=()=>{
    setCustomName(undefined);setOverwrite(false);setRefreshName(n=>n+1);setError('')
  }
  async function start(){
    if(!checked||checked.exists&&(!checked.replaceable||!overwrite))return
    setError('');setStarting(true)
    try {await flush();setJob(await api<Job>('/api/export/start','POST',{...options,filename:checked.filename,overwrite},project))}
    catch(e){setError(String(e));setRefreshName(n=>n+1)}
    finally{setStarting(false);setOverwrite(false)}
  }
  if(!open)return null
  return <div className="drawer-backdrop" onMouseDown={e=>{if(e.currentTarget===e.target)close()}}>
    <aside role="dialog" aria-modal="true" aria-label="Export 9:16" className="drawer">
      <div className="drawer-heading"><div><h2>Export 9:16</h2><span className="muted">1080 × 1920 H.264 · NVIDIA NVENC</span></div>
        <button aria-label="Close export" onClick={close}><X size={19}/></button></div>
      <fieldset disabled={busy}><legend>Quality</legend>
        {([['mezzanine','Mezzanine CQ 18','H.264 · Rec.709'],['high','High CQ 15','H.264 · Higher fidelity'],
          ['lossless','Lossless','RGB H.264 · 4:4:4 · QP 0']] as const).map(([id,title,description])=>
          <label className={`preset ${id===quality?'checked':''}`} key={id}>
            <input type="radio" name="quality" value={id} checked={quality===id}
              onChange={()=>{setOverwrite(false);useStudio.setState({exportPreset:id})}}/>
            <span><strong>{title}</strong><small>{description}</small></span>
          </label>)}
        <p className="muted">High CQ 15 is recommended for visually lossless sharing and editing. Lossless RGB 4:4:4 (QP 0) is for archival exports and is estimated at about 14× the size.</p>
        <label className="normalize"><input type="checkbox" checked={normalize}
          onChange={e=>setNormalize(e.target.checked)}/> Normalize audio to −16 LUFS</label>
        <label className="normalize"><input type="checkbox" checked={sharpen}
          onChange={e=>useStudio.setState({sharpenZoom:e.target.checked})}/> Zoom Detail Recovery</label>
        {editedAudio&&hasShots&&<p className="muted">Audio is encoded as AAC for frame-accurate cuts.</p>}
      </fieldset>
      <fieldset disabled={busy}><legend>Output Filename</legend>
        <div className="export-filename">
          <input type="text" aria-label="Output Filename" maxLength={180} spellCheck={false}
            value={customName??checked?.suggested??''}
            onChange={e=>{setCustomName(e.target.value);setOverwrite(false);setError('')}}/>
          <button onClick={nextVersion}>Next Version</button>
        </div>
        {nameError&&<p className="warn" role="alert">{nameError}</p>}
        {checked&&customName!==undefined&&checked.filename!==customName&&
          <p className="muted">Saves as <strong>{checked.filename}</strong></p>}
        {checked?.exists&&<div className="export-conflict">
          <p className="warn" role="status">{!checked.replaceable?'That name belongs to a folder or link.':
            overwrite?'File already exists and will be overwritten.':'File already exists.'}</p>
          {checked.replaceable&&<label className="normalize"><input type="checkbox" checked={overwrite}
            onChange={e=>setOverwrite(e.target.checked)}/> Overwrite existing file</label>}
          <button onClick={nextVersion}>Use {checked.suggested}</button>
        </div>}
      </fieldset>
      <div className="size-estimate" aria-live="polite">
        <span>{exact?'Final File Size':'Estimated File Size'}</span>
        <strong>{size?(exact?'':'~')+format(size.bytes):'Calculating…'}</strong>
        {size&&!exact&&<small>{format(size.low_bytes)} – {format(size.high_bytes)}</small>}
      </div>
      {(busy||['failed','cancelled','complete'].includes(job.state))&&<div className="export-status">
        <progress max="100" value={job.percent??0}/>
        <div><b>{job.state==='complete'?'Export complete':job.state==='running'&&(job.percent??0)>=99.9?'Finalizing MP4…':job.state}</b><span className="time">{job.state==='complete'?100:Math.min(99,Math.round(job.percent??0))}% · {job.fps??0} fps · ETA {job.eta==null?'—':`${job.eta}s`}</span></div>
        {job.output&&<p>{job.output}</p>}</div>}
      {(error||job.error)&&<p role="alert" className="warn">{error||job.error}</p>}
      <div className="drawer-actions">
        {busy?<button onClick={()=>void api<Job>('/api/export/cancel','POST',{}).then(setJob).catch(e=>setError(String(e)))}>Cancel</button>:
          <button className="primary" disabled={!hasShots||!checked||checked.exists&&(!overwrite||!checked.replaceable)} title={!hasShots?'Add at least one shot before exporting':undefined}
            onClick={()=>void start()}><Download size={15}/> Start Export</button>}
        <button disabled={job.state!=='complete'} onClick={()=>void api('/api/os/open-output','POST',{})
          .catch(e=>setError(String(e)))}><FolderOpen size={15}/> Reveal in Explorer</button>
      </div>
    </aside>
  </div>
}
