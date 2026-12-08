import { ArrowRight, Command, Download, FolderOpen, Redo2, Save, Undo2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api, styles } from './model'
import type { Style } from './model'
import { current,unmerge,history, load, navigate, replan, useStudio } from './store'
import ExportDrawer from './ExportDrawer'

export default function TopBar() {
  const project=useStudio(s=>s.project),saving=useStudio(s=>s.saving),h=useStudio(s=>s.history)
  const flagged=useStudio(s=>s.entries.filter(e=>e.needs_review).length),working=useStudio(s=>s.working)
  const projectPicker=useStudio(s=>s.projectPicker)
  const [choices,setChoices]=useState<{id:string;title:string}[]>([])
  const [error,setError]=useState('')
  const [style,setStyle]=useState<Style>('cinema_balanced')
  useEffect(()=>{setStyle(project?.plan.style??'cinema_balanced')},[project])
  useEffect(()=>{
    if(!projectPicker)return
    let alive=true
    void api<typeof choices>('/api/projects').then(rows=>{if(alive)setChoices(rows)})
      .catch(e=>{if(alive)setError(String(e))})
    return()=>{alive=false}
  },[projectPicker])
  const cross=useStudio(s=>current(s)?.split_kind==='cross_shot')
  return <>
    <header className="topbar">
      <div className="brand-icon"><span/><span/><span/></div><strong>Reframer <span>Apex Cinema Studio</span></strong>
      <span className="divider"/>
      <button onClick={()=>useStudio.setState({projectPicker:!projectPicker})} title="Open Video" aria-expanded={projectPicker}>
        <FolderOpen size={15}/> <span>Open Video</span></button>
      <span className="movie-title" title={project?.title}>{project?.title}</span>
      <span className="flex-1"/>
      {cross&&<button onClick={unmerge}>Unmerge Shots</button>}
      {project&&<div className="style-control">
        <select aria-label="Directorial style" value={style} disabled={!!working} onChange={e=>setStyle(e.target.value as Style)}>
          {Object.entries(styles).map(([id,label])=><option value={id} key={id}>{label}</option>)}
        </select>
        <button disabled={!!working||style===(project.plan.style??'cinema_balanced')} onClick={()=>void replan(style)}>Re-Plan</button>
      </div>}
      <span className={`status-pill ${flagged?'warn':'green'}`} title="Shots awaiting review"><i/> {flagged}</span>
      <button title="Next flag" aria-label="Next flag" onClick={()=>navigate(1,true)} disabled={!flagged}><ArrowRight size={15}/></button>
      <span className="divider"/>
      <button aria-label="Undo" title="Undo (Ctrl+Z)" disabled={!h.past.length} onClick={()=>history(true)}><Undo2 size={16}/></button>
      <button aria-label="Redo" title="Redo (Ctrl+Y)" disabled={!h.future.length} onClick={()=>history(false)}><Redo2 size={16}/></button>
      <button title="Commands (Ctrl+K)" aria-label="Commands" onClick={()=>useStudio.setState({palette:'commands'})}><Command size={15}/></button>
      <span className={`saved ${saving==='Save failed'?'warn':''}`} role="status"><Save size={13}/>{working??saving}</span>
      <button className="primary" disabled={!project} onClick={()=>useStudio.setState({exportOpen:true})}><Download size={15}/> Export 9:16</button>
    </header>
    {projectPicker&&<div className="project-picker" role="dialog" aria-label="Open Video">
      <header>Open Video <button onClick={()=>useStudio.setState({projectPicker:false})}>Close</button></header>
      {choices.map(row=><button key={row.id} className={row.id===project?.id?'selected':''}
        disabled={!!working} onClick={()=>{useStudio.setState({projectPicker:false});void load(row.id)}}>
        <FolderOpen size={14}/> {row.title}</button>)}
      {error&&<div className="warn">{error}</div>}
    </div>}
    <ExportDrawer/>
  </>
}
