import { useEffect, useMemo, useRef, useState } from 'react'
import { Check, Clapperboard, ListFilter } from 'lucide-react'
import { filters, layoutName, projectUrl, timecode, words } from './model'
import { go, matches, useStudio } from './store'

const ROW=78
export default function ShotQueuePanel() {
  const entries=useStudio(s=>s.entries), selected=useStudio(s=>s.selected)
  const fps=useStudio(s=>s.project?.fps??30),scope=useStudio(s=>s.scope),filter=useStudio(s=>s.filter)
  const proxy=useStudio(s=>s.media?.proxy), list=useRef<HTMLDivElement>(null)
  const [scroll,setScroll]=useState(0),[height,setHeight]=useState(500)
  const rows=useMemo(()=>entries.map((e,i)=>({e,i})).filter(({e})=>matches(e,scope,filter)),[entries,scope,filter])
  const flagged=entries.filter(e=>e.needs_review).length
  const first=Math.max(0,Math.floor(scroll/ROW)-4),end=Math.min(rows.length,first+Math.ceil(height/ROW)+9)
  useEffect(()=>{
    if(!list.current)return
    const el=list.current,observer=new ResizeObserver(()=>setHeight(el.clientHeight))
    observer.observe(el)
    return()=>observer.disconnect()
  },[])
  useEffect(()=>{
    const index=rows.findIndex(({e})=>e.id===selected), el=list.current
    if(!el||index<0)return
    if(index*ROW<el.scrollTop)el.scrollTop=index*ROW
    else if((index+1)*ROW>el.scrollTop+el.clientHeight)el.scrollTop=(index+1)*ROW-el.clientHeight
  },[selected,rows])
  function changeScope(value:'flagged'|'all') {
    useStudio.setState({scope:value,filter:''});if(list.current)list.current.scrollTop=0
  }
  return <section className="pane queue"><div className="pane-heading"><Clapperboard size={15}/> Shot queue</div>
    <div className="segments"><button className={scope==='flagged'?'selected':''} onClick={()=>changeScope('flagged')}>Flagged <b>{flagged}</b></button>
      <button className={scope==='all'?'selected':''} onClick={()=>changeScope('all')}>All Shots <b>{entries.length}</b></button></div>
    <div className="filter-row" aria-label="Shot filters"><ListFilter size={13}/>
      {filters.map(f=><button key={f} aria-pressed={filter===f} className={`filter-${f} ${filter===f?'selected':''}`}
        onClick={()=>{useStudio.setState({filter:f===filter?'':f});if(list.current)list.current.scrollTop=0}}>
        {f==='ZOOM_FRAMING'?'Zoom Framing':words(f)}</button>)}</div>
    <div className="queue-list" ref={list} onScroll={e=>setScroll(e.currentTarget.scrollTop)}>
      {!rows.length?<div className="empty">No shots match this filter.</div>:<div style={{height:rows.length*ROW,position:'relative'}}>
        {rows.slice(first,end).map(({e,i},offset)=><button className={`shot-card ${e.id===selected?'current':''}`}
          style={{top:(first+offset)*ROW}} key={e.id} onClick={()=>go(e.start)}>
          {proxy==='ready'?<img src={projectUrl(`/api/thumbs/${e.id}?clip=${e.start}-${e.end}`)} alt="" loading="lazy"/>:<span className="thumb-placeholder"><Clapperboard size={17}/></span>}
          <span className="shot-details">
            <span className="shot-line"><b>#{String(i+1).padStart(2,'0')}</b><span className="time">{timecode(e.start,fps)}</span><span className={`badge ${e.mode}`}>{layoutName[e.mode]}</span>{e.approved&&<Check className="green" size={13}/>}</span>
            <span className="shot-line"><span className="intent">{words(e.direction?.shot_intent)||'Shot'}</span>
              {e.qc_flags?.includes('ZOOM_FRAMING')&&<span className="badge zoom-framing">Zoom Framing</span>}
              <span className="muted">{((e.end-e.start+1)/fps).toFixed(1)}s</span></span>
            <span className="shot-line"><span className={e.needs_review?'warn':'muted'}>{words(e.flag_reason)|| (e.approved?'Approved':e.source==='manual_ui'?'Manual edit':'QC '+(e.qc_score??'—'))}</span>{e.flag_reason&&<span className="muted">QC {e.qc_score??'—'}</span>}</span>
          </span>
        </button>)}
      </div>}
    </div>
  </section>
}
