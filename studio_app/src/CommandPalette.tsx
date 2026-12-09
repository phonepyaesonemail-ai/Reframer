import { Search, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { filters, styles, timecode, words } from './model'
import type { Style } from './model'
import {
  approve, clearKeys, deleteShot, flag, go, history, keyframe, merge, navigate, preset, replan,
  reset, setLayout, split, toggleTracking, useStudio,
} from './store'

type Action = { label:string; shortcut?:string; run:()=>void }

export default function CommandPalette() {
  const s=useStudio(),[query,setQuery]=useState(''),[index,setIndex]=useState(0)
  const close=()=>useStudio.setState({palette:undefined})
  const state=useStudio.setState
  const step=(delta:number)=>{state({playing:false});go(s.frame+delta)}
  const actions:Action[]=[
    {label:'Open Video',run:()=>state({projectPicker:true})},
    {label:'Next flagged shot',shortcut:'N',run:()=>navigate(1,true)},
    {label:'Previous flagged shot',shortcut:'Shift+N',run:()=>navigate(-1,true)},
    {label:'Previous shot',shortcut:'[',run:()=>navigate(-1)},
    {label:'Next shot',shortcut:']',run:()=>navigate(1)},
    {label:'Approve and advance',shortcut:'A / Space',run:approve},
    {label:'Flag or unflag shot',shortcut:'F',run:flag},
    {label:'AI Track Object',shortcut:'T',run:toggleTracking},
    {label:'Toggle motion path trail',run:()=>state({motionTrail:!s.motionTrail})},
    {label:'Toggle mobile safe zones',run:()=>state({safe:!s.safe})},
    {label:'Toggle tracked subjects',run:()=>state({overlay:!s.overlay})},
    {label:'Play or pause',shortcut:'P',run:()=>{if(s.entries.length)state({playing:!s.playing})}},
    {label:'Toggle shot loop',shortcut:'L',run:()=>state({loop:!s.loop})},
    {label:'Back one frame',shortcut:',',run:()=>step(-1)},
    {label:'Forward one frame',shortcut:'.',run:()=>step(1)},
    {label:'Mute or unmute',run:()=>state({muted:!s.muted})},
    {label:'Frame left',shortcut:'1',run:()=>preset(.25)},
    {label:'Frame center',shortcut:'2',run:()=>preset(.5)},
    {label:'Frame right',shortcut:'3',run:()=>preset(.75)},
    {label:'Manual split-stack',shortcut:'4',run:()=>setLayout('split_stack',true)},
    {label:'Blur-fit',shortcut:'5',run:()=>setLayout('blur_fit',true)},
    {label:'Crop layout',run:()=>setLayout('crop')},
    {label:'AI Shot Editor',shortcut:'E',run:()=>document.getElementById('ai-edit-prompt')?.focus()},
    {label:'Add or update keyframe',shortcut:'K',run:keyframe},
    {label:'Clear keyframes',run:clearKeys},
    {label:'Split at playhead',shortcut:'S',run:split},
    {label:'Merge with next shot',run:merge},
    {label:'Delete shot',shortcut:'Delete',run:deleteShot},
    {label:'Reset shot to AI plan',shortcut:'R',run:reset},
    {label:'Undo',shortcut:'Ctrl+Z',run:()=>history(true)},
    {label:'Redo',shortcut:'Ctrl+Y',run:()=>history(false)},
    {label:'Show all shots',run:()=>state({scope:'all',filter:''})},
    {label:'Show review queue',run:()=>state({scope:'flagged',filter:''})},
    ...filters.map(filter=>({label:`Filter ${words(filter)}`,run:()=>state({filter})})),
    ...Object.entries(styles).map(([id,label])=>({label:`Re-plan · ${label}`,run:()=>void replan(id as Style)})),
    {label:'Export 9:16',run:()=>state({exportOpen:true})},
    {label:'Export · Mezzanine CQ 18',run:()=>state({exportOpen:true,exportPreset:'mezzanine'})},
    {label:'Export · High CQ 15',run:()=>state({exportOpen:true,exportPreset:'high'})},
    {label:'Export · Lossless',run:()=>state({exportOpen:true,exportPreset:'lossless'})},
    {label:'Keyboard shortcuts',shortcut:'?',run:()=>state({palette:'help'})},
    ...s.entries.map((e,i)=>({label:`Jump to shot ${i+1} · ${timecode(e.start,s.project?.fps??30)}`,run:()=>go(e.start)})),
  ]
  useEffect(()=>{setQuery('');setIndex(0)},[s.palette])
  if(!s.palette)return null
  const help=s.palette==='help'
  const results=help?actions.filter(a=>a.shortcut):actions.filter(a=>
    query.toLowerCase().trim().split(/\s+/).every(word=>a.label.toLowerCase().includes(word))).slice(0,80)
  function run(action?:Action) { if(action){close();action.run()} }
  return <div className="palette-backdrop" onMouseDown={e=>{if(e.currentTarget===e.target)close()}}>
    <section role="dialog" aria-modal="true" aria-label={help?'Keyboard shortcuts':'Commands'} className="command-palette">
      <header>{help?<strong>Keyboard shortcuts</strong>:<>
        <Search size={17}/><input autoFocus placeholder="Search commands or jump to a shot" aria-label="Search commands"
          value={query} onChange={e=>{setQuery(e.target.value);setIndex(0)}} onKeyDown={e=>{
            if(e.key==='ArrowDown'||e.key==='ArrowUp') {
              e.preventDefault()
              const next=Math.max(0,Math.min(results.length-1,index+(e.key==='ArrowDown'?1:-1)))
              setIndex(next);document.getElementById(`command-${next}`)?.scrollIntoView({block:'nearest'})
            }
            if(e.key==='Enter')run(results[index])
          }}/></>}
        <button aria-label="Close" onClick={close}><X size={17}/></button>
      </header>
      <div className="command-results">
        {help&&<div className="shortcut-row"><span>Open command palette</span><kbd>Ctrl+K</kbd></div>}
        {results.map((a,i)=>help?<div className="shortcut-row" key={a.label}><span>{a.label}</span><kbd>{a.shortcut}</kbd></div>:
          <button key={a.label} id={`command-${i}`} className={i===index?'selected':''} onClick={()=>run(a)}>
            {a.label}{a.shortcut&&<kbd>{a.shortcut}</kbd>}</button>)}
        {!results.length&&<p className="empty">No matching commands.</p>}
      </div>
    </section>
  </div>
}
