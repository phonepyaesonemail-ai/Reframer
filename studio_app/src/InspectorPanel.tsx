import { useState } from 'react'
import { Check, ChevronDown, Crosshair, DiamondPlus, Flag, Focus, RotateCcw, ScanLine, Scissors, Sparkles, Trash2 } from 'lucide-react'
import { activeArea, cameraEntry, cameraFrame, clampPose, interpolation, MAX_ZOOM, pose, timecode, words } from './model'
import type { Interpolation } from './model'
import FramingChoices from './FramingChoices'
import { acceptAI, discardAI, previewAI, toggleMotion, reverseShots,reverseMerge,unmerge,syncMode,applySplitSuggestion, approve, canDeleteShot, canMerge, clearKeys, current, deleteKey, deleteShot, flag, goToCameraKey, keyframe, merge, placement, preset, reset, restoreTimeline, setInterpolation, setLayout, split, toggleTracking, useStudio } from './store'

export default function InspectorPanel() {
  const s=useStudio(),e=current(s),project=s.project
  const [prompt,setPrompt]=useState('')
  if(!e||!project)return <aside className="pane inspector">
    <div className="pane-heading"><Focus size={15}/> Inspector</div>
    <div className="empty">
      {project&&!s.entries.length?'The timeline is empty.':'Select a shot.'}
      {project&&!s.entries.length&&project.baseline.length>0&&<p><button onClick={restoreTimeline}>
        <RotateCcw size={14}/> Restore AI Timeline
      </button></p>}
    </div>
  </aside>
  const isSplit=e.mode==='split_stack', i=isSplit?s.boxIndex:0, motion=cameraEntry(e,i)
  const p=s.draft?.id===e.id&&s.draft.index===i?s.draft.point:
    clampPose(project.plan,pose(motion,cameraFrame(e,i,s.frame)),isSplit,motion)
  const fields=[['x','Position X',0,1,.001],['y','Position Y',0,1,.001],['zoom','Zoom',1,MAX_ZOOM,.01]] as const
  const aperture=activeArea(project.plan,motion)
  const tightZoom=p.zoom>(aperture.h>=1800?2.8:2.2)
  const selectPanel=(index:number)=>useStudio.setState({boxIndex:index,draft:undefined})
  const castMap=project.cast_by_track?.[e.shot_id]
  const cast=castMap ? (e.two_shot_tracks??(e.selected_track?.[0]==='faces'?[e.selected_track[1]]:[]))
    .map(id=>castMap[id]).filter(Boolean).join(' & ') : e.direction?.cast_id??project.cast[e.id]
  const pair=reverseShots()[0]
  const node=project.plan.scene_graph?.nodes[e.shot_id]
  const movable=e.mode!=='blur_fit'
  const activeMotion=movable&&motion.interpolation!=='static'&&!!motion.keyframes?.length
  const chips=isSplit ? ['Swap panels','No zoom',e.split_kind==='cross_shot'?'Unmerge':'Make static'] :
    [(project.plan.scene_graph?.nodes[e.shot_id]?.front_count??0)>1?'Focus other person':'Make static',
      pair!==undefined?'Merge reverse split':'Steady, no zoom','Blur-Fit']
  const send=(text:string)=>{
    setPrompt(text)
    if(text==='Merge reverse split')
      text=`Merge with the ${pair!==undefined&&pair<e.shot_id?'previous':'next'} shot as a reverse-angle split screen`
    if(text==='Focus other person'&&cast)text=`Focus on the other numbered person instead of cast ${cast}`
    void previewAI(text)
  }
  return <aside className="pane inspector">
    <div className="pane-heading"><Focus size={15}/> Inspector <span className="time">#{s.entries.indexOf(e)+1}</span></div>
    <div className="inspector-scroll">
      <div className="inspector-section ai-editor">
        <h3><Sparkles size={14}/> AI Shot Editor <kbd>E</kbd></h3>
        <form onSubmit={event=>{event.preventDefault();send(prompt);document.getElementById('ai-edit-prompt')?.blur()}}>
          <input id="ai-edit-prompt" aria-label="AI Shot Editor prompt" placeholder="Tell AI how to edit this shot…"
            value={prompt} maxLength={600} onChange={event=>setPrompt(event.target.value)}/>
          <button disabled={s.aiWorking||!!s.working||!prompt.trim()}>Preview</button>
        </form>
        <div className="ai-chips">
          {(s.aiReply?.clarification_choices.length?s.aiReply.clarification_choices:chips).map(label=>
            <button key={label} disabled={s.aiWorking||!!s.working} onClick={()=>send(label)}>{label}</button>)}
        </div>
        {s.aiWorking&&<div className="ai-progress"><p role="status">{s.aiStatus}</p><button onClick={discardAI}>Cancel</button></div>}
        {s.aiError&&<p role="alert" className="warn">{s.aiError}</p>}
        {s.aiReply&&<p role="status">{s.aiReply.assistant_reply}</p>}
        {s.aiPreview&&<div className="ai-actions">
          <button className="selected" onClick={acceptAI}>Accept <kbd>Enter</kbd></button>
          <button onClick={discardAI}>Discard <kbd>Esc</kbd></button>
        </div>}
      </div>
      <fieldset className="ai-existing-controls" disabled={!!s.aiPreview}>
      <div className="inspector-section"><h3>Framing</h3>
        <div className="segments">{(['Left','Center','Right'] as const).map((label,j)=><button key={label} onClick={()=>preset([.25,.5,.75][j])}>{label} <kbd>{j+1}</kbd></button>)}</div>
        <div className="segments layout-picker">
          <button className={e.mode==='crop'?'selected':''} onClick={()=>setLayout('crop')}>Crop</button>
          <button className={e.mode==='blur_fit'?'selected':''} onClick={()=>setLayout('blur_fit')}>Blur-Fit</button>
          <button className={isSplit?'selected':''} onClick={()=>setLayout('split_stack')}>Manual Split</button>
        </div>
        {e.suggested_split_stack&&<button className="wide" onClick={applySplitSuggestion}>
          Apply Suggested Split <kbd>Shift+4</kbd>
        </button>}
        {(pair!==undefined||node?.subjects.some(subject=>subject.is_ots_occluder))&&e.split_kind!=='cross_shot'&&
          <p className="muted">This angle may show a foreground back. Manual Split lets you frame both panels.</p>}
        {reverseShots().map(id=><button key={id} className="wide" onClick={()=>void reverseMerge(id)}>Merge Reverse Shot #{id} instead</button>)}
        {e.split_kind==='cross_shot'&&<>
          <div className="segments">{(['lip_sync_turn','parallel_stretch','condense_beat'] as const).map((m,i)=>
            <button key={m} className={e.split_sync_mode===m?'selected':''} onClick={()=>syncMode(m)}>{['Lip-Sync Turn','Parallel Stretch','Condense Beat'][i]}</button>)}</div>
          <button className="wide" onClick={unmerge}>Unmerge to Sequential Cuts</button></>}
        {isSplit&&<div className="segments"><button className={i===0?'selected':''} aria-pressed={i===0} onClick={()=>selectPanel(0)}>Top A {e.top_panel&&`(Shot #${e.top_panel.shot_id})`}</button>
          <button className={i===1?'selected':''} aria-pressed={i===1} onClick={()=>selectPanel(1)}>Bottom B {e.bottom_panel&&`(Shot #${e.bottom_panel.shot_id})`}</button></div>}
        <FramingChoices key={JSON.stringify([project.id,e.id,s.committed])} entryId={e.id}
          projectId={project.id} revision={s.committed} fps={project.fps}
          disabled={!!s.working||!!s.draft||s.saving!=='Saved'}/>
      </div>
      <div className="inspector-section"><h3>Transform {isSplit&&<small>{i?'Bottom B':'Top A'}</small>}</h3>
        {fields.map(([key,label,min,max,step])=><label className="transform-row" key={key}><span>{key==='zoom'?`Zoom ${p.zoom.toFixed(2)}x`:label}</span>
          <input type="range" aria-label={label} min={min} max={max} step={step} value={p[key]}
            disabled={!movable} aria-valuetext={key==='zoom'?`${p.zoom.toFixed(2)}x`:undefined} onChange={v=>placement({...p,[key]:+v.target.value},i,true)}
            onPointerUp={v=>placement({...p,[key]:+v.currentTarget.value},i)}
            onBlur={()=>{if(useStudio.getState().draft)placement(p,i)}}
            onKeyUp={()=>{if(useStudio.getState().draft)placement(p,i)}}/>
          <input type="number" aria-label={label+' value'} key={`${e.id}-${i}-${p[key].toFixed(3)}`} min={min} max={max} step={step}
            defaultValue={p[key].toFixed(key==='zoom'?2:3)} disabled={e.mode==='blur_fit'}
            onBlur={v=>{const n=Number(v.currentTarget.value); if(v.currentTarget.value&&Number.isFinite(n)&&n!==p[key])placement({...p,[key]:n},i,false,true)}}
            onKeyDown={v=>{if(v.key==='Enter')v.currentTarget.blur()}}/></label>)}
        {movable&&tightZoom&&<p className="muted">At {p.zoom.toFixed(2)}x, the smaller crop may look softer on export.</p>}
      </div>
      <div className="inspector-section"><h3>Motion</h3>
        <button className={`wide ${s.trackMode?'selected':''}`} disabled={!!s.working}
          aria-pressed={s.trackMode} onClick={toggleTracking}><Crosshair size={14}/> AI Track Object <kbd>T</kbd>
          <span className={`tracking-status ${s.trackMode?'armed':''}`}><i/>Tracking Picker: {s.trackMode?'ON':'OFF'}</span></button>
        <div className="motion-state">
          <span>{activeMotion?`Motion: Tracking Active (${motion.keyframes?.length} keyframes)`:'Motion: Static Lock'}</span>
          {movable&&(motion.keyframes?.length||e.mode==='crop')?<button onClick={toggleMotion}>
            {activeMotion?'Lock Camera':motion.keyframes?.length?'Resume Motion':'Pick Tracking Point'}</button>:null}
        </div>
        <select aria-label="Interpolation" value={interpolation(motion)} disabled={!movable}
          onChange={v=>setInterpolation(v.target.value as Interpolation)}>
          <option value="static">Static</option><option value="linear">Linear</option><option value="ease_in_out">Ease-In-Out</option></select>
        <button className="wide" disabled={!movable} onClick={keyframe}><DiamondPlus size={14}/> Add / Update Keyframe <kbd>K</kbd></button>
        {movable&&!!motion.keyframes?.length&&<div className="keys">
          {motion.keyframes.map(k=><div className="key-row" key={k.t_norm}>
            <button className="time" onClick={()=>goToCameraKey(k.t_norm)}>{timecode(Math.round(motion.start+k.t_norm*(motion.end-motion.start)),project.fps)}</button>
            <span className="time">{k.x.toFixed(2)} · {k.y.toFixed(2)} · {k.zoom.toFixed(2)}×</span>
            <button aria-label="Delete keyframe" onClick={()=>deleteKey(k.t_norm)}><Trash2 size={13}/></button>
          </div>)}
          <button onClick={clearKeys}>Clear keyframes</button></div>}
      </div>
      <div className="inspector-section"><h3>Shot</h3>
        <button className={`wide ${e.manual_flag?'selected':''}`} aria-pressed={!!e.manual_flag}
          onClick={flag}><Flag size={14}/> {e.manual_flag?'Unflag':'Flag'} <kbd>F</kbd></button>
        <div className="action-grid"><button disabled={s.frame<=e.start} onClick={split}><Scissors size={14}/> Split at Playhead</button>
          <button disabled={!canMerge(s)} onClick={merge}>Merge with Next</button></div>
        <button className="wide delete-shot" disabled={!canDeleteShot(s)} onClick={deleteShot}>
          <Trash2 size={14}/> Delete Shot <kbd>Del</kbd>
        </button>
        <button className="wide" onClick={reset}><RotateCcw size={14}/> Reset to AI Plan</button>
      </div>
      <details className="inspector-section insight" open><summary><ScanLine size={14}/> AI Director's Ledger <ChevronDown size={13}/></summary>
        {e.qc_flags?.includes('ZOOM_FRAMING')&&<span className="badge zoom-framing">Zoom Framing</span>}
        <div className="insight-line"><strong>{e.editorial_decision?.shot_grammar||words(e.direction?.shot_intent)||'Unclassified'}</strong>
          <span>{e.direction?.confidence===undefined?'—':`${Math.round(e.direction.confidence*100)}% confidence`}</span></div>
        <div className="insight-line"><span>Cast {cast||'—'}</span><span>QC {e.qc_score??'—'}</span></div>
        {e.qc_flags?.length? <div className="warn">{e.qc_flags.map(words).join(' · ')}</div>:null}
        {e.editorial_decision&&<div><strong>Cut Reason</strong><p>{e.editorial_decision.cut_reason}</p></div>}
        {e.narrative_beat&&<div><strong>Narrative Beat</strong><p>{e.editorial_decision?.narrative_beat??e.narrative_beat}</p></div>}
        {(e.framing_rationale||e.direction?.reason)&&<div><strong>Framing Rationale</strong>
          <p>{e.editorial_decision?.framing_rationale??e.framing_rationale??e.direction?.reason}</p></div>}
        {e.editorial_decision&&<details><summary>Why Alternatives Were Rejected</summary><ul>{e.editorial_decision.rejected_alternatives.map(s=><li key={s}>{s}</li>)}</ul></details>}
        {e.needs_review&&<div className="warn">{e.editorial_decision?.review_prompt??e.risk_note}</div>}
        <div><strong>QC Risk Note</strong><p>{e.risk_note??'No QC concern detected.'}</p></div>
      </details>
      </fieldset>
    </div>
    <button className="approve" disabled={!!s.aiPreview} onClick={approve}><Check size={16}/> Approve & Next Flag <kbd>Space</kbd></button>
  </aside>
}
