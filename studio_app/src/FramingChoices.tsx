import { useState } from 'react'
import { api, timecode, words } from './model'
import type { Entry } from './model'
import { applyFraming,applyMerged,useStudio } from './store'

type Choices = {frames:number[]; choices:{title:string; entry:Entry; preview:string}[]}
type Props = {entryId:number; projectId:string; revision:string; fps:number; disabled:boolean}

export default function FramingChoices({entryId,projectId,revision,fps,disabled}:Props) {
  const [result,setResult]=useState<Choices>()
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  async function compare() {
    setBusy(true)
    setError('')
    try {
      setResult(await api<Choices>(`/api/shot/${entryId}/framings?rev=${encodeURIComponent(revision)}`,
        'GET',undefined,projectId))
    } catch(e) { setError(String(e)) }
    finally { setBusy(false) }
  }
  return <div className="framing-choices">
    <button id="compare-framings" className="wide" disabled={busy||disabled} aria-expanded={!!result}
      onClick={()=>result?setResult(undefined):void compare()}>
      {busy?'Preparing previews…':result?'Close comparison':'Compare framings'}
    </button>
    {error&&<p role="alert">{error}</p>}
    {result&&<>
      <p className="time">{result.frames.map(frame=>timecode(frame,fps)).join(' · ')}</p>
      {result.choices.map(({title,entry,preview},i)=><figure key={title} onMouseEnter={()=>useStudio.setState({hoverEntry:entry})} onMouseLeave={()=>useStudio.setState({hoverEntry:undefined})}>
        <figcaption><strong>{title}</strong>
          {i>0&&<button disabled={disabled} aria-label={'Apply '+title}
            onClick={()=>entry.split_kind==='cross_shot'?applyMerged(entry):applyFraming(entry,projectId,revision)}>Apply</button>}</figcaption>
        <img src={preview} alt={title+' at the sampled times'} />
        <small>{entry.framing_rationale}</small>
        <small>{entry.eyeline_in_band!==undefined&&`Eyeline ${Math.round(entry.eyeline_in_band*100)}% `}{entry.clip_rate!==undefined&&`Clip ${Math.round(entry.clip_rate*100)}%`}</small>
        {entry.risk_note&&<small>{words(entry.flag_reason??'Review')} · {entry.risk_note}</small>}
      </figure>)}
    </>}
  </div>
}
