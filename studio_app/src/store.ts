import { create } from 'zustand'
import { api, at, basicPose, clamp, clampPose, interpolation, normalTime, pose, transforms } from './model'
import type { Entry, Layout, Media, Pose, Project } from './model'

type Draft = { id: number; index: number; point: Pose }
type History = { past: Entry[][]; future: Entry[][] }
type State = {
  project?: Project; media?: Media; entries: Entry[]; selected?: number; frame: number
  seek?: { frame: number; nonce: number }; playing: boolean; loop: boolean; boxIndex: number
  speed: number; volume: number; muted: boolean; overlay: boolean; safe: boolean
  scope: 'flagged' | 'all'; filter: string; saving: 'Saved' | 'Saving…' | 'Save failed'; error?: string
  draft?: Draft; history: History
}
export const useStudio = create<State>(() => ({
  entries: [], frame: 0, playing: false, loop: false, boxIndex: 0, speed: 1, volume: .75,
  muted: false, overlay: false, safe: false, scope: 'flagged', filter: '', saving: 'Saved',
  history: { past: [], future: [] },
}))
const get = useStudio.getState, set = useStudio.setState
let version = '', dirty = false, timer: ReturnType<typeof setTimeout> | undefined
let inflight: Promise<void> | undefined
let nonce = 0

export const current = (s: State) => s.entries.find(e => e.id === s.selected)
export const visible = (s: State) => s.entries.filter(e =>
  (s.scope === 'all' || e.needs_review || s.filter === 'MANUAL' && e.source === 'manual_ui') &&
  (!s.filter || (s.filter === 'MANUAL' ? e.source === 'manual_ui' :
    s.filter === 'BLUR' ? e.mode === 'blur_fit' : e.qc_flags?.includes(s.filter) || e.flag_reason === s.filter)))

export async function load() {
  try {
    const project = await api<Project>('/api/project')
    version = project.revision
    const entries = project.plan.entries
    const e = entries.find(e => e.needs_review) ?? entries[0]
    set({ project, media:project.media, entries, frame:e?.start ?? 0, selected:e?.id,
      seek:{frame:e?.start ?? 0,nonce:++nonce} })
  } catch (error) { set({ error:String(error) }) }
}
async function drain() {
  while (dirty) {
    dirty=false
    try {
      const result=await api<{revision:string}>('/api/plan','PUT',{revision:version,entries:get().entries})
      version=result.revision
    } catch (error) {
      dirty=true
      set({saving:'Save failed',error:String(error)})
      throw error
    }
  }
  set({saving:'Saved',error:undefined})
}
export async function flush() {
  clearTimeout(timer)
  if (!inflight && dirty) inflight=drain().finally(() => { inflight=undefined })
  await inflight
}
function queue(immediate = true) {
  dirty=true
  set({saving:'Saving…'})
  clearTimeout(timer)
  if (immediate) void flush().catch(() => {})
  else timer=setTimeout(() => void flush().catch(() => {}),240)
}
function replace(entries: Entry[], immediate=true) {
  const s=get()
  set({entries, selected:at(entries,s.frame)?.id, draft:undefined,
    history:{past:[...s.history.past.slice(-99),s.entries],future:[]}})
  queue(immediate)
}
function update(fn: (e:Entry) => Entry, immediate=true) {
  const s=get(), selected=current(s)
  if (!selected) return
  const changed=fn(selected)
  if (changed!==selected) replace(s.entries.map(e=>e.id===selected.id?changed:e),immediate)
}
const manual = (e:Entry): Entry => ({...e,source:'manual_ui',approved:false})
export function go(frame: number) {
  const {project,entries}=get()
  if (!project) return
  const target=clamp(Math.round(frame),0,(project.plan.source_frames ?? project.plan.first+project.plan.frames)-1)
  set({frame:target,selected:at(entries,target)?.id,seek:{frame:target,nonce:++nonce},draft:undefined})
}
export function tick(frame: number) {
  const s=get()
  if (frame!==s.frame) set({frame,selected:at(s.entries,frame)?.id})
}
export function navigate(delta: number, flagged = false) {
  const s=get(), entries=flagged?s.entries.filter(e=>e.needs_review):visible(s)
  const next=delta>0 ? entries.find(e=>e.start>s.frame) ?? entries[0]
    : entries.findLast(e=>e.end<s.frame) ?? entries.at(-1)
  if (next) go(next.start)
}
export function approve() {
  update(e=>({...e,approved:true,needs_review:false,flag_reason:null}))
  navigate(1,true)
}
export function history(undo: boolean) {
  const s=get(), {past,future}=s.history
  const entries=undo?past.at(-1):future[0]
  if (!entries) return
  set({entries,selected:at(entries,s.frame)?.id,draft:undefined,
    history:undo?{past:past.slice(0,-1),future:[s.entries,...future]}
      :{past:[...past,s.entries],future:future.slice(1)}})
  queue()
}
export function setLayout(mode: Layout, toggle=false) {
  const s=get()
  if (!s.project) return
  const plan=s.project.plan
  update(e=>{
    const layout=toggle && e.mode===mode?'crop':mode
    return manual({...e,mode:layout,...(layout==='split_stack'?{
      top_box:e.top_box ?? clampPose(plan,{x:.32,y:.5,zoom:1},true),
      bottom_box:e.bottom_box ?? clampPose(plan,{x:.68,y:.5,zoom:1},true),
    }:{})})
  })
}
export function addKey(e:Entry, frame:number, p:Pose): Entry {
  const t=normalTime(e,frame)
  return {...e,interpolation:interpolation(e)==='static'?'linear':interpolation(e),
    keyframes:[...(e.keyframes ?? []).filter(k=>Math.abs(k.t_norm-t)>1e-8),{...p,t_norm:t}].sort((a,b)=>a.t_norm-b.t_norm)}
}
export function updateEntry(patch: Partial<Entry>) { update(e=>manual({...e,...patch})) }
export function keyframe() {
  const {frame,draft}=get()
  update(e=>e.mode==='crop'?manual(addKey(e,frame,draft?.point ?? pose(e,frame))):e)
}
export function placement(p:Pose,index:number,draft=false,debounce=false) {
  const s=get(), e=current(s)
  if (!e || !s.project || e.mode==='blur_fit') return
  const point=clampPose(s.project.plan,p,e.mode==='split_stack')
  if (draft) { set({draft:{id:e.id,index,point}}); return }
  update(row=>manual(row.mode==='split_stack'?{...row,[index?'bottom_box':'top_box']:point}
    :interpolation(row)!=='static' && row.keyframes?.length?addKey(row,s.frame,point):{...row,...point}),!debounce)
}
export function preset(x:number) {
  const s=get()
  let e=current(s)
  if (!e) return
  if (e.mode==='blur_fit') { setLayout('crop'); e=current(get())! }
  const i=e.mode==='split_stack'?s.boxIndex:0
  placement({...transforms(e,s.frame)[i],x},i)
}
function trim(e:Entry,start:number,end:number):Entry {
  const result={...e,start,end}
  if (!e.keyframes?.length || interpolation(e)==='static') return result
  const frames=interpolation(e)==='ease_in_out'?Array.from({length:end-start+1},(_,i)=>start+i):
    [...new Set([start,end,...e.keyframes.map(k=>Math.round(e.start+k.t_norm*(e.end-e.start))).filter(x=>x>=start&&x<=end)])].sort((a,b)=>a-b)
  return {...result,interpolation:'linear',keyframes:frames.map(f=>({...pose(e,f),t_norm:normalTime(result,f)}))}
}
const newId=(entries:Entry[])=>entries.reduce((max,e)=>Math.max(max,e.id),-1)+1
export function split() {
  const s=get(), e=current(s)
  if (!e || e.start>=s.frame || e.end<s.frame) return
  replace(s.entries.flatMap(row=>row.id!==e.id?[row]:[manual(trim(row,row.start,s.frame-1)),
    manual({...trim(row,s.frame,row.end),id:newId(s.entries),real_cut:false})]))
}
export function merge() {
  const s=get(), i=s.entries.findIndex(e=>e.id===s.selected), a=s.entries[i], b=s.entries[i+1]
  if (!a || !b) return
  const ratio=(a.end-a.start)/Math.max(1,b.end-a.start)
  replace([...s.entries.slice(0,i),manual({...a,end:b.end,
    keyframes:a.keyframes?.map(k=>({...k,t_norm:k.t_norm*ratio}))}),...s.entries.slice(i+2)])
}
export function reset() {
  const s=get(), e=current(s)
  if (!e || !s.project) return
  const pieces=s.project.baseline.filter(b=>b.start<=e.end && b.end>=e.start)
    .map((b,i)=>({...trim(b,Math.max(b.start,e.start),Math.min(b.end,e.end)),id:newId(s.entries)+i}))
  if (pieces.length) replace(s.entries.flatMap(row=>row.id===e.id?pieces:[row]))
}
export const clearKeys=()=>{const s=get(); update(e=>manual({...e,...(e.keyframes?.length?pose(e,s.frame):basicPose(e)),keyframes:[],interpolation:'static'}))}
