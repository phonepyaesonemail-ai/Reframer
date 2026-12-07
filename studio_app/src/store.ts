import { create } from 'zustand'
import { activateProject, api, at, basicPose, clampPose, interpolation, normalTime, pose, transforms } from './model'
import type { Entry, Keyframe, Layout, Media, Plan, Pose, Project, Style } from './model'

type Draft = { id: number; index: number; point: Pose; node?: number }
type History = { past: Entry[][]; future: Entry[][] }
type State = {
  project?: Project; media?: Media; entries: Entry[]; selected?: number; frame: number
  seek?: { frame: number; nonce: number }; playing: boolean; loop: boolean; boxIndex: number
  speed: number; volume: number; muted: boolean; overlay: boolean; safe: boolean
  scope: 'flagged' | 'all'; filter: string; saving: 'Saved' | 'Saving…' | 'Save failed'; error?: string
  draft?: Draft; history: History; motionTrail: boolean; trackMode: boolean; working?: string
  palette?: 'commands' | 'help'; exportOpen: boolean; sharpenZoom: boolean; exportPreset: 'mezzanine'|'high'|'lossless'
  projectPicker: boolean; committed: string
}
export const useStudio = create<State>(() => ({
  entries: [], frame: 0, playing: false, loop: false, boxIndex: 0, speed: 1, volume: .75,
  muted: false, overlay: false, safe: false, scope: 'flagged', filter: '', saving: 'Saved',
  history: { past: [], future: [] }, motionTrail:false, trackMode:false, exportOpen:false,
  sharpenZoom:false, exportPreset:'mezzanine', projectPicker:false, committed:'',
}))
const get = useStudio.getState, set = useStudio.setState
let version = '', dirty = false, timer: ReturnType<typeof setTimeout> | undefined
let inflight: Promise<void> | undefined
let nonce = 0

export const current = (s: State) => s.entries.find(e => e.id === s.selected)
export const canDeleteShot = (s: State) => s.selected!==undefined&&!s.working
export function canMerge(s: State) {
  const index = s.entries.findIndex(e=>e.id===s.selected)
  return index>=0 && s.entries[index+1]?.start===s.entries[index].end+1
}
export const matches = (e:Entry, scope:State['scope'], filter:string) => filter ?
  e.qc_flags?.includes(filter) || e.flag_reason===filter :
  scope==='all' || e.needs_review
export const visible = (s: State) => s.entries.filter(e=>matches(e,s.scope,s.filter))

export async function load(id?:string) {
  if(get().working)return
  set({working:'Opening project…'})
  try {
    await flush()
    const project = await api<Project>('/api/project','GET',undefined,id??'')
    activateProject(project.id)
    version = project.revision
    const entries = project.plan.entries
    const e = entries.find(e => e.needs_review) ?? entries[0]
    const frame = e?.start ?? project.plan.first
    set({ project, media:project.media, entries, frame, selected:e?.id,
      seek:{frame,nonce:++nonce}, committed:version,
      trackMode:false, playing:false, filter:'', draft:undefined, error:undefined,
      history:{past:[],future:[]} })
  } catch (error) { set({ error:String(error) }) }
  finally { set({working:undefined}) }
}
async function drain() {
  while (dirty) {
    dirty=false
    try {
      const result=await api<{revision:string;entries:Entry[]}>('/api/plan','PUT',{revision:version,entries:get().entries})
      version=result.revision
      if(!dirty)set({entries:result.entries,committed:version})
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
  if(s.working)return
  set({entries, ...selection(entries,s.frame), draft:undefined,
    history:{past:[...s.history.past.slice(-99),s.entries],future:[]}})
  queue(immediate)
}
function update(fn: (e:Entry) => Entry, immediate=true) {
  const s=get(), selected=current(s)
  if (!selected || s.working) return
  const changed=fn(selected)
  if (changed!==selected) replace(s.entries.map(e=>e.id===selected.id?changed:e),immediate)
}
function tag(e:Entry):Entry {
  const flags=(e.qc_flags??[]).filter(f=>!['BLUR_FIT','SPLIT_STACK','MANUAL_FLAG'].includes(f))
  if(e.mode==='blur_fit')flags.push('BLUR_FIT')
  if(e.mode==='split_stack')flags.push('SPLIT_STACK')
  if(e.manual_flag)flags.push('MANUAL_FLAG')
  const needs_review=!!(e.manual_flag||(!e.approved&&flags.length))
  return {...e,qc_flags:flags,needs_review,flag_reason:needs_review?flags[0]:null}
}
const manual = (e:Entry): Entry => tag({...e,source:'manual_ui',approved:false,qc_flags:[]})
function selection(entries:Entry[],frame:number,backward=false) {
  const row = at(entries,frame)
  if(row)return {frame,selected:row.id}
  const after = entries.find(e=>e.start>frame),before = entries.findLast(e=>e.end<frame)
  if((backward||!after)&&before)return {frame:before.end,selected:before.id}
  return {frame:after?.start??frame,selected:after?.id}
}
export function go(frame: number) {
  const s=get()
  if (!s.entries.length) return
  const target=selection(s.entries,Math.round(frame),frame<s.frame)
  set({...target,seek:{frame:target.frame,nonce:++nonce},draft:undefined})
}
export function tick(frame: number) {
  const s=get()
  if(frame===s.frame||!s.entries.length)return
  const row = at(s.entries,frame)
  if(row) {
    set({frame,selected:row.id})
  } else {
    if(frame>s.entries.at(-1)!.end)set({playing:false})
    go(frame)
  }
}
export function navigate(delta: number, flagged = false) {
  const s=get(), entries=flagged?s.entries.filter(e=>e.needs_review):visible(s)
  const next=delta>0 ? entries.find(e=>e.start>s.frame) ?? entries[0]
    : entries.findLast(e=>e.end<s.frame) ?? entries.at(-1)
  if (next) go(next.start)
}
export function approve() {
  update(e=>tag({...e,approved:true}))
  navigate(1,true)
}
export function history(undo: boolean) {
  const s=get(), {past,future}=s.history
  if(s.working)return
  const entries=undo?past.at(-1):future[0]
  if (!entries) return
  const target=selection(entries,s.frame)
  set({entries,...target,draft:undefined,playing:false,trackMode:false,
    seek:{frame:target.frame,nonce:++nonce},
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
      top_box:e.top_box ?? clampPose(plan,{x:.32,y:.5,zoom:1},true,e),
      bottom_box:e.bottom_box ?? clampPose(plan,{x:.68,y:.5,zoom:1},true,e),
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
  const point=clampPose(s.project.plan,p,e.mode==='split_stack',e)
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
  if (!a || !b || b.start!==a.end+1) return
  const ratio=(a.end-a.start)/Math.max(1,b.end-a.start)
  replace([...s.entries.slice(0,i),manual({...a,end:b.end,
    keyframes:a.keyframes?.map(k=>({...k,t_norm:k.t_norm*ratio}))}),...s.entries.slice(i+2)])
}
export function deleteShot() {
  const s=get()
  if(!canDeleteShot(s))return
  const entries = s.entries.filter(e=>e.id!==s.selected)
  set({playing:false,trackMode:false})
  replace(entries)
  go(get().frame)
}

export function restoreTimeline() {
  const s=get()
  if(s.entries.length||!s.project?.baseline.length)return
  replace(s.project.baseline)
  go(get().frame)
}
export function reset() {
  const s=get(), e=current(s)
  if (!e || !s.project) return
  const pieces=s.project.baseline.filter(b=>b.start<=e.end && b.end>=e.start)
    .map((b,i)=>({...trim(b,Math.max(b.start,e.start),Math.min(b.end,e.end)),id:newId(s.entries)+i}))
  if (pieces.length) replace(s.entries.flatMap(row=>row.id===e.id?pieces:[row]))
}
export const clearKeys=()=>{const s=get(); update(e=>manual({...e,...(e.keyframes?.length?pose(e,s.frame):basicPose(e)),keyframes:[],interpolation:'static'}))}
export const flag = () => update(e=>tag({...e,manual_flag:!e.manual_flag}))
export const applySplitSuggestion = () => update(e=>e.flag_reason==='WIDE_TWO_SHOT'&&e.suggested_split_stack
  ?manual({...e,...e.suggested_split_stack,mode:'split_stack'}):e)
export function toggleTracking() {
  const s=get()
  if(current(s)&&!s.working)set({trackMode:!s.trackMode,playing:false})
}
export function editNode(t:number,p:Pose) {
  const plan=get().project?.plan
  if(!plan)return
  const position=clampPose(plan,p,false,current(get()))
  update(e=>manual({...e,keyframes:e.keyframes?.map(k=>k.t_norm===t?{...k,...position}:k)}))
}
export async function trackObject(x:number,y:number) {
  const s=get(),e=current(s)
  if(!e||s.working)return
  set({working:'Tracking object…',trackMode:false,playing:false,error:undefined})
  try {
    await flush()
    const result=await api<{revision:string;entry:Entry;keyframes:Keyframe[]}>('/api/shot/track-object','POST',
      {id:e.id,revision:version,seed_t_norm:normalTime(e,s.frame),seed_x_norm:x,seed_y_norm:y})
    version=result.revision
    const before=get()
    set({entries:before.entries.map(row=>row.id===e.id?result.entry:row),committed:version,motionTrail:true,
      history:{past:[...before.history.past.slice(-99),before.entries],future:[]}})
  } catch(error){set({error:String(error)})}
  finally{set({working:undefined})}
}
export async function replan(style:Style) {
  const s=get()
  if(!s.project||s.working)return
  set({working:'Updating camera paths…',playing:false,error:undefined})
  try {
    await flush()
    const result=await api<{revision:string;plan:Plan;baseline:Entry[]}>('/api/replan','POST',{revision:version,style})
    version=result.revision
    set({committed:version,entries:result.plan.entries,...selection(result.plan.entries,get().frame),
      project:{...s.project,revision:version,plan:result.plan,baseline:result.baseline},
      history:{past:[],future:[]}})
  } catch(error){set({error:String(error)})}
  finally{set({working:undefined})}
}
