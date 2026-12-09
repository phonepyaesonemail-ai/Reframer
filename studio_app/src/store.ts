import { create } from 'zustand'
import { activeArea, activateProject, api, at, basicPose, cameraEntry, cameraFrame, clampPose, interpolation, normalTime, panelBoxKey, panelKey, pose, transforms } from './model'
import type { CameraMotion, Entry, Interpolation, SyncMode, Keyframe, Layout, Media, Plan, Pose, Project, Style } from './model'

type Draft = { id: number; index: number; point: Pose; node?: number }
type History = { past: Entry[][]; future: Entry[][] }
type AIResponse = {
  proposed_entries: Entry[]; affected_ids: number[]; assistant_reply: string
  clarification_choices: string[]; handoff?: 'click_track'; used_backend: string; latency_ms: number
}
type State = {
  project?: Project; media?: Media; entries: Entry[]; selected?: number; frame: number
  seek?: { frame: number; nonce: number }; playing: boolean; loop: boolean; boxIndex: number
  speed: number; volume: number; muted: boolean; overlay: boolean; safe: boolean
  scope: 'flagged' | 'all'; filter: string; saving: 'Saved' | 'Savingâ€¦' | 'Save failed'; error?: string
  hoverEntry?:Entry; draft?: Draft; history: History; motionTrail: boolean; trackMode: boolean; working?: string
  palette?: 'commands' | 'help'; exportOpen: boolean; sharpenZoom: boolean; exportPreset: 'mezzanine'|'high'|'lossless'
  projectPicker: boolean; committed: string
  aiReply?: AIResponse; aiPreview?: Entry[]; aiWorking: boolean; aiStatus?:string; aiError?:string; trackHint?: string
}
export const useStudio = create<State>(() => ({
  entries: [], frame: 0, playing: false, loop: false, boxIndex: 0, speed: 1, volume: .75,
  muted: false, overlay: false, safe: false, scope: 'flagged', filter: '', saving: 'Saved',
  history: { past: [], future: [] }, motionTrail:false, trackMode:false, exportOpen:false,
  sharpenZoom:false, exportPreset:'mezzanine', projectPicker:false, committed:'', aiWorking:false,
}))
const get = useStudio.getState, set = useStudio.setState
let version = '', dirty = false, timer: ReturnType<typeof setTimeout> | undefined
let inflight: Promise<void> | undefined
let nonce = 0

export const current = (s: State) => s.entries.find(e => e.id === s.selected)
export const playbackEntries = (s: State) => s.aiPreview ?? s.entries
export const playbackEntry = (s: State) => at(playbackEntries(s),s.frame)
export const canDeleteShot = (s: State) => s.selected!==undefined&&!s.working
export function canMerge(s: State) {
  const index = s.entries.findIndex(e=>e.id===s.selected)
  return index>=0 && ![s.entries[index],s.entries[index+1]].some(e=>e?.split_kind==='cross_shot') && s.entries[index+1]?.start===s.entries[index].end+1
}
export const matches = (e:Entry, scope:State['scope'], filter:string) => filter ?
  e.qc_flags?.includes(filter) || e.flag_reason===filter :
  scope==='all' || e.needs_review
export const visible = (s: State) => s.entries.filter(e=>matches(e,s.scope,s.filter))

export async function load(id?:string) {
  if(get().working)return
  set({working:'Opening projectâ€¦'})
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
      trackMode:false, trackHint:undefined, aiPreview:undefined, aiReply:undefined, aiWorking:false,
      aiStatus:undefined, aiError:undefined,
      playing:false, filter:'', draft:undefined, error:undefined,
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
  set({saving:'Savingâ€¦'})
  clearTimeout(timer)
  if (immediate) void flush().catch(() => {})
  else timer=setTimeout(() => void flush().catch(() => {}),240)
}
function replace(entries: Entry[], immediate=true) {
  const s=get()
  if(s.working||s.aiPreview)return
  set({entries, ...selection(entries,s.frame), draft:undefined,
    history:{past:[...s.history.past.slice(-99),s.entries],future:[]}})
  queue(immediate)
}
let aiRequest = 0
let aiAbort:AbortController|undefined
export async function previewAI(prompt: string) {
  const s=get(), entry=current(s)
  if(!prompt.trim()||s.aiWorking)return
  if(!entry||s.frame<entry.start||s.frame>entry.end){set({aiError:'Select a shot at the playhead to preview an edit.'});return}
  if(s.working||s.draft){set({aiError:'Finish the current edit before asking the AI Shot Editor.'});return}
  const token=++aiRequest
  const requestId=globalThis.crypto?.randomUUID?.()??`${Date.now()}-${Math.random()}`
  const abort=new AbortController()
  aiAbort=abort
  const timeout=window.setTimeout(()=>abort.abort('The local AI Director timed out.'),180000)
  const phase=window.setInterval(()=>{
    void api<{phase?:string}>(`/api/shot/ai-edit/status?request_id=${encodeURIComponent(requestId)}`,
      'GET',undefined,s.project?.id,abort.signal).then(status=>{
      if(token===aiRequest&&status.phase)set({aiStatus:status.phase})
    }).catch(()=>{})
  },350)
  set({aiWorking:true,aiReply:undefined,aiPreview:undefined,hoverEntry:undefined,
    aiStatus:'Preparing shot preview…',aiError:undefined,playing:false,trackMode:false,trackHint:undefined,error:undefined})
  try {
    await flush()
    const rev=version
    const result=await api<AIResponse>('/api/shot/ai-edit/preview','POST',
      {revision:rev,id:entry.id,frame:s.frame,prompt:prompt.trim(),panel:s.boxIndex,request_id:requestId},
      s.project?.id,abort.signal)
    const now=get()
    if(token!==aiRequest||now.project?.id!==s.project?.id)return
    if(version!==rev || now.saving!=='Saved' || now.draft){
      set({aiError:'The timeline changed during this request. Run the edit again on the current shot.'});return
    }
    const rows=result.proposed_entries
    set({aiReply:result, aiPreview:rows.length?rows:undefined,
      ...(result.handoff==='click_track'?{trackMode:true,trackHint:result.assistant_reply}:{})})
    if(rows.length||result.handoff==='click_track'){
      set({playing:false})
      go(s.frame)
    }
  } catch(error) {
    if(token===aiRequest)set({aiError:abort.signal.aborted?String(abort.signal.reason):
      error instanceof Error?error.message:String(error)})
  } finally {
    clearInterval(phase);clearTimeout(timeout)
    if(token===aiRequest){aiAbort=undefined;set({aiWorking:false,aiStatus:undefined})}
  }
}
export function discardAI() {
  ++aiRequest
  aiAbort?.abort();aiAbort=undefined
  set({aiPreview:undefined,aiReply:undefined,aiWorking:false,aiStatus:undefined,aiError:undefined,playing:false})
  go(get().frame)
}
export function acceptAI() {
  const s=get()
  if(!s.aiPreview || s.working)return
  set({aiPreview:undefined,aiReply:undefined,playing:false})
  replace(s.aiPreview)
  go(get().frame)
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
  if(e.split_kind==='cross_shot'&&!flags.includes('REVERSE_SHOT_MERGE'))flags.push('REVERSE_SHOT_MERGE')
  const concern=['REVERSE_SHOT_MERGE','ZOOM_FRAMING'].find(f=>flags.includes(f))??flags[0]
  const needs_review=!!(e.manual_flag||(!e.approved&&concern))
  const risk_note=concern==='MANUAL_FLAG'?'An editor marked this shot for review.':concern?e.risk_note:null
  return {...e,qc_flags:flags,needs_review,flag_reason:needs_review?concern??null:null,risk_note}
}
const manual = (e:Entry): Entry => tag({...e,source:'manual_ui',approved:false,qc_flags:[],panel_isolation:undefined,
  framing_rationale:'Preserve the framing selected in Studio.'})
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
  const target=selection(playbackEntries(s),Math.round(frame),frame<s.frame)
  set({...target,selected:at(s.entries,target.frame)?.id??s.selected,
    seek:{frame:target.frame,nonce:++nonce},draft:undefined})
}
export function tick(frame: number) {
  const s=get()
  if(frame===s.frame||!s.entries.length)return
  const row = at(playbackEntries(s),frame)
  if(row) {
    set({frame,selected:at(s.entries,frame)?.id??s.selected})
  } else {
    if(frame>playbackEntries(s).at(-1)!.end)set({playing:false})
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
  if(s.working||s.aiPreview)return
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
    if(e.split_kind==='cross_shot'){
      if(mode==='split_stack')return e
      set({error:'Unmerge the shots before changing layout.'});return e
    }
    const layout=toggle && e.mode===mode?'crop':mode
    const aperture=activeArea(plan,e)
    const half=Math.min(1,aperture.h*9/8/aperture.w)/2.8
    const offset=Math.max(.20,Math.min(half+.008,.5-half))
    return manual({...e,mode:layout,...(layout==='split_stack'?{
      split_kind:'same_shot',
      top_box:e.top_box ?? clampPose(plan,{x:.5-offset,y:.5,zoom:1.4},true,e),
      bottom_box:e.bottom_box ?? clampPose(plan,{x:.5+offset,y:.5,zoom:1.4},true,e),
    }:{split_kind:undefined})})
  })
}
export function reverseShots(){
  const s=get(),e=current(s)
  if(!e||e.split_kind==='cross_shot')return []
  return (s.project?.plan.scene_graph?.edges??[]).filter(edge=>edge.shots.includes(e.shot_id))
    .map(edge=>edge.shots.find(id=>id!==e.shot_id)!).filter(id=>s.entries.some(other=>
      other.shot_id===id && other.split_kind!=='cross_shot' && (e.start===other.end+1||e.end+1===other.start)))
}
export async function reverseMerge(other:number){
  const s=get(),e=current(s)
  if(!e||s.working)return
  try{
    await flush()
    const revision=version
    const entry=await api<Entry>(`/api/shot/${e.id}/reverse/${other}?rev=${revision}`)
    if(get().selected===e.id && get().committed===revision)applyMerged(entry)
  }catch(error){set({error:String(error)})}
}
export function applyMerged(entry:Entry){
  const orig=entry.merged_from_entries
  if(orig?.length!==2)return
  const rows=get().entries
  if(!orig.every(v=>rows.some(r=>r.id===v.id && r.start===v.start && r.end===v.end)))return
  replace(rows.flatMap(r=>r.id===orig[0].id?[entry]:r.id===orig[1].id?[]:[r]))
}
export function unmerge(){
  const s=get(),e=current(s)
  if(!e?.merged_from_entries)return
  replace(s.entries.flatMap(r=>r.id===e.id?e.merged_from_entries!:[r]))
}
export function syncMode(mode:SyncMode){
  const e=current(get())
  if(!e?.top_panel||!e.bottom_panel)return
  const [a,b]=[e.top_panel,e.bottom_panel].sort((a,b)=>a.start-b.start)
  const end=mode==='condense_beat'?a.start+Math.max(a.end-a.start,b.end-b.start):b.end
  updateEntry({split_sync_mode:mode,end,editorial_decision:e.editorial_decision&&{...e.editorial_decision,
    cut_reason:`Paired source shots ${a.shot_id} and ${b.shot_id} using ${mode.replaceAll('_',' ')}.`}})
  if(get().frame>end)go(end)
}
export function addKey(e:Entry, frame:number, p:Pose): Entry {
  const t=normalTime(e,frame)
  return {...e,interpolation:interpolation(e)==='static'?'linear':interpolation(e),
    keyframes:[...(e.keyframes ?? []).filter(k=>Math.abs(k.t_norm-t)>1e-8),{...p,t_norm:t}].sort((a,b)=>a.t_norm-b.t_norm)}
}
export function updateEntry(patch: Partial<Entry>) { update(e=>manual({...e,...patch})) }
export function applyFraming(candidate:Entry, projectId:string, revision:string) {
  const s=get()
  if(s.project?.id!==projectId || s.committed!==revision || s.saving!=='Saved' || s.draft ||
     candidate.id!==s.selected || candidate.source!=='manual_ui' || candidate.mode==='split_stack')return
  update(()=>candidate)
}
export function keyframe() {
  const s=get()
  const entry=current(s)
  if(!entry||!s.project)return
  const plan=s.project.plan, split=entry.mode==='split_stack', index=split?s.boxIndex:0
  updateCamera(index,(camera,frame)=>{
    const point=clampPose(plan,s.draft?.index===index?s.draft.point:pose(camera,frame),split,camera)
    const {keyframes,interpolation}=addKey(camera,frame,point)
    return {keyframes,interpolation}
  })
}
function updateCamera(index:number, change:(camera:Entry,frame:number)=>Partial<Pose>&CameraMotion, immediate=true) {
  const frame=get().frame
  update(e=>{
    if(e.mode==='blur_fit')return e
    const camera=cameraEntry(e,index)
    const {x,y,zoom,...motion}=change(camera,cameraFrame(e,index,frame))
    const box={x:x??camera.x??.5,y:y??camera.y??.5,zoom:zoom??camera.zoom??1}
    return manual(writeCamera(e,index,box,motion))
  },immediate)
}
function writeCamera(e:Entry,index:number,box:Pose,motion:CameraMotion):Entry {
  if(e.mode!=='split_stack')return {...e,...box,...motion}
  if(e.split_kind==='cross_shot'){
    const key=panelKey(index),panel=e[key]!
    return {...e,[key]:{...panel,...motion,box}}
  }
  const key=panelBoxKey(index)
  return {...e,[key]:{...e[key],...motion,...box}}
}
export function placement(p:Pose,index:number,draft=false,debounce=false) {
  const s=get(), e=current(s)
  if (!e || !s.project || e.mode==='blur_fit') return
  const camera=cameraEntry(e,index)
  const point=clampPose(s.project.plan,p,e.mode==='split_stack',camera)
  if (draft) { set({draft:{id:e.id,index,point}}); return }
  updateCamera(index,(camera,frame)=>camera.keyframes?.length&&interpolation(camera)!=='static'?
    {keyframes:addKey(camera,frame,point).keyframes}:point,!debounce)
}
export function preset(x:number) {
  const s=get()
  let e=current(s)
  if (!e) return
  if (e.mode==='blur_fit') { setLayout('crop'); e=current(get())! }
  const i=e.mode==='split_stack'?s.boxIndex:0
  placement({...transforms(e,s.frame)[i],x},i)
}
function trimCamera(e:Entry,start:number,end:number):Entry {
  const result={...e,start,end}
  if (!e.keyframes?.length || interpolation(e)==='static') return result
  const frames=interpolation(e)==='ease_in_out'?Array.from({length:end-start+1},(_,i)=>start+i):
    [...new Set([start,end,...e.keyframes.map(k=>Math.round(e.start+k.t_norm*(e.end-e.start))).filter(x=>x>=start&&x<=end)])].sort((a,b)=>a-b)
  return {...result,interpolation:'linear',keyframes:frames.map(f=>({...pose(e,f),t_norm:normalTime(result,f)}))}
}
function trim(e:Entry,start:number,end:number):Entry {
  if(e.mode!=='split_stack'||e.split_kind==='cross_shot')return trimCamera(e,start,end)
  let result={...e,start,end}
  for(const index of [0,1]){
    const camera=cameraEntry(e,index)
    if(!camera.keyframes?.length)continue
    const trimmed=trimCamera(camera,start,end)
    result=writeCamera(result,index,basicPose(trimmed),{keyframes:trimmed.keyframes,interpolation:trimmed.interpolation})
  }
  return result
}
const newId=(entries:Entry[])=>entries.reduce((max,e)=>Math.max(max,e.id,...(e.merged_from_entries??[]).map(p=>p.id)),-1)+1
export function split() {
  const s=get(), e=current(s)
  if (!e || e.split_kind==='cross_shot' || e.start>=s.frame || e.end<s.frame) return
  replace(s.entries.flatMap(row=>row.id!==e.id?[row]:[manual(trim(row,row.start,s.frame-1)),
    manual({...trim(row,s.frame,row.end),id:newId(s.entries),real_cut:false})]))
}
export function merge() {
  const s=get(), i=s.entries.findIndex(e=>e.id===s.selected), a=s.entries[i], b=s.entries[i+1]
  if (!canMerge(s) || !a || !b || b.start!==a.end+1) return
  const ratio=(a.end-a.start)/(b.end-a.start)
  let merged:Entry={...a,end:b.end,keyframes:a.keyframes?.map(k=>({...k,t_norm:k.t_norm*ratio}))}
  if(a.mode==='split_stack'){
    for(const index of [0,1]){
      const camera=cameraEntry(a,index)
      if(!camera.keyframes?.length)continue
      merged=writeCamera(merged,index,basicPose(camera),
        {keyframes:camera.keyframes.map(k=>({...k,t_norm:k.t_norm*ratio}))})
    }
  }
  replace([...s.entries.slice(0,i),manual(merged),...s.entries.slice(i+2)])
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
export const clearKeys=()=>updateCamera(get().boxIndex,(e,f)=>({...pose(e,f),keyframes:[],interpolation:'static'}))
export const deleteKey=(t:number)=>updateCamera(get().boxIndex,e=>({keyframes:e.keyframes?.filter(k=>k.t_norm!==t)}))
export const setInterpolation=(value:Interpolation)=>updateCamera(get().boxIndex,(e,f)=>({
  interpolation:value,...(value==='static'?pose(e,f):{})}))
export function goToCameraKey(t:number) {
  const s=get(),e=current(s)
  if(!e)return
  const camera=cameraEntry(e,s.boxIndex)
  const target=Math.round(camera.start+t*(camera.end-camera.start))
  if(e.split_kind!=='cross_shot'){go(target);return}
  let best=e.start,bestDistance=Infinity
  for(let f=e.start;f<=e.end;f++){
    const distance=Math.abs(cameraFrame(e,s.boxIndex,f)-target)
    if(distance<bestDistance||(distance===bestDistance&&Math.abs(f-s.frame)<Math.abs(best-s.frame))){
      best=f;bestDistance=distance
    }
  }
  go(best)
}
export const flag = () => update(e=>tag({...e,manual_flag:!e.manual_flag}))
export const applySplitSuggestion = () => update(e=>e.suggested_split_stack
  ?manual({...e,...e.suggested_split_stack,mode:'split_stack',split_kind:'same_shot'}):e)
export function toggleTracking() {
  const s=get()
  if(current(s)?.split_kind==='cross_shot'){
    set({error:'Unmerge the reverse angles before choosing a tracking point.'});return
  }
  if(current(s)&&!s.working&&!s.aiPreview)set({trackMode:!s.trackMode,trackHint:undefined,playing:false})
}
export function toggleMotion() {
  const s=get(),e=current(s)
  if(!e||e.mode==='blur_fit')return
  const camera=cameraEntry(e,s.boxIndex)
  if(!camera.keyframes?.length){if(!s.trackMode)toggleTracking();return}
  const moving=interpolation(camera)!=='static'
  const value=moving?'static':camera.motion_interpolation??'linear'
  const previous=moving?interpolation(camera):camera.motion_interpolation
  updateCamera(s.boxIndex,(camera,frame)=>({...pose(camera,frame),interpolation:value,motion_interpolation:previous}))
}
export function editNode(t:number,p:Pose) {
  const s=get(),e=current(s),plan=s.project?.plan
  if(!plan||!e)return
  const position=clampPose(plan,p,e.mode==='split_stack',cameraEntry(e,s.boxIndex))
  updateCamera(s.boxIndex,camera=>({keyframes:camera.keyframes?.map(k=>k.t_norm===t?{...k,...position}:k)}))
}
export async function trackObject(x:number,y:number) {
  const s=get(),e=current(s)
  if(!e||s.working||s.aiPreview)return
  set({working:'Tracking objectâ€¦',trackMode:false,trackHint:undefined,playing:false,error:undefined})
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
  if(!s.project||s.working||s.aiPreview)return
  set({working:'Updating camera pathsâ€¦',playing:false,error:undefined})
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
