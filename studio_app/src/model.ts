export type Layout = 'crop' | 'blur_fit' | 'split_stack'
export type Interpolation = 'static' | 'linear' | 'ease_in_out'
export type Pose = { x: number; y: number; zoom: number }
export type Keyframe = Pose & { t_norm: number }
export type PanelSource = {shot_id:number;start:number;end:number;box:Pose;keyframes?:Keyframe[];interpolation?:Interpolation;active_rect?:[number,number,number,number];cast_id?:string;label?:string}
export type SyncMode = 'lip_sync_turn'|'parallel_stretch'|'condense_beat'
export type Entry = Partial<Pose> & {
  id: number; shot_id: number; start: number; end: number; mode: Layout; source?: string
  interpolation?: Interpolation; keyframes?: Keyframe[]; top_box?: Pose; bottom_box?: Pose
  split_kind?: 'same_shot'|'cross_shot'; split_sync_mode?:SyncMode; top_panel?:PanelSource;bottom_panel?:PanelSource
  merged_from_entries?:Entry[];reverse_candidates?:number[]
  editorial_decision?: {shot_grammar:string;cut_reason:string;narrative_beat:string;framing_rationale:string;rejected_alternatives:string[];review_prompt?:string}
  eyeline_in_band?:number;clip_rate?:number
  needs_review: boolean; approved?: boolean; manual_flag?: boolean; qc_score?: number; qc_flags?: string[]
  flag_reason?: string | null; real_cut?: boolean
  active_rect?: [number,number,number,number]
  suggested_split_stack?: {top_box:Pose;bottom_box:Pose}
  selected_track?: [string,number] | null
  two_shot_tracks?: number[]
  scene_id?: number
  transcript?: string
  narrative_beat?: string
  framing_rationale?: string
  risk_note?: string | null
  audio_speakers?: {start:number;end:number;speaker:string}[]
  direction?: { shot_intent?: string; confidence?: number; reason?: string; cast_id?: string; selected_track_id?: number }
}
export type Plan = {
  source: string; fps: string; first: number; frames: number; source_frames?: number
  width: number; height: number; active_x?:number; active_w?:number; active_y: number; active_h: number; audio: boolean; entries: Entry[]
  scene_graph?: {edges:{shots:number[]}[];nodes:{front_count:number;subjects:{front:boolean;back:boolean;is_ots_occluder:boolean;x:number}[]}[]}
  style?: Style; version?: number
}
export const styles = {
  cinema_balanced:'Cinema Balanced', dynamic_action:'Dynamic Action',
  dialogue_tight:'Dialogue Tight', documentary_steady:'Documentary Steady',
} as const
export type Style = keyof typeof styles
export const filters = ['BLUR_FIT','SPLIT_STACK','REVERSE_SHOT_MERGE','EDGE_CLIP','HEADROOM_BAD','TEXT_CLIP','WIDE_TWO_SHOT','EMPTY_RISK','LOW_CONF','MANUAL_FLAG','WIDE_SMALL_SUBJECT','FAST_PAN']
export type Media = { proxy: string; waveform: string; proxy_error?: string; frame_origin?:number }
export type Project = { id: string; plan: Plan; baseline: Entry[]; revision: string; fps: number; title: string; cast: Record<number,string>; cast_by_track?: Record<number,Record<number,string>>; media: Media; waveform_url: string; proxy_url: string }
export type Track = { frame: number; x: number; y: number; w: number; h: number; cast_id?: string; focus_weight?: number; sharpness_score?: number; depth_foreground_score?: number }
export const clamp = (x: number, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, x))
export const normalTime = (e: Entry, frame: number) => clamp((frame - e.start) / Math.max(1, e.end - e.start))
export const basicPose = (e: Entry): Pose => ({ x: e.x ?? .5, y: e.y ?? .5, zoom: e.zoom ?? 1 })
export const interpolation = (e: Entry) => e.interpolation ?? 'static'

export function pose(e: Entry, frame: number): Pose {
  const keys = e.keyframes ?? []
  if (!keys.length || interpolation(e) === 'static') return basicPose(e)
  const t = normalTime(e, frame)
  const next = keys.findIndex(k => k.t_norm > t + 1e-10)
  if (next <= 0) {
    const { x, y, zoom } = keys[next === 0 ? 0 : keys.length - 1]
    return { x, y, zoom }
  }
  const a = keys[next - 1], b = keys[next]
  let k = clamp((t - a.t_norm) / (b.t_norm - a.t_norm))
  if (interpolation(e) === 'ease_in_out') k *= k * (3 - 2 * k)
  return { x: a.x + k * (b.x - a.x), y: a.y + k * (b.y - a.y), zoom: a.zoom + k * (b.zoom - a.zoom) }
}
export type Rect = { x: number; y: number; w: number; h: number }
const pixel = (n:number) => n%1===.5 && Math.floor(n)%2===0 ? Math.floor(n) : Math.round(n)
export function activeArea(plan:Plan,entry?:Entry):Rect {
  const [x,y,w,h]=entry?.active_rect??[plan.active_x??0,plan.active_y,plan.active_w??plan.width,plan.active_h]
  return {x,y,w,h}
}
export function box(plan: Plan, point: Pose, aspect: number, entry?:Entry): Rect {
  const {x,y,w,h}=activeArea(plan,entry)
  const cw = Math.max(1,pixel(Math.min(w,h*aspect)/clamp(point.zoom,1,1.4)))
  const ch = Math.max(1,pixel(Math.min(h,w/aspect)/clamp(point.zoom,1,1.4)))
  return {x:x+clamp(pixel(point.x*w-cw/2),0,w-cw),y:y+clamp(pixel(point.y*h-ch/2),0,h-ch),w:cw,h:ch}
}
export function resolvePanelFrame(e:Entry,key:'top_panel'|'bottom_panel',outputFrame:number) {
  const p=e[key]!, f=clamp(outputFrame,e.start,e.end),span=p.end-p.start
  if(!span)return p.start
  if(e.split_sync_mode==='lip_sync_turn'){
    if(f>=p.start && f<=p.end)return f
    const step=Math.floor(Math.abs(f-(f>p.end?p.end:p.start))/2)%(2*span)
    const offset=Math.min(step,2*span-step)
    return f>p.end?p.end-offset:p.start+offset
  }
  const duration=Math.max(1,e.end-e.start),num=p.start*duration+(f-e.start)*span
  const q=Math.floor(num/duration),r=num%duration
  return q+Number(2*r>duration || (2*r===duration && q%2===1))
}
export function transforms(e: Entry, frame: number): Pose[] {
  if(e.split_kind==='cross_shot')return (['top_panel','bottom_panel'] as const).map(key=>{
    const p=e[key]!;return pose({...e,...p,...p.box},resolvePanelFrame(e,key,frame))
  })
  if (e.mode === 'blur_fit') return []
  if (e.mode === 'split_stack') return [e.top_box ?? { x: .32, y: .5, zoom: 1 }, e.bottom_box ?? { x: .68, y: .5, zoom: 1 }]
  return [pose(e, frame)]
}
export function clampPose(plan: Plan, p: Pose, split: boolean,entry?:Entry): Pose {
  const aspect = split ? 9 / 8 : 9 / 16, zoom = clamp(p.zoom, 1, 1.4)
  const active=activeArea(plan,entry)
  const w = Math.min(1, active.h * aspect / active.w) / (2 * zoom)
  const h = Math.min(1, active.w / (active.h * aspect)) / (2 * zoom)
  return { x: clamp(p.x, w, 1 - w), y: clamp(p.y, h, 1 - h), zoom }
}
export function at<T extends Entry>(entries: T[], frame: number): T | undefined {
  let lo = 0, hi = entries.length
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    if (entries[mid].start <= frame) lo = mid + 1
    else hi = mid
  }
  const e = entries[lo - 1]
  return e && frame <= e.end ? e : undefined
}
export function timecode(frame: number, fps: number) {
  const nominal = Math.round(fps), s = Math.floor(frame / nominal), pad = (x: number) => String(x).padStart(2, '0')
  return `${pad(Math.floor(s / 3600))}:${pad(Math.floor(s / 60) % 60)}:${pad(s % 60)}.${pad(frame % nominal)}`
}
export const layoutName: Record<Layout,string> = { crop:'CROP', blur_fit:'BLUR FIT', split_stack:'SPLIT STACK' }
export const words = (x?: string | null) => x ? x.replaceAll('_',' ') : ''

let projectId = ''
export const activateProject = (id:string) => { projectId=id }
export function projectUrl(path:string,id=projectId) {
  return id && !/[?&]project=/.test(path) ?
    `${path}${path.includes('?')?'&':'?'}project=${encodeURIComponent(id)}` : path
}
export async function api<T>(path: string, method = 'GET', data?: unknown, id=projectId): Promise<T> {
  const response = await fetch(projectUrl(path,id),{ method, ...(data === undefined ? {} : {
    headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data),
  }) })
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Request failed (${response.status})`)
  }
  return response.json() as Promise<T>
}
