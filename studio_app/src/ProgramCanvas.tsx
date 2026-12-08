import { activeArea, box } from './model'
import type { Entry, Plan, Pose, Rect } from './model'
import { fit, surface } from './SourceCanvas'

export function drawProgram(canvas:HTMLCanvasElement,video:HTMLVideoElement,plan:Plan,
                            entry:Entry|undefined,points:Pose[],safe:boolean,still?:HTMLImageElement,second?:HTMLVideoElement) {
  const {ctx,w,h}=surface(canvas),f=fit(w,h,9/16)
  ctx.fillStyle='#090a0f';ctx.fillRect(f.x,f.y,f.w,f.h)
  if(!entry||(!still&&video.readyState<2)||!f.w||!f.h)return
  function image(r:Rect,d:Rect,decoder=video) {
    if(decoder.readyState<2)return
    ctx.drawImage(decoder,r.x*decoder.videoWidth/plan.width,r.y*decoder.videoHeight/plan.height,
      r.w*decoder.videoWidth/plan.width,r.h*decoder.videoHeight/plan.height,d.x,d.y,d.w,d.h)
  }
  if(still) {
    ctx.drawImage(still,f.x,f.y,f.w,f.h)
  } else if(entry?.mode==='blur_fit') {
    const base=box(plan,{x:.5,y:.5,zoom:1},9/16,entry)
    ctx.save();ctx.beginPath();ctx.rect(f.x,f.y,f.w,f.h);ctx.clip()
    const margin=Math.max(3,f.w*.04)
    ctx.filter=`blur(${Math.max(3,f.w*.046)}px)`
    image(base,{x:f.x-margin,y:f.y-margin,w:f.w+2*margin,h:f.h+2*margin})
    ctx.restore()
    const active=activeArea(plan,entry),inner=fit(f.w,f.h,active.w/active.h)
    image(active,{...inner,x:f.x+inner.x,y:f.y+inner.y})
  } else if(entry?.mode==='split_stack') {
    points.forEach((p,i)=>{
      const panel=i?entry.bottom_panel:entry.top_panel
      image(box(plan,p,9/8,panel?{...entry,active_rect:panel.active_rect}:entry),{...f,y:f.y+i*f.h/2,h:f.h/2},i&&second?second:video)
    })
    if(entry.split_kind==='cross_shot'){ctx.fillStyle='#0B0D12';ctx.fillRect(f.x,f.y+f.h/2-f.h/1920,f.w,f.h/960)}
  } else image(box(plan,points[0]??{x:.5,y:.5,zoom:1},9/16,entry),f)
  ctx.strokeStyle='#3b4a60';ctx.strokeRect(f.x+.5,f.y+.5,f.w-1,f.h-1)
  if(safe){
    ctx.fillStyle='#12151e85';ctx.fillRect(f.x+f.w*.81,f.y+f.h*.23,f.w*.19,f.h*.61)
    ctx.fillRect(f.x,f.y+f.h*.82,f.w,f.h*.18)
    ctx.strokeStyle='#00d4ffaa';ctx.setLineDash([3,4])
    ctx.strokeRect(f.x+f.w*.065,f.y+f.h*.075,f.w*.71,f.h*.72);ctx.setLineDash([])
    ctx.fillStyle='#b1e7f6bb'
    for(const y of [.49,.58,.67,.76]) {
      ctx.beginPath();ctx.arc(f.x+f.w*.905,f.y+f.h*y,Math.max(2,f.w*.026),0,Math.PI*2);ctx.fill()
    }
    ctx.fillRect(f.x+f.w*.09,f.y+f.h*.88,f.w*.55,1)
    ctx.fillRect(f.x+f.w*.09,f.y+f.h*.91,f.w*.41,1)
  }
}
