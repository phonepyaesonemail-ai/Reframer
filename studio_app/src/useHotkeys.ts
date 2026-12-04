import { useEffect } from 'react'
import { approve, go, history, keyframe, navigate, preset, setLayout, split, useStudio } from './store'

export default function useHotkeys() {
  useEffect(()=>{
    const action=(event:KeyboardEvent)=>{
      const element=event.target as HTMLElement|null
      if(element?.closest('input,textarea,select,[contenteditable=true]')||event.altKey)return
      const s=useStudio.getState(), key=event.key.toLowerCase(), ctrl=event.ctrlKey||event.metaKey
      if(ctrl){
        if(key==='z'||key==='y'){event.preventDefault();history(key==='z'&&!event.shiftKey)}
        return
      }
      const handlers:Record<string,()=>void>={
        '1':()=>preset(.25),'2':()=>preset(.5),'3':()=>preset(.75),'4':()=>setLayout('split_stack',true),
        '5':()=>setLayout('blur_fit',true),' ':approve,p:()=>{if(s.media?.proxy==='ready')useStudio.setState({playing:!s.playing})},
        l:()=>useStudio.setState({loop:!s.loop}),',':()=>{useStudio.setState({playing:false});go(s.frame-1)},
        '.':()=>{useStudio.setState({playing:false});go(s.frame+1)},k:keyframe,s:split,
        '[':()=>navigate(-1),']':()=>navigate(1),arrowup:()=>navigate(-1),arrowdown:()=>navigate(1),
      }
      if(handlers[key]){event.preventDefault();if(!event.repeat||[',','.','arrowup','arrowdown'].includes(key))handlers[key]()}
    }
    window.addEventListener('keydown',action)
    return()=>window.removeEventListener('keydown',action)
  },[])
}
