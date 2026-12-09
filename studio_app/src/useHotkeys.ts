import { useEffect } from 'react'
import { acceptAI, discardAI, applySplitSuggestion, approve, deleteShot, flag, go, history, keyframe, navigate, preset, reset, setLayout, split, toggleTracking, useStudio } from './store'

export default function useHotkeys() {
  useEffect(()=>{
    const action=(event:KeyboardEvent)=>{
      const element=event.target as HTMLElement|null
      const s=useStudio.getState(), key=event.key.toLowerCase(), ctrl=event.ctrlKey||event.metaKey
      if(ctrl&&key==='k'){
        event.preventDefault();useStudio.setState({palette:s.palette?undefined:'commands'});return
      }
      if(key==='escape'){
        if(s.trackMode)useStudio.setState({trackMode:false,trackHint:undefined})
        if(!s.palette&&!s.exportOpen&&!s.projectPicker&&(s.aiPreview||s.aiWorking)){event.preventDefault();discardAI();return}
        useStudio.setState(s.palette?{palette:undefined}:s.exportOpen?{exportOpen:false}:
          s.projectPicker?{projectPicker:false}:{trackMode:false,trackHint:undefined});return
      }
      if(s.palette||s.exportOpen||element?.closest('input,textarea,select,[contenteditable=true]')||event.altKey)return
      if(key==='enter' && !ctrl && s.aiPreview){event.preventDefault();acceptAI();return}
      if(s.aiPreview && !['p','l',',','.','[',']','arrowup','arrowdown','e'].includes(key))return
      if(ctrl){
        if(key==='z'||key==='y'){event.preventDefault();history(key==='z'&&!event.shiftKey)}
        return
      }
      const handlers:Record<string,()=>void>={
        '1':()=>preset(.25),'2':()=>preset(.5),'3':()=>preset(.75),'4':()=>setLayout('split_stack',true),
        '5':()=>setLayout('blur_fit',true),' ':approve,p:()=>{if(s.entries.length&&s.media?.proxy==='ready')useStudio.setState({playing:!s.playing})},
        l:()=>useStudio.setState({loop:!s.loop}),',':()=>{useStudio.setState({playing:false});go(s.frame-1)},
        '.':()=>{useStudio.setState({playing:false});go(s.frame+1)},k:keyframe,s:split,
        c:()=>document.getElementById('compare-framings')?.click(),t:toggleTracking,f:flag,delete:deleteShot,'?':()=>useStudio.setState({palette:'help'}),
        e:()=>document.getElementById('ai-edit-prompt')?.focus(),
        n:()=>navigate(event.shiftKey?-1:1,true),a:approve,r:reset,'$':applySplitSuggestion,
        '[':()=>navigate(-1),']':()=>navigate(1),arrowup:()=>navigate(-1),arrowdown:()=>navigate(1),
      }
      if(handlers[key]){event.preventDefault();if(!event.repeat||[',','.','arrowup','arrowdown'].includes(key))handlers[key]()}
    }
    window.addEventListener('keydown',action)
    return()=>window.removeEventListener('keydown',action)
  },[])
}
