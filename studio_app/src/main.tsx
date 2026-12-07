import { useEffect } from 'react'
import { createRoot } from 'react-dom/client'
import { Panel, PanelGroup, PanelResizeHandle } from 'react-resizable-panels'
import type { Media } from './model'
import { api } from './model'
import { load, useStudio } from './store'
import TopBar from './TopBar'
import ShotQueuePanel from './ShotQueuePanel'
import MonitorStage from './MonitorStage'
import InspectorPanel from './InspectorPanel'
import TimelinePanel from './TimelinePanel'
import CommandPalette from './CommandPalette'
import useHotkeys from './useHotkeys'
import './style.css'

function App() {
  useHotkeys()
  const project=useStudio(s=>s.project),error=useStudio(s=>s.error)
  useEffect(()=>{void load()},[])
  useEffect(()=>{
    if(!project)return
    let alive=true
    const refresh=()=>void api<Media>('/api/media/status').then(media=>{if(alive)useStudio.setState({media})}).catch(()=>{})
    refresh();const timer=window.setInterval(refresh,1600)
    return()=>{alive=false;clearInterval(timer)}
  },[project])
  return <div className="app dark bg-studio text-slate-200" data-studio-ready={project?'true':undefined}>
    <TopBar/>
    {error&&<div role="alert" className="error-strip">{error}</div>}
    {project?<PanelGroup key={project.id} direction="vertical" className="workspace">
      <Panel defaultSize={74} minSize={45}>
        <PanelGroup direction="horizontal">
          <Panel defaultSize={22} minSize={15}><ShotQueuePanel/></Panel>
          <PanelResizeHandle className="resize vertical"/>
          <Panel defaultSize={55} minSize={34}><MonitorStage/></Panel>
          <PanelResizeHandle className="resize vertical"/>
          <Panel defaultSize={23} minSize={16}><InspectorPanel/></Panel>
        </PanelGroup>
      </Panel>
      <PanelResizeHandle className="resize horizontal"/>
      <Panel defaultSize={26} minSize={15}><TimelinePanel/></Panel>
    </PanelGroup>:<main className="empty">Loading project…</main>}
    <CommandPalette/>
  </div>
}

createRoot(document.getElementById('root')!).render(<App/>)
