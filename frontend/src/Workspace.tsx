/// <reference types="vite/client" />
import { useEffect, useRef, useState, type ReactNode } from 'react'
import Editor, { loader } from '@monaco-editor/react'
import * as monaco from 'monaco-editor/editor/editor.api'
import 'monaco-editor/languages/definitions/python/register'
import EditorWorker from 'monaco-editor/editor/editor.worker?worker'
import { Activity, BookText, Code2, Download, Ellipsis, History, Play, Search, Terminal, X } from 'lucide-react'
import { Brand } from './Brand'
import { EditorShortcuts } from './EditorShortcuts'
import { marked } from 'marked'
import DOMPurify from 'dompurify'
import { hosted } from './session'
import { api, download, runName, when, type Entry, type Lab, type Result, type Tool } from './lab'

Object.assign(self, { MonacoEnvironment: { getWorker: () => new EditorWorker() } })
loader.config({ monaco })
monaco.editor.defineTheme('laboratory', {
  base: 'vs-dark', inherit: true, rules: [
    {token:'comment',foreground:'8495A5'}, {token:'keyword',foreground:'C1A2FF'},
    {token:'string',foreground:'B9DC96'}, {token:'number',foreground:'FFB784'}
  ],
  colors: { 'editor.background':'#151C25','editor.lineHighlightBackground':'#202936',
    'editorLineNumber.foreground':'#728294','editor.foreground':'#E2EAF4' },
})

type Props = {lab:Lab; header:ReactNode; aside:ReactNode; tools:ReactNode; evidence:ReactNode; empty:ReactNode
  asideRef?:React.RefObject<HTMLElement|null>; dialogs?:Record<string,{title:string;content:ReactNode}>; report?:()=>Promise<{filename:string;content:string}>
  journalNote?:(r:Entry)=>ReactNode; outputSize:number; setOutputSize:(n:number)=>void}

export function Workspace({lab,header,aside,tools,evidence,empty,asideRef,dialogs={},report,journalNote,outputSize,setOutputSize}:Props){
  const [width,setWidth]=useState(37)
  const [selection,setSelection]=useState('')
  const [ready,setReady]=useState(false)
  const {code,entry,busy,locked,stale,panel,dialog}=lab
  function move(e:React.PointerEvent<HTMLDivElement>,vertical:boolean){
    if(!e.currentTarget.hasPointerCapture(e.pointerId))return
    const box=e.currentTarget.parentElement!.getBoundingClientRect()
    if(vertical)setWidth(Math.min(55,Math.max(27,100*(e.clientX-box.left)/box.width)))
    else setOutputSize(Math.min(76,Math.max(15,100*(box.bottom-e.clientY)/box.height)))
  }
  const [line,setLine]=useState(1)
  const [picked,setPicked]=useState(1)
  const [outputs,setOutputs]=useState<Record<number,Entry>>({})
  const [together,setTogether]=useState(false)
  // Each part keeps the editor line it starts on, so errors point at the right place.
  const marks=[...code.matchAll(/^# %%[^\n]*$/gm)]
  const all=[0,...marks.map(m=>m.index+m[0].length)].map((start,i)=>({
    source:code.slice(start,marks[i]?.index??code.length), line:code.slice(0,start).split('\n').length}))
  // A leading delimiter names the first cell.
  const parts=all.length>1&&!all[0].source.trim()?all.slice(1):all
  const many=parts.length>1
  const active=Math.max(1,parts.filter(p=>p.line<=line).length)
  const runCells=(from:number,to:number,fresh=false)=>lab.action('Running',async()=>{
    let first=fresh
    if(fresh)setOutputs({})
    setTogether(to>from)
    for(let n=from;n<=to;n++){
      const part=parts[n-1]
      if(!part.source.trim())continue
      const current=await lab.execute(part.source,n,first,part.line)
      setOutputs(old=>({...current.result.execution===1?{}:old,[n]:current}))
      first=false
      if(current.result.status!=='complete')break
    }
  })
  const run=(source:string,from=1)=>lab.action('Running',async()=>{setTogether(false);await lab.execute(source,undefined,false,from)})
  const runAll=()=>many?runCells(1,parts.length,true):run(code)
  const runActive=()=>many?runCells(active,active):run(code)
  const ran=Object.entries(outputs)
  // It arrives with whichever cell ran first, and later cells must not hide it.
  const notice=entry?.result.notice||ran.find(([,r])=>r.result.notice)?.[1].result.notice
  const number=entry?.result.cell?entry.result.cell_number||1:0
  const live=!!number&&outputs[number]?.run_id===entry?.run_id
  // A missing name usually means an earlier cell has not run since variables were cleared.
  const skipped=entry?.result.error?.startsWith('NameError')&&many&&number<=parts.length
    ?parts.slice(0,number-1).flatMap((p,i)=>p.source.trim()&&outputs[i+1]?.source!==p.source?[i+1]:[]):[]
  const kept=ran.filter(([,r])=>r.result.status==='complete').map(([n])=>n)
  const state=!many?'Each run starts fresh':kept.length?'Variables kept from cell'+(kept.length>1?'s ':' ')+kept.join(', '):'No variables yet'
  const changed=!!entry&&(number?parts[number-1]?.source!==entry.source:stale)
  const shell=useRef<HTMLDivElement>(null), opener=useRef<HTMLElement|null>(null)
  const [said,setSaid]=useState('')
  const last=useRef('')
  const [typing,setTyping]=useState(false), [leaving,setLeaving]=useState(false)
  const decorations=useRef<monaco.editor.IEditorDecorationsCollection|null>(null)
  useEffect(()=>{
    if(!decorations.current)return
    const last=code.split('\n').length
    decorations.current.set(many?parts.flatMap((p,i)=>{
      const end=(parts[i+1]?.line??last+1)-1
      return [...(p.line>1||all.length===parts.length+1?[{range:new monaco.Range(p.line,1,p.line,1),options:{isWholeLine:true,className:'cell-start'}}]:[]),
        ...(i+1===active?[{range:new monaco.Range(p.line,1,Math.max(p.line,end),1),options:{isWholeLine:true,linesDecorationsClassName:'cell-active'}}]:[])]
    }):[])
  // eslint-disable-next-line react-hooks/exhaustive-deps
  },[code,active,many,ready])
  const custom=dialog==='Shortcuts'?{title:'Keyboard shortcuts',content:<EditorShortcuts/>}:dialogs[dialog]
  const title=dialog==='Journal'?'Research journal':dialog==='Export'?'Export your work':custom?.title
  // Buttons are disabled while code runs, which drops keyboard focus. Give it back afterwards.
  useEffect(()=>{
    if(title||locked)return
    const id=requestAnimationFrame(()=>{if(document.activeElement===document.body)opener.current?.focus({preventScroll:true})})
    return ()=>cancelAnimationFrame(id)
  },[title,locked])
  useEffect(()=>{
    const before=last.current
    last.current=busy
    if(/^(Running|Checking|Testing)/.test(busy)){setSaid(busy+'…');return}
    if(busy||title||!/^(Running|Checking|Testing)/.test(before))return
    const verdict=shell.current?.querySelector('.scroll .success,.scroll .failure,.scroll .neutral')?.textContent?.trim()
    setSaid(panel==='Evidence'?verdict||'Evidence updated.':entry?.result.error?(entry.number?'Run '+entry.number:'Run')+' failed. '+entry.result.error:entry?(entry.number?'Run '+entry.number:'Run')+' finished.':'')
  // Speaks once per finished action, with whatever that action left on screen.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  },[busy])
  return <div className="shell" ref={shell} onFocusCapture={e=>{if(!(e.target as HTMLElement).closest('dialog,.menu'))opener.current=e.target as HTMLElement}}>
    <div role="status" className="unseen">{said}</div>
    <header><Brand/>
      <div className="missions">
        <a href="#problems" aria-label="All problems">All problems</a>
      </div>
      <button onClick={()=>lab.openHistory()} disabled={locked}><History size={16}/><span>Journal</span></button>
      <button onClick={()=>lab.setDialog('Export')} disabled={locked}><Download size={16}/><span>Export</span></button>
      {header}
    </header>
    <main data-screen={lab.screen} style={{gridTemplateColumns:width+'% 5px minmax(0,1fr)'}}>
      <aside ref={asideRef}>{aside}</aside>
      <Divider vertical label="Width of the brief" value={width} min={27} max={55} set={setWidth} drag={e=>move(e,true)}/>
      <div className="workspace" style={{gridTemplateRows:lab.layout==='code'?'minmax(0,1fr) 0 45px':lab.layout==='results'?'52px 0 minmax(0,1fr)':'minmax(0,1fr) 6px '+outputSize+'%'}}>
        <section className="script">
          <div className="tools"><b><Code2 size={16}/>research.py</b>
            {lab.undo&&<button disabled={locked} onClick={lab.undoRestore}>Undo restore</button>}
            <Menu disabled={locked} items={[
              ['Add a cell',()=>{
                lab.insert('# %%')
                const ed=lab.editor.current
                ed?.setPosition({lineNumber:ed.getModel()!.getLineCount(),column:1})
              }],
              ...(selection.trim()?[['Run selected lines',()=>void run(selection,picked)] as [string,()=>void]]:[]),
              ...(ran.length?[['Clear variables',()=>{setOutputs({});void lab.restart()}] as [string,()=>void]]:[]),
              ['Keyboard shortcuts',()=>lab.setDialog('Shortcuts')],
              ['Command palette',()=>{
                const ed=lab.editor.current
                ed?.focus()
                void ed?.getAction('editor.action.quickCommand')?.run()
              }],
              ['Restore original starter',()=>lab.restore(lab.starter)]]}/>
            {many&&<button className="run" disabled={locked||!parts[active-1].source.trim()} onClick={runActive} title="Shift + Enter. Keeps variables from cells you have run."><Play size={14}/>Run cell {active}</button>}
            <button className="run" disabled={locked||!code.trim()} onClick={runAll} title={many?'Clears variables, then runs every cell in order':'Shift + Enter. Starts Python fresh.'}>{!many&&<Play size={14}/>}{many?'Run all fresh':'Run'}</button>
            {tools}
          </div>
          <div className="editor" onKeyDownCapture={e=>{
            if(e.shiftKey&&e.key==='Enter'&&!e.altKey&&!e.ctrlKey&&!e.metaKey&&
                !e.nativeEvent.isComposing&&lab.editor.current?.hasTextFocus()){
              e.preventDefault();e.stopPropagation()
              if(!locked&&parts[active-1].source.trim())void runActive()
            }
          }}><Editor language="python" theme="laboratory" path={lab.missionId+(lab.machine||'')+'.py'} value={code} onChange={v=>lab.setCode(v||'')}
            onMount={ed=>{lab.editor.current=ed;decorations.current=ed.createDecorationsCollection();setReady(true)
              // Escape first dismisses search or extra cursors. From plain text
              // it allows Tab to leave until the user resumes editing.
              let exiting=false
              const leave=(on:boolean)=>{
                if(exiting===on)return
                // Select next match briefly shows an aria-hidden search overlay.
                // Its toggles otherwise take Tab focus even after Escape.
                const overlay=ed.getDomNode()?.querySelector<HTMLElement>('.findOptionsWidget[aria-hidden="true"]')
                if(overlay)overlay.inert=on
                exiting=on;ed.updateOptions({tabFocusMode:on});setLeaving(on)
              }
              ed.addCommand(monaco.KeyCode.Escape,()=>leave(true),
                'editorTextFocus && !findWidgetVisible && !editorHasMultipleSelections && !editorHasSelection && !contextmenuVisible')
              ed.onMouseDown(()=>leave(false))
              ed.onKeyDown(e=>{
                if(e.keyCode!==monaco.KeyCode.Tab&&e.keyCode!==monaco.KeyCode.Shift&&e.keyCode!==monaco.KeyCode.Escape)leave(false)
              })
              ed.onDidFocusEditorText(()=>setTyping(true));ed.onDidBlurEditorText(()=>{setTyping(false);leave(false)})
              ed.onDidChangeCursorPosition(e=>setLine(e.position.lineNumber));ed.onDidChangeCursorSelection(e=>{setSelection(ed.getModel()?.getValueInRange(e.selection)||'');setPicked(e.selection.startLineNumber)})}}
            options={{ariaLabel:'Python editor. Press Escape, then Tab, to leave.',readOnly:locked,minimap:{enabled:false},fontSize:14,lineHeight:23,wordWrap:'on',automaticLayout:true,tabSize:4,detectIndentation:false,insertSpaces:true,autoIndent:'full',scrollBeyondLastLine:false,padding:{top:16}}}/></div>
          <div className="status"><span title={many?'Cells share variables for up to 15 minutes of inactivity.':'Add a cell from the menu to keep variables between runs.'}>{many&&`Cell ${active} of ${parts.length} · `}{state}</span><span>{leaving?'Tab now leaves the editor':typing?'Esc, then Tab leaves the editor':hosted?'Saved to your account':'Saved in this browser'}</span></div>
        </section>
        <Divider label="Height of the results" value={outputSize} min={15} max={76} set={setOutputSize} drag={e=>move(e,false)} off={lab.layout!=='both'}/>
        <section className="results">
          <nav aria-label="Results">{['Output','Evidence'].map(v=><button key={v} aria-pressed={panel===v} className={panel===v?'on':''} onClick={()=>{lab.setPanel(v);lab.show('results')}}>{v==='Output'?<Terminal size={16}/>:<Activity size={16}/>}{v}</button>)}
            <small>{busy?busy+'…':panel!=='Output'?'':entry?(number?'Cell '+number+' · ':'')+runName(entry)+(changed?' · code changed since':''):'Not run yet'}</small>
            <div className="layout" role="group" aria-label="Show">{[['code','Code'],['both','Both'],['results','Results']].map(([id,label])=>
              <button key={id} aria-pressed={lab.layout===id} onClick={()=>lab.setLayout(id)}>{label}</button>)}</div></nav>
          <div className="scroll" key={panel+entry?.run_id+entry?.result.grade?.milestone_id}>
            {panel!=='Output'?evidence:!entry?<div className="empty"><Terminal size={18}/><div>{empty}</div></div>:<>
              {notice&&<p className="notice">{notice}</p>}
              {!(live&&together)&&<Output r={entry.result}/>}
              {!!skipped.length&&<div className="offer"><p>{skipped.length>1?'Cells '+skipped.join(', ')+' have':'Cell '+skipped[0]+' has'} not run since you last changed {skipped.length>1?'them':'it'} or cleared variables.</p>
                <button className="outline" disabled={locked} onClick={()=>runCells(1,number,true)}>Run cells 1 to {number}</button></div>}
              {live&&ran.filter(([,r])=>together||r.run_id!==entry.run_id).map(([n,r])=><details key={r.run_id} className="cell" open={together}>
                <summary>Cell {n}{r.source!==parts[Number(n)-1]?.source?' · code changed since':''}</summary>
                <Output r={r.result} quiet/></details>)}</>}
          </div>
        </section>
      </div>
    </main>
    <div className="screens" role="group" aria-label="Show">{([['brief','Brief',BookText],['code','Code',Code2],['results','Results',Activity]] as const).map(([id,label,Icon])=>
      <button key={id} aria-pressed={lab.screen===id} onClick={()=>lab.setScreen(id)}><Icon size={18}/>{label}</button>)}</div>
    <div role="alert">{lab.error&&!title&&<button className="errorbar" aria-label={lab.error+' Dismiss'} onClick={()=>lab.setError('')}>{lab.error}<X size={15}/></button>}</div>
    {title&&<Modal key={title} title={title} name={dialog} close={()=>lab.setDialog('')}>
      <div className="dialog-title"><b>{title}</b><button aria-label="Close" onClick={()=>lab.setDialog('')}><X size={18}/></button></div>
      {lab.error&&<p role="alert" className="failure">{lab.error}</p>}
      {dialog==='Journal'?<Journal items={lab.history} restore={r=>lab.restore(r.result.document??r.source,lab.machine===r.result.provenance?.machine||!lab.machine?r:undefined)} note={journalNote}/>:
       dialog==='Export'?<div className="confirm">
         {!hosted&&<p>The notebook has a setup cell that recreates this workspace outside CircuitLab. Lines starting with <code># %%</code> begin a new cell.</p>}
         <div className="choices">
           <button className="outline" onClick={()=>download(lab.missionId+'.py',code)}>Script (.py)</button>
           {!hosted&&<button className="outline" onClick={()=>lab.action('Exporting',async()=>{
             const file=await api<{filename:string;content:string}>('/api/investigation/notebook',{...lab.request,source:code});download(file.filename,file.content)})}>Notebook (.ipynb)</button>}
           {report&&<button className="outline" onClick={()=>lab.action('Exporting',async()=>{const file=await report();download(file.filename,file.content)})}>Research report (.md)</button>}
         </div></div>:custom.content}
    </Modal>}
  </div>
}

/** The browser keeps focus inside a modal dialog and makes the page behind it inert. */
function Modal({title,name,close,children}:{title:string;name:string;close:()=>void;children:ReactNode}){
  const box=useRef<HTMLDialogElement>(null)
  useEffect(()=>{box.current?.showModal()},[])
  return <dialog ref={box} aria-label={title} className={'modal '+name} onCancel={e=>{e.preventDefault();close()}} onClick={e=>{if(e.target===box.current)close()}}>{children}</dialog>
}

function Divider({vertical,label,value,min,max,set,drag,off}:{vertical?:boolean;label:string;value:number;min:number;max:number;set:(n:number)=>void;drag:(e:React.PointerEvent<HTMLDivElement>)=>void;off?:boolean}){
  const step:Record<string,number>=vertical?{ArrowLeft:-3,ArrowRight:3}:{ArrowUp:3,ArrowDown:-3}
  return <div className={'split '+(vertical?'vertical':'horizontal')} role="separator" tabIndex={off?-1:0} aria-label={label} aria-orientation={vertical?'vertical':'horizontal'}
    aria-valuenow={Math.round(value)} aria-valuemin={min} aria-valuemax={max}
    onPointerDown={e=>e.currentTarget.setPointerCapture(e.pointerId)} onPointerMove={drag}
    onKeyDown={e=>{const to=e.key==='Home'?min:e.key==='End'?max:step[e.key]?value+step[e.key]:undefined
      if(to!==undefined){e.preventDefault();set(Math.min(max,Math.max(min,to)))}}}/>
}

function Menu({items,disabled}:{items:[string,()=>void][];disabled:boolean}){
  const [at,setAt]=useState<{top:number;right:number}>()
  const button=useRef<HTMLButtonElement>(null), list=useRef<HTMLDivElement>(null)
  useEffect(()=>{
    if(!at)return
    list.current?.querySelector('button')?.focus()
    const close=(e:PointerEvent)=>{if(!list.current?.contains(e.target as Node)&&!button.current?.contains(e.target as Node))setAt(undefined)}
    const leave=()=>setAt(undefined)
    window.addEventListener('pointerdown',close);window.addEventListener('resize',leave)
    return ()=>{window.removeEventListener('pointerdown',close);window.removeEventListener('resize',leave)}
  },[at])
  const keys=(e:React.KeyboardEvent)=>{
    const all=[...list.current!.querySelectorAll('button')], i=all.indexOf(document.activeElement as HTMLButtonElement)
    if(e.key==='Escape'){e.stopPropagation();setAt(undefined);button.current?.focus()}
    else if(e.key==='Tab')setAt(undefined)
    else if(e.key==='ArrowDown'||e.key==='ArrowUp'){e.preventDefault();all[(i+(e.key==='ArrowDown'?1:-1)+all.length)%all.length].focus()}
  }
  // Fixed, so the scrolling toolbar on small screens does not clip it.
  return <><button ref={button} disabled={disabled} aria-label="More editor actions" title="More" aria-haspopup="menu" aria-expanded={!!at} onClick={()=>{
      const box=button.current!.getBoundingClientRect()
      setAt(at?undefined:{top:box.bottom+4,right:Math.max(8,Math.min(innerWidth-box.right,innerWidth-208))})}}><Ellipsis size={17}/></button>
    {at&&<div ref={list} role="menu" className="menu" style={at} onKeyDown={keys}>{items.map(([label,act])=>
      <button role="menuitem" key={label} onClick={()=>{setAt(undefined);button.current?.focus();act()}}>{label}</button>)}</div>}</>
}

export function Output({r,quiet}:{r:Result;quiet?:boolean}){
  return <>
    {r.provenance&&!quiet&&<details><summary>{r.provenance.machine} · seed {r.provenance.training_seed} · {r.cell?'cell '+r.cell_number:'fresh run'}</summary>
      <pre>Checkpoint {r.provenance.checkpoint_sha256}{'\n'}Source {r.provenance.source_sha256}</pre></details>}
    {r.stdout&&<pre>{r.stdout}</pre>}
    {r.error&&<pre className="failure">{r.traceback||r.error}</pre>}
    {r.stderr&&<pre>{r.stderr}</pre>}
    {r.artifacts?.map(a=><img key={a.name} src={'data:image/png;base64,'+a.data} alt={a.name}/>)}
    {!r.stdout&&!r.error&&!r.artifacts?.length&&<p>{quiet?'Ran without output.':'Run complete. Use print() or plt.show() to inspect results.'}</p>}
    {!!r.events?.length&&<details><summary>Interventions ({r.events.length})</summary><pre>{JSON.stringify(r.events,null,2)}</pre></details>}
    {r.submission&&Object.keys(r.submission).length>0&&<details><summary>Claim and journal notes</summary><pre>{JSON.stringify(r.submission,null,2)}</pre></details>}
  </>
}

export function Reference({text}:{text:string}){
  return <div className="markdown" dangerouslySetInnerHTML={{__html:DOMPurify.sanitize(marked.parse(text,{async:false}))}}/>
}

export function PythonApi({tools,intro}:{tools:Tool[];intro:string}){
  const [query,setQuery]=useState('')
  return <>
    <label><Search size={16}/><input aria-label="Search the Python API" placeholder="Search tensors, hooks and data" value={query} onChange={e=>setQuery(e.target.value)}/></label>
    <p>{intro}</p>
    {tools.filter(t=>Object.values(t).join(' ').toLowerCase().includes(query.toLowerCase())).map(t=><article key={t.name}><code>{t.name}</code><small>{t.type}</small><p>{t.description}</p>{t.example&&<pre>{t.example}</pre>}</article>)}
  </>
}

function Journal({items,restore,note}:{items:Entry[];restore:(r:Entry)=>void;note?:(r:Entry)=>ReactNode}){
  const [selected,setSelected]=useState<Entry[]>(items.slice(0,1))
  if(!items.length)return <p>Run an experiment to save it here.</p>
  return <div className="journal"><div className="list"><small>Choose up to two runs</small>{items.map(item=>
    <button key={item.run_id} className={selected.includes(item)?'chosen':''} onClick={()=>setSelected(old=>old.includes(item)?old.filter(i=>i!==item):[...old.slice(-1),item])}>
      <b>{item.number?'Run '+item.number:'Run'}{item.result.cell?' · Cell '+item.result.cell_number:''}{item.result.status==='complete'?'':' · '+(item.result.status==='error'?'Error':'Stopped')}</b><small>{when(item.created_at)}{item.result.grade?item.result.grade.passed?' · Submitted, passed':' · Submitted, needs work':''}</small><small>{String(item.result.submission?.hypothesis||item.source.trim().split('\n')[0]).slice(0,45)}</small></button>)}</div>
    {selected.map(item=><div key={item.run_id} className="comparison">
      <div className="choices"><b>{runName(item)}</b><button className="outline" onClick={()=>restore(item)}>Restore copy</button></div>
      <details><summary>Source</summary><pre>{item.source}</pre></details>
      <Output r={item.result}/>{note?.(item)}
    </div>)}</div>
}
