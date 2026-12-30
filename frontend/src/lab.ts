import { useEffect, useRef, useState } from 'react'
import type { editor as MonacoEditor } from 'monaco-editor'
import { noAnswer, session } from './session'

export type Result = {notice?:string; cell?:boolean; execution?:number; cell_number?:number; document?:string; kernel?:string
  provenance?:{machine:string; training_seed:number; checkpoint_sha256:string; source_sha256:string}
  status:string; stdout:string; error?:string; stderr?:string; traceback?:string
  graded_milestone?:string; grade?:Grade; submission?:Record<string,unknown>
  artifacts?:{name:string;data:string}[]; events?:Record<string,unknown>[]}
export type Grade = {passed:boolean; milestone_id:string; feedback:string[]; checks:Record<string,unknown>
  progress?:Progress; explanation?:Reference}
export type Reference = {canonical_solution:string}
export type Progress = {next_milestone_id:string|null; earned_points:number; completed_independently:boolean; revision_required:boolean
  solution_revealed:boolean; explanation?:Reference; record:{head?:number[];claim?:Record<string,unknown>}}
export type Entry = {run_id:string; number?:number; source:string; created_at:string; result:Result}

/** SQLite stores UTC without a zone. Show the reader's own clock. */
export function when(stamp:string){
  const date=new Date(/Z$|[+-]\d\d:/.test(stamp)?stamp:stamp.replace(' ','T')+'Z')
  const time=date.toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'})
  return date.toDateString()===new Date().toDateString()?time:date.toLocaleDateString([],{day:'numeric',month:'short'})+', '+time
}
export const runName=(r:Entry)=>(r.number?'Run '+r.number+', ':'')+when(r.created_at)
export type Tool = {name:string;type:string;description:string;example?:string}

export { session }
export const body = {session_id:session}

export async function api<T>(url:string, data?:object, method='POST'):Promise<T> {
  const res = await fetch(url,data ? {method,headers:{'content-type':'application/json'},body:JSON.stringify(data)} : {})
  const value = await res.json().catch(()=>({}))
  if(!res.ok) throw Error(typeof value.detail === 'string' ? value.detail : res.status===422 ? 'Check the script length and retry.' : noAnswer())
  return value
}

export function download(filename:string,content:string){
  const link=document.createElement('a')
  link.href=URL.createObjectURL(new Blob([content],{type:'text/plain'}))
  link.download=filename
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}

/** Draft, runs, journal and errors for one mission. */
export function useLab(missionId:string, key:string, machine?:string){
  const notebook=useRef(crypto.randomUUID()).current
  const hasKernel=useRef(false)
  useEffect(()=>{
    const close=()=>{
      if(!hasKernel.current)return
      hasKernel.current=false
      void fetch('/api/notebooks/restart',{method:'POST',keepalive:true,headers:{'content-type':'application/json'},
        body:JSON.stringify({...body,challenge_id:missionId,machine,notebook})}).catch(()=>{})
    }
    window.addEventListener('pagehide',close)
    return ()=>{window.removeEventListener('pagehide',close);close()}
  },[missionId,machine,notebook])
  const params=machine?'?machine='+encodeURIComponent(machine):''
  const request={...body,challenge_id:missionId,machine}
  const backup='draft-backup:'+(missionId==='palindrome-machine'?'':missionId+':'+(machine||'practice')+':')+session
  const draft='/api/sessions/'+session+'/drafts/'+missionId+params
  const [code,setCode]=useState('')
  const [ready,setReady]=useState(false)
  const [starter,setStarter]=useState('')
  const [entry,setEntry]=useState<Entry>()
  const [history,setHistory]=useState<Entry[]>([])
  const [panel,setPanel]=useState('Output')
  const [dialog,setDialog]=useState('')
  // Small screens show one of brief, code or results. Larger ones can give code or results the full height.
  const [screen,setScreen]=useState('brief')
  const [layout,setLayout]=useState('both')
  function show(name:'code'|'results'){setScreen(name);setLayout(old=>old===name?old:'both')}
  const [busy,setBusy]=useState('')
  const [error,setError]=useState('')
  const [undo,setUndo]=useState(localStorage.getItem(backup)||'')
  const editor=useRef<MonacoEditor.IStandaloneCodeEditor|null>(null)
  const runs=(name=machine)=>api<Entry[]>('/api/sessions/'+session+'/runs?challenge_id='+missionId+(name?'&machine='+name:''))

  async function load(starterCode:string, isOlderStarter?:(code:string)=>Promise<boolean>){
    const [saved,list]=await Promise.all([api<{source?:string;updated_at?:string}>(draft),runs()])
    const local=localStorage.getItem(key)
    // Work saved from another device since this browser last synced is the newer copy. Keep the old one for Undo.
    const synced=localStorage.getItem(key+':synced')
    const elsewhere=local!=null && saved.source!=null && saved.source!==local && !!synced && (saved.updated_at||'')>synced
    if(elsewhere){localStorage.setItem(backup,local);setUndo(local)}
    let draftCode=(elsewhere ? saved.source : local ?? saved.source) ?? starterCode
    if(isOlderStarter && draftCode!==starterCode && await isOlderStarter(draftCode)){
      // An untouched local starter can coexist with edits saved from another tab.
      const remote=saved.source
      draftCode=remote!=null && remote!==draftCode && !await isOlderStarter(remote) ? remote : starterCode
    }
    setStarter(starterCode)
    setCode(draftCode)
    setReady(true)
    return list
  }
  useEffect(()=>{
    if(!ready)return
    localStorage.setItem(key,code)
    const timer=setTimeout(()=>api<{updated_at?:string}>(draft,{...body,source:code},'PUT')
      .then(r=>{if(r.updated_at)localStorage.setItem(key+':synced',r.updated_at)}).catch(()=>setError('Draft saved in this browser only.')),500)
    return ()=>clearTimeout(timer)
  },[code,ready,key,draft])
  useEffect(()=>{
    const escape=(e:KeyboardEvent)=>{if(e.key==='Escape')setDialog('')}
    window.addEventListener('keydown',escape)
    return ()=>window.removeEventListener('keydown',escape)
  },[])
  async function action(name:string,fn:()=>Promise<void>){
    setError('');setBusy(name)
    if(/^(Running|Checking|Testing)/.test(name))show('results')
    try{await fn()}catch(e){setError(e instanceof Error ? e.message : String(e))}
    finally{setBusy('')}
  }
  async function execute(source:string,cell?:number,reset=false,first_line=1){
    setPanel('Output')
    if(cell)hasKernel.current=true
    const result=await api<Result & {run_id:string;number:number}>('/api/runs',{...request,source,first_line,...(cell?{cell_number:cell,notebook,document:code,reset}:{})})
    const current={run_id:result.run_id,number:result.number,source,created_at:new Date().toISOString(),result}
    setEntry(current)
    return current
  }
  function restore(source:string,item?:Entry){
    localStorage.setItem(backup,code);setUndo(code);setCode(source);setEntry(item);setDialog('');setPanel('Output');show('code')
  }
  return {missionId,machine,code,request,
    restart:()=>action('Restarting',async()=>{
      await api('/api/notebooks/restart',{...request,notebook})
      hasKernel.current=false;setEntry(undefined);setPanel('Output')
    }),setCode,starter,load,entry,setEntry,history,panel,setPanel,screen,setScreen,layout,setLayout,show,dialog,setDialog,busy,error,setError,editor,action,execute,restore,
    stale:entry?.result.cell || entry?.source!==code, locked:!!busy, undo,
    undoRestore(){setCode(undo);setUndo('');localStorage.removeItem(backup)},
    openHistory(name=machine){void action('Loading',async()=>{setHistory((await runs(name)).filter(r=>r.result));setDialog('Journal')})},
    insert(text:string){
      const ed=editor.current
      if(!ed)return
      const n=ed.getModel()!.getLineCount(), end=ed.getModel()!.getLineMaxColumn(n)
      ed.pushUndoStop()
      ed.executeEdits('insert',[{range:{startLineNumber:n,startColumn:end,endLineNumber:n,endColumn:end},text:'\n\n'+text+'\n'}])
      ed.setPosition({lineNumber:n+2,column:1})
      ed.pushUndoStop();show('code')
      // The editor may have been hidden until now.
      setTimeout(()=>{ed.revealLineInCenter(n+2);ed.focus()},60)
    }}
}
export type Lab = ReturnType<typeof useLab>
