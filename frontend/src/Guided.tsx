import { useEffect, useRef, useState } from 'react'
import { ArrowRight, BookOpen, Check, CircleAlert, Code2, FlaskConical, Lightbulb, Lock, Send } from 'lucide-react'
import { noAnswer } from './session'
import { api, body, session, useLab, type Grade, type Progress, type Reference as Ref, type Tool } from './lab'
import { PythonApi, Reference, Workspace } from './Workspace'

type Stage = { id:string; title:string; description:string; verification:string; starter:string; hints:string[] }
type Mission = { title:string; behavior:string; starter_code:string; milestones:Stage[]
  examples:{input:string[],output:string[]}[]; tool_reference:Tool[] }
const missionId = 'palindrome-machine'
const base = '/api/missions/'+missionId

export default function Guided(){
  const key='palindrome-v2:'+session
  const lab=useLab(missionId,key)
  const [mission,setMission]=useState<Mission>()
  const [progress,setProgress]=useState<Progress>()
  const [view,setView]=useState('Mission')
  const [hintCount,setHintCount]=useState(0)
  const [outputSize,setOutputSize]=useState(33)
  const aside=useRef<HTMLElement>(null)
  const index=mission?.milestones.findIndex(s=>s.id===progress?.next_milestone_id) ?? -1
  const stage=mission?.milestones[index]
  const {entry,code,locked,busy,stale}=lab

  useEffect(()=>{
    let active=true
    Promise.all([api<Mission>('/api/challenges/'+missionId),api<Progress>(base+'/progress?session_id='+session)])
      .then(async([m,p])=>{
        if(!active)return
        const runs=await lab.load(m.starter_code)
        if(!active)return
        setMission(m);setProgress(p);lab.setEntry(runs.find(r=>r.result&&r.result.graded_milestone))
      }).catch(()=>active&&lab.setError('Cannot load the mission. '+noAnswer()))
    return ()=>{active=false}
  // Loads once. The session never changes while the page is open.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  },[])
  useEffect(()=>{
    setHintCount(Number(localStorage.getItem(key+stage?.id)) || 0)
    if(aside.current)aside.current.scrollTop=0
  },[stage?.id,key])

  const needsRun=stale || entry?.result.status!=='complete' || entry?.result.graded_milestone!==stage?.id || !!entry?.result.grade
  const submit=()=>lab.action('Checking',async()=>{
    const current=needsRun||!entry ? await lab.execute(code) : entry
    if(current.result.status!=='complete'||!stage)return
    const grade=await api<Grade>('/api/submissions',{...body,run_id:current.run_id,milestone_id:stage.id})
    lab.setEntry({...current,result:{...current.result,grade,graded_milestone:stage.id}})
    if(grade.progress)setProgress({...grade.progress,explanation:grade.explanation})
    lab.setPanel('Evidence');setView('Mission');if(stage.id==='defense')setOutputSize(58)
  })
  if(!mission||!progress)return <div className="loading">{lab.error||'Opening the lab…'}</div>
  const done=index<0
  const count=done?mission.milestones.length:index
  const head=progress.record.head
  const ref=progress.explanation
  const confirm=(text:string,label:string,fn:()=>Promise<void>)=><div className="confirm"><p>{text}</p><button className="primary" disabled={locked} onClick={()=>lab.action('Saving',fn)}>{label}</button></div>
  const reopen=(step:string)=>({title:'Revise investigation?',content:confirm('This reopens the selected step and clears later progress. Your code and journal will stay available.','Reopen step',async()=>{
    const p=await api<Progress>(base+'/revisit/'+step,body)
    setProgress({...p,explanation:ref});lab.setDialog('')})})
  return <Workspace lab={lab} asideRef={aside} outputSize={outputSize} setOutputSize={setOutputSize}
    header={<button onClick={()=>lab.setDialog(ref?'Reference':'Reveal')} disabled={locked}><BookOpen size={16}/><span>{ref?'Reference':'Reveal solution'}</span></button>}
    tools={!done&&<button className="primary" onClick={submit} disabled={locked||!code.trim()||progress.revision_required}><Send size={14}/>{busy==='Checking'?'Checking…':needsRun?'Run & submit':'Submit'}</button>}
    empty={<><b>Run the three probes</b><p>Compare the signed margins. Edit the strings to test your own examples.</p></>}
    evidence={entry?.result.grade?<Evidence grade={entry.result.grade}/>:<p>Submit the current step to check your code and review measurements here.</p>}
    journalNote={item=>item.result.grade&&<Evidence grade={item.result.grade}/>}
    dialogs={{
      ...(ref?{Reference:{title:'Reference investigation',content:<Reference text={ref.canonical_solution}/>}}:{}),
      Reveal:{title:'Reveal solution?',content:confirm('This marks the mission as assisted. You can keep experimenting and reopen the walkthrough at any time.','Reveal and continue',async()=>{
        const data=await api<{progress:Progress;explanation:Ref}>(base+'/reveal',body)
        setProgress({...data.progress,explanation:data.explanation});lab.setDialog('Reference')})},
      locate:reopen('locate'),falsify:reopen('falsify')}}
    aside={<>
      <div className="mission-top">
        <div className="eyebrow"><FlaskConical size={14}/> Guided investigation <span>{count} / 6 verified</span></div>
        <h1>{mission.title}</h1>
        <div className="steps">{mission.milestones.map((s,i)=><i key={s.id} title={s.title} className={i<count?'passed':i===index?'active':''}/>)}</div>
        {progress.solution_revealed&&<small>Solution revealed · assisted progress</small>}
      </div>
      <nav aria-label="Brief">{['Mission','Python API','Progress'].map(v=><button aria-pressed={view===v} key={v} className={view===v?'on':''} onClick={()=>setView(v)}>{v}</button>)}</nav>
      <div className="brief">
      {view==='Mission'&&<>
        {index===0&&<>
          <p className="lead">Two edits break the same palindrome. Why does the model catch only one?</p>
          <table><thead><tr><th>Sequence</th><th>True label</th><th>Model verdict</th></tr></thead>
            <tbody>{mission.examples.map((x,i)=><tr key={i} className={i===1?'anomaly':''}><td><code>{x.input.join('')}</code></td><td>{i?'Reject':'Accept'}</td><td>{x.output[0]} {i===1&&<span>· error</span>}</td></tr>)}</tbody>
          </table>
          <p>{mission.behavior}</p>
        </>}
        {stage?<section>
          <div className="step-tag">Step {index+1} of 6 {head&&<span>Tracking L{head[0]}H{head[1]}</span>}</div>
          <h2>{stage.title}</h2><p>{stage.description}</p>
          <div className="criteria"><b>What to submit</b><p>{stage.verification}</p></div>
          {stage.starter&&<><pre>{stage.starter}</pre><button className="outline" onClick={()=>lab.insert(stage.starter)} disabled={locked||code.includes(stage.starter.split('\n')[0])}><Code2 size={15}/>Insert starter at end</button></>}
          <div className="hints">
          {stage.hints.slice(0,hintCount).map((hint,i)=><p key={i}><b>Hint {i+1}</b> {hint}</p>)}
          {hintCount<stage.hints.length&&<button onClick={()=>{localStorage.setItem(key+stage.id,String(hintCount+1));setHintCount(hintCount+1)}}><Lightbulb size={16}/>Show hint {hintCount+1} of {stage.hints.length}</button>}</div>
          {index>2&&<button className="link" onClick={()=>lab.setDialog('locate')}>Investigate another head</button>}
          {index===5&&<>{progress.revision_required&&<p>This forecast was tested. Review the measurements in your journal and reopen step 5 before testing new prefixes.</p>}
            <button className="link" onClick={()=>lab.setDialog('falsify')}>Revise forecast</button><details><summary>Recorded claim</summary><pre>{JSON.stringify(progress.record.claim,null,2)}</pre></details></>}
        </section>:<><div className="step-tag"><Check size={16}/>{progress.completed_independently?'Completed without the reference':'Completed with reference'}</div><h2>Six stages verified</h2>
          <p>Your measurements and final forecast survived the tests. Every step here told you what to measure. The next investigation does not.</p>
          <div className="choices"><a className="primary" href="#center">Start the Center Problem <ArrowRight size={16}/></a><button className="outline" onClick={()=>lab.setDialog('Reference')}>Read the investigation</button></div></>}
      </>}
      {view==='Python API'&&<PythonApi tools={mission.tool_reference} intro="3 layers · 4 heads · 48 residual dimensions. Lines starting with # %% split the script into cells that share variables until you clear them, reload or leave it idle for 15 minutes. Submit replays top-level functions with imports and literal constants. Use the arguments provided."/>}
      {view==='Progress'&&<><h2>{progress.earned_points} / 100 evidence points</h2><p>Each stage verifies one measurement or prediction. Scientific prose stays in your journal for review.</p>{mission.milestones.map((s,i)=><article key={s.id}><b>{i<count?<Check size={14}/>:i===count?<ArrowRight size={14}/>:<Lock size={14}/>} {s.title}</b><p>{s.description}</p></article>)}</>}
      </div>
    </>}/>
}

function Evidence({grade}:{grade:Grade}){
  return <><b className={grade.passed?'success':'failure'}>{grade.passed?<Check size={16}/>:<CircleAlert size={16}/>} {grade.milestone_id} · {grade.passed?'verified':grade.checks.measurement_verified?'measurement verified · revise forecast':'needs work'}</b>
    {grade.feedback.map(f=><p key={f} className="feedback">{f}</p>)}
    <Metrics data={grade.checks}/>
    {grade.checks.alternative!=null&&<><h3>Comparison head</h3><Metrics data={grade.checks.alternative as Record<string,unknown>}/></>}
    {grade.checks.prefixes!=null&&<small>Deltas are signed EOS margin changes in logits. Counts refer to distinct prefixes in this sample.</small>}
  </>
}

function Metrics({data}:{data:Record<string,unknown>}){
  return <div className="metrics">{Object.entries(data).filter(([k])=>k!=='alternative').map(([k,v])=>
    <div key={k}><small>{k.replaceAll('_',' ')}</small><b>{typeof v==='number'&&!Number.isInteger(v)?v.toFixed(3):JSON.stringify(v)}</b></div>)}</div>
}
