import { useEffect, useState } from 'react'
import { ArrowRight, BookOpen, Check, Circle, CircleAlert, Code2, FlaskConical, Info, Lightbulb, Snowflake } from 'lucide-react'
import { noAnswer } from './session'
import { api, body, download, session, useLab, type Tool } from './lab'
import { PythonApi, Reference, Workspace } from './Workspace'

type Range=[number,number]
type Arm={label:string;effect:number;se:number;flipped:number;starting_margin:number
  mismatch_location:[string,number][];receiver_letter:[string,number][];donor_letter:[string,number][];starting_verdict:[string,number][];length:[string,number][];internal_edit:[string,number][]}
type Measured={trials:number;tries:number;factors:string[];arms:Arm[];contrast:number;se:number;interval:Range;outcome:string
  predicts:Range;rival_predicts:Range;sound:boolean;controlled:boolean;moved?:boolean;feedback:string[]}
type Claim={question:string;hypothesis:string;rival:string;predicts:Range;rival_predicts:Range}
type Experiment={id:string;seed:number;revision:string;claim:Claim;result:Measured;created_at:string;source:string}
type Behavior={passed:boolean;accuracy:number;location_only:number;examples:number;correct_by_location:Record<string,Range>;feedback:string[]}
type TestRecord={id:string;seed:number;revision:string;result:Behavior;source:string}
type State={machine:string;machines:string[];behavior_history:TestRecord[];best_behavior:Behavior|null;latest_kind?:string;legacy:Experiment[];machine_number:number;machines_left:number;revealed:boolean;complete:boolean;earned_points:number
  criteria:{id:string;points:number;title:string;description:string;met:boolean}[];behavior:Behavior|null;behavior_attempts:number;experiments:Experiment[];debrief?:string}
type Mission={title:string;behavior:string;starter_code:string;hints:string[];tool_reference:Tool[]}
type Reply={invalid?:string;id?:string;result?:Measured|Behavior;state:State}
type Shown={kind:'experiment';id:string}|{kind:'behavior';id?:string}|{kind:'invalid';message:string}

const missionId='center-mismatch'
const base='/api/investigation'
const skeleton=`def trial(model, rng):
    # Each fwd_hooks list holds (hook name, callback) pairs for model.lens.
    # Build one case. Return None to skip it.
    return [
        {"text": "", "donor": "", "fwd_hooks": []},
        {"text": "", "donor": "", "fwd_hooks": []},
    ]

commitment = {
    "question": "",
    "arms": ["", ""],
    "hypothesis": "",
    "predicts": [-1, 1],        # first arm minus second, in logits
    "rival": "",
    "rival_predicts": [2, 3],
}
`
const outcomes:Record<string,string>={supported:'Hypothesis supported','rival supported':'Hypothesis refuted, rival fits',neither:'Both accounts refuted',unresolved:'Not settled yet, both accounts still fit',compatible:'Not settled yet, the result only partly fits'}

// A matching number from an uncontrolled comparison does not support anything yet.
const headline=(r:Measured)=>!r.sound?'Edit does not test the question':!r.controlled?'Not a controlled comparison':
  outcomes[r.outcome]+(clear(r)&&r.moved===false?', but the effect is too small to explain the anomaly':'')
const clear=(r:Measured)=>['supported','rival supported'].includes(r.outcome)
// Red marks a design that has to be fixed. An open or negligible result is an ordinary finding.
const tone=(r:Measured)=>!r.sound||!r.controlled?'failure':clear(r)&&r.moved!==false?'success':'neutral'

export default function Open(){
  const [initial,setInitial]=useState<State>()
  const [error,setError]=useState('')
  useEffect(()=>{api<State>(base+'?session_id='+session).then(setInitial).catch(e=>setError(e.message))},[])
  return initial?<Investigation key={initial.machine} initial={initial} change={setInitial}/>:<div className="loading">{error||'Opening the lab…'}</div>
}

function Investigation({initial,change}:{initial:State;change:(s:State)=>void}){
  const key='center:'+session+':'+initial.machine
  const lab=useLab(missionId,key,initial.machine)
  const [mission,setMission]=useState<Mission>()
  const [state,setState]=useState<State>(initial)
  const who={...body,machine:initial.machine}
  const [view,setView]=useState('Question')
  const [shown,setShown]=useState<Shown>()
  const [claim,setClaim]=useState<Claim>()
  const [prompts,setPrompts]=useState(Number(localStorage.getItem(key+':prompts'))||0)
  const [outputSize,setOutputSize]=useState(38)
  const {code,locked,busy,entry,stale}=lab

  useEffect(()=>{
    let active=true
    api<Mission>('/api/challenges/'+missionId).then(async m=>{
      const s=initial
      if(!active)return
      const runs=await lab.load(m.starter_code)
      if(!active)return
      setMission(m);setState(s);lab.setEntry(runs.find(r=>r.result))
      if(s.latest_kind==='behavior'){setShown({kind:'behavior'});lab.setPanel('Evidence');setOutputSize(62)}
      else if(s.experiments.length){setShown({kind:'experiment',id:s.experiments[s.experiments.length-1].id});lab.setPanel('Evidence');setOutputSize(62)}
    }).catch(()=>active&&lab.setError('Cannot load the investigation. '+noAnswer()))
    return ()=>{active=false}
  // eslint-disable-next-line react-hooks/exhaustive-deps
  },[])
  if(!mission||!state)return <div className="loading">{lab.error||'Opening the lab…'}</div>

  function show(reply:Reply,kind:'experiment'|'behavior'){
    setState(reply.state)
    setShown(reply.invalid?{kind:'invalid',message:reply.invalid}:kind==='behavior'?{kind}:{kind,id:reply.id!})
    lab.setPanel('Evidence');setOutputSize(62)
  }
  const testBehavior=()=>lab.action('Testing predict()',async()=>show(await api<Reply>(base+'/behavior',{...who,source:code}),'behavior'))
  // The claim is read from a run of this exact source, then frozen together with it.
  const prepare=()=>lab.action('Running',async()=>{
    const current=stale||!entry||entry.result.status!=='complete' ? await lab.execute(code) : entry
    if(current.result.status!=='complete')return
    const c=current.result.submission as Claim|undefined
    const range=(r:unknown)=>Array.isArray(r)&&r.length===2&&r.every(x=>typeof x==='number')
    if(!c||!range(c.predicts)||!range(c.rival_predicts)){
      setShown({kind:'invalid',message:'Define a top-level dictionary named commitment with a question, a hypothesis, a rival and a [low, high] range for each. “Insert blank experiment” adds its fields.'});lab.setPanel('Evidence');return
    }
    setClaim(c);lab.setDialog('Commit')
  })
  const freeze=()=>lab.action('Testing on fresh cases',async()=>{
    lab.setDialog('')
    show(await api<Reply>(base+'/commit',{...who,source:code,claim}),'experiment')
  })
  const update=(path:string,after:()=>void)=>lab.action('Saving',async()=>{setState(await api<State>(base+path,who));after()})
  const activeTest=shown?.kind==='behavior' && shown.id ? state.behavior_history.find(t=>t.id===shown.id)?.result : state.behavior
  const current=shown?.kind==='experiment'?state.experiments.find(e=>e.id===shown.id):undefined
  const machine=state.machine.replace('machine-','Machine ').replace(/ (.)/,(_,x)=>' '+x.toUpperCase())
  const upcoming=state.criteria.find(c=>!c.met)
  const next=state.machines_left>0&&<button className="outline" disabled={locked} onClick={()=>lab.action('Switching',async()=>{change(await api<State>(base+'/next-machine',who))})}>Investigate another machine <ArrowRight size={16}/></button>

  return <Workspace lab={lab} outputSize={outputSize} setOutputSize={setOutputSize} report={()=>api(base+'/report?session_id='+session+'&machine='+state.machine)}
    header={<button onClick={()=>lab.setDialog(state.debrief?'Reference':'Reveal')} disabled={locked}><BookOpen size={16}/><span>{state.debrief?'Debrief':'Open debrief'}</span></button>}
    tools={<>
      <button className="run" onClick={testBehavior} disabled={locked||!code.trim()} title="Test predict(text) on fresh strings">Test predict()</button>
      <button className="primary" onClick={prepare} disabled={locked||!code.trim()} title="Review your predictions, then test them"><Snowflake size={14}/>{busy.startsWith('Testing on')?'Testing…':'Commit experiment'}</button></>}
    empty={<><b>Start anywhere</b><p>Both machines are loaded. Find out when this one is wrong before asking why.</p></>}
    evidence={shown?.kind==='invalid'?<><b className="failure"><CircleAlert size={16}/> Nothing was tested</b><p className="feedback">{shown.message}</p><small>Fix this and try again. Nothing was added to your record.</small></>
      :shown?.kind==='behavior'&&activeTest?<BehaviorEvidence b={activeTest} best={state.best_behavior} previous={state.behavior_history.at(-2)?.result} prior={!!shown.id}/>
      :current?<ExperimentEvidence e={current}/>
      :<p>Results of committed experiments and behavior tests appear here.</p>}
    dialogs={{
      ...(state.debrief?{Reference:{title:'Debrief',content:<><Reference text={state.debrief}/>{next&&<div className="confirm">{next}</div>}</>}}:{}),
      Reveal:{title:'Open the debrief early?',content:<div className="confirm"><p>The debrief explains this anomaly, including what we measured on your machine. Your record will show that you read it. You can then continue, or start on a machine you have not seen.</p>
        <button className="primary" disabled={locked} onClick={()=>update('/reveal',()=>lab.setDialog('Reference'))}>Open debrief</button></div>},
      Commit:{title:'Freeze this experiment?',content:claim&&<div className="confirm">
        <h2>{claim.question||'No question written'}</h2>
        <table><tbody>
          <tr><th>Hypothesis</th><td>{claim.hypothesis||'—'}</td><td className="range">{claim.predicts.join(' to ')}</td></tr>
          <tr><th>Rival</th><td>{claim.rival||'—'}</td><td className="range">{claim.rival_predicts.join(' to ')}</td></tr>
        </tbody></table>
        <p>Your script and both predictions are saved first, then tested on up to 60 distinct cases generated by your trial with a new seed. You can revise your ideas afterwards, but not this record.</p>
        <button className="primary" onClick={freeze} disabled={locked}><Snowflake size={14}/>Freeze and test</button></div>}}}
    aside={<>
      <div className="mission-top">
        <div className="eyebrow"><FlaskConical size={14}/> Open investigation <span>{machine}{state.machine_number>1?` · your ${state.machine_number}${['','st','nd','rd'][state.machine_number]||'th'}`:''}</span></div>
        <h1>{mission.title}</h1>
        {state.revealed&&<small>Debrief opened early on this machine</small>}
      </div>
      <nav aria-label="Brief">{['Question','Python API','Record'].map(v=><button aria-pressed={view===v} key={v} className={view===v?'on':''} onClick={()=>setView(v)}>{v}{v==='Record'&&state.experiments.length>0?` (${state.experiments.length})`:''}</button>)}</nav>
      <div className="brief">
      {view==='Question'&&<>
        <p className="lead">This machine behaves differently when the mismatch sits near the center of the sequence. Does your earlier explanation still hold?</p>
        <p>It had the same training recipe as the Palindrome Machine and a different random seed. Find cases where the machines disagree. Commit two rival predictions before testing an edit. The Python API tab describes the controls and sender calculation.</p>
        {state.complete&&<div className="criteria"><b>Investigation complete</b><p>Your account made a correct new prediction. Compare it with ours, then write your conclusion in the exported report.</p><div className="choices"><button className="outline" onClick={()=>lab.setDialog('Reference')}>Read the debrief</button>{next}</div></div>}
        <div className="step-tag">What counts as evidence <span>{state.earned_points} / 100</span></div>
        <div className="checks">{state.criteria.map(c=><details key={c.id+(c===upcoming)} className={c.met?'met':''} open={c===upcoming}>
          <summary>{c.met?<Check size={16} aria-label="Met"/>:<Circle size={16} aria-label="Not met yet"/>}<b>{c.title}</b><small>{c.points}</small></summary><p>{c.description}</p></details>)}</div>
        <p>Open any of these to see what it needs.</p>
        <p>A fair test that refutes your hypothesis earns the same as one that supports it. Attempts are recorded and never cost points.</p>
        <button className="outline" onClick={()=>lab.insert(skeleton)} disabled={locked||code.includes('def trial(')}><Code2 size={15}/>Insert blank experiment</button>
        <div className="hints">
          {mission.hints.slice(0,prompts).map((h,i)=><p key={i}>{h}</p>)}
          {prompts<mission.hints.length&&<button onClick={()=>{localStorage.setItem(key+':prompts',String(prompts+1));setPrompts(prompts+1)}}><Lightbulb size={16}/>{prompts?'Another question to ask yourself':'Stuck? Get a question to ask yourself'}</button>}</div>
      </>}
      {view==='Python API'&&<PythonApi tools={mission.tool_reference} intro="Lines starting with # %% split the script into cells that share variables until you clear them, reload or leave it idle for 15 minutes. Commits always replay from scratch."/>}
      {view==='Record'&&<>
        <h2>{state.earned_points} / 100 evidence points</h2>
        {state.best_behavior&&<p>Best prediction accuracy {Math.round(state.best_behavior.accuracy*100)}% across {state.behavior_attempts} tests. Passed criteria stay earned.</p>}
        {[...state.behavior_history].reverse().map((t,i)=><article key={t.id} className="record">
          <button onClick={()=>{setShown({kind:'behavior',id:i?t.id:undefined});lab.setPanel('Evidence');lab.show('results');setOutputSize(62)}}>{i?'Behavior test '+(state.behavior_attempts-i):'Latest behavior test'} · {Math.round(t.result.accuracy*100)}%</button>
          <p>Seed {t.seed} · revision {t.revision}</p>
          <button className="link" onClick={()=>lab.restore(t.source)}>Restore script</button>
        </article>)}
        {state.legacy.map(e=><article className="record" key={e.id}>Earlier grading version · unscored <button onClick={()=>lab.restore(e.source)}>Restore script</button></article>)}
        {state.machines.slice(0,-1).map(m=><article className="record" key={m}>
          <button onClick={()=>lab.openHistory(m)}>View {m} journal</button>
          <button onClick={async()=>{const r=await api<{filename:string;content:string}>(base+'/report?session_id='+session+'&machine='+m);download(r.filename,r.content)}}>Export {m} record</button></article>)}
        {[...state.experiments].reverse().map((e,i)=><article className="record" key={e.id}>
          <button onClick={()=>{setShown({kind:'experiment',id:e.id});lab.setPanel('Evidence');lab.show('results');setOutputSize(62)}}>{state.experiments.length-i}. {e.claim.question}</button>
          <p>{headline(e.result)}. {signed(e.result.contrast)} logits.</p><small>Seed {e.seed} · revision {e.revision}</small><br/>
          <button className="link" onClick={()=>lab.restore(e.source)}>Restore script</button></article>)}
        {!state.experiments.length&&!state.behavior&&<p>Committed experiments collect here with their frozen predictions. Export the report when you are ready to write a conclusion.</p>}
      </>}
      </div>
    </>}/>
}

const signed=(x:number)=>(x>=0?'+':'−')+Math.abs(x).toFixed(2)

function BehaviorEvidence({b,best,previous,prior}:{b:Behavior;best:Behavior|null;previous?:Behavior;prior:boolean}){
  return <><h3>{prior?'Saved attempt':'Latest attempt'} · {Math.round(b.accuracy*100)}%{best&&' · Best '+Math.round(best.accuracy*100)+'%'}{!prior&&previous&&' · '+signed((b.accuracy-previous.accuracy)*100)+' pp since previous'}</h3><b className={b.passed?'success':'failure'}>{b.passed?<Check size={16}/>:<CircleAlert size={16}/>} predict() · {b.passed?'beats location alone':'not beyond location yet'}</b>
    <p className="feedback">{b.feedback[0]}</p>
    <table><thead><tr><th>Mismatch</th><th>Verdicts you predicted</th></tr></thead><tbody>{Object.entries(b.correct_by_location).map(([k,[ok,n]])=><tr key={k}><td>{k}</td><td>{ok} of {n}</td></tr>)}</tbody></table>
    <small>Half of these strings were accepted and half rejected, so always giving one answer scores 50%.</small></>
}

function ExperimentEvidence({e}:{e:Experiment}){
  const r=e.result
  const rows:[string,(a:Arm)=>string][]=[
    ['Effect of the edit',a=>`${signed(a.effect)} ± ${(2*a.se).toFixed(2)}`],['Verdict changed',a=>`${a.flipped} of ${r.trials}`],['Margin before',a=>signed(a.starting_margin)],
    ['Edit',a=>list(a.internal_edit,1)],['Mismatch location',a=>list(a.mismatch_location)],['Receiver letter',a=>list(a.receiver_letter)],['Donor letter',a=>list(a.donor_letter)],['Starting verdict',a=>list(a.starting_verdict)],['Length',a=>list(a.length)]]
  const factor:Record<string,string>={'Edit':'internal edit','Mismatch location':'mismatch location','Receiver letter':'receiver letter','Donor letter':'donor letter','Starting verdict':'starting verdict','Length':'length'}
  return <>
    <b className={tone(r)}>{tone(r)==='success'?<Check size={16}/>:tone(r)==='failure'?<CircleAlert size={16}/>:<Info size={16}/>} {headline(r)}</b>
    <h3>{e.claim.question}</h3>
    <RangePlot r={r}/>
    {r.feedback.map(f=><p key={f} className="feedback">{f}</p>)}
    <table className="arms"><thead><tr><th></th>{r.arms.map(a=><th key={a.label}>{a.label}</th>)}</tr></thead>
      <tbody>{rows.map(([name,value])=><tr key={name} className={r.factors.includes(factor[name])?'differs':''}><th>{name}{r.factors.includes(factor[name])&&' · differs'}</th>{r.arms.map(a=><td key={a.label}>{value(a)}</td>)}</tr>)}</tbody></table>
    <small>Effects are changes in the EOS margin, in logits. Most common values are shown with counts. Ranges are two standard errors.</small>
  </>
}
const list=(values:[string,number][],k=3)=>values.slice(0,k).map(([v,n])=>`${v} (${n})`).join(', ')

/** Both predictions and the measurement on one axis. The sentence below it repeats the numbers. */
function RangePlot({r}:{r:Measured}){
  // Very wide predictions run off the edge rather than squeezing the measurement to a dot.
  const reach=Math.max(60,...r.interval.map(v=>Math.abs(v)*1.5))
  const edges=[0,...r.interval,...r.predicts,...r.rival_predicts].map(x=>Math.max(-reach,Math.min(reach,x)))
  const low=Math.min(...edges),high=Math.max(...edges),pad=(high-low)*.06
  const x=(v:number)=>130+(Math.max(low-pad,Math.min(high+pad,v))-low+pad)/(high-low+2*pad)*450
  const step=[.5,1,2,5,10,20,50,100,200].find(s=>(high-low)/s<=6)||500
  const ticks:number[]=[];for(let t=Math.ceil(low/step)*step;t<=high;t+=step)ticks.push(Number(t.toFixed(1)))
  const band=(v:Range,y:number,color:string,label:string)=><g><title>{`${label}: ${v[0]} to ${v[1]} logits`}</title>
    <rect x={130} y={y-13} width={450} height={26} fill="transparent"/>
    <rect x={x(v[0])} y={y-5} width={Math.max(3,x(v[1])-x(v[0]))} height={10} rx={4} fill={color}/><text x={120} y={y+4} textAnchor="end">{label}</text></g>
  return <svg className="rangeplot" viewBox="0 0 600 124" role="img" aria-label={`Predicted ${r.predicts.join(' to ')}, rival ${r.rival_predicts.join(' to ')}, measured ${r.contrast.toFixed(2)} logits`}>
    {ticks.map(t=><g key={t}><line x1={x(t)} x2={x(t)} y1={6} y2={96} className={t===0?'zero':''}/><text x={x(t)} y={112} textAnchor="middle">{t}</text></g>)}
    {band(r.predicts,20,'#1a8a6b','Hypothesis')}{band(r.rival_predicts,48,'#c2681d','Rival')}
    <g><title>{`Measured ${r.contrast.toFixed(2)}, plausible ${r.interval.map(v=>v.toFixed(2)).join(' to ')} logits`}</title>
      <rect x={130} y={63} width={450} height={26} fill="transparent"/>
      <line className="measured" x1={x(r.interval[0])} x2={x(r.interval[1])} y1={76} y2={76}/><circle cx={x(r.contrast)} cy={76} r={5}/><text x={120} y={80} textAnchor="end">Measured</text></g>
  </svg>
}
