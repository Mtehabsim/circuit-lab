import {useEffect, useRef, useState} from 'react'
import {ArrowRight, BookOpen, CheckCircle2, CircleAlert, Lightbulb, LockKeyhole, Plus, Send} from 'lucide-react'
import {hosted} from './session'
import {api, body, session, useLab, type Grade, type Progress, type Tool} from './lab'
import {PythonApi, Reference, Workspace} from './Workspace'
import {Difficulty} from './Brand'
import './practice.css'

type Field = {name:string; type:string; description:string}
type Lesson = {
  purpose:string; parameters:Field[]; returns:Field[]; constraints:string[]
  practice_examples:{code:string; output:string; explanation:string
    attention_labels:string[]; attention_weights:number[][]}[]
  concepts:{title:string; body:string; code?:string}[]; approaches:string[]
}
type Exercise = {
  title:string; order:number; difficulty:string; description:string; behavior:string; metric:string
  lesson:Lesson; hints:string[]; submission_schema:{signature:string; function:string}
  starter_code:string; task_goal:string; tool_reference:Tool[]; category:string
}

// Upgrade both generations of untouched pre-TransformerLens starters. Keep every edited draft, even one
// with a single extra comment. Existing runs and their source stay in the journal.
const oldStarters:Record<string,string[]> = {
  'inside-transformer': [
    'e81320efcad8917131d5dbe520ea483ddb307d7d2b205750c8c615df6a99471e',
    'a235b73db732b4d46ab7fa560863263237e6b535a10ad5e80212e11a25993d00',
  ],
  'previous-token': [
    '52a3d602deb5fa95d4c78a530767014bcc56ec2463b4901a0965e1caff9a4c0c',
    '48b581919c984d4af12c38712568e8ad8115a6195f30d0acef0bf252b4421bc0',
  ],
  'attention-detective': [
    '49bcbbef613b8e7d20bc44da6618ddbf8ace2455a17b5dbaf9473a33236bc8f8',
    'f62dde2e10db6e53409d8e9bb722c1b7be57c8d8cfc4a9a67d8a218ff801b0e9',
  ],
  'zero-ablation': [
    'fd5d0da7a57cf9a02a190fdd8d08b367dfb96d43ae12cccf622b3747dced4e1c',
    '0431750a168489d9c38d06f985a64a7176c8e1c71b0ef658e6afd168f2c21cfb',
  ],
  'the-decoy': [
    '0a991ac800e098de583472d13b440affa4a12d7739da7cbe9ea51ab148a69dba',
    '29b9ea87cdf7c1cca3bd04d059d08d037c50f90a98079d937e4f31b5c086f7d9',
  ],
  'follow-the-value': [
    'f313be7367e7affa623d7ec0116e28ed69003012bf3b66db25ec23c0ad4d9904',
    'bfd879856cdb9406bfbaa2fab333996033f179fb97276f1fbef3c6f124849408',
  ],
  'repair-prediction': [
    'a72857bf109c6f9f3d4ca16358e857e01be56da0470aa49fe1356265e39d76cc',
    '3c32fdff4d9ea5057854c9a78f26fb899024d63a115d40b4747386643111ee30',
  ],
  'induction': [
    '42c09243a2af29020b45d673d3c9aa4d486a7cf04f7da9ce9e56792162753afd',
    '1424d01acab6ea447e30f15fd1a6f65da19cbd64720b5b427bbd66fb946befba',
  ],
}
async function untouched(id:string, code:string){
  if (!crypto.subtle || !oldStarters[id]) return false
  const digest=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(code))
  const hex=Array.from(new Uint8Array(digest),n=>n.toString(16).padStart(2,'0')).join('')
  return oldStarters[id].includes(hex)
}

function Result({grade}:{grade:Grade}){
  return <>
    <b className={grade.passed?'success':'failure'}>
      {grade.passed?<CheckCircle2 size={16}/>:<CircleAlert size={16}/>}
      {grade.passed?'Verified':'Needs work'} · {String(grade.checks.passed)} / {String(grade.checks.total)} checks passed
    </b>
    {grade.feedback.map((text,i)=><p className="feedback" key={i}>{text}</p>)}
    <small>Checked on fresh strings, reordered heads and a separately trained model. Seed {String(grade.checks.seed)}</small>
  </>
}

function Fields({fields}:{fields:Field[]}){
  return <dl className="fields">{fields.map(field=><div key={field.name}>
    <dt><code>{field.name}</code><small>{field.type}</small></dt>
    <dd>{field.description}</dd>
  </div>)}</dl>
}

function AttentionTable({labels,rows}:{labels:string[];rows:number[][]}){
  return <table className="attention-example">
    <caption>Attention by letter</caption>
    <thead><tr><th scope="col">From ↓</th>
      {labels.map((label,i)=><th scope="col" key={i}>To {label}</th>)}
    </tr></thead>
    <tbody>{rows.map((row,i)=><tr key={i}>
      <th scope="row">{labels[i]}</th>
      {row.map((weight,j)=><td key={j} className={weight===Math.max(...row)?'peak':''}>
        {Number((weight*100).toFixed(2))}%
      </td>)}
    </tr>)}</tbody>
  </table>
}

function Problem({problem,learn}:{problem:Exercise;learn:()=>void}){
  const {lesson, submission_schema:schema}=problem
  return <>
    <p className="lead">{problem.description}</p>
    <p>{lesson.purpose}</p>
    <section className="contract">
      <h2>Implement</h2>
      <code>{schema.signature}</code>
      <p>{problem.task_goal}</p>
    </section>
    <h3>What to return</h3>
    <Fields fields={lesson.returns}/>
    <details className="inputs">
      <summary>Parameters <span>{lesson.parameters.map(x=>x.name).join(', ')}</span></summary>
      <Fields fields={lesson.parameters}/>
    </details>
    {lesson.practice_examples.map((e,i)=><section className="example" key={i}>
      <h3>Example {i+1}</h3>
      <pre>{e.code}</pre>
      <small>Expected printout</small>
      <pre>{e.output}</pre>
      {!!e.attention_labels?.length&&<AttentionTable labels={e.attention_labels} rows={e.attention_weights}/>}
      <p>{e.explanation}</p>
    </section>)}
    <h3>Constraints</h3>
    <ul>{lesson.constraints.map(c=><li key={c}>{c}</li>)}</ul>
    <details><summary>How grading works</summary>
      <p>Run lets you explore. Submit calls <code>{schema.function}</code> in a fresh process with new inputs, reordered heads and a second trained model. It checks your return value. Printing is optional.</p>
      <p>Use the supplied arguments. Only imports, functions and literal constants from your script are available during grading. Every check must pass. Indices must match exactly and numerical values must be within 0.0001.</p>
    </details>
    <button className="link" onClick={learn}>Explore the concepts <ArrowRight size={14}/></button>
  </>
}

function Learn({problem,add,locked}:{problem:Exercise;add:(code:string)=>void;locked:boolean}){
  return <>
    <p className="lead">{problem.lesson.purpose}</p>
    <p>{problem.behavior}</p>
    {problem.lesson.concepts.map(c=><section className="concept" key={c.title}>
      <h3>{c.title}</h3>
      <p>{c.body}</p>
      {c.code&&<>
        <pre>{c.code}</pre>
        <button className="link" disabled={locked} onClick={()=>add('# %% '+c.title+'\n'+c.code)}>
          <Plus size={14}/>Add to editor as a cell
        </button>
      </>}
    </section>)}
    <h3>Approaches to try</h3>
    <ul>{problem.lesson.approaches.map(a=><li key={a}>{a}</li>)}</ul>
    <small>Added cells go below your work. Run a cell to inspect its output. Submit checks your function separately.</small>
  </>
}

export default function Practice({id}:{id:string}){
  const key='practice:'+id+':'+session
  const lab=useLab(id,key)
  const [problem,setProblem]=useState<Exercise>()
  const [next,setNext]=useState('')
  const [progress,setProgress]=useState<Progress>()
  const [tab,setTab]=useState('Problem')
  const [hints,setHints]=useState(Number(localStorage.getItem(key+':hints'))||0)
  const [showMigration,setShowMigration]=useState(false)
  const [height,setHeight]=useState(34)
  const aside=useRef<HTMLElement>(null)
  const base='/api/missions/'+id
  useEffect(()=>{
    let active=true
    Promise.all([api<Exercise>('/api/challenges/'+id),api<Progress>(base+'/progress?session_id='+session),
      api<{id:string;order:number}[]>('/api/challenges')]).then(async ([p,record,items])=>{
        if(!active)return
        if(p.category!=='Foundations')throw Error('Unknown problem')
        const runs=await lab.load(p.starter_code,code=>untouched(id,code))
        if(!active)return
        document.title=p.title+' · CircuitLab'
        const after=items.find(x=>x.order===p.order+1)
        setNext(after?.id==='palindrome-machine'?'#guided':'#problem/'+after?.id)
        setProblem(p);setProgress(record);lab.setEntry(runs.find(r=>r.result))
      }).catch(e=>active&&lab.setError(e.message))
    return ()=>{active=false}
  },[id,base])
  // Offer an upgrade once to returning learners with edits from the old API.
  // lab.load resolves local and remote drafts before setting the starter.
  useEffect(()=>{
    if(hosted||!lab.starter||localStorage.getItem(key+':transformerlens'))return // Hosted accounts are all newer than that API.
    if(lab.code && lab.code!==lab.starter)setShowMigration(true)
    localStorage.setItem(key+':transformerlens','1')
  },[key,lab.starter])
  if(!problem||!progress)return <div className="loading">{lab.error||'Opening problem…'}<p><a href="#problems">All problems</a></p></div>
  const solved=progress.next_milestone_id===null
  const reference=progress.explanation
  const view=(name:string)=>{
    setTab(name)
    lab.setScreen('brief')
    if(aside.current)aside.current.scrollTop=0
  }
  const submit=()=>lab.action('Checking',async()=>{
    const run=lab.stale||!lab.entry||lab.entry.result.status!=='complete'||lab.entry.result.grade?
      await lab.execute(lab.code):lab.entry
    if(run.result.status!=='complete')return
    const grade=await api<Grade>('/api/submissions',{...body,run_id:run.run_id})
    lab.setEntry({...run,result:{...run.result,grade}})
    if(grade.progress)setProgress({...grade.progress,explanation:grade.explanation})
    lab.setPanel('Evidence');setHeight(42)
  })
  const reveal=()=>lab.action('Revealing',async()=>{
    const r=await api<{progress:Progress;explanation:Progress['explanation']}>(base+'/reveal',body)
    setProgress({...r.progress,explanation:r.explanation})
    lab.setDialog('')
    view('Editorial')
  })
  const advance=<a className="primary" href={next}>Next problem <ArrowRight size={16}/></a>
  const grade=lab.entry?.result.grade
  const openSolution=()=>reference?view('Editorial'):lab.setDialog('Reveal')
  return <Workspace lab={lab} asideRef={aside} outputSize={height} setOutputSize={setHeight}
    tools={<button className="primary" disabled={lab.locked||!lab.code.trim()} onClick={submit}><Send size={14}/>{lab.busy==='Checking'?'Checking…':'Submit'}</button>}
    header={<button disabled={lab.locked} onClick={openSolution} aria-label={reference?'Read editorial':'Reveal solution'}><BookOpen size={16}/><span>{reference?'Read editorial':'Reveal solution'}</span></button>}
    dialogs={{
      Reveal:{title:'Reveal the editorial?',content:<div className="confirm">
        <p>This marks the problem as Revealed. You can still edit, run and submit your code.</p>
        <button className="primary" disabled={lab.locked} onClick={reveal}>Reveal and continue</button></div>},
    }}
    journalNote={item=>item.result.grade&&<Result grade={item.result.grade}/>}
    empty={<><b>Try the example</b><p>Choose <strong>{/^# %%/m.test(lab.code)?'Run all fresh':'Run'}</strong> to run your code. Submit checks what <code>{problem.submission_schema.function}</code> returns on new inputs.</p></>}
    evidence={grade?<>{lab.stale&&<p>These checks apply to an earlier version of your code.</p>}<Result grade={grade}/>{grade.passed&&<div className="choices">{advance}<button className="outline" onClick={()=>view('Editorial')}>Worked solutions</button></div>}</>:<p>Submit your function to check it against new inputs.</p>}
    aside={<>
      <div className="mission-top practice-title">
        <div className="eyebrow">Foundations · {problem.order} / 8 <span>{solved?(progress.solution_revealed?'Solved with reference':'Solved'):progress.solution_revealed?'Revealed':''}</span></div>
        <h1>{problem.title}</h1>
        <div className="choices"><Difficulty level={problem.difficulty}/><small>· {problem.metric} · TransformerLens</small></div>
      </div>
      <nav className="practice-tabs" aria-label="Brief">{['Problem','Learn','Python API','Editorial'].map(t=>
        <button aria-pressed={tab===t} className={tab===t?'on':''} key={t} onClick={()=>view(t)}>
          {t==='Editorial'&&!reference&&<LockKeyhole size={13}/>}{t}
        </button>)}</nav>
      <div key={tab} className="brief practice">
        {tab==='Problem'?<>
          {showMigration&&lab.code!==lab.starter&&<div className="offer">
            <b>We kept your draft</b>
            <p>Foundations now uses TransformerLens. Read dimensions from <code>model.cfg</code> and include the batch axis when indexing cached tensors. See Python API for examples.</p>
            <p>Try the new starter and choose <strong>Undo restore</strong> to recover this draft.</p>
            <button className="outline" disabled={lab.locked} onClick={()=>lab.restore(lab.starter)}>Load new starter</button>
            <button disabled={lab.locked} onClick={()=>setShowMigration(false)}>Keep draft</button>
          </div>}
          {solved&&<div className="choices">{advance}</div>}
          <Problem problem={problem} learn={()=>view('Learn')}/>
          <div className="hints">{problem.hints.slice(0,hints).map((h,i)=><p key={h}><b>Hint {i+1}</b> {h}</p>)}
            {hints<problem.hints.length&&<button onClick={()=>{setHints(hints+1);localStorage.setItem(key+':hints',String(hints+1))}}><Lightbulb size={15}/>Show hint {hints+1} of {problem.hints.length}</button>}
          </div>
        </>:tab==='Learn'?<Learn problem={problem} add={lab.insert} locked={lab.locked}/>:
        tab==='Python API'?<PythonApi tools={problem.tool_reference} intro="Your model is a TransformerLens HookedTransformer with 2 layers and 10 heads per layer. Each letter is one token. The first axis is the batch, even for one string. Use torch, np and plt directly."/>:
        reference?<Reference text={reference.canonical_solution}/>:<>
          <h2>Worked solutions</h2>
          <p>Solve the problem to unlock the editorial. It walks through different implementations and a follow-up experiment.</p>
          <button className="outline" onClick={()=>view('Learn')}>Review concepts</button>
          <p>You can also reveal the solutions early. Your record will show that you used the reference.</p>
          <button className="outline" disabled={lab.locked} onClick={openSolution}>Reveal editorial</button>
        </>}
      </div>
    </>}/>
}
