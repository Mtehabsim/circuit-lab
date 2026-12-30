import {useEffect, useRef, useState} from 'react'
import {ArrowRight, ArrowRightLeft, Binary, Bookmark, BookOpen, Box, CheckCircle2, ChevronDown, ChevronRight, CircleDashed, CircleDot, CircleHelp, Eye, Focus, Grid3X3, Layers3, ListFilter, LogOut, Network, Orbit, ScanLine, Search, Unplug, X} from 'lucide-react'
import {api} from './lab'
import {hosted,noAnswer,person,session,signOut} from './session'
import {Brand,Difficulty} from './Brand'
import './problems.css'

type Problem={id:string;title:string;order:number;difficulty:string;category:string;metric:string;progress:string}
const icons=[Box,ArrowRightLeft,ScanLine,Unplug,Eye,Layers3,Focus,Network,Binary,Orbit]
const storage='bookmarks:'+session
const url=(p:Problem)=>p.id==='palindrome-machine'?'#guided':p.id==='center-mismatch'?'#center':'#problem/'+p.id
const topic=(p:Problem)=>p.category==='Foundations'?p.metric:p.id==='palindrome-machine'?'Guided investigation':'Open investigation'

function Circuit(){
  const nodes=[[20,27],[20,83],[20,139],[122,13],[122,62],[122,111],[122,160],[228,35],[228,85],[228,135],[333,85]]
  const edges=[[0,3],[0,4],[0,5],[1,3],[1,4],[1,5],[1,6],[2,4],[2,5],[2,6],[3,7],[3,8],[4,7],[4,8],[4,9],[5,7],[5,8],[5,9],[6,8],[6,9],[7,10],[8,10],[9,10]]
  return <svg className="circuit-art" viewBox="-70 -8 475 187" aria-hidden>
    <defs>
      <pattern id="dotgrid" x="0" y="0" width="13" height="13" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r="1" fill="#8bc2ab" opacity=".5"/></pattern>
      <linearGradient id="fade"><stop stopColor="#fff" stopOpacity="0"/><stop offset=".25" stopColor="#fff"/><stop offset=".85" stopColor="#fff"/><stop offset="1" stopColor="#fff" stopOpacity="0"/></linearGradient>
      <mask id="dots"><rect x="-70" y="-8" width="475" height="187" fill="url(#fade)"/></mask>
    </defs>
    <rect x="-70" y="-8" width="475" height="187" fill="url(#dotgrid)" mask="url(#dots)"/>
    {edges.map(([a,b])=>{
      const [x,y]=nodes[a],[u,v]=nodes[b],lit=(a===1&&b===5)||(a===5&&b===7)||(a===7&&b===10)
      return <path key={a+'-'+b} d={`M${x} ${y} C${x+46} ${y} ${u-46} ${v} ${u} ${v}`} fill="none" stroke={lit?'#11916c':'#8bbfaf'} strokeWidth={lit?2.8:1.2} opacity={lit?1:.74}/>
    })}
    {nodes.map(([x,y],i)=>{
      const lit=[1,5,7,10].includes(i)
      return <g key={i} transform={`translate(${x} ${y})`}>
        {lit&&<circle r={i===10?21:15} fill="#44cd94" opacity=".2"/>}
        <circle r={i===10?13:9} stroke={lit?'#087c59':'#65a995'} strokeWidth="1.6" fill={lit?'#12936a':'#f6fffb'}/>
        <circle r={i===10?4:3} fill={lit?'white':'#a4d8c5'}/>
      </g>
    })}
  </svg>
}

export default function Problems(){
  const [items,setItems]=useState<Problem[]>([])
  const [error,setError]=useState('')
  const [query,setQuery]=useState('')
  const [level,setLevel]=useState('')
  const [status,setStatus]=useState('')
  const [tab,setTab]=useState('All problems')
  const [saved,setSaved]=useState<string[]>(()=>JSON.parse(localStorage.getItem(storage)||'[]'))
  const guide=useRef<HTMLDialogElement>(null)
  useEffect(()=>{
    document.title='Problems · CircuitLab'
    api<Problem[]>('/api/challenges?session_id='+session).then(setItems).catch(()=>setError('Could not load problems. '+noAnswer()))
  },[])
  const tabs=['All problems','Foundations','Research']
  const solved=items.filter(p=>p.progress==='Solved').length
  const next=items.find(p=>p.progress==='In progress')||items.find(p=>p.progress==='Unsolved')
  const inTab=(p:Problem,t:string)=>t===tabs[0]||t==='Bookmarks'&&saved.includes(p.id)||t===tabs[1]&&p.category==='Foundations'||t===tabs[2]&&p.category!=='Foundations'
  const filtered=items.filter(p=>inTab(p,tab)&&(!level||p.difficulty===level)&&(!status||p.progress===status)&&
      (p.title+' '+topic(p)).toLowerCase().includes(query.trim().toLowerCase()))
  function save(id:string){
    const list=saved.includes(id)?saved.filter(x=>x!==id):[...saved,id]
    localStorage.setItem(storage,JSON.stringify(list))
    setSaved(list)
  }
  return <div className="catalog">
    <header><div className="catalog-bar">
      <Brand/>
      <button className={tab!=='Bookmarks'?'selected':''} onClick={()=>setTab(tabs[0])}><Grid3X3 size={16}/> Problems</button>
      <button className={tab==='Bookmarks'?'selected':''} onClick={()=>setTab('Bookmarks')}><Bookmark size={16}/> Bookmarks</button>
      <button onClick={()=>guide.current?.showModal()} aria-label="Quick guide"><CircleHelp size={17}/><span>Quick guide</span></button>
      {person&&<div className="account"><span title={person.email}>{person.name}</span><button onClick={()=>void signOut()} aria-label="Sign out"><LogOut size={16}/><span>Sign out</span></button></div>}
    </div></header>
    <main>
      <section className="catalog-hero">
        <Circuit/>
        <div><h1>{tab==='Bookmarks'?'Bookmarks':'Problem set'}</h1>
        <p>Mechanistic interpretability in Python. Inspect real activations and test causal claims.</p></div>
        {next&&<a href={url(next)}>{next.progress==='In progress'?'Resume problem':next.order===1?'Start first problem':'Continue practice'}<ArrowRight size={16}/></a>}
      </section>
      <div className="catalog-tools">
        <div className="catalog-tabs">
          {(tab==='Bookmarks'?['Bookmarks']:tabs).map(t=><button key={t} aria-pressed={t===tab} onClick={()=>setTab(t)}>{t}<span>{items.filter(p=>inTab(p,t)).length}</span></button>)}
        </div>
        <div className="catalog-progress">
          <span><b>{solved}</b> / {items.length} solved</span>
          <div className="track">{items.map(p=><i key={p.id} className={p.progress==='Solved'?'done':''}/>)}</div>
        </div>
      </div>
      <div className="catalog-filters">
        <label><Search size={18}/><input value={query} type="search" onChange={e=>setQuery(e.target.value)} aria-label="Search problems" placeholder="Search problems or topics…"/></label>
        <label><ListFilter size={16}/><select aria-label="Difficulty" value={level} onChange={e=>setLevel(e.target.value)}>
          <option value="">Difficulty</option>{['Easy','Medium','Hard'].map(x=><option key={x}>{x}</option>)}</select><ChevronDown size={15}/></label>
        <label><CircleDashed size={16}/><select aria-label="Status" value={status} onChange={e=>setStatus(e.target.value)}>
          <option value="">Status</option>{['Unsolved','In progress','Solved','Revealed'].map(x=><option key={x}>{x}</option>)}</select><ChevronDown size={15}/></label>
      </div>
      <div className="problem-list">
        <div className="problem-head"><span>#</span><span>Problem</span><span>Topic</span><span>Difficulty</span><span>Status</span></div>
        {filtered.map(p=>{
          const Icon=icons[p.order-1]||Box,bookmarked=saved.includes(p.id)
          const Status=p.progress==='Solved'?CheckCircle2:p.progress==='In progress'?CircleDot:p.progress==='Revealed'?BookOpen:CircleDashed
          return <div className="problem-row" key={p.id}>
            <a href={url(p)}>
              <span className="number">{String(p.order).padStart(2,'0')}</span>
              <span className="problem-title"><i><Icon size={18}/></i>{p.title}</span>
              <span className="topic">{topic(p)}</span>
              <span><Difficulty level={p.difficulty}/></span>
              <span title={p.progress} aria-label={p.progress} className={'solve-state '+p.progress.split(' ')[0]}><Status size={16}/><span>{p.progress}</span></span>
              <ChevronRight className="open-row" size={17}/>
            </a>
            <button aria-label={'Bookmark '+p.title} aria-pressed={bookmarked} onClick={()=>save(p.id)}><Bookmark size={17} fill={bookmarked?'currentColor':'none'}/></button>
          </div>
        })}
        {!filtered.length&&<div className="no-results">{error||(!items.length?'Loading problems…':tab==='Bookmarks'&&!saved.length?'Bookmark a problem to save it here.':'No matching problems.')}
          {!!items.length&&<button onClick={()=>{setTab(tabs[0]);setQuery('');setStatus('');setLevel('')}}>Show all problems</button>}
          {error&&<button onClick={()=>location.reload()}>Retry</button>}
        </div>}
      </div>
      <dialog ref={guide} className="modal" aria-label="Quick guide">
        <div className="dialog-title"><b>Quick guide</b><button onClick={()=>guide.current?.close()} aria-label="Close"><X size={18}/></button></div>
        <div className="confirm">
          <h2>Your first experiment</h2>
          <p>Start with <b>Inspect an Attention Head</b>. Run the example, then replace <code>pass</code> with your implementation. Printing helps you explore. The grader checks what your function returns.</p>
          <p>Each Foundations problem has a <b>Learn</b> tab with short experiments you can add to the editor. <b>Python API</b> lists the methods and tensor shapes. Solve the problem to open its <b>Editorial</b> and compare approaches.</p>
          <p>A line starting with <code># %%</code> begins a new cell. <b>Run cell</b> keeps the variables from cells you have already run. <b>Run all fresh</b> clears them and runs everything in order. The journal saves outputs and plots.</p>
          <p><b>Submit</b> replays your code from scratch. Foundations checks functions on new inputs and rearranged heads. The research missions ask you to defend predictions with experiments.</p>
          <p>Opening a solution early marks it Revealed. {hosted?'Your code and progress are saved to your account. Bookmarks and opened hints stay in this browser. Your code runs in a sealed space with no internet access.':'Your progress and bookmarks belong to this browser. Only run trusted Python on your machine.'}</p>
        </div>
      </dialog>
    </main>
  </div>
}
