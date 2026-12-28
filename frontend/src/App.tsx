import { lazy, Suspense, useEffect, useState } from 'react'
import Problems from './Problems'
import './styles.css'

const Guided = lazy(()=>import('./Guided'))
const Open = lazy(()=>import('./Open'))
const Practice = lazy(()=>import('./Practice'))

export default function App(){
  const [route,setRoute]=useState(location.hash)
  useEffect(()=>{
    const change=()=>{setRoute(location.hash);window.scrollTo(0,0)}
    window.addEventListener('hashchange',change)
    return ()=>window.removeEventListener('hashchange',change)
  },[])
  useEffect(()=>{
    document.title=(route==='#guided'?'The Palindrome Machine':route==='#center'?'The Center Problem':'Problems')+' · CircuitLab'
  },[route])
  return <Suspense fallback={<div className="loading">Opening workspace…</div>}>
    {route==='#center'?<Open/>:route==='#guided'?<Guided/>:
     route.startsWith('#problem/')?<Practice key={route} id={route.slice(9)}/>:<Problems/>}
  </Suspense>
}
