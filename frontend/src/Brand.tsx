export function Brand(){
  return <a className="brand" href="#problems" aria-label="CircuitLab problems">
    <svg viewBox="0 0 32 34" width="31" height="33" aria-hidden>
      {[12,6,0].map((y,i)=><path key={i} d="M16 1 31 9 16 17 1 9Z" transform={'translate(0 '+y+')'} fill={['#124c40','#239774','#53cf9d'][i]} stroke="white" strokeWidth="1.25"/>)}
      <path d="M10 9 16 6 22 9 16 12Z" fill="#135744"/>
    </svg>Circuit<span>Lab</span>
  </a>
}

export function Difficulty({level}:{level:string}){
  return <span className={'difficulty '+level}><i/><i/><i/>{level}</span>
}
