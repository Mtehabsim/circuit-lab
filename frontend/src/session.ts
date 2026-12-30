/** Who is using the page. main.tsx settles this before anything else loads. */
export type Person = {id:string; name:string; email:string}
export let hosted = false
export let person:Person|null = null
export let session = ''

export async function identify(){
  // An API without accounts answers 404, and one that is down does not answer. Both mean local use.
  const me = await fetch('/api/me').then(r=>r.ok?r.json():null).catch(()=>null) as {hosted:boolean;user:Person|null}|null
  hosted = !!me?.hosted
  if(hosted){
    person = me!.user
    session = person?.id||''
    return
  }
  session = localStorage.getItem('circuit-session') || sessionStorage.getItem('circuit-session') || crypto.randomUUID()
  localStorage.setItem('circuit-session',session)
}

export const noAnswer = () => hosted ? 'The server did not answer. Check your connection and try again.'
  : 'The local API did not answer. Check that it is running and retry.'

export async function signOut(){
  await fetch('/api/auth/logout',{method:'POST'}).catch(()=>{})
  location.href='/'
}
