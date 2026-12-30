import {Brand} from './Brand'
import './signin.css'

const problems:Record<string,string>={
  'not-invited':'That Google account has not been invited. Try the account your invitation was sent to, or ask the person who invited you.',
  failed:'Google sign-in did not finish. Please try again.',
}
const problem=problems[new URLSearchParams(location.search).get('sign-in')||'']

export default function SignIn(){
  return <div className="signin">
    <header><Brand/></header>
    <main>
      <h1>Look inside small transformers</h1>
      <p>Write Python that reads a model’s activations, change what it computes, and test your explanation on inputs you have not seen.</p>
      {problem&&<p role="alert" className="failure">{problem}</p>}
      <a className="signin-google" href="/api/auth/login" onClick={()=>sessionStorage.setItem('return-to',location.hash)}>Continue with Google</a>
      <p>CircuitLab is open to invited people for now.</p>
      <p className="signin-note">We store your name and email from Google, and the code, results and progress you create here. To have them deleted, ask the person who invited you.</p>
    </main>
  </div>
}
