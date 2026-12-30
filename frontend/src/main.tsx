import React from 'react'
import ReactDOM from 'react-dom/client'
import {hosted, identify, person} from './session'
import './styles.css'

// Saved work is keyed by the person, so no screen may load before we know who that is.
async function open(){
  await identify()
  const {default:Page} = hosted&&!person ? await import('./SignIn') : await import('./App')
  ReactDOM.createRoot(document.getElementById('root')!).render(<React.StrictMode><Page/></React.StrictMode>)
}
void open()
