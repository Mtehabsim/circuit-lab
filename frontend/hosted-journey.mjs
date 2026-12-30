// Two people use a hosted CircuitLab. Needs a server started as described under "Host it" in the README,
// signing in through backend/tests/fake_google.py, with ada@example.com and alan@example.com invited.
import assert from 'node:assert/strict'
import { chromium } from 'playwright'

const url = process.env.HOSTED_URL || 'http://localhost:8020'
const shots = process.env.SHOTS
const browser = await chromium.launch({channel:process.env.CHROME_CHANNEL || 'chrome'})
const problems = []
const number = Math.floor(Math.random()*1e6) // An account shows its last output, so each journey needs its own.

async function visitor(email, size={width:1440,height:900}){
  const context = await browser.newContext({viewport:size})
  await context.grantPermissions(['clipboard-read','clipboard-write'],{origin:url})
  const page = await context.newPage()
  page.on('pageerror',e=>problems.push(e.message))
  page.on('console',m=>{if(/Content Security Policy/i.test(m.text()))problems.push(m.text())})
  // Google's own page. Choosing an account sends the browser back with a code.
  await context.route('**/authorize?**',route=>{
    const asked = new URL(route.request().url()).searchParams
    const code = Buffer.from(JSON.stringify({sub:'google-'+email,email,name:email.split('@')[0],nonce:asked.get('nonce')})).toString('base64url')
    return route.fulfill({status:302,headers:{location:asked.get('redirect_uri')+'?'+new URLSearchParams({code,state:asked.get('state')})}})
  })
  return page
}
const signIn = page=>page.getByRole('link',{name:'Continue with Google'}).click()
const shot = (page,name)=>shots?page.screenshot({path:shots+'/'+name+'.png'}):undefined
async function write(page,text){
  await page.locator('.editor .monaco-editor').first().click({position:{x:134,y:47}})
  await page.keyboard.press('ControlOrMeta+a')
  await page.evaluate(t=>navigator.clipboard.writeText(t),text)
  await page.keyboard.press('ControlOrMeta+v')
}
const output = (page,text)=>page.locator('.results .scroll').getByText(text).first().waitFor({timeout:90_000})

// Nobody gets in without an invitation.
const eve = await visitor('eve@example.com')
await eve.goto(url)
await eve.getByRole('heading',{level:1}).waitFor()
assert.equal(await eve.locator('.problem-row').count(),0)
await shot(eve,'sign-in')
await signIn(eve)
await eve.getByRole('alert').getByText('has not been invited').waitFor()
await shot(eve,'not-invited')

// Ada opens a problem link, signs in, and lands on that problem.
const ada = await visitor('ada@example.com')
await ada.goto(url+'/#problem/previous-token')
await signIn(ada)
await ada.waitForSelector('.monaco-editor')
assert.match(ada.url(),/#problem\/previous-token$/)
const saved = ada.waitForResponse(r=>r.request().method()==='PUT'&&r.request().postData().includes('kept = '+number))
await write(ada,`kept = ${number}\n# %%\nprint("ada", kept + 1)\n`)
await saved
await ada.getByRole('button',{name:'Run all fresh'}).click()
await output(ada,'ada '+(number+1))
await shot(ada,'workspace')

// A second notebook closes the first one, and the page says so.
const second = await ada.context().newPage()
await second.goto(url+'/#problem/inside-transformer')
await second.waitForSelector('.monaco-editor')
await write(second,`print("second")\n# %%\nprint("book", ${number})\n`)
await second.getByRole('button',{name:'Run all fresh'}).click()
await output(second,'book '+number)
await output(second,'closed your other one')
await shot(second,'notebook-closed')
await second.close()

// Alan sees none of it, whatever he asks for.
const alan = await visitor('alan@example.com')
await alan.goto(url)
await signIn(alan)
await alan.waitForSelector('.problem-row')
await shot(alan,'problems')
const adas = await ada.evaluate(()=>fetch('/api/me').then(r=>r.json()).then(me=>me.user.id))
const seen = await alan.evaluate(id=>Promise.all(['runs','submissions','drafts/previous-token'].map(p=>fetch('/api/sessions/'+id+'/'+p).then(r=>r.json()))),adas)
assert.deepEqual(seen,[[],[],{source:null}])

// Ada's phone has the work she saved on her laptop, and later edits travel back.
const phone = await visitor('ada@example.com',{width:390,height:844})
await phone.goto(url)
await signIn(phone)
await phone.waitForSelector('.problem-row')
await phone.getByRole('button',{name:'Quick guide'}).click()
await phone.getByText('saved to your account').waitFor()
await shot(phone,'phone')
await phone.goto(url+'/#problem/previous-token')
await phone.getByRole('button',{name:'Code',exact:true}).first().click()
await phone.locator('.view-line').getByText('kept').first().waitFor()
assert.equal(await phone.getByText('We kept your draft').count(),0)
await phone.waitForTimeout(1500) // Saved times are in whole seconds.
const moved = phone.waitForResponse(r=>r.request().method()==='PUT'&&r.request().postData().includes('from_phone'))
await write(phone,'from_phone = 1\n')
await moved
await ada.reload()
await ada.locator('.view-line').getByText('from_phone').first().waitFor()
await ada.getByRole('button',{name:'Undo restore'}).click()
await ada.locator('.view-line').getByText('kept').first().waitFor()

// The export that needs a local copy of CircuitLab is not offered.
await ada.getByRole('button',{name:'Export'}).click()
await ada.getByRole('button',{name:'Script (.py)'}).waitFor()
assert.equal(await ada.getByRole('button',{name:'Notebook (.ipynb)'}).count(),0)
await ada.keyboard.press('Escape')

// Signing out ends it.
await ada.goto(url+'/#problems')
await ada.getByRole('button',{name:'Sign out'}).click()
await ada.getByRole('link',{name:'Continue with Google'}).waitFor()
assert.equal(await ada.evaluate(()=>fetch('/api/challenges').then(r=>r.status)),401)
assert.deepEqual(problems,[])
await browser.close()
console.log('Hosted journey passed')
