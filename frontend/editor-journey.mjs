// Run against Vite and a local API. TEST_API can point at a disposable database.
import { chromium } from 'playwright'
import { randomUUID } from 'node:crypto'
import assert from 'node:assert/strict'

const browser = await chromium.launch({channel:process.env.CHROME_CHANNEL || 'chrome'})
const page = await browser.newPage({viewport:{width:1440,height:900}})
const id = randomUUID()
const key = 'practice:inside-transformer:'+id
const initial = 'a = 1\nb = 2\nc = 3'
const errors = []
let runs = 0
page.on('pageerror',e=>errors.push(e.message))
page.on('request',r=>{if(r.url().endsWith('/api/runs'))runs++})
if(process.env.TEST_API) await page.route('**/api/**',route=>{
  const url = new URL(route.request().url())
  return route.continue({url:process.env.TEST_API+url.pathname+url.search})
})
await page.addInitScript(({key,id,initial})=>{
  localStorage.setItem('circuit-session',id)
  localStorage.setItem(key,initial)
},{key,id,initial})
const press = shortcut=>page.keyboard.press(shortcut)
const editor = page.locator('.editor .monaco-editor').first()
const focus = ()=>editor.click({position:{x:140,y:25}})
async function leaveEditor(){
  await press('Escape')
  await press('Tab')
  assert.equal(await page.evaluate(()=>document.activeElement?.ariaLabel),'Height of the results')
}
const mod = 'ControlOrMeta+'
const all = ()=>press(mod+'a')
async function expectText(text) {
  await page.waitForFunction(([key,text])=>localStorage.getItem(key)===text,[key,text],{timeout:2500})
    .catch(async()=>assert.equal(await page.evaluate(key=>localStorage.getItem(key),key),text))
}
async function write(text){
  await all()
  await page.keyboard.insertText(text)
  await expectText(text)
}
async function menu(name){
  await page.getByRole('button',{name:'More editor actions'}).click()
  await page.getByRole('menuitem',{name}).click()
}

try {
  await page.goto((process.env.LAB_URL||'http://127.0.0.1:5173')+'/#problem/inside-transformer')
  await page.waitForSelector('.monaco-editor .view-line')
  const platform=await page.evaluate(()=>navigator.platform)
  const mac = /Mac/.test(platform)
  const duplicate = /Linux/.test(platform)?'Control+Shift+Alt+':'Shift+Alt+'
  await focus()
  const indented = initial.replace(/^/gm,'    ')
  await all()
  for(const [shortcut,expected] of [
    ['Tab',indented],['Shift+Tab',initial],[mod+']',indented],[mod+'[',initial],
    [mod+'/',initial.replace(/^/gm,'# ')],[mod+'z',initial],
    [mod+'Shift+z',initial.replace(/^/gm,'# ')],[mod+'/',initial],
  ]){
    await press(shortcut)
    await expectText(expected)
  }
  console.log('Multiline indent, outdent, comments, undo and redo passed')
  await write('x = 1\ny = 2')
  await press('Alt+ArrowUp')
  await expectText('y = 2\nx = 1')
  await press(duplicate+'ArrowDown')
  await expectText('y = 2\ny = 2\nx = 1')
  await press(mod+'Shift+k')
  await expectText('y = 2\nx = 1')
  await press('ArrowUp')
  await press(mod+'Enter')
  await expectText('y = 2\n\nx = 1')
  await press('ArrowDown')
  await press(mod+'Shift+Enter')
  await expectText('y = 2\n\n\nx = 1')
  await write('if True:')
  await press('Enter')
  await expectText('if True:\n    ')
  await press('Shift+Tab')
  await expectText('if True:\n')
  await press('Escape')
  await focus()
  await all()
  await press('Tab')
  await expectText('    if True:\n')
  console.log('Line edits and Python indentation passed')

  await write('foo = foo')
  await press('ArrowLeft')
  await press(mod+'d')
  await press(mod+'d')
  await page.keyboard.insertText('bar')
  await expectText('bar = bar')
  await press('Escape')
  await leaveEditor()
  await focus()
  await press('ArrowLeft')
  await press(mod+'Shift+l')
  await page.keyboard.insertText('var')
  await expectText('var = var')
  await press('Escape')
  await press(mod+'f')
  await page.waitForFunction(()=>document.activeElement?.ariaLabel==='Find')
  await press('Shift+Enter')
  await press('Escape')
  await press(mac?'Meta+Alt+f':'Control+h')
  await page.waitForSelector('.find-widget .replace-part textarea:visible')
  await press('Escape')
  await press('Control+g')
  await page.waitForFunction(()=>document.activeElement?.ariaLabel?.startsWith('Go to line'))
  await press('Escape')
  await press('F1')
  await page.waitForSelector('.quick-input-widget input:visible')
  await press('Escape')
  await menu('Command palette')
  await page.waitForSelector('.quick-input-widget input:visible')
  await press('Escape')
  await menu('Keyboard shortcuts')
  await page.getByRole('dialog',{name:'Keyboard shortcuts'}).waitFor()
  assert.match(await page.innerText('.shortcut-list'),/Shift \+ Tab/)
  await press('Escape')
  assert.equal(runs,0)
  console.log('Multiple cursors, Find, Replace, Go to Line, palette and shortcut help passed')

  await focus()
  await write('print(41 + 1)\n# %%\nprint(21 * 2)')
  const run = page.waitForResponse(r=>r.url().endsWith('/api/runs'))
  await press('Shift+Enter')
  const response = await (await run).json()
  assert.equal(response.cell_number,2)
  assert.equal(response.stdout.trim(),'42')
  assert.equal(runs,1)
  await page.waitForSelector('.scroll pre:has-text("42")')
  await focus()
  await leaveEditor()
  assert.deepEqual(errors,[])
  console.log('Shift+Enter ran only the active Python cell. Escape then Tab left the editor.')
} catch(error) {
  if(process.env.SHOT) await page.screenshot({path:process.env.SHOT})
  throw error
} finally {
  await browser.close()
}
