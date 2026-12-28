// Run against a local API and Vite. Each browser context starts with empty storage.
import { randomUUID, createHash } from 'node:crypto'
import { chromium } from 'playwright'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

const browser = await chromium.launch({channel: process.env.CHROME_CHANNEL || 'chrome'})
const source = readFileSync(new URL('../docs/research/palindrome_solution.py',import.meta.url),'utf8')
const url = process.env.LAB_URL || 'http://127.0.0.1:5173'
const problems = []
async function lab(hash='/#guided'){
  const page = await browser.newPage({viewport:{width:1440,height:900}})
  if (process.env.TEST_API) await page.route('**/api/**', route => {
    const address = new URL(route.request().url())
    return route.continue({url:process.env.TEST_API+address.pathname+address.search})
  })
  page.on('pageerror',e=>problems.push(e.message))
  await page.context().grantPermissions(['clipboard-read','clipboard-write'])
  if(hash==='/#center'){
    let id
    do{id=randomUUID()}while(parseInt(createHash('sha256').update(id).digest('hex').slice(-2),16)%4)
    await page.addInitScript(id=>localStorage.setItem('circuit-session',id),id)
  }
  await page.goto(url+hash)
  await page.waitForSelector(hash==='/'?'.problem-row':'.monaco-editor')
  const click = name=>page.getByRole('button',{name,exact:true}).first().click()
  async function code(text){
    await page.locator('.editor .monaco-editor').first().click({position:{x:134,y:47}})
    await page.keyboard.press('ControlOrMeta+a')
    await page.evaluate(t=>navigator.clipboard.writeText(t),text)
    await page.keyboard.press('ControlOrMeta+v')
  }
  async function check(){
    const event=page.waitForResponse(r=>r.url().endsWith('/submissions'))
    await page.locator('.tools .primary').click()
    const grade=await (await event).json()
    await page.waitForSelector('.scroll .feedback')
    console.log(grade.milestone_id,grade.passed,grade.progress.earned_points)
    return grade
  }
  return {page,click,code,check}
}
try {
  {
    const {page,click,code,check}=await lab('/')
    const rows=page.locator('.problem-row')
    assert.equal(await rows.count(),10)
    for(const [level,total] of [['Easy',3],['Medium',3],['Hard',4]]){
      await page.selectOption('select[aria-label=Difficulty]',level)
      assert.equal(await rows.count(),total)
    }
    await page.selectOption('select[aria-label=Difficulty]','')
    await page.fill('input[type=search]','previous')
    assert.equal(await rows.count(),1)
    await click('Bookmark Previous Token')
    await page.reload()
    await click('Bookmarks')
    await page.waitForSelector('.problem-row')
    assert.equal(await rows.count(),1)
    await rows.locator('a').click()
    await page.waitForSelector('.monaco-editor')
    await click('Run all fresh')
    await page.waitForSelector('.scroll img')
    assert(!(await check()).passed)
    await code(`import torch
from transformer_lens import HookedTransformer, utils

def detect_previous_token_heads(model, dataset, threshold=0.9):
    texts = [text for text in dataset if len(text) > 1]
    if not texts:
        return []
    matches = torch.ones(model.cfg.n_layers, model.cfg.n_heads, dtype=torch.bool)
    def see_pattern(patterns, hook):
        for batch, text in enumerate(texts):
            # Only real tokens contribute to a head's worst score.
            n = len(text)
            stripe = patterns[batch, :, :n, :n].diagonal(-1, -2, -1)
            matches[hook.layer()] &= (stripe >= threshold).all(dim=-1)
    hooks = [(utils.get_act_name("pattern", l), see_pattern)
             for l in range(model.cfg.n_layers)]
    model.run_with_hooks(texts, fwd_hooks=hooks)
    return [tuple(pair) for pair in matches.nonzero().tolist()]

assert isinstance(model, HookedTransformer)
print("Layers", model.cfg.n_layers, "heads", model.cfg.n_heads)
print(detect_previous_token_heads(model, dataset))`)
    await click('Run')
    await page.waitForSelector('.scroll pre:has-text("Layers 2 heads 10"):has-text("[(0, 4), (0, 7)]")')
    const grade=await check()
    assert(grade.passed && grade.score===100,JSON.stringify(grade.feedback))
    await page.locator('.scroll a.primary').click()
    await page.waitForSelector('h1:has-text("Attention Detective")')
    await page.getByRole('link',{name:'All problems'}).click()
    await page.waitForSelector('.problem-row .Solved')
    await page.selectOption('select[aria-label=Status]','Solved')
    assert.equal(await rows.count(),1)
    await page.close()
  }
  {
    const {page,click,code,check}=await lab()
    await code('value = 41\n# %%\nprint(value + 1)')
    const menu=async name=>{await click('More editor actions');await page.getByRole('menuitem',{name}).click()}
    await click('Run all fresh')
    await page.waitForSelector('.scroll .cell pre:has-text("42")')
    await page.waitForSelector('.status:has-text("Variables kept from cells 1, 2")')
    await menu('Clear variables')
    await page.waitForSelector('.scroll .empty')
    await click('Run cell 2')
    await page.waitForSelector('.scroll .failure:has-text("line 3")')
    await click('Run cells 1 to 2')
    await page.waitForSelector('.scroll .cell pre:has-text("42")')
    assert.equal(await page.locator('.offer').count(),0)
    // Keyboard: focus returns after a run and a dialog, stays inside dialogs, and can leave the editor.
    const focused=()=>page.evaluate(()=>document.activeElement.ariaLabel||document.activeElement.innerText.trim())
    const focusReturns=name=>page.waitForFunction(n=>(document.activeElement.ariaLabel||document.activeElement.innerText.trim())===n,name,{timeout:30000})
    const earlier=await page.innerText('[role=status]')
    await page.getByRole('button',{name:'Run all fresh'}).focus()
    await page.keyboard.press('Enter')
    // The status still names the earlier run until this one ends.
    await page.waitForFunction(old=>{const now=document.querySelector('[role=status]').textContent;return now!==old&&/finished/.test(now)},earlier)
    await focusReturns('Run all fresh')
    await page.getByRole('button',{name:'Journal'}).focus()
    await page.keyboard.press('Enter')
    await page.waitForSelector('dialog[open]')
    for(let i=0;i<12;i++){
      await page.keyboard.press('Tab')
      assert(await page.evaluate(()=>document.activeElement===document.body||!!document.activeElement.closest('dialog')))
    }
    await page.keyboard.press('Escape')
    await focusReturns('Journal')
    await page.locator('.editor .monaco-editor').first().click({position:{x:134,y:47}})
    await page.keyboard.press('Tab')
    assert.match(await focused(),/^Python editor/)
    await page.keyboard.press('Escape')
    await page.keyboard.press('Tab')
    assert.equal(await focused(),'Height of the results')
    const height=()=>page.locator('.results').evaluate(e=>e.offsetHeight)
    const before=await height()
    await page.keyboard.press('ArrowUp')
    assert(await height()>before)
    await menu('Restore original starter')
    await click('Show hint 1 of 2')
    await page.reload()
    await page.waitForSelector('.hints p')
    await page.waitForSelector('.monaco-editor')
    await click('Run')
    await page.waitForSelector('.scroll > pre:has-text("DAE 6.81")')
    assert.match(await page.innerText('.scroll'),/DAE 6.81/)
    assert.equal((await check()).passed,false)
    await code('plt.plot([1, 2])\nsubmission = dict(mistake="HGGG", control="HGGA")')
    await page.waitForSelector('.results nav:has-text("Submitted before your last edit"), .scroll:has-text("needs work")')
    assert.equal((await check()).passed,true)
    await click('Output')
    await page.waitForSelector('img')
    await click('Insert starter at end')
    await page.waitForSelector('.view-lines:has-text("error_counts")')
    await click('Journal')
    await page.locator('.list button').nth(1).click()
    assert.equal(await page.locator('.comparison').count(),2)
    await click('Restore copy')
    await click('Undo restore')
    await click('Reveal solution')
    await click('Reveal and continue')
    await page.waitForSelector('.markdown')
    await page.reload()
    await click('Reference')
    await page.waitForSelector('.markdown')
    assert.match(await page.innerText('.markdown'),/routing/)
    assert.match(await page.innerText('.markdown'),/def local_change/)
    await page.keyboard.press('Escape')
    assert.match(await page.innerText('aside'),/assisted progress/)
    await page.close()
  }
  {
    const {page,click,code,check}=await lab()
    await code(source.replace('forecast=-14, rival_forecast=8','forecast=14, rival_forecast=-8'))
    for(let j=0;j<5;j++)assert((await check()).passed)
    const rejected=await check()
    assert(!rejected.passed && rejected.checks.measurement_verified && !rejected.explanation)
    assert(rejected.progress.revision_required)
    assert(await page.locator('.tools .primary').isDisabled())
    await click('Revise forecast')
    await click('Reopen step')
    await page.waitForSelector('.step-tag:has-text("Step 5")')
    await code(source)
    assert((await check()).passed)
    const result=await check()
    assert(result.passed && result.checks.cohort===2)
    await page.reload()
    await click('Reference')
    await page.waitForSelector('.markdown')
    assert.match(await page.innerText('aside'),/without the reference/i)
    await page.keyboard.press('Escape')
    await page.getByRole('link',{name:'Start the Center Problem'}).click()
    await page.waitForSelector('text=What counts as evidence')
    await page.close()
  }
  {
    // The open investigation. The design below is fair on every machine. Its predictions need not be right.
    const {page,click,code}=await lab('/#center')
    const points=async()=>Number((await page.innerText('.brief .step-tag span')).split('/')[0])
    const settled=()=>page.waitForFunction(()=>!document.querySelector('.tools .run[disabled]'),null,{timeout:120000})
    const open=readFileSync(new URL('../docs/research/center_solution.py',import.meta.url),'utf8')
    await click('Run')
    await page.waitForSelector('.scroll pre:has-text("First machine")')
    await click('Commit experiment')
    await page.waitForSelector('.scroll:has-text("Nothing was tested")')
    await click('Insert blank experiment')
    await page.waitForSelector('.view-lines:has-text("def trial")')
    for(const step of [1,2]){
      await code(open.replace('EXPERIMENT = 1\n','EXPERIMENT = '+step+'\n'))
      if(step===1){
        // A range that covers everything is returned untested.
        await code(open.replace('"predicts": [-3, 3]','"predicts": [-100, 100]').replace('[-40, -3.01]','[101, 102]'))
        await click('Commit experiment')
        await page.waitForSelector('.Commit')
        await click('Freeze and test')
        await page.waitForSelector('.scroll:has-text("hard to prove wrong"), .scroll:has-text("could produce")',{timeout:60000})
        await settled()
        await code(open)
      }
      await click('Commit experiment')
      await page.waitForSelector('.Commit')
      await click('Freeze and test')
      await page.waitForSelector('nav button:has-text("Record ('+step+')")',{timeout:90000})
      await page.waitForSelector('.rangeplot')
      await settled()
    }
    assert(await points()>=20)
    const tall=()=>page.locator('.results').evaluate(e=>e.clientHeight)
    const both=await tall()
    await click('Results')
    assert(await tall()>both)
    await click('Code')
    assert(await tall()<60)
    await click('Both')
    // Small screens show one part at a time and move to the part you need.
    await page.setViewportSize({width:390,height:844})
    const visible=async()=>[await page.locator('aside').isVisible(),await page.locator('.editor').isVisible(),await page.locator('.results').isVisible()]
    await page.locator('.screens button',{hasText:'Code'}).click()
    assert.deepEqual(await visible(),[false,true,false])
    await click('Run')
    assert.deepEqual(await visible(),[false,false,true])
    await settled()
    await page.locator('.screens button',{hasText:'Brief'}).click()
    assert.deepEqual(await visible(),[true,false,false])
    await page.setViewportSize({width:1440,height:900})
    await click('Test predict()')
    await page.waitForSelector('.scroll:has-text("fresh verdicts")',{timeout:60000})
    await settled()
    await code('def predict(text): return False')
    await click('Test predict()')
    await page.waitForSelector('.scroll:has-text("Latest attempt · 50%")')
    await settled()
    assert.match(await page.innerText('.scroll'),/Best [6-9]\d%/)
    const before=await points()
    await page.reload()
    await page.waitForSelector('.scroll:has-text("Latest attempt · 50%")')
    assert.equal(await points(),before)
    await click('Export')
    const file=page.waitForEvent('download')
    await click('Research report (.md)')
    assert.match((await file).suggestedFilename(),/machine-[a-d]-report/)
    await page.keyboard.press('Escape')
    await click('Open debrief')
    await page.locator('.modal .primary').click()
    await page.waitForSelector('.markdown:has-text("What we measured on your machine")')
    await click('Investigate another machine')
    await page.waitForSelector('.eyebrow:has-text("your 2nd")')
    assert.equal(await points(),0)
    await click('Journal')
    await page.waitForSelector('text=Run an experiment to save it here.')
    await page.keyboard.press('Escape')
    await click('Run')
    await page.waitForSelector('.scroll pre:has-text("First machine")')
    console.log('open investigation',before,'points before debrief')
  }
  assert.deepEqual(problems,[])
} catch(e) {
  for(const c of browser.contexts())for(const p of c.pages())await p.screenshot({path:process.env.SHOT||'journey-failure.png'})
  throw e
} finally {
  await browser.close()
}
