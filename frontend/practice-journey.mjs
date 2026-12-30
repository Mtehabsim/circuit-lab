// With Vite and an isolated API running, use TEST_API=http://127.0.0.1:8134 node practice-journey.mjs
import assert from 'node:assert/strict'
import { randomUUID } from 'node:crypto'
import { chromium } from 'playwright'

const original = `# Inside the Transformer
import torch

def read_head(model, text, layer, head):
    # Implement your function here.
    pass

# %% Public experiment
_, cache = model.run_with_cache('ABCDE')
print(list(cache))
print(cache['blocks.0.attn.pattern'].shape)
result = read_head(model, 'ABCDE', 0, 0)
if result is not None:
    print(result)
`
const previousStarter = `# Inspect an Attention Head
import torch

def read_head(model, text, layer, head):
    # Return attention, output
    pass

# %% Public experiment
# Run this example before and after editing read_head.
example = model.get_attention("ABC", 0, 0)
print("C to B", round(example[2, 1].item(), 4))
print("Expected shapes", (3, 3), (3, 40))
result = read_head(model, "ABC", 0, 0)
if result is None:
    print('Replace pass with your code and return the result.')
else:
    if isinstance(result, (tuple, list)) and len(result) == 2:
        attention, output = result
        print("Your shapes", attention.shape, output.shape)
        if output.shape == (3, 40):
            print("Output at C (first 4)", output[2, :4])
    else:
        print("Return both tables together as a tuple.")
`
const browser = await chromium.launch({channel:process.env.CHROME_CHANNEL || 'chrome'})
const errors = []
async function open(draft) {
  const page = await browser.newPage({viewport:{width:1440,height:900}})
  page.setDefaultTimeout(60000)
  page.on('pageerror', e=>errors.push(e.message))
  await page.context().grantPermissions(['clipboard-read','clipboard-write'])
  if (process.env.TEST_API) await page.route('**/api/**', route=>{
    const address = new URL(route.request().url())
    return route.continue({url:process.env.TEST_API+address.pathname+address.search})
  })
  const id = randomUUID()
  const key = 'practice:inside-transformer:'+id
  await page.addInitScript(({key,id,draft})=>{
    if (localStorage.getItem('circuit-session')) return
    localStorage.setItem('circuit-session',id)
    localStorage.setItem(key,draft)
  },{key,id,draft})
  const loaded = page.waitForResponse(r=>r.url().endsWith('/api/challenges/inside-transformer'))
  await page.goto((process.env.LAB_URL||'http://127.0.0.1:5173')+'/#problem/inside-transformer')
  await page.waitForSelector('.monaco-editor .view-line')
  const problem = await (await loaded).json()
  const click = name=>page.getByRole('button',{name,exact:true}).click()
  const saved = ()=>page.evaluate(key=>localStorage.getItem(key),key)
  async function submit(code) {
    await page.locator('.editor .monaco-editor').first().click({position:{x:134,y:47}})
    await page.keyboard.press('ControlOrMeta+a')
    await page.evaluate(t=>navigator.clipboard.writeText(t),code)
    await page.keyboard.press('ControlOrMeta+v')
    await page.waitForFunction(({key,code})=>localStorage.getItem(key)===code,{key,code})
    const event = page.waitForResponse(r=>r.url().endsWith('/submissions'))
    await click('Submit')
    const grade = await (await event).json()
    await page.waitForSelector('.scroll .feedback')
    return grade
  }
  return {page,click,problem,saved,submit}
}

try {
  {
    const {page,click,problem,saved,submit} = await open(original)
    assert.equal(await saved(),problem.starter_code)
    assert.notEqual(await saved(),original)
    assert.match(await page.innerText('.practice-title'),/TransformerLens/)
    assert.equal(await page.locator('.practice-tabs button').count(),4)
    assert.equal(await page.locator('.example').count(),2)
    await page.getByRole('button',{name:/Show hint 1/}).click()
    await page.reload()
    await page.waitForSelector('.hints p')
    await click('Run all fresh')
    await page.waitForSelector('.scroll .cell pre')
    assert.equal(await page.locator('.scroll .failure').count(),0)
    await click('Python API')
    for (const method of ['model.cfg','run_with_cache','run_with_hooks','fwd_hooks']) assert((await page.innerText('.brief')).includes(method))
    await click('Learn')
    assert.match(await page.innerText('.brief'),/run_with_cache/)
    const hook = page.locator('.concept').filter({hasText:'run_with_hooks'}).first()
    await hook.getByRole('button').click()
    await page.waitForSelector('.view-lines:has-text("run_with_hooks")')
    assert((await saved()).startsWith(problem.starter_code))
    await click('Run cell 3')
    await page.waitForSelector('.scroll pre:has-text("blocks.0.attn.hook_pattern"):has-text("1, 10, 3, 3")')
    const failed = await submit(`def read_head(model, text, layer, head):
    _, cache = model.run_with_cache(text)
    print(cache["pattern", layer][0, head])`)
    assert(!failed.passed && !failed.explanation)
    assert.match(await page.innerText('.scroll'),/returned None/)
    await click('Editorial')
    await page.waitForSelector('.brief button:has-text("Reveal editorial")')
    assert.equal(await page.locator('.markdown').count(),0)
    const cache = await submit(`def read_head(model, text, layer, head):
    _, c = model.run_with_cache(text)
    return c["pattern", layer][0, head], c["result", layer][0, :, head]`)
    assert(cache.passed && cache.progress.completed_independently)
    await click('Worked solutions')
    const article = await page.innerText('.markdown')
    for(const text of ['run_with_cache','run_with_hooks','Bonus']) assert(article.includes(text))
    const hooks = await submit(`from transformer_lens import utils

def read_head(model, text, layer, head):
    observed = {}
    def capture(x, hook):
        observed[hook.name] = x.clone()
    pattern = utils.get_act_name("pattern", layer)
    result = utils.get_act_name("result", layer)
    model.run_with_hooks(text, fwd_hooks=[(pattern, capture), (result, capture)])
    return observed[pattern][0, head], observed[result][0, :, head]`)
    assert(hooks.passed && hooks.progress.completed_independently)
    await page.close()
    console.log('Independent completion',cache.checks.passed,'cache checks and',hooks.checks.passed,'hook checks')
  }
  {
    const {page,saved,problem}=await open(previousStarter)
    assert.equal(await saved(),problem.starter_code)
    assert.notEqual(await saved(),previousStarter)
    assert.equal(await page.getByText('We kept your draft').count(),0)
    await page.close()
  }
  {
    const edit = previousStarter+'# Keep this note\n'
    const {page,click,saved,problem} = await open(edit)
    assert.equal(await saved(),edit)
    await click('Load new starter')
    await page.waitForSelector('.tools button:has-text("Undo restore")')
    assert.equal(await saved(),problem.starter_code)
    await click('Undo restore')
    await page.waitForSelector('.tools button:has-text("Undo restore")',{state:'hidden'})
    assert.equal(await saved(),edit)
    await click('Keep draft')
    await page.setViewportSize({width:390,height:844})
    // Restoring a starter takes us to the code pane. Return to the brief on mobile.
    await click('Brief')
    for (const name of ['Learn','Python API','Problem','Editorial']) {
      await click(name)
      assert.equal(await page.innerText('.practice-tabs [aria-pressed=true]'),name)
    }
    await click('Reveal editorial')
    await click('Reveal and continue')
    await page.waitForSelector('.markdown')
    await page.reload()
    await page.waitForSelector('.practice-title:has-text("Revealed")')
    await click('Editorial')
    await page.waitForSelector('.markdown')
    assert.equal(await saved(),edit)
    console.log('Edited draft preserved and early reveal persisted on mobile')
  }
  assert.deepEqual(errors,[])
} finally {
  await browser.close()
}
