import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { runInNewContext } from 'node:vm'

const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8')
const watchdog = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)]
  .map(match => match[1])
  .find(script => script.includes('root.children.length'))

function boot(mounted = false) {
  const root = { children: mounted ? [{}] : [] }
  const nodes = [root]
  let timer
  let observer
  let disconnected = false
  runInNewContext(watchdog, {
    setTimeout(callback) { timer = callback },
    document: {
      getElementById() { return root },
      createElement() {
        return {
          remove() { nodes.splice(nodes.indexOf(this), 1) },
        }
      },
      body: {
        appendChild(node) { nodes.push(node) },
        set innerHTML(value) {
          throw new Error('The watchdog must not replace the React mount point')
        },
      },
    },
    MutationObserver: class {
      constructor(callback) { observer = callback }
      observe(node) { assert.equal(node, root) }
      disconnect() { disconnected = true }
    },
  })
  return {
    root,
    nodes,
    expire() { timer() },
    mount() { root.children.push({}); observer() },
    disconnected() { return disconnected },
  }
}

test('slow startup keeps the React mount point and removes diagnostics after mounting', () => {
  const page = boot()
  page.expire()
  assert.equal(page.nodes[0], page.root)
  assert.equal(page.nodes.length, 2)
  assert.ok(page.nodes[1].innerHTML.includes('finish loading'))

  page.mount()
  assert.deepEqual(page.nodes, [page.root])
  assert.equal(page.disconnected(), true)
})

test('already mounted apps do not receive boot diagnostics', () => {
  const page = boot(true)
  page.expire()
  assert.deepEqual(page.nodes, [page.root])
})
