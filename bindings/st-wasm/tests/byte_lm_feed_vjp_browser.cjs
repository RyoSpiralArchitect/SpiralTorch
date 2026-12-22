// Host-only qualification of a real wasm-bindgen --target web package.
const fs = require('node:fs');
const path = require('node:path');
const {createHash} = require('node:crypto');
const {execFileSync} = require('node:child_process');
const {chromium} = require('playwright');

const hash = bytes => createHash('sha256').update(bytes).digest('hex');

// Executed in a fresh browser page. Install the guard *before* importing the package.
async function checkPage({fixture, features}) {
  let requests = 0;
  const result = {passed: false, stage: 'guard', controls: []};
  try {
    Object.defineProperty(navigator, 'gpu', {value: Object.freeze({
      requestAdapter() { requests++; throw Error('adapter acquisition is forbidden in host preflight'); },
    })});
    const {assert, rejects} = await import('/tests/byte_lm_boundaries.mjs');
    const {feedVjpCpuChecks, publicFeedRequestId} = await import('/tests/byte_lm_feed_vjp.mjs');
    result.stage = 'public_fixture';
    const id = await publicFeedRequestId(fixture);
    assert(fixture.selection?.source === 'synthetic_contract', 'public resume control required');
    result.stage = 'wasm_init';
    const M = await import('/package/spiraltorch_wasm.js');
    await M.default();
    result.stage = 'checkpoint_controls';
    for (const [request, raw, cursor, total] of [
      [fixture.request_json, fixture.checkpoint_json, 0, 2],
      [fixture.selection.request_json, fixture.selection.checkpoint_jsons[1], 2, 4],
    ]) {
      const study = M.ByteCorpusStudy.fromJson(request);
      try {
        const cp = study.checkpointFromJson(raw);
        try {
          assert(cp.completedUpdates === cursor && study.totalUpdates === total &&
            study.requestSha256 === cp.requestSha256, 'checkpoint control disagrees with its study');
          if (cursor === 0) assert(study.requestSha256 === id, 'wrong primary request identity');
          result.controls.push({request_sha256: study.requestSha256, cursor: cp.completedUpdates,
            total_updates: study.totalUpdates});
        } finally { cp.free(); }
      } finally { study.free(); }
    }
    result.stage = 'package_exports';
    const gpu = features === 'webgpu';
    assert((typeof M.ByteCorpusStudy.prototype.advanceWebGpu === 'function') === gpu, 'wrong package feature');
    assert(typeof M.ByteCorpusStudy.prototype.selectFeedVjpDiagnostic === 'function',
      'package lacks ByteCorpusStudy.selectFeedVjpDiagnostic');
    assert(typeof M.ByteCorpusFeedVjpSelection === 'function', 'package lacks ByteCorpusFeedVjpSelection');

    result.stage = 'host_selection';
    result.check = await feedVjpCpuChecks(M, fixture, gpu);
    const study = M.ByteCorpusStudy.fromJson(fixture.request_json);
    let plan;
    try {
      await rejects(() => study.selectFeedVjpDiagnostic('plain', 1, 0, 203),
        'one byte short', /budget or shape/);
      plan = study.selectFeedVjpDiagnostic('plain', 1, 0, 204);
    } finally { study.free(); }
    try {
      assert(plan.caseName === 'plain' && plan.update === 1 && plan.block === 0 &&
        plan.startAfterUpdate === 0 && plan.maxBytes === 204, 'wrong exact-budget selection after study.free()');
      result.accepted_byte_budget = plan.maxBytes;
    } finally { plan.free(); }
    result.stage = 'complete';
    result.passed = true;
  } catch (error) { result.error = String(error); }
  result.adapter_requests = requests;
  if (requests) { result.passed = false; result.error = 'host preflight attempted adapter acquisition'; }
  return result;
}

// Serve only these local bytes through Playwright interception. No server or live network.
function filesFor(root) {
  const files = new Map();
  const add = (route, file) => files.set(route, fs.readFileSync(file));
  for (const file of ['spiraltorch_wasm.js', 'spiraltorch_wasm_bg.wasm']) {
    add('/package/' + file, path.join(root, file));
  }
  function addSnippets(dir, prefix) {
    for (const entry of fs.readdirSync(dir, {withFileTypes: true})) {
      const name = path.join(dir, entry.name), route = prefix + '/' + entry.name;
      if (entry.isDirectory()) addSnippets(name, route);
      else if (entry.isFile() && entry.name.endsWith('.js')) add(route, name);
    }
  }
  const snippetDir = path.join(root, 'snippets');
  if (fs.existsSync(snippetDir)) addSnippets(snippetDir, '/package/snippets');
  for (const file of ['byte_lm_boundaries.mjs', 'byte_lm_feed_vjp.mjs']) {
    add('/tests/' + file, path.join(__dirname, file));
  }
  files.set('/', Buffer.from('<!doctype html><meta charset="utf-8"><link rel="icon" href="data:,"><title>Byte study host preflight</title>'));
  return files;
}

async function main() {
  const [root, features] = process.argv.slice(2);
  if (process.argv.length !== 4 || !root || !['nn', 'webgpu'].includes(features)) {
    throw Error('usage: node byte_lm_feed_vjp_browser.cjs WEB_PACKAGE_DIR nn|webgpu');
  }
  const fixtureBytes = execFileSync(process.env.PYTHON || 'python3', ['-ISB', path.join(__dirname, 'byte_lm_fixture.py')]);
  const fixture = JSON.parse(fixtureBytes.toString('utf8'));
  const files = filesFor(root), served = new Map(), denied = [];
  const origin = 'https://spiraltorch.test';
  const browser = await chromium.launch({headless: true, executablePath: process.env.CHROME_BIN || undefined,
    args: ['--disable-gpu', '--disable-background-networking', '--disable-component-update',
      '--no-proxy-server', '--host-resolver-rules=MAP * ~NOTFOUND']});
  let timer;
  try {
    const context = await browser.newContext({offline: true, serviceWorkers: 'block'});
    await context.route('**/*', route => {
      const request = route.request(), url = new URL(request.url());
      if (request.method() !== 'GET' || url.origin !== origin || url.search || !files.has(url.pathname)) {
        denied.push(url.pathname);
        return route.abort('blockedbyclient');
      }
      const key = url.pathname, body = files.get(key);
      const contentType = key === '/' ? 'text/html' : key.endsWith('.wasm') ? 'application/wasm' : 'text/javascript';
      served.set(key, {bytes: body.length, sha256: hash(body)});
      return route.fulfill({body, contentType, headers: {'Content-Security-Policy':
        "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'; img-src data:; worker-src 'none'"}});
    });
    const page = await context.newPage();
    await page.goto(origin);
    const result = await Promise.race([page.evaluate(checkPage, {fixture, features}),
      new Promise((_, reject) => { timer = setTimeout(() => reject(Error('browser host preflight timed out')), 45_000); })]);
    if (denied.length) { result.passed = false; result.error = 'unexpected browser request'; }
    console.log(JSON.stringify({schema: 'spiraltorch.byte_feed_vjp.browser_host.v1',
      features, browser: browser.version(), fixture_sha256: hash(fixtureBytes),
      served: Object.fromEntries([...served].sort(([a], [b]) => a.localeCompare(b))),
      denied, ...result}, null, 2));
    if (!result.passed) process.exitCode = 1;
  } finally { clearTimeout(timer); await browser.close(); }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
