// Targeted gate: unlike the general smoke suite, this always requires a Python receipt.
import {closeSync, openSync, readFileSync, writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {checkRoleSites, requireRoleSiteApi} from './native_role_sites.mjs';
import {validateRoleSiteReceipt} from './role_site_exchange.mjs';

if (process.argv.length !== 5)
  throw Error('Usage: node run_role_site_exchange.mjs GLUE.js PYTHON.json NEW-RESULT.json');
const [js, input, output] = process.argv.slice(2);
const read = p => JSON.parse(readFileSync(p, 'utf8'));
const spec = read(new URL('./native_role_site_case.json', import.meta.url));
const reference = readFileSync(input);
const python = JSON.parse(reference.toString('utf8'));
validateRoleSiteReceipt(python, spec, 'python');
const fd = openSync(output, 'wx');
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const provenance = {reference_sha256: hash(reference)};
try {
  const glue = pathToFileURL(resolve(js));
  const M = await import(glue);
  requireRoleSiteApi(M);
  const moduleBytes = readFileSync(new URL(glue.href.replace(/\.js$/, '_bg.wasm')));
  provenance.wasm_sha256 = hash(moduleBytes);
  await M.default({module_or_path: moduleBytes});
  const fixture = read(new URL('./native_causal_lm_cache_fixture.json', import.meta.url));
  const result = checkRoleSites(M, fixture, spec, python);
  writeFileSync(fd, JSON.stringify({status: 'matched', provenance, ...result}) + '\n');
  console.log('Matched ' + result.comparison.numbers_compared + ' computed values.');
} catch (e) {
  writeFileSync(fd, JSON.stringify({status: 'failed', provenance, error: String(e)}) + '\n');
  throw e;
} finally {
  closeSync(fd);
}
