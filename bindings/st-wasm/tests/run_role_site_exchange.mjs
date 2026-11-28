// Targeted gate: unlike the general smoke suite, this always requires a Python receipt.
import {closeSync, openSync, readFileSync, writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {checkRoleSites, requireRoleSiteApi} from './native_role_sites.mjs';
import {compareNormalizedContrasts, unpackContrastReference, validateRoleSiteReceipt} from './role_site_exchange.mjs';

const args = process.argv.slice(2);
const withContrast = args[0] === '--with-contrast';
if (withContrast) args.shift();
if (args.length !== 3)
  throw Error('Usage: node run_role_site_exchange.mjs [--with-contrast] GLUE.js PYTHON.json NEW-RESULT.json');
const [js, input, output] = args;
const read = p => JSON.parse(readFileSync(p, 'utf8'));
const spec = read(new URL('./native_role_site_case.json', import.meta.url));
const reference = readFileSync(input);
const source = JSON.parse(reference.toString('utf8'));
const witness = withContrast ? read(new URL('./native_normalized_role_witness.json', import.meta.url)) : undefined;
const python = withContrast ? unpackContrastReference(source, spec, witness) : source;
if (!withContrast) validateRoleSiteReceipt(python, spec, 'python');
const fd = openSync(output, 'wx');
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const provenance = {reference_sha256: hash(reference)};
try {
  const glue = pathToFileURL(resolve(js));
  const M = await import(glue);
  requireRoleSiteApi(M, withContrast);
  const moduleBytes = readFileSync(new URL(glue.href.replace(/\.js$/, '_bg.wasm')));
  provenance.wasm_sha256 = hash(moduleBytes);
  await M.default({module_or_path: moduleBytes});
  const fixture = read(new URL('./native_causal_lm_cache_fixture.json', import.meta.url));
  const result = checkRoleSites(M, fixture, spec, python, witness);
  if (withContrast)
    result.contrast_comparison = compareNormalizedContrasts(source.normalized_contrast, result.normalized_contrast);
  writeFileSync(fd, JSON.stringify({status: 'matched', provenance, ...result}) + '\n');
  console.log('Matched ' + result.comparison.numbers_compared + ' computed values.' +
    (withContrast ? ' Matched ' + result.contrast_comparison.numbers_compared + ' analytic values exactly.' : ''));
} catch (e) {
  writeFileSync(fd, JSON.stringify({status: 'failed', provenance, error: String(e)}) + '\n');
  throw e;
} finally {
  closeSync(fd);
}
