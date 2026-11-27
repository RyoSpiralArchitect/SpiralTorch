// Continue a Python client's geometry artifact on the same tiny decoder in WASM.
import {createHash} from 'node:crypto';
import {readFileSync, writeFileSync} from 'node:fs';
import {resolve, join} from 'node:path';
import {pathToFileURL} from 'node:url';

const [modulePath, dir] = process.argv.slice(2);
if (!modulePath || !dir) throw Error('expected built WASM JS path and Python exchange directory');
const url = pathToFileURL(resolve(modulePath)), M = await import(url);
await M.default({module_or_path: readFileSync(new URL(url.href.replace(/\.js$/, '_bg.wasm')))});
const raw = readFileSync(new URL('./native_causal_lm_cache_fixture.json', import.meta.url));
const req = JSON.parse(readFileSync(join(dir, 'request.json')));
if (createHash('sha256').update(raw).digest('hex') !== req.fixture) throw Error('wrong decoder fixture');
const f = JSON.parse(raw), cfg = f.cases.find(x => x.name === 'ordinary/plain').config;
const base = M.NativeCausalLm.fromGpt2(cfg, Buffer.from(f.weights, 'base64'));
const handles = [base], keep = value => (handles.push(value), value);
try {
  if (req.base !== base.baseModelIdentity) throw Error('wrong base identity');
  const artifact = keep(M.GeometryAdapterArtifact.fromJson(
    readFileSync(join(dir, 'python-geometry.json'), 'utf8'), req.pre, base.baseModelIdentity));
  const schemas = {uniform: 'spiraltorch.damped_prefix_transport.v1', keyed: 'spiraltorch.keyed_damped_prefix_transport.v1'};
  const placements = JSON.parse(artifact.toJson()).placements;
  if (placements.length !== 1 || placements[0].path !== 'transformer.h.1.mlp' ||
      placements[0].recipe.schema !== schemas[req.arm]) throw Error('wrong transport arm or placement');
  const model = keep(base.withGeometry(artifact));
  const prompt = [3, 1, 9, 5, 2, 10], ids = JSON.stringify([...prompt, 7]);
  const before = Array.from(model.nextLogits(ids));
  if (before.length !== req.before.length || !before.every((x,i) => Math.abs(x-req.before[i]) <= 3e-6)) {
    throw Error('input checkpoint differs on its reference prompt');
  }
  const grad = keep(model.geometryTokenMenuGradients(Uint32Array.of(6, 3, 4), Uint32Array.of(7, 8), 1, 1));
  const end = keep(model.stepLineGeometrySgd(grad, 1/256)), post = keep(end.geometryArtifact());
  const after = Array.from(end.nextLogits(ids));
  const ctx = keep(end.prefill(Uint32Array.from(prompt), req.arm === 'keyed' ? 118 : 92));
  const child = keep(ctx.withSuffix(Uint32Array.of(7)));
  const reply = {pre: artifact.artifactId, post: post.artifactId, before, after, cached: Array.from(child.nextLogits())};
  const options = {flag: 'wx', mode: 0o600};
  writeFileSync(join(dir, 'wasm-geometry.json'), post.toJson(), options);
  writeFileSync(join(dir, 'reply.json'), JSON.stringify(reply), options);
} finally {
  for (const h of handles.reverse()) h.free();
}
