// WASM half of byte_lm_checkpoint_bridge.py. Return Rust's original JSON strings.
import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';

const path = process.argv[2];
const imported = await import(pathToFileURL(path));
const web = typeof imported.default === 'function';
const M = web ? imported : (imported.default ?? imported);
if (web) await M.default({module_or_path: readFileSync(path.replace(/\.js$/, '_bg.wasm'))});

const input = JSON.parse(readFileSync(0, 'utf8'));
const handles = [];
const own = handle => (handles.push(handle), handle);
try {
  const study = own(M.ByteCorpusStudy.fromJson(input.request));
  const candidates = own(study.checkpointCandidates());
  for (const raw of input.checkpoints) candidates.appendJson(raw);
  const choices = {};
  for (const name of input.names) {
    const choice = own(candidates.selectCheckpoint(name, input.policy));
    const artifact = own(choice.artifact);
    choices[name] = [choice.reportJson, artifact.toJson()];
  }
  const states = {...input.states, full: input.checkpoints.at(-1)};
  const byName = new Map(Object.entries(states).map(([name, raw]) =>
    [name, own(study.checkpointFromJson(raw))]));
  const comparisons = input.triples.map(([saved, full, resumed]) =>
    study.compareResumeCheckpoints(byName.get(saved), byName.get(full), byName.get(resumed)));
  process.stdout.write(JSON.stringify({choices, comparisons}));
} finally {
  for (const handle of handles.reverse()) handle.free();
}
