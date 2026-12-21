const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {execFileSync} = require('node:child_process');
const supplied = process.argv[2] === '--handwritten-only' ? undefined : path.resolve(process.argv[2]);
function declarationPath(module) {
  if (module.endsWith('.d.ts')) return module;
  if (fs.existsSync(module) && fs.statSync(module).isDirectory()) return path.join(module, 'index.d.ts');
  return module.replace(/\.js$/, '') + '.d.ts';
}
const handwritten = path.resolve(__dirname, '../types/spiraltorch-wasm.d.ts');
const temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'byte-selection-types-'));
try {
  // wasm-bindgen emits a self-contained declaration. Resolve the requested
  // file first, then isolate it so a sibling .ts or directory cannot win.
  const generated = supplied && path.join(temporary, 'generated_module');
  if (generated) fs.copyFileSync(declarationPath(supplied), generated + '.d.ts');
  for (const [label, module, declarations] of [
    ...(generated ? [['generated', generated, []]] : []), ['handwritten', 'spiraltorch-wasm', [handwritten]],
  ]) {
    const gpu = label === 'handwritten' || /\badvanceWebGpu\(/.test(fs.readFileSync(declarationPath(module), 'utf8'));
    const source = path.join(temporary, label + '.ts');
    fs.writeFileSync(source, `
import {ByteCorpusStudy, ByteCorpusStudyCheckpoint, ByteCorpusCheckpointCandidates,
        ByteCorpusCheckpointSelection, ByteCorpusModelArtifact, ByteCorpusFeedVjpSelection} from ${JSON.stringify(module)};
declare const study: ByteCorpusStudy;
declare const checkpoint: ByteCorpusStudyCheckpoint;
const candidates: ByteCorpusCheckpointCandidates = study.checkpointCandidates();
candidates.appendJson(checkpoint.toJson());
const selected: ByteCorpusCheckpointSelection = candidates.selectCheckpoint('plain', 'fixed_window_frozen.v1');
const artifact: ByteCorpusModelArtifact = selected.artifact;
const report: string = selected.reportJson;
const length: number = candidates.length;
const capacity: number = candidates.capacity;
// @ts-expect-error Checkpoint handles are not opaque JSON.
candidates.appendJson(checkpoint);
// @ts-expect-error JS sequences cannot become checkpoint collections.
candidates.appendJson([]);
// @ts-expect-error Candidate collections must own a study.
new ByteCorpusCheckpointCandidates();
// @ts-expect-error Selection results are not caller-constructible.
new ByteCorpusCheckpointSelection();
const feed: ByteCorpusFeedVjpSelection = study.selectFeedVjpDiagnostic('plain', 2, 0, null, checkpoint.toJson());
const cursor: number = feed.startAfterUpdate;
// @ts-expect-error Checkpoint handles cannot be substituted for opaque JSON.
study.selectFeedVjpDiagnostic('plain', 2, 0, 1024, checkpoint);
// @ts-expect-error The layer is required.
study.selectFeedVjpDiagnostic('plain', 2);
// @ts-expect-error Selection must originate from an actual study.
new ByteCorpusFeedVjpSelection();
${gpu ? `async function inspect() {
  const observation: import(${JSON.stringify(module)}).ByteCorpusFeedVjpObservation = await feed.runWebGpu();
  const outcome: string = observation.runOutcomeJson;
  const report: string | undefined = observation.reportJson;
  // @ts-expect-error A failed study need not have a report.
  const required: string = observation.reportJson;
  const bits: Promise<string> = observation.readDiagnosticJson();
  observation.free();
}` : `// @ts-expect-error The nn-only generated package must not offer device execution.
feed.runWebGpu();`}
feed.free();
artifact.free(); selected.free(); candidates.free();
`);
    execFileSync('tsc', ['--noEmit', '--strict', '--skipLibCheck', '--target', 'es2022',
      '--module', 'esnext', '--moduleResolution', 'bundler',
      '--lib', 'es2022,dom,esnext.disposable', source, ...declarations], {stdio: 'inherit'});
    console.log('Byte checkpoint and feed VJP TypeScript contracts passed: ' + label);
  }
} finally {
  fs.rmSync(temporary, {recursive: true, force: true});
}
