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
import {ByteCouncil, ByteCorpusStudy, ByteCorpusStudyCheckpoint, ByteCorpusCheckpointCandidates,
        ByteCorpusCheckpointSelection, ByteCorpusModelArtifact, ByteCorpusFeedVjpSelection} from ${JSON.stringify(module)};
declare const study: ByteCorpusStudy;
const council = new ByteCouncil();
const saved: Uint8Array = council.toBytes();
const resumed: ByteCouncil = ByteCouncil.fromBytes(saved);
const ablation: ByteCouncil = ByteCouncil.fromConfigJson(council.configJson());
const scores = new Float32Array(256);
const windowBytes = new Uint8Array(2);
const vote: string = council.predictJson(windowBytes, scores);
const observationJson: string = resumed.observeJson(windowBytes, scores, 255);
const count: number = resumed.observations;
// @ts-expect-error Raw arrays are not a byte view.
ByteCouncil.fromBytes([0, 1]);
// @ts-expect-error Scores are f32, not bytes.
council.predictJson(windowBytes, windowBytes);
// @ts-expect-error Updating requires an explicit label.
council.observeJson(windowBytes, scores);
declare const checkpoint: ByteCorpusStudyCheckpoint;
const owner: string = study.caseCheckpointJson(checkpoint, 'plain');
const checkpointDiff: string = study.compareCheckpoints(checkpoint, checkpoint);
const resumeDiff: string = study.compareResumeCheckpoints(checkpoint, checkpoint, checkpoint);
// @ts-expect-error The restart boundary must also be a typed handle.
study.compareResumeCheckpoints(checkpoint.toJson(), checkpoint, checkpoint);
// @ts-expect-error Both terminal owners are required.
study.compareResumeCheckpoints(checkpoint, checkpoint);
// @ts-expect-error Comparison takes two typed study checkpoint handles.
study.compareCheckpoints(checkpoint, checkpoint.toJson());
const preflight: void = study.validateRetainedAdvance('plain', 2);
const captureBytes: number = study.forwardComparisonCaptureBytes('plain');
// @ts-expect-error preflight takes a case name, not an index
study.forwardComparisonCaptureBytes(0);
// @ts-expect-error A serialized model is not an all-case checkpoint handle.
study.caseCheckpointJson(owner, 'plain');
// @ts-expect-error Do not coerce string cursors.
study.validateRetainedAdvance('plain', '2');
const comparison: string = study.compareForwardParameters(checkpoint, '{}', 'pin', '{}', '{}');
const lossComparison: string = study.compareForwardLoss('{}', 'pin', '{}', '{}');
// @ts-expect-error The capture must be the original string, not a parsed object.
study.compareForwardLoss('{}', 'pin', '{}', {});
// @ts-expect-error Capture input must be the pinned original string.
study.compareForwardParameters(checkpoint, '{}', 'pin', '{}', {});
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
const split = study.selectGeometryVjpDiagnostic('geometry', 2, null, checkpoint.toJson());
const capture: number = split.captureBytes;
// @ts-expect-error Geometry has no feed-layer block selection.
split.block;
// @ts-expect-error The resume argument must be checkpoint JSON.
study.selectGeometryVjpDiagnostic('geometry', 2, 2172, checkpoint);
const feed: ByteCorpusFeedVjpSelection = study.selectFeedVjpDiagnostic('plain', 2, 0, null, checkpoint.toJson());
const cursor: number = feed.startAfterUpdate;
// @ts-expect-error Checkpoint handles cannot be substituted for opaque JSON.
study.selectFeedVjpDiagnostic('plain', 2, 0, 1024, checkpoint);
// @ts-expect-error The layer is required.
study.selectFeedVjpDiagnostic('plain', 2);
// @ts-expect-error Selection must originate from an actual study.
new ByteCorpusFeedVjpSelection();
${gpu ? `async function inspect() {
  const infer = await artifact.restoreWebGpu();
  const logits: Float32Array = await infer.nextByteLogits(windowBytes);
  const resultJson: string = await infer.generateWithCouncil(windowBytes, 2, council);
  // @ts-expect-error Only a restored handle can be attached.
  infer.generateWithCouncil(windowBytes, 2, saved);
  infer.free();
  const geometry: import(${JSON.stringify(module)}).ByteCorpusGeometryVjpObservation = await split.runWebGpu();
  const geometryOutcome: string = geometry.runOutcomeJson;
  const geometryReport: string | undefined = geometry.reportJson;
  const geometryBits: Promise<string> = geometry.readDiagnosticJson();
  geometry.free();
  const observation: import(${JSON.stringify(module)}).ByteCorpusFeedVjpObservation = await feed.runWebGpu();
  const outcome: string = observation.runOutcomeJson;
  const report: string | undefined = observation.reportJson;
  // @ts-expect-error A failed study need not have a report.
  const required: string = observation.reportJson;
  const bits: Promise<string> = observation.readDiagnosticJson();
  observation.free();
  const retained: import(${JSON.stringify(module)}).ByteCorpusBoundaryObservation =
    await study.advanceWebGpuWithRetainedBoundary('plain', 2);
  const original: string = retained.runOutcomeJson;
  const terminal: ByteCorpusStudyCheckpoint | undefined = retained.checkpoint;
  const fullReport: string | undefined = retained.reportJson;
  // @ts-expect-error A failed advance has no all-case terminal checkpoint.
  const mustComplete: ByteCorpusStudyCheckpoint = retained.checkpoint;
  // @ts-expect-error A retained handle does not imply a completed study.
  const mustHaveReport: string = retained.reportJson;
  const earlier: Promise<string> = retained.readBoundaryJson();
  terminal?.free();
  retained.free();
}` : `// @ts-expect-error The nn-only generated package must not offer device execution.
feed.runWebGpu();
// @ts-expect-error Geometry execution requires WebGPU too.
split.runWebGpu();
// @ts-expect-error Retained advance execution requires WebGPU.
study.advanceWebGpuWithRetainedBoundary('plain', 2);`}
feed.free();
split.free();
artifact.free(); selected.free(); candidates.free();
`);
    execFileSync('tsc', ['--noEmit', '--strict', '--skipLibCheck', '--target', 'es2022',
      '--module', 'esnext', '--moduleResolution', 'bundler',
      '--lib', 'es2022,dom,esnext.disposable', source, ...declarations], {stdio: 'inherit'});
    console.log('Byte checkpoint, retained advance, feed and geometry VJP TypeScript contracts passed: ' + label);
  }
} finally {
  fs.rmSync(temporary, {recursive: true, force: true});
}
