// Check the same calls against the packaged declarations and wasm-bindgen output.
'use strict';
const {execFileSync} = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const packages = process.argv.slice(2);
if (packages.length === 1 && packages[0] === '--handwritten-only') {
    packages.pop();
} else if (packages.length === 0) {
    throw Error('expected a generated package.js path or --handwritten-only');
}

function contract(moduleName) {
    return `
import {ProjectedQueryMixture, ProjectedQueryGradients, ProjectedQueryAttention, NativeCausalLm, CausalLmRouterLoss, ProjectedQueryContext} from ${JSON.stringify(moduleName)};
const shape = [1, 1, 1, 1, 2] as const;
const pair = Float32Array.of(1, 3);
declare const lm: NativeCausalLm;
const auto = lm.queryGeometry(0, pair, -1, 0.9, 0, 0.5);
const readQ = auto.forward(Uint32Array.of(1), 1, 1, true);
const lossQ = auto.lossGradients(Uint32Array.of(1,2), 1, 2, Int32Array.of(-100,2));
const nextQ = lossQ.sgd(0.5);
const ctxQ = nextQ.prefill(Uint32Array.of(1), 1024);
const tailQ = ctxQ.withSuffix(Uint32Array.of(2));
const valuesQ: Float32Array[] = [readQ.weights,readQ.logits,auto.parameters,lossQ.gradients,tailQ.lastWeights,tailQ.nextLogits()];
const countsQ: number[] = [lossQ.loss,lossQ.targetTokens,tailQ.tokenCount,tailQ.cacheValues];
// @ts-expect-error Update labels can include -100.
auto.lossGradients(Uint32Array.of(1,2), 1, 2, Uint32Array.of(1,2));
// @ts-expect-error Suffix coordinates cannot be supplied from outside.
ctxQ.withSuffix(Uint32Array.of(2),pair);
for (const handle of [tailQ,ctxQ,nextQ,lossQ,readQ,auto]) handle.free();
const router = ProjectedQueryMixture.from_metric_pair([1,1,1,1], Float32Array.of(0), Float32Array.of(0), -1, pair);
const logits: Float32Array = lm.routerLogits(0, router, Uint32Array.of(1), true);
const loss: CausalLmRouterLoss = lm.routerLossGradients(0, router, Uint32Array.of(1, 2), Int32Array.of(-100, 2));
const targets: number = loss.targetTokens;
const updated: Float32Array = loss.intoGradients().sgd_shared_logits(1);
const root: ProjectedQueryContext = lm.routerPrefill(0, router, Uint32Array.of(1), 1024);
const fork = root.withMetricSuffix(Uint32Array.of(2), Float32Array.of(0.25), pair);
const results: Float32Array[] = [fork.lastWeights, fork.nextLogits()];
const sizes: number[] = [root.tokenCount, fork.cacheValues];
// @ts-expect-error Inputs must be typed arrays.
root.withScoreSuffix(Uint32Array.of(2), [1,2,3,4], pair);
// @ts-expect-error Only a routed prefill yields this handle.
new ProjectedQueryContext();
fork.free();
root.free();
// @ts-expect-error Labels include the signed ignore sentinel.
lm.routerLossGradients(0, router, Uint32Array.of(1, 2), Uint32Array.of(1, 2));
// @ts-expect-error Only decoder training returns a loss handle.
new CausalLmRouterLoss();
router.free();
const tape = new ProjectedQueryMixture(shape, pair, pair);
const axes: Uint32Array = tape.shape;
const projectionShape: Uint32Array = tape.projection_shape;
const copy = new ProjectedQueryMixture(axes, pair, pair);
const backend: 'rust_f32_cpu' = copy.execution_backend;
const output: Float32Array = tape.output;
const weights: Float32Array = tape.weights;
const grad: ProjectedQueryGradients = copy.backward(Float32Array.of(1));
const components: Float32Array = grad.components;
const projection: Float32Array = grad.projection;
const shared: Float32Array = grad.sum_for_shared_logits();
const read: ProjectedQueryAttention = tape.causal_attention(pair, pair, pair, 2);
const readGrad: ProjectedQueryGradients = read.backward_router(read.output);
const table: Float32Array = readGrad.sgd_shared_logits(0.125);
tape.causal_attention(pair, pair, pair, 2, null, 1).free();
// @ts-expect-error Read seeds have the same Float32Array contract as Q/K/V.
read.backward_router([1, 1]);
// @ts-expect-error Learning rate must be a number.
readGrad.sgd_shared_logits(true);
// @ts-expect-error Only causal_attention creates a read tape.
new ProjectedQueryAttention();
readGrad.free();
read.free();
new ProjectedQueryMixture(axes, pair, pair, shared).free();
new ProjectedQueryMixture(axes, pair, pair, null).free();
// @ts-expect-error The shared table uses the same binary32 input contract.
new ProjectedQueryMixture(axes, pair, pair, new Float64Array(2));

// @ts-expect-error Ordinary shapes have exactly five axes.
new ProjectedQueryMixture([1, 1, 1, 2], pair, pair);
// @ts-expect-error Typed axes must be unsigned integers.
new ProjectedQueryMixture(pair, pair, pair);
// @ts-expect-error Scores are not ordinary arrays.
new ProjectedQueryMixture(shape, [1, 3], pair);
// @ts-expect-error Projected logits are not doubles.
new ProjectedQueryMixture(shape, pair, new Float64Array(2));
// @ts-expect-error Pullbacks also require binary32 input.
tape.backward([1]);
// @ts-expect-error Only backward() produces gradient handles.
new ProjectedQueryGradients();
// @ts-expect-error Snapshots do not have setters.
grad.projection = pair;
grad.free();
copy.free();
tape.free();
`;
}

const temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'query-mixture-types-'));
try {
    const checks = ['spiraltorch-wasm', ...packages.map(file => path.resolve(file))];
    const sources = checks.map((name, i) => {
        const source = path.join(temporary, 'check-' + i + '.ts');
        fs.writeFileSync(source, contract(name));
        return source;
    });
    execFileSync('tsc', ['--noEmit', '--strict', '--skipLibCheck', '--target', 'es2022',
        '--module', 'esnext', '--moduleResolution', 'bundler', '--lib', 'es2022,dom,esnext.disposable',
        ...sources, path.resolve(__dirname, '../types/spiraltorch-wasm.d.ts')], {stdio: 'inherit'});
    console.log('Projected query TypeScript contracts passed:', checks.join(', '));
} finally {
    fs.rmSync(temporary, {recursive: true, force: true});
}
