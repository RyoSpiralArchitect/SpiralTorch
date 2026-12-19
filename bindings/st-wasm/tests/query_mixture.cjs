// Run with a Node-target wasm-bindgen package built with the nn feature.
'use strict';
const assert = require('node:assert/strict');
const path = require('node:path');
const vm = require('node:vm');
const fixture = require('../../fixtures/projected_query_mixture.json');
if (!process.argv[2]) throw Error('usage: node query_mixture.cjs path/to/package.js');
const {ProjectedQueryMixture: Tape, ProjectedQueryGradients, ProjectedQueryAttention, ProjectedQueryContext, scoreTokenLogitsJsonF32, NativeCausalLm} =
    require(path.resolve(process.argv[2]));
const floats = xs => Float32Array.from(xs);

function queryGeometry() {
    const c = require('../../fixtures/query_geometry.json');
    const f = require('./native_causal_lm_cache_fixture.json');
    const windows = Uint32Array.from(c.windows), labels = Int32Array.from(c.labels);
    const ids = Uint32Array.from([...windows.slice(0,4), ...windows.slice(5,9)]);
    const params = floats(c.parameters);
    const owned = [];
    const keep = h => { owned.push(h); return h; };
    try {
        const model = keep(NativeCausalLm.fromGpt2(f.cases[0].config, Buffer.from(f.weights, 'base64')));
        const bind = decay => model.queryGeometry(c.layer, params, c.curvature, c.radius, c.raw_gain, decay);
        const gate = keep(bind(c.decay));
        const recent = keep(bind(0));
        const read = keep(gate.forward(ids,2,4,false));
        const z = read.logits, w = read.weights;
        const short = keep(recent.forward(ids,2,4,true)).weights;
        assert.equal(z.length, 88);
        assert.equal(w.length, 48);
        const last = [6,14,22];
        assert(last.some(i => Math.abs(w[i]-w[i+24]) > 1e-6));
        assert(last.every(i => short[i] === short[i+24]));
        const loss = keep(gate.lossGradients(windows,2,5,labels));
        assert.equal(loss.targetTokens,5);
        assert(loss.gradients.some((x,i) => i%2 && x !== 0));
        let expected = 0;
        [...labels.slice(1,5), ...labels.slice(6)].forEach((target,row) => {
            if (target === -100) return;
            const logits = z.slice(11*row,11*row+11);
            expected += Math.log([...logits].reduce((s,v) => s+Math.exp(v),0))-logits[target];
        });
        assert(Math.abs(loss.loss-expected/5)<5e-7);
        const updated = keep(loss.sgd(c.rate));
        assert.notDeepEqual(updated.parameters,params);
        equal(keep(loss.sgd(0)).parameters,params);
        equal(gate.parameters,params);
        const full = keep(updated.forward(ids.slice(0,4),1,4,true));
        const root = keep(updated.prefill(ids.slice(0,2),79));
        const child = keep(root.withSuffix(ids.slice(2,4)));
        const split = keep(keep(root.withSuffix(ids.slice(2,3))).withSuffix(ids.slice(3,4)));
        assert.deepEqual([root.tokenCount,root.cacheValues,child.cacheValues],[2,49,79]);
        for (const branch of [child,split]) {
            equal(branch.nextLogits(),full.logits);
            equal(branch.lastWeights,last.flatMap(i => [...full.weights.slice(i,i+2)]));
        }
        assert.throws(() => child.withSuffix(Uint32Array.of(5)));
        assert.throws(() => updated.prefill(ids.slice(0,2),48));
        assert.throws(() => gate.forward(ids,2.5,4,true));
        assert.throws(() => gate.forward(ids,2,4,1));
        assert.throws(() => bind(true));
        for (const d of [-1e-50, 1e-50, 1-1e-12]) assert.throws(() => keep(bind(d)));
        assert.throws(() => keep(model.queryGeometry(c.layer, params, c.curvature, 0.990000001, c.raw_gain, c.decay)));
        assert.throws(() => loss.sgd(1e-100));
        assert.throws(() => gate.lossGradients(windows,2,5,windows));
        assert.throws(() => gate.lossGradients(windows,2,5,new Int32Array(10).fill(-100)));
    } finally {
        for (const h of owned.reverse()) h.free();
    }
}

queryGeometry();

function cacheCheck(model, layer, context, args, table, next, baseline) {
    const [, x, gain, curvature, p] = args;
    const prompt = context.slice(0,2), ids = context.slice(2);
    let prefix, root, child, one, split, raw, full, plain, tail;
    try {
        prefix = Tape.from_metric_pair([1,3,2,1], x.slice(0,2), gain, curvature, p.slice(0,12), table);
        assert.throws(() => model.routerPrefill(layer, prefix, prompt, 41));
        assert.throws(() => model.routerPrefill(layer, prefix, context, 68));
        root = model.routerPrefill(layer, prefix, prompt, 68);
        assert(root instanceof ProjectedQueryContext);
        assert.deepEqual([root.tokenCount, root.cacheValues], [2,42]);
        assert.throws(() => root.withScoreSuffix(ids, new Float32Array(48), p.slice(12)));
        assert.throws(() => root.withMetricSuffix(ids, x.slice(2), p));
        assert.throws(() => root.withMetricSuffix(ids, [0,0], p.slice(12)));
        assert.throws(() => root.withMetricSuffix(ids, floats([0,1]), p.slice(12)));
        child = root.withMetricSuffix(ids, x.slice(2), p.slice(12));
        one = root.withMetricSuffix(ids.slice(0,1), x.slice(2,3), p.slice(12,18));
        split = one.withMetricSuffix(ids.slice(1), x.slice(3), p.slice(18));
        equal(root.nextLogits(), model.routerLogits(layer, prefix, prompt, true));
        const expected = model.routerLogits(layer, next, context, true);
        const weights = next.weights;
        for (const branch of [child, split]) {
            assert.deepEqual([branch.tokenCount, branch.cacheValues], [4,68]);
            assert.deepEqual([...branch.lastWeights], [6,7,14,15,22,23].map(i => weights[i]));
            equal(branch.nextLogits(), expected);
        }
        assert.throws(() => child.withMetricSuffix(Uint32Array.of(5), floats([0]), p.slice(0,6)));
        // Same asymmetric [H,Q,S,3] channels as test_nn_query_mixture.py.
        const scores = (start, end) => {
            const values = [];
            for (let h = 0; h < 3; h++) {
                for (let t = start; t < end; t++) {
                    for (let j = 0; j < end; j++) {
                        values.push((h+1)*x[j], -((x[t]-x[j])**2), x[t]*x[j]);
                    }
                }
            }
            return floats(values);
        };
        const proj = Float32Array.from({length: 36}, (_, i) => (i*5 % 13)/8);
        raw = new Tape([1,3,2,2,3], scores(0,2), proj.slice(0,18));
        full = new Tape([1,3,4,4,3], scores(0,4), proj);
        plain = model.routerPrefill(layer, raw, prompt, 57);
        tail = plain.withScoreSuffix(ids, scores(2,4), proj.slice(18));
        const reference = model.routerLogits(layer, full, context, true);
        assert(reference.some((x,i) => Math.abs(x-baseline[i]) > 2e-6));
        const w = full.weights;
        equal(tail.lastWeights, [0,1,2].flatMap(h => [...w.slice(12*h+9,12*h+12)]));
        equal(tail.nextLogits(), reference);
    } finally {
        for (const h of [tail, plain, raw, full, split, one, child, root, prefix]) h?.free();
    }
}

function decoderMetricPair() {
    const c = require('../../fixtures/lm_metric_pair.json');
    const f = require('./native_causal_lm_cache_fixture.json');
    const model = NativeCausalLm.fromGpt2(f.cases[0].config, Buffer.from(f.weights, 'base64'));
    const args = [c.shape, floats(c.coordinates), floats(c.raw_gain), c.curvature, floats(c.projection)];
    const windows = Uint32Array.from(c.windows);
    const context = windows.subarray(0, -1);
    const labels = Int32Array.from(c.labels);
    const original = () => model.nextLogits(JSON.stringify([...context]));
    let router, loss, grad, next, all, after;
    try {
        router = Tape.from_metric_pair(...args);
        assert.deepEqual([...router.shape], [1, 3, 4, 4, 2]);
        const baseline = original();
        const logits = model.routerLogits(c.layer, router, context, false);
        assert.equal(logits.length, 44);
        assert.notDeepEqual(logits.slice(-11), baseline);
        equal(model.routerLogits(c.layer, router, context, true), logits.slice(-11));
        loss = model.routerLossGradients(c.layer, router, windows, labels);
        assert.equal(loss.targetTokens, 2);
        let expected = 0;
        labels.slice(1).forEach((target, i) => {
            if (target === -100) return;
            const z = logits.slice(11*i, 11*i + 11);
            expected += Math.log([...z].reduce((s, v) => s + Math.exp(v), 0)) - z[target];
        });
        assert(Math.abs(loss.loss - expected/2) < 5e-7);
        const before = loss.loss;
        grad = loss.intoGradients();
        loss = undefined;
        const table = grad.sgd_shared_logits(c.rate);
        assert(table.some(x => x !== 0));
        next = Tape.from_metric_pair(...args, table);
        assert.notDeepEqual(model.routerLogits(c.layer, next, context, true), logits.slice(-11));
        after = model.routerLossGradients(c.layer, next, windows, labels);
        assert(after.loss < before);
        cacheCheck(model, c.layer, context, args, table, next, baseline);
        equal(original(), baseline);
        all = model.routerLossGradients(c.layer, router, windows);
        assert.equal(all.targetTokens, 4);
        assert.throws(() => model.routerLossGradients(c.layer, router, windows, windows));
        assert.throws(() => model.routerLossGradients(c.layer, router, windows, labels.subarray(1)));
        assert.throws(() => model.routerLogits(c.layer, router, labels, true));
        assert.throws(() => model.routerLogits(-1, router, context, true));
        assert.throws(() => model.routerLogits(2, router, context, true));
        assert.throws(() => Tape.from_metric_pair(c.shape, floats([0, 0, 0, 1]), ...args.slice(2)));
        assert.throws(() => Tape.from_metric_pair([1, 1, 512, 256], floats([]), floats([]), -1, floats([])), /budget/);
    } finally {
        for (const owned of [after, all, next, grad, loss, router, model]) owned?.free();
    }
}

decoderMetricPair();

function equal(array, expected) {
    assert(array instanceof Float32Array);
    assert.equal(array.length, expected.length);
    // An exact zero derivative can have either sign.
    expected.forEach((value, i) => assert(array[i] === value, 'wrong value at ' + i));
}

function foreignView(values) {
    const view = vm.runInNewContext(
        'Float32Array.of(NaN, ...values, NaN).subarray(1, values.length + 1)', {values},
    );
    assert(!(view instanceof Float32Array));
    // Only internal slots describe the subarray, not these own properties.
    Object.defineProperties(view, {
        length: {value: 0},
        byteOffset: {value: 0},
        buffer: {value: new ArrayBuffer(0)},
    });
    return view;
}

const x = floats(fixture.components);
const projection = floats(fixture.projection);
const tape = new Tape(fixture.shape, x, projection);
try {
    assert.equal(tape.execution_backend, 'rust_f32_cpu');
    assert.deepEqual([...tape.shape], fixture.shape);
    assert.deepEqual([...tape.projection_shape], [1, 3, 4]);
    equal(tape.weights, fixture.weights);
    equal(tape.output, fixture.output);
    assert(tape.shape instanceof Uint32Array);
    const copy = new Tape(tape.shape, foreignView(fixture.components), foreignView(fixture.projection));
    try {
        equal(copy.output, fixture.output);
        equal(copy.weights, fixture.weights);
        const pull = copy.backward(foreignView(fixture.seed));
        try {
            equal(pull.components, fixture.grad_components);
            equal(pull.projection, fixture.grad_projection);
        } finally {
            pull.free();
        }
    } finally {
        copy.free();
    }
    x[0] = projection[0] = 99;
    tape.weights[0] = 99;
    equal(tape.weights, fixture.weights);
    for (const seed of [[], [0], Array(12).fill(Infinity)]) {
        assert.throws(() => tape.backward(floats(seed)));
    }
    for (let i = 0; i < 2; i++) {
        const grad = tape.backward(floats(fixture.seed));
        try {
            assert(grad instanceof ProjectedQueryGradients);
            equal(grad.components, fixture.grad_components);
            equal(grad.projection, fixture.grad_projection);
        } finally {
            grad.free();
        }
    }
    const zero = tape.backward(new Float32Array(12));
    try {
        equal(zero.projection, Array(12).fill(0));
    } finally {
        zero.free();
    }
} finally {
    tape.free();
}
// Every group sees the same scores, but only batch 1, head 0, query 1
// has nonuniform weights and receives a seed. Its projection row differs.
function checkThreeWay(sample) {
    const [batch, heads, queries, keys, channels] = sample.shape;
    const rows = batch * heads * queries;
    const active = sample.logical_row;
    const projected = sample.projection_row;
    const logits = new Float32Array(rows * channels);
    logits.set(sample.logits, projected * channels);
    const seed = new Float32Array(rows * keys);
    seed.set(sample.seed, active * keys);
    const scores = floats(Array(rows).fill(sample.scores_per_row).flat());
    const check = (values, selected, expected, other) => {
        const width = expected.length;
        assert(values instanceof Float32Array);
        assert.equal(values.length, rows * width);
        values.forEach((value, i) => {
            const row = Math.floor(i / width);
            const target = (row === selected ? expected : other)[i % width];
            assert(Math.abs(value - target) <= (target === 0 ? 0 : 2e-6), 'wrong value at ' + i);
        });
    };
    const mix = new Tape(sample.shape, scores, logits);
    try {
        check(mix.weights, active, sample.weights, Array(channels).fill(1 / 3));
        check(mix.output, active, sample.output, [4 / 3, 0]);
        const grad = mix.backward(seed);
        try {
            check(grad.components, active, sample.grad_components, Array(keys * channels).fill(0));
            check(grad.projection, projected, sample.grad_projection, Array(channels).fill(0));
        } finally {
            grad.free();
        }
    } finally {
        mix.free();
    }
}
checkThreeWay(fixture.three_way);

function checkShared(sample) {
    const table = foreignView(sample.shared_logits);
    const mix = new Tape(sample.shape, floats(sample.components), floats(sample.projection), table);
    let grad;
    try {
        table[0] = 0;
        equal(mix.output, sample.output);
        grad = mix.backward(floats(sample.seed));
    } finally {
        mix.free();
    }
    try {
        equal(grad.projection, sample.grad_projection);
        grad.sum_for_shared_logits()[0] = 0;
        equal(grad.sum_for_shared_logits(), sample.grad_shared_logits);
    } finally {
        grad.free();
    }

    const args = [[1, 1, 2, 1, 2], floats([0, 4, 0, 4]), new Float32Array(4)];
    for (const offset of [undefined, null, floats([0, 0])]) {
        const tape = new Tape(...args, offset);
        try {
            for (const sign of [1, -1]) {
                const g = tape.backward(floats([1, sign]));
                try {
                    equal(g.sum_for_shared_logits(), sign === 1 ? [-2, 2] : [0, 0]);
                } finally {
                    g.free();
                }
            }
            const large = tape.backward(floats([3e38, 3e38]));
            try {
                assert.throws(() => large.sum_for_shared_logits());
                assert.throws(() => large.sgd_shared_logits(0));
                assert.equal(large.projection.length, 4);
            } finally {
                large.free();
            }
        } finally {
            tape.free();
        }
    }
    for (const bad of [[1, 2], new Float64Array(2), floats([1]), floats([1, 2, 3, 4]), floats([0, NaN])]) {
        assert.throws(() => new Tape(...args, bad));
    }
    assert.throws(() => new Tape(args[0], args[1], new Float32Array(4).fill(3e38), floats([3e38, 0])));
}
checkShared(fixture.shared);

function checkRectangular(sample) {
    const args = [sample.shape, floats(sample.components)];
    const mix = new Tape(...args, floats(sample.projection), floats(sample.shared_logits));
    let reference, grad, expected;
    try {
        reference = new Tape(...args, floats(sample.preadded));
        equal(mix.weights, reference.weights);
        equal(mix.output, reference.output);
        grad = mix.backward(floats(sample.seed));
        expected = reference.backward(floats(sample.seed));
        const local = expected.projection;
        equal(grad.projection, local);
        equal(grad.sum_for_shared_logits(), local.slice(0, 6).map((x, i) => x + local[i + 6]));
    } finally {
        expected?.free();
        grad?.free();
        reference?.free();
        mix.free();
    }
}
checkRectangular(fixture.rectangular);

function checkCausal(sample) {
    const q = floats(sample.query);
    const k = floats(sample.key);
    const v = floats(sample.value);
    const mix = new Tape(sample.shape, floats(sample.components), floats(sample.projection));
    let read;
    try {
        const first = mix.causal_attention(q, k, v, 1);
        try {
            assert.equal(first.output[0], 0);
        } finally {
            first.free();
        }
        const unlagged = mix.causal_attention(q, k, v, 1, 1);
        try {
            assert(unlagged.output[0] < 1);
        } finally {
            unlagged.free();
        }
        for (const args of [[0], [0.5], [1, 2], [1, 1, true], [1, -1], [2**20], [2**32 + 1]]) {
            assert.throws(() => mix.causal_attention(q, k, v, ...args));
        }
        assert.throws(() => mix.causal_attention(q, k, new Float64Array(3), 1));
        assert.throws(() => mix.causal_attention(q, k, v.subarray(1), 1));
        read = mix.causal_attention(foreignView(q), k, v, 1, 1, 1);
    } finally {
        mix.free();
    }
    let grad;
    try {
        assert(read instanceof ProjectedQueryAttention);
        v[1] = read.output[0] = 999;
        assert.equal(read.output[0], 2);
        assert(Math.abs(read.output[1] - 16 / 3) < 1e-6);
        for (const seed of [floats([1]), floats([1, NaN]), [1, 0]]) {
            assert.throws(() => read.backward_router(seed));
        }
        grad = read.backward_router(floats([read.output[0] - 1, 0]));
    } finally {
        read.free();
    }
    let table;
    try {
        equal(grad.components, sample.grad_components);
        equal(grad.projection, sample.grad_projection);
        equal(grad.sum_for_shared_logits(), [-2, 2]);
        for (const rate of [true, '1', -1, NaN, 1e-70, 3e38]) {
            assert.throws(() => grad.sgd_shared_logits(rate));
        }
        grad.sgd_shared_logits(0.125)[0] = 999;
        table = grad.sgd_shared_logits(0.125);
        equal(table, sample.next_table);
    } finally {
        grad.free();
    }
    const cached = new Tape([1, 1, 1, 3, 2], floats(sample.components.slice(0, 6)), floats([0, 0]), table);
    let next, nextGrad;
    try {
        next = cached.causal_attention(floats([1]), k, floats(sample.value), 1, 1, 1);
        assert(Math.abs(next.output[0] - 1) < 0.1);
        nextGrad = next.backward_router(floats([1]));
        equal(nextGrad.sgd_shared_logits(0), table);
    } finally {
        nextGrad?.free();
        next?.free();
        cached.free();
    }
}
checkCausal(fixture.causal_read);

for (const keys of [[40, 0], [1, 0, -3]]) {
    const count = keys.length;
    const scores = floats(Array(count).fill([2, -2]).flat());
    const shifted = new Tape([1, 1, 1, count, 2], scores, floats([0, 0]));
    let peakRead, peakGrad;
    try {
        const values = new Float32Array(count);
        values[0] = 1;
        peakRead = shifted.causal_attention(floats([1]), floats(keys), values, 1, count - 1);
        peakGrad = peakRead.backward_router(floats([1e18]));
        const components = peakGrad.components;
        assert(components[0] > 2);
        if (count === 2) assert.equal(components[0], -components[2]);
        equal(peakGrad.sgd_shared_logits(0.125), [0, 0]);
    } finally {
        peakGrad?.free();
        peakRead?.free();
        shifted.free();
    }
}

const shape = [1, 1, 1, 1, 2];
const pair = floats([1, 3]);
// A tail too small for f64 to retain at the midpoint still breaks the tie.
{
    const mix = new Tape([1, 1, 1, 5, 2], floats([4, 0, 4, 0, 4, 0, 4, 0, 4, 0]), floats([0, 0]));
    try {
        for (const tail of [-(2 ** -100), 0, 2 ** -100]) {
            const grad = mix.backward(floats([2 ** 100, 1, 2 ** -24, tail, -(2 ** 100)]));
            const expected = tail > 0 ? 1 + 2 ** -23 : 1;
            try { equal(grad.projection, [expected, -expected]); }
            finally { grad.free(); }
        }
    } finally { mix.free(); }
}
// Opt in only on hosts that can reserve a large virtual ArrayBuffer.
if (process.env.ST_TEST_WIDE_VIEW === '1') {
    const offset = 2 ** 32;
    const scores = new Float32Array(new ArrayBuffer(offset + 8), offset, 2);
    scores.set([0, 4]);
    const mix = new Tape(shape, scores, floats([0, 0]));
    try {
        equal(mix.output, [2]);
        const grad = mix.backward(scores.subarray(1));
        try { equal(grad.projection, [-4, 4]); }
        finally { grad.free(); }
    } finally { mix.free(); }
}
const foreignShape = vm.runInNewContext('Uint32Array.of(7, ...axes).subarray(1)', {axes: shape});
const other = new Tape(foreignShape, pair, pair);
try {
    assert.deepEqual([...other.shape], shape);
} finally {
    other.free();
}
assert.deepEqual(
    JSON.parse(scoreTokenLogitsJsonF32(foreignView([1, 3]), 1)),
    JSON.parse(scoreTokenLogitsJsonF32(pair, 1)),
);
const tooLong = Object.defineProperty(floats([1, 3, 5]), 'length', {value: 2});
assert.throws(() => new Tape(shape, tooLong, pair), /length/);
const wrongRank = Object.defineProperty(Uint32Array.of(...shape, 1), 'length', {value: 5});
assert.throws(() => new Tape(wrongRank, pair, pair));
const spoof = Object.defineProperty(Uint32Array.of(1, 2), Symbol.toStringTag, {value: 'Float32Array'});
assert.throws(() => new Tape(shape, spoof, pair), /Float32Array/);
assert.throws(() => scoreTokenLogitsJsonF32(spoof, 1), /Float32Array/);
assert.throws(() => new Tape([1, 1, 1, 524289, 2], pair, pair), /budget/);
for (const bad of [shape.slice(1), [true, 1, 1, 1, 2], [1, 1, 0, 1, 2], [1, 1, 1, 1, 1],
    [1, 1, 1.5, 1, 2], [1, 1, 1, 1, 2 ** 32 + 2], floats(shape)]) {
    assert.throws(() => new Tape(bad, pair, pair));
}
for (const bad of [[1, 3], floats([1]), floats([0, 1, 2]), floats([0, NaN])]) {
    assert.throws(() => new Tape(shape, bad, pair));
    assert.throws(() => new Tape(shape, pair, bad));
}
