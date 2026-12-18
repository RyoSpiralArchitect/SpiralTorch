// Node, using the public web-target glue; no GPU adapter or device required.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';

const glue = pathToFileURL(process.argv[2]);
const M = await import(glue);
const wasm = M.initSync({
    module: readFileSync(new URL(glue.href.replace(/\.js$/, '_bg.wasm'))),
});

// Reading a large host array can detach both later views into module memory.
// The nonzero projection and table cancel; neither is optional in this test.
const keys = 1 << 19;
const scores = new Float32Array(keys * 2);
scores[1] = 4;
const ptr = wasm.__wbindgen_malloc(16, 4);
let mix;
try {
    const view = new Float32Array(wasm.memory.buffer, ptr, 4);
    view.set([2, -2, -2, 2]);
    mix = new M.ProjectedQueryMixture(
        [1, 1, 1, keys, 2], scores, view.subarray(0, 2), view.subarray(2),
    );
    assert.equal(view.byteLength, 0, 'expected memory growth in a fresh instance');
    assert.equal(mix.output[0], 2);
    const seedPtr = wasm.__wbindgen_malloc(keys * 4, 4);
    try {
        const seed = new Float32Array(wasm.memory.buffer, seedPtr, keys);
        seed.fill(0);
        seed[0] = 1;
        const grad = mix.backward(seed);
        try {
            assert.deepEqual([...grad.projection], [-1, 1]);
        } finally {
            grad.free();
        }
    } finally {
        wasm.__wbindgen_free(seedPtr, keys * 4, 4);
    }
} finally {
    mix?.free();
    wasm.__wbindgen_free(ptr, 16, 4);
}

// Use nonzero offsets in the module's own buffer for both simultaneous
// views. Neither the bound map nor its loss may retain caller storage.
const fixture = name => JSON.parse(readFileSync(new URL(name, import.meta.url), 'utf8'));
const c = fixture('../../fixtures/lm_metric_encoder.json');
const f = fixture('./native_causal_lm_cache_fixture.json');
const model = M.NativeCausalLm.fromGpt2(f.cases[0].config, Buffer.from(f.weights, 'base64'));
const offset = wasm.__wbindgen_malloc(48, 4);
let encoder, loss;
try {
    const inputs = new Float32Array(wasm.memory.buffer, offset + 4, 11);
    inputs.set([...c.parameters, ...c.raw_gain]);
    encoder = model.metricEncoder(c.layer, c.dimension, inputs.subarray(0,8), inputs.subarray(8), c.curvature, c.radius);
    const mask = new Uint32Array(wasm.memory.buffer, offset + 8, 2);
    mask.set([3, 0]);
    const masked = encoder.withMaskedChartTokens(mask);
    try {
        new Uint32Array(wasm.memory.buffer, offset + 8, 2).fill(9);
        assert.deepEqual([...masked.maskedChartTokens], [0, 3]);
    } finally {
        masked.free();
    }
    const windows = new Uint32Array(wasm.memory.buffer, offset + 4, 5);
    const labels = new Int32Array(wasm.memory.buffer, offset + 24, 5);
    windows.set(c.windows);
    labels.set(c.labels);
    loss = encoder.lossGradients(windows, 1, 5, labels);
    const before = loss.gradients;
    new Uint8Array(wasm.memory.buffer, offset, 48).fill(0);
    assert.deepEqual([...encoder.parameters], c.parameters);
    assert.deepEqual([...encoder.rawGain], c.raw_gain);
    assert.equal(loss.targetTokens, 2);
    assert(before.some(x => x !== 0));
    assert.deepEqual(loss.gradients, before);
    const q = fixture('../../fixtures/query_geometry.json');
    const owned = [];
    const keep = obj => { owned.push(obj); return obj; };
    try {
        const gate = keep(model.queryGeometry(0, Float32Array.from(q.parameters),
            q.curvature, q.radius, q.raw_gain, q.decay));
        const left = keep(encoder.withQueryPolicy(gate));
        const pair = keep(left.product(keep(encoder.withChartSource('token'))));
        const ref = keep(pair.fitMetricPolicy(Uint32Array.from(c.windows), 1, 5, 1, 2, 0, 1,
            Int32Array.from(c.labels)));
        const x = new Uint32Array(wasm.memory.buffer, offset + 4, 5);
        const y = new Int32Array(wasm.memory.buffer, offset + 24, 5);
        x.set(c.windows);
        y.set(c.labels);
        const fit = keep(pair.fitMetricPolicy(x, 1, 5, 1, 2, 0, 1, y));
        new Uint8Array(wasm.memory.buffer, offset, 48).fill(0);
        assert.deepEqual(fit.trace, ref.trace);
        assert.deepEqual(keep(fit.left).policyParameters, keep(ref.left).policyParameters);
        const race = keep(pair.raceMetricPolicy(Uint32Array.from(c.windows), 1, 5, 1, 3, 0, 1,
            Int32Array.from(c.labels)));
        const xs = new Uint32Array(wasm.memory.buffer, offset + 4, 5);
        const ys = new Int32Array(wasm.memory.buffer, offset + 24, 5);
        xs.set(c.windows);
        ys.set(c.labels);
        const sharedRace = keep(pair.raceMetricPolicy(xs, 1, 5, 1, 3, 0, 1, ys));
        new Uint8Array(wasm.memory.buffer, offset, 48).fill(0);
        assert.deepEqual(sharedRace.trace, race.trace);
        assert.deepEqual(sharedRace.updates, race.updates);
        assert.deepEqual(keep(sharedRace.left).policyParameters, keep(race.left).policyParameters);
        const budget = keep(pair.budgetMetricPolicy(Uint32Array.from(c.windows), 1, 5, 1, 16, 0, 1,
            Int32Array.from(c.labels)));
        const xb = new Uint32Array(wasm.memory.buffer, offset + 4, 5);
        const yb = new Int32Array(wasm.memory.buffer, offset + 24, 5);
        xb.set(c.windows);
        yb.set(c.labels);
        const shared = keep(pair.budgetMetricPolicy(xb, 1, 5, 1, 16, 0, 1, yb));
        new Uint8Array(wasm.memory.buffer, offset, 48).fill(0);
        assert.deepEqual(shared.continuation, budget.continuation);
        assert.deepEqual(keep(shared.search).trace, keep(budget.search).trace);
        assert.deepEqual(keep(shared.left).policyParameters, keep(budget.left).policyParameters);
        const tracker = keep(pair.trackMetricPolicy(1, 0.5));
        const control = keep(tracker.step(Uint32Array.from(c.windows), 1, 5, 0, 1, Int32Array.from(c.labels)));
        const xt = new Uint32Array(wasm.memory.buffer, offset + 4, 5);
        const yt = new Int32Array(wasm.memory.buffer, offset + 24, 5);
        xt.set(c.windows);
        yt.set(c.labels);
        const tracked = keep(tracker.step(xt, 1, 5, 0, 1, yt));
        new Uint8Array(wasm.memory.buffer, offset, 48).fill(0);
        assert.deepEqual(tracked.losses, control.losses);
        assert.deepEqual(tracked.credit, control.credit);
        assert.deepEqual(keep(tracked.left).policyParameters, keep(control.left).policyParameters);
        const bank = keep(pair.policyBank(1, 1, true));
        const ordinary = keep(bank.step(Uint32Array.from(c.windows), 1, 5, 0, 1));
        const xk = new Uint32Array(wasm.memory.buffer, offset + 4, 5);
        xk.set(c.windows);
        const learned = keep(bank.step(xk, 1, 5, 0, 1));
        const fitReference = keep(ordinary.refineChart(Uint32Array.from(c.windows), 1, 5, 0.125));
        const fitIds = new Uint32Array(wasm.memory.buffer, offset + 4, 5);
        fitIds.set(c.windows);
        const fitBranch = keep(learned.refineChart(fitIds, 1, 5, 0.125));
        new Uint32Array(wasm.memory.buffer, offset + 4, 5).fill(0);
        assert.equal(fitBranch.before, fitReference.before);
        assert.equal(fitBranch.proposal, fitReference.proposal);
        assert.equal(fitBranch.gradientNorm, fitReference.gradientNorm);
        const fitPrompt = Uint32Array.from(c.windows.slice(0,4));
        const fitChart = result => keep(result.bank).recall(fitPrompt).map(keep)[1].parameters;
        assert.deepEqual(fitChart(fitBranch), fitChart(fitReference));
        const referenceGuard = keep(ordinary.refineChartProtected(
            Uint32Array.from(c.windows), 1, 5, fitPrompt.slice(0, 2), 1, 2, 0.125));
        const memoryIds = new Uint32Array(wasm.memory.buffer, offset + 4, 5);
        memoryIds.set(c.windows);
        const memoryGuard = keep(learned.refineChartProtected(
            memoryIds, 1, 5, memoryIds.subarray(0, 2), 1, 2, 0.125));
        new Uint8Array(wasm.memory.buffer, offset, 48).fill(0);
        for (const field of ['protectedRank', 'anchorDrift', 'gradientNorm', 'applied', 'proposal']) {
            assert.equal(memoryGuard[field], referenceGuard[field]);
        }
        assert.deepEqual(fitChart(memoryGuard), fitChart(referenceGuard));
        const rankReference = keep(ordinary.refineChartRanked(
            Uint32Array.from(c.windows), 1, 5, fitPrompt, 1, 4, 0.125, 0.5, fitPrompt.slice(0, 2), 1, 2, 0.04, 0.5, 'per_prompt'));
        const rankIds = new Uint32Array(wasm.memory.buffer, offset + 4, 5);
        rankIds.set(c.windows);
        const rankMemory = keep(learned.refineChartRanked(
            rankIds, 1, 5, rankIds.subarray(0, 4), 1, 4, 0.125, 0.5, rankIds.subarray(0, 2), 1, 2, 0.04, 0.5, 'per_prompt'));
        new Uint8Array(wasm.memory.buffer, offset, 48).fill(0);
        assert.ok(rankMemory.referenceRank > 0);
        assert.ok(rankMemory.marginGradientNorm >= 0);
        assert.ok(Number.isInteger(rankMemory.marginConflicts));
        for (const field of ['trials', 'radiiTried', 'appliedMarginScope', 'rankRejections', 'retainedMargin', 'appliedRadius',
            'marginGradientNorm', 'marginCosine', 'marginConflicts',
            'referenceRank', 'visibleFraction', 'unseenNorm', 'visibilityRejections',
            'gradientNorm', 'protectedRank', 'anchorDrift', 'applied', 'proposal']) {
            assert.equal(rankMemory[field], rankReference[field]);
        }
        assert.deepEqual(fitChart(rankMemory), fitChart(rankReference));
        // The anchors alias the reference prompt. Overwrite both before the
        // training batch and release the parent before reading the child.
        const sharedRefs = new Uint32Array(wasm.memory.buffer, offset + 4, 4);
        sharedRefs.set(fitPrompt);
        const root = learned.rankedChartSession(sharedRefs, 1, 4, 0.125, 0.5,
            sharedRefs.subarray(0, 2), 1, 2, 0.04, 0.5, 'per_prompt');
        new Uint8Array(wasm.memory.buffer, offset, 48).fill(0);
        const training = new Uint32Array(wasm.memory.buffer, offset + 24, 5);
        training.set(c.windows);
        const advanced = keep(root.advance(training, 1, 5));
        root.free();
        new Uint8Array(wasm.memory.buffer, offset, 48).fill(0);
        const last = keep(advanced.last);
        assert.deepEqual(fitChart(last), fitChart(rankReference));
        for (const key of ['proposal', 'protectedRank', 'anchorDrift', 'gradientNorm',
            'retainedMargin', 'applied', 'trials', 'unseenNorm', 'committedMargin']) {
            assert.equal(last[key], rankReference[key]);
        }
        const paired = (ids, refs) => keep(learned.refineChartRanked(
            ids, 1, 5, refs, 2, 4, 0.125, 0.5, ids.subarray(0, 2), 1, 2, 0.04, 0.5, 'paired', 2));
        const baseline = paired(Uint32Array.from(c.windows), Uint32Array.from([...fitPrompt, ...fitPrompt]));
        const pairedIds = new Uint32Array(wasm.memory.buffer, offset + 4, 9);
        pairedIds.set([...fitPrompt, ...c.windows]);
        const aliased = paired(pairedIds.subarray(4), pairedIds.subarray(0, 8));
        new Uint8Array(wasm.memory.buffer, offset, 48).fill(0);
        for (const field of ['trials', 'radiiTried', 'appliedMarginScope', 'proposal', 'retainedMargin',
            'appliedSteps', 'initialLoss', 'finalLoss', 'committedMargin']) {
            assert.equal(aliased[field], baseline[field]);
        }
        assert.deepEqual(fitChart(aliased), fitChart(baseline));
        const prompt = new Uint32Array(wasm.memory.buffer, offset + 4, 4);
        prompt.set(fitPrompt);
        const recalled = learned.recall(prompt).map(keep);
        const view = new Uint32Array(wasm.memory.buffer, offset + 4, 4);
        view.set(fitPrompt);
        const cache = keep(learned.prefill(view, 512));
        new Uint8Array(wasm.memory.buffer, offset, 48).fill(0);
        assert.deepEqual(cache.nextLogits(), keep(ordinary.prefill(Uint32Array.from(fitPrompt), 512)).nextLogits());
        const searchIds = new Uint32Array(wasm.memory.buffer, offset + 4, 4);
        searchIds.set(c.windows.slice(0, 4));
        searchIds[3] = searchIds[3] ? 0 : 1;
        const searched = keep(learned.recallNearby(searchIds, recalled[1], 1000, 0));
        const key = c.windows[3];
        const alias = key ? 0 : 1;
        const reference = keep(ordinary.alignChart(recalled[1], Uint32Array.of(alias), Uint32Array.of(key), 0.1));
        const aIds = new Uint32Array(wasm.memory.buffer, offset + 4, 1);
        const bIds = new Uint32Array(wasm.memory.buffer, offset + 12, 1);
        aIds[0] = alias;
        bIds[0] = key;
        const aligned = keep(learned.alignChart(recalled[1], aIds, bIds, 0.1));
        new Uint8Array(wasm.memory.buffer, offset, 48).fill(0);
        assert.deepEqual(keep(aligned.chart).parameters, keep(reference.chart).parameters);
        assert.equal(aligned.beforeSquared, reference.beforeSquared);
        assert.equal(aligned.proposalSquared, reference.proposalSquared);
        const second = [0, 1, 2].find(x => x !== key && x !== alias);
        const refViews = keep(ordinary.alignViews(recalled[1], Uint32Array.of(alias), Uint32Array.of(second), 0.1));
        const firstView = new Uint32Array(wasm.memory.buffer, offset + 4, 1);
        const secondView = new Uint32Array(wasm.memory.buffer, offset + 12, 1);
        firstView[0] = alias;
        secondView[0] = second;
        const views = keep(learned.alignViews(recalled[1], firstView, secondView, 0.1));
        new Uint8Array(wasm.memory.buffer, offset, 48).fill(0);
        assert.deepEqual(keep(views.chart).parameters, keep(refViews.chart).parameters);
        assert.equal(views.beforeSquared, refViews.beforeSquared);
        assert.equal(views.proposalSquared, refViews.proposalSquared);
        assert.equal(searched.source, 'neighbor');
        assert.ok(Number.isFinite(searched.nearestSquared));
        assert.deepEqual(keep(searched.left).policyParameters, recalled[0].policyParameters);
        const expectedPair = ordinary.recall(Uint32Array.from(c.windows.slice(0, 4))).map(keep);
        assert.deepEqual(learned.losses, ordinary.losses);
        assert.deepEqual(recalled[0].policyParameters, expectedPair[0].policyParameters);
        assert.equal(recalled[1].productMetric, expectedPair[1].productMetric);
    } finally {
        for (const obj of owned.reverse()) obj.free();
    }
} finally {
    loss?.free();
    encoder?.free();
    model.free();
    wasm.__wbindgen_free(offset, 48, 4);
}
