// Node peer of bindings/st-py/tests/query_blend_transfer.py.
'use strict';
const assert = require('node:assert/strict');
const {NativeCausalLm} = require(process.argv[2]);
const c = require('../../fixtures/query_geometry.json');
const f = require('./native_causal_lm_cache_fixture.json');
const owned = [];
const keep = h => { owned.push(h); return h; };
const x = Uint32Array.from(c.windows);
function observe(blend, update) {
    const teaching = ['teaching', 'teaching_gram', 'log_risk_rms'].includes(update);
    let loss;
    if (teaching) {
        const rows = Uint32Array.from([...x, 1,3,2,4,5, 6,3,2,4,7]);
        loss = update === 'log_risk_rms'
            ? keep(blend.expertLogRiskGradients(rows, 4, 5, 0.5, 0.5, 1/256))
            : keep(blend.expertContrastGradients(rows, 4, 5, 0.5, 0.5));
    } else {
        loss = keep(blend.pairedLossGradients(x, 2, 5, 0.5));
    }
    const risks = loss.expertPairRisks;
    assert.equal(loss.targetTokens, teaching ? 4 : 2);
    const read = keep(blend.forward(x.slice(0,4), 1, 4, true));
    const cache = keep(keep(blend.prefill(x.slice(0,1), 4096)).withSuffix(x.slice(1,4)));
    const top = keep(blend.forwardTop1(x.slice(0,4), 1, 4, true));
    const fork = keep(keep(blend.prefillTop1(x.slice(0,1), 4096)).withSuffix(x.slice(1,4)));
    const guarded = keep(blend.forwardKeyMargin(x.slice(0,4), 1, 4, true, 0.5));
    const retained = keep(keep(blend.prefillKeyMargin(x.slice(0,1), 4096, 0.5)).withSuffix(x.slice(1,4)));
    const pairs = Uint32Array.of(0,5,1,7);
    return [loss, {
        parameters: [...blend.parameters], gradient: [...loss.gradients],
        moments: [...loss.featureMeanSquares],
        gram: [...loss.featureGram],
        teacher: risks === undefined ? null : [...risks],
        loss: [loss.loss], weights: [...read.weights], logits: [...read.logits],
        last: [...cache.lastWeights], cached: [...cache.nextLogits()],
        scaled: [...blend.pairScaleLogits(1,read.logits,pairs,0.75,1.25)],
        scaled_cache: [...blend.pairScaleLogits(1,cache.nextLogits(),pairs,0.75,1.25)],
        scale_grad: [...blend.pairScaleGradients(1,read.logits,read.logits.slice().reverse(),pairs,0.75,1.25)],
        routes: [...top.weights], selected: [...top.logits],
        selected_last: [...fork.lastWeights], selected_cached: [...fork.nextLogits()],
        guarded: [...guarded.logits], effective: [...guarded.weights],
        guarded_last: [...retained.lastWeights], guarded_cached: [...retained.nextLogits()],
    }];
}
try {
    const base = keep(NativeCausalLm.fromGpt2(f.cases[0].config, Buffer.from(f.weights, 'base64')));
    const request = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
    const raw = Buffer.from(request.bytes, 'base64');
    const blend = keep(base.restoreQueryBlend(raw, request.pin));
    assert.equal(blend.usesKeyTilt, request.tilt);
    assert.equal(blend.featureKind, request.kind);
    assert.equal(blend.queryAxis ?? null, request.axis);
    const saved = keep(blend.checkpoint());
    assert.equal(saved.id, request.pin);
    assert.deepEqual(Buffer.from(saved.payload), raw);
    let calibration = null;
    if (blend.parameters.length === 18) {
        const fit = keep(blend.calibratePairs(Uint32Array.from(request.pairs), 16, 5, 0.5));
        const support = keep(fit.blockStability(2));
        const calibrated = (policy, swapped) => {
            const selected = keep(policy.selector(swapped));
            assert.equal(selected.usesKeyTilt, request.tilt);
            assert.equal(selected.queryAxis ?? null, request.axis);
            const state = keep(selected.checkpoint());
            return {bytes: Buffer.from(state.payload).toString('base64'), pin: state.id};
        };
        calibration = {
            features: [...fit.features], risks: [...fit.risks],
            choices: [...fit.choices], best: fit.bestExpert,
            selected: calibrated(fit, false), reversed: calibrated(fit, true),
            blocks: support.blocks, agreements: [...support.agreements], stableChoices: [...support.choices],
            stable: calibrated(support, false), stableReversed: calibrated(support, true),
        };
    }
    const [loss, before] = observe(blend, request.update);
    const plain = keep(loss.stepAtDistance(0.125, false));
    let next = plain;
    if (request.update === 'gram' || request.update === 'teaching_gram') {
        next = keep(loss.stepGramAtDistance(0.125, 1/256));
    } else if (request.update === 'quadratic_only') {
        next = keep(loss.stepQuadraticResidualAtDistance(0.125));
        const anchor = keep(keep(blend.withoutQuadraticResidual()).checkpoint());
        const stripped = keep(keep(next.withoutQuadraticResidual()).checkpoint());
        assert.deepEqual(stripped.payload, anchor.payload);
        assert.equal(stripped.id, anchor.id);
    } else if (request.update === 'key_only') {
        next = keep(loss.stepKeyResidualAtDistance(0.125));
        const anchor = keep(keep(blend.withoutKeyResidual()).checkpoint());
        const stripped = keep(keep(next.withoutKeyResidual()).checkpoint());
        assert.deepEqual(stripped.payload, anchor.payload);
        assert.equal(stripped.id, anchor.id);
    } else if (request.update === 'slope_rms') {
        next = keep(loss.stepSlopeRmsAtDistance(0.125, 1/256));
        if (next.parameters.length === 18) {
            assert.deepEqual(next.parameters, plain.parameters);
        } else {
            const stride = next.parameters.length / 9;
            const intercepts = xs => xs.filter((_, i) => i % stride === 0);
            assert.deepEqual(intercepts(next.parameters), intercepts(plain.parameters));
        }
    } else if (request.update === 'rms' || request.update === 'log_risk_rms') {
        next = keep(loss.stepRmsAtDistance(0.125, 1/256));
    } else {
        assert(['plain', 'teaching'].includes(request.update));
    }
    assert.equal(next.usesKeyTilt, request.tilt);
    assert.equal(next.queryAxis ?? null, request.axis);
    assert.equal(next.featureKind, request.kind);
    const [, after] = observe(next, request.update);
    const checkpoint = keep(next.checkpoint());
    process.stdout.write(JSON.stringify({
        bytes: Buffer.from(checkpoint.payload).toString('base64'), pin: checkpoint.id, before, after, calibration,
    }));
} finally {
    for (const h of owned.reverse()) h.free();
}
