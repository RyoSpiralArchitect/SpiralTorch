// CPU peer of metric_product_routing.py. No held-out answers or trained gates.
'use strict';
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const {NativeCausalLm} = require(process.argv[2]);
const p = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const weights = Buffer.from(p.weights, 'base64');
assert.equal(createHash('sha256').update(weights).digest('hex'), p.sha256);
const windows = Uint32Array.from(p.windows);
const labels = Int32Array.from(p.labels);
const ids = Uint32Array.from(p.prompts.flat());
const batch = windows.length / 4;

function train(mode, [chart, offset, slope]) {
    const owned = [];
    const keep = obj => { owned.push(obj); return obj; };
    try {
        const model = keep(NativeCausalLm.fromGpt2(JSON.stringify(p.config), weights));
        const distances = p.distances?.[mode];
        const masked = p.masked_tokens ?? [];
        const factor = (source, side, chartKey = 'shared') => {
            if (!distances) return keep(keep(model.metricEncoder(0, 1, Float32Array.from(p[source]),
                Float32Array.of(p.raw_gain), -1, p.radius)).withChartSource(source));
            const [name, gain] = distances[side];
            const map = keep(model.metricEncoder(0, p.dimension ?? 2, Float32Array.from(p[chartKey]),
                Float32Array.of(gain), -1, p.radius));
            const token = keep(map.withChartSource('token'));
            const hidden = keep(token.withMaskedChartTokens(Uint32Array.from(masked)));
            return keep(hidden.withProductMetric(name));
        };
        const energy = mode === 'energy';
        const init = new Float32Array(energy ? 2 : 1 + p.config.n_embd);
        const gate = keep(model[energy ? 'queryEnergy' : 'queryGeometry'](
            0, init, -1, p.radius, p.raw_gain, p.decay));
        let left = keep(factor('position', 0).withQueryPolicy(gate));
        const plane = p.planes?.[mode];
        const rotation = p.tangent?.[mode];
        const ray = p.rays?.[mode], rays = [], passes = [];
        const slopes = [], limits = [];
        let right = factor('token', 1, plane?.map);
        if (plane) right = keep(right.rotatedProjectivePlane(...p.axes, plane.angle));
        const initial = right;
        const angular = [];
        if (masked.length && !distances) right = keep(right.withMaskedChartTokens(Uint32Array.from(masked)));
        const cueGradients = [];
        const trace = [];
        const trial = p.probes?.[mode];
        const adaptive = p.adaptive?.[mode];
        const search = p.search?.[mode];
        const selectSteps = p.metric_search?.[mode] ?? 0;
        const decisions = [];
        let rightMetric = selectSteps ? right.productMetric : null;
        const raceSteps = p.metric_races?.[mode] ?? 0;
        const horizon = raceSteps || p.metric_fits?.[mode] || 0;
        let limit = p.update_limits?.[mode] ?? p.steps;
        let fit, allocation;
        const budget = p.policy_budgets?.[mode];
        if (budget) {
            const run = keep(keep(left.product(right)).budgetMetricPolicy(
                windows, batch, 4, 1, budget, offset, slope, labels));
            const decision = keep(run.search);
            assert.deepEqual(decision.metrics, p.metrics);
            assert.equal(decision.targetTokens, batch);
            left = keep(run.left);
            right = keep(run.right);
            const i = decision.selected, updates = decision.updates;
            rightMetric = decision.metrics[i];
            const start = updates.slice(0, i).reduce((s,n) => s+n+1, 0);
            trace.push(...decision.trace.slice(start, start + updates[i]), ...run.continuation);
            allocation = [i, run.forwardPasses, run.backwardPasses, Number(run.reusedEndpoint),
                ...updates, ...run.horizons, ...decision.trace, ...run.continuation];
            limit = 0; // Rust already continued training the winner.
        } else if (horizon) {
            const method = raceSteps ? 'raceMetricPolicy' : 'fitMetricPolicy';
            fit = keep(keep(left.product(right))[method](
                windows, batch, 4, 1, horizon, offset, slope, labels));
            assert.deepEqual(fit.metrics, p.metrics);
            const updates = raceSteps ? fit.updates : fit.metrics.map(() => fit.steps);
            assert.equal(updates[fit.selected], horizon);
            assert.equal(fit.targetTokens, batch);
            if (raceSteps) {
                limit -= fit.backwardPasses - horizon;
                assert(limit >= horizon);
            }
            left = keep(fit.left);
            right = keep(fit.right);
            rightMetric = fit.metrics[fit.selected];
            const start = updates.slice(0, fit.selected).reduce((s,n) => s+n+1, 0);
            trace.push(...fit.trace.slice(start, start + horizon));
        }
        let axes = p.axes, selected;
        const attempts = [];
        let spent = false;
        let probe;
        for (let i = horizon; i < limit; ++i) {
            if (trial && trial.step === i + 1) {
                probe = keep(keep(left.product(right)).probeProjectivePlane(
                    windows, batch, 4, 1, ...trial.axes, trial.radius, labels));
                if (trial.apply) right = keep(probe.encoder);
            }
            const pair = keep(left.product(right));
            let a, b, proposal = null;
            if (i < selectSteps) {
                let choice;
                [a, b, choice] = pair.selectMetricGradients(windows, batch, 4, 1, labels).map(keep);
                const keys = choice.metrics, losses = choice.losses;
                assert.equal(keys[0], rightMetric);
                assert.equal(choice.targetTokens, batch);
                rightMetric = keys[choice.selected];
                right = keep(choice.encoder);
                decisions.push(p.metrics.indexOf(rightMetric), choice.forwardPasses,
                    ...p.metrics.map(name => losses[keys.indexOf(name)]));
            } else if (ray) {
                let lengths, losses, index, norm;
                if (ray.search) {
                    let result;
                    [a, b, result] = pair.searchProjectiveTangent(
                        windows, batch, 4, 1, ray.radius, labels
                    ).map(keep);
                    right = keep(result.encoder);
                    passes.push(result.forwardPasses, result.backwardPasses);
                    ({lengths, losses, selected: index, gradientNorm: norm} = result);
                } else {
                    const [, origin] = pair.lossGradients(windows, batch, 4, labels).map(keep);
                    norm = Math.hypot(...origin.projectiveTangentGradients());
                    right = keep(origin.sgdProjectiveTangent(plane.rate, ray.radius));
                    [a, b] = keep(left.product(right)).lossGradients(windows, batch, 4, labels).map(keep);
                    index = 1;
                    lengths = [0, Math.min(ray.radius, plane.rate * norm)];
                    losses = [origin.loss, b.loss];
                }
                const pad = Array(3 - lengths.length).fill(0);
                rays.push(lengths.length, index, norm, ...lengths, ...pad, ...losses, ...pad);
                slopes.push(...b.projectiveTangentGradients());
            } else if (search !== undefined && i === 0) {
                if (search) {
                    let choice;
                    [a, b, choice] = pair.selectProjectiveGradients(
                        windows, batch, 4, 1, p.trial_radius, search, labels
                    ).map(keep);
                    axes = [...choice.axes];
                    selected = [...axes, choice.candidates, choice.initialGradient];
                    const trial = choice.probe;
                    if (trial) proposal = keep(trial);
                } else {
                    [a, b, proposal] = pair.adaptiveProjectiveGradients(
                        windows, batch, 4, 1, ...axes, p.trial_radius, labels
                    ).map(x => x === null ? null : keep(x));
                    selected = [...axes, 1, 0];
                }
                if (proposal) selected.push(proposal.targetTokens, ...proposal.losses, proposal.angle);
                else selected.push(0, 0, 0, 0, 0);
            } else if (adaptive && !spent) {
                [a, b, proposal] = pair.adaptiveProjectiveGradients(windows, batch, 4, 1, ...axes, adaptive, labels)
                    .map(x => x === null ? null : keep(x));
            } else {
                [a, b] = pair.lossGradients(windows, batch, 4, labels).map(keep);
            }
            if (adaptive) {
                if (proposal === null) attempts.push(0, 0, 0, 0, 0);
                else {
                    spent = Boolean(p.once);
                    attempts.push(proposal.targetTokens, ...proposal.losses, proposal.angle);
                }
            }
            assert.equal(a.targetTokens, batch);
            assert.equal(b.targetTokens, batch);
            assert.equal(a.loss, b.loss);
            trace.push(a.loss);
            if (masked.length && !distances) cueGradients.push(...b.gradients.slice(13, 15));
            if (plane) {
                angular.push(b.projectivePlaneGradient(...axes));
                left = keep(a.sgdPolicy(offset, slope));
                if (rotation) slopes.push(...b.projectiveTangentGradients());
                if (ray) continue;
                if (rotation?.joint) {
                    let limit = rotation.limit;
                    if (rotation.cap_from) {
                        const control = results[rotation.cap_from].angular[i];
                        limit = Math.min(limit, Math.abs(control * plane.rate));
                    }
                    limits.push(limit);
                    right = keep(b.sgdProjectiveTangent(limit ? plane.rate : 0, limit || rotation.limit));
                } else {
                    right = keep(b.sgdProjectivePlane(...axes, plane.rate));
                }
            } else if (chart) {
                assert.equal(offset, slope);
                left = keep(a.sgdJoint(chart, 0, 0, slope));
                right = keep(b.sgd(chart, 0, 0));
            } else {
                left = keep(a.sgdPolicy(offset, slope));
            }
        }
        assert.deepEqual([...right.maskedChartTokens], masked);
        const pair = keep(left.product(right));
        const read = keep(pair.forward(ids, p.prompts.length, 3, true));
        const cached = [], branches = [];
        for (let i = 0; i < p.prompts.length; i += 2) {
            const prefix = keep(pair.prefill(ids.slice(3*i, 3*i+2), 4096));
            for (const prompt of p.prompts.slice(i, i+2)) {
                const child = keep(prefix.withSuffix(Uint32Array.of(prompt[2])));
                cached.push(...child.nextLogits());
                branches.push(...child.lastWeights);
            }
        }
        const reset = keep(keep(left.withQueryPolicy(gate)).product(right));
        if (distances) {
            for (const [i, encoder] of [left, right].entries()) {
                assert.equal(encoder.productMetric, i === 1 && rightMetric !== null ? rightMetric : distances[i][0]);
                assert.deepEqual([...encoder.rawGain], [distances[i][1]]);
                assert.deepEqual([...encoder.maskedChartTokens], masked);
            }
        }
        const charts = distances
            ? {left: [...left.parameters], right: [...right.parameters],
                left_coords: [...left.coordinates(ids, p.prompts.length, 3)]}
            : {position: [...left.parameters], token: [...right.parameters],
                ...(masked.length ? {cue_gradients: cueGradients} : {})};
        if (trial) charts.probe = [...probe.losses, probe.angle, probe.angularCurvature, probe.targetTokens];
        if (adaptive) charts.attempts = attempts;
        if (selected) charts.selected = selected;
        if (decisions.length) charts.decisions = decisions;
        if (allocation) charts.allocation = allocation;
        if (raceSteps) charts.race = [fit.selected, fit.forwardPasses, fit.backwardPasses, ...fit.updates, ...fit.trace];
        else if (fit) charts.fit = [fit.selected, fit.forwardPasses, fit.backwardPasses, ...fit.losses, ...fit.trace];
        if (ray) Object.assign(charts, {rays, slopes});
        if (ray?.search) charts.passes = passes;
        if (rotation) charts.slopes = slopes;
        if (limits.length) charts.limits = limits;
        if (plane) {
            const resetPlane = keep(left.product(initial));
            charts.angular = angular;
            charts.initial = [...initial.parameters];
            charts.unrotated = [...keep(resetPlane.forward(ids, p.prompts.length, 3, true)).logits];
        }
        if (mode === 'signed' && p.regrouped) {
            const frozen = keep(model.queryGeometry(0, left.policyParameters,
                -1, p.radius, p.raw_gain, p.decay));
            const x = keep(factor('position', 0, 'regrouped').withQueryPolicy(frozen));
            const y = factor('token', 1, 'regrouped');
            const probe = keep(keep(x.product(y)).forward(ids, p.prompts.length, 3, true));
            charts.regrouped = [...probe.logits];
            charts.regrouped_mix = [...probe.weights];
        }
        return {trace, ...charts,
            params: [...left.policyParameters], logits: [...read.logits],
            mix: [...read.weights], cached, branches,
            coords: [...right.coordinates(ids, p.prompts.length, 3)],
            reset: [...keep(reset.forward(ids, p.prompts.length, 3, true)).logits]};
    } finally {
        for (const obj of owned.reverse()) obj.free();
    }
}

const results = {};
for (const [mode, rates] of Object.entries(p.rates)) results[mode] = train(mode, rates);
process.stdout.write(JSON.stringify(results));
