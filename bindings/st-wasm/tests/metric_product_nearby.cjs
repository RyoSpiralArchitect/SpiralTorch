// CPU-only peer for metric_product_nearby.py. No reference answers.
'use strict';
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const {NativeCausalLm} = require(process.argv[2]);
const p = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const weights = Buffer.from(p.weights, 'base64');
assert.equal(createHash('sha256').update(weights).digest('hex'), p.sha256);
assert.equal(p.answers, undefined);
const batches = p.batches.map(rows => ({
    ids: Uint32Array.from(rows),
    labels: Int32Array.from(rows, (x, i) => i % 4 === 3 ? x : -100),
}));
const output = {};
const owned = [];
const keep = obj => { owned.push(obj); return obj; };
function release(mark) {
    while (owned.length > mark) owned.pop().free();
}
function fitMap(bank, arm, maps, row) {
    const [ids, keys, ridge] = p.alignments[arm];
    const align = p.paired_views ? 'alignViews' : 'alignChart';
    const fit = keep(bank[align](maps[arm], Uint32Array.from(ids), Uint32Array.from(keys), ridge));
    const lookup = keep(fit.chart);
    row.fit = [Number(fit.applied), fit.pairedTokens, fit.protectedRank,
        fit.anchorDrift, fit.beforeSquared, fit.proposalSquared];
    row.chart = Array.from(lookup.parameters);
    return lookup;
}
function read(name, bank, arm, left, right, maps) {
    const row = output[name] = {metric: [], params: [], logits: [], cached: []};
    const search = Object.hasOwn(p.search, arm);
    const lookup = Object.hasOwn(p.alignments ?? {}, arm) ? fitMap(bank, arm, maps, row) : maps[arm];
    if (search) Object.assign(row, {source: [], nearest: [], rival: []});
    for (const prompt of p.prompts) {
        const mark = owned.length;
        const ids = Uint32Array.from(prompt);
        let a = left, b = right;
        if (search) {
            const hit = keep(bank.recallNearby(ids, lookup, p.search[arm][3], p.min_gap));
            row.source.push(p.sources.indexOf(hit.source));
            row.nearest.push(hit.nearestSquared);
            row.rival.push(hit.rivalSquared ?? -1);
            a = keep(hit.left);
            b = keep(hit.right);
        } else if (bank) {
            const key = arm === 'default' ? ids : Uint32Array.of(arm === 'cue6' ? 6 : 7);
            [a,b] = bank.recall(key).map(keep);
        }
        row.metric.push(p.metrics.indexOf(b.productMetric));
        row.params.push(...a.policyParameters);
        const pair = keep(a.product(b));
        row.logits.push(...keep(pair.forward(ids, 1, 3, true)).logits);
        const prefix = keep(pair.prefill(ids.slice(0,2), 4096));
        row.cached.push(...keep(prefix.withSuffix(ids.slice(2))).nextLogits());
        release(mark);
    }
}
try {
    const model = keep(NativeCausalLm.fromGpt2(JSON.stringify(p.config), weights));
    const chart = (metric, params, radius, gain, mask) => {
        const dim = params.length / (1 + p.config.n_embd);
        const map = keep(model.metricEncoder(0, dim, Float32Array.from(params),
            Float32Array.of(gain), -1, radius));
        const token = keep(map.withChartSource('token'));
        const hidden = keep(token.withMaskedChartTokens(Uint32Array.from(mask)));
        return keep(hidden.withProductMetric(metric));
    };
    const [left, right] = p.distances.map(([k,g]) => chart(k, p.shared, p.radius, g, p.masked_tokens));
    const gate = keep(model.queryGeometry(0, new Float32Array(1 + p.config.n_embd),
        -1, p.radius, p.raw_gain, p.decay));
    const initial = keep(left.withQueryPolicy(gate));
    const maps = {};
    for (const [arm,[metric,i,mask]] of Object.entries(p.search)) {
        maps[arm] = chart(metric, p.maps[i], 0.8, 0, mask ? p.masked_tokens : []);
    }
    if (p.refine_radius !== undefined) {
        let frozen = keep(keep(initial.product(right)).policyBank(1, 1, true));
        for (const {ids} of batches) frozen = keep(frozen.step(ids, ids.length/4, 4, 0, 0));
        const step = (bank, index, name, radius = p.refine_radius, anchors = []) => {
            const {ids, labels} = batches[index];
            const key = Uint32Array.of(6 + index);
            const [a,b] = bank.recall(key).map(keep);
            const loss = keep(a.product(b)).lossGradients(ids, ids.length/4, 4, labels).map(keep)[1];
            const request = p.rank_requests?.[name];
            const limit = p.unseen_limits?.[name];
            const extra = anchors.length ? [Uint32Array.from(anchors), anchors.length, 1] : [];
            let fit;
            if (request) {
                const refs = Uint32Array.from(p.rank_sets[request]);
                if (limit !== undefined) {
                    if (!anchors.length) extra.push(undefined, undefined, undefined);
                    extra.push(limit);
                }
                fit = keep(bank.refineChartRanked(ids, ids.length/4, 4,
                    refs, refs.length/3, 3, radius, p.retain, ...extra));
            } else if (anchors.length) {
                fit = keep(bank.refineChartProtected(ids, ids.length/4, 4, ...extra, radius));
            } else {
                fit = keep(bank.refineChart(ids, ids.length/4, 4, radius));
            }
            const next = keep(fit.bank);
            const [c,d] = next.recall(key).map(keep);
            const end = keep(c.product(d)).lossGradients(ids, ids.length/4, 4, labels).map(keep)[1];
            output[name + '/update'] = {
                gradients: Array.from(loss.gradients), initial: Array.from(b.parameters),
                final: Array.from(d.parameters),
                stats: [p.metrics.indexOf(fit.metric), fit.gradientNorm, Number(fit.applied),
                    fit.before, fit.proposal, loss.loss, end.loss, next.refinements],
            };
            if (p.guarded_steps) {
                const refs = Uint32Array.from(p.reference_ids);
                Object.assign(output[name + '/update'], {
                    protection: [fit.protectedRank, fit.anchorDrift,
                        next.forwardPasses - bank.forwardPasses],
                    reference_before: Array.from(b.coordinates(refs, refs.length, 1)),
                    reference_after: Array.from(d.coordinates(refs, refs.length, 1)),
                });
            }
            if (request) {
                output[name + '/update'].decision = [
                    fit.trials, fit.rankRejections, fit.appliedRadius, fit.retainedMargin,
                ];
                if (limit !== undefined) {
                    output[name + '/update'].visibility = [
                        fit.referenceRank, fit.visibleFraction, fit.unseenNorm, fit.visibilityRejections,
                    ];
                }
            }
            return next;
        };
        const probe = (name, bank) => {
            for (const arm of ['default', 'cue6', 'cue7', ...Object.keys(p.search)]) {
                read(name + '/' + arm, bank, arm, null, null, maps);
            }
            assert.equal(bank.steps, 2);
            assert.equal(bank.contexts, 2);
        };
        if (p.guarded_steps) {
            const states = [['frozen', frozen]];
            for (const [name, [radius, anchors]] of Object.entries(p.guarded_steps)) {
                states.push([name, step(frozen, 1, name, radius, anchors)]);
            }
            for (const [name, bank] of states) {
                const mark = owned.length;
                probe(name, bank);
                if (p.rank_sets) {
                    const [a, b] = bank.recall(Uint32Array.of(7)).map(keep);
                    const pair = keep(a.product(b));
                    for (const [key, ids] of Object.entries(p.rank_sets)) {
                        const refs = Uint32Array.from(ids);
                        const z = keep(pair.forward(refs, refs.length/3, 3, true));
                        output[name + '/cue7']['rank_' + key] = Array.from(z.logits);
                    }
                }
                release(mark);
            }
        } else {
            const even = step(frozen, 0, 'even');
            const odd = step(frozen, 1, 'odd');
            const both = step(even, 1, 'both');
            for (const [name, bank] of Object.entries({frozen, even, odd, both})) {
                probe(name, bank);
            }
        }
    }
    const fixed = keep(right.withProductMetric(p.fixed));
    for (const [name, stream] of Object.entries(p.streams)) {
        const mark = owned.length;
        if (p.calibration_only) {
            let bank = keep(keep(initial.product(right)).policyBank(1, 1, false));
            for (const {ids} of batches) bank = keep(bank.step(ids, 1, 4, 0, 0));
            for (const arm of Object.keys(p.alignments)) {
                output[arm] = {};
                fitMap(bank, arm, maps, output[arm]);
            }
            release(mark);
            continue;
        }
        let trained = initial;
        for (const cue of stream) {
            const {ids, labels} = batches[cue];
            const pair = keep(trained.product(fixed));
            const loss = pair.lossGradients(ids, ids.length/4, 4, labels).map(keep)[0];
            trained = keep(loss.sgdPolicy(0, p.slope));
        }
        read(name + '/fixed', null, 'fixed', trained, fixed, maps);
        release(mark);
        for (const mode of ['shared', 'split']) {
            let bank = keep(keep(initial.product(right)).policyBank(1, 1, mode === 'split'));
            for (const cue of stream) {
                const {ids} = batches[cue];
                bank = keep(bank.step(ids, ids.length/4, 4, 0, p.slope));
            }
            for (const arm of ['default', 'cue6', 'cue7', ...Object.keys(p.search)]) {
                read([name,mode,arm].join('/'), bank, arm, null, null, maps);
            }
            assert.equal(bank.steps, stream.length);
            assert.equal(bank.contexts, 2);
            release(mark);
        }
    }
} finally {
    release(0);
}
process.stdout.write(JSON.stringify(output));
