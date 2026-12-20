// CPU-only peer for metric_product_tracker.py. Probe answers are never sent.
'use strict';
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const {NativeCausalLm} = require(process.argv[2]);
const p = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const weights = Buffer.from(p.weights, 'base64');
assert.equal(createHash('sha256').update(weights).digest('hex'), p.sha256);
assert.equal(p.answers, undefined);
const ids = Uint32Array.from(p.prompts.flat());
const batches = p.batches.map(rows => ({
    windows: Uint32Array.from(rows),
    labels: Int32Array.from(rows, (x, j) => j % 4 === 3 ? x : -100),
    size: rows.length / 4,
}));

function train(stream, arm) {
    const owned = [];
    const keep = obj => { owned.push(obj); return obj; };
    try {
        const model = keep(NativeCausalLm.fromGpt2(JSON.stringify(p.config), weights));
        const chart = (metric, gain) => {
            const map = keep(model.metricEncoder(0, p.dimension, Float32Array.from(p.shared),
                Float32Array.of(gain), -1, p.radius));
            const token = keep(map.withChartSource('token'));
            const hidden = keep(token.withMaskedChartTokens(Uint32Array.from(p.masked_tokens)));
            return keep(hidden.withProductMetric(metric));
        };
        const gate = keep(model.queryGeometry(0, new Float32Array(1 + p.config.n_embd),
            -1, p.radius, p.raw_gain, p.decay));
        let left = keep(chart(...p.distances[0]).withQueryPolicy(gate));
        let right = chart(...p.distances[1]);
        if (p.metrics.includes(arm)) right = keep(right.withProductMetric(arm));
        let pair = keep(left.product(right));
        const row = {path: [], logits: [], params: [], cached: []};
        if (Object.hasOwn(p.costs, arm)) Object.assign(row, {losses: [], credit: [], work: []});
        const read = () => row.logits.push(...keep(pair.forward(ids, p.prompts.length, 3, true)).logits);
        let tracker;
        for (const cue of stream) {
            read();
            const {windows, size, labels} = batches[cue];
            if (Object.hasOwn(p.costs, arm)) {
                if (!tracker || arm === 'reset') tracker = keep(pair.trackMetricPolicy(1, p.costs[arm]));
                tracker = keep(tracker.step(windows, size, 4, 0, p.slope, labels));
                assert.equal(tracker.metrics[0], right.productMetric);
                assert.equal(tracker.targetTokens, size);
                row.losses.push(...tracker.losses);
                row.credit.push(...tracker.credit);
                row.work.push(tracker.steps, tracker.switches, tracker.forwardPasses);
                left = keep(tracker.left);
                right = keep(tracker.right);
                assert.equal(right.productMetric, tracker.metrics[tracker.selected]);
            } else {
                const loss = pair.lossGradients(windows, size, 4, labels).map(keep)[0];
                left = keep(loss.sgdPolicy(0, p.slope));
            }
            row.path.push(p.metrics.indexOf(right.productMetric));
            row.params.push(...left.policyParameters);
            pair = keep(left.product(right));
        }
        read();
        for (const prompt of p.prompts) {
            const prefix = keep(pair.prefill(Uint32Array.from(prompt.slice(0, 2)), 4096));
            row.cached.push(...keep(prefix.withSuffix(Uint32Array.of(prompt[2]))).nextLogits());
        }
        return row;
    } finally {
        for (const obj of owned.reverse()) obj.free();
    }
}

const results = {};
for (const [name, stream] of Object.entries(p.streams)) {
    for (const arm of [...p.metrics, ...Object.keys(p.costs)]) {
        results[name + '/' + arm] = train(stream, arm);
    }
}
process.stdout.write(JSON.stringify(results));
