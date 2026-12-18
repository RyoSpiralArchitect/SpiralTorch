// CPU-only peer for metric_product_bank.py. Probe answers are never sent.
'use strict';
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const {NativeCausalLm} = require(process.argv[2]);
const p = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const weights = Buffer.from(p.weights, 'base64');
assert.equal(createHash('sha256').update(weights).digest('hex'), p.sha256);
assert.equal(p.answers, undefined);
const batches = p.batches.map(rows => Uint32Array.from(rows));

function train(stream, [suffix, split]) {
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
        const left = keep(chart(...p.distances[0]).withQueryPolicy(gate));
        const right = chart(...p.distances[1]);
        const start = keep(left.product(right));
        let bank = keep(start.policyBank(1, suffix, split));
        const row = {routes: [], logits: [], cached: [], path: [], losses: [], params: [], work: []};
        const read = final => {
            for (const prompt of p.prompts) {
                const mark = owned.length;
                try {
                    const ids = Uint32Array.from(prompt);
                    const [a,b] = bank.recall(ids).map(keep);
                    row.routes.push(p.metrics.indexOf(b.productMetric));
                    const pair = keep(a.product(b));
                    row.logits.push(...keep(pair.forward(ids, 1, prompt.length, true)).logits);
                    if (final) {
                        const prefix = keep(pair.prefill(ids.slice(0,2), 4096));
                        row.cached.push(...keep(prefix.withSuffix(ids.slice(2))).nextLogits());
                    }
                } finally {
                    while (owned.length > mark) owned.pop().free();
                }
            }
        };
        for (const cue of stream) {
            read(false);
            const windows = batches[cue];
            bank = keep(bank.step(windows, windows.length / 4, 4, 0, p.slope));
            const metric = bank.metrics[bank.selected];
            const [a,b] = bank.recall(windows.slice(0,3)).map(keep);
            assert.equal(b.productMetric, metric);
            row.path.push(p.metrics.indexOf(metric));
            row.losses.push(...bank.losses);
            row.params.push(...a.policyParameters);
            row.work.push(bank.contexts, bank.steps, bank.forwardPasses);
        }
        read(true);
        return row;
    } finally {
        for (const obj of owned.reverse()) obj.free();
    }
}

const results = {};
for (const [name, stream] of Object.entries(p.streams)) {
    for (const [arm, settings] of Object.entries(p.banks)) {
        results[name + '/' + arm] = train(stream, settings);
    }
}
process.stdout.write(JSON.stringify(results));
