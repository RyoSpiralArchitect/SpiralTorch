// CPU peer of bindings/st-py/tests/metric_policy_selector.py. No evaluation labels.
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

function train(mode, rates) {
    const owned = [];
    const keep = obj => { owned.push(obj); return obj; };
    try {
        const model = keep(NativeCausalLm.fromGpt2(JSON.stringify(p.config), weights));
        const chart = keep(model.metricEncoder(0, 1, Float32Array.from(p.chart),
            Float32Array.of(p.raw_gain), -1, p.radius));
        const energy = mode === 'energy';
        const init = new Float32Array(energy ? 2 : 1 + p.config.n_embd);
        const bind = params => keep(model[energy ? 'queryEnergy' : 'queryGeometry'](
            0, params, -1, p.radius, p.raw_gain, p.decay));
        const gate = bind(init);
        const start = p.sources ? keep(chart.withChartSource(p.sources[mode])) : chart;
        let encoder = keep(start.withQueryPolicy(gate));
        const trace = [];
        for (let i = 0; i < p.steps; ++i) {
            const loss = keep(encoder.lossGradients(windows, batch, 4, labels));
            assert.equal(loss.targetTokens, batch);
            trace.push(loss.loss);
            encoder = keep(p.sources ? loss.sgdJoint(rates[0], 0, 0, rates[1]) : loss.sgdPolicy(...rates));
        }
        const read = keep(encoder.forward(ids, p.prompts.length, 3, true));
        const cached = [], branches = [];
        for (let i = 0; i < p.prompts.length; i += 2) {
            const prefix = keep(encoder.prefill(ids.slice(3*i, 3*i+2), 4096));
            for (const prompt of p.prompts.slice(i, i+2)) {
                const child = keep(prefix.withSuffix(Uint32Array.of(prompt[2])));
                cached.push(...child.nextLogits());
                branches.push(...child.lastWeights);
            }
        }
        const result = {trace, params: [...encoder.policyParameters], logits: [...read.logits],
            mix: [...read.weights], cached, branches};
        if (p.sources) {
            assert.equal(encoder.chartSource, p.sources[mode]);
            result.chart = [...encoder.parameters];
            result.coords = [...encoder.coordinates(ids, p.prompts.length, 3)];
            if (mode === 'joint') {
                const predict = e => [...keep(e).logits(ids, p.prompts.length, 3, true)];
                result.reset_chart = predict(start.withQueryPolicy(bind(encoder.policyParameters)));
                result.reset_gate = predict(encoder.withQueryPolicy(gate));
            }
        }
        return result;
    } finally {
        for (const obj of owned.reverse()) obj.free();
    }
}

const results = {};
for (const [mode, rates] of Object.entries(p.rates)) results[mode] = train(mode, rates);
process.stdout.write(JSON.stringify(results));
