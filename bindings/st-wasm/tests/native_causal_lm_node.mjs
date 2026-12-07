import {readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {checkNativeCausalLm} from './native_causal_lm.mjs';
import {checkCachedSuffix} from './native_causal_lm_cache.mjs';
import {checkChunkedPrefill} from './native_chunked_prefill.mjs';
import {checkGpt2Blob} from './native_gpt2_blob.mjs';
import {checkPrefixTransport} from './native_prefix_transport.mjs';
import {checkDampedPrefixTransport} from './native_damped_prefix_transport.mjs';
import {checkKeyedReadout} from './native_keyed_readout.mjs';
import {checkTokenCueRoute} from './native_token_cue_route.mjs';
import {checkCueAxis} from './native_cue_axis.mjs';
import {checkRoleCue} from './native_role_cue.mjs';
import {checkRoleMargin} from './native_role_margin.mjs';
import {checkRoleSites} from './native_role_sites.mjs';
import {checkBoundRole} from './native_bound_role.mjs';
import {checkCachedLines} from './native_cached_lines.mjs';
import {checkLineGradients} from './native_line_gradients.mjs';
import {checkLineOwners} from './native_line_owners.mjs';
import {checkLineAnchorKl} from './native_line_anchor_kl.mjs';
import {checkLineEnvelope} from './native_line_envelope.mjs';
import {checkLineSession} from './native_line_session.mjs';

const glue = pathToFileURL(resolve(process.argv[2]));
const M = await import(glue);
const wasm = await M.default({module_or_path: readFileSync(new URL(glue.href.replace(/\.js$/, '_bg.wasm')))});
const fixture = JSON.parse(readFileSync(new URL('./native_causal_lm_fixture.json', import.meta.url)));
const selected = [];
const report = checkNativeCausalLm(M, fixture, item => selected.push(item));
const models = JSON.parse(readFileSync(new URL('./native_causal_lm_cache_fixture.json', import.meta.url)));
const roleSiteCase = JSON.parse(readFileSync(new URL('./native_role_site_case.json', import.meta.url)));
const contrastWitness = JSON.parse(readFileSync(new URL('./native_normalized_role_witness.json', import.meta.url)));
const boundRole = JSON.parse(readFileSync(new URL('./native_bound_role_case.json', import.meta.url)));
report.bound_role = checkBoundRole(M, models, boundRole, process.env.ST_BOUND_ROLE_BRIDGE
  ? JSON.parse(readFileSync(process.env.ST_BOUND_ROLE_BRIDGE)) : undefined,
  process.env.ST_BOUND_ROLE_HANDOFF
    ? value => writeFileSync(process.env.ST_BOUND_ROLE_HANDOFF, JSON.stringify(value), {flag:'wx'})
    : undefined, wasm);
report.role_sites = checkRoleSites(M, models, roleSiteCase, process.env.ST_ROLE_SITE_BRIDGE
  ? JSON.parse(readFileSync(process.env.ST_ROLE_SITE_BRIDGE)) : undefined, contrastWitness);
report.role_margin = checkRoleMargin(M,models,process.env.ST_ROLE_MARGIN_BRIDGE
  ? JSON.parse(readFileSync(process.env.ST_ROLE_MARGIN_BRIDGE)) : undefined);
report.role_cue = checkRoleCue(M,models,process.env.ST_ROLE_CUE_BRIDGE
  ? JSON.parse(readFileSync(process.env.ST_ROLE_CUE_BRIDGE)) : undefined, process.env.ST_PAIRED_ROLE_SITE_BRIDGE
  ? JSON.parse(readFileSync(process.env.ST_PAIRED_ROLE_SITE_BRIDGE)) : undefined);
report.fitted_cue_axis = checkCueAxis(M,models,process.env.ST_CUE_AXIS_BRIDGE
  ? JSON.parse(readFileSync(process.env.ST_CUE_AXIS_BRIDGE)) : undefined);
report.token_cue_route = checkTokenCueRoute(M,models,JSON.parse(readFileSync(new URL('./native_token_cue_midpoints.json',import.meta.url))),process.env.ST_TOKEN_CUE_ROUTE_BRIDGE
  ? JSON.parse(readFileSync(process.env.ST_TOKEN_CUE_ROUTE_BRIDGE)) : undefined);
report.keyed_next_token = checkKeyedReadout(M,models,process.env.ST_KEYED_READOUT_BRIDGE
  ? JSON.parse(readFileSync(process.env.ST_KEYED_READOUT_BRIDGE)) : undefined);
report.cached = checkCachedSuffix(M, models);
report.chunked_prefill = checkChunkedPrefill(M, models);
if (process.env.ST_REQUIRE_GPT2_BLOB === '1' || typeof M.NativeCausalLm.fromGpt2Blob === 'function') {
  report.gpt2_blob = await checkGpt2Blob(M,models,fixture);
}
report.prefix_transport = checkPrefixTransport(M, models, JSON.parse(readFileSync(new URL('./native_prefix_transport_fixture.json', import.meta.url))));
report.damped_prefix_transport = checkDampedPrefixTransport(M, models, process.env.ST_DAMPED_TRANSPORT_BRIDGE
  ? JSON.parse(readFileSync(process.env.ST_DAMPED_TRANSPORT_BRIDGE)) : undefined);
report.keyed_damped_prefix_transport = checkDampedPrefixTransport(M, models, process.env.ST_KEYED_DAMPED_TRANSPORT_BRIDGE
  ? JSON.parse(readFileSync(process.env.ST_KEYED_DAMPED_TRANSPORT_BRIDGE)) : undefined, true, wasm);
const owners = JSON.parse(readFileSync(new URL('./native_line_owners_bridge.json',import.meta.url)));
report.line_envelope=checkLineEnvelope(M,models,owners,process.env.ST_SYNTHETIC_ENVELOPE_CUTS
  ? JSON.parse(readFileSync(process.env.ST_SYNTHETIC_ENVELOPE_CUTS)) : undefined);
report.line_anchor_kl=checkLineAnchorKl(M,models,owners,
  process.env.ST_SYNTHETIC_LINE_KL_BRIDGE ? JSON.parse(readFileSync(process.env.ST_SYNTHETIC_LINE_KL_BRIDGE)) : undefined);
const ray = JSON.parse(readFileSync(new URL('./native_line_ray_bridge.json',import.meta.url)));
report.line_ray = checkLineOwners(M, models, {...owners,...ray,expected_measurements:ray.measurements.ray},
  process.argv[6] ? value=>writeFileSync(process.argv[6],JSON.stringify(value),{flag:'wx'}) : undefined);
report.line_owners = checkLineOwners(M, models, {...owners,expected_measurements:ray.measurements.sgd},
  process.argv[5] ? value=>writeFileSync(process.argv[5],JSON.stringify(value),{flag:'wx'}) : undefined);
report.line_session=checkLineSession(M,models,readFileSync(new URL('./native_line_session_plan.json',import.meta.url),'utf8'),
  JSON.parse(readFileSync(new URL('./native_line_session_bridge.json',import.meta.url))),
  process.argv[4] ? payload=>writeFileSync(process.argv[4],JSON.stringify(payload),{flag:'wx'}) : undefined);
report.line_gradients = checkLineGradients(M, models, JSON.parse(readFileSync(new URL('./native_line_gradients_fixture.json', import.meta.url))));
report.lines = checkCachedLines(M, models, JSON.parse(readFileSync(new URL('./native_cached_lines_fixture.json', import.meta.url))));
if (process.argv[3]) writeFileSync(process.argv[3], JSON.stringify(selected), {flag: 'wx'});
console.log(JSON.stringify(report));
