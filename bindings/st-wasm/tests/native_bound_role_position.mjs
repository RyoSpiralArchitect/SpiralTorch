import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const glue=pathToFileURL(resolve(process.argv[2])), M=await import(glue);
await M.default({module_or_path:readFileSync(new URL(glue.href.replace(/\.js$/,'_bg.wasm')))});
const read=f=>JSON.parse(readFileSync(new URL(f,import.meta.url)));
const fixture=read('./native_causal_lm_cache_fixture.json'),s=read('./native_bound_role_case.json');
const owned=[],own=x=>(owned.push(x),x),wire=JSON.stringify;
try{
 const base=own(M.NativeCausalLm.fromGpt2(fixture.cases.find(x=>x.name==='ordinary/plain').config,Buffer.from(fixture.weights,'base64')));
 const model=own(base.withKeyedDampedPrefixTransport(s.path,s.geometry_json));
 const v=own(model.prepareBoundRoleReadout(s.path,Uint32Array.from([...s.prefix,...s.suffix]),s.cap,wire(s.route),wire(s.binding)));
 const a=own(M.NativeCausalLmBoundRoleArtifact.fromReadout(v,Float32Array.from(s.shared),Float32Array.from(s.role),s.gain,'residual'));
 const sample=own(v.prepareContinuation(wire({targets:[{token_id:7},{token_id:4}]})));
 const obj=wire({at_decision:2,competition:{rivals:1,mix:0.5}}), score=JSON.parse(sample.scoreJson(a,undefined,undefined,obj));
 assert.equal(score.competition_decision,2);
 assert.deepEqual(score.steps.map(x=>'competition' in x),[false,true]);
 assert.equal(score.mean_nll,JSON.parse(sample.scoreJson(a)).mean_nll);
 const bank=own(new M.NativeCausalLmBoundRoleNllCases());bank.add(sample);
 const u=own(a.proposeContinuationNllStep(bank,wire({cases:[{}],max_distance:1/64}),undefined,obj));
 const rep=JSON.parse(u.reportJson());assert.deepEqual(rep.checks[0].before,score);
 const c=u.takeArtifact();assert.equal(!!c,rep.status==='accepted');if(c)own(c);
 const short=own(v.prepareContinuation(wire({targets:[{token_id:7}]})));
 assert.throws(()=>short.scoreJson(a,undefined,undefined,obj));
 assert.throws(()=>sample.scoreJson(a,undefined,wire({rivals:1,mix:0.5}),obj));
 console.log('decision-specific WASM score, update and invalid position: OK');
}finally{for(const x of owned.reverse())x.free()}
