import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const glue=pathToFileURL(resolve(process.argv[2])), M=await import(glue);
// Force growth at the first number conversion (cache cap or horizon) inside
// the exported method, between stabilizing the view and copying IDs to Rust.
const instantiate=WebAssembly.instantiate;
let memory,growOnNumber=false;
try{
 WebAssembly.instantiate=function(bytes,imports){
   for(const ns of Object.values(imports)){
     for(const key of Object.keys(ns).filter(k=>k.includes('wbindgen_number_get'))){
       const number=ns[key];
       ns[key]=(...args)=>{
         if(growOnNumber){
           growOnNumber=false;
           memory.grow(1);
         }
         return number(...args);
       };
     }
   }
   return instantiate(bytes,imports);
 };
 ({memory}=await M.default({module_or_path:readFileSync(new URL(glue.href.replace(/\.js$/,'_bg.wasm')))}));
}finally{WebAssembly.instantiate=instantiate;}
for (const phase of ['Onset', 'Stop', 'Continuation']) {
  const fit = M[`NativeCausalLmProjected${phase}Fit`].prototype;
  assert.equal(typeof fit.proposeJson, 'function');
  assert.equal(typeof fit[phase === 'Onset' ? 'addFirst' : 'addAnswer'], 'function');
  for (const method of ['Fit', 'Generator', 'TeacherJson']) {
    assert.equal(typeof M.NativeCausalLmSpanResponseRoute.prototype[`projected${phase}${method}`], 'function');
  }
}
assert.equal(typeof M.NativeCausalLmInstructionPairFit.prototype.optimalCandidateScan, 'function');
assert.equal(typeof M.NativeCausalLmInstructionCandidateScan.prototype.refresh, 'function');
const read=f=>JSON.parse(readFileSync(new URL(f,import.meta.url)));
const fixture=read('./native_causal_lm_cache_fixture.json'),s=read('./native_bound_role_case.json');
const owned=[],own=x=>(owned.push(x),x),wire=JSON.stringify;
try{
 const base=own(M.NativeCausalLm.fromGpt2(fixture.cases.find(x=>x.name==='ordinary/plain').config,Buffer.from(fixture.weights,'base64')));
 const model=own(base.withKeyedDampedPrefixTransport(s.path,s.geometry_json));
 const v=own(model.prepareBoundRoleReadout(s.path,Uint32Array.from([...s.prefix,...s.suffix]),s.cap,wire(s.route),wire(s.binding)));
 const a=own(M.NativeCausalLmBoundRoleArtifact.fromReadout(v,Float32Array.from(s.shared),Float32Array.from(s.role),s.gain,'residual'));
 const taps=own(a.withSuffixReadout('position','cue_anchors_distinct_tail'));
 const spans=own(taps.withSuffixValueSpans(0,6,2,true));
 const head=own(spans.withSpanPrefixKeys(true));
 const policy=wire({boundary_id:4,max_prefix_tokens:8,max_query_tokens:4});
 function withGrowingIds(ids,run){
   const offset=memory.grow(1)*65536;
   const view=new Uint32Array(memory.buffer,offset,ids.length);
   view.set(ids);
   growOnNumber=true;
   try{
     const result=own(run(view));
     assert(!growOnNumber);
     assert.equal(view.byteLength,0);
     return result;
   }finally{growOnNumber=false;}
 }
 const plain=own(head.prepareSpanInventory(model,s.path,Uint32Array.from(s.prefix),s.cap,policy));
 const inventory=withGrowingIds(s.prefix,ids=>head.prepareSpanInventory(model,s.path,ids,s.cap,policy));
 assert.equal(inventory.tokenCount,s.prefix.length);
 for(const rows of [0,1.9,-1,65,2**32+1,Infinity,NaN,'1']){
   assert.throws(()=>inventory.withMarkerCache(rows));
 }
 const local=own(inventory.withMarkerCache(1));
 assert.equal(JSON.parse(local.markerCacheReportJson()).capacity_rows,1);
 const query=withGrowingIds(s.suffix,ids=>head.inventoryQueryGenerator(local,ids,1));
 const reference=own(head.inventoryQueryGenerator(plain,Uint32Array.from(s.suffix),1));
 assert.deepEqual(query.stepWithLogits(),reference.stepWithLogits());
 const sample=own(v.prepareContinuation(wire({targets:[{token_id:7},{token_id:4}]})));
 const obj=wire({at_decision:2,competition:{rivals:1,mix:0.5}}), score=JSON.parse(sample.scoreJson(a,undefined,undefined,obj));
 assert.equal(score.competition_decision,2);
 assert.deepEqual(score.steps.map(x=>'competition' in x),[false,true]);
 assert.equal(score.mean_nll,JSON.parse(sample.scoreJson(a)).mean_nll);
 const bank=own(new M.NativeCausalLmBoundRoleNllCases());bank.add(sample);
 const prompt=Uint32Array.from([...s.prefix,...s.suffix]);
 const crossed=own(new M.NativeCausalLmBoundRoleNllCases());
 for(const swap of [false,true])for(const positive of [true,false]){
   const ids=prompt.slice(), [left,right]=s.binding.positions;
   if(swap)[ids[left],ids[right]]=[ids[right],ids[left]];
   ids[s.route.position]=positive?s.route.positive_id:s.route.negative_id;
   const row=own(model.prepareBoundRoleReadout(s.path,ids,s.cap,wire(s.route),wire(s.binding)));
   crossed.add(own(row.prepareContinuation(wire({targets:[{token_id:ids[positive?left:right]}]}))));
 }
 own(a.proposeCrossedFirstStep(crossed,prompt,0.5,0));
 own(a.proposeCrossedFirstOutsideStep(crossed,prompt,0.5,'hardest',0.25,0));
 const plane=own(a.withSourcePlane());
 assert.equal(own(plane.withSourcePlaneTurn(0.25)).artifactId,plane.artifactId);
 own(plane.proposeCrossedSourcePlaneStep(crossed,prompt,'factorized',0));
 for(const bad of [false,'0.25',null]){
   assert.throws(()=>plane.withSourcePlaneTurn(bad),/turn must be a number/);
   assert.throws(()=>plane.proposeCrossedSourcePlaneStep(crossed,prompt,'full',bad),/distance must be a number/);
 }
 for(const bad of [true,'0.5',null]){
   assert.throws(()=>a.proposeCrossedFirstStep(crossed,prompt,bad,0),/mix must be a number/);
   assert.throws(()=>a.proposeCrossedFirstStep(crossed,prompt,0,bad),/distance must be a number/);
   assert.throws(()=>a.proposeCrossedFirstOutsideStep(crossed,prompt,bad,'hardest',0.25,0),/mix must be a number/);
   assert.throws(()=>a.proposeCrossedFirstOutsideStep(crossed,prompt,0,'hardest',bad,0),/weight must be a number/);
   assert.throws(()=>a.proposeCrossedFirstOutsideStep(crossed,prompt,0,'hardest',0.25,bad),/distance must be a number/);
 }
 const u=own(a.proposeContinuationNllStep(bank,wire({cases:[{}],max_distance:1/64}),undefined,obj));
 const rep=JSON.parse(u.reportJson());assert.deepEqual(rep.checks[0].before,score);
 const c=u.takeArtifact();assert.equal(!!c,rep.status==='accepted');if(c)own(c);
 const short=own(v.prepareContinuation(wire({targets:[{token_id:7}]})));
 assert.throws(()=>short.scoreJson(a,undefined,undefined,obj));
 assert.throws(()=>sample.scoreJson(a,undefined,wire({rivals:1,mix:0.5}),obj));
 const inside=own(v.prepareContinuation(wire({targets:[{token_id:7},{token_id:s.prefix[0]}]})));
 const z=Array.from(inside.decisionLogits(a,2)),pool=[6,3,9,4,2];
 const eligible=pool.filter(i=>!s.binding.positions.map(p=>s.prefix[p]).includes(i));
 const hard=[...eligible].sort((i,j)=>z[j]-z[i]||i-j)[0];
 for(const [selection,third] of [['hardest',hard],['first_eligible',eligible[0]]]){
   const recipe=wire({at_decision:2,outside_rival:{pool,selection}});
   const r=JSON.parse(inside.scoreJson(a,undefined,undefined,recipe));
   assert.equal(r.mean_nll,JSON.parse(inside.scoreJson(a)).mean_nll);
   assert(!('outside_rival' in r.steps[0]));
   const exp=r.steps[1].outside_rival;
   assert.deepEqual([exp.rival_id,exp.hardest_id,exp.pool_logits],[third,hard,pool.map(i=>z[i])]);
   assert(!('outside_rival' in JSON.parse(sample.scoreJson(a,undefined,undefined,recipe)).steps[1]));
 }
 assert.deepEqual(Array.from(inside.decisionLogits(a,2)),z);
 const peer=own(v.prepareContinuation(wire({targets:[{token_id:s.prefix[0]},{token_id:s.prefix[2]}]})));
 const rivals=[0,6], zz=peer.decisionLogits(a,2), gain=(z[6]-z[0])+(zz[0]-zz[6]);
 const plan={max_distance:1/64,policy:{kind:'matched_outside',at_decision:2,rivals,assignment:'max_total_margin'}};
 const saved=a.toJson(), d=own(inside.proposeRoleDoublet(peer,a,wire(plan))), dr=JSON.parse(d.reportJson());
 assert.deepEqual(dr.assignment.assigned,gain>0?[6,0]:rivals);assert.equal(dr.assignment.swap_gain,gain);
 assert(!('intermediate_json' in dr));
 const final=d.takeArtifact();assert.equal(final?.artifactId??null,dr.candidate_artifact_id);
 if(final)own(final);assert(d.takeArtifact()==null);
 const held=own(inside.proposeRoleDoublet(peer,a,wire({...plan,max_distance:0})));
 const hr=JSON.parse(held.reportJson());assert.deepEqual([hr.status,hr.second],['first_refused',null]);
 assert(held.takeArtifact()==null);assert.throws(()=>inside.proposeRoleDoublet(inside,a,wire(plan)));
 assert.throws(()=>inside.proposeRoleDoublet(peer,a,wire({...plan,policy:{...plan.policy,rivals:[0,0]}})));
 assert.equal(a.toJson(),saved);
 console.log('decision-specific WASM score, update and invalid position: OK');
}finally{for(const x of owned.reverse())x.free()}
