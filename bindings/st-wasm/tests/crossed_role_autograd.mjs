import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const glue=pathToFileURL(resolve(process.argv[2])),M=await import(glue);
await M.default({module_or_path:readFileSync(new URL('spiraltorch_wasm_bg.wasm',glue))});
const x=new M.AutogradTensor(4,3,Float32Array.from([1,0,4,-1,0,4,-1,0,4,1,0,4]),true);
try{
    const r=x.crossedRoleContrast(0,1);assert.deepEqual([r.bias,r.layout,r.cue,r.binding],[0,0,0,1]);
    assert.deepEqual(r.pair_winners,[0,1,1,0]);assert.deepEqual(r.greedy_ids,[2,2,2,2]);
    for(const ids of [[1,1],[3,0],[true,0],[-1,0],[0.5,0]]){
        assert.throws(()=>x.crossedRoleLoss(...ids));assert.throws(()=>x.crossedRoleContrast(...ids));
    }
    assert(!x.hasGradient());const u=x.crossedRoleLoss(0,1);
    try{u.backwardWithGrad(Float32Array.from([-2]));const g=x.gradientValues();assert(g[0]>0&&g[3]<0&&g[2]===0);}
    finally{u.free();}
    const h=2**80,u0=2**27,t=2**-50;
    for(const [a,b,c,expected] of [[h,u0,t,h/4+2**26],[h,u0,0,h/4],[-h,-u0,-t,-h/4-2**26]]){
        const hi=new M.AutogradTensor(4,2,Float32Array.from([a,0,0,b,0,c,0,0]),false);
        try{assert.equal(hi.crossedRoleContrast(0,1).binding,expected);}finally{hi.free();}
    }
    console.log('crossed role WASM: lane order, both winners, VJP, invalid requests, half-ulp tails: OK');
}finally{x.free();}
