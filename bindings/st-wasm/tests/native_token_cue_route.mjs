function midpointBits(M, fixture, samples) {
  const raw=Uint8Array.from(atob(fixture.weights),c=>c.charCodeAt(0));
  const end=8+Number(new DataView(raw.buffer).getBigUint64(0,true));
  const entry=JSON.parse(new TextDecoder().decode(raw.subarray(8,end)))['wte.weight'];
  const offset=end+entry.data_offsets[0];
  const scalar=new DataView(new ArrayBuffer(4));
  const {config}=fixture.cases.find(c=>c.name==='ordinary/plain');
  return samples.cases.map(({a,x,expected_bits})=>{
    const archive=raw.slice(), view=new DataView(archive.buffer);
    for (const [id,row] of [[3,a],[5,a.map(v=>-v)],[9,x]]) {
      row.forEach((v,i)=>view.setFloat32(offset+12*id+4*i,v,true));
    }
    const base=M.NativeCausalLm.fromGpt2(config,archive);
    try {
      const m=base.withKeyedDampedPrefixTransport('transformer.h.1.mlp');
      try {
        const plain=m.prepareKeyedReadout('transformer.h.1.mlp',Uint32Array.of(9,0),256);
        try { return [[3,5],[5,3]].map(([pos,neg],i)=>{
        const p=m.prepareTokenRoutedReadout('transformer.h.1.mlp',Uint32Array.of(9,0),256,0,pos,neg);
        try {
          scalar.setFloat32(0,JSON.parse(p.cueRouteJson()).scale,true);
          const bits=scalar.getUint32(0,true);
          if(bits!==expected_bits+i*2**31) throw Error('wrong rounded cue scale: '+bits);
          const k=expected_bits===0 ? 0 : 1-2*i, q=Float32Array.of(.5,-.75,.375);
          const ref=plain.logits(Float32Array.from(q,x=>k*x),1);
          if(!p.logits(q,1,1).every((v,j)=>v===ref[j])) throw Error('wrong midpoint polarity logits');
          if(!expected_bits && !JSON.parse(p.tokenNllGradientJson(q,7,1,1)).cue_gradient.every(x=>x===0))
            throw Error('nonzero pullback for a rounded zero coordinate');
          return bits;
        } finally { p.free(); }
        }); } finally { plain.free(); }
      } finally { m.free(); }
    } finally { base.free(); }
  });
}

export function checkTokenCueRoute(M, fixture, samples, python) {
  const keep = [], own = o => { keep.push(o); return o; };
  const check = (ok, msg) => { if (!ok) throw Error('token cue route: ' + msg); };
  const near = (x,y,tol=3e-6) => check(Number.isFinite(x) && Number.isFinite(y) && Math.abs(x-y)<=tol, x+' vs '+y);
  const vector = (a,b,t) => { check(a.length===b.length,'width'); a.forEach((x,i)=>near(x,b[i],t)); };
  const reject = fn => { try { fn()?.free?.(); } catch { return; } throw Error('invalid cue route accepted'); };
  const ids=Uint32Array.of(3,5,9,4,2), q=Float32Array.of(.5,-.75,.375), site='transformer.h.1.mlp';
  try {
    const {config}=fixture.cases.find(c=>c.name==='ordinary/plain');
    const base=own(M.NativeCausalLm.fromGpt2(config,Uint8Array.from(atob(fixture.weights),c=>c.charCodeAt(0))));
    const m=own(base.withKeyedDampedPrefixTransport(site,'{"rotation":"quarter_turn","retention":0.75,"learnable_retention":false}'));
    const plain=own(m.prepareKeyedReadout(site,ids,256));
    check(plain.cueRouteJson()===undefined,'plain route');
    const cap=plain.cacheValues+1, rows=[];
    const build=(x,i,a=3,b=5,limit=cap)=>m.prepareTokenRoutedReadout(site,x,limit,i,a,b);
    if (python!==undefined) check(python?.rows?.length===4 && python.cache_values===cap,'Python reference shape');
    for (let i=0;i<4;i++) {
      const p=own(build(ids,i)), route=JSON.parse(p.cueRouteJson()), s=route.scale;
      check(route.position===i && route.observed_id===ids[i] && route.positive_id===3 && route.negative_id===5,'route identity');
      check(p.cacheValues===cap,'state budget');
      if (i<2) near(s,1-2*i,0); else check(0<Math.abs(s) && Math.abs(s)<1,'interior route');
      near(s,Math.fround(s),0);
      const effective=Float32Array.from(q,x=>s*x), logits=Array.from(p.logits(q,16));
      vector(logits,plain.logits(effective,16),0);
      const g=JSON.parse(p.tokenNllGradientJson(q,7,16)), direct=JSON.parse(plain.tokenNllGradientJson(effective,7,16));
      near(g.score.nll,direct.score.nll,0);
      vector(g.cue_gradient,direct.cue_gradient.map(v=>s*v),2e-8);
      vector(p.logits(q,16,null),logits,0);
      const polarity=[0,0.3125,1].map((radius,j)=>{
        const k=Math.sign(s)*radius, v=Float32Array.from(q,x=>k*x);
        const y=Array.from(p.logits(q,16,radius)), gr=JSON.parse(p.tokenNllGradientJson(q,7,16,radius));
        const ref=JSON.parse(plain.tokenNllGradientJson(v,7,16));
        vector(y,plain.logits(v,16),0); near(gr.score.nll,ref.score.nll,0);
        vector(gr.cue_gradient,ref.cue_gradient.map(x=>k*x),2e-8);
        if(python!==undefined) {
          const other=python.rows[i].polarity[j];
          near(radius,other.radius,0); vector(y,other.logits); vector(gr.cue_gradient,other.gradient);
          near(other.nll,gr.score.nll);
        }
        return {radius,logits:y,gradient:gr.cue_gradient,nll:gr.score.nll};
      });
      for(const bad of [false,"1",NaN,Infinity,-1e-100,1+Number.EPSILON]) {
        reject(()=>p.logits(q,16,bad)); reject(()=>p.tokenNllGradientJson(q,7,16,bad));
      }
      const root=own(build(ids.subarray(0,4),i)), child=own(root.withSuffix(ids.subarray(4)));
      check(root.cueRouteJson()===child.cueRouteJson(),'fork changed route');
      vector(child.logits(q,16),logits);
      if (python!==undefined) {
        const ref=python.rows[i];
        near(s,ref.route.scale,0);
        vector(logits,ref.logits); vector(g.cue_gradient,ref.gradient); near(g.score.nll,ref.nll);
      }
      rows.push({route,logits,gradient:g.cue_gradient,nll:g.score.nll,polarity});
    }
    for (const bad of [()=>build(ids,5),()=>build(ids,0,3,3),()=>build(ids,0,11),()=>build(ids,false),
      ()=>build(ids,0,3,5,cap-1),()=>build(Uint32Array.of(11),0),()=>plain.logits(q,16,0)]) reject(bad);
    const midpoint_bits=midpointBits(M,fixture,samples);
    if(python!==undefined) check(JSON.stringify(midpoint_bits)===JSON.stringify(python.midpoint_bits),'Python midpoint bits');
    return {rows,cache_values:cap,midpoint_bits,python_bridge:python!==undefined};
  } finally { for (const obj of keep.reverse()) obj.free(); }
}
