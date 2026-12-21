// PassCoverage starts with a sticky error word. Each pass owns whole
// words after it, followed by inherited guards. Only live lanes retire.
fn coverage_words(count:u32)->u32 {
    return (count>>5u)+select(0u,1u,(count&31u)!=0u);
}
fn finish_visit(prefix:u32, id:u32) {
    let slot=1u+prefix+(id>>5u);
    let bit=1u<<(id&31u);
    let old=atomicAnd(&flags[slot],~bit);
    if ((old&bit)==0u) { atomicOr(&flags[0],INVALID_TENSOR_FLAG); }
}
