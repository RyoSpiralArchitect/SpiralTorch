// Keep the existing ordered, unrolled operations outside LayerNorm.
// The wide-rounding integration fixture consumes this same assembly.
concat! {
    include_str!("parts.wgsl"),
    "\n",
    include_str!("sum.wgsl"),
    "\n",
    include_str!("arithmetic.wgsl"),
    "\n",
    include_str!("expand.wgsl"),
    "\n",
    include_str!("products.wgsl"),
}
