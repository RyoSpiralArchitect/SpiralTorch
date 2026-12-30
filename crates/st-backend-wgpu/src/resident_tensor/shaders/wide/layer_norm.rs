// Reduce compiler expansion of rounded_add in the deep LayerNorm call
// graph. The three dependent steps are still evaluated in their original order.
concat! {
    include_str!("parts.wgsl"),
    "\n",
    include_str!("sum_loop.wgsl"),
    "\n",
    include_str!("arithmetic.wgsl"),
    "\n",
    include_str!("expand_loop.wgsl"),
    "\n",
    include_str!("products.wgsl"),
}
