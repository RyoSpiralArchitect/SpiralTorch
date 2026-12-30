#[path = "support/wide_rounding.rs"]
mod support;

#[path = "support/wide_components.rs"]
mod components;

#[test]
#[ignore = "explicit same-adapter arithmetic comparison"]
fn layer_norm_wide_components_match_unrolled_bits() {
    assert_eq!(
        std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref(),
        Ok("1"),
        "set SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS=1 for the explicit GPU comparison"
    );
    let (runtime, _) =
        st_backend_wgpu::runtime::ensure_default_runtime_blocking("wide.components.test").unwrap();
    assert!(matches!(
        runtime.adapter_info().device_type,
        wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
    ));
    let report = pollster::block_on(components::run(runtime)).unwrap();
    println!("{report}");
    assert_eq!(report["cases"], 69);
    assert_eq!(report["compared_words"], 966);
    assert_eq!(report["passed"], true);
}

#[test]
fn retained_wide_components_round_like_the_integer_oracle() {
    if std::env::var("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS").as_deref() != Ok("1") {
        return;
    }
    let (runtime, _) =
        st_backend_wgpu::runtime::ensure_default_runtime_blocking("wide.rounding.test").unwrap();
    let report = pollster::block_on(support::run(runtime)).unwrap();
    println!("{report}");
    assert_eq!(report["passed"], true);
    assert_eq!(report["attention"].as_array().unwrap().len(), 12);
}
