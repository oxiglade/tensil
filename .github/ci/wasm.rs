include!("../../tests/tensor_ops.rs");

#[no_mangle]
pub extern "C" fn verify() {
    let device = tensil::Device::Scalar;
    computed_matmul(device).unwrap();
    cache_rows(device).unwrap();
    tensor_constants(device).unwrap();
    append_rows(device).unwrap();
    causal_attention(device).unwrap();
    shaped_window_mask(device).unwrap();
    shaped_cross_attention(device).unwrap();
    shaped_group_norm(device).unwrap();
    shaped_upsample_conv(device).unwrap();
}
