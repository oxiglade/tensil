include!("../../tests/tensor_ops.rs");

#[no_mangle]
pub extern "C" fn verify() {
    let device = tensil::Device::Scalar;
    computed_matmul(device).unwrap();
    cache_rows(device).unwrap();
    tensor_constants(device).unwrap();
}
