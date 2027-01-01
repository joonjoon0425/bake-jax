//! reduction kernel
use crate::array::odometer::Odometer;

/// (running, value)
pub fn reduce_kernel<T: Copy, U: Copy>(dst: &mut[U], src: &[T], src_odo: Odometer, reduction_odo: Odometer, reduce_f: impl Fn(U, T) -> U) {
    for (src_idx, dst_idx) in src_odo.iter().zip(reduction_odo.iter()) {
        dst[dst_idx] = reduce_f(dst[dst_idx], src[src_idx]);
    }
}