use crate::array::odometer::Odometer;

pub fn bin_op_kernel<T: Copy, U>(dst: &mut [U], lhs: &[T], rhs: &[T], lhs_odo: Odometer, rhs_odo: Odometer, f: impl Fn(T, T) -> U) {
    for (d, (lhs_idx, rhs_idx)) in dst.iter_mut().zip(lhs_odo.iter().zip(rhs_odo.iter())) {
        *d = f(lhs[lhs_idx], rhs[rhs_idx]);
    }
}

#[allow(unused)]
pub fn bin_op_inplace_kernel<T: Copy>(lhs: &mut [T], rhs: &[T], lhs_odo: Odometer, rhs_odo: Odometer, f: impl Fn(T, T) -> T) {
    for (lhs_idx, rhs_idx) in lhs_odo.iter().zip(rhs_odo.iter()) {
        lhs[lhs_idx] = f(lhs[lhs_idx], rhs[rhs_idx]);
    }
}

pub fn unary_op_kernel<T: Copy, U>(dst: &mut [U], src: &[T], src_odo: Odometer, f: impl Fn(T) -> U) {
    for (d, src_idx) in dst.iter_mut().zip(src_odo.iter()) {
        *d = f(src[src_idx]);
    }
}

#[allow(unused)]
pub fn unary_op_inplace_kernel<T: Copy>(src: &mut [T], src_odo: Odometer, f: impl Fn(T) -> T) {
    for idx in src_odo.iter() {
        src[idx] = f(src[idx])
    }
}