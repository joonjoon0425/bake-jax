//! primitive operation enum
//! - custom operation implementation is possible via the `CustomOp` enum

use std::rc::Rc;

use crate::{array::Array, tensor::Tensor};

/// primitive operation
pub enum Op<T> {
    /// elementwise add
    Add(T, T),
    /// elementwise multiplication
    Mul(T, T),
}

impl Op<Tensor> {
    pub(crate) fn tensor_to_array(&self) -> Op<Rc<Array>> {
        match self {
            Op::Add(a, b) => { Op::Add(tensor_to_array_panic(a), tensor_to_array_panic(b)) },
            Op::Mul(a, b) => { Op::Mul(tensor_to_array_panic(a), tensor_to_array_panic(b)) }
        }
    }
}

pub(crate) fn tensor_to_array_panic(tensor: &Tensor) -> Rc<Array> {
    match tensor {
        Tensor::Concrete(a) => a.clone(),
        _ => panic!("tensor_to_array_panic: got traced tensor"),
    }
}