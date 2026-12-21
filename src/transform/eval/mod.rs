use std::rc::Rc;

use crate::ops::{Op, map_op};
use crate::tensor::Tensor;

pub(crate) fn process_op_eval(op: &Op<Tensor>) -> Tensor {
    // all tensors must be `Concrete`
    let op = map_op(op, |x: &Tensor| match x { Tensor::Concrete(a) => a.clone(), _ => panic!("tracers should not be in eval") });
    match op {
        Op::Add(a, b) => Tensor::Concrete(Rc::new(a.add(&b))),
        Op::Mul(a, b) => Tensor::Concrete(Rc::new(a.mul(&b))),
    }
}