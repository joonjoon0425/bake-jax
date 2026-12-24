use std::rc::Rc;

use crate::primitive::{Primitive, map_primitive_into};
use crate::tensor::Tensor;

pub(crate) fn process(op: Primitive<Tensor>) -> Tensor {
    // all tensors must be `Concrete`
    let op = map_primitive_into(op, |x: Tensor| match x { Tensor::Concrete(a) => a, _ => panic!("tracers should not be in eval") });
    match op {
        Primitive::Add(a, b) => Tensor::Concrete(Rc::new(Rc::unwrap_or_clone(a).add(Rc::unwrap_or_clone(b)))),
        Primitive::Sub(a, b) => Tensor::Concrete(Rc::new(Rc::unwrap_or_clone(a).sub(Rc::unwrap_or_clone(b)))),
        Primitive::Mul(a, b) => Tensor::Concrete(Rc::new(Rc::unwrap_or_clone(a).mul(Rc::unwrap_or_clone(b)))),
        Primitive::Neg(a) => Tensor::Concrete(Rc::new(Rc::unwrap_or_clone(a).neg())),
        Primitive::BroadcastInDim { operand, shape, broadcast_dimensions } => Tensor::Concrete(Rc::new(Rc::unwrap_or_clone(operand).broadcast_in_dim(shape, broadcast_dimensions))),
        Primitive::ReduceSum { operand, axes } => Tensor::Concrete(Rc::new(Rc::unwrap_or_clone(operand).reduce_sum(axes))),
    }
}