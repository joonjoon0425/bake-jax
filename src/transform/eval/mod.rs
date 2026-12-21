use std::rc::Rc;

use crate::primitive::{Primitive, map_primitive};
use crate::tensor::Tensor;

pub(crate) fn process(op: &Primitive<Tensor>) -> Tensor {
    // all tensors must be `Concrete`
    let op = map_primitive(op, |x: &Tensor| match x { Tensor::Concrete(a) => a.clone(), _ => panic!("tracers should not be in eval") });
    match op {
        Primitive::Add(a, b) => Tensor::Concrete(Rc::new(a.add(&b))),
        Primitive::Sub(a, b) => Tensor::Concrete(Rc::new(a.sub(&b))),
        Primitive::Mul(a, b) => Tensor::Concrete(Rc::new(a.mul(&b))),
        Primitive::Neg(a) => Tensor::Concrete(Rc::new(a.neg())),
    }
}