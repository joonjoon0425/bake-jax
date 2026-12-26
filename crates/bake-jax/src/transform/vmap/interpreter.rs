use std::rc::Rc;
use crate::primitive::{Primitive, map_primitive_into};
use crate::tensor::Tensor;
use crate::tensor::aval::ShapedArray;
use crate::tensor::tracer::Tracer;
use crate::transform::context::InterpreterGuard;
use crate::transform::interpreter::Interpreter;
use crate::transform::payload::TracerPayload;
use crate::transform::vmap::rule::*;


#[derive(Debug)]
pub struct VmapInterpreter { pub(crate) prev: Rc<Interpreter>, pub(crate) batch_size: usize }

pub(crate) fn process(op: Primitive<Tensor>, interpreter: Rc<VmapInterpreter>) -> Tensor {
    let _guard = InterpreterGuard::new(interpreter.prev.clone());
    // pull up the tracers to vmap
    // - no batch dim for constant values
    // - no batch dim for vmap tracers other than current one
    let op = map_primitive_into(op, |t: Tensor| {
        match t {
            Tensor::Concrete(_) => (t, None),
            Tensor::Traced(a) => {
                match &a.payload {
                    TracerPayload::Vmap { interpreter: other, batched, batch_dim } => {
                        if Rc::ptr_eq(&interpreter, other) {
                            (batched.clone(), batch_dim.clone())
                        } else {
                            (Tensor::Traced(a), None)
                        }
                    },
                    _ => {
                        (Tensor::Traced(a), None)
                    }
                }
            }
        }
    });

    let batch_size = interpreter.batch_size;

    let (batched, batch_dim) = match op {
        Primitive::Add(lhs, rhs) => {
            add_vmap(batch_size, lhs, rhs)
        },
        Primitive::Mul(lhs, rhs) => {
            mul_vmap(batch_size, lhs, rhs)
        },
        Primitive::Sub(lhs, rhs) => {
            sub_vmap(batch_size, lhs, rhs)
        },
        Primitive::Neg(operand) => {
            neg_vmap(batch_size, operand)
        },
        Primitive::BroadcastInDim { operand, shape, broadcast_dimensions } => {
            broadcast_in_dim_vmap(batch_size, operand, shape, broadcast_dimensions)
        },
        Primitive::ReduceSum { operand, axes } => {
            reduce_sum_vmap(batch_size, operand, axes)
        }
    };
    // only when batch dim is not `None`
    let shape = match batch_dim {
        Some(_) =>  batched.shape().iter().skip(1).cloned().collect(),
        None => batched.shape().to_vec(),
    };

    if batch_dim.is_none() { return batched; }
    
    let dtype = batched.dtype();
    let aval = ShapedArray { shape, dtype };
    let payload = TracerPayload::Vmap { interpreter, batched, batch_dim };
    Tensor::Traced(Rc::new(Tracer::new(payload, aval)))
}