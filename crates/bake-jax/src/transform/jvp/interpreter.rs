use std::rc::Rc;

use crate::primitive::{Primitive, map_primitive_into};
use crate::tensor::Tensor;
use crate::tensor::tracer::{JvpTracer, Tracer};
use crate::tensor::tracer::Dual;
use crate::transform::context::InterpreterGuard;
use crate::transform::interpreter::Interpreter;
use crate::transform::jvp::rule::*;

#[derive(Debug)]
pub struct JvpInterpreter { pub(crate) prev: Rc<Interpreter> }

pub(crate) fn process(op: Primitive<Tensor>, interpreter: Rc<JvpInterpreter>) -> Tensor {
    let _guard = InterpreterGuard::new(interpreter.prev.clone());
    // pull up the tracers to jvp
    // - zero tangent for constant values
    // - zero tangent for jvp tracers other than current one
    let op = map_primitive_into(op, |tensor: Tensor| {
        match tensor {
            // zero tangent for constant values
            Tensor::Concrete(_) => Dual { primal: tensor, tangent: None },
            Tensor::Traced(t) => {
                match &*t {
                    Tracer::Jvp(jvp_t) => {
                        if Rc::ptr_eq(&interpreter, &jvp_t.interpreter) {
                            jvp_t.dual.clone()
                        } else {
                            // zero tangent for jvp tracers other than current one
                            Dual { primal: Tensor::Traced(t), tangent: None }
                        }
                    },
                    _ => {
                        Dual { primal: Tensor::Traced(t), tangent: None }
                    }
                }
            }
        }
    });
    let dual = match op {
        Primitive::Add(a_dual, b_dual) => {
            add_jvp(a_dual, b_dual)
        },
        Primitive::Sub(a_dual, b_dual) => {
            sub_jvp(a_dual, b_dual)
        },
        Primitive::Mul(a_dual, b_dual) => {
            mul_jvp(a_dual, b_dual)
        },
        Primitive::Neg(a_dual) => {
            neg_jvp(a_dual)
        },
        Primitive::BroadcastInDim { operand, shape, broadcast_dimensions } => {
            broadcast_in_dim_jvp(operand, shape, broadcast_dimensions)
        },
        Primitive::ReduceSum { operand, axes } => {
            reduce_sum_jvp(operand, axes)
        }
    };

    if dual.tangent.is_none() { return dual.primal; }
    
    let aval = dual.primal.aval();
    Tensor::Traced(Rc::new(Tracer::Jvp(JvpTracer::new(interpreter, dual, aval))))
}
