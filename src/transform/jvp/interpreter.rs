use std::rc::Rc;

use crate::primitive::{Primitive, map_primitive_to};
use crate::tensor::Tensor;
use crate::tensor::tracer::Tracer;
use crate::transform::context::InterpreterGuard;
use crate::transform::interpreter::Interpreter;
use crate::transform::jvp::derivative::{add_deriv, broadcast_in_dim_deriv, mul_deriv, neg_deriv, sub_deriv};
use crate::transform::tracer_payload::{Dual, TracerPayload};

#[derive(Debug)]
pub struct JvpInterpreter { pub(crate) prev: Rc<Interpreter> }

pub(crate) fn process(op: &Primitive<Tensor>, interpreter: Rc<JvpInterpreter>) -> Tensor {
    let _guard = InterpreterGuard::new(interpreter.prev.clone());
    // pull up the tracers to jvp
    // - zero tangent for constant values
    // - zero tangent for jvp tracers other than current one
    let op = map_primitive_to(op, |t: &Tensor| {
        match t {
            // zero tangent for constant values
            Tensor::Concrete(_) => Dual { primal: t.clone(), tangent: None },
            Tensor::Traced(a) => {
                match a.payload() {
                    TracerPayload::Jvp { dual: Dual { primal, tangent }, interpreter: other } => {
                        if Rc::ptr_eq(&interpreter, other) {
                            Dual { primal: primal.clone(), tangent: tangent.clone() }
                        } else {
                            // zero tangent for jvp tracers other than current one
                            Dual { primal: t.clone(), tangent: None }
                        }
                    },
                }
            }
        }
    });
    let dual = match op {
        Primitive::Add(a_dual, b_dual) => {
            add_deriv(a_dual, b_dual)
        },
        Primitive::Sub(a_dual, b_dual) => {
            sub_deriv(a_dual, b_dual)
        },
        Primitive::Mul(a_dual, b_dual) => {
            mul_deriv(a_dual, b_dual)
        },
        Primitive::Neg(a_dual) => {
            neg_deriv(a_dual)
        },
        Primitive::BroadcastInDim { operand, shape, broadcast_dimensions } => {
            broadcast_in_dim_deriv(operand, shape, broadcast_dimensions)
        }
    };
    let aval = dual.primal.aval();
    let payload = TracerPayload::Jvp { interpreter, dual };
    Tensor::Traced(Rc::new(Tracer::new(payload, aval)))
}
