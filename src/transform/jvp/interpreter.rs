use std::rc::Rc;

use crate::ops::{Op, map_op};
use crate::tensor::Tensor;
use crate::tensor::tracer::Tracer;
use crate::transform::guard::InterpreterGuard;
use crate::transform::interpreter::{Interpreter, TracerPayload};

#[derive(Debug)]
pub struct JvpInterpreter { pub(crate) prev: Rc<Interpreter> }

pub(crate) fn process_op_jvp(op: &Op<Tensor>, interpreter: Rc<JvpInterpreter>) -> Tensor {
    let _guard = InterpreterGuard::new(interpreter.prev.clone());
    // pull up the tracers to jvp
    // - zero tangent for constant values
    // - zero tangent for jvp tracers other than current one
    let op = map_op(op, |t: &Tensor| {
        match t {
            // zero tangent for constant values
            Tensor::Concrete(_) => (t.clone(), None),
            Tensor::Traced(a) => {
                match a.payload() {
                    TracerPayload::Jvp { primal, tangent, interpreter: other } => {
                        if Rc::ptr_eq(&interpreter, other) {
                            (primal.clone(), tangent.clone())
                        } else {
                            // zero tangent for jvp tracers other than current one
                            (t.clone(), None)
                        }
                    },
                    _ => (t.clone(), None)
                }
            }
        }
    });
    match op {
        Op::Add((a_p, a_t), (b_p, b_t)) => {
            let aval = a_p.aval();
            let primal = a_p + b_p;
            let tangent = match (a_t, b_t) {
                (Some(a_t), Some(b_t)) => Some(a_t + b_t),
                (None, Some(b_t)) => Some(b_t),
                (Some(a_t), None) => Some(a_t),
                (None, None) => None,
            };
            let payload = TracerPayload::Jvp { interpreter, primal, tangent };
            Tensor::Traced(Rc::new(Tracer::new(payload, aval)))
        },
        Op::Mul((a_p, a_t), (b_p, b_t)) => {
            let aval = a_p.aval();
            let primal = &a_p * &b_p;
            let tangent = match (a_t, b_t) {
                (Some(a_t), Some(b_t)) => Some(a_t * b_p + a_p * b_t),
                (Some(a_t), None) => Some(a_t * b_p),
                (None, Some(b_t)) => Some(a_p * b_t),
                (None, None) => None,
            };
            let payload = TracerPayload::Jvp { interpreter, primal, tangent };
            Tensor::Traced(Rc::new(Tracer::new(payload, aval)))
        }
    }
}
