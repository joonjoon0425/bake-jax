use std::rc::Rc;

use crate::primitive::{Primitive, map_primitive_into};
use crate::tensor::Tensor;
use crate::tensor::tracer::{Dual, LinearizeTracer, Tracer};
use crate::transform::context::InterpreterGuard;
use crate::transform::interpreter::Interpreter;
use crate::transform::record::RecordInterpreter;
use super::rule::*;

#[derive(Debug)]
pub struct LinearizeInterpreter { pub(crate) prev: Rc<Interpreter>, pub(crate) record: Rc<RecordInterpreter> }

pub(crate) fn process(op: Primitive<Tensor>, interpreter: Rc<LinearizeInterpreter> ) -> Tensor {
    let _guard = InterpreterGuard::new(interpreter.prev.clone());
    // pull up the tracers to linearize
    let op = map_primitive_into(op, |tensor: Tensor| {
        match tensor {
            Tensor::Concrete(_) => {
                Dual { primal: tensor, tangent: None }
            },
            Tensor::Traced(t) => {
                match &*t {
                    Tracer::Linearize(linear_t) => {
                        if Rc::ptr_eq(&interpreter, &linear_t.interpreter) {
                            linear_t.dual.clone()
                        } else {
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
    let record_interpreter = interpreter.record.clone();
    let dual = match op {
        Primitive::Add(lhs, rhs) => {
            add_linearize(record_interpreter, lhs, rhs)
        },
        Primitive::Sub(lhs, rhs) => {
            sub_linearize(record_interpreter, lhs, rhs)
        },
        Primitive::Mul(lhs, rhs) => {
            mul_linearize(record_interpreter, lhs, rhs)
        },
        Primitive::Neg(opr) => {
            neg_linearize(record_interpreter, opr)
        },
        Primitive::BroadcastInDim { operand, shape, broadcast_dimensions } => {
            broadcast_in_dim_linearize(record_interpreter, operand, shape, broadcast_dimensions)
        },
        Primitive::ReduceSum { operand, axes } => {
            reduce_sum_linearize(record_interpreter, operand, axes)
        }
    };

    if dual.tangent.is_none() { return dual.primal }

    let aval = dual.primal.aval();
    Tensor::Traced(Rc::new(Tracer::Linearize(LinearizeTracer::new(interpreter, dual, aval))))
}