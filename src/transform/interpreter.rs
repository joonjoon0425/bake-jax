//! interpreter for transformations

use std::rc::Rc;

use crate::primitive::Primitive;
use crate::tensor::Tensor;
use crate::transform::jvp::JvpInterpreter;
use crate::transform::{eval, jvp};

/// interpreter enum
#[derive(Debug, Clone)]
pub enum Interpreter {
    /// evaluation interpreter
    Eval,
    /// jacobian-vector product interpreter
    Jvp(Rc<JvpInterpreter>)
}

impl Interpreter {
    /// process operation
    pub fn process_op(&self, op: &Primitive<Tensor>) -> Tensor {
        match self {
            Interpreter::Eval => eval::process(op),
            Interpreter::Jvp(interpreter) => jvp::process(op, interpreter.clone())
        }
    }
}
