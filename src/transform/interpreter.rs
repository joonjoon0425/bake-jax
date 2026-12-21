//! interpreter for transformations

use std::cell::RefCell;
use std::rc::Rc;

use crate::ops::Op;
use crate::tensor::Tensor;
use crate::transform::jvp::JvpInterpreter;
use crate::transform::{eval, jvp};

thread_local! {
    /// global interpreter
    pub(crate) static GLOBAL_INTERPRETER: RefCell<Rc<Interpreter>> = RefCell::new(Rc::new(Interpreter::Eval));
}

pub(crate) fn get_global_interpreter() -> Rc<Interpreter> { GLOBAL_INTERPRETER.with(|i| i.clone().into_inner()) }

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
    pub fn process_op(&self, op: &Op<Tensor>) -> Tensor {
        match self {
            Interpreter::Eval => eval::process_op_eval(op),
            Interpreter::Jvp(interpreter) => jvp::process_op_jvp(op, interpreter.clone())
        }
    }
}

/// payloads of tracers for corresponding interpreter
#[derive(Debug, Clone)]
pub enum TracerPayload {
    /// evaluation interpreter payload
    Eval,
    /// jacobian-vector product interpreter payload
    Jvp {
        /// jacobin-vector product interpreter
        interpreter: Rc<JvpInterpreter>,
        /// primal (x of $\Delta f (x) v$)
        primal: Tensor,
        /// tangent (v of $\Delta f (x) v$)
        tangent: Option<Tensor>
    }
}