use std::rc::Rc;

use crate::transform::interpreter::{GLOBAL_INTERPRETER, Interpreter};

pub(crate) struct InterpreterGuard {
    prev: Rc<Interpreter>    
}

impl InterpreterGuard {
    pub fn new(next: Rc<Interpreter>) -> Self {
        let prev = GLOBAL_INTERPRETER.with(|p| p.replace(next));
        Self { prev }
    }
}

impl Drop for InterpreterGuard {
    fn drop(&mut self) {
        GLOBAL_INTERPRETER.with(|p| p.replace(self.prev.clone()));
    }
}