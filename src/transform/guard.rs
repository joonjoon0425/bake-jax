use std::rc::Rc;

use crate::transform::interpreter::{GLOBAL_INTERPRETER, Interpreter};

pub(crate) struct InterpreterGuard {
    saved: Rc<Interpreter>    
}

impl InterpreterGuard {
    pub fn new(next: Rc<Interpreter>) -> Self {
        let saved = GLOBAL_INTERPRETER.with(|p| p.replace(next));
        Self { saved }
    }
}

impl Drop for InterpreterGuard {
    fn drop(&mut self) {
        GLOBAL_INTERPRETER.with(|p| p.replace(self.saved.clone()));
    }
}