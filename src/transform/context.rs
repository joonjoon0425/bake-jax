use std::{cell::RefCell, rc::Rc};

use crate::transform::interpreter::Interpreter;

thread_local! {
    /// global interpreter
    pub(crate) static CURRENT_INTERPRETER: RefCell<Rc<Interpreter>> = RefCell::new(Rc::new(Interpreter::Eval));
}

pub(crate) fn current_interpreter() -> Rc<Interpreter> { CURRENT_INTERPRETER.with(|i| i.clone().into_inner()) }

pub(crate) struct InterpreterGuard {
    saved: Rc<Interpreter>    
}

impl InterpreterGuard {
    pub fn new(next: Rc<Interpreter>) -> Self {
        let saved = CURRENT_INTERPRETER.with(|p| p.replace(next));
        Self { saved }
    }
}

impl Drop for InterpreterGuard {
    fn drop(&mut self) {
        CURRENT_INTERPRETER.with(|p| p.replace(self.saved.clone()));
    }
}