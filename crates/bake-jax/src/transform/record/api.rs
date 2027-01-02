use std::cell::RefCell;
use std::rc::Rc;

use crate::transform::context::InterpreterGuard;
use crate::transform::interpreter::Interpreter;
use crate::transform::record::RecordInterpreter;
use crate::transform::record::interpreter::IrBuilder;
use crate::tree::{Tree, tree_flatten};
use crate::ir::term::program::Program;

/// intermeditate representation record transformation
pub fn record<Input: Tree, Output: Tree, F: Fn(Input) -> Output>(f: F, input: Input) -> Program {
    // create new builder and interpreter
    let builder = RefCell::new(IrBuilder::new());
    let record_interpreter = Rc::new(RecordInterpreter { builder });
    let _guard = InterpreterGuard::new(Rc::new(Interpreter::Record(record_interpreter)));

    let (input_flattened, input_structure) = tree_flatten(input);
    // create new `Var`s for inputs
    let input_binders = 
}