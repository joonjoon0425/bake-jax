//! tracer
use std::rc::Rc;
use crate::shaped_array::ShapedArray;
use crate::transform::interpreter::Interpreter;

/// tracer type
#[derive(Debug, Clone)]
pub struct Tracer {
    pub(crate) interpreter: Rc<Interpreter>,
    pub(crate) shaped_array: ShapedArray,
}