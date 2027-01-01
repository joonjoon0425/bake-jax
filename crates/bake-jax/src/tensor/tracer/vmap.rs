use std::rc::Rc;

use crate::tensor::aval::ShapedArray;
use crate::tensor::{DType, Tensor};
use crate::transform::vmap::VmapInterpreter;

/// vector batching tracer
#[derive(Debug, Clone)]
pub struct VmapTracer {
    /// vmap interpreter
    pub interpreter: Rc<VmapInterpreter>,
    /// batched value
    pub batched: Tensor,
    /// batch dimension
    pub batch_dim: Option<usize>,
    /// abstract value
    aval: ShapedArray
}

impl VmapTracer {
    pub fn new(interpreter: Rc<VmapInterpreter>, batched: Tensor, batch_dim: Option<usize>, aval: ShapedArray) -> Self {
        Self { interpreter, batch_dim, batched, aval }
    }

    pub fn aval(&self) -> ShapedArray { self.aval.clone() }

    pub fn shape(&self) -> &[usize] { &self.aval.shape }

    pub fn dtype(&self) -> DType { self.aval.dtype }
}