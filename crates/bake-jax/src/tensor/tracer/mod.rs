//! tracer
use crate::tensor::DType;
use crate::tensor::aval::{AbstractValue, ShapedArray};
use crate::transform::payload::TracerPayload;

/// tracer type
#[derive(Debug, Clone)]
pub struct Tracer {
    pub(crate) payload: TracerPayload,
    aval: ShapedArray,
}

impl AbstractValue for Tracer {
    fn dtype(&self) -> DType {
        self.aval.dtype
    }

    fn shape(&self) -> &[usize] {
        &self.aval.shape
    }
}

impl Tracer {
    pub(crate) fn new(payload: TracerPayload, aval: ShapedArray) -> Self {
        Self { payload, aval }
    }
    
    pub(crate) fn aval(&self) -> ShapedArray { self.aval.clone() }

    pub(crate) fn shape(&self) -> &[usize] {
        &self.aval.shape
    }

    pub(crate) fn dtype(&self) -> DType {
        self.aval.dtype
    }
}