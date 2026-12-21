//! tracer
use crate::tensor::r#abstract::AbstractArray;
use crate::transform::interpreter::TracerPayload;

/// tracer type
#[derive(Debug, Clone)]
pub struct Tracer {
    payload: TracerPayload,
    aval: AbstractArray,
}

impl Tracer {
    pub(crate) fn new(payload: TracerPayload, aval: AbstractArray) -> Self {
        Self { payload, aval }
    }

    pub(crate) fn payload(&self) -> &TracerPayload {
        &self.payload
    }
    
    pub(crate) fn aval(&self) -> AbstractArray { self.aval.clone() }

    pub(crate) fn shape(&self) -> &[usize] {
        &self.aval.shape
    }
}