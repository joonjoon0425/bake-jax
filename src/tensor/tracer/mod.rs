//! tracer
use crate::tensor::DType;
use crate::tensor::aval::ShapedArray;
use crate::transform::tracer_payload::TracerPayload;

/// tracer type
#[derive(Debug, Clone)]
pub struct Tracer {
    payload: TracerPayload,
    aval: ShapedArray,
}

impl Tracer {
    pub(crate) fn new(payload: TracerPayload, aval: ShapedArray) -> Self {
        Self { payload, aval }
    }

    pub(crate) fn payload(&self) -> &TracerPayload {
        &self.payload
    }
    
    pub(crate) fn aval(&self) -> ShapedArray { self.aval.clone() }

    pub(crate) fn shape(&self) -> &[usize] {
        &self.aval.shape
    }

    pub(crate) fn dtype(&self) -> DType {
        self.aval.dtype
    }
}