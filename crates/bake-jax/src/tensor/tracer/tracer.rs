//! tracer
use crate::tensor::DType;
use crate::tensor::aval::{AbstractValue, ShapedArray};

use super::linearize::LinearizeTracer;
use super::jvp::JvpTracer;
use super::record::RecordTracer;
use super::vmap::VmapTracer;

/// tracer type
#[derive(Debug, Clone)]
pub enum Tracer {
    Jvp(JvpTracer),
    Vmap(VmapTracer),
    Record(RecordTracer),
    Linearize(LinearizeTracer),
}

impl AbstractValue for Tracer {
    fn dtype(&self) -> DType {
        self.dtype()
    }

    fn shape(&self) -> &[usize] {
        self.shape()
    }
}

impl Tracer {
    pub(crate) fn aval(&self) -> ShapedArray { 
        match self {
            Tracer::Jvp(t) => t.aval(),
            Tracer::Vmap(t) => t.aval(),
            Tracer::Record(t) => t.aval(),
            Tracer::Linearize(t) => t.aval(),
        }    
    }

    pub(crate) fn shape(&self) -> &[usize] {
        match self {
            Tracer::Jvp(t) => t.shape(),
            Tracer::Vmap(t) => t.shape(),
            Tracer::Record(t) => t.shape(),
            Tracer::Linearize(t) => t.shape(),
        }  
    }

    pub(crate) fn dtype(&self) -> DType {
        match self {
            Tracer::Jvp(t) => t.dtype(),
            Tracer::Vmap(t) => t.dtype(),
            Tracer::Record(t) => t.dtype(),
            Tracer::Linearize(t) => t.dtype(),
        }  
    }
}