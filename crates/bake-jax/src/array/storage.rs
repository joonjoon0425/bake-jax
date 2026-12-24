//! data storage
//! - CPU: CpuStorage
//! - GPU: GpuStorage (later)

use std::rc::Rc;

#[derive(Debug, Clone)]
pub enum Storage {
    Bool(Rc<Vec<bool>>),
    I64(Rc<Vec<i64>>),
    F64(Rc<Vec<f64>>)
}

impl Storage {
    pub fn len(&self) -> usize {
        match self {
            Storage::Bool(a) => a.len(),
            Storage::I64(a) => a.len(),
            Storage::F64(a) => a.len(),
        }
    }
}