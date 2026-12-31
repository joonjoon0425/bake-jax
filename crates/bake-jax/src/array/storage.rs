//! data storage
//! - CPU: CpuStorage
//! - GPU: GpuStorage (later)

#[derive(Debug, Clone)]
pub enum Storage {
    Bool(Vec<bool>),
    I64(Vec<i64>),
    F64(Vec<f64>)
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