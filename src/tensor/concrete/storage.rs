//! data storage
//! - CPU: CpuStorage
//! - GPU: GpuStorage (later)

#[derive(Debug, Clone)]
pub enum Storage {
    Bool(Vec<bool>),
    I64(Vec<i64>),
    F64(Vec<f64>)
}