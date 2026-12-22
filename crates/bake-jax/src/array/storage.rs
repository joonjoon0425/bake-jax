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