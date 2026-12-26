mod interpreter;
mod api;
mod rule;

pub(crate) use interpreter::{VmapInterpreter, process};

pub use api::vmap;