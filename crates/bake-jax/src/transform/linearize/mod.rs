mod interpreter;
mod api;
mod rule;

pub(crate) use interpreter::{LinearizeInterpreter, process};

pub use api::linearize;