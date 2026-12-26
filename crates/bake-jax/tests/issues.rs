//! This `issue` tests are the ones which LLM has found
//! - to make sure that I can find out the cause and explain the codes are how it works by myself I did the following
//!     - 1. LLMs does not give me the answer. Just the results. This is like a user giving an issue to me after finding out the bugs
//!     - 2. I find the cause, without help of LLMs. This is to learn from finding out.
//!     - 3. I fix the bug, without help of LLMs. This is to learn from fixing the bug.
//!     - 4. If I cannot fix the bug, I tell LLM how fix it, but not directly, only the bugs.

use bake_jax::prelude::*;
use bake_jax::transform::vmap;
use bake_jax::tree::InAxes;

/// # issue 1
/// - When calling `f` directly, it goes well
/// - But when calling it inside `jvp` and `vmap` or any other interpreters other than `eval`, it panics.
/// ## Cause
/// - The cause was `full_like`'s `match` when `Tensor` is `Tensor::Traced` enum.
/// - Unlike the `Tensor::Concrete` branch, `Tensor::Traced` calls `full` instead of `full_like`.
/// - `full_like` depends on the given `Tensor` but `full` depends on the `value`.
/// ## Fix
/// - Fixed `full_like` to get `ShapedArray` and `Tensor::Traced` branch to call `full_like`.
#[test]
fn issue_1 () {
    let f = |x: Tensor| {
        let c = Tensor::full_like(&x, 3);
        x + c
    };
    let x  = Tensor::from_vec(vec![1., 2.], vec![2]);
    let dx = Tensor::from_vec(vec![1., 1.], vec![2]);

    f(x.clone());                                 // [4.0, 5.0]
    jvp(f, x.clone(), dx);                        // panic
    vmap(f, InAxes::All(Some(0)))(x);            // panic
}