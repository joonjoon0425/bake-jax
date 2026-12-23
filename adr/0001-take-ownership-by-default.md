# 1. Take ownership by default in tensor operations

Date: 2026-12-24

## Status

Accepted

## Context

A `Tensor` is a cheap handle: `Tensor::Concrete(Rc<Array>)`, and the data inside `Array` is also behind an `Rc`. Cloning a tensor only raises a refcount. A buffer can be overwritten safely only when nobody else can see it, so the refcount has to be meaningful when it reaches the kernel.

Two problems led to this decision.

- **The refcount was never 1.** Every operation cloned its operands internally, even when called as `a + b`. The kernel always saw a shared buffer and could never tell whether it was safe to reuse.
- **Explicit `clone()` is noisy.** In `burn`, most operations only take `self`. A tensor received by reference needs a `clone()` before each use, for example before every `reshape`. I found this annoying.

## Decision

**Passing a tensor gives it away. Adding `&` borrows it.** The same rule applies everywhere.

| | Give away | Keep using `x` |
|---|---|---|
| Methods | `x.f()` | `(&x).f()` |
| Operators | `a + b` | `&a + &b`, or mixed: `a + &b` |

If `x` is already a `&Tensor`, `x.f()` just works. Neither `clone()` nor `(&x)` is needed.

To implement this:

- Tensor methods live in traits with a blanket impl over `Into<Tensor>`, so each method is written once and accepts both `Tensor` and `&Tensor`.

  ```rust
  pub trait TensorViewOps: Into<Tensor> + Sized {
      fn broadcast_in_dim(self, shape: Vec<usize>, broadcast_dimensions: Vec<usize>) -> Tensor {
          broadcast_in_dim(self.into(), shape, broadcast_dimensions)
      }
  }

  impl<T: Into<Tensor>> TensorViewOps for T {}
  ```

- Operators use the standard traits (`Add`, `Sub`, `Mul`, `Neg`), implemented for each combination of `Tensor` and `&Tensor` by a macro.
- `Primitive<Tensor>` is passed by value through `bind` and the interpreters.
- `Array` operations always take `self`. `Array` is internal, so it does not need a borrowing version.
- `eval` turns `Rc<Array>` into `Array` with `Rc::unwrap_or_clone`. If the outer `Rc` is shared, the inner one becomes shared too, so a kernel only has to check the refcount of the storage.

## Consequences

Good:

- In the kernel, the refcount of the storage is 1 only if nobody else can see the buffer. In-place reuse becomes possible.
- This also holds inside `jvp`, without extra code. The tracer is consumed together with the operation.
- Chained calls hand over each intermediate value automatically.

Measured storage refcounts in the kernel:

| Call | lhs, rhs |
|---|---|
| `&a + &b` | 2, 2 |
| `a + &b` | 1, 2 |
| `a + b` | 1, 1 |
| `a + b`, with a clone of `a` alive | 2, 1 |

Bad:

- `(&x).f()` is required in three places:
  - when `x` is used again later
  - for fields behind `&self`, as in `(&self.weight).f()`
  - for tensors captured by an `Fn` closure, such as the ones passed to `jvp`
- `&x.f()` means `&(x.f())`, so the parentheses are easy to get wrong.
- Users must import the traits to call the methods.

Forgetting to borrow is a compile error, not a silent copy.

Not changed by this decision:

- Kernels do not reuse buffers yet, and results are the same as before.
- When reuse is added, a refcount of 1 is not enough. A broadcasted view can be the only owner of its buffer while several elements share one value (stride 0), so axes with stride 0 and size larger than 1 must be rejected as well.

## Alternatives considered

- **`&self` methods.** The most convenient to call. But the caller keeps the tensor alive, so its buffer can never be reused.
- **`self` only, like `burn`.** Reuse is possible, but it needs `clone()` whenever a borrowed tensor is used.
- **Separate impls for `Tensor` and `&Tensor`.** Same usage as the chosen design, but every method is written twice.