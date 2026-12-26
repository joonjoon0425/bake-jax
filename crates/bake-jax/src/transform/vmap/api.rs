use std::rc::Rc;

use crate::tensor::{Tensor, TensorViewOps};
use crate::tensor::aval::ShapedArray;
use crate::tensor::tracer::Tracer;
use crate::transform::context::{InterpreterGuard, current_interpreter};
use crate::transform::interpreter::Interpreter;
use crate::transform::payload::TracerPayload;
use crate::transform::vmap::VmapInterpreter;
// use crate::tree::Tree;

/// vector mapping transformation
pub fn vmap/*<Input: Tree, Output: Tree, F: Fn(Input) -> Output>*/
<F: Fn(Tensor) -> Tensor>
(f: F, in_axes: usize) -> impl Fn(Tensor) -> Tensor {
    assert_eq!(in_axes, 0, "vmap: currently, only the batch dimension on first axis is supported. expected 0, got {}", in_axes);
    move |input: Tensor| {
        // get the current interpreter
        let current = current_interpreter();
        let batch_size = input.shape()[in_axes];
        let vmap_interpreter = Rc::new(VmapInterpreter { prev: current, batch_size });
        let interpreter = Rc::new(Interpreter::Vmap(vmap_interpreter.clone()));

        let guard = InterpreterGuard::new(interpreter);

        let shape = input.shape().iter().skip(1).copied().collect();
        let dtype = input.dtype();
        let aval = ShapedArray { shape, dtype };
        let tracer = Tensor::Traced(
            Rc::new(
                Tracer::new(
                    TracerPayload::Vmap { interpreter: vmap_interpreter.clone(), batched: input, batch_dim: Some(in_axes) },
                    aval
                )
            )
        );

        let output = f(tracer);

        drop(guard);

        match output {
            Tensor::Concrete(a) => {
                let tensor = Tensor::Concrete(a);
                broadcast_front(tensor, batch_size)
            },
            Tensor::Traced(t) => {
                match &t.payload {
                    TracerPayload::Vmap { interpreter: other, batched, batch_dim } => {
                        if Rc::ptr_eq(&vmap_interpreter, other) {
                            match batch_dim {
                                Some(_) => batched.clone(),
                                None => broadcast_front(batched.clone(), batch_size)
                            }
                        } else {
                            let tensor = Tensor::Traced(t.clone());
                            broadcast_front(tensor, batch_size)
                        }
                    },
                    _ => {
                        let tensor = Tensor::Traced(t.clone());
                        broadcast_front(tensor, batch_size)
                    }
                }
            }
        }
        
    }
}

fn broadcast_front(tensor: Tensor, batch_size: usize) -> Tensor {
    let shape = tensor.shape().to_vec();
    let broadcast_dimensions = (0..shape.len()).map(|u| u + 1).collect();
    tensor.broadcast_in_dim([vec![batch_size], shape].concat(), broadcast_dimensions)
}

#[cfg(test)]
mod claude_tests {
//! tests for `vmap`
//! - vmap(f)(xs) == stack([f(xs[0]), f(xs[1]), ...])
//! - batch size and element shape are all different, so that misplaced axes do not pass by chance

    use std::panic::{catch_unwind, AssertUnwindSafe};

    use crate::array::storage::Storage;
    use crate::tensor::{Tensor, TensorReductionOps, TensorViewOps};
    use crate::transform::context::current_interpreter;
    use crate::transform::interpreter::Interpreter;
    use crate::transform::{jvp, vmap};

    fn t(data: &[f64], shape: &[usize]) -> Tensor { Tensor::from_vec(data.to_vec(), shape.to_vec()) }

    /// 1, 2, 3, ...
    fn arange(shape: &[usize]) -> Tensor {
        let n = shape.iter().product::<usize>();
        t(&(1..=n).map(|v| v as f64).collect::<Vec<_>>(), shape)
    }

    /// row-major values of a concrete tensor (views included)
    fn values(x: &Tensor) -> Vec<f64> {
        let Tensor::Concrete(a) = x else { panic!("expected concrete tensor, got tracer") };
        match &a.contiguous().storage {
            Storage::F64(v) => v.to_vec(),
            other => panic!("expected f64 storage, got {other:?}"),
        }
    }

    fn assert_tensor(output: &Tensor, ans: &Tensor) {
        assert_eq!(output.shape(), ans.shape(), "shape mismatch");
        assert_eq!(values(output), values(ans));
    }

    /// 하나씩 계산해서 쌓은 것과 비교
    fn assert_matches_loop(name: &str, f: impl Fn(Tensor) -> Tensor, xs: &Tensor) {
        let (batch, elem) = (xs.shape()[0], xs.shape()[1..].to_vec());
        let outs: Vec<Tensor> = values(xs).chunks(elem.iter().product()).map(|x| f(t(x, &elem))).collect();
        let shape = [vec![batch], outs[0].shape().to_vec()].concat();
        let stacked: Vec<f64> = outs.iter().flat_map(values).collect();

        let output = vmap(f, 0)(xs.clone());
        assert_eq!(output.shape(), &shape[..], "{name}: shape mismatch");
        assert_eq!(values(&output), stacked, "{name}");
    }

    #[test]
    fn matches_loop() {
        let xs = arange(&[3, 2, 4]);
        let w = &arange(&[2, 4]);
        // 묶인 것끼리, 안 묶인 것이 왼쪽 / 오른쪽
        assert_matches_loop("x + x", |x| &x + &x, &xs);
        assert_matches_loop("x + w", |x| x + w, &xs);
        assert_matches_loop("w - x", |x| w - x, &xs);
        assert_matches_loop("x * w", |x| x * w, &xs);
        assert_matches_loop("-x", |x| -x, &xs);
        assert_matches_loop("reduce_sum [0]", |x| x.reduce_sum(vec![0]), &xs);
        assert_matches_loop("reduce_sum [1]", |x| x.reduce_sum(vec![1]), &xs);
        assert_matches_loop("reduce_sum [0, 1]", |x| x.reduce_sum(vec![0, 1]), &xs);
        assert_matches_loop("broadcast, new axis in front", |x| x.broadcast_in_dim(vec![5, 2, 4], vec![1, 2]), &xs);
        assert_matches_loop("broadcast, new axis in the middle", |x| x.broadcast_in_dim(vec![2, 5, 4], vec![0, 2]), &xs);
        // 여러 연산, 상수끼리의 연산이 섞임
        assert_matches_loop("sum((x * w - (w + w))^2)", |x| { let y = x * w - (w + w); (&y * &y).reduce_sum(vec![0, 1]) }, &xs);
        // 원소가 스칼라
        assert_matches_loop("scalar element", |x| (&x * &x).broadcast_in_dim(vec![2], vec![]) + t(&[10.0, 20.0], &[2]), &arange(&[3]));
        // 입력을 그대로, 입력과 상관없는 상수
        assert_matches_loop("identity", |x| x, &xs);
        assert_matches_loop("constant", |_| w.clone(), &xs);
        assert_matches_loop("constant op", |_| w + w, &xs);
    }

    /// 함수 안에서는 배치 축이 보이지 않음
    #[test]
    fn hides_batch_axis() {
        let f = |x: Tensor| {
            assert_eq!(x.shape(), &[2, 4]);
            let y = &x + &x;
            assert_eq!(y.shape(), &[2, 4]);
            let y = y.reduce_sum(vec![0]);
            assert_eq!(y.shape(), &[4]);
            y
        };
        assert_eq!(vmap(f, 0)(arange(&[3, 2, 4])).shape(), &[3, 4]);
    }

    /// 중첩: 모든 짝의 곱 a[i] * b[j]
    #[test]
    fn nested() {
        let (a, b) = (t(&[1.0, 2.0, 3.0], &[3]), t(&[1.0, 10.0], &[2]));
        let output = vmap(|a: Tensor| vmap(|b: Tensor| &a * b, 0)(b.clone()), 0)(a);
        assert_tensor(&output, &t(&[1.0, 10.0, 2.0, 20.0, 3.0, 30.0], &[3, 2]));
    }

    /// f(x) = sum(x * x * w), df = sum(2 x w dx): vmap(jvp)와 jvp(vmap)이 같음
    #[test]
    fn with_jvp() {
        let w = &t(&[1.0, 10.0], &[2]);
        let f = |x: Tensor| (&x * &x * w).reduce_sum(vec![0]);
        let xs = arange(&[3, 2]);
        let ones = |shape: &[usize]| t(&vec![1.0; shape.iter().product()], shape);
        let ans = t(&[42.0, 86.0, 130.0], &[3]);

        assert_tensor(&vmap(|x: Tensor| jvp(f, x, ones(&[2])).1, 0)(xs.clone()), &ans);
        let (y, dy) = jvp(vmap(f, 0), xs, ones(&[3, 2]));
        assert_tensor(&y, &t(&[41.0, 169.0, 385.0], &[3]));
        assert_tensor(&dy, &ans);
    }

    #[test]
    fn invalid() {
        let panics = |f: &dyn Fn() -> Tensor| catch_unwind(AssertUnwindSafe(f)).is_err();
        // 스칼라에는 묶을 축이 없음
        assert!(panics(&|| vmap(|x: Tensor| x, 0)(t(&[1.0], &[]))));
        // 원소의 shape이 다르면 vmap 안에서도 에러: [2] + [1]
        assert!(panics(&|| vmap(|x: Tensor| x + t(&[1.0], &[1]), 0)(arange(&[3, 2]))));
        // panic이 난 뒤에도 인터프리터는 원래대로
        assert!(matches!(&*current_interpreter(), Interpreter::Eval));
    }
}