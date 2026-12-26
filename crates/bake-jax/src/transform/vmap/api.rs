use std::rc::Rc;

use crate::tensor::{Tensor, TensorViewOps};
use crate::tensor::aval::ShapedArray;
use crate::tensor::tracer::Tracer;
use crate::transform::context::{InterpreterGuard, current_interpreter};
use crate::transform::interpreter::Interpreter;
use crate::transform::payload::TracerPayload;
use crate::transform::vmap::VmapInterpreter;
use crate::tree::*;

/// vector mapping transformation
pub fn vmap<Input: Tree, Output: Tree, F: Fn(Input) -> Output>(f: F, in_axes: InAxes<Input>) -> impl Fn(Input) -> Output {
    move |input: Input| {
        let (flattened_input, input_structure) = tree_flatten(input);
        let flattened_axes = tree_flatten_axes(&input_structure, &in_axes);
        let mut flattened_tracer = Vec::with_capacity(flattened_input.len());

        let mut batch_size = None;
        // get the batch size
        for (input, in_axes) in flattened_input.iter().zip(flattened_axes.iter()) {
            assert!(in_axes.map_or(true, |in_axes| in_axes == 0), "vmap: `in_axes` only support None or 0 batch dim currently");
            if let Some(in_axes) = in_axes {
                let input_batch_size = input.shape()[*in_axes];   
                if let Some(batch_size) = batch_size {
                    assert_eq!(batch_size, input_batch_size, "vmap: input batch size does not matches: expected {}, got {}", batch_size, input_batch_size);
                } else {
                    batch_size = Some(input_batch_size)
                }
            };
        }
        let batch_size = batch_size.expect("vmap: no batch dim was given: cannot determine batch size");
        // get the current interpreter
        let current = current_interpreter();
        let vmap_interpreter = Rc::new(VmapInterpreter { prev: current, batch_size });
        let interpreter = Rc::new(Interpreter::Vmap(vmap_interpreter.clone()));

        let guard = InterpreterGuard::new(interpreter);

        for (input, in_axes) in flattened_input.into_iter().zip(flattened_axes.into_iter()) {
            let tracer = match in_axes {
                // batches
                Some(in_axes) => {
                    let shape = input.shape().iter().skip(1).copied().collect();
                    let dtype = input.dtype();
                    let aval = ShapedArray { shape, dtype };
                    Tensor::Traced(
                        Rc::new(
                            Tracer::new(
                                TracerPayload::Vmap { interpreter: vmap_interpreter.clone(), batched: input, batch_dim: Some(in_axes) },
                                aval
                            )
                        )
                    )
                },
                // no batch
                None => {
                    input
                }
            };
            flattened_tracer.push(tracer);
        }
        let tracer = tree_unflatten(&input_structure, flattened_tracer);
        let output = f(tracer);

        drop(guard);

        let (output_flattened, output_structure) = tree_flatten(output);
        let mut output_unwrap_flattened = Vec::with_capacity(output_flattened.len());
        for output in output_flattened {
            let out = match output {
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
            };
            output_unwrap_flattened.push(out);
        }

        tree_unflatten(&output_structure, output_unwrap_flattened)
        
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
use crate::tree::InAxes;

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

        let output = vmap(f, InAxes::All(Some(0)))(xs.clone());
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
        assert_eq!(vmap(f, InAxes::All(Some(0)))(arange(&[3, 2, 4])).shape(), &[3, 4]);
    }

    /// 중첩: 모든 짝의 곱 a[i] * b[j]
    #[test]
    fn nested() {
        let (a, b) = (t(&[1.0, 2.0, 3.0], &[3]), t(&[1.0, 10.0], &[2]));
        let output = vmap(|a: Tensor| vmap(|b: Tensor| &a * b, InAxes::All(Some(0)))(b.clone()), InAxes::All(Some(0)))(a);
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

        assert_tensor(&vmap(|x: Tensor| jvp(f, x, ones(&[2])).1, InAxes::All(Some(0)))(xs.clone()), &ans);
        let (y, dy) = jvp(vmap(f, InAxes::All(Some(0))), xs, ones(&[3, 2]));
        assert_tensor(&y, &t(&[41.0, 169.0, 385.0], &[3]));
        assert_tensor(&dy, &ans);
    }

    #[test]
    fn invalid() {
        let panics = |f: &dyn Fn() -> Tensor| catch_unwind(AssertUnwindSafe(f)).is_err();
        // 스칼라에는 묶을 축이 없음
        assert!(panics(&|| vmap(|x: Tensor| x, InAxes::All(Some(0)))(t(&[1.0], &[]))));
        // 원소의 shape이 다르면 vmap 안에서도 에러: [2] + [1]
        assert!(panics(&|| vmap(|x: Tensor| x + t(&[1.0], &[1]), InAxes::All(Some(0)))(arange(&[3, 2]))));
        // panic이 난 뒤에도 인터프리터는 원래대로
        assert!(matches!(&*current_interpreter(), Interpreter::Eval));
    }
}

#[cfg(test)]
mod claude_tree_tests {
//! tests for `vmap` with `Tree` inputs / outputs and `InAxes`
//! - vmap(f, in_axes)(tree) == stack([f(tree[0]), f(tree[1]), ...]), where leaves with `None` are not sliced
//! - batch size and element shape are all different, so that misplaced axes do not pass by chance

    use std::panic::{catch_unwind, AssertUnwindSafe};

    use crate::array::storage::Storage;
    use crate::tensor::{Tensor, TensorReductionOps, TensorViewOps};
    use crate::transform::context::current_interpreter;
    use crate::transform::interpreter::Interpreter;
    use crate::transform::{jvp, vmap};
    use crate::tree::{InAxes, Tree, tree_flatten, tree_flatten_axes, tree_unflatten};
    use InAxes::{All, Each};

    #[derive(Clone, Tree)]
    struct Linear { w: Tensor, b: Option<Tensor> }

    const MAP: Option<usize> = Some(0);

    /// `vmap`의 시그니처가 바뀌면 여기만 고치면 됨
    fn run<I: Tree, O: Tree>(f: impl Fn(I) -> O, in_axes: InAxes<I>, input: I) -> O { vmap(f, in_axes)(input) }

    fn t(data: &[f64], shape: &[usize]) -> Tensor { Tensor::from_vec(data.to_vec(), shape.to_vec()) }

    /// start, start + 1, ...
    fn arange(start: usize, shape: &[usize]) -> Tensor {
        let n = shape.iter().product::<usize>();
        t(&(start..start + n).map(|v| v as f64).collect::<Vec<_>>(), shape)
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

    /// i번째 배치만 잘라서 하나씩 계산하고 쌓은 것과 잎마다 비교
    fn assert_matches_loop<I: Tree + Clone, O: Tree>(name: &str, f: impl Fn(I) -> O, in_axes: InAxes<I>, input: I) {
        let (leaves, structure) = tree_flatten(input.clone());
        let axes = tree_flatten_axes(&structure, &in_axes);
        assert_eq!(leaves.len(), axes.len(), "{name}: number of axes");
        let batch = leaves.iter().zip(&axes).find(|(_, a)| a.is_some()).unwrap().0.shape()[0];

        let outs: Vec<Vec<Tensor>> = (0..batch).map(|i| {
            let slices = leaves.iter().zip(&axes).map(|(x, axis)| match axis {
                Some(_) => {
                    let elem = &x.shape()[1..];
                    let n = elem.iter().product::<usize>();
                    t(&values(x)[i * n..(i + 1) * n], elem)
                },
                None => x.clone(),
            }).collect();
            tree_flatten(f(tree_unflatten(&structure, slices))).0
        }).collect();

        let (output, _) = tree_flatten(run(f, in_axes, input));
        assert_eq!(output.len(), outs[0].len(), "{name}: number of output leaves");
        for (k, output) in output.iter().enumerate() {
            let shape = [vec![batch], outs[0][k].shape().to_vec()].concat();
            let stacked: Vec<f64> = outs.iter().flat_map(|o| values(&o[k])).collect();
            assert_eq!(output.shape(), &shape[..], "{name}: shape mismatch at output leaf {k}");
            assert_eq!(values(output), stacked, "{name}: output leaf {k}");
        }
    }

    /// 축이 `flatten`의 잎 순서대로 펼쳐짐
    #[test]
    fn flatten_axes() {
        fn check<T: Tree>(tree: T, axes: InAxes<T>, ans: &[Option<usize>]) {
            assert_eq!(tree_flatten_axes(&tree_flatten(tree).1, &axes), ans);
        }
        let x = &arange(1, &[3]);
        let linear = || Linear { w: x.clone(), b: Some(x.clone()) };

        check(x.clone(), All(MAP), &[MAP]);
        check(x.clone(), Each(None), &[None]);
        // All은 아래의 모든 잎에 적용, 없는 잎은 건너뜀
        check((linear(), vec![x.clone(), x.clone()]), All(MAP), &[MAP; 4]);
        check((Linear { w: x.clone(), b: None }, x.clone()), All(None), &[None; 2]);
        // 일부만 다르게. 값이 어디서 왔는지 보이도록 서로 다른 번호를 사용
        check((linear(), x.clone()), Each((All(None), All(Some(1)))), &[None, None, Some(1)]);
        check(linear(), Each(LinearAxes { w: All(Some(1)), b: All(Some(2)) }), &[Some(1), Some(2)]);
        check(linear(), Each(LinearAxes { w: All(Some(1)), b: Each(Some(All(Some(2)))) }), &[Some(1), Some(2)]);
        check(Linear { w: x.clone(), b: None }, Each(LinearAxes { w: All(Some(1)), b: Each(None) }), &[Some(1)]);
        check(
            (vec![(x.clone(), x.clone()), (x.clone(), x.clone())], x.clone()),
            Each((Each(vec![All(Some(1)), Each((All(None), All(Some(2))))]), All(Some(3)))),
            &[Some(1), Some(1), None, Some(2), Some(3)],
        );
    }

    #[test]
    fn matches_loop() {
        let (x, w, b) = (arange(1, &[3, 2]), arange(1, &[2]), arange(5, &[2]));
        let forward = |(p, x): (Linear, Tensor)| match p.b { Some(b) => p.w * x + b, None => p.w * x };

        assert_matches_loop("tuple, all mapped", |(x, y): (Tensor, Tensor)| x * y, All(MAP), (x.clone(), arange(7, &[3, 2])));
        assert_matches_loop("tuple, right mapped", |(w, x): (Tensor, Tensor)| w - x, Each((All(None), All(MAP))), (w.clone(), x.clone()));
        assert_matches_loop("tuple, left mapped", |(x, w): (Tensor, Tensor)| x - w, Each((All(MAP), All(None))), (x.clone(), w.clone()));
        // 파라미터는 공유, 입력만 배치
        assert_matches_loop("shared params", forward, Each((All(None), All(MAP))), (Linear { w: w.clone(), b: Some(b.clone()) }, x.clone()));
        assert_matches_loop("shared params, no bias", forward, Each((All(None), All(MAP))), (Linear { w: w.clone(), b: None }, x.clone()));
        // 구조체의 필드마다 다르게
        assert_matches_loop(
            "mapped w, shared b",
            forward,
            Each((Each(LinearAxes { w: All(MAP), b: All(None) }), All(MAP))),
            (Linear { w: arange(10, &[3, 2]), b: Some(b.clone()) }, x.clone()),
        );
        assert_matches_loop(
            "vec",
            |xs: Vec<Tensor>| xs.into_iter().reduce(|a, b| a * b).unwrap(),
            Each(vec![All(MAP), All(None), All(MAP)]),
            vec![x.clone(), w.clone(), arange(7, &[3, 2])],
        );
        // 잎마다 원소의 shape이 다름
        assert_matches_loop(
            "different element shapes",
            |(s, x): (Tensor, Tensor)| s.broadcast_in_dim(vec![2, 4], vec![]) * x,
            All(MAP),
            (arange(1, &[3]), arange(1, &[3, 2, 4])),
        );
        // 출력이 트리: 묶인 것, 안 묶인 것, 상수가 섞임
        assert_matches_loop(
            "tree output",
            |(w, x): (Tensor, Tensor)| (Linear { w: &w * &x, b: Some(x.reduce_sum(vec![0])) }, vec![&w + &w, w, t(&[1.0], &[])]),
            Each((All(None), All(MAP))),
            (w.clone(), x.clone()),
        );
    }

    /// 묶인 잎은 배치 축이 안 보이고, 안 묶인 잎은 원래 shape 그대로
    #[test]
    fn hides_batch_axis_only_for_mapped() {
        let f = |(w, x): (Tensor, Tensor)| {
            assert_eq!(w.shape(), &[2, 4]);
            assert_eq!(x.shape(), &[4]);
            assert_eq!((&w + &w).shape(), &[2, 4]);
            x
        };
        run(f, Each((All(None), All(MAP))), (arange(1, &[2, 4]), arange(1, &[3, 4])));
    }

    /// 돌려받은 함수는 배치 크기를 바꿔 가며 여러 번 부를 수 있음
    #[test]
    fn call_twice() {
        let in_axes = Each((All(None), All(MAP)));
        let g = vmap(|(w, x): (Tensor, Tensor)| w * x, in_axes);
        let w = t(&[1.0, 10.0], &[2]);
        assert_tensor(&g((w.clone(), arange(1, &[1, 2]))), &t(&[1.0, 20.0], &[1, 2]));
        assert_tensor(&g((w, arange(1, &[3, 2]))), &t(&[1.0, 20.0, 3.0, 40.0, 5.0, 60.0], &[3, 2]));
    }

    /// 층마다 다른 축을 묶음: a[i] - b[j]
    #[test]
    fn nested() {
        let row = |ab: (Tensor, Tensor)| run(|(a, b): (Tensor, Tensor)| a - b, Each((All(None), All(MAP))), ab);
        let output = run(row, Each((All(MAP), All(None))), (t(&[10.0, 20.0, 30.0], &[3]), t(&[1.0, 2.0], &[2])));
        assert_tensor(&output, &t(&[9.0, 8.0, 19.0, 18.0, 29.0, 28.0], &[3, 2]));
    }

    /// loss(w, x) = sum(w * w * x), dloss = sum(2 w dw x): 파라미터를 공유하는 샘플별 미분
    #[test]
    fn with_jvp() {
        let loss = |w: Tensor, x: &Tensor| (&w * &w * x).reduce_sum(vec![0]);
        let (w, dw, xs) = (t(&[1.0, 10.0], &[2]), t(&[1.0, 1.0], &[2]), arange(1, &[3, 2]));
        let (y, dy) = (t(&[201.0, 403.0, 605.0], &[3]), t(&[42.0, 86.0, 130.0], &[3]));

        // vmap(jvp)
        let f = |(w, x): (Tensor, Tensor)| jvp(|w: Tensor| loss(w, &x), w, dw.clone());
        let output = run(f, Each((All(None), All(MAP))), (w.clone(), xs.clone()));
        assert_tensor(&output.0, &y);
        assert_tensor(&output.1, &dy);

        // jvp(vmap): 안 묶인 w가 바깥 jvp의 tracer
        let f = |w: Tensor| run(|(w, x): (Tensor, Tensor)| loss(w, &x), Each((All(None), All(MAP))), (w, xs.clone()));
        let output = jvp(f, w, dw.clone());
        assert_tensor(&output.0, &y);
        assert_tensor(&output.1, &dy);
    }

    #[test]
    fn invalid() {
        let panics = |axes: fn() -> InAxes<(Tensor, Tensor)>, a: &[usize], b: &[usize]| {
            let input = (arange(1, a), arange(1, b));
            catch_unwind(AssertUnwindSafe(|| run(|x| x, axes(), input))).is_err()
        };
        // 묶인 잎이 하나도 없으면 배치 크기를 알 수 없음
        assert!(panics(|| All(None), &[3, 2], &[3, 2]));
        // 배치 크기가 서로 다름. 안 묶인 잎의 크기는 상관없음
        assert!(panics(|| All(MAP), &[3, 2], &[4, 2]));
        assert!(!panics(|| Each((All(MAP), All(None))), &[3, 2], &[4, 2]));
        // 아직 0번 축만 지원
        assert!(panics(|| Each((All(MAP), All(Some(1)))), &[3, 3], &[3, 3]));
        // panic이 난 뒤에도 인터프리터는 원래대로
        assert!(matches!(&*current_interpreter(), Interpreter::Eval));
    }
}