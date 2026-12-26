use std::rc::Rc;

use crate::tensor::Tensor;
use crate::tensor::tracer::Tracer;
use crate::transform::context::InterpreterGuard;
use crate::transform::interpreter::Interpreter;
use crate::transform::payload::{Dual, TracerPayload};
use crate::transform::context::current_interpreter;
use crate::transform::jvp::JvpInterpreter;
use crate::tree::Tree;
use crate::tree::{tree_flatten, tree_unflatten};

/// jacobian-vector product transformation
/// # Arguments
/// - f: function to differentiate
/// - primal: x of df(x) v
/// - tangent: v of df(x) v
/// # Returns
/// - tuple of f(primal) and df(primal) * tangent
pub fn jvp<Input: Tree, Output: Tree, F: Fn(Input) -> Output>(f: F, primal: Input, tangent: Input) -> (Output, Output) {
    // get the current interpreter
    let current = current_interpreter();
    let jvp_interpreter = Rc::new(JvpInterpreter { prev: current });
    let interpreter = Rc::new(Interpreter::Jvp(jvp_interpreter.clone()));
    
    // now the current interpreter is jvp interpreter
    let _guard = InterpreterGuard::new(interpreter);

    // flatten input tree
    let (flattened_primal, primal_structure) = tree_flatten(primal);
    let (flattened_tangent, tangent_structure) = tree_flatten(tangent);
    assert_eq!(primal_structure, tangent_structure, "primal structure and tangent structure does not matches");
    // prepare flattened jvp tracer
    let mut flattened_tracer = Vec::with_capacity(flattened_primal.len());

    for (primal, tangent) in flattened_primal.into_iter().zip(flattened_tangent.into_iter()) {
        let aval = primal.aval();
        assert_eq!(primal.shape(), tangent.shape(), "jvp:: primal and tangent shape mismatch: primal: {:?}, tangent: {:?}", primal.shape(), tangent.shape());
        assert_eq!(primal.dtype(), tangent.dtype(), "jvp:: primal and tangent dtype mismatch: primal: {:?}, tangent: {:?}", primal.dtype(), tangent.dtype());
        // wrap the primal and tangent as Jvp payload tracer
        let tracer = Tensor::Traced(
            Rc::new(
                Tracer::new(
                    TracerPayload::Jvp { interpreter: jvp_interpreter.clone(), dual: Dual { primal, tangent: Some(tangent) } },
                    aval
                )
            )
        );
        flattened_tracer.push(tracer);
    }

    let tracer = tree_unflatten(&primal_structure, flattened_tracer);

    // push the tracer
    let output = f(tracer);
    let (flattened_output, output_structure) = tree_flatten(output);

    // prepare output, flattened tree storage
    let mut primal_output = Vec::with_capacity(flattened_output.len());
    let mut tangent_output = Vec::with_capacity(flattened_output.len());

    for output in flattened_output {
        let (p, t) = match &output {
            Tensor::Traced(t) => {
                match &t.payload {
                    // the output is traced with jvp...
                    TracerPayload::Jvp { interpreter: other, dual } => {
                        if Rc::ptr_eq(&jvp_interpreter, other) {
                            // the output tracer is our jvp tracer
                            (dual.primal.clone(), dual.tangent.clone().unwrap_or_else(|| { Tensor::zeros_like(&dual.primal) }))
                        } else {
                            // the output tracer is from outer jvp tracer, which is constant
                            // for example, in d/dx (x * d/dy x)
                            // - d/dy x: x is a jvp tracer, but with different interpreter of d/dy 
                            let zeros = Tensor::zeros_like(&output);
                            (output, zeros)
                        }
                    },
                    // the output is not traced with jvp
                    _ => {
                        let zeros = Tensor::zeros_like(&output);
                        (output, zeros)
                    }
                }
            },
            // when the output is concrete (given tracer was not used in `f` and produces constant value)
            _ => {
                let zeros = Tensor::zeros_like(&output);
                (output, zeros)
            }
        };

        primal_output.push(p);
        tangent_output.push(t);
    }
    
    let primal = tree_unflatten(&output_structure, primal_output);
    let tangent = tree_unflatten(&output_structure, tangent_output);

    (primal, tangent)
}

#[cfg(test)]
mod claude_tests {
//! tests for `jvp`
//! - single, higher-order and nested jvp
//! - values crossing interpreter boundaries (input / output x own tracer / other tracer / concrete)
//! - global interpreter restoration

use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::tensor::{Tensor, TensorReductionOps, TensorViewOps};
use crate::array::storage::Storage;
use crate::transform::interpreter::Interpreter;
use crate::transform::context::current_interpreter;
use crate::transform::jvp;

    /// scalar tensor
    fn s(v: f64) -> Tensor { Tensor::from_vec(vec![v], vec![]) }

    /// f64 values of a concrete tensor
    fn values(t: &Tensor) -> Vec<f64> {
        match t {
            Tensor::Concrete(a) => match &a.storage {
                Storage::F64(v) => (**v).clone(),
                other => panic!("expected f64 storage, got {other:?}"),
            },
            Tensor::Traced(_) => panic!("expected concrete tensor, got tracer"),
        }
    }

    /// compare values and shape
    fn assert_tensor(output: &Tensor, ans: &Tensor) {
        assert_eq!(output.shape(), ans.shape(), "shape mismatch");
        assert_eq!(values(output), values(ans));
    }

    /// derivative along all-ones tangent
    fn d(f: impl Fn(Tensor) -> Tensor, x: Tensor) -> Tensor {
        let tangent = Tensor::ones_like(&x);
        jvp(f, x, tangent).1
    }

    /// n-th derivative
    fn nd(n: usize, f: impl Fn(Tensor) -> Tensor + Clone, x: Tensor) -> Tensor {
        if n == 0 { f(x) } else { d(|x| nd(n - 1, f.clone(), x), x) }
    }

    /// f(x) = x^3 + 2x
    fn poly(t: Tensor) -> Tensor { &t * &t * &t + &t + &t }

    #[test]
    fn primal_output_is_function_value() {
        let x_ans = vec![
            // x^3 + 2x
            (s(2.0), s(12.0)),
            (s(-1.0), s(-3.0)),
            (Tensor::from_vec(vec![1., 2., 3., 4.], vec![2, 2]), Tensor::from_vec(vec![3., 12., 33., 72.], vec![2, 2])),
        ];
        for (x, ans) in x_ans {
            let (primal, _) = jvp(poly, x.clone(), Tensor::ones_like(&x));
            assert_tensor(&primal, &ans);
        }
    }

    #[test]
    fn higher_order_derivatives() {
        let n_x_ans = vec![
            // f' = 3x^2 + 2, f'' = 6x, f''' = 6
            (1, s(2.0), s(14.0)),
            (2, s(2.0), s(12.0)),
            (3, s(2.0), s(6.0)),
            (1, s(-1.0), s(5.0)),
            (2, s(-1.0), s(-6.0)),
            (3, s(-1.0), s(6.0)),
            // elementwise on a [2, 2] tensor
            (1, Tensor::from_vec(vec![1., 2., 3., 4.], vec![2, 2]), Tensor::from_vec(vec![5., 14., 29., 50.], vec![2, 2])),
            (2, Tensor::from_vec(vec![1., 2., 3., 4.], vec![2, 2]), Tensor::from_vec(vec![6., 12., 18., 24.], vec![2, 2])),
        ];
        for (n, x, ans) in n_x_ans {
            assert_tensor(&nd(n, poly, x), &ans);
        }
    }

    /// central finite difference: (f(x + h) - f(x - h)) / 2h, computed on host values
    #[test]
    fn matches_finite_difference() {
        let h = 1e-5;
        for &x in &[-2.0, -0.5, 0.0, 0.7, 3.0] {
            let f = |t: Tensor| &(&t * &t) * &t + &t * &t;   // x^3 + x^2
            let fd = (values(&f(s(x + h)))[0] - values(&f(s(x - h)))[0]) / (2.0 * h);
            let ad = values(&d(f, s(x)))[0];
            assert!((ad - fd).abs() <= 1e-6 * (1.0 + fd.abs()), "x = {x}: jvp {ad}, finite difference {fd}");
        }
    }

    /// tangent scales linearly: jvp(f, x, c * t) = c * jvp(f, x, t)
    #[test]
    fn tangent_is_linear() {
        let (_, t1) = jvp(poly, s(2.0), s(1.0));
        let (_, t3) = jvp(poly, s(2.0), s(3.0));
        assert_eq!(values(&t3)[0], 3.0 * values(&t1)[0]);
    }

    #[test]
    fn no_tangent_gives_zeros() {
        let (primal, tangent) = jvp(poly, s(2.0), s(0.0));
        assert_tensor(&primal, &s(12.0));
        assert_tensor(&tangent, &s(0.0));
    }

    // ---- nested jvp: values crossing interpreter boundaries ----

    /// input x own tracer / other tracer: d/dx [ x * d/dy (x + y) ] = d/dx [ x * 1 ] = 1
    /// (perturbation confusion would give a different value)
    #[test]
    fn nested_closure_over_outer_tracer() {
        let out = d(|x: Tensor| {
            let inner = d(|y: Tensor| &x + &y, s(1.0));
            &x * &inner
        }, s(1.0));
        assert_tensor(&out, &s(1.0));
    }

    /// output x other tracer (tangent): d/dx [ x * d/dy x ] = d/dx [ x * 0 ] = 0
    #[test]
    fn inner_returns_outer_tracer_tangent_is_zero() {
        let out = d(|x: Tensor| {
            let inner = d(|_y: Tensor| x.clone(), s(5.0));
            &x * &inner
        }, s(3.0));
        assert_tensor(&out, &s(0.0));
    }

    /// output x other tracer (primal): the inner primal output must stay the outer tracer
    /// f(x) = primal(jvp(|_| x)) * x = x^2  =>  f'(3) = 6
    #[test]
    fn inner_returns_outer_tracer_primal_is_kept() {
        let out = d(|x: Tensor| {
            let (p, _) = jvp(|_y: Tensor| x.clone(), s(5.0), s(1.0));
            &p * &x
        }, s(3.0));
        assert_tensor(&out, &s(6.0));
    }

    /// output x concrete: d/dx 7 = 0, and the primal is the constant itself
    #[test]
    fn constant_function() {
        let (primal, tangent) = jvp(|_x: Tensor| s(7.0), s(1.0), s(1.0));
        assert_tensor(&primal, &s(7.0));
        assert_tensor(&tangent, &s(0.0));
    }

    /// the input is used but the output does not depend on it
    #[test]
    fn output_independent_of_input() {
        let (primal, tangent) = jvp(|x: Tensor| { let _unused = &x * &x; s(4.0) }, s(2.0), s(1.0));
        assert_tensor(&primal, &s(4.0));
        assert_tensor(&tangent, &s(0.0));
    }

    // ---- global interpreter restoration ----

    fn global_is_eval() -> bool { matches!(*current_interpreter(), Interpreter::Eval) }

    #[test]
    fn global_interpreter_restored_after_jvp() {
        let _ = jvp(poly, s(2.0), s(1.0));
        assert!(global_is_eval());
        // eager computation after jvp gives a concrete tensor
        assert_tensor(&(&s(2.0) + &s(5.0)), &s(7.0));
    }

    #[test]
    fn global_interpreter_restored_after_nested_jvp() {
        let _ = nd(3, poly, s(2.0));
        assert!(global_is_eval());
    }

    #[test]
    fn global_interpreter_restored_after_panic() {
        let result = catch_unwind(AssertUnwindSafe(|| {
            jvp(|x: Tensor| -> Tensor { let _ = &x * &x; panic!("panic inside jvp") }, s(2.0), s(1.0))
        }));
        assert!(result.is_err());
        assert!(global_is_eval());
        assert_tensor(&(&s(2.0) + &s(5.0)), &s(7.0));
    }

    // ---- sub / neg ----
 
    /// sub: 양쪽 tangent가 다 있는 경우. d/dx (x^2 - x) = 2x - 1
    #[test]
    fn sub_derivative() {
        let x_ans = vec![
            (s(3.0), s(5.0)),
            (s(0.0), s(-1.0)),
            (s(-1.5), s(-4.0)),
            (Tensor::from_vec(vec![1.0, 2.0, 0.5, -2.0], vec![2, 2]), Tensor::from_vec(vec![1.0, 3.0, 0.0, -5.0], vec![2, 2])),
        ];
        for (x, ans) in x_ans {
            assert_tensor(&d(|x: Tensor| &x * &x - &x, x), &ans);
        }
    }
 
    /// sub: tangent가 한쪽만 있는 경우
    /// (None, Some) -> -b_t : d/dx (10 - x) = -1
    /// (Some, None) ->  a_t : d/dx (x - 10) =  1
    #[test]
    fn sub_with_constant() {
        assert_tensor(&d(|x: Tensor| s(10.0) - &x, s(3.0)), &s(-1.0));
        assert_tensor(&d(|x: Tensor| &x - s(10.0), s(3.0)), &s(1.0));
        let (primal, _) = jvp(|x: Tensor| s(10.0) - &x, s(3.0), s(1.0));
        assert_tensor(&primal, &s(7.0));
    }
 
    /// sub: 양쪽 다 상수 (None, None) -> tangent 0
    #[test]
    fn sub_of_constants() {
        let (primal, tangent) = jvp(|_x: Tensor| s(10.0) - s(4.0), s(3.0), s(1.0));
        assert_tensor(&primal, &s(6.0));
        assert_tensor(&tangent, &s(0.0));
    }
 
    /// x - x = 0, 미분도 0
    #[test]
    fn sub_self_is_zero() {
        let (primal, tangent) = jvp(|x: Tensor| &x - &x, s(3.0), s(1.0));
        assert_tensor(&primal, &s(0.0));
        assert_tensor(&tangent, &s(0.0));
    }
 
    /// d/dx (-x) = -1, d/dx -(x^2) = -2x
    #[test]
    fn neg_derivative() {
        let x_ans = vec![
            (s(3.0), s(-1.0), s(-6.0)),
            (s(-0.5), s(-1.0), s(1.0)),
            (Tensor::from_vec(vec![1.0, -2.0, 0.25], vec![3]), Tensor::from_vec(vec![-1.0, -1.0, -1.0], vec![3]), Tensor::from_vec(vec![-2.0, 4.0, -0.5], vec![3])),
        ];
        for (x, ans_neg, ans_neg_sq) in x_ans {
            assert_tensor(&d(|x: Tensor| -x, x.clone()), &ans_neg);
            assert_tensor(&d(|x: Tensor| -(&x * &x), x), &ans_neg_sq);
        }
    }
 
    /// -(-x) = x 이므로 미분은 1
    #[test]
    fn neg_involution() {
        let (primal, tangent) = jvp(|x: Tensor| -(-x), s(2.5), s(1.0));
        assert_tensor(&primal, &s(2.5));
        assert_tensor(&tangent, &s(1.0));
    }
 
    /// 상수의 neg: tangent None이 그대로 None -> 0
    #[test]
    fn neg_of_constant() {
        let (primal, tangent) = jvp(|_x: Tensor| -s(5.0), s(3.0), s(1.0));
        assert_tensor(&primal, &s(-5.0));
        assert_tensor(&tangent, &s(0.0));
    }
 
    /// 고차 미분: f(x) = -(x^3) - x
    /// f' = -3x^2 - 1, f'' = -6x, f''' = -6
    #[test]
    fn sub_neg_higher_order() {
        let f = |x: Tensor| -(&x * &x * &x) - &x;
        let x = s(2.0);
        assert_tensor(&nd(0, f, x.clone()), &s(-10.0));
        assert_tensor(&nd(1, f, x.clone()), &s(-13.0));
        assert_tensor(&nd(2, f, x.clone()), &s(-12.0));
        assert_tensor(&nd(3, f, x), &s(-6.0));
    }
 
    /// 중첩: 안쪽에서 바깥 tracer를 빼기.
    /// d/dx [ d/dy (y - x) ] = d/dx 1 = 0, d/dx [ x - d/dy (x*y) ]|_{y=1} = d/dx (x - x) = 0
    #[test]
    fn sub_nested_closure() {
        assert_tensor(&d(|x: Tensor| d(|y: Tensor| &y - &x, s(1.0)), s(2.0)), &s(0.0));
        assert_tensor(&d(|x: Tensor| &x - d(|y: Tensor| &x * &y, s(1.0)), s(2.0)), &s(0.0));
        // d/dx [ x * d/dy (x - y) ] = d/dx (-x) = -1
        assert_tensor(&d(|x: Tensor| &x * d(|y: Tensor| &x - &y, s(1.0)), s(2.0)), &s(-1.0));
    }

    // ---- reduce_sum ----
    // `mod claude_tests` 위쪽에 추가: use crate::tensor::ops::{TensorReductionOps, TensorViewOps};

    /// Tensor에서 호출: 소유권을 넘기거나 빌리거나 결과가 같음
    #[test]
    fn reduce_sum_eager() {
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        assert_tensor(&(&x).reduce_sum(vec![0]), &Tensor::from_vec(vec![4.0, 6.0], vec![2]));
        assert_tensor(&x.reduce_sum(vec![0, 1]), &s(10.0));
    }

    /// 선형 연산: tangent도 똑같이 더함
    #[test]
    fn reduce_sum_jvp() {
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let v = Tensor::from_vec(vec![1.0, 10.0, 100.0, 1000.0], vec![2, 2]);
        let (y, dy) = jvp(|x| x.reduce_sum(vec![1]), x, v);
        assert_tensor(&y, &Tensor::from_vec(vec![3.0, 7.0], vec![2]));
        assert_tensor(&dy, &Tensor::from_vec(vec![11.0, 1100.0], vec![2]));
    }

    /// d sum(x * x) = sum(2 * x * v)
    #[test]
    fn reduce_sum_of_square_jvp() {
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]);
        let v = Tensor::from_vec(vec![1.0, 0.0, -1.0], vec![3]);
        let (y, dy) = jvp(|x| (&x * &x).reduce_sum(vec![0]), x, v);
        assert_tensor(&y, &s(14.0));
        assert_tensor(&dy, &s(-4.0));
    }

    /// 늘렸다가 줄이면 늘린 횟수만큼 곱해짐
    #[test]
    fn reduce_sum_of_broadcast_jvp() {
        let (y, dy) = jvp(|x| x.broadcast_in_dim(vec![5], vec![]).reduce_sum(vec![0]), s(3.0), s(2.0));
        assert_tensor(&y, &s(15.0));
        assert_tensor(&dy, &s(10.0));
    }

    /// 상수를 더한 결과의 tangent는 0
    #[test]
    fn reduce_sum_of_constant_jvp() {
        let c = Tensor::from_vec(vec![1.0, 2.0], vec![2]);
        let (y, dy) = jvp(|_| (&c).reduce_sum(vec![0]), s(3.0), s(1.0));
        assert_tensor(&y, &s(3.0));
        assert_tensor(&dy, &s(0.0));
    }

    /// 2차 미분: f(x) = sum(x^3), 방향 v = 1 -> f'' = sum(6 * x)
    #[test]
    fn reduce_sum_second_order_jvp() {
        let ones = || Tensor::from_vec(vec![1.0, 1.0], vec![2]);
        let (dy, ddy) = jvp(
            |x| jvp(|x| (&(&x * &x) * &x).reduce_sum(vec![0]), x, ones()).1,
            Tensor::from_vec(vec![1.0, 2.0], vec![2]),
            ones()
        );
        assert_tensor(&dy, &s(15.0));
        assert_tensor(&ddy, &s(18.0));
    }

    // ---- broadcast_in_dim ----

    fn t(data: Vec<f64>, shape: Vec<usize>) -> Tensor { Tensor::from_vec(data, shape) }

    /// compare broadcasted views: `values` reads the raw storage, so make it contiguous first
    fn assert_dense(output: &Tensor, ans: &Tensor) {
        match output {
            Tensor::Concrete(a) => assert_tensor(&Tensor::Concrete(std::rc::Rc::new(a.contiguous())), ans),
            Tensor::Traced(_) => panic!("expected concrete tensor, got tracer"),
        }
    }

    /// Tensor에서 호출: 소유권을 넘기거나 빌리거나 결과가 같음
    #[test]
    fn broadcast_eager() {
        let x = t(vec![1.0, 2.0], vec![2]);
        let ans = t(vec![1.0, 2.0, 1.0, 2.0], vec![2, 2]);
        assert_dense(&(&x).broadcast_in_dim(vec![2, 2], vec![1]), &ans);
        // 빌린 뒤에도 원본은 그대로
        assert_tensor(&x, &t(vec![1.0, 2.0], vec![2]));
        assert_dense(&x.broadcast_in_dim(vec![2, 2], vec![1]), &ans);
    }

    /// tangent도 primal과 똑같이 broadcast (합산이 아님)
    #[test]
    fn broadcast_tangent_is_broadcasted() {
        // (x, tangent, shape, dims, primal, tangent)
        let cases = vec![
            // 스칼라 -> [3]
            (s(5.0), s(2.0), vec![3], vec![], vec![5.0, 5.0, 5.0], vec![2.0, 2.0, 2.0]),
            // [2] -> [2, 2]
            (t(vec![1.0, 2.0], vec![2]), t(vec![10.0, 20.0], vec![2]), vec![2, 2], vec![0], vec![1.0, 1.0, 2.0, 2.0], vec![10.0, 10.0, 20.0, 20.0]),
            // transpose
            (t(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]), t(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2]), vec![2, 2], vec![1, 0], vec![1.0, 3.0, 2.0, 4.0], vec![5.0, 7.0, 6.0, 8.0]),
        ];
        for (x, x_t, shape, dims, primal_ans, tangent_ans) in cases {
            let (primal, tangent) = jvp(|x: Tensor| x.broadcast_in_dim(shape.clone(), dims.clone()), x, x_t);
            assert_dense(&primal, &t(primal_ans, shape.clone()));
            assert_dense(&tangent, &t(tangent_ans, shape.clone()));
        }
    }

    /// tracer의 shape은 broadcast된 shape
    #[test]
    fn broadcast_tracer_shape() {
        let _ = jvp(|x: Tensor| {
            let y = x.broadcast_in_dim(vec![2, 3], vec![]);
            assert_eq!(y.shape(), &[2, 3]);
            y
        }, s(1.0), s(1.0));
    }

    /// d/dx (broadcast(x) * w) = w
    #[test]
    fn broadcast_then_mul() {
        let w = t(vec![2.0, 3.0, 4.0], vec![3]);
        let (primal, tangent) = jvp(|x: Tensor| x.broadcast_in_dim(vec![3], vec![]) * &w, s(5.0), s(1.0));
        assert_dense(&primal, &t(vec![10.0, 15.0, 20.0], vec![3]));
        assert_dense(&tangent, &w);
    }

    /// broadcast와 원소별 연산은 순서를 바꿔도 같음: broadcast(x^2) == broadcast(x)^2
    #[test]
    fn broadcast_commutes_with_elementwise() {
        let b = |x: &Tensor| x.broadcast_in_dim(vec![2, 2], vec![1]);
        let (x, x_t) = (t(vec![3.0, -1.0], vec![2]), t(vec![1.0, 2.0], vec![2]));
        let (p1, t1) = jvp(|x: Tensor| b(&(&x * &x)), x.clone(), x_t.clone());
        let (p2, t2) = jvp(|x: Tensor| b(&x) * b(&x), x, x_t);
        for (primal, tangent) in [(p1, t1), (p2, t2)] {
            assert_dense(&primal, &t(vec![9.0, 1.0, 9.0, 1.0], vec![2, 2]));
            assert_dense(&tangent, &t(vec![6.0, -4.0, 6.0, -4.0], vec![2, 2]));
        }
    }

    /// 상수의 broadcast: tangent None이 그대로 None -> 0, shape은 broadcast된 shape
    #[test]
    fn broadcast_of_constant() {
        let (primal, tangent) = jvp(|_x: Tensor| s(4.0).broadcast_in_dim(vec![3], vec![]), s(1.0), s(1.0));
        assert_dense(&primal, &t(vec![4.0, 4.0, 4.0], vec![3]));
        assert_dense(&tangent, &t(vec![0.0, 0.0, 0.0], vec![3]));
        // jvp 입력의 tangent가 None인 경우
        let (_, tangent) = jvp(|x: Tensor| x.broadcast_in_dim(vec![3], vec![]), s(1.0), s(0.0));
        assert_dense(&tangent, &t(vec![0.0, 0.0, 0.0], vec![3]));
    }

    /// 고차 미분: f(x) = broadcast(x)^3, f' = 3x^2, f'' = 6x, f''' = 6
    #[test]
    fn broadcast_higher_order() {
        let f = |x: Tensor| { let y = x.broadcast_in_dim(vec![2], vec![]); &y * &y * &y };
        for (n, ans) in [(0, 8.0), (1, 12.0), (2, 12.0), (3, 6.0)] {
            assert_dense(&nd(n, f, s(2.0)), &t(vec![ans, ans], vec![2]));
        }
    }

    /// 중첩: 안쪽에서 바깥 tracer를 broadcast
    /// d/dx [ d/dy (broadcast(x) * y) ] = d/dx broadcast(x) = 1
    /// d/dx [ x * d/dy broadcast(x) ] = 0
    #[test]
    fn broadcast_nested_closure() {
        let b = |x: &Tensor| x.broadcast_in_dim(vec![2], vec![]);
        let y = t(vec![5.0, 7.0], vec![2]);
        assert_dense(&d(|x: Tensor| d(|y: Tensor| b(&x) * &y, y.clone()), s(3.0)), &t(vec![1.0, 1.0], vec![2]));
        assert_dense(&d(|x: Tensor| b(&x) * d(|_y: Tensor| b(&x), s(1.0)), s(3.0)), &t(vec![0.0, 0.0], vec![2]));
    }

    // ---- tree 입력과 출력 ----

    #[derive(Debug, Clone, crate::tree::Tree)]
    struct Params { w: Tensor, b: Option<Tensor> }

    #[derive(Debug, Clone, crate::tree::Tree)]
    struct Out { loss: Tensor, extra: Vec<Tensor> }

    /// 1차원 텐서
    fn v(data: &[f64]) -> Tensor { Tensor::from_vec(data.to_vec(), vec![data.len()]) }

    /// f(x, y) = x^2 + y, df = 2x dx + dy
    #[test]
    fn tree_tuple_input() {
        let (y, dy) = jvp(|(x, y): (Tensor, Tensor)| &x * &x + y, (v(&[1.0, 2.0]), v(&[-1.0, 3.0])), (v(&[1.0, 10.0]), v(&[5.0, 7.0])));
        assert_tensor(&y, &v(&[0.0, 7.0]));
        assert_tensor(&dy, &v(&[7.0, 47.0]));
    }

    /// {w, b} -> 스칼라: f = sum((w * c + b)^2), df = sum(2 (w * c + b) (dw * c + db)), c는 상수
    #[test]
    fn tree_params_to_scalar() {
        let c = v(&[1.0, 2.0]);
        let f = |p: Params| { let y = &p.w * &c + p.b.unwrap(); (&y * &y).reduce_sum(vec![0]) };
        let p = Params { w: v(&[3.0, 4.0]), b: Some(v(&[5.0, 6.0])) };
        // (dw, db, ans)
        let cases = vec![
            (v(&[1.0, 0.0]), v(&[0.0, 1.0]), 44.0),
            // 한쪽만 변할 때
            (v(&[1.0, 1.0]), v(&[0.0, 0.0]), 72.0),
            (v(&[0.0, 0.0]), v(&[1.0, 1.0]), 44.0),
        ];
        for (dw, db, ans) in cases {
            let (y, dy) = jvp(f, p.clone(), Params { w: dw, b: Some(db) });
            assert_tensor(&y, &s(260.0));
            assert_tensor(&dy, &s(ans));
        }
    }

    /// 클로저로 잡은 상수 = tangent가 0인 입력
    #[test]
    fn tree_closure_constant_is_zero_tangent() {
        let f = |w: &Tensor, b: &Tensor| (w * b * w).reduce_sum(vec![0]);
        let (w, b, dw) = (v(&[1.0, 2.0]), v(&[3.0, 4.0]), v(&[1.0, -1.0]));
        let closure = jvp(|w: Tensor| f(&w, &b), w.clone(), dw.clone());
        let zero = jvp(|(w, b): (Tensor, Tensor)| f(&w, &b), (w, b.clone()), (dw, v(&[0.0, 0.0])));
        assert_tensor(&closure.0, &zero.0);
        assert_tensor(&closure.1, &zero.1);
    }

    /// 출력 잎마다 tangent: 계산한 값, 입력 그대로(두 번), 상수
    #[test]
    fn tree_struct_output() {
        let c = v(&[8.0, 9.0]);
        let f = |x: Tensor| Out { loss: (&x * &x).reduce_sum(vec![0]), extra: vec![x.clone(), c.clone(), x] };
        let (y, dy) = jvp(f, v(&[1.0, 2.0]), v(&[10.0, 20.0]));
        assert_tensor(&y.loss, &s(5.0));
        assert_tensor(&dy.loss, &s(100.0));
        for (output, ans) in y.extra.iter().zip([[1.0, 2.0], [8.0, 9.0], [1.0, 2.0]]) { assert_tensor(output, &v(&ans)); }
        for (output, ans) in dy.extra.iter().zip([[10.0, 20.0], [0.0, 0.0], [10.0, 20.0]]) { assert_tensor(output, &v(&ans)); }
        assert_eq!((y.extra.len(), dy.extra.len()), (3, 3));
    }

    /// 잎이 없는 입력 필드와 출력
    #[test]
    fn tree_empty() {
        let x = Params { w: v(&[1.0, 2.0]), b: None };
        let (y, dy) = jvp(|p: Params| p.w.reduce_sum(vec![0]), x.clone(), x);
        assert_tensor(&y, &s(3.0));
        assert_tensor(&dy, &s(3.0));
        let (y, dy) = jvp(|_: Tensor| Vec::<Tensor>::new(), s(1.0), s(1.0));
        assert!(y.is_empty() && dy.is_empty());
    }

    /// 중첩: f(x, y) = sum(x^2 y), d2f/dxdy = 2x, d2f/dx2 = 2y, d2f/dy2 = 0
    #[test]
    fn tree_mixed_second_derivative() {
        let f = |(x, y): (Tensor, Tensor)| (&x * &x * &y).reduce_sum(vec![0]);
        let xy = || (v(&[3.0, 4.0]), v(&[5.0, 6.0]));
        let dx = || (v(&[1.0, 1.0]), v(&[0.0, 0.0]));
        let dy = || (v(&[0.0, 0.0]), v(&[1.0, 1.0]));
        let second = |a: (Tensor, Tensor), b: (Tensor, Tensor)| jvp(|xy: (Tensor, Tensor)| jvp(f, xy, a.clone()).1, xy(), b).1;
        assert_tensor(&second(dx(), dy()), &s(14.0));
        assert_tensor(&second(dy(), dx()), &s(14.0));
        assert_tensor(&second(dx(), dx()), &s(22.0));
        assert_tensor(&second(dy(), dy()), &s(0.0));
    }

    /// primal과 tangent의 구조가 다름
    #[test]
    fn tree_structure_mismatch() {
        let one = || v(&[1.0]);
        assert!(catch_unwind(AssertUnwindSafe(|| jvp(|x: Vec<Tensor>| x, vec![one()], vec![one(), one()]))).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| jvp(|p: Params| p.w, Params { w: one(), b: Some(one()) }, Params { w: one(), b: None }))).is_err());
        // panic이 난 뒤에도 인터프리터는 원래대로
        assert!(matches!(&*current_interpreter(), Interpreter::Eval));
    }

    /// 구조는 같지만 잎의 shape이나 dtype이 다름
    #[test]
    fn tree_leaf_mismatch() {
        let f = |x: Tensor| x + v(&[0.0, 0.0]);
        let x = || v(&[1.0, 2.0]);
        assert!(catch_unwind(AssertUnwindSafe(|| jvp(f, x(), v(&[1.0, 2.0, 3.0])))).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| jvp(f, x(), Tensor::from_vec(vec![1i64, 2], vec![2])))).is_err());
    }
}