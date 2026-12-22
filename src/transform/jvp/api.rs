use std::rc::Rc;

use crate::tensor::Tensor;
use crate::tensor::tracer::Tracer;
use crate::transform::context::InterpreterGuard;
use crate::transform::interpreter::Interpreter;
use crate::transform::tracer_payload::{Dual, TracerPayload};
use crate::transform::context::current_interpreter;
use crate::transform::jvp::JvpInterpreter;

/// jacobian-vector product transformation
pub fn jvp<F: Fn(Tensor) -> Tensor>(f: F, primal: Tensor, tangent: Option<Tensor>) -> (Tensor, Tensor) {
    // get the current interpreter
    let current = current_interpreter();
    let jvp_interpreter = Rc::new(JvpInterpreter { prev: current });
    let interpreter = Rc::new(Interpreter::Jvp(jvp_interpreter.clone()));
    
    // now the current interpreter is jvp interpreter
    let _guard = InterpreterGuard::new(interpreter);
    let aval = primal.aval();
    
    // wrap the primal and tangent as Jvp payload tracer
    let tracer = Tensor::Traced(
        Rc::new(
            Tracer::new(
                TracerPayload::Jvp { interpreter: jvp_interpreter.clone(), dual: Dual { primal, tangent } },
                aval
            )
        )
    );

    // push the tracer
    let output = f(tracer);
    let (primal, tangent) = match &output {
        Tensor::Traced(t) => {
            match t.payload() {
                // the output is traced with jvp...
                TracerPayload::Jvp { interpreter: other, dual } => {
                    if Rc::ptr_eq(&jvp_interpreter, other) {
                        // the output tracer is our jvp tracer
                        (dual.primal.clone(), dual.tangent.clone())
                    } else {
                        // the output tracer is from outer jvp tracer, which is constant
                        // for example, in d/dx (x * d/dy x)
                        // - d/dy x: x is a jvp tracer, but with different interpreter of d/dy 
                        (output, None)
                    }
                },
            }
        },
        // when the output is concrete (given tracer was not used in `f` and produces constant value)
        _ => (output, None)
    };
    let tangent = match tangent { Some(t) => t, None => Tensor::zeros_like(&primal) };
    (primal, tangent)
}

#[cfg(test)]
mod claude_tests {
//! tests for `jvp`
//! - single, higher-order and nested jvp
//! - values crossing interpreter boundaries (input / output x own tracer / other tracer / concrete)
//! - global interpreter restoration

use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::tensor::Tensor;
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
        let tangent = Some(Tensor::ones_like(&x));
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
            let (primal, _) = jvp(poly, x.clone(), Some(Tensor::ones_like(&x)));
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
        let (_, t1) = jvp(poly, s(2.0), Some(s(1.0)));
        let (_, t3) = jvp(poly, s(2.0), Some(s(3.0)));
        assert_eq!(values(&t3)[0], 3.0 * values(&t1)[0]);
    }

    #[test]
    fn no_tangent_gives_zeros() {
        let (primal, tangent) = jvp(poly, s(2.0), None);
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
            let (p, _) = jvp(|_y: Tensor| x.clone(), s(5.0), Some(s(1.0)));
            &p * &x
        }, s(3.0));
        assert_tensor(&out, &s(6.0));
    }

    /// output x concrete: d/dx 7 = 0, and the primal is the constant itself
    #[test]
    fn constant_function() {
        let (primal, tangent) = jvp(|_x: Tensor| s(7.0), s(1.0), Some(s(1.0)));
        assert_tensor(&primal, &s(7.0));
        assert_tensor(&tangent, &s(0.0));
    }

    /// the input is used but the output does not depend on it
    #[test]
    fn output_independent_of_input() {
        let (primal, tangent) = jvp(|x: Tensor| { let _unused = &x * &x; s(4.0) }, s(2.0), Some(s(1.0)));
        assert_tensor(&primal, &s(4.0));
        assert_tensor(&tangent, &s(0.0));
    }

    // ---- global interpreter restoration ----

    fn global_is_eval() -> bool { matches!(*current_interpreter(), Interpreter::Eval) }

    #[test]
    fn global_interpreter_restored_after_jvp() {
        let _ = jvp(poly, s(2.0), Some(s(1.0)));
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
            jvp(|x: Tensor| -> Tensor { let _ = &x * &x; panic!("panic inside jvp") }, s(2.0), Some(s(1.0)))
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
        let (primal, _) = jvp(|x: Tensor| s(10.0) - &x, s(3.0), Some(s(1.0)));
        assert_tensor(&primal, &s(7.0));
    }
 
    /// sub: 양쪽 다 상수 (None, None) -> tangent 0
    #[test]
    fn sub_of_constants() {
        let (primal, tangent) = jvp(|_x: Tensor| s(10.0) - s(4.0), s(3.0), Some(s(1.0)));
        assert_tensor(&primal, &s(6.0));
        assert_tensor(&tangent, &s(0.0));
    }
 
    /// x - x = 0, 미분도 0
    #[test]
    fn sub_self_is_zero() {
        let (primal, tangent) = jvp(|x: Tensor| &x - &x, s(3.0), Some(s(1.0)));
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
        let (primal, tangent) = jvp(|x: Tensor| -(-x), s(2.5), Some(s(1.0)));
        assert_tensor(&primal, &s(2.5));
        assert_tensor(&tangent, &s(1.0));
    }
 
    /// 상수의 neg: tangent None이 그대로 None -> 0
    #[test]
    fn neg_of_constant() {
        let (primal, tangent) = jvp(|_x: Tensor| -s(5.0), s(3.0), Some(s(1.0)));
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
 
}