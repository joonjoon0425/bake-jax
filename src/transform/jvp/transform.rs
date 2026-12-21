use std::rc::Rc;

use crate::tensor::Tensor;
use crate::tensor::tracer::Tracer;
use crate::transform::guard::InterpreterGuard;
use crate::transform::interpreter::{Interpreter, TracerPayload, get_global_interpreter};
use crate::transform::jvp::JvpInterpreter;

/// jacobian-vector product transformation
pub fn jvp<F: Fn(Tensor) -> Tensor>(f: F, primal: Tensor, tangent: Option<Tensor>) -> (Tensor, Tensor) {
    // get the current interpreter
    let current = get_global_interpreter();
    let jvp_interpreter = Rc::new(JvpInterpreter { prev: current });
    let interpreter = Rc::new(Interpreter::Jvp(jvp_interpreter.clone()));
    
    // now the current interpreter is jvp interpreter
    let _guard = InterpreterGuard::new(interpreter);
    let aval = primal.aval();
    
    // wrap the primal and tangent as Jvp payload tracer
    let tracer = Tensor::Traced(
        Rc::new(
            Tracer::new(
                TracerPayload::Jvp { interpreter: jvp_interpreter.clone(), primal, tangent },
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
                TracerPayload::Jvp { primal, tangent, interpreter: other } => {
                    if Rc::ptr_eq(&jvp_interpreter, other) {
                        // the output tracer is our jvp tracer
                        (primal.clone(), tangent.clone())
                    } else {
                        // the output tracer is from outer jvp tracer, which is constant
                        // for example, in d/dx (x * d/dy x)
                        // - d/dy x: x is a jvp tracer, but with different interpreter of d/dy 
                        (output, None)
                    }
                },
                // the tracer is not jvp, thus constant
                _ => (output, None)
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
use crate::tensor::concrete::storage::Storage;
use crate::transform::interpreter::{Interpreter, get_global_interpreter};
use crate::transform::jvp;

    /// scalar tensor
    fn s(v: f64) -> Tensor { Tensor::from_vec(vec![v], vec![]) }

    /// f64 values of a concrete tensor
    fn values(t: &Tensor) -> Vec<f64> {
        match t {
            Tensor::Concrete(a) => match &a.storage {
                Storage::F64(v) => v.clone(),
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

    fn global_is_eval() -> bool { matches!(*get_global_interpreter(), Interpreter::Eval) }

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
}