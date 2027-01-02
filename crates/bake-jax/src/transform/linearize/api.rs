use std::cell::RefCell;
use std::rc::Rc;

use crate::array::Array;
use crate::ir::term::program::{Program, eval_program};
use crate::ir::term::var::Var;
use crate::tensor::Tensor;
use crate::tensor::tracer::{Dual, LinearizeTracer, RecordTracer, Tracer};
use crate::transform::context::{InterpreterGuard, current_interpreter};
use crate::transform::interpreter::Interpreter;
use crate::transform::linearize::LinearizeInterpreter;
use crate::transform::record::{IrBuilder, RecordInterpreter};
use crate::tree::{Tree, tree_flatten, tree_unflatten};

/// linearization transformation
/// - similar to jvp, but instead of getting input as tangent, returns the function that computes the tangent at `primal`
/// # Arguments
/// - f: function to differentiate
/// - primal: x of df(x) v
/// # Returns
/// - tuple of f(primal) and linearized f (taylor expansion with degree 1) at point primal
pub fn linearize<Input: Tree, Output: Tree, F: Fn(Input) -> Output>(f: F, primal: Input) -> (Output, impl Fn(Input) -> Output) {
    let (output, (program, consts_value, output_structure)) = linearize_with_program(f, primal);
    
    let linearized = move |input: Input| {
        let (input_flattened, _) = tree_flatten(input);
        let output_flattened = eval_program(&program, consts_value.clone(), input_flattened);
        tree_unflatten(&output_structure, output_flattened)
    };

    (output, linearized)
}

pub(crate) fn linearize_with_program<Input: Tree, Output: Tree, F: Fn(Input) -> Output>(f: F, primal: Input) -> (Output, (Program, Vec<Tensor>, Output::Structure)) {
    // get current interpreter
    let current = current_interpreter();
    let builder = RefCell::new(IrBuilder::new());
    let record_interpreter = Rc::new(RecordInterpreter { builder });
    let linearize_interpreter = Rc::new(LinearizeInterpreter { prev: current.clone(), record: record_interpreter });

    // change global interpreter
    let guard = InterpreterGuard::new(Rc::new(Interpreter::Linearize(linearize_interpreter.clone())));

    // flatten input tree
    let (flattened_primal, primal_structure) = tree_flatten(primal);
    // prepare flattened tangent record tracers
    let mut in_binders = Vec::with_capacity(flattened_primal.len());
    // prepare flattened tracers
    let mut flattened_tracer = Vec::with_capacity(flattened_primal.len());

    for primal in flattened_primal.into_iter() {
        let aval = primal.aval();
        let var = Var::new(aval.clone());
        let tangent = Some(
            Tensor::Traced(
                Rc::new(
                    Tracer::Record(
                        RecordTracer { interpreter: linearize_interpreter.record.clone(), var: var.clone() }
                    )
                )
            )
        );
        let dual = Dual { primal, tangent };
        let tracer = Tensor::Traced(
            Rc::new(
                Tracer::Linearize(
                    LinearizeTracer::new(linearize_interpreter.clone(), dual, aval)
                )
            )
        );
        in_binders.push(var);
        flattened_tracer.push(tracer);
    }

    let tracer = tree_unflatten(&primal_structure, flattened_tracer);
    let output = f(tracer);
    drop(guard);

    let (flattened_output, output_structure) = tree_flatten(output);

    let mut primal_output = Vec::with_capacity(flattened_output.len());
    let mut tangent_output_atom = Vec::with_capacity(flattened_output.len());

    for output in flattened_output {
        let (pri, tan) = match output {
            Tensor::Concrete(a) => {
                let zeros = Tensor::Concrete(Rc::new(Array::zeros_like(a.aval())));
                let tangent = RecordInterpreter::to_atom(linearize_interpreter.record.clone(), zeros);
                (Tensor::Concrete(a), tangent)
            },
            Tensor::Traced(t) => {
                match &*t {
                    Tracer::Linearize(linear_t) if Rc::ptr_eq(&linearize_interpreter, &linear_t.interpreter) => {
                        let tangent = linear_t.dual.tangent.clone().unwrap_or_else(|| Tensor::Concrete(Rc::new(Array::zeros_like(linear_t.aval()))));
                        let tangent = RecordInterpreter::to_atom(linearize_interpreter.record.clone(), tangent);
                        (linear_t.dual.primal.clone(), tangent)
                    },
                    _ => {
                        let zeros = Tensor::Concrete(Rc::new(Array::zeros_like(t.aval())));
                        let tangent = RecordInterpreter::to_atom(linearize_interpreter.record.clone(), zeros);
                        (Tensor::Traced(t), tangent)
                    }
                }
            }
        };
        primal_output.push(pri);
        tangent_output_atom.push(tan);
    }

    let primal = tree_unflatten(&output_structure, primal_output);

    let mut builder = linearize_interpreter.record.builder.borrow_mut();
    let eqns = builder.take_eqns();
    let (consts_binders, consts_value): (Vec<Var>, Vec<Tensor>) = builder.take_consts().into_iter().collect();

    let program = Program::new(consts_binders, in_binders, eqns, tangent_output_atom);
    // check if the created program is correct...
    program.ty();
    (primal, (program, consts_value, output_structure))
}

#[cfg(test)]
mod claude_tests {
    //! `linearize` 테스트
    //! - 손으로 구한 답, `jvp`, 두 가지와 비교
    //! - 겹친 미분에서 안쪽과 바깥쪽이 섞이지 않는지

    use std::cell::Cell;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::rc::Rc;

    use crate::array::Array;
    use crate::array::storage::Storage;
    use crate::ir::term::program::eval_program;
    use crate::tensor::{DType, Tensor, TensorReductionOps, TensorViewOps};
    use crate::transform::{jvp, linearize, record, vmap};
    use crate::tree::{Axes, Tree, tree_flatten};

    fn t(data: &[f64], shape: &[usize]) -> Tensor { Tensor::from_vec(data.to_vec(), shape.to_vec()) }
    fn v(data: &[f64]) -> Tensor { t(data, &[data.len()]) }
    fn x() -> Tensor { v(&[3.0, 4.0]) }
    fn dx() -> Tensor { v(&[1.0, 2.0]) }
    fn c() -> Tensor { v(&[10.0, 20.0]) }
    fn ones() -> Tensor { v(&[1.0, 1.0]) }
    fn zeros() -> Tensor { v(&[0.0, 0.0]) }

    /// (shape, 값). tracer가 남아 있으면 panic
    fn values<T: Tree>(tree: T) -> Vec<(Vec<usize>, Vec<f64>)> {
        tree_flatten(tree).0.into_iter().map(|tensor| {
            let Tensor::Concrete(array) = tensor else { panic!("tracer가 밖으로 나옴") };
            let array = array.contiguous();
            let Storage::F64(data) = &*array.storage else { panic!("F64가 아님") };
            (array.shape().to_vec(), data.clone())
        }).collect()
    }

    #[track_caller]
    fn assert_tree<T: Tree>(output: T, answer: T) { assert_eq!(values(output), values(answer)); }

    /// `linearize`와 `jvp`가 같은지
    #[track_caller]
    fn assert_same_as_jvp<I: Tree + Clone, O: Tree>(f: impl Fn(I) -> O, primal: I, tangent: I) {
        let (y, f_lin) = linearize(&f, primal.clone());
        assert_tree((y, f_lin(tangent.clone())), jvp(&f, primal, tangent));
    }

    /// 원소별 함수의 기울기
    fn slope(f: impl Fn(Tensor) -> Tensor, x: Tensor) -> Tensor {
        let ones = Tensor::ones(x.shape().to_vec(), DType::F64);
        linearize(f, x).1(ones)
    }

    fn panics<R>(f: impl FnOnce() -> R) -> bool { catch_unwind(AssertUnwindSafe(f)).is_err() }

    // ---- 손으로 구한 답 ----

    /// x^3 + x → (3x^2 + 1) dx
    #[test]
    fn cubic() {
        let (y, f_lin) = linearize(|x: Tensor| &x * &x * &x + &x, x());
        assert_tree(y, v(&[30., 68.]));
        assert_tree(f_lin(dx()), v(&[28., 98.]));
    }

    /// sum(x * c) → sum(c * dx)
    #[test]
    fn dot_with_constant() {
        let (y, f_lin) = linearize(|x: Tensor| (&x * &c()).reduce_sum(vec![0]), x());
        assert_tree(y, t(&[110.], &[]));
        assert_tree(f_lin(dx()), t(&[50.], &[]));
    }

    // ---- 선형 함수인지 ----

    #[test]
    fn reusable_and_linear() {
        let (_, f) = linearize(|x: Tensor| &x * &x * &x - &x, x());
        let (a, b) = (dx(), v(&[-3., 0.5]));
        assert_tree(f(a.clone()), f(a.clone()));           // 여러 번 불러도 같음
        assert_tree(f(zeros()), zeros());                  // f(0) = 0
        assert_tree(f(&a + &b), f(a.clone()) + f(b));      // f(a + b) = f(a) + f(b)
        assert_tree(f(&a * &v(&[2., 2.])), f(a) * v(&[2., 2.]));
    }

    /// 원래 함수는 한 번만 실행되고, primal 계산은 `f_lin`에 들어가지 않음
    #[test]
    fn primal_is_computed_once() {
        let count = Cell::new(0);
        let (_, f_lin) = linearize(|x: Tensor| { count.set(count.get() + 1); (&x + &c()) * (&x + &c()) }, x());
        f_lin(dx());
        f_lin(dx());
        assert_eq!(count.get(), 1);

        // primal의 add 두 번과 mul이 빠지고 dx * b + dx * a만 남아야 함
        let (program, _, _) = record(f_lin, dx());
        assert_eq!(program.to_string().matches(" = ").count(), 3, "\n{program}");
    }

    // ---- jvp와 비교 ----

    #[test]
    fn every_primitive() {
        assert_same_as_jvp(|(a, b): (Tensor, Tensor)| &a + &b, (x(), c()), (dx(), ones()));
        assert_same_as_jvp(|(a, b): (Tensor, Tensor)| &a - &b, (x(), c()), (dx(), ones()));
        assert_same_as_jvp(|(a, b): (Tensor, Tensor)| &a * &b, (x(), c()), (dx(), ones()));
        assert_same_as_jvp(|x: Tensor| -x, x(), dx());
        assert_same_as_jvp(|x: Tensor| x.broadcast_in_dim(vec![3, 2], vec![1]), x(), dx());
        let m = t(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
        assert_same_as_jvp(|x: Tensor| x.reduce_sum(vec![0]), m.clone(), m);
    }

    /// 한쪽에만 tangent가 있을 때. 순서가 중요한 `Sub`는 양쪽 모두 확인
    #[test]
    fn one_side_constant() {
        let fs: [fn(Tensor) -> Tensor; 6] = [
            |x| &x + &c(), |x| &c() + &x,
            |x| &x - &c(), |x| &c() - &x,
            |x| &x * &c(), |x| &c() * &x,
        ];
        for f in fs { assert_same_as_jvp(f, x(), dx()); }
    }

    #[test]
    fn zero_tangents() {
        assert_same_as_jvp(|_: Tensor| c(), x(), dx());                       // 상수만 반환
        assert_same_as_jvp(|x: Tensor| (&c() * &c(), x), x(), dx());          // 입력과 무관한 계산
        assert_same_as_jvp(|(a, _): (Tensor, Tensor)| &a * &a, (x(), c()), (dx(), ones())); // 안 쓰는 입력
        assert_same_as_jvp(|x: Tensor| x, x(), dx());                         // 입력 그대로
    }

    #[test]
    fn tree_input_and_output() {
        let f = |(a, b): (Tensor, Vec<Tensor>)| (vec![&a * &b[0], b[1].clone()], &a - &b[1]);
        assert_same_as_jvp(f, (x(), vec![c(), ones()]), (dx(), vec![ones(), c()]));
    }

    // ---- 겹친 미분 ----

    /// x^4 → 4x^3, 12x^2, 24x
    #[test]
    fn higher_order() {
        let f = |x: Tensor| &x * &x * &x * &x;
        assert_tree(slope(f, x()), v(&[108., 256.]));
        assert_tree(slope(|x| slope(f, x), x()), v(&[108., 192.]));
        assert_tree(slope(|x| slope(|x| slope(f, x), x), x()), v(&[72., 96.]));
    }

    #[test]
    fn mixed_with_jvp() {
        let f = |x: Tensor| &x * &x * &x;                     // f'' = 6x
        let f_jvp = |x: Tensor| jvp(f, x, ones()).1;
        assert_tree(slope(f_jvp, x()), v(&[18., 24.]));
        assert_tree(jvp(|x| slope(f, x), x(), ones()).1, v(&[18., 24.]));
    }

    /// 안쪽 함수가 바깥의 x를 쓸 때. d/dx [d/dy (x * y)] = 1
    #[test]
    fn inner_uses_outer_variable() {
        let out = slope(|x| slope(|y| &x * &y, c()), x());
        assert_tree(out, ones());
    }

    /// 안쪽 함수가 바깥의 x를 그대로 반환할 때
    /// - 전체는 f(x) = x와 같으니 바깥의 미분은 살아 있어야 하고
    /// - 안쪽의 tangent는 0이어야 함
    #[test]
    fn inner_returns_outer_variable() {
        let (y, f_lin) = linearize(|x: Tensor| linearize(|_: Tensor| x.clone(), c()).0, x());
        assert_tree((y, f_lin(dx())), (x(), dx()));

        let (y, f_lin) = linearize(|x: Tensor| linearize(|_: Tensor| x.clone(), c()).1(ones()), x());
        assert_tree((y, f_lin(dx())), (zeros(), zeros()));

        // 한쪽이 jvp일 때
        let (y, f_lin) = linearize(|x: Tensor| jvp(|_: Tensor| x.clone(), c(), ones()).0, x());
        assert_tree((y, f_lin(dx())), (x(), dx()));
        assert_tree(jvp(|x: Tensor| linearize(|_: Tensor| x.clone(), c()).0, x(), dx()), (x(), dx()));
    }

    // ---- vmap, record와 함께 ----

    #[test]
    fn with_vmap() {
        let axis0 = || Axes::All(Some(0));
        let cube = |x: Tensor| &x * &x * &x;
        assert_same_as_jvp(|x: Tensor| vmap(cube, axis0())(x), x(), dx());

        // 원소마다 기울기 구하기: 3x^2
        assert_tree(vmap(|x: Tensor| slope(cube, x), axis0())(x()), v(&[27., 48.]));

        // f_lin에 단위벡터들을 넣으면 야코비안: diag(2x)
        let (_, f_lin) = linearize(|x: Tensor| &x * &x, x());
        let eye = t(&[1., 0., 0., 1.], &[2, 2]);
        assert_tree(vmap(f_lin, axis0())(eye), t(&[6., 0., 0., 8.], &[2, 2]));
    }

    /// 기록한 프로그램을 다른 x로 실행해도 그 x에서의 기울기가 나와야 함
    #[test]
    fn inside_record() {
        let (program, consts, _) = record(|x: Tensor| slope(|y| &y * &y * &y, x), x());
        for (x, answer) in [(x(), v(&[27., 48.])), (ones(), v(&[3., 3.]))] {
            assert_tree(eval_program(&program, consts.clone(), vec![x]), vec![answer]);
        }
    }

    // ---- 잘못된 입력과 뒷정리 ----

    #[cfg(debug_assertions)]
    #[test]
    fn rejects_wrong_tangent() {
        let (_, f_lin) = linearize(|x: Tensor| &x * &x, x());
        assert!(panics(|| f_lin(v(&[1., 2., 3.]))), "shape이 다른 tangent");
        assert!(panics(|| f_lin(Tensor::ones(vec![2], DType::I64))), "dtype이 다른 tangent");
    }

    #[test]
    fn interpreter_is_restored() {
        let _ = linearize(|x: Tensor| &x * &x, x());
        assert_tree(x() + x(), v(&[6., 8.]));

        // 함수 안에서 panic해도
        assert!(panics(|| linearize(|x: Tensor| &x + &v(&[1., 2., 3.]), x()).0));
        assert_tree(x() + x(), v(&[6., 8.]));
    }

    /// residual은 `f_lin`이 살아 있는 동안만 남아 있어야 함
    #[test]
    fn residuals_are_freed() {
        let array = Rc::new(Array::ones(vec![2], DType::F64));
        let c = Tensor::Concrete(array.clone());
        let (_, f_lin) = linearize(|x: Tensor| &x * &c, x());
        assert!(Rc::strong_count(&array) > 2);
        drop(f_lin);
        assert_eq!(Rc::strong_count(&array), 2); // `array`와 `c`
    }
}