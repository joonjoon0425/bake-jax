use std::cell::RefCell;
use std::rc::Rc;

use crate::ir::term::var::Var;
use crate::tensor::Tensor;
use crate::tensor::tracer::{RecordTracer, Tracer};
use crate::transform::context::InterpreterGuard;
use crate::transform::interpreter::Interpreter;
use crate::transform::record::RecordInterpreter;
use crate::transform::record::interpreter::IrBuilder;
use crate::tree::{Tree, tree_flatten, tree_unflatten};
use crate::ir::term::program::Program;

/// intermeditate representation record transformation
pub fn record<Input: Tree, Output: Tree, F: Fn(Input) -> Output>(f: F, input: Input) -> (Program, Vec<Tensor>, Output::Structure) {
    // create new builder and interpreter
    let builder = RefCell::new(IrBuilder::new());
    let record_interpreter = Rc::new(RecordInterpreter { builder });
    let guard = InterpreterGuard::new(Rc::new(Interpreter::Record(record_interpreter.clone())));

    let (flattened_input, input_structure) = tree_flatten(input);
    let mut flattened_tracer = Vec::with_capacity(flattened_input.len());
    // create new `Var`s for inputs and wrap them with `RecordTracer`
    let input_binders: Vec<_> = flattened_input.into_iter().map(|input_tensor| Var::new(input_tensor.aval())).collect();
    for var in input_binders.iter() {
        let tracer = Tensor::Traced(Rc::new(Tracer::Record(RecordTracer::new(record_interpreter.clone(), var.clone()))));
        flattened_tracer.push(tracer);
    }

    // run the function with fake inputs (tracers) and get out
    // the equations are recorded in interpreter's builder.eqns
    let tracer = tree_unflatten(&input_structure, flattened_tracer);
    let output = f(tracer);
    drop(guard);

    let (output_flattened, output_structure) = tree_flatten(output);
    let mut output_atom_flattened = Vec::with_capacity(output_flattened.len());
    for output in output_flattened {
        let output = RecordInterpreter::to_atom(record_interpreter.clone(), output);
        output_atom_flattened.push(output);
    }

    let mut builder = record_interpreter.builder.borrow_mut();
    let eqns = builder.take_eqns();
    let (consts_binders, consts_value): (Vec<Var>, Vec<Tensor>) = builder.take_consts().into_iter().collect();
    
    let program = Program::new(consts_binders, input_binders, eqns, output_atom_flattened);
    // check if the created program is correct...
    program.ty();
    (program, consts_value, output_structure)
}

#[cfg(test)]
mod claude_tests {
    //! `record` 테스트
    //! - 기록한 프로그램을 실행하면 원래 함수와 같은 결과가 나오는지
    //! - 무엇이 수식으로 적히고, 무엇이 상수로 잡히는지

    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::rc::Rc;

    use crate::array::Array;
    use crate::array::storage::Storage;
    use crate::ir::term::program::{Program, eval_program, program_into_fn};
    use crate::tensor::{DType, Tensor, TensorReductionOps, TensorViewOps};
    use crate::transform::{jvp, record, vmap};
    use crate::tree::{Axes, Tree, tree_flatten, tree_unflatten};

    fn t(data: &[f64], shape: &[usize]) -> Tensor { Tensor::from_vec(data.to_vec(), shape.to_vec()) }
    fn v(data: &[f64]) -> Tensor { t(data, &[data.len()]) }
    fn x() -> Tensor { v(&[3.0, 4.0]) }
    fn c() -> Tensor { v(&[10.0, 20.0]) }

    /// (shape, 값). tracer가 남아 있으면 panic
    fn values<T: Tree>(tree: T) -> Vec<(Vec<usize>, Vec<f64>)> {
        tree_flatten(tree).0.into_iter().map(|tensor| {
            let Tensor::Concrete(array) = tensor else { panic!("tracer가 밖으로 나옴") };
            let array = array.contiguous();
            let Storage::F64(data) = &*array.storage else { panic!("F64가 아님") };
            (array.shape().to_vec(), data.clone())
        }).collect()
    }

    /// `f`를 기록해서 실행한 결과가 `f`를 직접 부른 것과 같은지
    #[track_caller]
    fn assert_same<I: Tree + Clone, O: Tree>(f: impl Fn(I) -> O, input: I) {
        let (program, consts, structure) = record(&f, input.clone());
        let out: O = tree_unflatten(&structure, eval_program(&program, consts, tree_flatten(input.clone()).0));
        assert_eq!(values(out), values(f(input)), "\n{program}");
    }

    /// `f`를 기록하고 바로 실행
    fn run(f: impl Fn(Tensor) -> Tensor, input: Tensor) -> Tensor {
        let (program, consts, _) = record(f, input.clone());
        eval_program(&program, consts, vec![input]).remove(0)
    }

    /// 수식에 나온 연산 이름들. `var3:F64[2] = mul var1 var2` → `mul`
    fn ops(program: &Program) -> Vec<String> {
        program.to_string().lines()
            .filter_map(|line| line.split_once(" = "))
            .map(|(_, rhs)| rhs.split([' ', '[']).next().unwrap().to_string())
            .collect()
    }

    fn panics<R>(f: impl FnOnce() -> R) -> bool { catch_unwind(AssertUnwindSafe(f)).is_err() }

    // ---- 결과가 같은지 ----

    #[test]
    fn every_primitive() {
        assert_same(|x: Tensor| &x + &x, x());
        assert_same(|x: Tensor| &x - &c(), x());
        assert_same(|x: Tensor| &x * &x, x());
        assert_same(|x: Tensor| -x, x());
        assert_same(|x: Tensor| x.broadcast_in_dim(vec![3, 2], vec![1]), x());
        assert_same(|x: Tensor| x.reduce_sum(vec![0]), t(&[1., 2., 3., 4., 5., 6.], &[2, 3]));
    }

    #[test]
    fn composed() {
        assert_same(|x: Tensor| &x * &x + &x, x());
        assert_same(|x: Tensor| (&x * &x).reduce_sum(vec![0]).broadcast_in_dim(vec![2], vec![]) - &x, x());
    }

    #[test]
    fn outputs_without_any_operation() {
        assert_same(|x: Tensor| x, x());            // 입력 그대로
        assert_same(|_: Tensor| c(), x());          // 상수만
        assert_same(|x: Tensor| (x.clone(), x), x()); // 같은 것을 두 번
    }

    #[test]
    fn tree_input_and_output() {
        let f = |(a, b): (Tensor, Vec<Tensor>)| (vec![&a * &b[0], b[1].clone()], &a - &b[1]);
        assert_same(f, (x(), vec![c(), v(&[5., 6.])]));
    }

    /// 기록할 때 쓴 값이 프로그램에 박혀 있으면 안 됨
    #[test]
    fn runs_with_other_inputs() {
        let (program, consts, _) = record(|x: Tensor| &x * &x + &c(), x());
        let f = program_into_fn(program, consts);
        assert_eq!(values(f(vec![v(&[1., 2.])])), values(vec![v(&[11., 24.])]));
        assert_eq!(values(f(vec![v(&[0., 1.])])), values(vec![v(&[10., 21.])]));
    }

    // ---- 무엇이 적히는지 ----

    #[test]
    fn records_in_execution_order() {
        let (program, consts, _) = record(|x: Tensor| -(&x * &x + &x), x());
        assert_eq!(ops(&program), ["mul", "add", "neg"]);
        assert!(consts.is_empty());
    }

    /// 함수는 한 번만 실행되고, 기록 중에는 실제 계산이 일어나지 않음
    #[test]
    fn function_sees_tracers_once() {
        let count = std::cell::Cell::new(0);
        record(|x: Tensor| {
            count.set(count.get() + 1);
            let y = &x * &x;
            assert!(matches!(y, Tensor::Traced(_)));
            y
        }, x());
        assert_eq!(count.get(), 1);
    }

    /// 밖에서 온 배열은 값 그대로 상수가 됨
    #[test]
    fn captured_array_becomes_const() {
        let c = c();
        let (program, consts, _) = record(|x: Tensor| &x * &c, x());
        assert_eq!(ops(&program), ["mul"]);
        assert_eq!(values(consts), values(vec![c]));

        // 상수는 프로그램에 박히지 않으니 바꿔 끼울 수 있음
        let out = eval_program(&program, vec![v(&[1., 1.])], vec![x()]);
        assert_eq!(values(out), values(vec![x()]));
    }

    #[test]
    fn consts_and_args_are_checked() {
        let (program, consts, _) = record(|x: Tensor| &x * &c(), x());
        assert!(panics(|| eval_program(&program, vec![], vec![x()])), "상수 개수");
        assert!(panics(|| eval_program(&program, consts.clone(), vec![])), "입력 개수");
        #[cfg(debug_assertions)] {
            assert!(panics(|| eval_program(&program, consts.clone(), vec![v(&[1., 2., 3.])])), "입력 shape");
            assert!(panics(|| eval_program(&program, consts.clone(), vec![Tensor::ones(vec![2], DType::I64)])), "입력 dtype");
            assert!(panics(|| eval_program(&program, vec![v(&[1., 2., 3.])], vec![x()])), "상수 shape");
        }
    }

    // ---- 다른 변환과 함께 ----

    #[test]
    fn records_through_jvp_and_vmap() {
        let ones = || v(&[1., 1.]);
        assert_same(|x: Tensor| jvp(|y: Tensor| &y * &y * &y, x, ones()), x());
        assert_same(|x: Tensor| jvp(|x: Tensor| jvp(|y: Tensor| &y * &y * &y, x, ones()).1, x, ones()).1, x());
        assert_same(|x: Tensor| vmap(|y: Tensor| &y * &y + &y, Axes::All(Some(0)))(x), x());
    }

    /// 안쪽 record에서는 바깥의 tracer가 상수로 잡힘
    #[test]
    fn nested_record() {
        assert_same(|x: Tensor| run(|y| &y * &x + &c(), c()), x());
    }

    #[test]
    fn jvp_and_vmap_of_recorded_program() {
        // 입력에 대해: d(x^2) = 2x dx
        let (y, dy) = jvp(|x: Tensor| run(|x| &x * &x, x), x(), v(&[1., 2.]));
        assert_eq!(values((y, dy)), values((v(&[9., 16.]), v(&[6., 16.]))));

        // 상수로 잡힌 값에 대해: d(3w) = 3 dw
        let (y, dy) = jvp(|w: Tensor| run(|x| &x * &w, x()), c(), v(&[1., 1.]));
        assert_eq!(values((y, dy)), values((v(&[30., 80.]), v(&[3., 4.]))));

        let y = vmap(|x: Tensor| run(|x| &x * &x, x), Axes::All(Some(0)))(x());
        assert_eq!(values(y), values(v(&[9., 16.])));
    }

    // ---- 뒷정리 ----

    #[test]
    fn interpreter_is_restored() {
        record(|x: Tensor| &x + &x, x());
        assert_eq!(values(x() + x()), values(v(&[6., 8.])));

        // 함수 안에서 panic해도
        assert!(panics(|| record(|x: Tensor| &x + &v(&[1., 2., 3.]), x())));
        assert_eq!(values(x() + x()), values(v(&[6., 8.])));
    }

    /// 순환 참조가 생기면 상수의 메모리가 해제되지 않음
    #[test]
    fn consts_are_freed() {
        let array = Rc::new(Array::ones(vec![2], DType::F64));
        let c = Tensor::Concrete(array.clone());

        drop(record(|x: Tensor| &x * &c, x()));
        assert_eq!(Rc::strong_count(&array), 2); // `array`와 `c`

        // tracer를 밖으로 빼돌려도
        let leaked = std::cell::RefCell::new(None);
        record(|x: Tensor| { let y = &x * &c; *leaked.borrow_mut() = Some(y.clone()); y }, x());
        assert_eq!(Rc::strong_count(&array), 2);
    }
}