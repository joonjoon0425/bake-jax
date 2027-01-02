//! `Program` term
//! - equals `Jaxpr` from Autodidax1
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Display;
use crate::array::scalar::ScalarValue;
use crate::ir::term::var::VarId;
use crate::primitive::map_primitive_to;
use crate::tensor::{Tensor, bind};
use crate::tensor::aval::{ShapedArray, aval_eval};
use super::var::Var;
use super::eqn::Eqn;
use super::atom::Atom;

/// `Program` term
/// - equals `Jaxpr` from Autodidax1
pub struct Program {
    consts_binders: Vec<Var>,
    in_binders: Vec<Var>,
    eqns: Vec<Eqn>,
    outs: Vec<Atom>,
}

impl Program {
    /// create a new `Program`
    pub fn new(consts_binders: Vec<Var>, in_binders: Vec<Var>, eqns: Vec<Eqn>, outs: Vec<Atom>) -> Self {
        Self { consts_binders, in_binders, eqns, outs }
    }

    /// return the type of `Program`
    /// # Panics
    /// - `consts_binders` contains same variable more than once
    /// - `in_binders` contains same variable more than once
    /// - `outs` has incompatible dtype and shape for some `eqns`
    /// - some `out_binders` of some `eqns` appears more than twice
    pub fn ty(&self) -> ProgramType {
        let mut env = BTreeSet::new();
        // put consts in env
        for consts in &self.consts_binders {
            assert!(!env.contains(&consts.id()), "Program::ty: the program has same consts in consts_binders");
            env.insert(consts.id());
        }

        for var in &self.in_binders {
            assert!(!env.contains(&var.id()), "Program::ty: the program has same variables in in_binders");
            env.insert(var.id());
        }

        // type checking part
        for eqn in &self.eqns {
            let in_tys = map_primitive_to(eqn.primitive(), |atom: &Atom|{
                atom.ty(&env)
            });
            let out_tys = aval_eval(&in_tys);
            assert_eq!(out_tys.len(), eqn.out_binders.len(), "Program::ty: out_tys.len() and eqn.out_binders.len() does not matches");
            // assertion
            for (out, out_ty) in eqn.out_binders().iter().zip(out_tys.iter()) {
                let out_aval = out.aval();
                assert_eq!(out_aval.dtype, out_ty.dtype, "Program::ty: out dtype and out_ty dtype does not matches: out: {:?}, out_ty: {:?}", out_aval.dtype, out_ty.dtype);
                assert_eq!(out_aval.shape, out_ty.shape, "Program::ty: out dtype and out_ty shape does not matches: out: {:?}, out_ty: {:?}", out_aval.shape, out_ty.shape);
            }
            for out in eqn.out_binders() {
                assert!(!env.contains(&out.id()), "Program::ty: the same out_binder variable appears more than twice: id: {}", out.id().0);
                env.insert(out.id());
            }
        }

        let consts_tys = self.consts_binders.iter().map(|v| v.aval()).collect();
        let in_tys = self.in_binders.iter().map(|v| v.aval()).collect();
        let out_tys = self.outs.iter().map(|a| a.ty(&env)).collect();

        ProgramType { consts_tys, in_tys, out_tys }
    }
}

impl Display for Program {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let consts_binders = self.consts_binders
            .iter()
            .map(|consts| { format!("{}", consts) }).collect::<Vec<_>>().join(" ");
        // use VarId for var name
        let in_binders = self.in_binders
            .iter()
            .map(|var| { format!("{}", var) }).collect::<Vec<_>>().join(" ");

        let mut eqns_str = Vec::with_capacity(self.eqns.len());

        for eqn in &self.eqns {
            let out_binders = &eqn.out_binders.iter().map(|var| {
                format!("{var}")
            })
            .collect::<Vec<_>>()
            .join(", ");

            eqns_str.push(format!("{out_binders} = {}", eqn.primitive));
        }

        let eqns_str = eqns_str.join("\n    ");

        let outs = self.outs.iter().map(|atom|{
            format!("{atom}")
        })
        .collect::<Vec<_>>()
        .join(", ");

        write!(
            f,
"{{ lambda {consts_binders}; {in_binders}. let
    {eqns_str}
   in ({outs},) }}",
            )
    }
}

/// `ProgramType` type
/// - type for the `Program` struct
pub struct ProgramType {
    consts_tys: Vec<ShapedArray>,
    in_tys: Vec<ShapedArray>,
    out_tys: Vec<ShapedArray>,
}

/// evaluate the program
/// - with debug assertion of type (the shape and dtype of given `Tensor` inputs)
pub fn eval_program(program: &Program, consts: Vec<Tensor>, args: Vec<Tensor>) -> Vec<Tensor> {
    assert_eq!(program.consts_binders.len(), consts.len(), "eval_program: consts_binders length and given consts length mismatch");
    assert_eq!(program.in_binders.len(), args.len(), "eval_program: in_binders length and args length mismatch");

    #[cfg(debug_assertions)] {
        for (pc, c) in program.consts_binders.iter().zip(&consts) {
            assert_eq!(pc.dtype(), c.dtype(), "eval_program: consts dtype mismatch: id: {}, expected {:?}, got {:?}", pc.id().0, pc.dtype(), c.dtype());
            assert_eq!(pc.shape(), c.shape(), "eval_program: consts shape mismatch: id: {}, expected {:?}, got {:?}", pc.id().0, pc.shape(), c.shape());
        }
        for (pa, a) in program.in_binders.iter().zip(&args) {
            assert_eq!(pa.dtype(), a.dtype(), "eval_program: input dtype mismatch: id: {}, expected {:?}, got {:?}", pa.id().0, pa.dtype(), a.dtype());
            assert_eq!(pa.shape(), a.shape(), "eval_program: input shape mismatch: id: {}, expected {:?}, got {:?}", pa.id().0, pa.shape(), a.shape());
        }
    }

    let mut env = BTreeMap::new();
    
    // put consts first
    for (consts_binder, const_val) in program.consts_binders.iter().zip(consts.into_iter()) {
        env.insert(consts_binder.id(), const_val);
    }
    
    for (in_binder, val) in program.in_binders.iter().zip(args.into_iter()) {
        env.insert(in_binder.id(), val);
    }

    for eqn in &program.eqns {
        let primitive = &eqn.primitive;
        let primitive = map_primitive_to(primitive, |atom| atom_to_tensor(&env, atom));
        let out = bind(primitive);
        for out_binder in &eqn.out_binders {
            env.insert(out_binder.id(), out.clone());
        }
    }

    let output = program.outs.iter().map(|atom| atom_to_tensor(&env, atom)).collect();
    output
}

/// return the closure corresponding to given program
pub fn program_into_fn(program: Program, consts: Vec<Tensor>) -> impl Fn(Vec<Tensor>) -> Vec<Tensor> {
    move |args: Vec<Tensor>| {
        eval_program(&program, consts.clone(), args)
    }
}

/// depending on the given `env`, creates tensor from atom
pub fn atom_to_tensor(env: &BTreeMap<VarId, Tensor>, atom: &Atom) -> Tensor {
    match atom {
        Atom::Var(var) => {
            env.get(&var.id()).expect(&format!("eval_program: cannot find var (id: {}) in env", var.id().0)).clone()
        },
        Atom::Lit(value) => {
            match value {
                ScalarValue::Bool(v) => Tensor::from_vec(vec![*v], vec![]),
                ScalarValue::I64(v) => Tensor::from_vec(vec![*v], vec![]),
                ScalarValue::F64(v) => Tensor::from_vec(vec![*v], vec![]),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitive::Primitive;
    use crate::tensor::DType;
    use crate::transform::{jvp, vmap};
    use crate::tree::Axes;

    fn var(shape: &[usize]) -> Var {
        Var::new(ShapedArray { shape: shape.to_vec(), dtype: DType::F64 })
    }

    /// 같은 변수를 여러 곳에서 쓰기 위해 clone (id까지 그대로 복사됨)
    fn atom(v: &Var) -> Atom { Atom::Var(v.clone()) }

    fn t(data: &[f64], shape: &[usize]) -> Tensor { Tensor::from_vec(data.to_vec(), shape.to_vec()) }

    fn assert_tensor(output: &Tensor, ans: &Tensor) {
        assert_eq!(format!("{output:?}"), format!("{ans:?}"));
    }

    /// { lambda ; x:f64[2]. let
    ///     y:f64[2] = mul x x
    ///     z:f64[2] = add y x
    ///   in (z,) }
    fn square_plus_x() -> Program {
        let (x, y, z) = (var(&[2]), var(&[2]), var(&[2]));
        let eqns = vec![
            Eqn::new(Primitive::Mul(atom(&x), atom(&x)), vec![y.clone()]),
            Eqn::new(Primitive::Add(atom(&y), atom(&x)), vec![z.clone()]),
        ];
        let outs = vec![atom(&z)];
        Program::new(vec![], vec![x], eqns, outs)
    }

    #[test]
    fn ty() {
        let ty = square_plus_x().ty();
        assert_eq!((ty.in_tys.len(), ty.out_tys.len()), (1, 1));
        assert_eq!(ty.out_tys[0].shape, vec![2]);
        assert_eq!(ty.out_tys[0].dtype, DType::F64);
    }

    /// 한 프로그램을 여러 번 실행
    #[test]
    fn run_twice() {
        let f = program_into_fn(square_plus_x(), vec![]);
        assert_tensor(&f(vec![t(&[2.0, 3.0], &[2])])[0], &t(&[6.0, 12.0], &[2]));
        assert_tensor(&f(vec![t(&[0.0, -1.0], &[2])])[0], &t(&[0.0, 0.0], &[2]));
    }

    /// d(x * x + x) = 2x + 1
    #[test]
    fn inside_transforms() {
        let f = program_into_fn(square_plus_x(), vec![]);
        let f = |x: Tensor| f(vec![x]).remove(0);

        let (y, dy) = jvp(&f, t(&[2.0, 3.0], &[2]), t(&[1.0, 1.0], &[2]));
        assert_tensor(&y, &t(&[6.0, 12.0], &[2]));
        assert_tensor(&dy, &t(&[5.0, 7.0], &[2]));

        let ys = vmap(&f, Axes::All(Some(0)))(t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]));
        assert_tensor(&ys, &t(&[2.0, 6.0, 12.0, 20.0], &[2, 2]));
    }

    #[test]
    fn display() {
        println!("{}", square_plus_x());
    }
}