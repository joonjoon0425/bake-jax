//! `Program` term
//! - equals `Jaxpr` from Autodidax1
use std::collections::{BTreeMap, BTreeSet};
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
    in_binders: Vec<Var>,
    eqns: Vec<Eqn>,
    outs: Vec<Atom>,
}

impl Program {
    /// return the type of `Program`
    /// # Panics
    /// - `in_binders` contains same variable more than once
    /// - `outs` has incompatible dtype and shape for some `eqns`
    /// - some `out_binders` of some `eqns` has unbounded variable 
    pub fn ty(&self) -> ProgramType {
        let mut env = BTreeSet::new();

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
            assert_eq!(out_tys.len(), eqn.out_binders.len(), "Program::ty: out_ty.len() and eqn.outs.len() does not matches");
            // assertion
            for (out, out_ty) in eqn.out_binders().iter().zip(out_tys.iter()) {
                let out_aval = out.aval();
                assert_eq!(out_aval.dtype, out_ty.dtype, "Program::ty: out dtype and out_ty dtype does not matches: out: {:?}, out_ty: {:?}", out_aval.dtype, out_ty.dtype);
                assert_eq!(out_aval.shape, out_ty.shape, "Program::ty: out dtype and out_ty shape does not matches: out: {:?}, out_ty: {:?}", out_aval.shape, out_ty.shape);
            }
            for out in eqn.out_binders() {
                assert!(!env.contains(&out.id()), "Program::ty: the out_binder variable is unbounded: id: {}", out.id().0);
                env.insert(out.id());
            }
        }

        let in_tys = self.in_binders.iter().map(|v| v.aval()).collect();
        let out_tys = self.outs.iter().map(|a| a.ty(&env)).collect();

        ProgramType { in_tys, out_tys }
    }
}

/// `ProgramType` type
/// - type for the `Program` struct
pub struct ProgramType {
    in_tys: Vec<ShapedArray>,
    out_tys: Vec<ShapedArray>,
}

/// evaluate the program
pub fn eval_program(program: &Program, args: Vec<Tensor>) -> Vec<Tensor> {
    let mut env = BTreeMap::new();
    assert_eq!(program.in_binders.len(), args.len(), "eval_program: in_binders length and args length mismatch");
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
pub fn program_into_fn(program: Program) -> impl Fn(Vec<Tensor>) -> Vec<Tensor> {
    move |args: Vec<Tensor>| {
        eval_program(&program, args)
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