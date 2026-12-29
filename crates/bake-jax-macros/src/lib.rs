use proc_macro::TokenStream;
use syn::{DeriveInput, parse_macro_input};

mod tree;

/// derive `Tree`
/// - for generics, write the bounds manually
#[proc_macro_derive(Tree)]
pub fn derive_tree(input: TokenStream) -> TokenStream {
    let ast = parse_macro_input!(input as DeriveInput);
    tree::expand(&ast)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}