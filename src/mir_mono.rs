use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CompileError, ElemTy, Kernel};
use crate::poll_mealy::lower_mealy_segment_kernel;
use crate::rust_fe::{bal_toks, find_brace, id_s, lex_rust_with_lines, scalar_spec_by_name, sym, Tok};

pub fn project_discriminants8(tags: &[u64; 8], masks: &[u64; 8], out: &mut [u64; 8]) {
    for idx in 0..8usize {
        out[idx] = tags[idx] & masks[idx];
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MonoParamKind {
    Scalar(ElemTy),
    ByteSlice8 { mutable: bool },
    WordFrame8 { mutable: bool },
    Discriminant64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MonoParam {
    pub name: String,
    pub kind: MonoParamKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MonoFnPlan {
    pub fn_name: String,
    pub is_async: bool,
    pub has_generics: bool,
    pub has_poly_or_adt: bool,
    pub has_loops: bool,
    pub has_await: bool,
    pub body_pos: usize,
    pub const_bindings: Vec<(String, i64)>,
    pub arr_caps: BTreeMap<String, i64>,
    pub params: Vec<MonoParam>,
    pub ret_checked: bool,
    pub has_ret_val: bool,
}

fn is_mono_prim_type_slice(ts: &[Tok], tag: &[usize], known_structs: &BTreeSet<String>) -> bool {
    let _ = tag.len();
    let is_prim = |n: &str| scalar_spec_by_name(n).is_some() || matches!(n, "str" | "String");
    if ts.is_empty() {
        return true;
    }
    if ts.iter().any(|t| sym(Some(t)) == Some("::") || matches!(id_s(Some(t)), Some("impl" | "dyn" | "Self"))) {
        return false;
    }
    ts.iter().all(|t| match t {
        Tok::Id(id) => matches!(id.as_str(), "mut" | "Vec" | "Option" | "Result")
            || is_prim(id)
            || known_structs.contains(id),
        _ => true,
    })
}

fn classify_param_proj(ts: &[Tok], tag: &[usize]) -> MonoParamKind {
    let _ = tag.len();
    let is_mut = ts.iter().any(|t| id_s(Some(t)) == Some("mut"));
    let has_u8 = ts.iter().any(|t| matches!(id_s(Some(t)), Some("u8" | "Lease" | "LeaseMut" | "Vector" | "VectorUsize")));
    let has_ref_or_slice = ts.iter().any(|t| matches!(sym(Some(t)), Some("&" | "["))
        || matches!(id_s(Some(t)), Some("impl" | "Vec" | "Vector" | "VectorUsize" | "MaybeUninitSlice")));
    if ts.len() == 1 {
        if let Some(id) = id_s(ts.first()) {
            if let Some(et) = ElemTy::from_rust_name(id) {
                return MonoParamKind::Scalar(et);
            }
            if matches!(id, "usize" | "isize" | "u64" | "i64" | "f64") {
                return MonoParamKind::Scalar(ElemTy::I64);
            }
            if matches!(id, "i8" | "bool") {
                return MonoParamKind::Scalar(ElemTy::U8);
            }
        }
    }
    if has_u8 && has_ref_or_slice {
        MonoParamKind::ByteSlice8 { mutable: is_mut }
    } else if has_ref_or_slice || is_mut {
        MonoParamKind::WordFrame8 { mutable: is_mut }
    } else {
        MonoParamKind::Discriminant64
    }
}

fn parse_generic_consts(gen_toks: &[Tok], tag: &[usize]) -> (bool, Vec<(String, i64)>) {
    let _ = tag.len();
    let eval_def = |i: usize, is_bool: bool| -> i64 {
        let base = if is_bool { 1i64 } else { 8i64 };
        if sym(gen_toks.get(i + 4)) != Some("=") {
            return base;
        }
        match gen_toks.get(i + 5) {
            Some(Tok::Int(v, _)) if (1..=64).contains(v) => *v,
            Some(t) if id_s(Some(t)) == Some("false") => 0,
            _ => base,
        }
    };
    let (has_tc, binds, _) = (0..gen_toks.len()).fold(
        (false, Vec::new(), 0usize),
        |(mut has_tc, mut binds, skip_to), i| {
            if i < skip_to {
                return (has_tc, binds, skip_to);
            }
            if sym(gen_toks.get(i)) == Some("'") && id_s(gen_toks.get(i + 1)).is_some() {
                (has_tc, binds, i + 2)
            } else if id_s(gen_toks.get(i)) == Some("const") {
                has_tc = true;
                if let Some(cname) = id_s(gen_toks.get(i + 1)) {
                    let is_bool = sym(gen_toks.get(i + 2)) == Some(":") && id_s(gen_toks.get(i + 3)) == Some("bool");
                    binds.push((String::from(cname), eval_def(i, is_bool)));
                }
                (has_tc, binds, skip_to)
            } else {
                if id_s(gen_toks.get(i)).is_some() {
                    has_tc = true;
                }
                (has_tc, binds, skip_to)
            }
        },
    );
    (has_tc, binds)
}

fn find_fn_kw(toks: &[Tok], tag: &[usize]) -> Option<(usize, bool)> {
    let _ = tag.len();
    let (_, is_async, found, malformed) = (0..toks.len()).fold(
        (0usize, false, None, false),
        |(skip_to, is_async, found, bad), idx| {
            if bad || found.is_some() || idx < skip_to {
                return (skip_to, is_async, found, bad);
            }
            if matches!(sym(toks.get(idx)), Some("#" | "#!")) && sym(toks.get(idx + 1)) == Some("[") {
                match bal_toks(toks, idx + 1, "[", "]") {
                    Some(end) => (end + 1, is_async, None, false),
                    None => (skip_to, is_async, None, true),
                }
            } else if id_s(toks.get(idx)) == Some("async") {
                (skip_to, true, None, false)
            } else if id_s(toks.get(idx)) == Some("fn") {
                (skip_to, is_async, Some(idx), false)
            } else {
                (skip_to, is_async, None, false)
            }
        },
    );
    (!malformed).then_some(found).flatten().map(|fp| (fp, is_async))
}

fn skip_angle_span(toks: &[Tok], tag: &[usize], start: usize, end: usize) -> usize {
    let _ = tag.len();
    if sym(toks.get(start)) != Some("<") {
        return start;
    }
    let (_, done) = ((start + 1)..end).fold((1usize, None), |(mut d, done), idx| {
        if done.is_some() {
            return (d, done);
        }
        match sym(toks.get(idx)) {
            Some("<") => d += 1,
            Some(">") => d = d.saturating_sub(1),
            Some(">>") => d = d.saturating_sub(2),
            _ => {}
        }
        if d == 0 { (0, Some(idx + 1)) } else { (d, None) }
    });
    done.unwrap_or(end)
}

pub(crate) fn analyze_mono_tokens(
    toks: &[Tok], known_structs: &BTreeSet<String>, impl_ty: Option<&str>, in_poly_ctx: bool,
) -> Option<MonoFnPlan> {
    let (fp, is_async) = find_fn_kw(toks, &[toks.len()])?;
    let fn_name = String::from(id_s(toks.get(fp + 1))?);
    let p = fp + 2;
    let gen_end = skip_angle_span(toks, &[p], p, toks.len());
    let (has_generics, const_bindings) = if gen_end > p {
        parse_generic_consts(&toks[p + 1..gen_end.saturating_sub(1)], &[gen_end])
    } else {
        (false, Vec::new())
    };
    if sym(toks.get(gen_end)) != Some("(") {
        return None;
    }
    let rp = bal_toks(toks, gen_end, "(", ")")?;
    let body_pos = find_brace(toks, rp + 1)?;
    let param_toks = &toks[gen_end + 1..rp];
    let ret_where_toks = &toks[rp + 1..body_pos];
    let body_toks = &toks[body_pos..];

    let has_where = ret_where_toks.iter().any(|t| id_s(Some(t)) == Some("where"));
    let ret_only = match ret_where_toks.iter().position(|t| id_s(Some(t)) == Some("where")) {
        Some(wp) => &ret_where_toks[..wp],
        None => ret_where_toks,
    };
    let ret_ty = if sym(ret_only.first()) == Some("->") { &ret_only[1..] } else { &[][..] };
    let has_ret_val = !ret_ty.is_empty()
        && !(ret_ty.len() == 2 && sym(ret_ty.first()) == Some("(") && sym(ret_ty.get(1)) == Some(")"));
    let ret_checked = ret_ty.iter().any(|t| matches!(id_s(Some(t)), Some("Result" | "Option")));

    let mut seg_spans = Vec::new();
    let mut seg_start = 0usize;
    let (mut pd, mut bd, mut ad) = (0usize, 0usize, 0usize);
    for idx in 0..=param_toks.len() {
        let is_sep = idx == param_toks.len()
            || (pd == 0 && bd == 0 && ad == 0 && sym(param_toks.get(idx)) == Some(","));
        if is_sep {
            if idx > seg_start {
                seg_spans.push((seg_start, idx));
            }
            seg_start = idx + 1;
        } else {
            match sym(param_toks.get(idx)) {
                Some("(") => pd += 1,
                Some(")") => pd = pd.saturating_sub(1),
                Some("[") => bd += 1,
                Some("]") => bd = bd.saturating_sub(1),
                Some("<") => ad += 1,
                Some(">") => ad = ad.saturating_sub(1),
                Some(">>") => ad = ad.saturating_sub(2),
                _ => {}
            }
        }
    }

    let mut any_non_mono_param = false;
    let params: Vec<MonoParam> = seg_spans.iter().map(|&(s0, s1)| {
        let seg = &param_toks[s0..s1];
        if seg.iter().any(|t| id_s(Some(t)) == Some("self")) {
            let is_mut = seg.iter().any(|t| id_s(Some(t)) == Some("mut"));
            any_non_mono_param |= !impl_ty.is_some_and(|t| known_structs.contains(t));
            MonoParam { name: String::from("self_frame"), kind: MonoParamKind::WordFrame8 { mutable: is_mut } }
        } else if let Some(colon) = seg.iter().position(|t| sym(Some(t)) == Some(":")) {
            let pstr = seg[..colon].iter().rev().find_map(|t| id_s(Some(t))).unwrap_or("p");
            let pty = &seg[colon + 1..];
            any_non_mono_param |= !is_mono_prim_type_slice(pty, &[s0], known_structs);
            MonoParam { name: String::from(pstr), kind: classify_param_proj(pty, &[s1]) }
        } else {
            any_non_mono_param = true;
            MonoParam { name: String::from("p"), kind: MonoParamKind::Discriminant64 }
        }
    }).collect();

    let arr_caps: BTreeMap<String, i64> = seg_spans.iter().filter_map(|&(s0, s1)| {
        let seg = &param_toks[s0..s1];
        let colon = seg.iter().position(|t| sym(Some(t)) == Some(":"))?;
        let pstr = seg[..colon].iter().rev().find_map(|t| id_s(Some(t))).unwrap_or("p");
        let pty = &seg[colon + 1..];
        let semi = pty.iter().position(|t| sym(Some(t)) == Some(";"))?;
        match pty.get(semi + 1) {
            Some(Tok::Int(cap, _)) if *cap > 0 => Some((String::from(pstr), *cap)),
            _ => None,
        }
    }).collect();

    let non_mono_ret = !is_mono_prim_type_slice(ret_ty, &[body_pos], known_structs);
    let has_loops = body_toks.iter().any(|t| matches!(id_s(Some(t)), Some("for" | "while" | "loop")));
    let has_await = body_toks.windows(2).any(|w| sym(Some(&w[0])) == Some(".") && id_s(Some(&w[1])) == Some("await"))
        || body_toks.windows(3).any(|w| id_s(Some(&w[0])) == Some("Poll") && sym(Some(&w[1])) == Some("::") && id_s(Some(&w[2])) == Some("Pending"));
    let has_match_or_comb = body_toks.iter().any(|t| matches!(
        id_s(Some(t)),
        Some("match" | "matches" | "try_into" | "chunks" | "chunks_exact" | "windows" | "enumerate" | "Usize")
    ));
    let has_poly_or_adt = is_async || in_poly_ctx || has_generics || has_where
        || any_non_mono_param || non_mono_ret || has_await || has_match_or_comb;

    Some(MonoFnPlan {
        fn_name, is_async, has_generics, has_poly_or_adt, has_loops, has_await, body_pos,
        const_bindings, arr_caps, params, ret_checked, has_ret_val,
    })
}

pub(crate) fn specialize_tokens_for_fe(
    toks: &[Tok], lines: &[usize], plan: &MonoFnPlan, consts: &mut BTreeMap<String, i64>,
) -> Option<(Vec<Tok>, Vec<usize>)> {
    if plan.has_await || (!plan.has_generics && !plan.is_async) {
        return None;
    }
    consts.extend(plan.const_bindings.iter().map(|(k, v)| (String::from(k.as_str()), *v)));
    let (fp, _) = find_fn_kw(toks, lines)?;
    let gen_end = skip_angle_span(toks, lines, fp + 2, plan.body_pos);
    let sig_end = toks[gen_end..plan.body_pos]
        .iter()
        .position(|t| id_s(Some(t)) == Some("where"))
        .map_or(plan.body_pos, |w| gen_end + w);
    let (mut out, mut out_l) = (Vec::with_capacity(toks.len()), Vec::with_capacity(lines.len()));
    for idx in 0..fp {
        if id_s(toks.get(idx)) != Some("async") {
            out.push(toks[idx].clone());
            out_l.push(lines.get(idx).copied().unwrap_or(1));
        }
    }
    let fn_end = (fp + 2).min(plan.body_pos);
    out.extend_from_slice(&toks[fp..fn_end]);
    for idx in fp..fn_end {
        out_l.push(lines.get(idx).copied().unwrap_or(1));
    }
    for idx in gen_end..sig_end {
        let tok = &toks[idx];
        out.push(if id_s(Some(tok)) == Some("f64") { Tok::Id(String::from("i64")) } else { tok.clone() });
        out_l.push(lines.get(idx).copied().unwrap_or(1));
    }
    out.extend_from_slice(&toks[plan.body_pos..]);
    for idx in plan.body_pos..toks.len() {
        out_l.push(lines.get(idx).copied().unwrap_or(1));
    }
    Some((out, out_l))
}

pub fn project_param_types(src: &[u8]) -> Option<MonoFnPlan> {
    let text = std::str::from_utf8(src.get(..).unwrap_or(src)).ok()?;
    let (toks, _) = lex_rust_with_lines(text, false).ok()?;
    analyze_mono_tokens(&toks, &BTreeSet::new(), None, false)
}

pub fn monomorphize_fn_tokens(src: &[u8]) -> Result<Kernel, CompileError> {
    let text = std::str::from_utf8(src).map_err(|_| CompileError::ParseError(String::from("utf8")))?;
    let (toks, _) = lex_rust_with_lines(text, false)?;
    let plan = analyze_mono_tokens(&toks, &BTreeSet::new(), None, false)
        .ok_or_else(|| CompileError::ParseError(String::from("not a function")))?;
    let consts: BTreeMap<String, i64> = plan.const_bindings
        .iter()
        .map(|(k, v)| (String::from(k.as_str()), *v))
        .collect();
    let body = &toks[plan.body_pos..];
    lower_mealy_segment_kernel(&plan.fn_name, body, &consts, &plan.arr_caps, None, false, 0)
        .map_err(|(_, e)| e)
}
