use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::mem::{replace, take};
use std::path::{Path, PathBuf};
use crate::codegen::RegBudget;
use crate::elf64::{verify_elf64_executable, verify_elf64_object, TargetIsa};
use crate::ir::{
    barrett_params, BufAccess as Ba, CmpKind as Ck, CompileError, Domain, ElemTy as Et, Kernel, KernelCost,
    NodeId as Nid, Op, AVX512_U8_LANES, LANES,
};
use crate::isa::{compile_kernel_direct, compile_standalone_elf_exec, X86VectorMode};
use crate::{compile_kernel, CompiledKernel};
type Res<T> = Result<T, CompileError>;
type Vals = Vec<(Nid, Vt)>;
type CMap = BTreeMap<String, i64>;
type DMap = BTreeMap<String, Domain>;
type DOvr = BTreeMap<String, DMap>;
type HMap = BTreeMap<String, HelperFn>;
type SMap = BTreeMap<String, BTreeMap<String, FieldTy>>;
type ArrMap = BTreeMap<String, (Vec<Nid>, Vt)>;
type StateSnap = (BTreeMap<String, (Nid, Vt)>, ArrMap, BTreeMap<(u8, u8), Nid>);
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Tok { Id(String), Int(i64, Option<Vt>), Wide(u128, bool), Float(u32), Doc(String), Sy(String), Other }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Vt { Bool, I64, I32, I16, I8, Isize, U64, U32, U16, U8, Usize, F32, U128, I128 }
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ev { N(Nid, Vt), Xor(Nid, Nid, Vt), Mxr(Nid, Nid, Nid, Vt), Opt(Nid, Nid, Vt) }
#[derive(Clone, Copy)]
enum FieldTy { Scalar(Et, Vt, Domain), Arr(Et, Vt, Domain, usize), Slice(Et, Vt, Domain) }
enum RetKind { Unit, Value(Vec<(Et, Vt, Domain)>), Checked(Vec<(Et, Vt, Domain)>) }
#[derive(Clone)]
struct HelperFn {
    params: Vec<(String, Vt)>, ret_checked: bool, ret_arity: usize, body: Vec<Tok>, impl_ty: Option<String>,
}
#[derive(Clone, Debug)]
pub struct ExtractedKernel { pub file: String, pub name: String, pub kernel: Kernel }
#[derive(Clone, Debug)]
pub struct CompiledCrateKernel {
    pub file: String, pub name: String, pub original_cost: KernelCost, pub optimized_cost: KernelCost,
    pub vector_mode: X86VectorMode, pub max_lanes: u8, pub direct_insns: usize, pub direct_share_pct: u8,
    pub exec_share_pct: u8, pub zero_spills: bool, pub obj_bytes: usize, pub exec_bytes: usize,
}
#[derive(Clone, Debug)]
pub struct CrateCompileReport {
    pub root: String, pub files_scanned: usize, pub functions_seen: usize,
    pub kernels_extracted: usize, pub compiled: Vec<CompiledCrateKernel>, pub skipped: usize,
}
#[derive(Clone, Copy)]
pub(crate) struct ScalarSpec {
    pub(crate) name: &'static str, pub(crate) elem: Et, pub(crate) vty: Vt,
    pub(crate) bits: u8, pub(crate) signed: bool, pub(crate) unsigned_vty: Vt,
}
const fn ss(name: &'static str, elem: Et, vty: Vt, bits: u8, signed: bool, unsigned_vty: Vt) -> ScalarSpec {
    ScalarSpec { name, elem, vty, bits, signed, unsigned_vty }
}
const SCALARS: &[ScalarSpec] = &[
    ss("i64", Et::I64, Vt::I64, 64, true, Vt::U64), ss("u64", Et::U64, Vt::U64, 64, false, Vt::U64),
    ss("i32", Et::I32, Vt::I32, 32, true, Vt::U32), ss("u32", Et::U32, Vt::U32, 32, false, Vt::U32),
    ss("i16", Et::I16, Vt::I16, 16, true, Vt::U16), ss("u16", Et::U16, Vt::U16, 16, false, Vt::U16),
    ss("u8", Et::U8, Vt::U8, 8, false, Vt::U8), ss("usize", Et::U64, Vt::Usize, 64, false, Vt::Usize),
    ss("bool", Et::U8, Vt::Bool, 1, false, Vt::Bool), ss("f32", Et::F32, Vt::F32, 32, true, Vt::F32),
    ss("i8", Et::I16, Vt::I8, 8, true, Vt::U8), ss("isize", Et::I64, Vt::Isize, 64, true, Vt::Usize),
];
const BINOPS: &[(&str, u8)] = &[
    ("||", 1), ("&&", 2), ("==", 3), ("!=", 3), ("<", 3), ("<=", 3), (">", 3), (">=", 3),
    ("|", 4), ("^", 5), ("&", 6), ("<<", 7), (">>", 7), ("+", 8), ("-", 8), ("*", 9), ("/", 9), ("%", 9),
];
const COMP: &[&str] = &["+=", "-=", "*=", "&=", "|=", "^=", "<<=", ">>="];
const CMPS: &[(&str, Ck, Ck)] = &[
    ("==", Ck::Eq, Ck::Eq), ("!=", Ck::Ne, Ck::Ne), ("<", Ck::Lt, Ck::Ult),
    ("<=", Ck::Le, Ck::Ule), (">", Ck::Gt, Ck::Ugt), (">=", Ck::Ge, Ck::Uge),
];
const MULTI_SYMS: &[&str] = &[
    "<<=", ">>=", "..=", "+=", "-=", "*=", "&=", "|=", "^=", "..", "==", "!=", ">=", "<=", "&&", "||", "<<", ">>",
    "->", "::", "#!",
];
const CONST_BINOPS: &[(&str, fn(i64, i64) -> Option<i64>)] = &[
    ("+", i64::checked_add), ("-", i64::checked_sub), ("*", i64::checked_mul),
];
const F32_BINOPS: &[(&str, fn(Nid, Nid) -> Op<Nid>)] = &[
    ("+", Op::FAdd), ("-", Op::FSub), ("*", Op::FMul), ("/", Op::FDiv),
];
const INT_ARITH_OPS: &[(&str, fn(Nid, Nid) -> Op<Nid>)] = &[("+", Op::Add), ("-", Op::Sub), ("*", Op::Mul)];
const F32_UNARY_METHODS: &[(&str, fn(Nid) -> Op<Nid>)] = &[("sqrt", Op::FSqrt), ("abs", Op::FAbs)];
const F32_BIN_METHODS: &[(&str, fn(Nid, Nid) -> Op<Nid>)] = &[("max", Op::FMax), ("min", Op::FMin)];
#[derive(Clone, Copy)]
enum Mk {
    WrapNeg, Abs, Popcnt, Tzcnt, Lzcnt, SwapBytes, IsPow2,
    WrapArith(fn(Nid, Nid) -> Op<Nid>), SatAddSub(bool), AbsDiff, WrapShift(bool), Rotate(bool),
    MinMax(&'static str), DivCeil,
}
const INT_METHODS: &[(&str, bool, bool, Mk)] = &[
    ("wrapping_neg", false, false, Mk::WrapNeg), ("abs", false, false, Mk::Abs),
    ("count_ones", false, true, Mk::Popcnt), ("trailing_zeros", false, false, Mk::Tzcnt),
    ("leading_zeros", false, true, Mk::Lzcnt), ("swap_bytes", false, true, Mk::SwapBytes),
    ("is_power_of_two", false, true, Mk::IsPow2), ("wrapping_add", true, false, Mk::WrapArith(Op::Add)),
    ("wrapping_sub", true, false, Mk::WrapArith(Op::Sub)), ("wrapping_mul", true, false, Mk::WrapArith(Op::Mul)),
    ("saturating_add", true, false, Mk::SatAddSub(false)), ("saturating_sub", true, false, Mk::SatAddSub(true)),
    ("abs_diff", true, false, Mk::AbsDiff), ("wrapping_shl", true, false, Mk::WrapShift(false)),
    ("wrapping_shr", true, false, Mk::WrapShift(true)), ("rotate_left", true, true, Mk::Rotate(true)),
    ("rotate_right", true, true, Mk::Rotate(false)), ("min", true, false, Mk::MinMax("<")),
    ("max", true, false, Mk::MinMax(">")), ("div_ceil", true, false, Mk::DivCeil),
];
pub(crate) fn scalar_spec_by_name(name: &str) -> Option<&'static ScalarSpec> {
    SCALARS.iter().find(|s| s.name == name)
}
impl Vt {
    fn from_elem(e: Et) -> Self { SCALARS.iter().find(|s| s.elem == e).map_or(Self::I64, |s| s.vty) }
    fn inf(self) -> (u8, bool, Vt) {
        match self {
            Self::U128 => (128, false, Self::U128),
            Self::I128 => (128, true, Self::U128),
            _ => SCALARS.iter().find(|s| s.vty == self).map_or((64, false, self), |s| (s.bits, s.signed, s.unsigned_vty)),
        }
    }
    const fn u64_cmp(self) -> bool { matches!(self, Self::U64 | Self::Usize) }
    const fn is_128(self) -> bool { matches!(self, Self::U128 | Self::I128) }
}
fn perr(msg: impl Into<String>) -> CompileError { CompileError::ParseError(msg.into()) }
fn skip_w(b: &[u8], i: usize, p: impl Fn(u8) -> bool) -> usize {
    b.get(i..).and_then(|s| s.iter().position(|&c| !p(c))).map_or(b.len(), |k| i + k)
}
pub(crate) fn sym(t: Option<&Tok>) -> Option<&str> { match t { Some(Tok::Sy(s)) => Some(s), _ => None } }
pub(crate) fn id_s(t: Option<&Tok>) -> Option<&str> { match t { Some(Tok::Id(s)) => Some(s), _ => None } }
fn is01(d: Domain) -> bool { !d.is_empty() && d.lo >= 0 && d.hi <= 1 }
fn chk_lane(lv: i64, m: usize) -> Res<u8> {
    if lv >= 0 && lv < m as i64 { Ok(lv as u8) } else { Err(CompileError::InvalidLane(lv.try_into().unwrap_or(255))) }
}
fn cmp_k(op: &str, unsigned: bool) -> Option<Ck> {
    CMPS.iter().find(|c| c.0 == op).map(|c| if unsigned { c.2 } else { c.1 })
}
fn comp_op(t: Option<&Tok>) -> Option<&'static str> { COMP.iter().find(|&&c| Some(c) == sym(t))?.strip_suffix('=') }
fn one_val(v: Vals, w: &str) -> Res<Ev> { if v.len() == 1 { Ok(Ev::N(v[0].0, v[0].1)) } else { Err(perr(w)) } }
fn step_depth(d: usize, s: Option<&str>, ang: bool) -> usize {
    match s {
        Some("(" | "[") => d + 1,
        Some(")" | "]") => d.saturating_sub(1),
        Some("{" | "<") if ang => d + 1,
        Some("}" | ">") if ang => d.saturating_sub(1),
        Some(">>") if ang => d.saturating_sub(2),
        _ => d,
    }
}
pub(crate) fn find_brace(toks: &[Tok], mut p: usize) -> Option<usize> {
    let mut d = 0usize;
    while p < toks.len() {
        let s = sym(toks.get(p));
        if d == 0 && s == Some("{") { return Some(p); }
        d = step_depth(d, s, false);
        p += 1;
    }
    None
}
fn scalar_elem(name: &str) -> Option<(Et, Vt, Domain)> {
    let s = scalar_spec_by_name(name)?;
    let dom = match s.vty {
        Vt::Bool => Domain::range(0, 1),
        Vt::I8 => Domain::range(-128, 127),
        _ => s.elem.natural_domain(),
    };
    Some((s.elem, s.vty, dom))
}
fn slice_elem_from_name(tn: &str) -> Option<(Et, Vt, Domain)> {
    if let Some(et) = Et::from_rust_name(tn) { Some((et, Vt::from_elem(et), et.natural_domain())) }
    else if matches!(tn, "usize" | "isize") { scalar_elem(tn) }
    else { None }
}
fn lex_block_comment(b: &[u8], i: usize, strict: bool) -> Res<usize> {
    let (n, mut j, mut depth) = (b.len(), i + 2, 1isize);
    while j + 1 < n && depth > 0 {
        let (dd, step) = match &b[j..j + 2] { b"/*" => (1, 2), b"*/" => (-1, 2), _ => (0, 1) };
        depth += dd;
        j += step;
    }
    if depth > 0 { if strict { Err(perr("unterminated comment")) } else { Ok(n) } } else { Ok(j) }
}
fn raw_str_end(b: &[u8], start: usize) -> Option<usize> {
    let mut p = start + usize::from(b.get(start) == Some(&b'b'));
    if b.get(p) != Some(&b'r') { return None; }
    p += 1;
    let hashes = skip_w(b, p, |c| c == b'#') - p;
    p += hashes;
    if b.get(p) != Some(&b'"') { return None; }
    p += 1;
    while p < b.len() {
        if b[p] == b'"' && b.get(p + 1..p + 1 + hashes).is_some_and(|s| s.iter().all(|&c| c == b'#')) {
            return Some(p + 1 + hashes);
        }
        p += 1;
    }
    Some(b.len())
}
fn lex_skipped_literal(b: &[u8], i: usize) -> (Option<Tok>, usize) {
    let n = b.len();
    let q_idx = i + usize::from(b[i] == b'b');
    let q = b.get(q_idx).copied().unwrap_or(b'"');
    let mut e = if q == b'"' { q_idx + 1 }
        else if b.get(q_idx + 1) == Some(&b'\\') { skip_w(b, (q_idx + 3).min(n), |c| c != b'\'') }
        else { q_idx + 2 };
    if q == b'"' {
        while e < n && b[e] != b'"' { e = (e + if b[e] == b'\\' { 2 } else { 1 }).min(n); }
    }
    (Some(Tok::Other), (e + 1).min(n))
}
fn lex_number(text: &str, b: &[u8], i: usize, strict: bool) -> Res<(Option<Tok>, usize)> {
    let r = if b[i] == b'0' {
        [16u32, 2, 8].iter().zip(b"xbo")
            .find(|(_, k)| b.get(i + 1).is_some_and(|x| x.eq_ignore_ascii_case(k)))
            .map_or(10, |(&rad, _)| rad)
    } else { 10 };
    let st = i + usize::from(r != 10) * 2;
    let end = skip_w(b, st, |c| c == b'_' || (c as char).is_digit(r));
    let dot_f = r == 10 && b.get(end) == Some(&b'.') && b.get(end + 1).is_some_and(|&c| c.is_ascii_digit());
    let exp_f = r == 10 && b.get(end).is_some_and(|&c| c == b'e' || c == b'E');
    let f32_s = r == 10 && text.get(end..).is_some_and(|t| t.trim_start_matches('_').starts_with("f32"));
    if dot_f || exp_f || f32_s { return lex_float_lit(text, b, i, end, dot_f, strict); }
    lex_int_lit(text, b, st, end, r, strict)
}
fn lex_float_lit(text: &str, b: &[u8], i: usize, end: usize, dot_f: bool, strict: bool) -> Res<(Option<Tok>, usize)> {
    let mut fe = if dot_f { skip_w(b, end + 1, |c| c == b'_' || c.is_ascii_digit()) } else { end };
    if b.get(fe).is_some_and(|&c| c == b'e' || c == b'E') {
        fe += 1 + usize::from(b.get(fe + 1).is_some_and(|&c| c == b'+' || c == b'-'));
        fe = skip_w(b, fe, |c| c == b'_' || c.is_ascii_digit());
    }
    let nx = skip_w(b, fe, |c| c.is_ascii_alphanumeric() || c == b'_');
    let suf = text[fe..nx].trim_start_matches('_');
    let val = (suf.is_empty() || suf == "f32").then(|| text[i..fe].replace('_', "").parse::<f32>().ok()).flatten();
    match val {
        Some(fv) => Ok((Some(Tok::Float(fv.to_bits())), nx)),
        None if strict => Err(perr("bad float")),
        None => Ok((Some(Tok::Other), nx)),
    }
}
fn lex_int_lit(text: &str, b: &[u8], st: usize, end: usize, r: u32, strict: bool) -> Res<(Option<Tok>, usize)> {
    let nx = skip_w(b, end, |c| c.is_ascii_alphanumeric() || c == b'_');
    let suf = text[end..nx].trim_start_matches('_');
    let clean = text[st..end].replace('_', "");
    if matches!(suf, "u128" | "i128") {
        if let Ok(w) = u128::from_str_radix(&clean, r) {
            let tok = if let Ok(v64) = u64::try_from(w) {
                Tok::Int(v64 as i64, Some(if suf == "u128" { Vt::U128 } else { Vt::I128 }))
            } else {
                Tok::Wide(w, suf == "i128")
            };
            return Ok((Some(tok), nx));
        }
        return if strict { Err(perr("bad int")) } else { Ok((Some(Tok::Other), nx)) };
    }
    let sty = if suf.is_empty() { Some(None) } else {
        scalar_spec_by_name(suf).filter(|s| s.vty != Vt::Bool && s.vty != Vt::F32).map(|s| Some(s.vty))
    };
    let val = u64::from_str_radix(&clean, r).ok().map(|v| v as i64);
    match (sty, val) {
        (Some(st), Some(v)) => Ok((Some(Tok::Int(v, st)), nx)),
        _ if strict => Err(perr("bad int")),
        _ => Ok((Some(Tok::Other), nx)),
    }
}
pub(crate) fn lex_rust_with_lines(src: &str, strict: bool) -> Res<(Vec<Tok>, Vec<usize>)> {
    let cl: String = if strict { String::new() }
        else { src.chars().map(|c| if c.is_ascii() { c } else { ' ' }).collect() };
    let text = if strict { src } else { cl.as_str() };
    if !text.is_ascii() { return Err(perr("non-ASCII Rust source")); }
    let (b, n, mut i, mut line) = (text.as_bytes(), text.len(), 0usize, 1usize);
    let (mut out, mut lines) = (Vec::new(), Vec::new());
    while i < n {
        let ws = i;
        i = skip_w(b, i, |c| c.is_ascii_whitespace());
        line += b[ws..i].iter().filter(|&&c| c == b'\n').count();
        if i >= n { break; }
        let tok_line = line;
        let is_b_lit = !strict && b[i] == b'b' && matches!(b.get(i + 1), Some(b'"' | b'\''));
        let lit = !strict && (is_b_lit || b[i] == b'"'
            || (b[i] == b'\'' && i + 2 < n && (b[i + 1] == b'\\' || b[i + 2] == b'\'')));
        let (tok, nx) = if b[i..].starts_with(b"//") {
            let e = skip_w(b, i + 2, |c| c != b'\n');
            let d = text[i..e].strip_prefix("///").map(str::trim)
                .and_then(|t| t.strip_prefix("@domain").or_else(|| t.strip_prefix("@zero_domain")));
            (d.map(|s| Tok::Doc(s.trim().into())), e)
        } else if b[i..].starts_with(b"/*") { (None, lex_block_comment(b, i, strict)?) }
        else if !strict && raw_str_end(b, i).is_some() { (Some(Tok::Other), raw_str_end(b, i).unwrap_or(n)) }
        else if lit { lex_skipped_literal(b, i) }
        else if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let e = skip_w(b, i, |c| c.is_ascii_alphanumeric() || c == b'_');
            (Some(Tok::Id(text[i..e].into())), e)
        } else if b[i].is_ascii_digit() { lex_number(text, b, i, strict)? }
        else {
            let step = MULTI_SYMS.iter().find(|s| b[i..].starts_with(s.as_bytes())).map_or(1, |s| s.len());
            (Some(Tok::Sy(text[i..i + step].into())), i + step)
        };
        line += b[i..nx].iter().filter(|&&c| c == b'\n').count();
        if let Some(t) = tok { out.push(t); lines.push(tok_line); }
        i = nx;
    }
    Ok((out, lines))
}
fn lex_rust(src: &str, strict: bool) -> Res<Vec<Tok>> { lex_rust_with_lines(src, strict).map(|(t, _)| t) }
fn parse_signed(toks: &[Tok], p: &mut usize, skip: usize) -> Res<i64> {
    let neg = sym(toks.get(*p + skip)) == Some("-");
    let Some(&Tok::Int(v, _)) = toks.get(*p + skip + usize::from(neg)) else { return Err(perr("expected int")); };
    *p += skip + 1 + usize::from(neg);
    if neg { v.checked_neg().ok_or_else(|| perr("int ovf")) } else { Ok(v) }
}
fn parse_domain_list(ts: &[Tok], out: &mut DMap) -> Res<()> {
    let sl = if sym(ts.first()) == Some("(") && sym(ts.last()) == Some(")") { &ts[1..ts.len() - 1] } else { ts };
    for part in sl.split(|t| *t == Tok::Sy(",".into())).filter(|p| !p.is_empty()) {
        let Some(Tok::Id(name)) = part.first().filter(|_| matches!(sym(part.get(1)), Some(":" | "="))) else {
            return Err(perr("bad domain"));
        };
        let mut p = 2usize;
        let lo = parse_signed(part, &mut p, 0)?;
        if sym(part.get(p)) != Some("..=") { return Err(perr("..=")); }
        let hi = parse_signed(part, &mut p, 1)?;
        let dom = if id_s(part.get(p)) == Some("mod") {
            let m = parse_signed(part, &mut p, 1)?;
            if m <= 0 || sym(part.get(p)) != Some("==") { return Err(perr("bad mod")); }
            Domain::congruent(lo, hi, m, parse_signed(part, &mut p, 1)?)
        } else { Domain::range(lo, hi) };
        if lo > hi || p != part.len() { return Err(perr("bad domain")); }
        out.insert(name.clone(), dom);
    }
    Ok(())
}
pub fn parse_domain_spec(spec: &str) -> Res<DMap> {
    let mut out = BTreeMap::new();
    if !spec.trim().is_empty() { parse_domain_list(&lex_rust(spec, true)?, &mut out)?; }
    Ok(out)
}
fn disjoint_or_pow2(da: Domain, db: Domain) -> bool {
    if da.is_empty() || db.is_empty() || !db.is_nonneg() || db.hi == i64::MAX { return false; }
    let m = ((db.hi as u64) + 1).next_power_of_two();
    db.hi == 0 || ((2..=(1u64 << 48)).contains(&m) && da.rem_mod(m as i64) == Some(0))
}
fn refine_clamp(k: &Kernel, doms: &[Domain], op: Op<Nid>, mut d: Domain) -> Domain {
    let Op::Select { cond, t_val, f_val } = op else { return d; };
    let Some(&Op::Cmp(ck, a, b)) = k.nodes.get(cond) else { return d; };
    let Some(c) = doms.get(b).copied().and_then(Domain::is_const) else { return d; };
    if c >= 0 {
        if matches!(ck, Ck::Ugt | Ck::Uge) && f_val == a {
            if let Some(&td) = doms.get(t_val) { return d.meet(td.join(Domain::range(0, c))); }
        }
        if matches!(ck, Ck::Ult | Ck::Ule) && t_val == a {
            if let Some(&fd) = doms.get(f_val) { return d.meet(fd.join(Domain::range(0, c))); }
        }
    }
    if c == 0 && doms.get(a).copied().is_some_and(|ad| !ad.is_empty() && ad.is_nonneg()) {
        let oth = if ck == Ck::Eq && f_val == a { doms.get(t_val) }
            else if ck == Ck::Ne && t_val == a { doms.get(f_val) } else { None };
        if oth.is_some_and(|od| !od.is_empty() && od.lo >= 1) && d.lo < 1 {
            d.lo = 1;
            return Domain { modulus: 1, rem: 0, ..d };
        }
    }
    let flip = if t_val == b && f_val == a { false } else if t_val == a && f_val == b { true } else { return d; };
    let u_ok = c >= 0 && doms.get(a).copied().is_some_and(|ad| !ad.is_empty() && ad.is_nonneg());
    let up = if matches!(ck, Ck::Gt | Ck::Ge) || (u_ok && matches!(ck, Ck::Ugt | Ck::Uge)) { !flip }
        else if matches!(ck, Ck::Lt | Ck::Le) || (u_ok && matches!(ck, Ck::Ult | Ck::Ule)) { flip } else { return d; };
    if up && d.hi > c { d.hi = c; } else if !up && d.lo < c { d.lo = c; } else { return d; }
    Domain { modulus: 1, rem: 0, ..d }
}
struct Lowerer {
    toks: Vec<Tok>, pos: usize, k: Kernel, doms: Vec<Domain>, mem: Nid,
    bufs: BTreeMap<String, u8>, buf_vty: BTreeMap<u8, Vt>, sbufs: BTreeMap<u8, Option<u8>>, loaded: BTreeSet<u8>,
    vars: BTreeMap<String, (Nid, Vt)>, arrs: ArrMap, consts: CMap, structs: SMap, impl_ty: Option<String>,
    struct_params: BTreeMap<String, (String, bool)>, struct_scalars: BTreeMap<String, u8>,
    dirty_struct_fields: BTreeMap<String, u8>, len_bufs: BTreeMap<u8, u8>, param_pos: BTreeMap<String, usize>,
    in_checked: bool, ret_ok: Option<Nid>, guard_ok: Option<Nid>, nonzero_guarded: BTreeSet<Nid>,
    loop_brk: Option<Nid>, outs: BTreeMap<(u8, u8), Nid>, helpers: HMap,
    bmasks: BTreeMap<Nid, (Nid, u64)>, wide_c: BTreeMap<Nid, u128>, wide_zext: BTreeSet<Nid>,
    inl_d: usize, depth: usize,
}
impl Lowerer {
    fn new(toks: Vec<Tok>, helpers: HMap, consts: CMap) -> Self {
        Self {
            toks, pos: 0, k: Kernel::new(""), doms: Vec::new(), mem: 0, bufs: BTreeMap::new(),
            buf_vty: BTreeMap::new(), sbufs: BTreeMap::new(), loaded: BTreeSet::new(), vars: BTreeMap::new(),
            arrs: BTreeMap::new(), consts, structs: BTreeMap::new(), impl_ty: None,
            struct_params: BTreeMap::new(), struct_scalars: BTreeMap::new(), dirty_struct_fields: BTreeMap::new(),
            len_bufs: BTreeMap::new(), param_pos: BTreeMap::new(), in_checked: false, ret_ok: None, guard_ok: None,
            nonzero_guarded: BTreeSet::new(), loop_brk: None, outs: BTreeMap::new(), helpers,
            bmasks: BTreeMap::new(), wide_c: BTreeMap::new(), wide_zext: BTreeSet::new(),
            inl_d: 0, depth: 0,
        }
    }
    fn with_d<T>(&mut self, f: impl FnOnce(&mut Self) -> Res<T>) -> Res<T> {
        if self.depth >= 128 { return Err(perr("depth")); }
        if self.k.nodes.len() > 8192 { return Err(perr("node budget")); }
        self.depth += 1;
        let r = f(self);
        self.depth -= 1;
        r
    }
    fn peek(&self) -> Option<&Tok> { self.toks.get(self.pos) }
    fn pid(&self) -> Option<&str> { id_s(self.peek()) }
    fn pid_at(&self, o: usize) -> Option<&str> { id_s(self.toks.get(self.pos + o)) }
    fn skip(&mut self, n: usize) -> &mut Self { self.pos += n; self }
    fn adv<T>(&mut self, n: usize, v: T) -> T { self.pos += n; v }
    fn is_s(&self, o: usize, s: &str) -> bool { sym(self.toks.get(self.pos + o)) == Some(s) }
    fn eat_s(&mut self, s: &str) -> bool { if self.is_s(0, s) { self.adv(1, true) } else { false } }
    fn eat_i(&mut self, s: &str) -> bool { if self.pid() == Some(s) { self.adv(1, true) } else { false } }
    fn opt_i(&mut self, s: &str) -> &mut Self { if self.pid() == Some(s) { self.pos += 1; } self }
    fn rs(&mut self, s: &str) -> Res<&mut Self> { if self.eat_s(s) { Ok(self) } else { Err(perr(s)) } }
    fn rk(&mut self, s: &str) -> Res<&mut Self> { if self.eat_i(s) { Ok(self) } else { Err(perr(s)) } }
    fn id(&mut self) -> Res<String> { self.pid().map(str::to_owned).map(|s| self.adv(1, s)).ok_or_else(|| perr("id")) }
    fn eat_lifetime(&mut self) -> bool {
        if self.is_s(0, "'") && self.pid_at(1).is_some() { self.adv(2, true) } else { false }
    }
    fn skip_pub(&mut self) -> Res<&mut Self> {
        if self.eat_i("pub") && self.is_s(0, "(") { self.bal("(", ")").map(|_| self) } else { Ok(self) }
    }
    fn dom(&self, id: Nid) -> Domain { self.doms.get(id).copied().unwrap_or_else(Domain::top) }
    fn touch(&mut self, b: u8, l: u8) {
        if let Some(s) = self.sbufs.get_mut(&b) { *s = Some(s.map_or(l, |c| c.max(l))); }
    }
    fn buf_vt(&self, buf: u8) -> Vt {
        self.buf_vty.get(&buf).copied()
            .unwrap_or_else(|| self.k.bufs.get(buf as usize).map_or(Vt::I64, |b| Vt::from_elem(b.elem_ty)))
    }
    fn unique_buf_name(&self, base: &str) -> String {
        if !self.k.bufs.iter().any(|b| b.name == base) { return base.into(); }
        (0..1000).map(|i| format!("{base}_{i}")).find(|c| !self.k.bufs.iter().any(|b| b.name == *c))
            .unwrap_or_else(|| format!("{base}_x"))
    }
    fn and_opt(&mut self, prev: Option<Nid>, cond: Nid) -> Option<Nid> {
        Some(match prev { None => cond, Some(p) => self.p(Op::BitAnd(p, cond)) })
    }
    fn apply_brk(&mut self, act: Option<Nid>, brk: Option<Nid>) -> Option<Nid> {
        match brk { Some(b) => { let nb = self.eq0(b); self.and_opt(act, nb) } None => act }
    }
    fn register_buf(
        &mut self, name: String, key: String, et: Et, vty: Vt, dom: Domain, len: usize, is_mut: bool, is_sl: bool,
    ) -> Res<u8> {
        let ml = et.max_lanes();
        let (acc, lanes) = if is_mut && (1..=ml).contains(&len) { (Ba::MutNoAlias, len as u8) }
            else if is_mut { return Err(perr("&mut lanes 1..=max")); }
            else if len <= ml { (Ba::ReadOnly, len as u8) }
            else { (Ba::LookupTable(len), ml as u8) };
        let id = self.k.add_typed_buf(name, acc, et, lanes, dom);
        self.buf_vty.insert(id, vty);
        self.bufs.insert(key, id);
        if is_sl { self.sbufs.insert(id, None); }
        Ok(id)
    }
    fn p(&mut self, op: Op<Nid>) -> Nid {
        let raw = op.eval_domain(
            |i| self.dom(i),
            |b| self.k.bufs.get(b as usize).map_or_else(Domain::top, |d| d.domain),
            |i| matches!(self.k.nodes.get(i), Some(Op::MemInit)),
        );
        let d = refine_clamp(&self.k, &self.doms, op, raw);
        let id = self.k.push(op);
        self.doms.push(d);
        if let Op::Sub(a, b) = op {
            if self.dom(a).is_const() == Some(0) && is01(self.dom(b)) { self.bmasks.insert(id, (b, u64::MAX)); }
        }
        id
    }
    fn c(&mut self, v: i64) -> Nid { self.p(Op::Const(v)) }
    fn eq0(&mut self, n: Nid) -> Nid { self.pc(|z| Op::Cmp(Ck::Eq, n, z), 0) }
    fn sel_c(&mut self, cond: Nid, t: Nid, f: i64) -> Nid { let fc = self.c(f); self.sel(cond, t, fc) }
    fn pc(&mut self, f: impl FnOnce(Nid) -> Op<Nid>, v: i64) -> Nid { self.po(Op::Const(v), f, None) }
    fn po(&mut self, a: Op<Nid>, f: impl FnOnce(Nid) -> Op<Nid>, ty: Option<Vt>) -> Nid {
        let op = f(self.p(a));
        if let Some(t) = ty { self.pm(op, t) } else { self.p(op) }
    }
    fn pm(&mut self, op: Op<Nid>, ty: Vt) -> Nid { let v = self.p(op); self.mty(v, ty) }
    fn ushr(&self, v: Nid, s: u8) -> Op<Nid> { if !self.dom(v).is_nonneg() { Op::Ushr(v, s) } else { Op::Shr(v, s) } }
    fn mty(&mut self, n: Nid, ty: Vt) -> Nid {
        let (b, sgn, _) = ty.inf();
        if ty == Vt::F32 || b >= 64 { return n; }
        let d = self.dom(n);
        if !sgn {
            let lim = (1i64 << b) - 1;
            if !d.is_empty() && d.is_nonneg() && d.hi <= lim { return n; }
            if let Some(c) = d.is_const() { return self.c(c & lim); }
            let bm = self.bmasks.get(&n).copied();
            let r = self.pc(|m| Op::BitAnd(n, m), lim);
            self.bmasks.extend(bm.map(|(c, mb)| (r, (c, mb & (lim as u64)))));
            return r;
        }
        let sh = 64 - b;
        let lo = i64::MIN >> sh;
        if !d.is_empty() && d.lo >= lo && d.hi <= !lo { n }
        else if let Some(c) = d.is_const() { self.c((c << sh) >> sh) }
        else { self.po(Op::Shl(n, sh), |s| Op::Shr(s, sh), None) }
    }
    fn msh(&mut self, amt: Nid, ty: Vt) -> Nid {
        let (m, d) = (i64::from(ty.inf().0) - 1, self.dom(amt));
        if !d.is_empty() && d.is_nonneg() && d.hi <= m { amt }
        else if let Some(c) = d.is_const() { self.c(c & m) }
        else { self.pc(|mc| Op::BitAnd(amt, mc), m) }
    }
    fn zext(&mut self, n: Nid, t: Vt) -> Nid {
        if matches!(t, Vt::I32 | Vt::I16 | Vt::I8) { self.mty(n, t.inf().2) } else { n }
    }
    fn as_b(&mut self, id: Nid) -> Nid {
        if is01(self.dom(id)) { id } else { self.pc(|z| Op::Cmp(Ck::Ne, id, z), 0) }
    }
    fn sel(&mut self, c: Nid, t: Nid, f: Nid) -> Nid {
        if t == f { t } else { self.p(Op::Select { cond: c, t_val: t, f_val: f }) }
    }
    fn store(&mut self, buf: u8, lane: u8, val: Nid) {
        self.mem = self.p(Op::Store { mem: self.mem, buf, lane, val });
        self.outs.insert((buf, lane), val);
    }
    fn real(&mut self, ev: Ev) -> (Nid, Vt) {
        match ev {
            Ev::N(n, t) | Ev::Opt(n, _, t) => (n, t),
            Ev::Xor(a, b, t) => (self.p(Op::BitXor(a, b)), t),
            Ev::Mxr(a, b, c, t) => {
                let z = self.c(0);
                (self.po(Op::BitXor(a, b), |x| Op::Select { cond: c, t_val: x, f_val: z }, None), t)
            }
        }
    }
    fn real_chk(&mut self, ev: Ev) -> Res<(Nid, Vt)> {
        if matches!(ev, Ev::Opt(..)) { Err(perr("unhandled Option/Result")) } else { Ok(self.real(ev)) }
    }
    fn node(&mut self, min_p: u8) -> Res<(Nid, Vt)> { self.prec(min_p).and_then(|e| self.real_chk(e)) }
    fn pnode(&mut self) -> Res<(Nid, Vt)> { self.prim().and_then(|e| self.real_chk(e)) }
    fn shift(&mut self, base: Nid, ty: Vt, amt: Nid, shr: bool, wrap: bool) -> Res<Nid> {
        if ty.is_128() {
            let a = if wrap { self.msh(amt, ty) } else { amt };
            let Some(s) = self.dom(a).is_const() else { return Err(perr("wide 128-bit var shift")); };
            if !(0..128).contains(&s) { return Err(CompileError::InvalidShift(s as u8)); }
            let sh = s as u32;
            if let Some(&w) = self.wide_c.get(&base) {
                let res = if !shr { w.wrapping_shl(sh) }
                    else if ty == Vt::I128 { ((w as i128) >> sh) as u128 }
                    else { w >> sh };
                let n = self.c(res as i64);
                self.wide_c.insert(n, res);
                return Ok(n);
            }
            if self.wide_zext.contains(&base) {
                if shr {
                    if sh >= 64 {
                        let z = self.c(0);
                        self.wide_c.insert(z, 0);
                        return Ok(z);
                    }
                    let r = self.p(Op::Ushr(base, sh as u8));
                    self.wide_zext.insert(r);
                    return Ok(r);
                }
                if sh == 0 { return Ok(base); }
            }
            return Err(perr("wide 128-bit shift"));
        }
        let (bits, sgn, _) = ty.inf();
        let a = if wrap || bits < 64 { self.msh(amt, ty) } else { amt };
        if let Some(s) = self.dom(a).is_const() {
            if !(0..64).contains(&s) { return Err(CompileError::InvalidShift(s as u8)); }
            let sh = s as u8;
            if !shr { return Ok(self.pm(Op::Shl(base, sh), ty)); }
            return Ok(self.p(if !sgn { self.ushr(base, sh) } else { Op::Shr(base, sh) }));
        }
        if !shr { Ok(self.pm(Op::ShlVar(base, a), ty)) }
        else if !sgn { Ok(self.p(Op::ShrVarU(base, a))) }
        else { Err(perr("signed var shr")) }
    }
    fn safe_divisor(&mut self, rhs: Nid) -> Nid {
        if !self.in_checked { return rhs; }
        if let Some(&Op::Select { cond, t_val, f_val }) = self.k.nodes.get(rhs) {
            if let Some(&Op::Cmp(ck, a, b)) = self.k.nodes.get(cond) {
                if t_val == a && f_val == b && self.dom(b).is_const().is_some_and(|c| c >= 1) {
                    if matches!(ck, Ck::Gt | Ck::Ge) { return rhs; }
                    if matches!(ck, Ck::Ugt | Ck::Uge) {
                        let (mut cur, mut rem) = (a, 16u8);
                        while rem > 0 {
                            rem -= 1;
                            match self.k.nodes.get(cur) {
                                Some(&Op::Const(v)) if v != -1 => return rhs,
                                Some(&Op::Ushr(_, s)) if s >= 1 => return rhs,
                                Some(&Op::ShlVar(base, _))
                                    if matches!(self.k.nodes.get(base), Some(&Op::Const(1))) => return rhs,
                                Some(&Op::BitAnd(x, y))
                                    if matches!(self.k.nodes.get(x), Some(&Op::Const(v)) if v != -1)
                                        || matches!(self.k.nodes.get(y), Some(&Op::Const(v)) if v != -1) => return rhs,
                                Some(&Op::Select { cond: sc, t_val: st, f_val: sf }) => {
                                    if let Some(&Op::Cmp(sck, sa, sb)) = self.k.nodes.get(sc) {
                                        if matches!(sck, Ck::Ult | Ck::Ule) && st == sa && sf == sb { cur = sb; continue; }
                                        if matches!(sck, Ck::Ugt | Ck::Uge) && st == sb && sf == sa { cur = sb; continue; }
                                    }
                                    break;
                                }
                                _ => break,
                            }
                        }
                    }
                }
            }
        }
        let d = self.dom(rhs);
        let proven_nz = (!d.is_empty() && (d.lo > 0 || d.hi < 0)) || self.nonzero_guarded.contains(&rhs);
        if d.is_const().is_none() && proven_nz {
            if let Some(g) = self.guard_ok { return self.sel_c(g, rhs, 1); }
        }
        rhs
    }
    fn div_rem(&mut self, lhs: Nid, rhs: Nid, ty: Vt, is_rem: bool) -> Nid {
        let rhs = self.safe_divisor(rhs);
        let (dx, dd) = (self.dom(lhs), self.dom(rhs));
        if ty.u64_cmp() {
            if let Some(dc) = dd.is_const() {
                let du = dc as u64;
                if du == 0 { return self.p(if is_rem { Op::Rem(lhs, rhs) } else { Op::Div(lhs, rhs) }); }
                if du == 1 { return if is_rem { self.c(0) } else { lhs }; }
                if let Some(xc) = dx.is_const() {
                    let xu = xc as u64;
                    return self.c((if is_rem { xu % du } else { xu / du }) as i64);
                }
                if du.is_power_of_two() {
                    return if is_rem { self.pc(|m| Op::BitAnd(lhs, m), (du - 1) as i64) }
                        else { self.p(Op::Ushr(lhs, du.trailing_zeros() as u8)) };
                }
                if dc < 0 {
                    let ge = self.p(Op::Cmp(Ck::Uge, lhs, rhs));
                    return if is_rem { let sub = self.p(Op::Sub(lhs, rhs)); self.sel(ge, sub, lhs) } else { ge };
                }
                if (du + 1).is_power_of_two() {
                    let (k, d128) = ((du + 1).trailing_zeros() as u8, u128::from(du));
                    let mut ub = if !dx.is_empty() && dx.is_nonneg() { dx.hi as u128 } else { u128::from(u64::MAX) };
                    if ub < d128 { return if is_rem { lhs } else { self.c(0) }; }
                    let (mut cur, mut qacc): (Nid, Option<Nid>) = (lhs, None);
                    while ub >= 2 * d128 {
                        let (mut best_sh, mut best_ub) = (k, u128::MAX);
                        let mut sh = k;
                        while sh < 64 {
                            let cand = ((1u128 << sh) - 1) + (ub >> sh);
                            if cand < best_ub { best_ub = cand; best_sh = sh; }
                            sh = sh.saturating_add(k);
                        }
                        let mask = if best_sh == k { rhs } else { self.c(((1u64 << best_sh) - 1) as i64) };
                        let lo = self.p(Op::BitAnd(cur, mask));
                        let hi = self.p(Op::Ushr(cur, best_sh));
                        if !is_rem {
                            let mul_c = (((1u64 << best_sh) - 1) / du.max(1)) as i64;
                            let term = if mul_c == 1 { hi } else { self.pc(|mc| Op::Mul(hi, mc), mul_c) };
                            qacc = Some(match qacc { Some(q) => self.p(Op::Add(q, term)), None => term });
                        }
                        cur = self.p(Op::Add(lo, hi));
                        ub = best_ub;
                    }
                    let sp = self.pc(|one| Op::Add(cur, one), 1);
                    let carry = self.p(Op::Ushr(sp, k));
                    return if is_rem {
                        let adj = self.p(Op::Add(cur, carry));
                        self.p(Op::BitAnd(adj, rhs))
                    } else {
                        match qacc { Some(q) => self.p(Op::Add(q, carry)), None => carry }
                    };
                }
            }
            let d_nonneg = !dd.is_empty() && dd.is_nonneg();
            if d_nonneg && !dx.is_empty() && dx.is_nonneg() {
                return self.p(if is_rem { Op::Rem(lhs, rhs) } else { Op::Div(lhs, rhs) });
            }
            let (hi_d, d_lo) = if d_nonneg { (None, rhs) } else {
                let hd = self.pc(|z| Op::Cmp(Ck::Lt, rhs, z), 0);
                let one = self.c(1);
                (Some(hd), self.sel(hd, one, rhs))
            };
            let x1 = self.p(Op::Ushr(lhs, 1));
            let qh = self.p(Op::Div(x1, d_lo));
            let q0 = self.p(Op::Shl(qh, 1));
            let prod = self.p(Op::Mul(q0, d_lo));
            let r0 = self.p(Op::Sub(lhs, prod));
            let ge = self.p(Op::Cmp(Ck::Uge, r0, d_lo));
            let res_lo = if is_rem {
                let sub = self.p(Op::Sub(r0, d_lo));
                self.sel(ge, sub, r0)
            } else { self.p(Op::Add(q0, ge)) };
            return if let Some(hd) = hi_d {
                let q_hi = self.p(Op::Cmp(Ck::Uge, lhs, rhs));
                let res_hi = if is_rem { let sub = self.p(Op::Sub(lhs, rhs)); self.sel(q_hi, sub, lhs) } else { q_hi };
                self.sel(hd, res_hi, res_lo)
            } else { res_lo };
        }
        if is_rem { return self.p(Op::Rem(lhs, rhs)); }
        let d = dd.is_const().unwrap_or(0);
        let ma = dx.lo.unsigned_abs().max(dx.hi.unsigned_abs());
        let ok = d >= 3 && !(d as u64).is_power_of_two() && !dx.is_empty() && dx.lo < 0 && ma <= i64::MAX as u64;
        if let Some((m, s)) = ok.then(|| barrett_params(d, ma as i64)).flatten() {
            let (p, sg) = (self.pc(|mc| Op::Mul(lhs, mc), m), self.p(Op::Shr(lhs, 63)));
            return self.po(Op::Shr(p, s), |q| Op::Sub(q, sg), None);
        }
        self.p(Op::Div(lhs, rhs))
    }
    fn ovf(&mut self, lhs: Nid, rhs: Nid, ty: Vt, sub: bool) -> (Nid, Nid, Option<Nid>) {
        if sub { return (self.p(Op::Sub(lhs, rhs)), self.p(Op::Cmp(Ck::Ult, lhs, rhs)), None); }
        let (raw, (b, sgn, _)) = (self.p(Op::Add(lhs, rhs)), ty.inf());
        let lc = (b < 64 && !sgn).then(|| self.c((1i64 << b) - 1));
        let cmp = if let Some(l) = lc { Op::Cmp(Ck::Gt, raw, l) } else { Op::Cmp(Ck::Ult, raw, lhs) };
        (raw, self.p(cmp), lc)
    }
    fn ovf_call(&mut self, lhs: Nid, ty: Vt, sub: bool) -> Res<(Nid, Nid)> {
        let rhs = self.delim("(", ")", |s| s.node(1))?.0;
        let (raw, ovf, _) = self.ovf(lhs, rhs, ty, sub);
        Ok((self.mty(raw, ty), ovf))
    }
    fn bal(&mut self, o: &str, c: &str) -> Res<usize> {
        let st = self.rs(o)?.pos;
        self.pos = bal_toks(&self.toks, st - 1, o, c).ok_or_else(|| perr("unclosed"))? + 1;
        Ok(st)
    }
    fn delim<T>(&mut self, o: &str, c: &str, f: impl FnOnce(&mut Self) -> Res<T>) -> Res<T> {
        f(self.rs(o)?).and_then(|v| self.rs(c).map(|_| v))
    }
    fn list<T>(&mut self, mut f: impl FnMut(&mut Self) -> Res<T>) -> Res<Vec<T>> {
        let mut out = Vec::new();
        while !self.eat_s(")") {
            out.push(f(self)?);
            if !self.eat_s(",") { return self.rs(")").map(|_| out); }
        }
        Ok(out)
    }
    fn sty(&mut self) -> Res<(Et, Vt, Domain)> {
        let p = self.pos;
        scalar_elem(&self.id()?).ok_or_else(|| { self.pos = p; perr("bad scalar ty") })
    }
    fn parse_ty_tuple(&mut self) -> Res<Vec<(Et, Vt, Domain)>> {
        if self.eat_s("(") { self.list(Self::sty) } else { self.sty().map(|t| vec![t]) }
    }
    fn skip_angle_tail(&mut self) -> Res<()> {
        let mut d = 1usize;
        while self.pos < self.toks.len() && d > 0 {
            d = step_depth(d, sym(self.peek()), true);
            self.pos += 1;
        }
        if d == 0 { Ok(()) } else { Err(perr("unclosed <")) }
    }
    fn parse_ret_kind(&mut self) -> Res<RetKind> {
        if !self.eat_s("->") { return Ok(RetKind::Unit); }
        if self.is_s(0, "(") && self.is_s(1, ")") { return Ok(self.adv(2, RetKind::Unit)); }
        if self.eat_i("Result") || self.eat_i("Option") {
            let is_res = id_s(self.toks.get(self.pos - 1)) == Some("Result");
            let tys = self.rs("<")?.parse_ty_tuple()?;
            if is_res { self.rs(",")?.skip_angle_tail()?; } else { self.rs(">")?; }
            return Ok(RetKind::Checked(tys));
        }
        self.parse_ty_tuple().map(RetKind::Value)
    }
    fn try_const(&self, p: usize, end: usize) -> Option<i64> {
        let get = |q: usize| match self.toks.get(q) {
            Some(&Tok::Int(v, _)) => Some(v),
            tok => id_s(tok).and_then(|s| self.consts.get(s).copied()),
        };
        let mut val = get(p)?;
        for q in (p + 1..end).step_by(2) {
            let op = sym(self.toks.get(q))?;
            let r = (q + 1 < end).then(|| get(q + 1)).flatten()?;
            val = CONST_BINOPS.iter().find(|&&(s, _)| s == op)?.1(val, r)?;
        }
        Some(val)
    }
    fn s_int(&mut self) -> Res<i64> { parse_signed(&self.toks, &mut self.pos, 0) }
    fn parse_assert(&mut self) -> Res<(Option<String>, Nid)> {
        self.rs("!")?.delim("(", ")", |s| {
            let vn = s.pid().filter(|_| s.is_s(1, ">=")).map(str::to_owned);
            let idx = s.node(4)?.0;
            if s.rs(">=")?.s_int()? != 0 { return Err(perr("assert lb")); }
            let lim = s.rs("&&")?.node(4).and_then(|_| s.rs("<")?.s_int())?;
            if lim <= 0 { Err(perr("assert lim")) } else { Ok((vn, s.p(Op::BoundsCheck { idx, limit: lim }))) }
        })
    }
    fn merge_v(&mut self, c: Nid, tv: Vals, fv: Vals, inv: bool) -> Res<Vals> {
        if tv.len() != fv.len() { return Err(perr("arity")); }
        Ok(tv.into_iter().zip(fv)
            .map(|((t, ty), (f, _))| (if inv { self.sel(c, f, t) } else { self.sel(c, t, f) }, ty)).collect())
    }
    fn apply_narrow(&mut self, cond: Nid, is_t: bool, saved: &mut Vec<(Nid, Domain)>, nz: &mut Vec<Nid>) {
        let Some(&op) = self.k.nodes.get(cond) else { return; };
        match op {
            Op::Cmp(Ck::Ne, x, z) if self.dom(z).is_const() == Some(0) => self.apply_narrow(x, is_t, saved, nz),
            Op::Cmp(Ck::Eq, x, z) if self.dom(z).is_const() == Some(0) => self.apply_narrow(x, !is_t, saved, nz),
            Op::BitAnd(x, y) if is_t => {
                self.apply_narrow(x, true, saved, nz); self.apply_narrow(y, true, saved, nz); return;
            }
            Op::Add(x, y) | Op::BitOr(x, y) if !is_t && is01(self.dom(x)) && is01(self.dom(y)) => {
                self.apply_narrow(x, false, saved, nz); self.apply_narrow(y, false, saved, nz); return;
            }
            _ => {}
        }
        let Op::Cmp(mut k, mut a, b) = op else { return; };
        if !is_t {
            k = match k {
                Ck::Eq => Ck::Ne, Ck::Ne => Ck::Eq, Ck::Lt => Ck::Ge, Ck::Le => Ck::Gt, Ck::Gt => Ck::Le,
                Ck::Ge => Ck::Lt, Ck::Ult => Ck::Uge, Ck::Ule => Ck::Ugt, Ck::Ugt => Ck::Ule, Ck::Uge => Ck::Ult,
            };
        }
        let c = if let Some(cv) = self.dom(b).is_const() { cv } else if let Some(cv) = self.dom(a).is_const() {
            k = match k {
                Ck::Lt => Ck::Gt, Ck::Le => Ck::Ge, Ck::Gt => Ck::Lt, Ck::Ge => Ck::Le,
                Ck::Ult => Ck::Ugt, Ck::Ule => Ck::Uge, Ck::Ugt => Ck::Ult, Ck::Uge => Ck::Ule, o => o,
            };
            a = b;
            cv
        } else { return; };
        if k == Ck::Ne && c == 0 && self.nonzero_guarded.insert(a) { nz.push(a); }
        let old = self.dom(a);
        let (lo, hi) = match k {
            Ck::Eq => (old.lo.max(c), old.hi.min(c)),
            Ck::Ne if old.lo == c => (c.saturating_add(1), old.hi),
            Ck::Ne if old.hi == c => (old.lo, c.saturating_sub(1)),
            Ck::Lt => (old.lo, old.hi.min(c.saturating_sub(1))),
            Ck::Le => (old.lo, old.hi.min(c)),
            Ck::Gt => (old.lo.max(c.saturating_add(1)), old.hi),
            Ck::Ge => (old.lo.max(c), old.hi),
            Ck::Ult if c >= 0 => (old.lo.max(0), old.hi.min(c.saturating_sub(1))),
            Ck::Ule if c >= 0 => (old.lo.max(0), old.hi.min(c)),
            Ck::Ugt if c >= 0 && old.lo >= 0 => (old.lo.max(c.saturating_add(1)), old.hi),
            Ck::Uge if c >= 0 && old.lo >= 0 => (old.lo.max(c), old.hi),
            _ => return,
        };
        if lo <= hi && (lo, hi) != (old.lo, old.hi) {
            if let Some(slot) = self.doms.get_mut(a) { saved.push((a, old)); *slot = Domain::range(lo, hi); }
        }
    }
    fn with_n<T>(&mut self, cond: Nid, is_t: bool, f: impl FnOnce(&mut Self) -> Res<T>) -> Res<T> {
        let (mut saved, mut nz) = (Vec::new(), Vec::new());
        self.apply_narrow(cond, is_t, &mut saved, &mut nz);
        let res = f(self);
        for (id, d) in saved.into_iter().rev() { if let Some(slot) = self.doms.get_mut(id) { *slot = d; } }
        for id in nz { self.nonzero_guarded.remove(&id); }
        res
    }
    fn with_branch<T>(&mut self, cond: Nid, is_t: bool, f: impl FnOnce(&mut Self) -> Res<T>) -> Res<T> {
        let sg = self.guard_ok;
        let g = if is_t { cond } else { self.eq0(cond) };
        self.guard_ok = self.and_opt(sg, g);
        let res = self.with_n(cond, is_t, f);
        self.guard_ok = sg;
        res
    }
    fn guard_write(&mut self, old: Nid, new: Nid) -> Nid {
        let v = if let Some(b) = self.loop_brk { self.sel(b, old, new) } else { new };
        if let Some(ro) = self.ret_ok { self.sel(ro, v, old) } else { v }
    }
    fn snap(&self) -> StateSnap { (self.vars.clone(), self.arrs.clone(), self.outs.clone()) }
    fn swap_snap(&mut self, s: StateSnap) -> StateSnap {
        (replace(&mut self.vars, s.0), replace(&mut self.arrs, s.1), replace(&mut self.outs, s.2))
    }
    fn merge_state(&mut self, cond: Nid, t: &StateSnap, f: &StateSnap, sm: Nid) {
        let ((tv, ta, to), (fv, fa, fo)) = (t, f);
        for name in tv.keys().chain(fv.keys()).cloned().collect::<BTreeSet<_>>() {
            if !self.vars.contains_key(&name) && !self.struct_scalars.contains_key(&name) { continue; }
            let ty = tv.get(&name).or_else(|| fv.get(&name)).map_or(Vt::I64, |x| x.1);
            let fb = |s: &mut Self| {
                s.struct_scalars.get(&name).copied().map(|id| s.p(Op::Load { mem: 0, buf: id, lane: 0 }))
            };
            let (Some(tid), Some(fid)) = (tv.get(&name).map(|x| x.0).or_else(|| fb(self)),
                fv.get(&name).map(|x| x.0).or_else(|| fb(self))) else { continue; };
            let v = self.sel(cond, tid, fid);
            self.vars.insert(name, (v, ty));
        }
        for (name, (t_el, ty)) in ta {
            if let Some((f_el, _)) = fa.get(name).filter(|_| self.arrs.contains_key(name)) {
                if t_el.len() == f_el.len() {
                    let m = t_el.iter().zip(f_el).map(|(&a, &b)| self.sel(cond, a, b)).collect();
                    self.arrs.insert(name.clone(), (m, *ty));
                }
            }
        }
        for (b, l) in to.keys().chain(fo.keys()).copied().collect::<BTreeSet<_>>() {
            let tv = to.get(&(b, l)).copied().unwrap_or_else(|| self.p(Op::Load { mem: sm, buf: b, lane: l }));
            let fv = fo.get(&(b, l)).copied().unwrap_or_else(|| self.p(Op::Load { mem: sm, buf: b, lane: l }));
            if tv != fv || Some(tv) != self.outs.get(&(b, l)).copied() {
                let m = self.sel(cond, tv, fv);
                self.store(b, l, m);
            }
        }
    }
    fn if_stmt(&mut self) -> Res<()> {
        self.with_d(|s| {
            let (cond, ss, sm, sb) = (s.node(1)?.0, s.snap(), s.mem, s.loop_brk);
            s.with_branch(cond, true, Self::blk)?;
            let (ts, tb) = (s.swap_snap(ss.clone()), replace(&mut s.loop_brk, sb));
            s.mem = sm;
            let (fs, fb) = if s.eat_i("else") {
                s.with_branch(cond, false, |s| if s.eat_i("if") { s.if_stmt() } else { s.blk() })?;
                (s.swap_snap(ss), replace(&mut s.loop_brk, sb))
            } else { (ss, sb) };
            s.mem = sm;
            s.merge_state(cond, &ts, &fs, sm);
            if tb != fb {
                let z = s.c(0);
                s.loop_brk = Some(s.sel(cond, tb.unwrap_or(z), fb.unwrap_or(z)));
            }
            Ok(())
        })
    }
    fn else_v(&mut self) -> Res<Vals> { if self.eat_i("if") { self.if_vals() } else { self.eblk() } }
    fn if_vals(&mut self) -> Res<Vals> {
        self.with_d(|s| {
            if s.eat_i("let") {
                if !s.eat_i("Some") && !s.eat_i("Ok") { return Err(perr("bad if-let")); }
                let bind = s.delim("(", ")", |s| s.opt_i("mut").id())?;
                let Ev::Opt(val, ok, lty) = s.rs("=")?.prec(1)? else { return Err(perr("bad if-let")); };
                let (sv, sg) = (s.vars.clone(), s.guard_ok);
                if bind != "_" { s.vars.insert(bind, (val, lty)); }
                s.guard_ok = s.and_opt(sg, ok);
                let tv = s.eblk()?;
                (s.vars, s.guard_ok) = (sv, sg);
                return s.rk("else")?.else_v().and_then(|fv| s.merge_v(ok, tv, fv, false));
            }
            let cond = s.node(1)?.0;
            let tv = s.with_branch(cond, true, Self::eblk)?;
            if tv.is_empty() { return Err(perr("empty if")); }
            s.rk("else")?.with_branch(cond, false, Self::else_v).and_then(|fv| s.merge_v(cond, tv, fv, false))
        })
    }
    fn trhs(&mut self) -> Res<Vals> {
        if self.eat_i("if") { return self.if_vals(); }
        if let Some(h) = self.pid().filter(|_| self.is_s(1, "(")).and_then(|n| self.helpers.get(n).cloned()) {
            if !h.ret_checked {
                return self.skip(2).list(|s| s.node(1)).and_then(|a| self.inline_fn(h, a)).map(|(v, _)| v);
            }
        }
        let saved = self.pos;
        if self.eat_s("(") {
            if self.eat_s(")") { return Ok(Vec::new()); }
            let first = self.node(1)?;
            if self.eat_s(",") { return Ok([vec![first], self.list(|s| s.node(1))?].concat()); }
            self.pos = saved;
        }
        if let Some(ev) = self.prim().ok()
            .filter(|_| self.eat_s(".") && matches!(self.pid(), Some("overflowing_add" | "overflowing_sub")))
        {
            let (sub, (lhs, ty)) = (self.id()? == "overflowing_sub", self.real(ev));
            return self.ovf_call(lhs, ty, sub).map(|(v, o)| vec![(v, ty), (o, Vt::Bool)]);
        }
        self.pos = saved;
        Ok(vec![self.node(1)?])
    }
    fn let_stmt(&mut self) -> Res<()> {
        if self.eat_s("(") {
            let names = self.list(|s| s.opt_i("mut").id())?;
            if self.eat_s(":") { self.bal("(", ")")?; }
            let vals = self.rs("=")?.trhs()?;
            if self.rs(";").is_err() || vals.len() != names.len() { return Err(perr("tuple let")); }
            self.vars.extend(names.into_iter().zip(vals).filter(|(n, _)| n != "_"));
            return Ok(());
        }
        let (name, mut ann, mut arr_ann) = (self.opt_i("mut").id()?, None, None);
        if self.eat_s(":") {
            if self.eat_s("[") {
                arr_ann = Some((self.sty()?.1, self.rs(";")?.bound()?));
                self.rs("]")?;
            } else if self.eat_i("u128") { ann = Some(Vt::U128); }
            else if self.eat_i("i128") { ann = Some(Vt::I128); }
            else { ann = Some(self.sty()?.1); }
        }
        if self.rs("=")?.eat_s("[") {
            let first = self.node(1)?;
            let ety = arr_ann.map_or(first.1, |x| x.0);
            let elems = if self.eat_s(";") {
                let n = self.bound()?;
                self.rs("]")?;
                if n <= 0 || n > 64 { return Err(perr("arr len 1..=64")); }
                vec![self.mty(first.0, ety); n as usize]
            } else {
                let mut v = vec![self.mty(first.0, ety)];
                while self.eat_s(",") && !self.is_s(0, "]") {
                    if v.len() >= 64 { return Err(perr("arr len 1..=64")); }
                    let el = self.node(1)?.0;
                    v.push(self.mty(el, ety));
                }
                self.rs("]")?;
                v
            };
            if arr_ann.is_some_and(|(_, an)| an != elems.len() as i64) { return Err(perr("arr len mismatch")); }
            self.rs(";")?;
            self.vars.remove(&name);
            self.arrs.insert(name, (elems, ety));
            return Ok(());
        }
        let (vn, vt) = self.node(1).and_then(|v| self.rs(";").map(|_| v))?;
        self.arrs.remove(&name);
        let entry = match ann {
            Some(t) if t.is_128() && !vt.is_128() => {
                if let Some(cv) = self.dom(vn).is_const() {
                    let w = if t == Vt::I128 || vt.inf().1 { (cv as i128) as u128 } else { u128::from(cv as u64) };
                    let wn = self.c(w as i64);
                    self.wide_c.insert(wn, w);
                    (wn, t)
                } else {
                    if !vt.inf().1 || self.dom(vn).is_nonneg() { self.wide_zext.insert(vn); }
                    (vn, t)
                }
            }
            Some(t) => (self.mty(vn, t), t),
            None => (vn, vt),
        };
        self.vars.insert(name, entry);
        Ok(())
    }
    fn bound(&mut self) -> Res<i64> {
        if let Some(name) = self.pid() {
            if let Some(&v) = self.consts.get(name) { return Ok(self.adv(1, v)); }
            if let Some(&p) = self.param_pos.get(name) { self.pos = p; return Err(perr("runtime loop bound param")); }
        }
        self.s_int()
    }
    fn for_stmt(&mut self) -> Res<()> {
        let for_pos = self.pos.saturating_sub(1);
        let (var, lo) = (self.id()?, self.rk("in")?.bound()?);
        let incl = self.eat_s("..=");
        if !incl { self.rs("..")?; }
        let hi = self.bound()?.checked_add(i64::from(incl)).ok_or_else(|| perr("ovf"))?;
        if lo < 0 || hi < lo || hi - lo > AVX512_U8_LANES as i64 {
            self.pos = for_pos;
            return Err(perr("for bounds 0..=64"));
        }
        if lo == hi { return self.bal("{", "}").map(|_| ()); }
        let (bpos, mut epos, sc, prev_brk, prev_g) =
            (self.pos, self.pos, self.consts.clone(), self.loop_brk.take(), self.guard_ok);
        let (outer_v, outer_a): (BTreeSet<_>, BTreeSet<_>) =
            (self.vars.keys().cloned().collect(), self.arrs.keys().cloned().collect());
        let mut active: Option<Nid> = None;
        for v in lo..hi {
            (self.consts, self.pos, self.loop_brk) = (sc.clone(), bpos, None);
            self.consts.insert(var.clone(), v);
            let (ps, pm) = (self.snap(), self.mem);
            self.guard_ok = match active { None => prev_g, Some(a) => self.and_opt(prev_g, a) };
            self.blk()?;
            epos = self.pos;
            let brk = self.loop_brk.take();
            self.vars.retain(|k, _| outer_v.contains(k) || self.struct_scalars.contains_key(k));
            self.arrs.retain(|k, _| outer_a.contains(k));
            if let Some(a) = active {
                let ns = self.swap_snap(ps.clone());
                self.mem = pm;
                self.merge_state(a, &ns, &ps, pm);
            }
            active = self.apply_brk(active, brk);
            if active.and_then(|a| self.dom(a).is_const()) == Some(0) { break; }
        }
        (self.guard_ok, self.loop_brk, self.consts, self.pos) = (prev_g, prev_brk, sc, epos);
        Ok(())
    }
    fn while_stmt(&mut self) -> Res<()> {
        let (while_pos, cond_pos, prev_brk, prev_g) = (self.pos - 1, self.pos, self.loop_brk.take(), self.guard_ok);
        let (outer_v, outer_a): (BTreeSet<_>, BTreeSet<_>) =
            (self.vars.keys().cloned().collect(), self.arrs.keys().cloned().collect());
        let (mut eff_s, mut eff_m, mut active, mut accums, mut end_pos) =
            (self.snap(), self.mem, None, BTreeSet::new(), None);
        for step in 0..=64 {
            self.pos = cond_pos;
            let cond = self.node(1)?.0;
            if self.dom(cond).is_const() == Some(0) { self.bal("{", "}")?; end_pos = Some(self.pos); break; }
            if step == 64 {
                (self.pos, self.loop_brk, self.guard_ok) = (while_pos, prev_brk, prev_g);
                return Err(perr("while > 64 steps"));
            }
            let c1 = self.dom(cond).is_const() == Some(1);
            let step_act = if c1 { active } else { self.and_opt(active, cond) };
            let pre_c: BTreeMap<_, _> = self.vars.iter()
                .filter_map(|(k, &(id, _))| self.dom(id).is_const().map(|c| (k.clone(), c))).collect();
            let pre_ids: BTreeMap<_, _> = self.vars.iter().map(|(k, &(id, _))| (k.clone(), id)).collect();
            (self.loop_brk, self.guard_ok) = (None, step_act.map_or(prev_g, |a| self.and_opt(prev_g, a)));
            let res = self.with_n(cond, true, Self::blk);
            self.guard_ok = prev_g;
            res?;
            let brk = self.loop_brk.take();
            let ind_vars: BTreeSet<_> = pre_c.iter().filter(|(k, &pc)| {
                self.vars.get(*k).and_then(|&(id, _)| self.dom(id).is_const()).is_some_and(|nc| nc != pc)
            }).map(|(k, _)| k.clone()).collect();
            if !c1 && ind_vars.is_empty() {
                (self.pos, self.loop_brk) = (while_pos, prev_brk);
                return Err(perr("unbounded while"));
            }
            self.vars.retain(|k, _| outer_v.contains(k) || self.struct_scalars.contains_key(k));
            self.arrs.retain(|k, _| outer_a.contains(k));
            for (k, &(nid, _)) in &self.vars {
                if pre_ids.get(k) != Some(&nid) && !ind_vars.contains(k) { accums.insert(k.clone()); }
            }
            if accums.len() > 8 {
                (self.pos, self.loop_brk) = (while_pos, prev_brk);
                return Err(perr("while > 8 accumulators"));
            }
            let (next_act, ns, ps, pm) = (self.apply_brk(step_act, brk), self.snap(), eff_s.clone(), eff_m);
            if let Some(a) = step_act { self.swap_snap(ps.clone()); self.mem = pm; self.merge_state(a, &ns, &ps, pm); }
            if let Some(na) = next_act.filter(|_| brk.is_some()) {
                for k in &ind_vars {
                    let old_id = if step_act.is_some() { ps.0.get(k).map(|x| x.0) }
                        else { pre_c.get(k).map(|&pc| self.c(pc)) };
                    if let (Some(&(tid, ty)), Some(fid)) = (ns.0.get(k), old_id) {
                        let mv = self.sel(na, tid, fid);
                        self.vars.insert(k.clone(), (mv, ty));
                    }
                }
            }
            (eff_s, eff_m, active) = (self.snap(), self.mem, next_act);
            for k in &ind_vars { if let Some(&pair) = ns.0.get(k) { self.vars.insert(k.clone(), pair); } }
            if active.and_then(|a| self.dom(a).is_const()) == Some(0) { end_pos = Some(self.pos); break; }
        }
        self.swap_snap(eff_s);
        (self.mem, self.loop_brk) = (eff_m, prev_brk);
        if let Some(ep) = end_pos { self.pos = ep; }
        Ok(())
    }
    fn assign_rhs(&mut self, bop: Option<&str>, old: impl FnOnce(&mut Self) -> (Nid, Vt)) -> Res<Nid> {
        let val = if let Some(op) = bop {
            let ((o, ty), rhs) = (old(self), self.prec(1)?);
            self.binop(op, Ev::N(o, ty), rhs).and_then(|ev| self.real_chk(ev))?.0
        } else { self.node(1)?.0 };
        self.rs(";").map(|_| val)
    }
    fn buf_store_stmt(&mut self, buf: u8) -> Res<bool> {
        let brk_pos = self.pos;
        let e = bal_toks(&self.toks, brk_pos, "[", "]").ok_or_else(|| perr("unclosed ["))?;
        let bop = comp_op(self.toks.get(e + 1));
        if sym(self.toks.get(e + 1)) != Some("=") && bop.is_none() { return Ok(false); }
        let (bl, ty) = (self.k.bufs.get(buf as usize).map_or(LANES, |b| usize::from(b.lanes)), self.buf_vt(buf));
        let lane = self.try_const(brk_pos + 1, e).ok_or_else(|| { self.pos = brk_pos; perr("non-const lane") })
            .and_then(|lv| chk_lane(lv, bl).map_err(|err| { self.pos = brk_pos; err }))?;
        self.pos = e + 2;
        let old_id = (bop.is_some() || self.guard_ok.is_some() || self.ret_ok.is_some())
            .then(|| self.p(Op::Load { mem: self.mem, buf, lane }));
        let val = self.assign_rhs(bop, |s| (old_id.unwrap_or_else(|| s.p(Op::Load { mem: s.mem, buf, lane })), ty))?;
        let val = match old_id { Some(oid) => self.guard_write(oid, val), None => val };
        self.touch(buf, lane);
        self.store(buf, lane, val);
        Ok(true)
    }
    fn arr_mux(&mut self, elems: &[Nid], sidx: Nid) -> Nid {
        let mut acc = elems[0];
        for (k, &el) in elems.iter().enumerate().skip(1) {
            let eq = self.pc(|kc| Op::Cmp(Ck::Eq, sidx, kc), k as i64);
            acc = self.sel(eq, el, acc);
        }
        acc
    }
    fn guard_arr_idx(&mut self, idx: Nid, len: usize) -> Nid {
        let d = self.dom(idx);
        if !d.is_empty() && d.lo >= 0 && d.hi < len as i64 {
            if let Some(g) = self.guard_ok { self.sel_c(g, idx, 0) } else { idx }
        } else { self.p(Op::BoundsCheck { idx, limit: len as i64 }) }
    }
    fn arr_store_stmt(&mut self, name: &str) -> Res<bool> {
        let e = bal_toks(&self.toks, self.pos + 1, "[", "]").ok_or_else(|| perr("unclosed ["))?;
        let bop = comp_op(self.toks.get(e + 1));
        if sym(self.toks.get(e + 1)) != Some("=") && bop.is_none() { return Ok(false); }
        let (mut elems, ety) = self.arrs.get(name).cloned().ok_or_else(|| perr("arr"))?;
        let len = elems.len();
        if let Some(lv) = self.try_const(self.pos + 2, e) {
            if lv < 0 || lv >= len as i64 { return Err(perr("arr oob")); }
            self.pos = e + 2;
            let old = elems[lv as usize];
            let val = self.assign_rhs(bop, |_| (old, ety)).map(|v| self.mty(v, ety))?;
            elems[lv as usize] = self.guard_write(old, val);
            self.arrs.insert(name.to_owned(), (elems, ety));
            return Ok(true);
        }
        if len > 16 { return Err(perr("dyn arr > 16")); }
        let idx = self.skip(2).node(1)?.0;
        self.rs("]")?;
        self.pos = e + 2;
        let sidx = self.guard_arr_idx(idx, len);
        let old_val = self.arr_mux(&elems, sidx);
        let val = self.assign_rhs(bop, |_| (old_val, ety)).map(|v| self.mty(v, ety))?;
        let val = self.guard_write(old_val, val);
        for (k, el) in elems.iter_mut().enumerate() {
            let eq = self.pc(|kc| Op::Cmp(Ck::Eq, sidx, kc), k as i64);
            *el = self.sel(eq, val, *el);
        }
        self.arrs.insert(name.to_owned(), (elems, ety));
        Ok(true)
    }
    fn stmt(&mut self, allow_if: bool) -> Res<bool> {
        if self.eat_i("for") { return self.for_stmt().map(|()| true); }
        if self.eat_i("while") { return self.while_stmt().map(|()| true); }
        if self.eat_i("break") { self.rs(";")?; self.loop_brk = Some(self.c(1)); return Ok(true); }
        if self.pid() == Some("let") && !matches!(self.pid_at(1), Some("Some" | "Ok")) {
            return self.skip(1).let_stmt().map(|()| true);
        }
        if allow_if && self.eat_i("if") { return self.if_stmt().map(|()| true); }
        if self.eat_i("assert") {
            let (vn, chk) = self.parse_assert()?;
            self.vars.extend(vn.map(|n| (n, (chk, Vt::I64))));
            return self.rs(";").map(|_| true);
        }
        let Some(Tok::Id(name)) = self.peek().cloned() else { return Ok(false); };
        if self.struct_params.contains_key(&name) && self.is_s(1, ".") {
            let Some(fname) = self.pid_at(2).map(str::to_owned) else { return Ok(false); };
            if self.is_s(3, "[") {
                let e = bal_toks(&self.toks, self.pos + 3, "[", "]").ok_or_else(|| perr("unclosed ["))?;
                if sym(self.toks.get(e + 1)) == Some("=") || comp_op(self.toks.get(e + 1)).is_some() {
                    let buf = self.ensure_struct_buf(&name, &fname, true)?;
                    return self.skip(3).buf_store_stmt(buf);
                }
            }
            let bop = comp_op(self.toks.get(self.pos + 3));
            if self.is_s(3, "=") || bop.is_some() {
                let (bname, _, oty) = self.ensure_struct_scalar(&name, &fname, true)?;
                let oid = self.vars[&bname].0;
                let m = self.skip(4).assign_rhs(bop, |_| (oid, oty)).map(|v| self.mty(v, oty))?;
                let gv = self.guard_write(oid, m);
                self.vars.insert(bname, (gv, oty));
                return Ok(true);
            }
        }
        if self.arrs.contains_key(&name) && self.is_s(1, "[") { return self.arr_store_stmt(&name); }
        if let Some(&buf) = self.bufs.get(&name).filter(|_| self.is_s(1, "[")) {
            let save = self.pos;
            let ok = self.skip(1).buf_store_stmt(buf)?;
            if !ok { self.pos = save; }
            return Ok(ok);
        }
        let bop = comp_op(self.toks.get(self.pos + 1));
        if let Some(&(oid, oty)) = self.vars.get(&name).filter(|_| self.is_s(1, "=") || bop.is_some()) {
            let m = self.skip(2).assign_rhs(bop, |_| (oid, oty)).map(|v| self.mty(v, oty))?;
            let fv = if self.dom(oid).is_const().is_some() && self.dom(m).is_const().is_some() { m }
                else { self.guard_write(oid, m) };
            self.vars.insert(name, (fv, oty));
            return Ok(true);
        }
        Ok(false)
    }
    fn blk(&mut self) -> Res<()> {
        self.with_d(|s| {
            s.rs("{")?;
            while !s.eat_s("}") { if s.pos >= s.toks.len() || !s.stmt(true)? { return Err(perr("bad stmt")); } }
            Ok(())
        })
    }
    fn is_early_ret(&self) -> bool {
        find_brace(&self.toks, self.pos + 1).is_some_and(|p| id_s(self.toks.get(p + 1)) == Some("return"))
    }
    fn is_nontail_if(&self) -> bool {
        let mut p = self.pos;
        loop {
            let Some(end) = find_brace(&self.toks, p).and_then(|b| bal_toks(&self.toks, b, "{", "}")) else {
                return false;
            };
            p = end + 1;
            if id_s(self.toks.get(p)) != Some("else") { return true; }
            p += 1;
            if id_s(self.toks.get(p)) == Some("if") { p += 1; continue; }
            let Some(e2) = (sym(self.toks.get(p)) == Some("{")).then(|| bal_toks(&self.toks, p, "{", "}")).flatten()
                else { return false; };
            p = e2 + 1;
            break;
        }
        if sym(self.toks.get(p)) == Some(";") { p += 1; }
        sym(self.toks.get(p)) != Some("}")
    }
    fn tail_close(&mut self, checked: Option<usize>) -> Res<(Vals, Option<Nid>)> {
        let res = match checked {
            Some(ar) => { let (v, o) = self.parse_checked_expr(ar)?; (v, Some(o)) }
            None => (self.trhs()?, None),
        };
        self.eat_s(";");
        self.rs("}").map(|_| res)
    }
    fn etail_inner(&mut self, checked: Option<usize>) -> Res<(Vals, Option<Nid>)> {
        self.with_d(|s| loop {
            if s.pos >= s.toks.len() { return Err(perr("unclosed expr")); }
            if let Some(ar) = checked {
                if s.pid() == Some("let") && matches!(s.pid_at(1), Some("Some" | "Ok")) {
                    let bind = s.skip(2).delim("(", ")", |s| s.opt_i("mut").id())?;
                    let Ev::Opt(val, ok, ty) = s.rs("=")?.prec(1)? else { return Err(perr("bad let-else")); };
                    let (ev, eok) = s.rk("else")?.rs("{")?.rk("return")?.tail_close(Some(ar))?;
                    s.rs(";")?;
                    let (ss, sm, sg) = (s.snap(), s.mem, s.guard_ok);
                    if bind != "_" { s.vars.insert(bind, (val, ty)); }
                    s.guard_ok = s.and_opt(sg, ok);
                    let res = s.etail_inner(Some(ar));
                    s.guard_ok = sg;
                    let (fv, fok) = res?;
                    let ns = s.swap_snap(ss.clone());
                    s.mem = sm;
                    s.merge_state(ok, &ns, &ss, sm);
                    let tc = fok.unwrap_or_else(|| s.c(1));
                    let fc = eok.unwrap_or_else(|| s.c(0));
                    let mok = s.sel(ok, tc, fc);
                    return Ok((s.merge_v(ok, fv, ev, false)?, Some(mok)));
                }
            }
            if s.stmt(false)? { continue; }
            if s.eat_i("return") { return s.tail_close(checked); }
            if s.pid() == Some("if") && s.is_early_ret() {
                let (cond, ss, sm) = (s.skip(1).node(1)?.0, s.snap(), s.mem);
                let (tv, tok) = s.with_branch(cond, true, |s| s.rs("{")?.rk("return")?.tail_close(checked))?;
                let bs = s.swap_snap(ss.clone());
                s.mem = sm;
                let (fv, fok) = s.with_branch(cond, false, |s| s.etail_inner(checked))?;
                let ns = s.swap_snap(ss);
                s.mem = sm;
                s.merge_state(cond, &bs, &ns, sm);
                let mok = match (tok, fok) { (Some(t), Some(f)) => Some(s.sel(cond, t, f)), _ => None };
                return Ok((s.merge_v(cond, tv, fv, false)?, mok));
            }
            if s.pid() == Some("if") && s.is_nontail_if() { s.skip(1).if_stmt()?; s.eat_s(";"); continue; }
            return s.tail_close(checked);
        })
    }
    fn eblk(&mut self) -> Res<Vals> { Ok(self.rs("{")?.etail_inner(None)?.0) }
    fn eblk_checked(&mut self, arity: usize) -> Res<(Vals, Nid)> {
        let (prev_r, prev_g) = (self.ret_ok.take(), self.guard_ok);
        let res = self.rs("{")?.etail_inner(Some(arity));
        let r = self.ret_ok.take();
        (self.ret_ok, self.guard_ok) = (prev_r, prev_g);
        let (vals, ok) = res?;
        let ok = ok.unwrap_or_else(|| self.c(1));
        Ok((vals, r.map_or(ok, |ro| self.p(Op::BitAnd(ro, ok)))))
    }
    fn parse_checked_expr(&mut self, arity: usize) -> Res<(Vals, Nid)> {
        if self.eat_i("Ok") || self.eat_i("Some") {
            let vals = self.delim("(", ")", |s| {
                if arity == 0 { if s.eat_s("(") { s.rs(")")?; } Ok(Vec::new()) } else { s.trhs() }
            })?;
            if vals.len() != arity { return Err(perr("checked arity")); }
            return Ok((vals, self.c(1)));
        }
        if self.eat_i("Err") { self.bal("(", ")")?; return Ok((vec![(self.c(0), Vt::I64); arity], self.c(0))); }
        if self.eat_i("None") { return Ok((vec![(self.c(0), Vt::I64); arity], self.c(0))); }
        if self.eat_i("if") {
            let cond = self.node(1)?.0;
            let (tv, tok) = self.with_branch(cond, true, |s| s.eblk_checked(arity))?;
            let (fv, fok) = self.rk("else")?.with_branch(cond, false, |s| {
                if s.is_s(0, "{") { s.eblk_checked(arity) } else { s.parse_checked_expr(arity) }
            })?;
            return Ok((self.merge_v(cond, tv, fv, false)?, self.sel(cond, tok, fok)));
        }
        if let Some(h) = self.pid().filter(|_| self.is_s(1, "("))
            .and_then(|n| self.helpers.get(n).filter(|h| h.ret_checked).cloned())
        {
            let args = self.skip(2).list(|s| s.node(1))?;
            let (vals, ok) = self.inline_fn(h, args)?;
            if vals.len() != arity { return Err(perr("checked arity")); }
            return Ok((vals, ok.unwrap_or_else(|| self.c(1))));
        }
        let expr_pos = self.pos;
        if let Ev::Opt(v, ok, ty) = self.prec(1)? {
            if arity == 1 { return Ok((vec![(v, ty)], ok)); }
        }
        self.pos = expr_pos;
        Err(perr("need Ok/Some/Err/None"))
    }
    fn skip_expr(&mut self, min_p: u8) -> Res<()> {
        let mut d = 0usize;
        while self.pos < self.toks.len() {
            let s = sym(self.peek());
            if d == 0 && (matches!(s, Some(";" | "," | ")" | "]" | "}" | "{"))
                || BINOPS.iter().find(|b| Some(b.0) == s).is_some_and(|&(_, p)| p < min_p))
            { break; }
            d = step_depth(d, s, false);
            self.pos += 1;
        }
        Ok(())
    }
    fn prec(&mut self, min_p: u8) -> Res<Ev> {
        self.with_d(|s| {
            let mut lhs = s.cast()?;
            while let Some(&(op, p)) = BINOPS.iter().find(|b| Some(b.0) == sym(s.peek())) {
                if p < min_p { break; }
                let op_pos = s.pos;
                s.skip(1);
                if op == "&&" || op == "||" {
                    let (ln, want_sc) = (s.real_chk(lhs)?.0, i64::from(op == "||"));
                    if s.dom(ln).is_const() == Some(want_sc) {
                        s.skip_expr(p + 1)?;
                        lhs = Ev::N(s.c(want_sc), Vt::Bool);
                        continue;
                    }
                    let rhs = s.with_branch(ln, op == "&&", |s| s.prec(p + 1))?;
                    lhs = s.binop(op, Ev::N(ln, Vt::Bool), rhs).map_err(|err| { s.pos = op_pos; err })?;
                } else {
                    let rhs = s.prec(p + 1)?;
                    lhs = s.binop(op, lhs, rhs).map_err(|err| { s.pos = op_pos; err })?;
                }
            }
            Ok(lhs)
        })
    }
    fn binop(&mut self, op: &str, lhs: Ev, rhs: Ev) -> Res<Ev> {
        if matches!(lhs, Ev::Opt(..)) || matches!(rhs, Ev::Opt(..)) { return Err(perr("unhandled Option/Result")); }
        if matches!(lhs, Ev::N(_, t) if t.is_128()) || matches!(rhs, Ev::N(_, t) if t.is_128()) {
            let ((ln, ty), (rn, rty)) = (self.real_chk(lhs)?, self.real_chk(rhs)?);
            if matches!(op, "<<" | ">>") && ty.is_128() {
                return Ok(Ev::N(self.shift(ln, ty, rn, op == ">>", false)?, ty));
            }
            let w_ty = if ty.is_128() { ty } else { rty };
            let is_sgn = w_ty == Vt::I128;
            let lw = if ty.is_128() { self.wide_c.get(&ln).copied() }
                else { self.dom(ln).is_const().map(|c| if ty.inf().1 { (c as i128) as u128 } else { u128::from(c as u64) }) };
            let rw = if rty.is_128() { self.wide_c.get(&rn).copied() }
                else { self.dom(rn).is_const().map(|c| if rty.inf().1 { (c as i128) as u128 } else { u128::from(c as u64) }) };
            if let (Some(a), Some(b)) = (lw, rw) {
                if let Some(cmp_res) = match op {
                    "==" => Some(a == b), "!=" => Some(a != b),
                    "<" => Some(if is_sgn { (a as i128) < (b as i128) } else { a < b }),
                    "<=" => Some(if is_sgn { (a as i128) <= (b as i128) } else { a <= b }),
                    ">" => Some(if is_sgn { (a as i128) > (b as i128) } else { a > b }),
                    ">=" => Some(if is_sgn { (a as i128) >= (b as i128) } else { a >= b }),
                    _ => None,
                } { return Ok(Ev::N(self.c(i64::from(cmp_res)), Vt::Bool)); }
                if matches!(op, "/" | "%") && b == 0 {
                    return Ok(Ev::N(self.p(if op == "/" { Op::Div(ln, rn) } else { Op::Rem(ln, rn) }), w_ty));
                }
                let res = match op {
                    "+" => a.wrapping_add(b), "-" => a.wrapping_sub(b), "*" => a.wrapping_mul(b),
                    "&" => a & b, "|" => a | b, "^" => a ^ b,
                    "/" => if is_sgn { (a as i128).wrapping_div(b as i128) as u128 } else { a / b },
                    "%" => if is_sgn { (a as i128).wrapping_rem(b as i128) as u128 } else { a % b },
                    _ => return Err(perr("wide 128-bit op")),
                };
                let n = self.c(res as i64);
                self.wide_c.insert(n, res);
                return Ok(Ev::N(n, w_ty));
            }
            if op == "&" {
                let zm = if self.wide_zext.contains(&ln) { rw.map(|m| (ln, m)) }
                    else if self.wide_zext.contains(&rn) { lw.map(|m| (rn, m)) }
                    else { None };
                if let Some((x, mask)) = zm {
                    if (mask as u64) == u64::MAX { return Ok(Ev::N(x, w_ty)); }
                    let r = self.pc(|m| Op::BitAnd(x, m), mask as i64);
                    self.wide_zext.insert(r);
                    return Ok(Ev::N(r, w_ty));
                }
                if self.wide_zext.contains(&ln) && self.wide_zext.contains(&rn) {
                    let r = self.p(Op::BitAnd(ln, rn));
                    self.wide_zext.insert(r);
                    return Ok(Ev::N(r, w_ty));
                }
            }
            return Err(perr("wide 128-bit op"));
        }
        if op == "^" {
            if let (Ev::N(o, ty), Ev::Mxr(a, b, c, _)) | (Ev::Mxr(a, b, c, _), Ev::N(o, ty)) = (lhs, rhs) {
                if o == a || o == b { return Ok(Ev::N(self.sel(c, if o == b { a } else { b }, o), ty)); }
            }
            let ((ln, ty), (rn, _)) = (self.real(lhs), self.real(rhs));
            return Ok(match (self.dom(ln).is_const(), self.dom(rn).is_const()) {
                (Some(a), Some(b)) => Ev::N(self.c(a ^ b), ty),
                _ => Ev::Xor(ln, rn, ty),
            });
        }
        if op == "&" {
            if let (Ev::Xor(a, b, ty), Ev::N(m, _)) | (Ev::N(m, _), Ev::Xor(a, b, ty)) = (lhs, rhs) {
                if let Some(&(c, mb)) = self.bmasks.get(&m) {
                    let fits = mb == u64::MAX || [self.dom(a), self.dom(b)].iter()
                        .all(|d| !d.is_empty() && d.is_nonneg() && (d.hi as u64) <= mb);
                    if fits { return Ok(Ev::Mxr(a, b, c, ty)); }
                }
            }
        }
        let ((ln, ty), (rn, rty)) = (self.real_chk(lhs)?, self.real_chk(rhs)?);
        if ty == Vt::F32 || rty == Vt::F32 {
            if let Some(k) = cmp_k(op, false) { return Ok(Ev::N(self.p(Op::FCmp(k, ln, rn)), Vt::Bool)); }
            let &(_, ctor) = F32_BINOPS.iter().find(|&&(s, _)| s == op)
                .ok_or_else(|| perr(format!("bad f32 binop '{op}'")))?;
            return Ok(Ev::N(self.p(ctor(ln, rn)), Vt::F32));
        }
        if op == "!=" && is01(self.dom(ln)) && self.dom(rn).is_const() == Some(0) { return Ok(Ev::N(ln, Vt::Bool)); }
        if let Some(k) = cmp_k(op, ty.u64_cmp() || rty.u64_cmp()) {
            return Ok(Ev::N(self.p(Op::Cmp(k, ln, rn)), Vt::Bool));
        }
        if op == "||" || op == "&&" {
            let (ba, bb) = (self.as_b(ln), self.as_b(rn));
            let (da, db) = (self.dom(ba).is_const(), self.dom(bb).is_const());
            let r = if op == "&&" {
                if da == Some(1) { bb } else if db == Some(1) { ba }
                else if da == Some(0) || db == Some(0) { self.c(0) } else { self.p(Op::BitAnd(ba, bb)) }
            } else if da == Some(0) { bb } else if db == Some(0) { ba }
            else if da == Some(1) || db == Some(1) { self.c(1) }
            else { let s = self.p(Op::Add(ba, bb)); self.as_b(s) };
            return Ok(Ev::N(r, Vt::Bool));
        }
        let eff_ty = if ty == Vt::I64 && rty.u64_cmp() && self.dom(ln).is_const().is_some() { rty } else { ty };
        if let Some(&(_, ctor)) = INT_ARITH_OPS.iter().find(|&&(s, _)| s == op) {
            return Ok(Ev::N(self.pm(ctor(ln, rn), eff_ty), eff_ty));
        }
        let div_ty = if ty.u64_cmp() { ty } else if rty.u64_cmp() { rty } else { eff_ty };
        let (n, out_ty) = match op {
            "|" => (if let (Some(a), Some(b)) = (self.dom(ln).is_const(), self.dom(rn).is_const()) { self.c(a | b) }
                else if disjoint_or_pow2(self.dom(ln), self.dom(rn)) || disjoint_or_pow2(self.dom(rn), self.dom(ln)) {
                    self.p(Op::Add(ln, rn))
                } else { self.p(Op::BitOr(ln, rn)) }, eff_ty),
            "&" => (self.p(Op::BitAnd(ln, rn)), eff_ty),
            "<<" | ">>" => (self.shift(ln, ty, rn, op == ">>", false)?, ty),
            "/" => (self.div_rem(ln, rn, div_ty, false), div_ty),
            _ => (self.div_rem(ln, rn, div_ty, true), div_ty),
        };
        Ok(Ev::N(n, out_ty))
    }
    fn lower_f32_method(&mut self, n: Nid, m: &str, m_pos: usize) -> Res<(Nid, Vt)> {
        let args = self.rs("(").and_then(|s| s.list(|s| s.node(1).map(|x| x.0)))?;
        if m == "to_bits" && args.is_empty() {
            if let Some(d) = self.doms.get_mut(n) { *d = d.meet(Domain::range(0, i64::from(u32::MAX))); }
            return Ok((n, Vt::U32));
        }
        let op = match args.as_slice() {
            [] => F32_UNARY_METHODS.iter().find(|&&(nm, _)| nm == m)
                .ok_or_else(|| { self.pos = m_pos; perr(format!("bad f32 method '.{m}'")) })?.1(n),
            &[a] => F32_BIN_METHODS.iter().find(|&&(nm, _)| nm == m)
                .ok_or_else(|| { self.pos = m_pos; perr(format!("bad f32 method '.{m}'")) })?.1(n, a),
            &[b, c] if m == "mul_add" => Op::FFma(n, b, c),
            _ => { self.pos = m_pos; return Err(perr(format!("bad f32 method '.{m}'"))); }
        };
        Ok((self.p(op), Vt::F32))
    }
    fn lower_int_method(&mut self, n: Nid, ty: Vt, m: &str, m_pos: usize) -> Res<(Nid, Vt)> {
        let arg = self.delim("(", ")", |s| if s.is_s(0, ")") { Ok(None) } else { Ok(Some(s.node(1)?.0)) })?;
        let &(_, _, needs_zext, kind) = INT_METHODS.iter().find(|&&(nm, ta, _, _)| nm == m && ta == arg.is_some())
            .ok_or_else(|| { self.pos = m_pos; perr(format!("bad method '.{m}'")) })?;
        let ((b, sgn, uty), a) = (ty.inf(), arg.unwrap_or(0));
        let zv = if needs_zext { self.zext(n, ty) } else { n };
        match kind {
            Mk::WrapNeg => Ok((self.po(Op::Const(0), |z| Op::Sub(z, n), Some(ty)), ty)),
            Mk::Abs => {
                let z = self.c(0);
                let (lt, neg) = (self.p(Op::Cmp(Ck::Lt, n, z)), self.p(Op::Sub(z, n)));
                Ok((self.pm(Op::Select { cond: lt, t_val: neg, f_val: n }, ty), ty))
            }
            Mk::Popcnt => Ok((self.p(Op::Popcnt(zv)), Vt::U32)),
            Mk::Tzcnt => {
                let v = if b < 64 { self.pc(|h| Op::BitOr(n, h), 1i64 << b) } else { n };
                Ok((self.p(Op::Tzcnt(v)), Vt::U32))
            }
            Mk::Lzcnt => {
                let mut v = zv;
                for s in [1u8, 2, 4, 8, 16, 32] {
                    if s < b { v = self.po(self.ushr(v, s), |sh| Op::BitOr(v, sh), None); }
                }
                let pc = self.p(Op::Popcnt(v));
                Ok((self.pc(|wc| Op::Sub(wc, pc), i64::from(b)), Vt::U32))
            }
            Mk::SwapBytes => {
                let mut v = zv;
                for (sh, mask) in [
                    (8, 0x00FF_00FF_00FF_00FFu64), (16, 0x0000_FFFF_0000_FFFF), (32, 0x0000_0000_FFFF_FFFF),
                ] {
                    if sh >= b { break; }
                    let mc = self.c(mask as i64);
                    let lsh = self.po(Op::BitAnd(v, mc), |lo| Op::Shl(lo, sh), None);
                    let hi = self.po(self.ushr(v, sh), |r| Op::BitAnd(r, mc), None);
                    v = self.p(Op::BitOr(lsh, hi));
                }
                Ok((self.mty(v, ty), ty))
            }
            Mk::IsPow2 => {
                if sgn { self.pos = m_pos; return Err(perr("bad method")); }
                let (nz, dec) = (self.pc(|z| Op::Cmp(Ck::Ne, zv, z), 0), self.pc(|o| Op::Sub(zv, o), 1));
                let and = self.p(Op::BitAnd(zv, dec));
                let eq0 = self.eq0(and);
                Ok((self.p(Op::BitAnd(nz, eq0)), Vt::Bool))
            }
            Mk::WrapArith(ctor) => Ok((self.pm(ctor(n, a), ty), ty)),
            Mk::SatAddSub(sub) => {
                if sgn { self.pos = m_pos; return Err(perr(format!("bad method '.{m}'"))); }
                let (raw, ovf, lc) = self.ovf(n, a, ty, sub);
                let sat = if sub { self.c(0) } else { lc.unwrap_or_else(|| self.c(-1)) };
                Ok((self.sel(ovf, sat, raw), ty))
            }
            Mk::AbsDiff => {
                let k = if ty.u64_cmp() { Ck::Uge } else { Ck::Ge };
                let (ge, d1, d2) = (self.p(Op::Cmp(k, n, a)), self.p(Op::Sub(n, a)), self.p(Op::Sub(a, n)));
                Ok((self.pm(Op::Select { cond: ge, t_val: d1, f_val: d2 }, uty), uty))
            }
            Mk::WrapShift(shr) => Ok((self.shift(n, ty, a, shr, true).map_err(|err| { self.pos = m_pos; err })?, ty)),
            Mk::Rotate(left) => {
                let s = self.msh(a, ty);
                let diff = self.pc(|wc| Op::Sub(wc, s), i64::from(b));
                let (ls, rs) = if left { (s, self.msh(diff, ty)) } else { (self.msh(diff, ty), s) };
                let (x, y) = (self.shift(zv, uty, ls, false, true)?, self.shift(zv, uty, rs, true, true)?);
                Ok((self.pm(Op::BitOr(x, y), ty), ty))
            }
            Mk::MinMax(op) => {
                let k = cmp_k(op, ty.u64_cmp()).unwrap_or(Ck::Lt);
                Ok((self.po(Op::Cmp(k, n, a), |c| Op::Select { cond: c, t_val: n, f_val: a }, None), ty))
            }
            Mk::DivCeil => {
                let d = self.dom(a).is_const().filter(|&d| d > 0 && self.dom(n).is_nonneg())
                    .ok_or_else(|| { self.pos = m_pos; perr("div_ceil") })?;
                let sum = self.pc(|k| Op::Add(n, k), d - 1);
                Ok((self.div_rem(sum, a, ty, false), ty))
            }
        }
    }
    fn lower_opt_method(&mut self, v: Nid, ok: Nid, ty: Vt, m: &str, m_pos: usize) -> Res<Ev> {
        if m == "unwrap_or" {
            let d = self.delim("(", ")", |s| s.node(1))?.0;
            return Ok(Ev::N(self.sel(ok, v, d), ty));
        }
        self.delim("(", ")", |_| Ok(()))?;
        match m {
            "copied" | "cloned" => Ok(Ev::Opt(v, ok, ty)),
            "unwrap_or_default" => Ok(Ev::N(self.sel_c(ok, v, 0), ty)),
            "is_some" | "is_ok" => Ok(Ev::N(ok, Vt::Bool)),
            "is_none" | "is_err" => Ok(Ev::N(self.eq0(ok), Vt::Bool)),
            _ => { self.pos = m_pos; Err(perr("bad Option/Result method")) }
        }
    }
    fn lower_checked_method(&mut self, n: Nid, ty: Vt, m: &str) -> Res<Ev> {
        let (b, sgn, _) = ty.inf();
        if m == "checked_div" {
            let rhs = self.delim("(", ")", |s| s.node(1))?.0;
            let nz = self.pc(|z| Op::Cmp(Ck::Ne, rhs, z), 0);
            let ok = if sgn {
                let mn = self.pc(|c| Op::Cmp(Ck::Eq, n, c), i64::MIN >> (64 - b));
                let n1 = self.pc(|c| Op::Cmp(Ck::Eq, rhs, c), -1);
                let ov = self.p(Op::BitAnd(mn, n1));
                let no = self.eq0(ov);
                self.p(Op::BitAnd(nz, no))
            } else { nz };
            let sr = self.sel_c(ok, rhs, 1);
            let q = if ty.u64_cmp() { self.div_rem(n, sr, ty, false) } else { self.p(Op::Div(n, sr)) };
            return Ok(Ev::Opt(self.mty(q, ty), ok, ty));
        }
        let sub = m == "checked_sub";
        if !sgn {
            let (v, ovf) = self.ovf_call(n, ty, sub)?;
            return Ok(Ev::Opt(v, self.eq0(ovf), ty));
        }
        let rhs = self.delim("(", ")", |s| s.node(1))?.0;
        let raw = self.p(if sub { Op::Sub(n, rhs) } else { Op::Add(n, rhs) });
        let ok = if b < 64 {
            let lo = i64::MIN >> (64 - b);
            let (ge, le) = (self.pc(|c| Op::Cmp(Ck::Ge, raw, c), lo), self.pc(|c| Op::Cmp(Ck::Le, raw, c), !lo));
            self.p(Op::BitAnd(ge, le))
        } else {
            let (a, c) = (self.p(Op::BitXor(n, if sub { rhs } else { raw })),
                self.p(Op::BitXor(if sub { n } else { rhs }, raw)));
            let sg = self.p(Op::BitAnd(a, c));
            self.pc(|z| Op::Cmp(Ck::Ge, sg, z), 0)
        };
        Ok(Ev::Opt(self.mty(raw, ty), ok, ty))
    }
    fn cast(&mut self) -> Res<Ev> {
        let mut expr = self.prim()?;
        loop {
            let q_pos = self.pos;
            if self.eat_s("?") {
                let Ev::Opt(v, ok, ty) = expr else { self.pos = q_pos; return Err(perr("? needs Option/Result")); };
                if !self.in_checked { self.pos = q_pos; return Err(perr("? outside checked fn")); }
                (self.ret_ok, self.guard_ok) = (self.and_opt(self.ret_ok, ok), self.and_opt(self.guard_ok, ok));
                expr = Ev::N(v, ty);
            } else if self.eat_s(".") {
                let m_pos = self.pos;
                let m = self.id()?;
                expr = match expr {
                    Ev::Opt(v, ok, ty) => self.lower_opt_method(v, ok, ty, &m, m_pos)?,
                    _ => {
                        let (n, ty) = self.real(expr);
                        if ty == Vt::F32 { let (r, o) = self.lower_f32_method(n, &m, m_pos)?; Ev::N(r, o) }
                        else if matches!(m.as_str(), "checked_add" | "checked_sub" | "checked_div") {
                            self.lower_checked_method(n, ty, &m)?
                        } else { let (r, o) = self.lower_int_method(n, ty, &m, m_pos)?; Ev::N(r, o) }
                    }
                };
            } else if self.eat_i("as") {
                let (n, src_ty) = self.real_chk(expr)?;
                let w_dst = if self.eat_i("u128") { Some(Vt::U128) }
                    else if self.eat_i("i128") { Some(Vt::I128) }
                    else { None };
                if let Some(dst_ty) = w_dst {
                    let wn = if src_ty.is_128() { n }
                        else if let Some(cv) = self.dom(n).is_const() {
                            let w = if src_ty.inf().1 { (cv as i128) as u128 } else { u128::from(cv as u64) };
                            let cn = self.c(w as i64);
                            self.wide_c.insert(cn, w);
                            cn
                        } else {
                            if !src_ty.inf().1 || self.dom(n).is_nonneg() { self.wide_zext.insert(n); }
                            n
                        };
                    expr = Ev::N(wn, dst_ty);
                } else {
                    let (_, ty, _) = self.sty()?;
                    expr = Ev::N(self.mty(n, ty), ty);
                }
            } else { break; }
        }
        Ok(expr)
    }
    fn inline_fn(&mut self, helper: HelperFn, args: Vals) -> Res<(Vals, Option<Nid>)> {
        if self.inl_d >= 12 || self.k.nodes.len() > 8192 || args.len() != helper.params.len() {
            return Err(perr("helper"));
        }
        let (st, sp, sv, sa) = (replace(&mut self.toks, helper.body), replace(&mut self.pos, 0),
            take(&mut self.vars), take(&mut self.arrs));
        let (si, sc, sg) = (replace(&mut self.impl_ty, helper.impl_ty),
            replace(&mut self.in_checked, helper.ret_checked), self.guard_ok);
        self.vars.extend(helper.params.into_iter().zip(args).map(|((pn, pvt), (aid, _))| (pn, (aid, pvt))));
        self.inl_d += 1;
        let res = if helper.ret_checked { self.eblk_checked(helper.ret_arity).map(|(v, o)| (v, Some(o))) }
            else { self.eblk().and_then(|v| if v.is_empty() { Err(perr("empty helper")) } else { Ok((v, None)) }) };
        self.inl_d -= 1;
        (self.toks, self.pos, self.vars, self.arrs, self.impl_ty, self.in_checked, self.guard_ok) =
            (st, sp, sv, sa, si, sc, sg);
        res
    }
    fn finish_helper(&mut self, h: HelperFn) -> Res<Ev> {
        let (vals, ok) = self.list(|s| s.node(1)).and_then(|a| self.inline_fn(h, a))?;
        match ok {
            Some(o) if vals.len() == 1 => Ok(Ev::Opt(vals[0].0, o, vals[0].1)),
            Some(_) => Err(perr("helper arity")),
            None => one_val(vals, "helper"),
        }
    }
    fn lower_path_prim(&mut self, name: &str) -> Res<Ev> {
        let m_pos = self.pos;
        let m = self.id()?;
        let pfx = if name == "Self" { self.impl_ty.as_deref().unwrap_or(name) } else { name };
        let qname = format!("{pfx}::{m}");
        if self.is_s(0, "(") {
            if let Some(h) = self.helpers.get(&qname)
                .or_else(|| (name == "Self").then(|| self.helpers.get(&m)).flatten()).cloned()
            { return self.skip(1).finish_helper(h).map_err(|err| { self.pos = m_pos; err }); }
        }
        if let Some(&c) = self.consts.get(&qname) { return Ok(Ev::N(self.c(c), Vt::I64)); }
        if name == "f32" && m == "from_bits" {
            let a = self.delim("(", ")", |s| s.node(1))?.0;
            return Ok(Ev::N(self.dom(a).is_const().map_or(a, |c| self.p(Op::FConst(c as u32))), Vt::F32));
        }
        if m == "from" {
            let (a, src_ty) = self.delim("(", ")", |s| s.node(1))?;
            if matches!(name, "u128" | "i128") {
                let dst_ty = if name == "u128" { Vt::U128 } else { Vt::I128 };
                let wn = if src_ty.is_128() { a }
                    else if let Some(cv) = self.dom(a).is_const() {
                        let w = if src_ty.inf().1 { (cv as i128) as u128 } else { u128::from(cv as u64) };
                        let cn = self.c(w as i64);
                        self.wide_c.insert(cn, w);
                        cn
                    } else {
                        if !src_ty.inf().1 || self.dom(a).is_nonneg() { self.wide_zext.insert(a); }
                        a
                    };
                return Ok(Ev::N(wn, dst_ty));
            }
            let ty = scalar_elem(name).map_or(Vt::I64, |x| x.1);
            return Ok(Ev::N(self.mty(a, ty), ty));
        }
        if m == "MAX" || m == "MIN" {
            if matches!(name, "u128" | "i128") {
                let (ty, val) = match (name, m.as_str()) {
                    ("u128", "MIN") => (Vt::U128, 0u128),
                    ("u128", _) => (Vt::U128, u128::MAX),
                    (_, "MIN") => (Vt::I128, i128::MIN as u128),
                    _ => (Vt::I128, i128::MAX as u128),
                };
                let n = self.c(val as i64);
                self.wide_c.insert(n, val);
                return Ok(Ev::N(n, ty));
            }
            let c = scalar_spec_by_name(name).filter(|x| x.vty != Vt::Bool)
                .ok_or_else(|| { self.pos = m_pos; perr("bad const") })?;
            let mn = if c.signed { i64::MIN >> (64 - c.bits) } else { 0 };
            let val = if m == "MIN" { mn } else if c.signed { !mn } else { (u64::MAX >> (64 - c.bits)) as i64 };
            return Ok(Ev::N(self.c(val), c.vty));
        }
        self.pos = m_pos;
        Err(perr("bad path"))
    }
    fn struct_field(&self, var: &str, field: &str, want_mut: bool) -> Res<(String, FieldTy)> {
        let (ty_name, is_mut) = self.struct_params.get(var).cloned().ok_or_else(|| perr("struct param"))?;
        let ft = self.structs.get(&ty_name).and_then(|f| f.get(field)).copied().ok_or_else(|| perr("struct field"))?;
        if want_mut && !is_mut { return Err(CompileError::WriteToReadOnlyBuf(0)); }
        Ok((format!("{var}_{field}"), ft))
    }
    fn ensure_struct_scalar(&mut self, var: &str, field: &str, want_mut: bool) -> Res<(String, u8, Vt)> {
        let (bname, FieldTy::Scalar(et, vt, dom)) = self.struct_field(var, field, want_mut)?
            else { return Err(perr("struct scalar field")); };
        let id = if let Some(&id) = self.struct_scalars.get(&bname) { id } else {
            let un = self.unique_buf_name(&bname);
            let id = self.k.add_typed_buf(un, if want_mut { Ba::MutNoAlias } else { Ba::ReadOnly }, et, 1, dom);
            self.buf_vty.insert(id, vt);
            self.struct_scalars.insert(bname.clone(), id);
            let ld = self.p(Op::Load { mem: 0, buf: id, lane: 0 });
            self.vars.insert(bname.clone(), (ld, vt));
            id
        };
        if want_mut {
            if let Some(b) = self.k.bufs.get_mut(id as usize) { b.access = Ba::MutNoAlias; }
            self.dirty_struct_fields.insert(bname.clone(), id);
        }
        Ok((bname, id, vt))
    }
    fn ensure_struct_buf(&mut self, var: &str, field: &str, want_mut: bool) -> Res<u8> {
        let (bname, ft) = self.struct_field(var, field, want_mut)?;
        if let Some(&id) = self.bufs.get(&bname) {
            if want_mut {
                if !self.k.bufs.get(id as usize).is_some_and(|b| !matches!(b.access, Ba::LookupTable(_))) {
                    return Err(perr("mut lut"));
                }
                if let Some(b) = self.k.bufs.get_mut(id as usize) { b.access = Ba::MutNoAlias; }
            }
            return Ok(id);
        }
        let (et, vt, dom, len, is_sl) = match ft {
            FieldTy::Arr(e, v, d, n) => (e, v, d, n, false),
            FieldTy::Slice(e, v, d) => (e, v, d, LANES, true),
            FieldTy::Scalar(..) => return Err(perr("not buf field")),
        };
        let un = self.unique_buf_name(&bname);
        self.register_buf(un, bname, et, vt, dom, len, want_mut, is_sl)
    }
    fn buf_len_node(&mut self, buf: u8, ba: Ba, bl: usize) -> Nid {
        if self.sbufs.contains_key(&buf) {
            let lid = if let Some(&id) = self.len_bufs.get(&buf) { id } else {
                let bn = self.k.bufs.get(buf as usize).map_or_else(|| format!("b{buf}"), |b| b.name.clone());
                let un = self.unique_buf_name(&format!("{bn}_len"));
                let id = self.k.add_typed_buf(un, Ba::ReadOnly, Et::I64, 1, Domain::range(0, i64::MAX));
                self.buf_vty.insert(id, Vt::Usize);
                self.len_bufs.insert(buf, id);
                id
            };
            self.p(Op::Load { mem: 0, buf: lid, lane: 0 })
        } else { self.c(match ba { Ba::LookupTable(n) => n, _ => bl } as i64) }
    }
    fn in_bounds_cond(&mut self, idx: Nid, ity: Vt, lim: usize) -> Nid {
        if ity.u64_cmp() || (!self.dom(idx).is_empty() && self.dom(idx).is_nonneg()) {
            self.pc(|l| Op::Cmp(Ck::Ult, idx, l), lim as i64)
        } else {
            let (ge, lt) = (self.pc(|z| Op::Cmp(Ck::Ge, idx, z), 0), self.pc(|l| Op::Cmp(Ck::Lt, idx, l), lim as i64));
            self.p(Op::BitAnd(ge, lt))
        }
    }
    fn promote_lut(&mut self, buf: u8, ba: Ba, bl: usize) -> bool {
        if ba == Ba::ReadOnly && !self.loaded.contains(&buf) {
            if let Some(slot) = self.k.bufs.get_mut(buf as usize) { slot.access = Ba::LookupTable(bl); }
            true
        } else { false }
    }
    fn lower_buf_load(&mut self, buf: u8) -> Res<Ev> {
        let (bl, ba) = self.k.bufs.get(buf as usize)
            .map_or((LANES, Ba::ReadOnly), |b| (usize::from(b.lanes), b.access));
        let (ty, lim) = (self.buf_vt(buf), match ba { Ba::LookupTable(n) => n, _ => bl });
        if self.eat_s(".") {
            let m_pos = self.pos;
            let m = self.id()?;
            return match m.as_str() {
                "len" => { self.delim("(", ")", |_| Ok(()))?; Ok(Ev::N(self.buf_len_node(buf, ba, bl), Vt::Usize)) }
                "is_empty" => {
                    self.delim("(", ")", |_| Ok(()))?;
                    let ln = self.buf_len_node(buf, ba, bl);
                    Ok(Ev::N(self.eq0(ln), Vt::Bool))
                }
                "get" => {
                    if self.sbufs.contains_key(&buf) { self.pos = m_pos; return Err(perr("dyn slice get")); }
                    let (idx, ity) = self.delim("(", ")", |s| s.node(1))?;
                    if !matches!(ba, Ba::LookupTable(_)) {
                        if let Some(lv) = self.dom(idx).is_const() {
                            if lv >= 0 && lv < bl as i64 {
                                self.loaded.insert(buf);
                                let mem = if ba == Ba::ReadOnly { 0 } else { self.mem };
                                return Ok(Ev::Opt(self.p(Op::Load { mem, buf, lane: lv as u8 }), self.c(1), ty));
                            }
                            return Ok(Ev::Opt(self.c(0), self.c(0), ty));
                        }
                        if !self.promote_lut(buf, ba, bl) { self.pos = m_pos; return Err(perr("dyn get on mut/loaded buf")); }
                    }
                    let in_b = self.in_bounds_cond(idx, ity, lim);
                    let sidx = self.sel_c(in_b, idx, 0);
                    Ok(Ev::Opt(self.p(Op::LoadLut { buf, idx: sidx }), in_b, ty))
                }
                _ => { self.pos = m_pos; Err(perr("bad buf method")) }
            };
        }
        let brk_pos = self.pos;
        let e = self.is_s(0, "[").then(|| bal_toks(&self.toks, brk_pos, "[", "]")).flatten()
            .ok_or_else(|| perr("need ["))?;
        if !matches!(ba, Ba::LookupTable(_)) {
            if let Some(lv) = self.try_const(brk_pos + 1, e) {
                let lane = chk_lane(lv, bl).map_err(|err| { self.pos = brk_pos; err })?;
                (self.pos, _) = (e + 1, self.loaded.insert(buf));
                self.touch(buf, lane);
                let mem = if ba == Ba::ReadOnly { 0 } else { self.mem };
                return Ok(Ev::N(self.p(Op::Load { mem, buf, lane }), ty));
            }
            if self.sbufs.contains_key(&buf) { return Err(perr("dyn slice idx")); }
            self.promote_lut(buf, ba, bl);
        }
        let idx = self.delim("[", "]", |s| s.node(1))?.0;
        let d = self.dom(idx);
        let proven = !d.is_empty() && d.lo >= 0 && d.hi < lim as i64;
        let sidx = match self.guard_ok.filter(|_| proven) { Some(g) => self.sel_c(g, idx, 0), None => idx };
        Ok(Ev::N(self.p(Op::LoadLut { buf, idx: sidx }), ty))
    }
    fn lower_arr_load(&mut self, name: &str) -> Res<Ev> {
        let (elems, ety) = self.arrs.get(name).cloned().ok_or_else(|| perr("arr"))?;
        let len = elems.len();
        if self.eat_s(".") {
            let m = self.id()?;
            return match m.as_str() {
                "len" => { self.delim("(", ")", |_| Ok(()))?; Ok(Ev::N(self.c(len as i64), Vt::Usize)) }
                "is_empty" => { self.delim("(", ")", |_| Ok(()))?; Ok(Ev::N(self.c(i64::from(len == 0)), Vt::Bool)) }
                "get" => {
                    let (idx, ity) = self.delim("(", ")", |s| s.node(1))?;
                    if let Some(lv) = self.dom(idx).is_const() {
                        return Ok(if lv >= 0 && lv < len as i64 { Ev::Opt(elems[lv as usize], self.c(1), ety) }
                            else { Ev::Opt(self.c(0), self.c(0), ety) });
                    }
                    if len > 16 { return Err(perr("dyn arr > 16")); }
                    let in_b = self.in_bounds_cond(idx, ity, len);
                    let sidx = self.sel_c(in_b, idx, 0);
                    Ok(Ev::Opt(self.arr_mux(&elems, sidx), in_b, ety))
                }
                _ => Err(perr("bad arr method")),
            };
        }
        let e = self.is_s(0, "[").then(|| bal_toks(&self.toks, self.pos, "[", "]")).flatten()
            .ok_or_else(|| perr("need ["))?;
        if let Some(lv) = self.try_const(self.pos + 1, e) {
            if lv < 0 || lv >= len as i64 { return Err(perr("arr oob")); }
            self.pos = e + 1;
            return Ok(Ev::N(elems[lv as usize], ety));
        }
        if len > 16 { return Err(perr("dyn arr > 16")); }
        let idx = self.delim("[", "]", |s| s.node(1))?.0;
        let sidx = self.guard_arr_idx(idx, len);
        Ok(Ev::N(self.arr_mux(&elems, sidx), ety))
    }
    fn prim(&mut self) -> Res<Ev> {
        self.with_d(|s| {
            let neg = s.eat_s("-");
            if let Some(&Tok::Float(bits)) = s.peek() {
                let fb = if neg { (-f32::from_bits(bits)).to_bits() } else { bits };
                return Ok(Ev::N(s.skip(1).p(Op::FConst(fb)), Vt::F32));
            }
            if let Some(&Tok::Wide(w, is_sgn)) = s.peek() {
                let ty = if is_sgn { Vt::I128 } else { Vt::U128 };
                let val = if neg {
                    if !is_sgn { return Err(perr("neg u128")); }
                    if w == (i128::MIN as u128) { w }
                    else if w <= i128::MAX as u128 { (-(w as i128)) as u128 }
                    else { return Err(perr("int ovf")); }
                } else { w };
                let n = s.skip(1).c(val as i64);
                s.wide_c.insert(n, val);
                return Ok(Ev::N(n, ty));
            }
            if let Some(&Tok::Int(v, sty)) = s.peek() {
                if let Some(ty @ (Vt::U128 | Vt::I128)) = sty {
                    if neg && ty == Vt::U128 { return Err(perr("neg u128")); }
                    let w = if neg { (-(v as u64 as i128)) as u128 } else { u128::from(v as u64) };
                    let n = s.skip(1).c(w as i64);
                    s.wide_c.insert(n, w);
                    return Ok(Ev::N(n, ty));
                }
                let v = if neg { v.checked_neg().ok_or_else(|| perr("int ovf"))? } else { v };
                let (ty, n) = (sty.unwrap_or(Vt::I64), s.skip(1).c(v));
                return Ok(Ev::N(if sty.is_some() { s.mty(n, ty) } else { n }, ty));
            }
            if neg {
                let (e, ty) = s.pnode()?;
                if ty.is_128() {
                    if ty == Vt::U128 { return Err(perr("neg u128")); }
                    let &w = s.wide_c.get(&e).ok_or_else(|| perr("wide 128-bit op"))?;
                    let val = (w as i128).wrapping_neg() as u128;
                    let n = s.c(val as i64);
                    s.wide_c.insert(n, val);
                    return Ok(Ev::N(n, ty));
                }
                return Ok(if ty == Vt::F32 { Ev::N(s.p(Op::FNeg(e)), Vt::F32) }
                    else { Ev::N(s.po(Op::Const(0), |z| Op::Sub(z, e), Some(ty)), ty) });
            }
            if s.eat_s("!") {
                let (e, ty) = s.pnode()?;
                if ty.is_128() {
                    let &w = s.wide_c.get(&e).ok_or_else(|| perr("wide 128-bit op"))?;
                    let n = s.c((!w) as i64);
                    s.wide_c.insert(n, !w);
                    return Ok(Ev::N(n, ty));
                }
                let n = if ty == Vt::Bool { s.eq0(e) }
                    else { s.po(Op::Const(-1), |m| Op::BitXor(e, m), Some(ty)) };
                return Ok(Ev::N(n, ty));
            }
            if s.is_s(0, "(") { return s.delim("(", ")", |s| s.prec(1)); }
            if s.eat_i("if") { return s.if_vals().and_then(|v| one_val(v, "if")); }
            if s.is_s(0, "{") {
                return s.delim("{", "}", |s| {
                    let chk = s.rk("assert")?.parse_assert()?.1;
                    s.rs(";")?.node(1).map(|_| Ev::N(chk, Vt::I64))
                });
            }
            let id_pos = s.pos;
            let name = s.id()?;
            if name == "true" || name == "false" { return Ok(Ev::N(s.c(i64::from(name == "true")), Vt::Bool)); }
            if (name == "Ok" || name == "Some") && s.is_s(0, "(") {
                let (v, ty) = s.delim("(", ")", |s| s.node(1))?;
                return Ok(Ev::Opt(v, s.c(1), ty));
            }
            if name == "Err" && s.is_s(0, "(") { s.bal("(", ")")?; return Ok(Ev::Opt(s.c(0), s.c(0), Vt::I64)); }
            if name == "None" { return Ok(Ev::Opt(s.c(0), s.c(0), Vt::I64)); }
            if s.eat_s("::") { return s.lower_path_prim(&name); }
            if s.eat_s("(") {
                let h = s.helpers.get(&name).cloned().ok_or_else(|| { s.pos = id_pos; perr("unknown helper") })?;
                return s.finish_helper(h).map_err(|err| { s.pos = id_pos; err });
            }
            if let Some((ty_name, _)) = s.struct_params.get(&name).cloned() {
                if s.eat_s(".") {
                    let f_pos = s.pos;
                    let fname = s.id()?;
                    return match s.structs.get(&ty_name).and_then(|f| f.get(&fname)) {
                        Some(FieldTy::Scalar(..)) => {
                            let (bname, _, vt) = s.ensure_struct_scalar(&name, &fname, false)?;
                            Ok(Ev::N(s.vars[&bname].0, vt))
                        }
                        Some(FieldTy::Arr(..) | FieldTy::Slice(..)) => {
                            let buf = s.ensure_struct_buf(&name, &fname, false)?;
                            s.lower_buf_load(buf)
                        }
                        None => { s.pos = f_pos; Err(perr("unknown struct field")) }
                    };
                }
            }
            if s.arrs.contains_key(&name) { return s.lower_arr_load(&name); }
            if let Some(&buf) = s.bufs.get(&name) { return s.lower_buf_load(buf); }
            if let Some(&(n, t)) = s.vars.get(&name) { Ok(Ev::N(n, t)) }
            else if let Some(&c) = s.consts.get(&name) { Ok(Ev::N(s.c(c), Vt::I64)) }
            else { s.pos = id_pos; Err(perr(name)) }
        })
    }
    fn fn_hdr(&mut self, domains: &mut DMap) -> Res<String> {
        while let Some(tok) = self.peek().cloned() {
            if let Tok::Doc(s) = tok { parse_domain_list(&lex_rust(&self.adv(1, s), true)?, domains)?; }
            else if matches!(sym(Some(&tok)), Some("#!" | "#")) {
                let st = self.skip(1).bal("[", "]")?;
                let a = &self.toks[st..self.pos - 1];
                if id_s(a.first()) == Some("zero_domain") && a.len() > 2 { parse_domain_list(&a[1..], domains)?; }
            } else { break; }
        }
        self.skip_pub()?;
        while self.eat_i("const") || self.eat_i("unsafe") {}
        let name = self.rk("fn")?.id()?;
        if self.eat_s("<") {
            while !self.eat_s(">") { if !self.eat_lifetime() { return Err(perr("generic fn")); } self.eat_s(","); }
        }
        self.rs("(").map(|_| name)
    }
}
fn parse_fn_params(low: &mut Lowerer, domains: &DMap, allow_sc: bool) -> Res<Vec<(String, Et, Vt, Domain)>> {
    let mut sparams = Vec::new();
    let tight = |n: &str, b: Domain| domains.get(n).copied().map_or(b, |d| d.try_meet(b).unwrap_or(b));
    low.list(|low| {
        let is_self = low.is_s(0, "&") || low.pid() == Some("self")
            || (low.pid() == Some("mut") && low.pid_at(1) == Some("self"));
        if is_self {
            let is_mut = if low.eat_s("&") { low.eat_lifetime(); low.eat_i("mut") } else { low.eat_i("mut") };
            low.rk("self")?;
            let ty = low.impl_ty.clone().filter(|t| low.structs.contains_key(t)).ok_or_else(|| perr("unknown self"))?;
            low.struct_params.insert("self".into(), (ty, is_mut));
            return Ok(());
        }
        let (bind_mut, name_pos, pn) = (low.eat_i("mut"), low.pos, low.id()?);
        if low.rs(":")?.eat_s("&") {
            low.eat_lifetime();
            let is_mut = low.eat_i("mut");
            if low.is_s(0, "[") {
                let (et, vty, nat, len, is_sl) = match parse_bracket_field(low, true) {
                    Some(FieldTy::Arr(e, v, d, n)) => (e, v, d, n, false),
                    Some(FieldTy::Slice(e, v, d)) => (e, v, d, LANES, true),
                    _ => return Err(perr("bad slice")),
                };
                low.register_buf(pn.clone(), pn.clone(), et, vty, tight(&pn, nat), len, is_mut, is_sl)?;
            } else {
                let t_pos = low.pos;
                let tn = low.id()?;
                if tn == "str" || !low.structs.contains_key(&tn) {
                    low.pos = t_pos;
                    return Err(perr("bad ref param"));
                }
                low.struct_params.insert(pn, (tn, is_mut));
            }
        } else if low.pid().is_some_and(|tn| low.structs.contains_key(tn)) {
            let tn = low.id()?;
            low.struct_params.insert(pn, (tn, bind_mut));
        } else {
            low.param_pos.insert(pn.clone(), name_pos);
            let (e, vty, nat) = low.sty()?;
            sparams.push((pn.clone(), e, vty, tight(&pn, nat)));
        }
        Ok(())
    })?;
    if !allow_sc && low.bufs.is_empty() && low.struct_params.is_empty() { return Err(perr("need buffer param")); }
    Ok(sparams)
}
fn alloc_ret_bufs(
    low: &mut Lowerer, tys: &[(Et, Vt, Domain)], checked: bool, lanes: u8, pfx: &str,
) -> (Vec<u8>, Option<u8>) {
    let out_b = tys.iter().enumerate().map(|(i, &(e, _, d))| {
        let bn = if tys.len() == 1 { pfx.into() } else { format!("{pfx}{i}") };
        low.k.add_typed_buf(low.unique_buf_name(&bn), Ba::MutNoAlias, e, lanes, d)
    }).collect();
    let ok_b = checked.then(|| {
        let un = low.unique_buf_name("out_ok");
        low.k.add_typed_buf(un, Ba::MutNoAlias, Et::U8, lanes, Domain::range(0, 1))
    });
    (out_b, ok_b)
}
fn lower_ret_lane(low: &mut Lowerer, out_b: &[u8], ok_b: Option<u8>, checked: bool, lane: u8) -> Res<()> {
    let (vals, ok) = if checked { let (v, o) = low.eblk_checked(out_b.len())?; (v, Some(o)) }
        else { (low.eblk()?, None) };
    if vals.len() != out_b.len() { return Err(perr("ret arity")); }
    for (&ob, (v, _)) in out_b.iter().zip(vals) { low.store(ob, lane, v); }
    if let (Some(ob), Some(ov)) = (ok_b, ok) { low.store(ob, lane, ov); }
    Ok(())
}
fn lift_scalar_kernel(
    low: &mut Lowerer, sparams: Vec<(String, Et, Vt, Domain)>, ret_kind: RetKind, allow_sc: bool,
) -> Res<()> {
    let (rt, checked) = match ret_kind {
        RetKind::Value(v) => (v, false),
        RetKind::Checked(v) => (v, true),
        RetKind::Unit => return Err(perr("bad scalar lift")),
    };
    let max_tot = if checked { 6 } else { 5 };
    if !allow_sc || !(1..=4).contains(&sparams.len()) || (!checked && rt.is_empty()) || rt.len() > 4
        || sparams.len() + rt.len() + usize::from(checked) > max_tot
    { return Err(perr("bad scalar lift")); }
    let has_f32 = sparams.iter().any(|(_, e, _, _)| e.is_float()) || rt.iter().any(|(e, _, _)| e.is_float());
    let lift_lanes = if has_f32 { crate::ir::AVX512_F32_LANES as u8 } else { LANES as u8 };
    let in_b: Vec<_> = sparams.into_iter()
        .map(|(p, e, v, d)| (p.clone(), low.k.add_typed_buf(p, Ba::ReadOnly, e, lift_lanes, d), v)).collect();
    let (out_b, ok_b) = alloc_ret_bufs(low, &rt, checked, lift_lanes, "out");
    let bpos = low.pos;
    low.in_checked = checked;
    for lane in 0..lift_lanes {
        low.vars.clear();
        low.arrs.clear();
        low.pos = bpos;
        for (p, bid, vty) in &in_b {
            let ld = low.p(Op::Load { mem: 0, buf: *bid, lane });
            low.vars.insert(p.clone(), (ld, *vty));
        }
        lower_ret_lane(low, &out_b, ok_b, checked, lane)?;
    }
    Ok(())
}
fn parse_lowerer(low: &mut Lowerer, ov: &DMap, allow_sc: bool) -> Res<()> {
    let mut domains = DMap::new();
    low.k.name = low.fn_hdr(&mut domains)?;
    domains.extend(ov.iter().map(|(k, &v)| (k.clone(), v)));
    let (sparams, ret_kind) = (parse_fn_params(low, &domains, allow_sc)?, low.parse_ret_kind()?);
    low.mem = low.p(Op::MemInit);
    if !low.bufs.is_empty() || !low.struct_params.is_empty() {
        for (pn, e, vty, d) in sparams {
            let id = low.k.add_typed_buf(low.unique_buf_name(&pn), Ba::ReadOnly, e, 1, d);
            low.buf_vty.insert(id, vty);
            let ld = low.p(Op::Load { mem: 0, buf: id, lane: 0 });
            low.vars.insert(pn, (ld, vty));
        }
        let checked = matches!(ret_kind, RetKind::Checked(_));
        match ret_kind {
            RetKind::Unit => low.blk()?,
            RetKind::Value(tys) | RetKind::Checked(tys) => {
                let (out_b, ok_b) = alloc_ret_bufs(low, &tys, checked, 1, "out_val");
                low.in_checked = checked;
                lower_ret_lane(low, &out_b, ok_b, checked, 0)?;
            }
        }
        for (bname, id) in take(&mut low.dirty_struct_fields) {
            if let Some(&(val, _)) = low.vars.get(&bname) { low.store(id, 0, val); }
        }
    } else { lift_scalar_kernel(low, sparams, ret_kind, allow_sc)?; }
    for (id, ml) in take(&mut low.sbufs) {
        if let Some(b) = low.k.bufs.get_mut(id as usize) { b.lanes = ml.map_or(1, |m| m + 1); }
    }
    for ((buf, lane), val) in take(&mut low.outs) { low.k.add_output(buf, lane, val); }
    low.k.validate()
}
fn parse_kernel_with_pos(
    toks: Vec<Tok>, ov: &DMap, helpers: &HMap, consts: &CMap,
    structs: &SMap, impl_ty: Option<&str>, allow_sc: bool,
) -> Result<Kernel, (usize, CompileError)> {
    let mut low = Lowerer::new(toks, helpers.clone(), consts.clone());
    low.structs = structs.clone();
    low.impl_ty = impl_ty.map(str::to_owned);
    parse_lowerer(&mut low, ov, allow_sc).map(|()| low.k).map_err(|err| (low.pos, err))
}
fn parse_kernel_internal(
    toks: Vec<Tok>, ov: &DMap, helpers: &HMap, consts: &CMap,
    structs: &SMap, impl_ty: Option<&str>, allow_sc: bool,
) -> Res<Kernel> {
    parse_kernel_with_pos(toks, ov, helpers, consts, structs, impl_ty, allow_sc).map_err(|(_, e)| e)
}
pub(crate) fn bal_toks(toks: &[Tok], open_pos: usize, o: &str, c: &str) -> Option<usize> {
    let mut d = 1usize;
    for (i, t) in toks.iter().enumerate().skip(open_pos + 1) {
        d = (d + usize::from(sym(Some(t)) == Some(o))).saturating_sub(usize::from(sym(Some(t)) == Some(c)));
        if d == 0 { return Some(i); }
    }
    None
}
fn try_const_item(toks: &[Tok], consts: &CMap) -> Option<(String, i64)> {
    let mut low = Lowerer::new(toks.to_vec(), HMap::new(), consts.clone());
    let name = low.skip_pub().ok()?.rk("const").ok()?.id().ok()?;
    let ty = low.rs(":").ok()?.sty().ok()?.1;
    let id = low.rs("=").ok()?.node(1).ok()?.0;
    low.rs(";").ok()?;
    let m = low.mty(id, ty);
    low.dom(m).is_const().map(|v| (name, v))
}
fn parse_bracket_field(low: &mut Lowerer, allow_slice: bool) -> Option<FieldTy> {
    low.delim("[", "]", |s| {
        let (et, vt, d) = slice_elem_from_name(&s.id()?).ok_or_else(|| perr("elem"))?;
        if !s.eat_s(";") {
            return if allow_slice { Ok(FieldTy::Slice(et, vt, d)) } else { Err(perr("len")) };
        }
        let n = s.bound()?;
        if n > 0 { Ok(FieldTy::Arr(et, vt, d, n as usize)) } else { Err(perr("len")) }
    }).ok()
}
fn parse_struct_fields(toks: &[Tok], consts: &CMap) -> BTreeMap<String, FieldTy> {
    let (mut out, mut low) = (BTreeMap::new(), Lowerer::new(toks.to_vec(), HMap::new(), consts.clone()));
    while low.pos < low.toks.len() {
        while let Some(t) = low.peek() {
            if matches!(t, Tok::Doc(_)) { low.pos += 1; }
            else if matches!(sym(Some(t)), Some("#" | "#!")) && low.is_s(1, "[") {
                if low.skip(1).bal("[", "]").is_err() { return out; }
            } else { break; }
        }
        let _ = low.skip_pub();
        let Ok(fname) = low.id() else { break; };
        if !low.eat_s(":") { break; }
        let save = low.pos;
        let parsed = if low.eat_s("&") {
            low.eat_lifetime();
            low.eat_i("mut");
            low.is_s(0, "[").then(|| parse_bracket_field(&mut low, true)).flatten()
        } else if low.is_s(0, "[") {
            parse_bracket_field(&mut low, false)
        } else {
            low.id().ok().and_then(|tn| scalar_elem(&tn)).map(|(e, v, d)| FieldTy::Scalar(e, v, d))
        };
        if let Some(ft) = parsed.filter(|_| low.pos >= low.toks.len() || low.is_s(0, ",")) {
            out.insert(fname, ft);
        } else {
            low.pos = save;
            let mut d = 0usize;
            while low.pos < low.toks.len() && (d > 0 || sym(low.peek()) != Some(",")) {
                d = step_depth(d, sym(low.peek()), true);
                low.pos += 1;
            }
        }
        low.eat_s(",");
    }
    out
}
enum ItemKind {
    Other,
    Const,
    Fn(String, usize),
    Struct(String),
    Impl(String, bool),
    Container(bool),
}
struct ExtractedItem {
    name: String,
    fn_line: usize,
    toks: Vec<Tok>,
    lines: Vec<usize>,
    impl_ty: Option<String>,
    in_poly_ctx: bool,
}
#[derive(Clone)]
pub(crate) struct MonoItemCtx {
    pub(crate) plan: crate::mir_mono::MonoFnPlan,
    pub(crate) toks: Vec<Tok>,
    pub(crate) lines: Vec<usize>,
    pub(crate) consts: std::rc::Rc<CMap>,
}
#[derive(Clone, Copy)]
pub(crate) struct TokLines<'a> { pub(crate) toks: &'a [Tok], pub(crate) lines: &'a [usize] }
fn scan_item_header(toks: &[Tok], tl: TokLines<'_>, start: usize) -> ItemKind {
    let lines = tl.lines;
    let (mut s, mut is_c, mut fn_l) = (start, false, lines.get(start).copied().unwrap_or(1));
    while let Some(Tok::Id(w)) = toks.get(s) {
        s += 1;
        if w == "pub" && sym(toks.get(s)) == Some("(") {
            s = bal_toks(toks, s, "(", ")").map_or(s, |e| e + 1);
        } else if w == "extern" {
            if matches!(toks.get(s), Some(Tok::Other)) { s += 1; }
        } else if w == "const" {
            is_c = true;
        } else if !matches!(w.as_str(), "pub" | "unsafe" | "async" | "default") {
            return match w.as_str() {
                "fn" => {
                    fn_l = lines.get(s - 1).copied().unwrap_or(fn_l);
                    id_s(toks.get(s)).map_or(ItemKind::Other, |n| ItemKind::Fn(n.to_owned(), fn_l))
                }
                "struct" if !is_c => {
                    id_s(toks.get(s)).map_or(ItemKind::Other, |n| ItemKind::Struct(n.to_owned()))
                }
                "trait" if !is_c => ItemKind::Container(true),
                "mod" if !is_c => ItemKind::Container(false),
                "impl" if !is_c => {
                    let mut p = s;
                    let mut poly_gen = false;
                    if sym(toks.get(p)) == Some("<") {
                        let mut d = 1usize;
                        p += 1;
                        while p < toks.len() && d > 0 {
                            if sym(toks.get(p)) == Some("'") && id_s(toks.get(p + 1)).is_some() {
                                p += 2;
                                continue;
                            }
                            if id_s(toks.get(p)).is_some() { poly_gen = true; }
                            d = step_depth(d, sym(toks.get(p)), true);
                            p += 1;
                        }
                    }
                    let ty = id_s(toks.get(p)).map(str::to_owned);
                    let (mut q, mut d, mut for_pos) = (p, 0usize, None);
                    while q < toks.len() {
                        let sy = sym(toks.get(q));
                        if d == 0 && sy == Some("{") { break; }
                        if d == 0 && id_s(toks.get(q)) == Some("for") { for_pos = Some(q + 1); break; }
                        if d == 0 && sy == Some("<") { poly_gen = true; }
                        d = step_depth(d, sy, true);
                        q += 1;
                    }
                    if let Some(fp) = for_pos {
                        let mut r = fp;
                        while r < toks.len() && sym(toks.get(r)) != Some("{") {
                            if sym(toks.get(r)) == Some("'") && id_s(toks.get(r + 1)).is_some() {
                                r += 2;
                                continue;
                            }
                            if let Some(tn) = id_s(toks.get(r)).filter(|&x| x != "mut" && x != "dyn" && x != "where") {
                                return ItemKind::Impl(tn.to_owned(), true);
                            }
                            r += 1;
                        }
                        ItemKind::Impl("TraitTarget".into(), true)
                    } else {
                        ty.map_or(ItemKind::Other, |t| ItemKind::Impl(t, poly_gen))
                    }
                }
                _ => if is_c { ItemKind::Const } else { ItemKind::Other },
            };
        }
    }
    if is_c { ItemKind::Const } else { ItemKind::Other }
}
fn extract_items_into(
    tl: TokLines<'_>, impl_ty: Option<&str>, in_poly_ctx: bool,
    out: &mut Vec<ExtractedItem>, consts: &mut CMap, structs: &mut SMap,
) {
    let (toks, lines) = (tl.toks, tl.lines);
    let (mut pfx, mut pfx_l, mut skip, mut i) = (Vec::new(), Vec::new(), false, 0usize);
    while i < toks.len() {
        if matches!(toks[i], Tok::Doc(_)) {
            pfx.push(toks[i].clone());
            pfx_l.push(lines.get(i).copied().unwrap_or(1));
            i += 1;
        } else if matches!(sym(toks.get(i)), Some("#" | "#!")) && sym(toks.get(i + 1)) == Some("[") {
            let Some(e) = bal_toks(toks, i + 1, "[", "]") else { break; };
            let a = &toks[i + 2..e];
            let is_cfg_test = a.windows(4).any(|w| matches!(
                w, [Tok::Id(c), Tok::Sy(l), Tok::Id(t), Tok::Sy(r)]
                if c == "cfg" && l == "(" && t == "test" && r == ")"
            ));
            if is_cfg_test { skip = true; }
            else if id_s(a.first()) == Some("zero_domain") {
                pfx.extend_from_slice(&toks[i..=e]);
                pfx_l.extend_from_slice(lines.get(i..=e).unwrap_or(&[]));
            }
            i = e + 1;
        } else {
            let (st, kind, mut j) = (i, scan_item_header(toks, tl, i), i);
            let end = loop {
                match sym(toks.get(j)) {
                    Some(o @ ("(" | "[")) => {
                        let c = if o == "(" { ")" } else { "]" };
                        let Some(e) = bal_toks(toks, j, o, c) else { break toks.len(); };
                        j = e + 1;
                    }
                    Some(";") => {
                        if matches!(kind, ItemKind::Const) && !skip {
                            if let Some((cn, cv)) = try_const_item(&toks[st..=j], consts) {
                                let k = impl_ty.map_or(cn.clone(), |t| format!("{t}::{cn}"));
                                consts.insert(k, cv);
                            }
                        }
                        break j + 1;
                    }
                    Some("{") => break bal_toks(toks, j, "{", "}").map_or(toks.len(), |e| {
                        if !skip {
                            match &kind {
                                ItemKind::Fn(name, fn_l) => out.push(ExtractedItem {
                                    name: name.clone(), fn_line: *fn_l,
                                    toks: [pfx.as_slice(), &toks[st..=e]].concat(),
                                    lines: if lines.is_empty() { Vec::new() } else {
                                        [pfx_l.as_slice(), lines.get(st..=e).unwrap_or(&[])].concat()
                                    },
                                    impl_ty: impl_ty.map(str::to_owned),
                                    in_poly_ctx,
                                }),
                                ItemKind::Struct(sn) if impl_ty.is_none() => {
                                    let fs = parse_struct_fields(&toks[j + 1..e], consts);
                                    if !fs.is_empty() { structs.insert(sn.clone(), fs); }
                                }
                                ItemKind::Impl(ty, poly) => {
                                    let sub_l = lines.get(j + 1..e).unwrap_or(&[]);
                                    let sub = TokLines { toks: &toks[j + 1..e], lines: sub_l };
                                    extract_items_into(sub, Some(ty), in_poly_ctx || *poly, out, consts, structs);
                                }
                                ItemKind::Container(poly) => {
                                    let sub_l = lines.get(j + 1..e).unwrap_or(&[]);
                                    let sub = TokLines { toks: &toks[j + 1..e], lines: sub_l };
                                    extract_items_into(sub, impl_ty, in_poly_ctx || *poly, out, consts, structs);
                                }
                                _ => {}
                            }
                        }
                        e + 1
                    }),
                    _ if j < toks.len() => j += 1,
                    _ => break toks.len(),
                }
            };
            pfx.clear(); pfx_l.clear(); skip = false; i = end.max(i + 1);
        }
    }
}
fn extract_items_with_lines(tl: TokLines<'_>) -> (Vec<ExtractedItem>, CMap, SMap) {
    let (mut out, mut consts, mut structs) = (Vec::new(), CMap::new(), SMap::new());
    extract_items_into(tl, None, false, &mut out, &mut consts, &mut structs);
    (out, consts, structs)
}
fn is_numeric_slice_candidate(toks: &[Tok]) -> bool {
    let Some(fp) = toks.iter().position(|t| id_s(Some(t)) == Some("fn")) else { return false; };
    let Some(lp) = toks.iter().enumerate().skip(fp + 1).find_map(|(i, t)| (sym(Some(t)) == Some("(")).then_some(i))
        else { return false; };
    let Some(rp) = bal_toks(toks, lp, "(", ")") else { return false; };
    let p = &toks[lp + 1..rp];
    !p.is_empty() && p.iter().any(|t| match t {
        Tok::Sy(s) => s == "[",
        Tok::Id(id) => scalar_spec_by_name(id).is_some_and(|s| s.vty != Vt::Bool) || id == "f64",
        _ => false,
    })
}
pub(crate) enum ParsedSourceFn {
    Kernel { fn_line: usize, kernel: Kernel },
    Blocked {
        fn_name: String, fn_line: usize, err_line: usize, token: String,
        err: CompileError, mono: Option<MonoItemCtx>,
    },
    NonCandidate { fn_line: usize, mono: Option<MonoItemCtx> },
}
pub(crate) fn parse_file_with_diagnostics(src: &str, ovs: &DOvr) -> Res<Vec<ParsedSourceFn>> {
    let (toks, lines) = lex_rust_with_lines(src, false)?;
    let (items, consts, structs) = extract_items_with_lines(TokLines { toks: &toks, lines: &lines });
    let known_structs: BTreeSet<String> = structs.keys().cloned().collect();
    let rc_consts = std::rc::Rc::new(consts);
    let (h, g, mut out) = (
        build_helpers(&items, &rc_consts, None),
        ovs.get("*").cloned().unwrap_or_default(),
        Vec::with_capacity(items.len()),
    );
    for item in items {
        let mut ov = g.clone();
        ov.extend(ovs.get(&item.name).into_iter().flat_map(|sp| sp.iter().map(|(k, &v)| (k.clone(), v))));
        let cand = is_numeric_slice_candidate(&item.toks);
        let it_ty = item.impl_ty.as_deref();
        let mut cur_res = if !cand && structs.is_empty() {
            Err((0, perr("non-candidate")))
        } else {
            parse_kernel_with_pos(item.toks.clone(), &ov, &h, &rc_consts, &structs, it_ty, true)
        };
        let plan = if !matches!(cur_res, Ok(_) | Err((_, CompileError::RegisterSpill { .. }))) {
            crate::mir_mono::analyze_mono_tokens(&item.toks, &known_structs, it_ty, item.in_poly_ctx)
        } else {
            None
        };
        let mut spec_diag: Option<(Vec<Tok>, Vec<usize>)> = None;
        if cand {
            if let Some(ref mp) = plan {
                let mut local_c = (*rc_consts).clone();
                if let Some((spec_toks, spec_lines)) =
                    crate::mir_mono::specialize_tokens_for_fe(&item.toks, &item.lines, mp, &mut local_c)
                {
                    match parse_kernel_with_pos(spec_toks.clone(), &ov, &h, &local_c, &structs, it_ty, true) {
                        Ok(k) => cur_res = Ok(k),
                        Err((sp, se)) if !matches!(se, CompileError::ParseError(_)) => {
                            cur_res = Err((sp, se));
                            spec_diag = Some((spec_toks, spec_lines));
                        }
                        Err(_) => {}
                    }
                }
            }
        }
        match cur_res {
            Ok(kernel) => out.push(ParsedSourceFn::Kernel { fn_line: item.fn_line, kernel }),
            Err((pos, err)) => {
                let attach_mono = !matches!(err, CompileError::RegisterSpill { .. });
                if cand {
                    let (dtoks, dlines) = match &spec_diag {
                        Some((st, sl)) => (st.as_slice(), sl.as_slice()),
                        None => (item.toks.as_slice(), item.lines.as_slice()),
                    };
                    let last = dtoks.len().saturating_sub(1);
                    let back = pos >= dtoks.len() || matches!(sym(dtoks.get(pos)), Some(";" | "}"));
                    let idx = if back { pos.saturating_sub(1).min(last) } else { pos.min(last) };
                    let err_line = dlines.get(idx).copied().unwrap_or(item.fn_line).max(1);
                    let token = match dtoks.get(idx) {
                        Some(Tok::Id(s) | Tok::Sy(s)) => s.clone(),
                        Some(Tok::Int(v, _)) => v.to_string(),
                        Some(Tok::Wide(w, _)) => w.to_string(),
                        Some(Tok::Float(b)) => format!("{}", f32::from_bits(*b)),
                        Some(Tok::Doc(s)) => format!("/// @domain {s}"),
                        Some(Tok::Other) => String::from("<literal>"),
                        None => String::from("<eof>"),
                    };
                    let mono = attach_mono
                        .then(|| plan.map(|p| MonoItemCtx {
                            plan: p, toks: item.toks, lines: item.lines, consts: rc_consts.clone(),
                        }))
                        .flatten();
                    out.push(ParsedSourceFn::Blocked {
                        fn_name: item.name, fn_line: item.fn_line, err_line, token, err, mono,
                    });
                } else {
                    let mono = attach_mono
                        .then(|| plan.map(|p| MonoItemCtx {
                            plan: p, toks: item.toks, lines: item.lines, consts: rc_consts.clone(),
                        }))
                        .flatten();
                    out.push(ParsedSourceFn::NonCandidate { fn_line: item.fn_line, mono });
                }
            }
        }
    }
    Ok(out)
}
fn try_helper(toks: &[Tok], consts: &CMap, impl_ty: Option<String>) -> Option<(String, HelperFn)> {
    let mut low = Lowerer::new(toks.to_vec(), HMap::new(), consts.clone());
    let name = low.fn_hdr(&mut DMap::new()).ok()?;
    let params = low.list(|s| Ok((s.opt_i("mut").id()?, s.rs(":")?.sty()?.1))).ok()?;
    if params.len() > 12 { return None; }
    let (ret_checked, ret_arity) = match low.parse_ret_kind().ok()? {
        RetKind::Value(v) if (1..=4).contains(&v.len()) => (false, v.len()),
        RetKind::Checked(v) if v.len() <= 4 => (true, v.len()),
        _ => return None,
    };
    if !low.is_s(0, "{") { return None; }
    Some((name, HelperFn { params, ret_checked, ret_arity, body: low.toks[low.pos..].to_vec(), impl_ty }))
}
fn build_helpers(items: &[ExtractedItem], c: &CMap, ex: Option<&str>) -> HMap {
    let mut out = HMap::new();
    for it in items {
        let qn = it.impl_ty.as_ref().map(|t| format!("{t}::{}", it.name));
        if ex.is_some_and(|e| e == it.name || qn.as_deref() == Some(e)) { continue; }
        if let Some((n, hf)) = try_helper(&it.toks, c, it.impl_ty.clone()) {
            if let Some(q) = qn { out.insert(q, hf.clone()); }
            if it.impl_ty.is_none() || !out.contains_key(&n) { out.insert(n, hf); }
        }
    }
    out
}
fn parse_src(src: &str, ov: &DMap, entry: Option<&str>, lift: bool) -> Res<Kernel> {
    let toks = lex_rust(src, true)?;
    let (items, consts, structs) = extract_items_with_lines(TokLines { toks: &toks, lines: &[] });
    let mut h = if entry.is_some() || items.len() > 1 { build_helpers(&items, &consts, entry) } else { HMap::new() };
    let run = |it: &ExtractedItem, hm: &HMap, sc: bool| {
        parse_kernel_internal(it.toks.clone(), ov, hm, &consts, &structs, it.impl_ty.as_deref(), sc)
    };
    if let Some(e) = entry {
        let it = items.iter().find(|it| {
            it.name == e || it.impl_ty.as_ref().is_some_and(|t| format!("{t}::{}", it.name) == e)
        }).ok_or_else(|| perr(format!("entry '{e}' not found")))?;
        return run(it, &h, true);
    }
    if !h.is_empty() {
        let picked = items.iter().find(|it| {
            !h.contains_key(&it.name)
                && it.impl_ty.as_ref().map_or(true, |t| !h.contains_key(&format!("{t}::{}", it.name)))
        });
        if let Some(it) = picked { return run(it, &h, true); }
        if let Some(it) = items.last() {
            h.remove(&it.name);
            if let Some(t) = &it.impl_ty { h.remove(&format!("{t}::{}", it.name)); }
            return run(it, &h, true);
        }
    }
    if let Some(it) = items.first() { return run(it, &h, lift); }
    parse_kernel_internal(toks, ov, &HMap::new(), &consts, &structs, None, lift)
}
pub fn parse_rust_kernel(src: &str) -> Res<Kernel> { parse_src(src, &DMap::new(), None, true) }
pub fn parse_rust_pipeline(src: &str, entry: &str) -> Res<Kernel> { parse_src(src, &DMap::new(), Some(entry), true) }
pub fn parse_rust_kernel_with_domains(src: &str, ov: &DMap) -> Res<Kernel> { parse_src(src, ov, None, true) }
pub fn compile_rust_source(s: &str, b: RegBudget) -> Res<CompiledKernel> { compile_kernel(&parse_rust_kernel(s)?, b) }
fn parse_file_cnt(src: &str, ovs: &DOvr) -> (usize, Vec<Kernel>) {
    let Ok(fns) = parse_file_with_diagnostics(src, ovs) else { return (0, Vec::new()); };
    let seen = fns.len();
    let ks = fns.into_iter().filter_map(|f| match f {
        ParsedSourceFn::Kernel { kernel, .. } => Some(kernel),
        _ => None,
    }).collect();
    (seen, ks)
}
pub fn parse_rust_file_kernels(src: &str, ov: &DOvr) -> Vec<Kernel> { parse_file_cnt(src, ov).1 }
pub(crate) fn collect_rs(path: &Path, out: &mut Vec<PathBuf>) -> Res<()> {
    if path.is_file() {
        if path.extension() == Some("rs".as_ref()) { out.push(path.to_path_buf()); }
        return Ok(());
    }
    let mut es: Vec<_> = fs::read_dir(path).map_err(|e| perr(format!("rd: {e}")))?
        .map(|r| r.map(|e| e.path()).map_err(|e| perr(format!("dir: {e}"))))
        .collect::<Res<_>>()?;
    es.sort();
    for p in es {
        if p.is_dir() && p.file_name().and_then(|n| n.to_str())
            .is_some_and(|n| matches!(n, "target" | "tests" | "benches" | "examples" | ".git")) { continue; }
        if p.is_dir() || p.is_file() { collect_rs(&p, out)?; }
    }
    Ok(())
}
pub fn extract_crate_kernels(path: &Path, ov: &DOvr) -> Res<(usize, usize, Vec<ExtractedKernel>)> {
    let (mut files, mut scanned, mut seen_tot, mut extracted) = (Vec::new(), 0usize, 0usize, Vec::new());
    collect_rs(path, &mut files)?;
    for file in files {
        let Some(src) = fs::metadata(&file).ok().filter(|m| m.len() <= 2 * 1024 * 1024)
            .and_then(|_| fs::read_to_string(&file).ok()) else { continue; };
        let (sn, ks) = parse_file_cnt(&src, ov);
        let lb = file.strip_prefix(path).unwrap_or(&file).display().to_string();
        scanned += 1;
        seen_tot += sn;
        extracted.extend(ks.into_iter().map(|k| ExtractedKernel { file: lb.clone(), name: k.name.clone(), kernel: k }));
    }
    Ok((scanned, seen_tot, extracted))
}
pub fn kernel_reg_budget(kernel: &Kernel, base: RegBudget) -> RegBudget {
    if kernel.bufs.iter().all(|b| matches!(b.elem_ty, Et::I64 | Et::U64) && usize::from(b.lanes) == LANES) { base }
    else { RegBudget { max_gprs: base.max_gprs, max_vecs: base.max_vecs.max(32) } }
}
pub fn extract_and_compile_crate(path: &Path, isa: TargetIsa, budget: RegBudget, ov: &DOvr) -> Res<CrateCompileReport> {
    let (files_scanned, functions_seen, extracted) = extract_crate_kernels(path, ov)?;
    let kernels_extracted = extracted.len();
    let compiled: Vec<_> = extracted.into_iter().filter_map(|ek| {
        let (original_cost, kb) = (ek.kernel.cost(), kernel_reg_budget(&ek.kernel, budget));
        let optimized_cost = crate::egraph::optimize_kernel(&ek.kernel).ok()?.cost();
        let o = compile_kernel_direct(&ek.kernel, kb, isa).ok()?;
        let e = compile_standalone_elf_exec(&ek.kernel, kb, isa, &[]).ok()?;
        verify_elf64_object(&o.elf_bytes).ok().and(verify_elf64_executable(&e.elf_bytes).ok())?;
        let max_lanes = ek.kernel.bufs.iter().map(|b| b.lanes).max().unwrap_or(0);
        Some(CompiledCrateKernel {
            file: ek.file, name: ek.name, original_cost, optimized_cost, vector_mode: o.vector_mode,
            max_lanes, direct_insns: o.direct_insns, direct_share_pct: o.direct_share_pct,
            exec_share_pct: e.direct_share_pct, zero_spills: o.zero_spills && e.zero_spills,
            obj_bytes: o.elf_bytes.len(), exec_bytes: e.elf_bytes.len(),
        })
    }).collect();
    Ok(CrateCompileReport {
        root: path.display().to_string(), files_scanned, functions_seen, kernels_extracted,
        skipped: kernels_extracted - compiled.len(), compiled,
    })
}
