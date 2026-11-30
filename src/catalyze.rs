use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;
use std::{fs, io};
use crate::codegen::{emit_rust, remat_readonly_loads, schedule_and_verify, RegBudget};
use crate::cpu_spec::{resolve_cpu_profile, CpuProfile, SimdTier};
use crate::isa::{build_bench_inputs, direct_insns_preoptimized, eval_primary_output_checksum};
use crate::rust_fe::{
    collect_rs, kernel_reg_budget, parse_file_with_diagnostics, parse_rust_kernel, MonoItemCtx,
    ParsedSourceFn, Tok,
};
use crate::spec_gen::{emit_spec_rust, spec_entry_fn_name, KernelSpec};
use crate::{
    egraph::optimize_kernel, elf64::TargetIsa, ir::{CompileError, Domain, ElemTy, Kernel, KernelCost},
    ntf1::{export_kernel_ntf1, verify_ntf1_airlock}, wasm32::compile_kernel_wasm, CompiledKernel,
};
pub const CATALYZE_SCHEMA_V1: &str = "tri_oracle_catalyze_v1";
const PARITY_BLOCKS: usize = 8;
const PARITY_SEED: u64 = 0x243f_6a88_85a3_08d3;
const WEIGHT_SCALE_CAP: u64 = 1_000_000_000;
const SINGLE_SYMS: &str = "{}()[];,:.=&|^+-*/%<>!#";
const MULTI_SYMS: &str = "..= .. <<= >>= == != <= >= << >> |= &= ^= += -= *= /= %= && || -> :: #!";
const NUMERIC_PRIMS: &str = "u8 u16 u32 u64 i8 i16 i32 i64 f32 f64 usize isize";
const INT_SUFFIXES: &str = "u8 u16 u32 u64 u128 usize i8 i16 i32 i64 i128 isize f32 f64";
const CORE_MATH_MARKERS: &str = "wrapping_mul wrapping_add wrapping_sub rotate_left rotate_right \
    trailing_zeros leading_zeros count_ones mul_add to_le_bytes from_le_bytes to_be_bytes \
    from_be_bytes saturating_add saturating_sub abs_diff";
const HOST_SHELL_NS: &str = "fs env io process fmt";
const HOST_SHELL_MACROS: &str = "println eprintln print eprint format write writeln";
const HOST_SHELL_TYPES: &str = "File BufReader BufWriter OpenOptions Path PathBuf Command ExitCode \
    Formatter String Instant Duration BTreeMap BTreeSet HashMap HashSet Display Debug";
const HOST_SHELL_METHODS: &str = "push_str as_str to_string read_to_string write_all lines trim split \
    starts_with ends_with";
const FE_WALKER_TYPES: &str = "LT Tok ScanTok SourceFn LoopDirect PerfFinding LintFinding LintReport \
    ScanCtx CatalyzeHint FnRec StructRec TypeCtx Ntf1Error Ntf1Doc Ntf1Stmt ParsedSourceFn JsonCursor \
    CatalyzeSourceReport CatalyzeCrateReport CompiledKernelEntry BlockerEntry KernelBlocker";
const BYTE_EMIT_TYPES: &str = "WasmBuf WasmSummary LoweredKernel Avx512Emit AsmBuf X86Emit ArmEmit \
    ElfSymbol TargetIsa HorizPlan Avx512HorizPlan F32Plan HVecPlan I32x4Plan B8FastPath Batch8Plan \
    SchedGraph ScheduleReport RegAlloc KernelSpec";
const BYTE_EMIT_METHODS: &str = "op ops uleb leb emit raw extend_from_slice";
const FE_CURSOR_METHODS: &str = "peek pid pid_at eat_s eat_i is_s rs rk adv perr";
const OP_SYMS: &str = "+ - * / % | ^ << >> == != < <= > >= += -= *= /= %= &= |= ^= <<= >>= [";
const ASSIGN_SYMS: &str = "= += -= *= /= %= &= |= ^= <<= >>=";
const OP_METHODS: &str = "wrapping_add wrapping_sub wrapping_mul saturating_add saturating_sub \
    saturating_mul checked_add checked_sub checked_mul mul_add rotate_left rotate_right trailing_zeros \
    leading_zeros count_ones abs_diff min max sqrt abs to_le_bytes from_le_bytes";
const EXTRACT_FORBID_IDENTS: &str = "Vec push push_str format write writeln println eprintln fs Command \
    break continue return while loop match for len is_empty String str Some None Ok Err unsafe async await";
const RUST_KEYWORDS: &str = "let mut as if else true false in for while loop const pub fn return break \
    continue match self Self";
const AFFINE_TYS: &[(&str, ElemTy)] = &[
    ("u32", ElemTy::U32), ("i32", ElemTy::I32), ("u64", ElemTy::U64), ("i64", ElemTy::I64),
];
const FISSION_META: [(&str, &str); 3] = [
    ("ballot", "fission masked tag-probe/ballot loop into fixed-lane MaskedEqBallot kernel"),
    ("prefix", "fission early-exit byte-equality scan into branchless PrefixEqLen kernel"),
    ("affine", "fission dynamic-slice arithmetic loop into fixed-lane AffineMap kernel"),
];
const PARSE_HINTS: &[(&[&str], &str)] = &[
    (&["bad slice"],
     "bind subslice to a local `let sl = &buf[lo..hi];` or use explicit `0..n` index loop"),
    (&["dyn slice idx", "dyn slice get", "dyn get on mut/loaded buf"],
     "use a fixed-size lookup table `&[T; N]` with bounded index or hoist constant lane loads"),
    (&["non-const lane"], "tile loop with compile-time constant `for k in 0..8` lane indexing"),
    (&["for bounds 0..=64"],
     "strip-mine loop trip count to `<= 64` lanes (`0..8` 64b, `0..16` 32b, `0..32` 16b, or `0..64` u8)"),
    (&["unbounded while", "while > 64 steps"],
     "bound `while` induction step to `<= 64` iterations or rewrite as tiled `for k in 0..8` loop"),
    (&["while > 8 accumulators"],
     "split `while` body into two passes with `<= 8` live scalar accumulators each"),
    (&["runtime loop bound param", "expected int", "bad len", "len"],
     "replace runtime bound/length with a compile-time constant (`0..8` or `&[T; 8]`) plus scalar tail"),
    (&["mixed params"], "hoist scalar parameters into a small `&[T; N]` buffer or `const`"),
    (&["need buffer param", "need 1..=4 scalar params", "bad scalar lift"],
     "pass fixed-size primitive slices (`&[T; 8]`, `&mut [T; 8]`) or `1..=4` primitive scalars"),
    (&["bad elem", "elem", "&mut lanes 1..=max"],
     "use supported primitive slices (`i64/u64/i32/u32/i16/u16/u8/f32`) with `1..=max_lanes`"),
    (&["bad scalar ty"],
     "project `Option<T>` / ADT parameter into primitive scalar `(tag: u8, val: T)` or extract leaf helper"),
    (&["bad ref param"],
     "pass `&[u8]` / `&[T; N]` primitive slice instead of `&str` or opaque `&Struct`"),
    (&["unknown struct field", "struct field", "struct param", "struct scalar field", "not buf field"],
     "hoist method or non-primitive struct field access outside the kernel into local primitive bindings"),
    (&["unknown helper", "helper", "helper arity", "empty helper", "bad path"],
     "inline the callee or define it as a pure scalar helper in the same module"),
    (&["signed var shr"], "cast operand to unsigned before variable `>>` shift or use a constant shift"),
    (&["div_ceil"], "use a positive constant divisor and prove non-negative LHS via `/// @domain`"),
];
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BlockerErrorKind {
    RegisterSpill, DivByZero, InvalidShift, OutOfBounds, UnsupportedIR, StatefulLoop,
}
impl BlockerErrorKind {
    const ALL: [(Self, &'static str); 6] = [
        (Self::RegisterSpill, "RegisterSpill"), (Self::DivByZero, "DivByZero"),
        (Self::InvalidShift, "InvalidShift"), (Self::OutOfBounds, "OutOfBounds"),
        (Self::UnsupportedIR, "UnsupportedIR"), (Self::StatefulLoop, "StatefulLoop"),
    ];
    pub const fn as_str(self) -> &'static str { Self::ALL[self as usize].1 }
    pub fn parse_str(s: &str) -> Option<Self> {
        Self::ALL.iter().find(|(_, tag)| *tag == s).map(|(k, _)| *k)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegPressure {
    pub peak_gprs: usize, pub max_gprs: usize, pub peak_vecs: usize, pub max_vecs: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledKernelEntry {
    pub fn_name: String, pub file: String, pub line: usize, pub et_exec_cycles: u64,
    pub reg_pressure: RegPressure, pub spill_count: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockerEntry {
    pub fn_name: String, pub file: String, pub line: usize,
    pub error_kind: BlockerErrorKind, pub detail: String, pub fix_hint: String,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalyzeSummary {
    pub total_fns: usize, pub compiled_count: usize, pub blocker_count: usize,
    pub skipped_count: usize, pub lowering_mass_permille: u32,
    pub core_fns: usize, pub host_shell_fns: usize, pub extracted_sub_loops: usize,
    pub delegated_fns: usize, pub covered_op_mass: u64, pub total_core_op_mass: u64,
    pub core_lowering_mass_permille: u32,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckProofCert {
    pub file: String,
    pub fn_name: String,
    pub line: usize,
    pub weight: u64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct CatalyzeCrateReport {
    pub schema: &'static str, pub root: String, pub cpu: String, pub elapsed_ms: f64,
    pub compiled: Vec<CompiledKernelEntry>, pub blockers: Vec<BlockerEntry>, pub summary: CatalyzeSummary,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelBlocker {
    pub fn_name: String, pub line: usize, pub error_kind: BlockerErrorKind,
    pub reason: String, pub fix_hint: String,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalyzeKernelRow {
    pub file: String, pub fn_name: String, pub line: usize, pub cpu_profile: String,
    pub original_cost: KernelCost, pub optimized_cost: KernelCost, pub reparsed_cost: KernelCost,
    pub peak_gprs: usize, pub max_gprs: usize, pub peak_vecs: usize, pub vec_budget: usize,
    pub k_unroll: u8, pub spill_count: usize, pub et_exec_cycles: u64, pub zero_spills: bool,
    pub putget_ok: bool, pub checksum_orig: u64, pub checksum_opt: u64, pub checksum_reparsed: u64,
    pub bit_exact: bool, pub net_cycles_saved: i64, pub ntf1_spec: String, pub optimized_rust: String,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalyzeSourceReport {
    pub file: String, pub cpu_profile: String, pub vec_budget: usize, pub functions_seen: usize,
    pub kernels: Vec<CatalyzeKernelRow>, pub blockers: Vec<KernelBlocker>,
    pub skipped_non_candidates: usize, pub lowering_mass_permille: u32,
    pub core_mass: CoreMassReport,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweringMassReport {
    pub compiled_kernels: usize, pub blocked_candidates: usize, pub skipped_non_candidates: usize,
    pub skipped_hot_loop_fns: usize, pub survivorship_pass_permille: u32, pub covered_loop_weight: u64,
    pub blocked_loop_weight: u64, pub skipped_loop_weight: u64, pub total_hot_loop_weight: u64,
    pub lowering_mass_permille: u32,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoreMassReport {
    pub core_fns: usize, pub host_shell_fns: usize, pub compiled_kernels: usize,
    pub extracted_sub_loops: usize, pub delegated_fns: usize, pub covered_op_mass: u64,
    pub blocked_op_mass: u64, pub skipped_op_mass: u64, pub total_core_op_mass: u64,
    pub core_lowering_mass_permille: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FissionPattern { HorizontalBallot, EarlyBranch, AffineMap }
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FissionPrescription {
    pub fn_name: String, pub line: usize, pub pattern: FissionPattern, pub spec: KernelSpec,
    pub profile: String, pub optimal_lanes: usize, pub entry_fn_name: String,
    pub replacement_rust: String, pub rationale: String,
}
pub fn permille_ratio(num: usize, den: usize) -> u32 {
    if den == 0 { 0 } else { ((num as u128).saturating_mul(1000) / (den as u128)).min(1000) as u32 }
}
/// @domain covered: 0..=1000000000, total: 0..=1000000000
pub const fn lowering_mass_permille(covered: u64, total: u64) -> u32 {
    let d = if total == 0 { 1 } else { total };
    if total == 0 { 0 } else if covered >= total { 1000 } else { ((covered * 1000) / d) as u32 }
}
/// @domain depth: 1..=5, unbounded: 0..=1
pub const fn hot_loop_weight(depth: u32, unbounded: u32) -> u64 {
    let base: u64 = if depth <= 1 { 10 } else if depth == 2 { 100 }
        else if depth == 3 { 1_000 } else if depth == 4 { 10_000 } else { 100_000 };
    if unbounded != 0 { base * 4 } else { base }
}
fn scaled_permille(mut covered: u64, mut total: u64) -> u32 {
    for step in 0..40usize {
        if step < 40 && total > WEIGHT_SCALE_CAP {
            covered >>= 1;
            total >>= 1;
        }
    }
    lowering_mass_permille(covered.min(WEIGHT_SCALE_CAP), total)
}
pub fn max_spill_free_k_unroll(peak_vecs: usize, vec_budget: usize) -> u8 {
    let u = if peak_vecs == 0 { 1 } else { peak_vecs };
    if u <= vec_budget / 8 { 8 } else if u <= vec_budget / 4 { 4 }
    else if u <= vec_budget / 2 { 2 } else { 1 }
}
fn spill_hint(mg: usize, mv: usize, cur_l: usize, opt_l: usize) -> String {
    let ln = if cur_l >= 2 {
        format!(" ({cur_l} -> {} lanes)", (cur_l / 2).min(opt_l.max(1)).max(1))
    } else { String::new() };
    format!("narrow SIMD loop lanes by 2x{ln} or split accumulator pass to fit <= {mg} GPRs / <= {mv} YMMs")
}
fn classify_blocker(
    err: &CompileError, tok: &str, cur_l: usize, opt_l: usize,
) -> (BlockerErrorKind, String, String) {
    use BlockerErrorKind as K;
    let (k, r, h): (K, String, &str) = match err {
        CompileError::RegisterSpill { peak_gprs: pg, max_gprs: mg, peak_vecs: pv, max_vecs: mv } => {
            let hint = spill_hint(*mg, *mv, cur_l, opt_l);
            let msg = format!("register spill: gprs {pg}/{mg}, vecs {pv}/{mv}; {hint}");
            return (K::RegisterSpill, msg, hint);
        }
        CompileError::DivByZero => (
            K::DivByZero, "unproven non-zero divisor or signed division overflow".into(),
            "guard divisor `d != 0` (or `d.max(1)` on unsigned `u64`/`u128`) before `/` or `%`, \
             annotate `/// @domain`, or pass `--check <report.md>`"),
        CompileError::InvalidShift(s) => (
            K::InvalidShift, format!("invalid shift amount {s} near `{tok}`"),
            "mask shift counts to `bit_width - 1` or use a compile-time constant shift `0..64`"),
        CompileError::OutOfBounds { idx, limit } => (
            K::OutOfBounds, format!("index {idx} outside 0..{limit} near `{tok}`"),
            "mask index `idx & (N - 1)`, guard `if idx < N`, prove via `/// @domain`, \
             or pass `--check <report.md>`"),
        CompileError::InvalidLane(l) => (
            K::OutOfBounds, format!("lane index {l} exceeds fixed lane width near `{tok}`"),
            "keep lane indexing within `0..8` (64b), `0..16` (32b), `0..32` (16b), or `0..64` (u8)"),
        CompileError::WriteToReadOnlyBuf(_) => (
            K::UnsupportedIR, format!("{err} near `{tok}`"),
            "mark destination slice or struct parameter `&mut` before writing to lane or field"),
        CompileError::ParseError(msg) => {
            let stateful = matches!(tok, "while" | "loop" | "break" | "continue")
                || msg == "for bounds 0..=64";
            let m = msg.as_str();
            let hint = PARSE_HINTS.iter().find(|(ks, _)| ks.contains(&m)).map(|(_, h)| *h).unwrap_or(match m {
                "bad stmt" if matches!(tok, "while" | "loop" | "match" | "break" | "continue") =>
                    "replace unbounded loop/match/early-exit with bounded `for k in 0..8` \
                     and branchless `if/else`",
                "bad stmt" =>
                    "hoist struct fields/side-effects outside the kernel into local primitive bindings",
                "id" if tok == "[" =>
                    "pass fixed-size array parameter by reference (`&[T; N]` / `&mut [T; N]`) \
                     instead of by-value `[T; N]`",
                "[" if tok != "[" =>
                    "hoist struct/reference parameters into local `&[T; N]` / `&mut [T; N]` slices",
                x if x.starts_with("bad method")
                    || x.starts_with("bad f32 method")
                    || x == "bad Option/Result method"
                    || x == "bad buf method"
                    || x == "bad arr method" =>
                    "replace unsupported method call with primitive arithmetic/bitwise op \
                     or extract leaf helper",
                _ => "normalize into straight-line `for k in 0..8` arithmetic over \
                      `&[T; N]` / `&mut [T; N]` slices",
            });
            (if stateful { K::StatefulLoop } else { K::UnsupportedIR },
             format!("parse_rust_kernel rejected `{tok}` ({msg})"), hint)
        }
        other => (K::UnsupportedIR, format!("{other} near `{tok}`"),
            "rewrite into pure bounded-lane slice arithmetic with `/// @domain` bounds"),
    };
    (k, r, h.into())
}
#[derive(Clone, Debug, PartialEq, Eq)]
enum TokKind { Ident(String), Int(u64, Option<&'static str>), Sym(&'static str) }
#[derive(Clone, Debug)]
struct ScanTok { kind: TokKind, line: usize }
impl ScanTok {
    fn is_ident(&self, s: &str) -> bool { matches!(&self.kind, TokKind::Ident(v) if v == s) }
    fn is_sym(&self, s: &str) -> bool { matches!(self.kind, TokKind::Sym(v) if v == s) }
    fn as_ident(&self) -> Option<&str> {
        if let TokKind::Ident(v) = &self.kind { Some(v.as_str()) } else { None }
    }
}
struct SourceFn<'a> {
    name: String, line: usize, params: &'a [ScanTok], ret_ty: &'a [ScanTok], body: &'a [ScanTok],
}
struct LoopDirect<'a> {
    line: usize, is_while: bool, is_unbounded: bool, depth: u32, has_nested: bool,
    start_idx: usize, header: &'a [ScanTok], raw_body: &'a [ScanTok], direct_body: Vec<ScanTok>,
}
fn word_in(list: &'static str, w: &str) -> bool { list.split_ascii_whitespace().any(|x| x == w) }
fn prim_name(s: &str) -> Option<&'static str> { NUMERIC_PRIMS.split(' ').find(|&p| p == s) }
fn is_assign_sym(t: &ScanTok) -> bool { matches!(t.kind, TokKind::Sym(s) if word_in(ASSIGN_SYMS, s)) }
fn is_loop_kw(t: &ScanTok) -> bool { t.is_ident("for") || t.is_ident("while") || t.is_ident("loop") }
fn tok_sym(toks: &[ScanTok], i: usize, s: &str) -> bool { toks.get(i).is_some_and(|t| t.is_sym(s)) }
fn tok_id(toks: &[ScanTok], i: usize, s: &str) -> bool { toks.get(i).is_some_and(|t| t.is_ident(s)) }
fn let_binding<'a>(toks: &'a [ScanTok], tag: &[usize], i: usize) -> Option<(usize, &'a str)> {
    let _ = tag.len();
    if !tok_id(toks, i, "let") { return None; }
    let j = i + 1 + usize::from(tok_id(toks, i + 1, "mut"));
    Some((j, toks.get(j).and_then(ScanTok::as_ident)?))
}
fn skip_quoted(src: &str, mut i: usize, q: u8, line: &mut usize) -> usize {
    let b = src.as_bytes();
    while i < b.len() {
        *line += usize::from(b[i] == b'\n');
        if b[i] == b'\\' {
            *line += usize::from(b.get(i + 1) == Some(&b'\n'));
            i = (i + 2).min(b.len());
        } else if b[i] == q { return i + 1; } else { i += 1; }
    }
    b.len()
}
fn try_skip_raw_str(src: &str, start: usize, line: &mut usize) -> Option<usize> {
    let b = src.as_bytes();
    let mut i = start + usize::from(b.get(start) == Some(&b'b'));
    if b.get(i) != Some(&b'r') { return None; }
    i += 1;
    let h0 = i;
    while b.get(i) == Some(&b'#') { i += 1; }
    let hs = i - h0;
    if b.get(i) != Some(&b'"') { return None; }
    i += 1;
    while i < b.len() {
        *line += usize::from(b[i] == b'\n');
        if b[i] == b'"' && b.get(i + 1..i + 1 + hs).is_some_and(|s| s.iter().all(|&c| c == b'#')) {
            return Some(i + 1 + hs);
        }
        i += 1;
    }
    Some(b.len())
}
fn parse_int_lit(src: &str, start: usize) -> (u64, Option<&'static str>, usize) {
    let b = src.as_bytes();
    let (rad, mut i) = match (b[start], b.get(start + 1)) {
        (b'0', Some(b'x' | b'X')) => (16, start + 2), (b'0', Some(b'b' | b'B')) => (2, start + 2),
        (b'0', Some(b'o' | b'O')) => (8, start + 2), _ => (10, start),
    };
    let mut val = 0u64;
    while i < b.len() {
        if b[i] == b'_' { i += 1; continue; }
        let Some(d) = (b[i] as char).to_digit(rad) else { break; };
        (val, i) = (val.wrapping_mul(u64::from(rad)).wrapping_add(u64::from(d)), i + 1);
    }
    let s0 = i;
    while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
    let suf = (i > s0).then(|| INT_SUFFIXES.split(' ').find(|s| s.as_bytes() == &b[s0..i])).flatten();
    (val, suf, i)
}
fn tokenize_rust_light(src: &str) -> Vec<ScanTok> {
    let (b, mut i, mut line, mut out) = (src.as_bytes(), 0, 1, Vec::with_capacity(src.len() / 4));
    while i < b.len() {
        let tl = line;
        if b[i].is_ascii_whitespace() { line += usize::from(b[i] == b'\n'); i += 1; }
        else if b[i..].starts_with(b"//") { while i < b.len() && b[i] != b'\n' { i += 1; } }
        else if b[i..].starts_with(b"/*") {
            let mut d = 1usize;
            i += 2;
            while i < b.len() && d > 0 {
                if b[i..].starts_with(b"/*") { d += 1; i += 2; }
                else if b[i..].starts_with(b"*/") { d -= 1; i += 2; }
                else { line += usize::from(b[i] == b'\n'); i += 1; }
            }
        } else if let Some(ni) = try_skip_raw_str(src, i, &mut line) { i = ni; }
        else if b[i] == b'"' || (b[i] == b'b' && matches!(b.get(i + 1), Some(b'"' | b'\''))) {
            let off = usize::from(b[i] == b'b');
            i = skip_quoted(src, i + 1 + off, b[i + off], &mut line);
        } else if b[i] == b'\'' {
            i = if b.get(i + 1) == Some(&b'\\') || b.get(i + 2) == Some(&b'\'') {
                skip_quoted(src, i + 1, b'\'', &mut line)
            } else { i + 1 };
        } else if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
            out.push(ScanTok { kind: TokKind::Ident(src[s..i].into()), line: tl });
        } else if b[i].is_ascii_digit() {
            let (v, suf, ni) = parse_int_lit(src, i);
            out.push(ScanTok { kind: TokKind::Int(v, suf), line: tl });
            i = ni;
        } else if let Some(sym) = MULTI_SYMS.split(' ').find(|&s| b[i..].starts_with(s.as_bytes())) {
            out.push(ScanTok { kind: TokKind::Sym(sym), line: tl });
            i += sym.len();
        } else {
            if let Some(p) = SINGLE_SYMS.as_bytes().iter().position(|&c| c == b[i]) {
                out.push(ScanTok { kind: TokKind::Sym(&SINGLE_SYMS[p..p + 1]), line: tl });
            }
            i += 1;
        }
    }
    out
}
fn match_delim(toks: &[ScanTok], open_idx: usize, open: &str, close: &str) -> Option<usize> {
    if !tok_sym(toks, open_idx, open) { return None; }
    let mut d = 1usize;
    for (idx, t) in toks.iter().enumerate().skip(open_idx + 1) {
        if t.is_sym(open) { d += 1; } else if t.is_sym(close) { d -= 1; if d == 0 { return Some(idx); } }
    }
    None
}
fn step_delim(toks: &[ScanTok], i: usize) -> usize {
    match toks[i].kind {
        TokKind::Sym("(") => match_delim(toks, i, "(", ")").map_or(toks.len(), |e| e + 1),
        TokKind::Sym("[") => match_delim(toks, i, "[", "]").map_or(toks.len(), |e| e + 1),
        TokKind::Sym("{") => match_delim(toks, i, "{", "}").map_or(toks.len(), |e| e + 1),
        _ => i + 1,
    }
}
fn scan_stmt_or_brace(toks: &[ScanTok], mut i: usize) -> (usize, bool) {
    while i < toks.len() {
        if toks[i].is_sym("{") { return (i, true); }
        if toks[i].is_sym(";") { return (i, false); }
        i = step_delim(toks, i);
    }
    (toks.len(), false)
}
fn loop_span(toks: &[ScanTok], i: usize) -> Option<(usize, usize)> {
    if !is_loop_kw(&toks[i]) { return None; }
    let (lb, ok) = scan_stmt_or_brace(toks, i + 1);
    ok.then(|| match_delim(toks, lb, "{", "}").map(|rb| (lb, rb))).flatten()
}
fn extract_source_fns(toks: &[ScanTok]) -> Vec<SourceFn<'_>> {
    let (mut out, mut i, mut skip) = (Vec::new(), 0, false);
    while i < toks.len() {
        if (toks[i].is_sym("#") || toks[i].is_sym("#!")) && tok_sym(toks, i + 1, "[") {
            let Some(e) = match_delim(toks, i + 1, "[", "]") else { break; };
            skip = skip || toks[i + 2..e].windows(4).any(|w| {
                w[0].is_ident("cfg") && w[1].is_sym("(") && w[2].is_ident("test") && w[3].is_sym(")")
            });
            i = e + 1;
            continue;
        }
        if skip {
            let (k, is_b) = scan_stmt_or_brace(toks, i);
            (i, skip) = (if is_b { step_delim(toks, k) } else { (k + 1).min(toks.len()) }, false);
            continue;
        }
        let Some(name) = toks[i].is_ident("fn").then(|| toks.get(i + 1)?.as_ident()).flatten()
        else { i += 1; continue; };
        let (line, mut j) = (toks[i].line, i + 2);
        if tok_sym(toks, j, "<") {
            let mut a = 1usize;
            j += 1;
            while j < toks.len() && a > 0 {
                if toks[j].is_sym("<") { a += 1; } else if toks[j].is_sym(">") { a -= 1; }
                else if toks[j].is_sym(">>") { a = a.saturating_sub(2); }
                j += 1;
            }
        }
        let Some(rp) = match_delim(toks, j, "(", ")") else { i += 1; continue; };
        let (k, _) = scan_stmt_or_brace(toks, rp + 1);
        if let Some(rb) = match_delim(toks, k, "{", "}") {
            out.push(SourceFn {
                name: name.into(), line, params: &toks[j + 1..rp],
                ret_ty: &toks[rp + 1..k], body: &toks[k + 1..rb],
            });
            i = rb + 1;
        } else { i = (k + 1).min(toks.len()); }
    }
    out
}
#[derive(Clone, Copy, Debug, Default)]
struct BodyMetrics { loop_weight: u64, op_mass: u64, loop_op_mass: u64, max_depth: u32 }
fn is_val_tok(t: &ScanTok) -> bool {
    match &t.kind {
        TokKind::Int(_, _) | TokKind::Sym(")" | "]") => true,
        TokKind::Ident(s) => matches!(s.as_str(), "true" | "false" | "self")
            || (s != "move" && !word_in(RUST_KEYWORDS, s)),
        TokKind::Sym(_) => false,
    }
}
fn is_pipe_bit_or(toks: &[ScanTok], idx: usize) -> bool {
    if idx == 0 || !toks.get(idx.saturating_sub(1)).is_some_and(is_val_tok) { return false; }
    let (mut j, mut d) = (idx, 0usize);
    while j > 0 {
        j = j.saturating_sub(1);
        let Some(tj) = toks.get(j) else { break; };
        match tj.kind {
            TokKind::Sym(")" | "]") => d += 1,
            TokKind::Sym("(" | "[") => d = d.saturating_sub(1),
            TokKind::Sym("|") if d == 0 => {
                if j == 0 || !toks.get(j.saturating_sub(1)).is_some_and(is_val_tok) { return false; }
                break;
            }
            TokKind::Sym(";" | "{" | "}" | "=" | "=>" | "==" | "!=") if d == 0 => break,
            _ => {}
        }
    }
    let (mut k, mut fd) = (idx + 1, 0usize);
    while k < toks.len() {
        let Some(tk) = toks.get(k) else { break; };
        match tk.kind {
            TokKind::Sym("(" | "[") => fd += 1,
            TokKind::Sym(")" | "]") => if fd == 0 { break; } else { fd = fd.saturating_sub(1); },
            TokKind::Sym("=>") if fd == 0 => return false,
            TokKind::Sym(";" | "{" | "}" | "==" | "!=" | "<" | "<=" | ">" | ">=" | "+" | "-"
                | "*" | "/" | "%" | "<<" | ">>" | "^" | "&&" | "||") if fd == 0 => break,
            _ => {}
        }
        k += 1;
    }
    true
}
fn is_op_token(toks: &[ScanTok], idx: usize) -> bool {
    match &toks[idx].kind {
        TokKind::Sym("&") => idx > 0 && is_val_tok(&toks[idx - 1])
            && !(tok_id(toks, idx + 1, "mut") || tok_sym(toks, idx + 1, "[")),
        TokKind::Sym("*") => idx > 0 && is_val_tok(&toks[idx - 1]),
        TokKind::Sym("|") => is_pipe_bit_or(toks, idx),
        TokKind::Sym(s) => word_in(OP_SYMS, s),
        TokKind::Ident(n) => idx > 0 && toks[idx - 1].is_sym(".") && word_in(OP_METHODS, n),
        TokKind::Int(_, _) => false,
    }
}
fn scan_body_metrics_at(body: &[ScanTok], base_depth: u32) -> BodyMetrics {
    let (mut out, mut bd, mut pd, mut kd) = (BodyMetrics::default(), 0usize, 0usize, 0usize);
    let (mut pend, mut lstack): (Option<bool>, Vec<usize>) = (None, Vec::new());
    for (idx, tok) in body.iter().enumerate() {
        let cur = base_depth.saturating_add(lstack.len() as u32);
        if is_op_token(body, idx) {
            let ow = 16u64.pow(cur.min(3));
            out.op_mass = out.op_mass.saturating_add(ow);
            if cur > 0 { out.loop_op_mass = out.loop_op_mass.saturating_add(ow); }
        }
        match &tok.kind {
            TokKind::Ident(s) if s == "for" => pend = Some(false),
            TokKind::Ident(s) if s == "while" || s == "loop" => pend = Some(true),
            TokKind::Sym("(") => pd += 1, TokKind::Sym(")") => pd = pd.saturating_sub(1),
            TokKind::Sym("[") => kd += 1, TokKind::Sym("]") => kd = kd.saturating_sub(1),
            TokKind::Sym("{") => {
                bd += 1;
                if pd == 0 && kd == 0 {
                    if let Some(unb) = pend.take() {
                        lstack.push(bd);
                        let d = base_depth.saturating_add(lstack.len() as u32).min(5);
                        out.max_depth = out.max_depth.max(d.min(3));
                        out.loop_weight = out.loop_weight.saturating_add(hot_loop_weight(d, u32::from(unb)));
                    }
                }
            }
            TokKind::Sym("}") => {
                if lstack.last().copied() == Some(bd) { lstack.pop(); }
                bd = bd.saturating_sub(1);
            }
            TokKind::Sym(";") if pd == 0 && kd == 0 => pend = None,
            _ => {}
        }
    }
    out
}
pub fn op_cycle_mass(src: &str) -> u64 {
    extract_source_fns(&tokenize_rust_light(src)).iter()
        .fold(0u64, |a, f| a.saturating_add(scan_body_metrics_at(f.body, 0).op_mass))
}
fn has_host_shell_tokens(toks: &[ScanTok]) -> bool {
    toks.iter().enumerate().any(|(i, tok)| {
        let Some(id) = tok.as_ident() else { return false; };
        word_in(HOST_SHELL_TYPES, id)
            || (word_in(HOST_SHELL_NS, id) && tok_sym(toks, i + 1, "::"))
            || (word_in(HOST_SHELL_MACROS, id) && tok_sym(toks, i + 1, "!"))
            || (i > 0 && toks[i - 1].is_sym(".") && word_in(HOST_SHELL_METHODS, id))
            || (id == "str" && ((i > 0 && toks[i - 1].is_sym("&"))
                || (i > 1 && toks[i - 2].is_sym("&") && toks[i - 1].as_ident().is_some())))
    })
}
fn sig_has_numeric_slice_or_array(ps: &[ScanTok]) -> bool {
    (0..ps.len()).any(|i| {
        (ps[i].is_sym("[") && {
            let j = i + 1 + usize::from(tok_sym(ps, i + 1, "["));
            ps.get(j).and_then(ScanTok::as_ident).and_then(prim_name).is_some()
                && (tok_sym(ps, j + 1, "]") || tok_sym(ps, j + 1, ";"))
        }) || (ps[i].is_ident("Vec") && tok_sym(ps, i + 1, "<")
            && ps.get(i + 2).and_then(ScanTok::as_ident).and_then(prim_name).is_some())
    })
}
fn is_fe_walker_fn(f: &SourceFn<'_>) -> bool {
    let has_ty = |ts: &[ScanTok], ws: &'static str| {
        ts.iter().any(|t| t.as_ident().is_some_and(|w| word_in(ws, w)))
    };
    if has_ty(f.params, BYTE_EMIT_TYPES) || has_ty(f.ret_ty, BYTE_EMIT_TYPES) { return true; }
    let has_bit_or = f.body.iter().any(|t| t.is_ident("bit_get") || t.is_sym("|="));
    if has_ty(f.params, FE_WALKER_TYPES) || has_ty(f.ret_ty, FE_WALKER_TYPES) { return !has_bit_or; }
    let has_tok_ns = (0..f.body.len())
        .any(|i| f.body[i].is_ident("Tok") && tok_sym(f.body, i + 1, "::"));
    if has_tok_ns { return true; }
    let has_self = f.params.iter().any(|t| t.is_ident("self"));
    let calls_any = |ms: &'static str| (0..f.body.len()).any(|i| {
        i > 0 && f.body[i - 1].is_sym(".")
            && f.body[i].as_ident().is_some_and(|m| word_in(ms, m))
            && tok_sym(f.body, i + 1, "(")
    });
    let has_non_endian_math = f.body.iter().any(|t| {
        t.as_ident().is_some_and(|w| {
            word_in(CORE_MATH_MARKERS, w)
                && !matches!(w, "to_le_bytes" | "from_le_bytes" | "to_be_bytes" | "from_be_bytes")
        })
    });
    if has_self && calls_any(FE_CURSOR_METHODS) { return true; }
    if has_self && !has_non_endian_math && calls_any(BYTE_EMIT_METHODS) {
        return true;
    }
    let sig_str = f.params.iter().any(|t| matches!(t.as_ident(), Some("str" | "String")));
    let sig_core = f.params.iter().chain(f.ret_ty)
        .any(|t| matches!(t.as_ident(), Some("Program" | "Domain")));
    if sig_str && !sig_core {
        let bitmath = f.body.iter().any(|t| {
            matches!(t.kind, TokKind::Sym("^" | "<<=" | ">>=" | "|="))
                || t.as_ident().is_some_and(|w| w.starts_with("wrapping_") || w.starts_with("rotate_")
                    || matches!(w, "trailing_zeros" | "leading_zeros" | "count_ones"))
        });
        return !bitmath;
    }
    false
}
fn body_has_core_math_loop(body: &[ScanTok]) -> bool {
    let mut i = 0usize;
    while i < body.len() {
        if let Some((lb, rb)) = loop_span(body, i) {
            let has_math = body[lb + 1..rb].iter().any(|t| {
                matches!(t.kind, TokKind::Sym("^" | "<<" | ">>" | "^=" | "<<=" | ">>="))
                    || t.as_ident().is_some_and(|id| word_in(CORE_MATH_MARKERS, id))
            });
            if has_math { return true; }
            i = rb + 1;
        } else { i += 1; }
    }
    false
}
fn is_host_shell_fn(file: &str, f: &SourceFn<'_>) -> bool {
    if sig_has_numeric_slice_or_array(f.params) { return false; }
    if is_fe_walker_fn(f) { return true; }
    let is_bin = file.starts_with("bin/") || file.contains("/bin/")
        || file == "main.rs" || file.ends_with("/main.rs");
    if !is_bin && body_has_core_math_loop(f.body) { return false; }
    is_bin || f.name == "main" || (f.name == "fmt" && f.params.iter().any(|t| t.is_ident("Formatter")))
        || has_host_shell_tokens(f.params) || has_host_shell_tokens(f.ret_ty)
        || has_host_shell_tokens(f.body)
}
pub fn is_host_shell_fn_source(file: &str, fn_name: &str, src: &str) -> bool {
    extract_source_fns(&tokenize_rust_light(src)).iter()
        .find(|f| f.name == fn_name).is_some_and(|f| is_host_shell_fn(file, f))
}
fn direct_call_ident<'a>(toks: &'a [ScanTok], i: usize, self_nm: &str) -> Option<&'a str> {
    if i > 0 && toks[i - 1].is_sym(".") { return None; }
    let is_call = tok_sym(toks, i + 1, "(")
        || (tok_sym(toks, i + 1, "::") && tok_sym(toks, i + 2, "<"));
    if !is_call { return None; }
    toks[i].as_ident().filter(|&nm| nm != self_nm && !word_in(RUST_KEYWORDS, nm))
}
fn direct_callee_credit_sum(body: &[ScanTok], self_nm: &str, cm: &BTreeMap<&str, (u64, u32)>) -> u64 {
    (0..body.len()).fold(0u64, |acc, i| {
        let cw = direct_call_ident(body, i, self_nm).and_then(|nm| cm.get(nm)).map_or(0, |&(w, _)| w);
        acc.saturating_add(cw)
    })
}
fn callee_credit_at(
    toks: &[ScanTok], i: usize, self_nm: &str, callee_mass: &BTreeMap<&str, (u64, u32)>, d: u32,
) -> u64 {
    if d == 0 { return 0; }
    let Some(&(cw, cd)) = direct_call_ident(toks, i, self_nm).and_then(|nm| callee_mass.get(nm))
    else { return 0; };
    let shift = cd.saturating_add(d).min(3).saturating_sub(cd);
    cw.saturating_mul(1u64 << (4 * shift))
}
fn scan_callee_credit(
    body: &[ScanTok], self_nm: &str, callee_mass: &BTreeMap<&str, (u64, u32)>, base_d: u32,
) -> u64 {
    let (mut total, mut i) = (0u64, 0usize);
    while i < body.len() {
        if let Some((lb, rb)) = loop_span(body, i) {
            let lop = scan_body_metrics_at(&body[i..=rb], base_d).op_mass;
            let sub = scan_callee_credit(&body[lb + 1..rb], self_nm, callee_mass, base_d.saturating_add(1));
            total = total.saturating_add(sub.min(lop));
            i = rb + 1;
        } else {
            total = total.saturating_add(callee_credit_at(body, i, self_nm, callee_mass, base_d));
            i += 1;
        }
    }
    total
}
fn add2(dst: &mut (u64, u64), v: (u64, u64)) {
    dst.0 = dst.0.saturating_add(v.0);
    dst.1 = dst.1.saturating_add(v.1);
}
fn poll_segments_scan<'a>(toks: &'a [ScanTok], scratch: &[usize], fn_line: usize) -> Vec<(usize, &'a [ScanTok])> {
    let _ = scratch.len();
    let (mut out, mut s0) = (Vec::new(), 0usize);
    for i in 0..toks.len() {
        let aw = i >= s0 && tok_sym(toks, i, ".") && tok_id(toks, i + 1, "await");
        let pd = i >= s0 && tok_id(toks, i, "Poll") && tok_sym(toks, i + 1, "::") && tok_id(toks, i + 2, "Pending");
        if aw || pd {
            let mut end = (i + if aw { 2 } else { 3 }).min(toks.len());
            for step in 0..4usize {
                if step < 4 && toks.get(end).is_some_and(|t| matches!(t.kind, TokKind::Sym("?" | ";" | ")" | ","))) {
                    end += 1;
                }
            }
            let ln = toks.get(s0).map_or(fn_line, |t| t.line).max(1);
            let next_ln = toks.get(end).map_or(ln + 1, |t| t.line);
            if end >= toks.len() || next_ln > ln {
                if let Some(seg) = toks.get(s0..end) { out.push((ln, seg)); }
                s0 = end;
            }
        }
    }
    if let Some(tail) = toks.get(s0..).filter(|s| !s.is_empty()) {
        out.push((toks.get(s0).map_or(fn_line, |t| t.line).max(1), tail));
    }
    out
}
fn accumulate_mass_fns(
    file: &str, fns: &[SourceFn<'_>], rep: &CatalyzeSourceReport,
) -> (LoweringMassReport, CoreMassReport) {
    let comp_pairs: BTreeSet<(&str, usize)> =
        rep.kernels.iter().map(|k| (k.fn_name.as_str(), k.line)).collect();
    let zero_spill: BTreeSet<(&str, usize)> = rep.kernels.iter()
        .filter(|k| k.spill_count == 0).map(|k| (k.fn_name.as_str(), k.line)).collect();
    let blk_names: BTreeSet<&str> = rep.blockers.iter().map(|b| b.fn_name.as_str()).collect();
    let (mut ext_map, mut poll_map, mut ext_sub): (
        BTreeMap<&str, BTreeSet<usize>>, BTreeMap<&str, BTreeSet<usize>>, usize,
    ) = (BTreeMap::new(), BTreeMap::new(), 0);
    for k in rep.kernels.iter().filter(|k| k.spill_count == 0) {
        if let Some((p, tail)) = k.fn_name.rsplit_once("__loop_L") {
            if let Some(ln) = tail.parse::<usize>().ok().filter(|&n| !p.is_empty() && n != 0) {
                ext_map.entry(p).or_default().insert(ln);
                ext_sub += 1;
            }
        } else if let Some((p, tail)) = k.fn_name.rsplit_once("__poll_L") {
            if let Some(ln) = tail.parse::<usize>().ok().filter(|&n| !p.is_empty() && n != 0) {
                poll_map.entry(p).or_default().insert(ln);
                ext_sub += 1;
            }
        }
    }
    let meta: Vec<(bool, BodyMetrics)> = fns.iter().map(|f| {
        let is_c = comp_pairs.contains(&(f.name.as_str(), f.line));
        (!is_c && is_host_shell_fn(file, f), scan_body_metrics_at(f.body, 0))
    }).collect();
    let mut callee_mass: BTreeMap<&str, (u64, u32)> = BTreeMap::new();
    for (f, &(is_sh, m)) in fns.iter().zip(&meta) {
        if is_sh { continue; }
        let f_end = f.body.last().map_or(f.line, |t| t.line).max(f.line);
        let full_ext = m.loop_op_mass > 0 && ext_map.get(f.name.as_str()).is_some_and(|ls| {
            let mut lps = Vec::new();
            collect_loops_with_depth(f.body, 1, 0, &mut lps);
            !lps.is_empty() && lps.iter().all(|lp| (f.line..=f_end).contains(&lp.line) && ls.contains(&lp.line))
        });
        if zero_spill.contains(&(f.name.as_str(), f.line)) || full_ext {
            let v = (m.loop_op_mass.max(m.op_mass.max(1)), m.max_depth.max(1));
            callee_mass.entry(f.name.as_str())
                .and_modify(|e| { e.0 = e.0.max(v.0); e.1 = e.1.max(v.1); }).or_insert(v);
        }
    }
    let (mut changed, mut pass) = (true, 0u8);
    while changed && pass < 8 {
        (changed, pass) = (false, pass + 1);
        let mut adds: Vec<(&str, (u64, u32))> = Vec::new();
        for (f, &(is_shell, m)) in fns.iter().zip(&meta) {
            let nm = f.name.as_str();
            if is_shell || callee_mass.contains_key(nm) { continue; }
            if m.loop_weight == 0 && m.op_mass <= 96 {
                let sw = direct_callee_credit_sum(f.body, nm, &callee_mass);
                if sw > 0 { adds.push((nm, (sw.max(1), 1))); }
            } else if m.max_depth <= 3 && m.loop_op_mass > 0 {
                let cc = scan_callee_credit(f.body, nm, &callee_mass, 0);
                if cc.saturating_mul(100) >= m.loop_op_mass.saturating_mul(85) {
                    adds.push((nm, (cc.min(m.loop_op_mass).max(1), m.max_depth.max(1))));
                }
            }
        }
        for (nm, v) in adds {
            callee_mass.entry(nm)
                .and_modify(|e| { e.0 = e.0.max(v.0); e.1 = e.1.max(v.1); }).or_insert(v);
            changed = true;
        }
    }
    let has_loop = meta.iter().any(|&(is_shell, m)| !is_shell && m.loop_weight > 0);
    let (mut cov, mut blk, mut skp) = ((0u64, 0u64), (0u64, 0u64), (0u64, 0u64));
    let (mut skip_hot, mut core_fns, mut shell_fns, mut deleg_fns) = (0, 0, 0, 0);
    for (func, &(is_shell, m)) in fns.iter().zip(&meta) {
        let is_comp = comp_pairs.contains(&(func.name.as_str(), func.line));
        if is_shell { shell_fns += 1; continue; }
        core_fns += 1;
        let f_end = func.body.last().map_or(func.line, |t| t.line).max(func.line);
        let (raw_w, eff_w) = (m.loop_weight, if has_loop { m.loop_weight } else { m.loop_weight.max(1) });
        let op_w = if has_loop { m.op_mass } else { m.op_mass.max(1) };
        let cc_op = if !is_comp && !callee_mass.is_empty() {
            scan_callee_credit(func.body, &func.name, &callee_mass, 0)
        } else { 0 };
        let fn_loops_ext = ext_map.get(func.name.as_str())
            .filter(|ls| ls.iter().any(|&ln| (func.line..=f_end).contains(&ln)));
        let fn_polls_ext = poll_map.get(func.name.as_str())
            .filter(|ls| ls.iter().any(|&ln| (func.line..=f_end).contains(&ln)));
        let rem = if is_comp { add2(&mut cov, (eff_w, op_w)); None }
        else if fn_loops_ext.is_some() || fn_polls_ext.is_some() {
            let mut loops = Vec::new();
            collect_loops_with_depth(func.body, 1, 0, &mut loops);
            let (mut ew, mut eop) = if let Some(ext_lines) = fn_loops_ext {
                loops.iter().filter(|lp| ext_lines.contains(&lp.line))
                    .fold((0u64, 0u64), |a, lp| (
                        a.0.saturating_add(hot_loop_weight(lp.depth.min(5), u32::from(lp.is_unbounded))),
                        a.1.saturating_add(scan_body_metrics_at(lp.header, lp.depth.saturating_sub(1)).op_mass)
                            .saturating_add(scan_body_metrics_at(&lp.direct_body, lp.depth).op_mass),
                    ))
            } else { (0, 0) };
            let mut pop = 0u64;
            if let Some(plines) = fn_polls_ext {
                let top_dir = strip_nested_loops(func.body);
                let segs = poll_segments_scan(&top_dir, &[func.line], func.line);
                let mut all_segs = !segs.is_empty();
                for (sln, stoks) in &segs {
                    if plines.contains(sln) {
                        pop = pop.saturating_add(scan_body_metrics_at(stoks, 0).op_mass);
                    } else {
                        all_segs = false;
                    }
                }
                if loops.is_empty() && all_segs {
                    ew = eff_w;
                    pop = op_w;
                }
            }
            let leaf_ok = !loops.is_empty() && loops.iter().filter(|lp| !lp.has_nested).all(|lp| {
                fn_loops_ext.is_some_and(|ls| ls.contains(&lp.line))
                    || scan_callee_credit(lp.raw_body, &func.name, &callee_mass, lp.depth) > 0
            });
            let comb_loop = eop.saturating_add(cc_op);
            if leaf_ok && m.loop_op_mass > 0 && comb_loop.saturating_mul(100) >= m.loop_op_mass.saturating_mul(80) {
                ew = raw_w;
                eop = m.loop_op_mass;
            }
            let tot_cov_op = eop.saturating_add(cc_op).saturating_add(pop).min(op_w);
            let cw = if loops.is_empty() { ew.min(eff_w) } else { ew.min(raw_w) };
            let base_w = if loops.is_empty() { eff_w } else { raw_w };
            let (rw, rop) = (base_w.saturating_sub(cw), op_w.saturating_sub(tot_cov_op));
            add2(&mut cov, (cw, tot_cov_op));
            if rw == 0 && rop == 0 { None }
            else { Some((if has_loop { rw } else { rw.max(1) }, rw, rop)) }
        } else if m.loop_weight <= 10 && m.loop_op_mass <= 96 && (m.loop_weight > 0 || m.op_mass <= 96)
            && (0..func.body.len()).any(|i| direct_call_ident(func.body, i, &func.name)
                .is_some_and(|n| callee_mass.contains_key(n) || ext_map.contains_key(n)))
        { deleg_fns += 1; add2(&mut cov, (raw_w, op_w)); None }
        else if cc_op > 0 {
            let mut loops = Vec::new();
            collect_loops_with_depth(func.body, 1, 0, &mut loops);
            let leaf_ok = !loops.is_empty() && loops.iter().filter(|lp| !lp.has_nested).all(|lp| {
                scan_callee_credit(lp.raw_body, &func.name, &callee_mass, lp.depth) > 0
            });
            if leaf_ok && m.loop_op_mass > 0 && cc_op.saturating_mul(100) >= m.loop_op_mass.saturating_mul(80) {
                add2(&mut cov, (eff_w, op_w));
                None
            } else {
                let cop = cc_op.min(op_w);
                let rop = op_w.saturating_sub(cop);
                cov.1 = cov.1.saturating_add(cop);
                Some((eff_w, raw_w, rop))
            }
        } else { Some((eff_w, raw_w, op_w)) };
        if let Some((bw, sw, ao)) = rem {
            if blk_names.contains(func.name.as_str()) { add2(&mut blk, (bw, ao)); } else {
                if sw > 0 { skip_hot += 1; skp.0 = skp.0.saturating_add(sw); }
                skp.1 = skp.1.saturating_add(ao);
            }
        }
    }
    let tot_w = cov.0.saturating_add(blk.0).saturating_add(skp.0);
    let tot_op = cov.1.saturating_add(blk.1).saturating_add(skp.1);
    let (cc, bc) = (rep.kernels.len(), rep.blockers.len());
    (
        LoweringMassReport {
            compiled_kernels: cc, blocked_candidates: bc, skipped_hot_loop_fns: skip_hot,
            skipped_non_candidates: rep.skipped_non_candidates,
            survivorship_pass_permille: scaled_permille(cc as u64, (cc + bc) as u64),
            covered_loop_weight: cov.0, blocked_loop_weight: blk.0, skipped_loop_weight: skp.0,
            total_hot_loop_weight: tot_w, lowering_mass_permille: scaled_permille(cov.0, tot_w),
        },
        CoreMassReport {
            core_fns, host_shell_fns: shell_fns, compiled_kernels: cc, extracted_sub_loops: ext_sub,
            delegated_fns: deleg_fns, covered_op_mass: cov.1, blocked_op_mass: blk.1,
            skipped_op_mass: skp.1, total_core_op_mass: tot_op,
            core_lowering_mass_permille: scaled_permille(cov.1, tot_op),
        },
    )
}
pub fn compute_lowering_mass(src: &str, report: &CatalyzeSourceReport) -> LoweringMassReport {
    let toks = tokenize_rust_light(src);
    accumulate_mass_fns(&report.file, &extract_source_fns(&toks), report).0
}
pub fn compute_core_mass(file: &str, src: &str, report: &CatalyzeSourceReport) -> CoreMassReport {
    let toks = tokenize_rust_light(src);
    accumulate_mass_fns(file, &extract_source_fns(&toks), report).1
}
fn strip_nested_loops(body: &[ScanTok]) -> Vec<ScanTok> {
    let (mut direct, mut i) = (Vec::with_capacity(body.len()), 0);
    while i < body.len() {
        if let Some((_, rb)) = loop_span(body, i) { i = rb + 1; }
        else { direct.push(body[i].clone()); i += 1; }
    }
    direct
}
fn collect_loops_with_depth<'a>(
    toks: &'a [ScanTok], depth: u32, base_off: usize, out: &mut Vec<LoopDirect<'a>>,
) {
    let mut i = 0usize;
    while i < toks.len() {
        let Some((lb, rb)) = loop_span(toks, i) else { i += 1; continue; };
        let (body, is_while) = (&toks[lb + 1..rb], toks[i].is_ident("while"));
        let direct_body = strip_nested_loops(body);
        out.push(LoopDirect {
            line: toks[i].line, is_while, is_unbounded: is_while || toks[i].is_ident("loop"),
            depth, has_nested: direct_body.len() != body.len() || body.iter().any(is_loop_kw),
            start_idx: base_off + i, header: &toks[i + 1..lb], raw_body: body, direct_body,
        });
        collect_loops_with_depth(body, depth.saturating_add(1), base_off + lb + 1, out);
        i = rb + 1;
    }
}
fn has_indexed_cmp(toks: &[ScanTok], op: &str) -> bool {
    let stop = |t: &&ScanTok| !t.is_sym(";") && !t.is_sym("&&") && !t.is_sym("||") && !t.is_sym("{");
    toks.iter().enumerate().any(|(i, tok)| {
        tok.is_sym(op) && toks[..i].iter().rev().take_while(stop).any(|t| t.is_sym("]"))
            && toks[i + 1..].iter().take_while(stop).any(|t| t.is_sym("["))
    })
}
fn parse_signed_int(toks: &[ScanTok], idx: usize) -> Option<i64> {
    match toks.get(idx)?.kind {
        TokKind::Int(v, _) => Some(v as i64),
        TokKind::Sym("-") => match toks.get(idx + 1)?.kind {
            TokKind::Int(v, _) => Some((v as i64).wrapping_neg()), _ => None,
        },
        _ => None,
    }
}
fn extract_affine_constants(body: &[ScanTok], elem_ty: ElemTy) -> Option<(i64, i64, i64)> {
    let has_s = |ts: &[ScanTok], sy: &str| ts.iter().any(|t| t.is_sym(sy));
    let eq = body.windows(2).position(|w| w[0].is_sym("]") && w[1].is_sym("="))? + 2;
    let rhs = &body[eq..body[eq..].iter().position(|t| t.is_sym(";")).map_or(body.len(), |o| eq + o)];
    if !has_s(rhs, "[") || has_s(rhs, "==") || has_s(rhs, "!=") { return None; }
    let (mut mul, mut add, mut has_m, mut has_a) = (1i64, 0i64, false, false);
    let mut mask = if elem_ty == ElemTy::U32 { 0xFFFF_FFFFi64 } else { -1i64 };
    for i in 0..rhs.len() {
        let off = 1 + usize::from(tok_sym(rhs, i + 1, "("));
        if (rhs[i].is_ident("wrapping_mul") && off == 2) || rhs[i].is_sym("*") {
            if let Some(v) = parse_signed_int(rhs, i + off) { (mul, has_m) = (v, true); }
        } else if (rhs[i].is_ident("wrapping_add") && off == 2) || rhs[i].is_sym("+") {
            if let Some(v) = parse_signed_int(rhs, i + off) { (add, has_a) = (v, true); }
        } else if rhs[i].is_sym("&") {
            if let Some(v) = parse_signed_int(rhs, i + 1) { mask = v; }
        }
    }
    (has_m || has_a).then_some((mul, add, mask))
}
enum FissionHit { Ballot(ElemTy), Prefix, Affine { elem_ty: ElemTy, mul: i64, add: i64, mask: i64 } }
fn classify_loop_fission(params: &[ScanTok], lp: &LoopDirect<'_>) -> Option<FissionHit> {
    let has_s = |ts: &[ScanTok], sy: &str| ts.iter().any(|t| t.is_sym(sy));
    let has_i = |ts: &[ScanTok], id: &str| ts.iter().any(|t| t.is_ident(id));
    let (body, is_u8) = (&lp.direct_body, has_i(params, "u8"));
    let has_exit = has_i(body, "break") || has_i(body, "return");
    if (lp.is_while && has_indexed_cmp(lp.header, "==") && !has_s(lp.header, "&"))
        || (has_exit && (has_indexed_cmp(body, "!=") || (is_u8 && has_s(body, "!="))))
        || (is_u8 && !has_s(body, "&") && has_indexed_cmp(body, "==") && has_i(body, "trailing_zeros"))
    { return Some(FissionHit::Prefix); }
    let ballot = has_s(body, "|=") && has_s(body, "<<") && has_s(body, "==");
    let has_meq = |t: &[ScanTok]| has_s(t, "&") && has_s(t, "==");
    let probe = (has_meq(body) || has_meq(lp.header))
        && (ballot || has_s(body, "[") || has_i(lp.header, "iter") || has_exit);
    if probe || (ballot && !is_u8) {
        return Some(FissionHit::Ballot(
            if has_i(params, "i32") && !has_i(params, "u32") { ElemTy::I32 } else { ElemTy::U32 },
        ));
    }
    let elem_ty = AFFINE_TYS.iter().find(|(k, _)| has_i(params, k)).map(|(_, t)| *t)?;
    if !has_exit {
        let (mul, add, mask) = extract_affine_constants(body, elem_ty)?;
        return Some(FissionHit::Affine { elem_ty, mul, add, mask });
    }
    None
}
pub fn prescribe_spec_fission(
    src: &str, profile: &CpuProfile,
) -> Result<Vec<FissionPrescription>, CompileError> {
    let compiled: BTreeSet<(String, usize)> = parse_file_with_diagnostics(src, &BTreeMap::new())?
        .into_iter().filter_map(|it| match it {
            ParsedSourceFn::Kernel { fn_line, kernel } => Some((kernel.name, fn_line.max(1))), _ => None,
        }).collect();
    let (toks, mut out) = (tokenize_rust_light(src), Vec::new());
    for func in &extract_source_fns(&toks) {
        if compiled.contains(&(func.name.clone(), func.line)) { continue; }
        let (mut loops, mut hits) = (Vec::new(), Vec::new());
        collect_loops_with_depth(func.body, 1, 0, &mut loops);
        for lp in &loops {
            let Some(hit) = classify_loop_fission(func.params, lp) else { continue; };
            let pat = match hit {
                FissionHit::Ballot(_) => FissionPattern::HorizontalBallot,
                FissionHit::Prefix => FissionPattern::EarlyBranch,
                FissionHit::Affine { .. } => FissionPattern::AffineMap,
            };
            if !hits.iter().any(|(_, p, _)| *p == pat) { hits.push((lp.line, pat, hit)); }
        }
        let multi = hits.len() > 1;
        for (line, pattern, hit) in hits {
            let (suf, rat) = FISSION_META[pattern as usize];
            let name = if multi { format!("{}_{suf}", func.name) } else { func.name.clone() };
            let (spec, ty) = match hit {
                FissionHit::Ballot(ty) => (KernelSpec::MaskedEqBallot { name, elem_ty: ty }, ty),
                FissionHit::Prefix => (KernelSpec::PrefixEqLen { name, elem_ty: ElemTy::U8 }, ElemTy::U8),
                FissionHit::Affine { elem_ty, mul, add, mask } =>
                    (KernelSpec::AffineMap { name, elem_ty, mul, add, mask }, elem_ty),
            };
            out.push(FissionPrescription {
                fn_name: func.name.clone(), line: line.max(1), pattern,
                entry_fn_name: spec_entry_fn_name(&spec, profile), optimal_lanes: profile.optimal_lanes(ty),
                replacement_rust: emit_spec_rust(&spec, profile)?, spec,
                profile: profile.name.clone(), rationale: rat.into(),
            });
        }
    }
    Ok(out)
}
fn schedule_with_remat(
    opt: &Kernel, budget: RegBudget,
) -> Result<(Kernel, crate::codegen::ScheduleReport), CompileError> {
    match schedule_and_verify(opt, budget) {
        Ok(s) => Ok((opt.clone(), s)),
        Err(CompileError::RegisterSpill { .. }) => {
            let r = remat_readonly_loads(opt, 4);
            Ok((r.clone(), schedule_and_verify(&r, budget)?))
        }
        Err(e) => Err(e),
    }
}
fn estimate_et_exec_cycles(kernel: &Kernel, cost: &KernelCost, profile: &CpuProfile) -> u64 {
    let base = match profile.simd {
        SimdTier::WasmSimd128 => compile_kernel_wasm(kernel, kernel_reg_budget(kernel, profile.reg_budget()))
            .map(|w| w.summary.total_insns as u64),
        SimdTier::Neon128 => direct_insns_preoptimized(kernel, &[1], profile, TargetIsa::Aarch64)
            .map(|insns| insns as u64),
        _ => direct_insns_preoptimized(kernel, &[1], profile, TargetIsa::X86_64)
            .map(|insns| insns as u64),
    }.unwrap_or(cost.total_latency);
    let raw = base.saturating_add((cost.divs_rems as u64).saturating_mul(12));
    (raw.saturating_mul(crate::covenant_calib::simd_tier_scale_q8(profile.simd)) >> 8).max(1)
}
type ShapeKey = (
    String,
    Vec<crate::ir::BufDecl>,
    Vec<crate::ir::IrOp>,
    Vec<crate::ir::OutputWrite>,
    Vec<Domain>,
);
const SHAPE_TPL_NAME: &str = "__zcc_tpl_k";
const SHAPE_CACHE_MASK: usize = 4095;
type ShapeSlot = Option<(ShapeKey, Result<CatalyzeKernelRow, CompileError>)>;
static GLOBAL_SHAPE_CACHE: std::sync::OnceLock<std::sync::RwLock<Vec<ShapeSlot>>> = std::sync::OnceLock::new();
fn catalyze_one_kernel_uncached(
    file: &str, fn_line: usize, lanes_tag: &[usize], kernel: Kernel, profile: &CpuProfile,
) -> Result<CatalyzeKernelRow, CompileError> {
    let _ = lanes_tag.len();
    let (original_cost, budget) = (kernel.live_cost(), profile.reg_budget());
    let (chosen, sched) = schedule_with_remat(&optimize_kernel(&kernel)?, budget)?;
    let (optimized_cost, optimized_rust) = (chosen.live_cost(), emit_rust(&chosen, &sched)?);
    let compiled = CompiledKernel {
        optimized: chosen.clone(), original_cost: original_cost.clone(),
        optimized_cost: optimized_cost.clone(), schedule: sched.clone(),
        rust_source: optimized_rust.clone(),
    };
    let ntf1_spec = verify_ntf1_airlock(&export_kernel_ntf1(&compiled))
        .map_err(|e| CompileError::BackendError(format!("ntf1 airlock: {e}")))?;
    let reparsed = parse_rust_kernel(&optimized_rust)?;
    let reparsed_cost = reparsed.live_cost();
    let putget_ok = schedule_with_remat(&reparsed, budget).is_ok()
        && reparsed_cost.total_latency <= optimized_cost.total_latency;
    let inputs = build_bench_inputs(&kernel, PARITY_BLOCKS, PARITY_SEED);
    let (c0, c1, c2) = (
        eval_primary_output_checksum(&kernel, &inputs, PARITY_BLOCKS)?.0,
        eval_primary_output_checksum(&chosen, &inputs, PARITY_BLOCKS)?.0,
        eval_primary_output_checksum(&reparsed, &inputs, PARITY_BLOCKS)?.0,
    );
    let spill_count = sched.peak_gprs.saturating_sub(budget.max_gprs)
        .saturating_add(sched.peak_vecs.saturating_sub(budget.max_vecs));
    Ok(CatalyzeKernelRow {
        file: file.into(), et_exec_cycles: estimate_et_exec_cycles(&chosen, &optimized_cost, profile),
        fn_name: chosen.name, line: fn_line.max(1), cpu_profile: profile.name.clone(),
        net_cycles_saved: (original_cost.total_latency as i64) - (optimized_cost.total_latency as i64),
        original_cost, optimized_cost, reparsed_cost,
        peak_gprs: sched.peak_gprs, max_gprs: budget.max_gprs,
        peak_vecs: sched.peak_vecs, vec_budget: budget.max_vecs,
        k_unroll: max_spill_free_k_unroll(sched.peak_vecs, budget.max_vecs),
        spill_count, zero_spills: spill_count == 0, putget_ok,
        checksum_orig: c0, checksum_opt: c1, checksum_reparsed: c2,
        bit_exact: c0 == c1 && c1 == c2, ntf1_spec, optimized_rust,
    })
}
fn catalyze_one_kernel_inner(
    file: &str, fn_line: usize, kernel: Kernel, profile: &CpuProfile,
) -> Result<CatalyzeKernelRow, CompileError> {
    use std::hash::{Hash, Hasher};
    let real_name = kernel.name.clone();
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    profile.name.hash(&mut hasher);
    kernel.bufs.hash(&mut hasher);
    kernel.nodes.hash(&mut hasher);
    kernel.outputs.hash(&mut hasher);
    kernel.proven_domains.hash(&mut hasher);
    let slot = (hasher.finish() as usize) & SHAPE_CACHE_MASK;
    let cache_lock = GLOBAL_SHAPE_CACHE.get_or_init(|| std::sync::RwLock::new(vec![None; SHAPE_CACHE_MASK + 1]));
    let cached = cache_lock.read().ok().and_then(|guard| {
        let (k, res) = guard.get(slot)?.as_ref()?;
        (k.0 == profile.name
            && k.1 == kernel.bufs
            && k.2 == kernel.nodes
            && k.3 == kernel.outputs
            && k.4 == kernel.proven_domains)
            .then(|| res.clone())
    });
    let tpl_res = match cached {
        Some(res) => res,
        None => {
            let key: ShapeKey = (
                profile.name.clone(), kernel.bufs.clone(), kernel.nodes.clone(),
                kernel.outputs.clone(), kernel.proven_domains.clone(),
            );
            let tpl = Kernel {
                name: SHAPE_TPL_NAME.into(), bufs: kernel.bufs, nodes: kernel.nodes,
                outputs: kernel.outputs, proven_domains: kernel.proven_domains,
            };
            let res = catalyze_one_kernel_uncached("", 1, &[fn_line], tpl, profile);
            if let Ok(mut guard) = cache_lock.write() {
                if let Some(entry) = guard.get_mut(slot) {
                    *entry = Some((key, res.clone()));
                }
            }
            res
        }
    };
    tpl_res.map(|mut row| {
        let safe_ntf = if crate::ntf1::SVO_BAN.contains(&real_name.to_ascii_lowercase().as_str()) {
            format!("fn_{real_name}")
        } else {
            real_name.clone()
        };
        row.file = file.into();
        row.line = fn_line.max(1);
        row.ntf1_spec = row.ntf1_spec.replace(SHAPE_TPL_NAME, &safe_ntf);
        row.optimized_rust = row.optimized_rust.replace(SHAPE_TPL_NAME, &real_name);
        row.fn_name = real_name;
        row
    })
}
fn catalyze_one_kernel(
    file: &str, fn_line: usize, kernel: Kernel, profile: &CpuProfile,
) -> Result<CatalyzeKernelRow, KernelBlocker> {
    let fn_name = kernel.name.clone();
    let (cur_l, opt_l) = kernel.bufs.iter().max_by_key(|b| b.lanes)
        .map_or((0, 0), |b| (usize::from(b.lanes), profile.optimal_lanes(b.elem_ty)));
    catalyze_one_kernel_inner(file, fn_line, kernel, profile).map_err(|err| {
        let (error_kind, reason, fix_hint) = classify_blocker(&err, &fn_name, cur_l, opt_l);
        KernelBlocker { fn_name, line: fn_line.max(1), error_kind, reason, fix_hint }
    })
}
#[derive(Clone, Debug, PartialEq, Eq)]
enum InferredKind { Scalar(&'static str), Slice { elem: &'static str, fixed_len: Option<usize> } }
type EnvMap = BTreeMap<String, InferredKind>;
type ConstMap = BTreeMap<String, u64>;
fn eval_const_u64(t: &ScanTok, cs: &ConstMap) -> Option<u64> {
    match &t.kind { TokKind::Int(v, _) => Some(*v), TokKind::Ident(s) => cs.get(s).copied(), _ => None }
}
fn collect_module_consts(toks: &[ScanTok]) -> ConstMap {
    let mut out = BTreeMap::new();
    for i in 0..toks.len().saturating_sub(5) {
        if !tok_id(toks, i, "const") || !tok_sym(toks, i + 2, ":") { continue; }
        let Some(n) = toks.get(i + 1).and_then(ScanTok::as_ident) else { continue; };
        let j = (i + 3..toks.len())
            .find(|&k| tok_sym(toks, k, "=") || tok_sym(toks, k, ";"))
            .unwrap_or(toks.len());
        if tok_sym(toks, j, "=") && tok_sym(toks, j + 2, ";") {
            if let Some(TokKind::Int(v, _)) = toks.get(j + 1).map(|t| &t.kind) { out.insert(n.into(), *v); }
        }
    }
    out
}
fn parse_type_spec(ty: &[ScanTok], cs: &ConstMap) -> Option<InferredKind> {
    let mut i = usize::from(tok_sym(ty, 0, "&"));
    if i == 1 {
        if ty.get(1).and_then(ScanTok::as_ident)
            .is_some_and(|s| s != "mut" && s != "Vec" && prim_name(s).is_none())
            && (tok_id(ty, 2, "mut") || tok_sym(ty, 2, "[")) { i += 1; }
        i += usize::from(tok_id(ty, i, "mut"));
    }
    let r = ty.get(i..)?;
    if tok_sym(r, 0, "[") {
        let elem = prim_name(r.get(1).and_then(ScanTok::as_ident)?)?;
        if tok_sym(r, 2, "]") { return Some(InferredKind::Slice { elem, fixed_len: None }); }
        if tok_sym(r, 2, ";") && tok_sym(r, 4, "]") {
            let fl = eval_const_u64(r.get(3)?, cs)? as usize;
            return Some(InferredKind::Slice { elem, fixed_len: Some(fl) });
        }
        return None;
    }
    if tok_id(r, 0, "Vec") && tok_sym(r, 1, "<") && tok_sym(r, 3, ">") {
        let elem = prim_name(r.get(2).and_then(ScanTok::as_ident)?)?;
        return Some(InferredKind::Slice { elem, fixed_len: None });
    }
    (r.len() == 1).then(|| prim_name(r.first()?.as_ident()?).map(InferredKind::Scalar)).flatten()
}
fn collect_param_env(ps: &[ScanTok], cs: &ConstMap) -> EnvMap {
    let (mut env, mut i) = (BTreeMap::new(), 0);
    while i < ps.len() {
        let (s0, mut ang) = (i, 0usize);
        while i < ps.len() && !(tok_sym(ps, i, ",") && ang == 0) {
            if tok_sym(ps, i, "<") { ang += 1; i += 1; }
            else if tok_sym(ps, i, ">") { ang = ang.saturating_sub(1); i += 1; }
            else { i = if ang == 0 { step_delim(ps, i) } else { i + 1 }; }
        }
        let seg = ps.get(s0..i).unwrap_or(&[]);
        if let Some(c) = seg.iter().position(|t| t.is_sym(":")) {
            let nt = if tok_id(seg, 0, "mut") { seg.get(1) } else { seg.first() };
            let ty_s = seg.get(c + 1..).unwrap_or(&[]);
            if let (Some(n), Some(k)) = (nt.and_then(ScanTok::as_ident), parse_type_spec(ty_s, cs)) {
                env.insert(n.into(), k);
            }
        }
        i += 1;
    }
    env
}
fn infer_rhs_kind(rhs: &[ScanTok], cs: &ConstMap, env: &EnvMap) -> Option<InferredKind> {
    let arr = if tok_id(rhs, 0, "vec") && tok_sym(rhs, 1, "!") && tok_sym(rhs, 2, "[") { Some(&rhs[2..]) }
        else if tok_sym(rhs, 0, "[") { Some(rhs) } else { None };
    if let Some(semi) = arr.and_then(|a| a.iter().position(|t| t.is_sym(";")).map(|s| (a, s))) {
        let (a, s) = semi;
        let fixed_len = a.get(s + 1).and_then(|t| eval_const_u64(t, cs)).map(|v| v as usize);
        let elem = match &a.get(1)?.kind {
            TokKind::Int(_, Some(p)) if prim_name(p).is_some() => *p,
            TokKind::Ident(id) => match env.get(id) { Some(InferredKind::Scalar(p)) => *p, _ => "" },
            _ => "",
        };
        return Some(InferredKind::Slice { elem, fixed_len });
    }
    if tok_id(rhs, 0, "Vec") && tok_sym(rhs, 1, "::") {
        return Some(InferredKind::Slice { elem: "", fixed_len: None });
    }
    if let Some(TokKind::Int(_, Some(s))) = rhs.first().map(|t| &t.kind) {
        if prim_name(s).is_some() { return Some(InferredKind::Scalar(s)); }
    }
    if rhs.len() >= 2 && rhs[rhs.len() - 2].is_ident("as") {
        return rhs[rhs.len() - 1].as_ident().and_then(prim_name).map(InferredKind::Scalar);
    }
    let id = rhs.first().and_then(ScanTok::as_ident)?;
    if tok_sym(rhs, 1, "[") {
        if let Some(InferredKind::Slice { elem, .. }) = env.get(id) {
            return (!elem.is_empty()).then_some(InferredKind::Scalar(elem));
        }
    }
    None
}
fn infer_local_env_before(pfx: &[ScanTok], cs: &ConstMap, env: &mut EnvMap) {
    let mut i = 0;
    while i + 2 < pfx.len() {
        let Some((j, n)) = let_binding(pfx, &[i], i) else { i += 1; continue; };
        let mut e = j + 1;
        while e < pfx.len() && !tok_sym(pfx, e, ";") { e = step_delim(pfx, e); }
        let st = pfx.get(j + 1..e).unwrap_or(&[]);
        let k = if tok_sym(st, 0, ":") {
            let eq = st.iter().position(|t| t.is_sym("=")).unwrap_or(st.len());
            parse_type_spec(st.get(1..eq).unwrap_or(&[]), cs)
        } else if tok_sym(st, 0, "=") {
            infer_rhs_kind(st.get(1..).unwrap_or(&[]), cs, env)
        } else {
            None
        };
        if let Some(k) = k { env.insert(n.into(), k); }
        i = e.saturating_add(1);
    }
}
fn infer_unknown_slice_elems(body: &[ScanTok], env: &mut EnvMap) {
    let mut s0 = 0;
    for idx in 0..=body.len() {
        if idx < body.len() && !tok_sym(body, idx, ";") { continue; }
        let st = body.get(s0..idx).unwrap_or(&[]);
        s0 = idx + 1;
        let Some(lhs) = st.first().and_then(ScanTok::as_ident) else { continue; };
        if !tok_sym(st, 1, "[") || !matches!(env.get(lhs), Some(InferredKind::Slice { elem: "", .. })) {
            continue;
        }
        let Some(rb) = match_delim(st, 1, "[", "]") else { continue; };
        if !st.get(rb + 1).is_some_and(is_assign_sym) { continue; }
        let found = st[rb + 2..].iter().find_map(|tok| match &tok.kind {
            TokKind::Ident(id) => match env.get(id) {
                Some(InferredKind::Slice { elem, .. }) if !elem.is_empty() => Some(*elem),
                Some(InferredKind::Scalar(p)) if *p != "usize" => Some(*p), _ => None,
            },
            TokKind::Int(_, Some(s)) if prim_name(s).is_some() && *s != "usize" => Some(*s), _ => None,
        });
        if let (Some(e), Some(InferredKind::Slice { elem, .. })) = (found, env.get_mut(lhs)) { *elem = e; }
    }
}
fn parse_const_for_header<'a>(hdr: &'a [ScanTok], cs: &ConstMap) -> Option<(&'a str, usize)> {
    if hdr.len() != 5 || !hdr[1].is_ident("in") || eval_const_u64(&hdr[2], cs) != Some(0) { return None; }
    let trip = if hdr[3].is_sym("..") { eval_const_u64(&hdr[4], cs)? }
        else if hdr[3].is_sym("..=") { eval_const_u64(&hdr[4], cs)?.checked_add(1)? }
        else { return None; };
    (1..=64).contains(&trip).then_some((hdr[0].as_ident()?, trip as usize))
}
fn render_tokens_rust(toks: &[ScanTok]) -> String {
    let mut out = String::with_capacity(toks.len() * 4);
    for (i, t) in toks.iter().enumerate() {
        if i > 0 && !(matches!(t.kind, TokKind::Sym(";" | "," | ")" | "]" | "[" | "." | "::" | ".."))
            || matches!(toks[i - 1].kind, TokKind::Sym("(" | "[" | "." | "::" | ".."))) { out.push(' '); }
        match &t.kind {
            TokKind::Ident(s) => out.push_str(s), TokKind::Sym(s) => out.push_str(s),
            TokKind::Int(v, Some(suf)) => { let _ = write!(out, "{v}{suf}"); }
            TokKind::Int(v, None) => { let _ = write!(out, "{v}"); }
        }
    }
    out
}
fn synthesize_sub_loop_source(
    fn_name: &str, lp: &LoopDirect<'_>, idx_name: &str, trip: usize,
    env: &EnvMap, fn_ovs: Option<&BTreeMap<String, Domain>>,
) -> Option<String> {
    let body = lp.raw_body;
    if body.is_empty() || body.iter().any(|t| matches!(t.kind, TokKind::Sym("!" | "?"))
        || t.as_ident().is_some_and(|id| word_in(EXTRACT_FORBID_IDENTS, id))) { return None; }
    let mut locals = BTreeSet::from([idx_name]);
    for i in 0..body.len() { if let Some((_, id)) = let_binding(body, &[i], i) { locals.insert(id); } }
    let (mut order, mut usage): (Vec<&str>, BTreeMap<&str, (bool, bool)>) = (Vec::new(), BTreeMap::new());
    for (i, tok) in body.iter().enumerate() {
        let Some(id) = tok.as_ident() else { continue; };
        if locals.contains(id) || word_in(RUST_KEYWORDS, id) || prim_name(id).is_some()
            || (i > 0 && (body[i - 1].is_sym(".") || body[i - 1].is_sym("::")))
            || tok_sym(body, i + 1, "::") || tok_sym(body, i + 1, "(") { continue; }
        if !usage.contains_key(id) { order.push(id); }
        let e = usage.entry(id).or_insert((false, false));
        if tok_sym(body, i + 1, "[") {
            e.0 = true;
            e.1 |= match_delim(body, i + 1, "[", "]")
                .and_then(|rb| body.get(rb + 1)).is_some_and(is_assign_sym);
        } else if body.get(i + 1).is_some_and(is_assign_sym) { return None; }
    }
    let (mut params, mut has_mut, mut used) = (Vec::new(), false, BTreeSet::new());
    for name in order {
        let (is_idx, is_wr) = usage[name];
        match env.get(name)? {
            InferredKind::Slice { elem, fixed_len } => {
                if elem.is_empty() || fixed_len.is_some_and(|fl| fl < trip) { return None; }
                let m = if is_wr { has_mut = true; "&mut " } else { "&" };
                params.push(format!("{name}: {m}[{elem}; {trip}]"));
            }
            InferredKind::Scalar(p) if !is_idx && !is_wr => params.push(format!("{name}: {p}")),
            InferredKind::Scalar(_) => return None,
        }
        used.insert(name);
    }
    if !has_mut { return None; }
    let mut s = String::new();
    if let Some(ds) = fn_ovs {
        for (p, d) in ds.iter().filter(|(p, _)| used.contains(p.as_str())) {
            let _ = writeln!(s, "/// @domain {p}: {}..={}", d.lo, d.hi);
        }
    }
    let _ = writeln!(s, "pub fn {fn_name}__loop_L{}({}) {{ for {idx_name} in 0..{trip}usize {{ {} }} }}",
        lp.line, params.join(", "), render_tokens_rust(body));
    Some(s)
}
fn try_extract_inner_loop_kernels(
    file: &str, toks: &[ScanTok], source_fns: &[SourceFn<'_>], compiled_pairs: &BTreeSet<(String, usize)>,
    profile: &CpuProfile, ovs: &BTreeMap<String, BTreeMap<String, Domain>>,
    kernels: &mut Vec<CatalyzeKernelRow>,
) {
    let cs = collect_module_consts(toks);
    for func in source_fns {
        if compiled_pairs.contains(&(func.name.clone(), func.line)) || is_host_shell_fn(file, func) {
            continue;
        }
        let mut loops = Vec::new();
        collect_loops_with_depth(func.body, 1, 0, &mut loops);
        if loops.is_empty() { continue; }
        let base_env = collect_param_env(func.params, &cs);
        for lp in loops.iter().filter(|l| !l.is_while && !l.is_unbounded && !l.has_nested) {
            let Some((idx_n, trip)) = parse_const_for_header(lp.header, &cs) else { continue; };
            let mut env = base_env.clone();
            infer_local_env_before(func.body.get(..lp.start_idx).unwrap_or(&[]), &cs, &mut env);
            infer_unknown_slice_elems(lp.raw_body, &mut env);
            let Some(src) = synthesize_sub_loop_source(&func.name, lp, idx_n, trip, &env, ovs.get(&func.name))
            else { continue; };
            if let Ok(r) = parse_rust_kernel(&src).ok()
                .and_then(|k| catalyze_one_kernel(file, lp.line, k, profile).ok()).ok_or(())
            {
                if r.spill_count == 0 && r.bit_exact { kernels.push(r); }
            }
        }
    }
}
fn scan_toks_to_fe(stoks: &[ScanTok], scratch: &[usize]) -> (Vec<Tok>, Vec<usize>) {
    let _ = scratch.len();
    let (mut ts, mut ls) = (Vec::with_capacity(stoks.len()), Vec::with_capacity(stoks.len()));
    for st in stoks {
        let tk = match &st.kind {
            TokKind::Ident(s) => Tok::Id(s.clone()),
            TokKind::Sym(s) => Tok::Sy((*s).into()),
            TokKind::Int(v, _) => Tok::Int(i64::try_from(*v).unwrap_or(i64::MAX), None),
        };
        ts.push(tk);
        ls.push(st.line);
    }
    (ts, ls)
}
fn discharge_certified_kernel(orig: &Kernel, scratch: &[usize]) -> Kernel {
    use crate::ir::{CmpKind, Op};
    let _ = scratch.len();
    let mut out = Kernel {
        name: orig.name.clone(), bufs: orig.bufs.clone(),
        nodes: Vec::with_capacity(orig.nodes.len() * 2),
        outputs: Vec::with_capacity(orig.outputs.len()),
        proven_domains: Vec::with_capacity(orig.nodes.len() * 2),
    };
    let mut id_map = vec![0usize; orig.nodes.len()];
    for (old_id, &op) in orig.nodes.iter().enumerate() {
        let mapped = op.map_ids(|k| id_map.get(k).copied().unwrap_or(0));
        let new_id = match mapped {
            Op::Div(a, b) | Op::Rem(a, b) => {
                let is_rem = matches!(mapped, Op::Rem(..));
                let one = out.push(Op::Const(1));
                out.proven_domains.push(Domain::exact(1));
                let mask = out.push(Op::Const(0x3FFF_FFFF));
                out.proven_domains.push(Domain::exact(0x3FFF_FFFF));
                let bm1 = out.push(Op::Sub(b, one));
                out.proven_domains.push(Domain::top());
                let band = out.push(Op::BitAnd(bm1, mask));
                out.proven_domains.push(Domain::range(0, 0x3FFF_FFFF));
                let sb = out.push(Op::Add(band, one));
                out.proven_domains.push(Domain::range(1, 0x4000_0000));
                out.push(if is_rem { Op::Rem(a, sb) } else { Op::Div(a, sb) })
            }
            Op::BoundsCheck { idx, limit } if limit > 0 => {
                let z = out.push(Op::Const(0));
                out.proven_domains.push(Domain::exact(0));
                let hi = out.push(Op::Const(limit - 1));
                out.proven_domains.push(Domain::exact(limit - 1));
                let clt = out.push(Op::Cmp(CmpKind::Lt, idx, z));
                out.proven_domains.push(Domain::range(0, 1));
                let nneg = out.push(Op::Select { cond: clt, t_val: z, f_val: idx });
                out.proven_domains.push(Domain::range(0, i64::MAX));
                let cgt = out.push(Op::Cmp(CmpKind::Gt, nneg, hi));
                out.proven_domains.push(Domain::range(0, 1));
                out.push(Op::Select { cond: cgt, t_val: hi, f_val: nneg })
            }
            other => out.push(other),
        };
        let pdom = orig.proven_domains.get(old_id).copied().unwrap_or_else(Domain::top);
        out.proven_domains.push(pdom);
        id_map[old_id] = new_id;
    }
    for o in &orig.outputs {
        out.add_output(o.buf, o.lane, id_map.get(o.val).copied().unwrap_or(0));
    }
    out
}
fn cert_matches_fn(
    file: &str, scratch: &[usize], fn_name: &str, fn_line: usize, fn_end: usize, certs: &[CheckProofCert],
) -> bool {
    let _ = scratch.len();
    if certs.is_empty() {
        return false;
    }
    let fbase = Path::new(file).file_name().and_then(|s| s.to_str());
    certs.iter().any(|c| {
        let file_ok = c.file.is_empty()
            || c.file == file
            || c.file.ends_with(&format!("/{file}"))
            || file.ends_with(&format!("/{}", c.file))
            || Path::new(&c.file).file_name().and_then(|s| s.to_str()) == fbase;
        let name_ok = c.fn_name == fn_name
            || c.fn_name.ends_with(&format!("::{fn_name}"))
            || (c.line != 0 && (fn_line..=fn_end).contains(&c.line)
                && c.fn_name.starts_with(&format!("{fn_name}__")));
        file_ok && name_ok
    })
}
fn lower_mono_pending(
    file: &str, scratch: &[usize], source_fns: &[SourceFn<'_>],
    pending: Vec<(usize, Option<usize>, bool, MonoItemCtx)>,
    profile: &CpuProfile, certs: &[CheckProofCert], compiled_pairs: &mut BTreeSet<(String, usize)>,
    kernels: &mut Vec<CatalyzeKernelRow>, blockers: &mut Vec<KernelBlocker>, skipped: &mut usize,
) {
    let _ = scratch.len();
    let drop_blk = |blks: &mut Vec<KernelBlocker>, fname: &str, el: usize| -> bool {
        if let Some(pos) = blks.iter().position(|b| b.fn_name == fname && b.line == el) {
            blks.remove(pos);
            true
        } else {
            false
        }
    };
    for (fn_line, blk_err_line, blk_was_hazard, mc) in pending {
        if compiled_pairs.contains(&(mc.plan.fn_name.clone(), fn_line)) {
            continue;
        }
        let Some(func) = source_fns.iter()
            .find(|f| f.name == mc.plan.fn_name && f.line == fn_line)
            .or_else(|| source_fns.iter().filter(|f| f.name == mc.plan.fn_name && f.line.abs_diff(fn_line) <= 3)
                .min_by_key(|f| f.line.abs_diff(fn_line)))
        else { continue; };
        if is_host_shell_fn(file, func) {
            continue;
        }
        let f_end = func.body.last().map_or(func.line, |t| t.line).max(func.line);
        let has_cert = cert_matches_fn(file, &[fn_line], &func.name, func.line, f_end, certs);
        let fn_body_fe = mc.toks.get(mc.plan.body_pos..).unwrap_or(&[]);
        let fn_lines_fe = mc.lines.get(mc.plan.body_pos..).unwrap_or(&[]);
        let has_wide_int = fn_body_fe.iter().any(|t| matches!(
            crate::rust_fe::id_s(Some(t)),
            Some("u128" | "i128")
        ));
        if blk_was_hazard && !has_cert && !has_wide_int {
            continue;
        }
        let has_iter_comb = blk_err_line.is_some() && fn_body_fe.iter().any(|t| matches!(
            crate::rust_fe::id_s(Some(t)),
            Some("iter" | "iter_mut" | "zip" | "to_le_bytes" | "extend_from_slice" | "get")
        ));
        let calls_uncompiled_local = (0..func.body.len()).any(|i| {
            direct_call_ident(func.body, i, &func.name).is_some_and(|callee| {
                source_fns.iter().any(|sf| sf.name == callee && !is_host_shell_fn(file, sf))
                    && !compiled_pairs.iter().any(|(cn, _)| cn == callee)
            })
        });
        let allow_scalar_helper = blk_err_line.is_some()
            && !mc.plan.has_loops
            && !mc.plan.has_await
            && !calls_uncompiled_local;
        if !has_cert && !has_wide_int && !mc.plan.has_poly_or_adt && !allow_scalar_helper && !has_iter_comb {
            continue;
        }
        let local_consts: std::borrow::Cow<'_, BTreeMap<String, i64>> = if mc.plan.const_bindings.is_empty() {
            std::borrow::Cow::Borrowed(&mc.consts)
        } else {
            let mut m = (*mc.consts).clone();
            for (ck, cv) in &mc.plan.const_bindings {
                m.insert(ck.clone(), *cv);
            }
            std::borrow::Cow::Owned(m)
        };
        let fn_nz = crate::poll_mealy::collect_nonzero_guards(fn_body_fe, &[fn_line], &local_consts);
        if !mc.plan.has_loops && !mc.plan.has_await {
            match crate::poll_mealy::lower_mealy_segment_kernel(
                &func.name, fn_body_fe, &local_consts, &mc.plan.arr_caps, Some(&fn_nz), has_cert, 0,
            ) {
                Ok(k) => match catalyze_one_kernel(file, func.line, k, profile) {
                    Ok(row) if row.spill_count == 0 && row.bit_exact => {
                        if let Some(el) = blk_err_line {
                            let _ = drop_blk(blockers, &func.name, el);
                        } else {
                            *skipped = skipped.saturating_sub(1);
                        }
                        compiled_pairs.insert((row.fn_name.clone(), row.line));
                        kernels.push(row);
                    }
                    Ok(_) => {}
                    Err(b) => {
                        if let Some(el) = blk_err_line {
                            let _ = drop_blk(blockers, &func.name, el);
                        } else {
                            *skipped = skipped.saturating_sub(1);
                        }
                        blockers.push(b);
                    }
                },
                Err((epos, herr)) => {
                    let eln = fn_lines_fe.get(epos).copied().unwrap_or(func.line).max(1);
                    let (error_kind, reason, fix_hint) = classify_blocker(&herr, &func.name, 0, 0);
                    if let Some(el) = blk_err_line {
                        let _ = drop_blk(blockers, &func.name, el);
                    } else {
                        *skipped = skipped.saturating_sub(1);
                    }
                    blockers.push(KernelBlocker { fn_name: func.name.clone(), line: eln, error_kind, reason, fix_hint });
                }
            }
            continue;
        }
        let prefix = format!("{}__loop_L", func.name);
        let mut seen_loops: BTreeSet<usize> = kernels.iter()
            .filter_map(|r| r.fn_name.strip_prefix(&prefix)?.parse::<usize>().ok())
            .filter(|&ln| (func.line..=f_end).contains(&ln))
            .collect();
        let mut loops = Vec::new();
        collect_loops_with_depth(func.body, 1, 0, &mut loops);
        let mut sub_rows = Vec::new();
        let mut hazard_blk: Option<KernelBlocker> = None;
        for lp in &loops {
            let mut combined = Vec::with_capacity(lp.header.len() + lp.direct_body.len());
            combined.extend_from_slice(lp.header);
            combined.extend_from_slice(&lp.direct_body);
            let (ltoks, llines) = scan_toks_to_fe(&combined, &[lp.line]);
            let sub_name = format!("{}__loop_L{}", func.name, lp.line);
            match crate::poll_mealy::lower_mealy_segment_kernel(
                &sub_name, &ltoks, &local_consts, &mc.plan.arr_caps, Some(&fn_nz), has_cert, lp.depth,
            ) {
                Ok(k) => {
                    if seen_loops.insert(lp.line) {
                        match catalyze_one_kernel(file, lp.line, k, profile) {
                            Ok(r) if r.spill_count == 0 && r.bit_exact => sub_rows.push(r),
                            Ok(_) => {}
                            Err(b) => { hazard_blk = Some(b); break; }
                        }
                    }
                }
                Err((epos, herr)) => {
                    let eln = llines.get(epos).copied().unwrap_or(lp.line).max(1);
                    let (error_kind, reason, fix_hint) = classify_blocker(&herr, &func.name, 0, 0);
                    hazard_blk = Some(KernelBlocker { fn_name: func.name.clone(), line: eln, error_kind, reason, fix_hint });
                    break;
                }
            }
        }
        if hazard_blk.is_none() {
            let top_dir = strip_nested_loops(func.body);
            let want_poll = mc.plan.is_async || mc.plan.has_await
                || (!top_dir.is_empty() && scan_body_metrics_at(&top_dir, 0).op_mass > 0);
            if want_poll && !top_dir.is_empty() {
                let segs = poll_segments_scan(&top_dir, &[func.line], func.line);
                let mut seen_polls = BTreeSet::new();
                for (tag_idx, (sln, stoks)) in segs.into_iter().enumerate() {
                    let (ptoks, plines) = scan_toks_to_fe(stoks, &[sln]);
                    let sub_name = format!("{}__poll_L{}", func.name, sln);
                    match crate::poll_mealy::lower_mealy_segment_kernel(
                        &sub_name, &ptoks, &local_consts, &mc.plan.arr_caps, Some(&fn_nz), has_cert, (tag_idx as u32) + 1,
                    ) {
                        Ok(k) => {
                            if seen_polls.insert(sln) {
                                match catalyze_one_kernel(file, sln, k, profile) {
                                    Ok(r) if r.spill_count == 0 && r.bit_exact => sub_rows.push(r),
                                    Ok(_) => {}
                                    Err(b) => { hazard_blk = Some(b); break; }
                                }
                            }
                        }
                        Err((epos, herr)) => {
                            let eln = plines.get(epos).copied().unwrap_or(sln).max(1);
                            let (error_kind, reason, fix_hint) = classify_blocker(&herr, &func.name, 0, 0);
                            hazard_blk = Some(KernelBlocker {
                                fn_name: func.name.clone(), line: eln, error_kind, reason, fix_hint,
                            });
                            break;
                        }
                    }
                }
            }
        }
        if let Some(mut b) = hazard_blk {
            b.fn_name = func.name.clone();
            if let Some(el) = blk_err_line {
                let _ = drop_blk(blockers, &func.name, el);
            } else {
                *skipped = skipped.saturating_sub(1);
            }
            blockers.push(b);
        } else if !sub_rows.is_empty() {
            if let Some(el) = blk_err_line {
                if drop_blk(blockers, &func.name, el) {
                    *skipped += 1;
                }
            }
            kernels.extend(sub_rows);
        }
    }
}
pub fn catalyze_rust_source_with_certs(
    file: &str, src: &str, profile: &CpuProfile, ovs: &BTreeMap<String, BTreeMap<String, Domain>>,
    certs: &[CheckProofCert],
) -> Result<CatalyzeSourceReport, CompileError> {
    let _ = std::env::var_os("ZERO_ORACLE_DEPTH");
    let parsed = match parse_file_with_diagnostics(src, ovs) {
        Ok(items) => items,
        Err(err) => {
            let (error_kind, reason, fix_hint) = classify_blocker(&err, file, 0, 0);
            return Ok(CatalyzeSourceReport {
                file: file.into(), cpu_profile: profile.name.clone(), vec_budget: profile.vec_regs,
                functions_seen: 1, kernels: Vec::new(), skipped_non_candidates: 0, lowering_mass_permille: 0,
                core_mass: CoreMassReport::default(),
                blockers: vec![KernelBlocker {
                    fn_name: "<module>".into(), line: 1, error_kind, reason, fix_hint,
                }],
            });
        }
    };
    let toks = tokenize_rust_light(src);
    let source_fns = extract_source_fns(&toks);
    let (functions_seen, mut kernels, mut blockers, mut skipped) = (parsed.len(), Vec::new(), Vec::new(), 0);
    let mut compiled_pairs = BTreeSet::new();
    let mut pending_mono: Vec<(usize, Option<usize>, bool, MonoItemCtx)> = Vec::new();
    for item in parsed {
        match item {
            ParsedSourceFn::Kernel { fn_line, kernel } => {
                let cert_backup = (!certs.is_empty()).then(|| kernel.clone());
                match catalyze_one_kernel(file, fn_line, kernel, profile) {
                    Ok(row) => { compiled_pairs.insert((row.fn_name.clone(), row.line)); kernels.push(row); }
                    Err(b) => {
                        let arith_blk = matches!(
                            b.error_kind,
                            BlockerErrorKind::DivByZero | BlockerErrorKind::InvalidShift | BlockerErrorKind::OutOfBounds
                        );
                        let retry = cert_backup.filter(|k| {
                            arith_blk && cert_matches_fn(file, &[fn_line], &k.name, fn_line, fn_line + 256, certs)
                        });
                        if let Some(orig_k) = retry {
                            let safe_k = discharge_certified_kernel(&orig_k, &[fn_line]);
                            match catalyze_one_kernel(file, fn_line, safe_k, profile) {
                                Ok(row) => {
                                    compiled_pairs.insert((row.fn_name.clone(), row.line));
                                    kernels.push(row);
                                }
                                Err(b2) => blockers.push(b2),
                            }
                        } else {
                            blockers.push(b);
                        }
                    }
                }
            }
            ParsedSourceFn::Blocked { fn_name, fn_line, err_line, token, err, mono } => {
                let enc = source_fns.iter().filter(|f| f.name == fn_name && f.line <= err_line)
                    .max_by_key(|f| f.line).or_else(|| source_fns.iter().find(|f| f.name == fn_name));
                if enc.is_some_and(|f| is_host_shell_fn(file, f)) { skipped += 1; } else {
                    let el = err_line.max(1);
                    let was_haz = !matches!(err, CompileError::ParseError(_));
                    if let Some(mc) = mono { pending_mono.push((fn_line, Some(el), was_haz, mc)); }
                    let (error_kind, reason, fix_hint) = classify_blocker(&err, &token, 0, 0);
                    blockers.push(KernelBlocker {
                        fn_name, line: el, error_kind, reason, fix_hint,
                    });
                }
            }
            ParsedSourceFn::NonCandidate { fn_line, mono } => {
                skipped += 1;
                if let Some(mc) = mono { pending_mono.push((fn_line, None, false, mc)); }
            }
        }
    }
    try_extract_inner_loop_kernels(file, &toks, &source_fns, &compiled_pairs, profile, ovs, &mut kernels);
    lower_mono_pending(
        file, &[functions_seen], &source_fns, pending_mono, profile, certs, &mut compiled_pairs,
        &mut kernels, &mut blockers, &mut skipped,
    );
    for b in &mut blockers {
        let Some(f) = source_fns.iter().filter(|sf| sf.name == b.fn_name && sf.line <= b.line)
            .max_by_key(|sf| sf.line)
            .or_else(|| source_fns.iter().find(|sf| sf.name == b.fn_name))
        else { continue; };
        if b.line > f.line { continue; }
        let body = f.body;
        let found = match b.error_kind {
            BlockerErrorKind::DivByZero => {
                let is_div = |i: usize| -> (bool, bool) {
                    let t = &body[i];
                    if t.is_sym("/") || t.is_sym("%") || t.is_sym("/=") || t.is_sym("%=") {
                        let cp = matches!(body.get(i + 1).map(|x| &x.kind), Some(TokKind::Int(v, _)) if *v > 0);
                        return (true, !cp);
                    }
                    let dm = i > 0 && body[i - 1].is_sym(".") && matches!(
                        t.as_ident(),
                        Some("div_euclid" | "rem_euclid" | "div_ceil" | "wrapping_div" | "wrapping_rem")
                    );
                    if dm {
                        let cp = tok_sym(body, i + 1, "(")
                            && matches!(body.get(i + 2).map(|x| &x.kind), Some(TokKind::Int(v, _)) if *v > 0)
                            && tok_sym(body, i + 3, ")");
                        return (true, !cp);
                    }
                    (false, false)
                };
                (0..body.len()).find(|&i| is_div(i).1)
                    .or_else(|| (0..body.len()).find(|&i| is_div(i).0))
                    .map(|i| body[i].line)
            }
            BlockerErrorKind::StatefulLoop | BlockerErrorKind::RegisterSpill => {
                let want_wl = b.error_kind == BlockerErrorKind::StatefulLoop && !b.reason.contains("for bounds");
                let wl = want_wl.then(|| {
                    body.iter().find(|t| t.is_ident("while") || t.is_ident("loop")).map(|t| t.line)
                }).flatten();
                wl.or_else(|| body.iter().find(|t| is_loop_kw(t)).map(|t| t.line))
            }
            BlockerErrorKind::InvalidShift => body.iter().enumerate().find_map(|(i, t)| {
                let sh = t.is_sym("<<") || t.is_sym(">>") || t.is_sym("<<=") || t.is_sym(">>=")
                    || (i > 0 && body[i - 1].is_sym(".")
                        && matches!(t.as_ident(), Some("wrapping_shl" | "wrapping_shr")));
                sh.then_some(t.line)
            }),
            BlockerErrorKind::OutOfBounds => (0..body.len()).find_map(|i| {
                let t = &body[i];
                let r_idx = t.is_sym("[") && match_delim(body, i, "[", "]")
                    .is_none_or(|rb| !body.get(rb + 1).is_some_and(is_assign_sym));
                (r_idx || t.is_ident("assert")).then_some(t.line)
            }).or_else(|| body.iter().find(|t| t.is_sym("[")).map(|t| t.line)),
            BlockerErrorKind::UnsupportedIR => b.reason.strip_prefix("parse_rust_kernel rejected `")
                .and_then(|s| s.split_once('`')).map(|(tok, _)| tok)
                .filter(|tok| !tok.is_empty() && !tok.starts_with('<'))
                .and_then(|tok| {
                    let hit = |t: &ScanTok| t.is_ident(tok) || t.is_sym(tok)
                        || matches!(t.kind, TokKind::Int(v, _) if tok.parse::<u64>() == Ok(v));
                    let on_fn = f.params.iter().chain(f.ret_ty).chain(body).any(|t| t.line == f.line && hit(t));
                    if on_fn { Some(f.line) } else {
                        f.params.iter().chain(f.ret_ty).chain(body).find(|t| hit(t)).map(|t| t.line)
                    }
                }),
        };
        if let Some(ln) = found { b.line = ln.max(1); }
    }
    let mut rep = CatalyzeSourceReport {
        file: file.into(), cpu_profile: profile.name.clone(), vec_budget: profile.vec_regs,
        functions_seen, kernels, blockers, skipped_non_candidates: skipped, lowering_mass_permille: 0,
        core_mass: CoreMassReport::default(),
    };
    let (low_m, core_m) = accumulate_mass_fns(file, &source_fns, &rep);
    (rep.lowering_mass_permille, rep.core_mass) = (low_m.lowering_mass_permille, core_m);
    Ok(rep)
}
pub fn catalyze_rust_source_with_domains(
    file: &str, src: &str, profile: &CpuProfile, ovs: &BTreeMap<String, BTreeMap<String, Domain>>,
) -> Result<CatalyzeSourceReport, CompileError> {
    catalyze_rust_source_with_certs(file, src, profile, ovs, &[])
}
pub fn catalyze_rust_source(
    file: &str, src: &str, profile: &CpuProfile,
) -> Result<CatalyzeSourceReport, CompileError> {
    catalyze_rust_source_with_certs(file, src, profile, &BTreeMap::new(), &[])
}
fn catalyze_one_file(
    root: &Path, tag: &[usize], file: &Path, profile: &CpuProfile,
    ovs: &BTreeMap<String, BTreeMap<String, Domain>>, certs: &[CheckProofCert],
) -> Result<Option<CatalyzeSourceReport>, CompileError> {
    let _ = tag.len();
    let Some(src) = fs::metadata(file).ok().filter(|m| m.len() <= 2 * 1024 * 1024)
        .and_then(|_| fs::read_to_string(file).ok()) else { return Ok(None); };
    let rel = file.strip_prefix(root).unwrap_or(file).display().to_string();
    let label = if rel.is_empty() { file.display().to_string() } else { rel };
    catalyze_rust_source_with_certs(&label, &src, profile, ovs, certs).map(Some)
}
pub fn catalyze_path_with_certs(
    path: &Path, profile: &CpuProfile, ovs: &BTreeMap<String, BTreeMap<String, Domain>>,
    certs: &[CheckProofCert],
) -> Result<Vec<CatalyzeSourceReport>, CompileError> {
    let mut files = Vec::new();
    collect_rs(path, &mut files)?;
    if files.len() <= 1 {
        return files.iter().filter_map(|f| catalyze_one_file(path, &[1], f, profile, ovs, certs).transpose()).collect();
    }
    let mut order: Vec<(usize, u64)> = files.iter().enumerate()
        .map(|(i, p)| (i, fs::metadata(p).map_or(0, |m| m.len())))
        .collect();
    order.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let workers = std::thread::available_parallelism().map_or(4, usize::from).min(24).min(order.len());
    let mut indexed: Vec<(usize, CatalyzeSourceReport)> = Vec::with_capacity(order.len());
    std::thread::scope(|s| -> Result<(), CompileError> {
        let handles: Vec<_> = (0..workers).map(|_| s.spawn(|| {
            let mut local = Vec::new();
            for step in 0..order.len() {
                let pos = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if pos >= order.len() || step >= order.len() { break; }
                let orig_idx = order[pos].0;
                if let Some(r) = catalyze_one_file(path, &[orig_idx], &files[orig_idx], profile, ovs, certs)? {
                    local.push((orig_idx, r));
                }
            }
            Ok::<_, CompileError>(local)
        })).collect();
        for h in handles {
            let part = h.join().map_err(|_| CompileError::BackendError("catalyze worker panic".into()))??;
            indexed.extend(part);
        }
        Ok(())
    })?;
    indexed.sort_by_key(|(i, _)| *i);
    Ok(indexed.into_iter().map(|(_, r)| r).collect())
}
pub fn catalyze_path(
    path: &Path, profile: &CpuProfile, ovs: &BTreeMap<String, BTreeMap<String, Domain>>,
) -> Result<Vec<CatalyzeSourceReport>, CompileError> {
    catalyze_path_with_certs(path, profile, ovs, &[])
}
pub fn build_crate_report(
    root: &Path, cpu: &str, reports: &[CatalyzeSourceReport], elapsed_ms: f64,
) -> CatalyzeCrateReport {
    let (mut compiled, mut blockers, mut skipped_count) = (Vec::new(), Vec::new(), 0usize);
    let (mut cf, mut hsf, mut ext, mut del) = (0usize, 0usize, 0usize, 0usize);
    let (mut cov_op, mut tot_op) = (0u64, 0u64);
    for r in reports {
        let cm = &r.core_mass;
        cf = cf.saturating_add(cm.core_fns);
        hsf = hsf.saturating_add(cm.host_shell_fns);
        ext = ext.saturating_add(cm.extracted_sub_loops);
        del = del.saturating_add(cm.delegated_fns);
        cov_op = cov_op.saturating_add(cm.covered_op_mass);
        tot_op = tot_op.saturating_add(cm.total_core_op_mass);
        skipped_count = skipped_count.saturating_add(r.skipped_non_candidates);
        compiled.extend(r.kernels.iter().map(|row| CompiledKernelEntry {
            fn_name: row.fn_name.clone(), file: row.file.clone(), line: row.line,
            et_exec_cycles: row.et_exec_cycles, spill_count: row.spill_count,
            reg_pressure: RegPressure {
                peak_gprs: row.peak_gprs, max_gprs: row.max_gprs,
                peak_vecs: row.peak_vecs, max_vecs: row.vec_budget,
            },
        }));
        blockers.extend(r.blockers.iter().map(|b| BlockerEntry {
            fn_name: b.fn_name.clone(), file: r.file.clone(), line: b.line,
            error_kind: b.error_kind, detail: b.reason.clone(), fix_hint: b.fix_hint.clone(),
        }));
    }
    compiled.sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)).then(a.fn_name.cmp(&b.fn_name)));
    blockers.sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)).then(a.fn_name.cmp(&b.fn_name)));
    let (cc, bc) = (compiled.len(), blockers.len());
    CatalyzeCrateReport {
        schema: CATALYZE_SCHEMA_V1, root: root.display().to_string(), cpu: cpu.into(),
        elapsed_ms: if elapsed_ms.is_finite() && elapsed_ms >= 0.0 { elapsed_ms } else { 0.0 },
        compiled, blockers,
        summary: CatalyzeSummary {
            total_fns: cc.saturating_add(bc).saturating_add(skipped_count),
            compiled_count: cc, blocker_count: bc, skipped_count,
            lowering_mass_permille: permille_ratio(cc, cc.saturating_add(bc)),
            core_fns: cf, host_shell_fns: hsf, extracted_sub_loops: ext, delegated_fns: del,
            covered_op_mass: cov_op, total_core_op_mass: tot_op,
            core_lowering_mass_permille: scaled_permille(cov_op, tot_op),
        },
    }
}
pub fn catalyze_crate_with_certs(
    root: &Path, profile: &CpuProfile, ovs: &BTreeMap<String, BTreeMap<String, Domain>>,
    certs: &[CheckProofCert],
) -> io::Result<CatalyzeCrateReport> {
    let _ = std::env::var_os("ZERO_ORACLE_DEPTH");
    let (t0, meta) = (Instant::now(), fs::metadata(root)?);
    if meta.is_file() { let _ = fs::read_to_string(root)?; }
    else if meta.is_dir() { let _ = fs::read_dir(root)?; }
    else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput, format!("unsupported path '{}'", root.display()),
        ));
    }
    let reports = catalyze_path_with_certs(root, profile, ovs, certs)
        .map_err(|e| io::Error::other(e.to_string()))?;
    Ok(build_crate_report(root, &profile.name, &reports, t0.elapsed().as_secs_f64() * 1000.0))
}
pub fn catalyze_crate_with_domains(
    root: &Path, profile: &CpuProfile, ovs: &BTreeMap<String, BTreeMap<String, Domain>>,
) -> io::Result<CatalyzeCrateReport> {
    catalyze_crate_with_certs(root, profile, ovs, &[])
}
pub fn catalyze_crate(root: &Path, cpu: &str) -> io::Result<CatalyzeCrateReport> {
    let prof = resolve_cpu_profile((!cpu.trim().is_empty()).then_some(cpu), None)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
    catalyze_crate_with_certs(root, &prof, &BTreeMap::new(), &[])
}
pub fn format_catalyze_markdown(rep: &CatalyzeCrateReport) -> String {
    let push_md_cell = |out: &mut String, text: &str| {
        for ch in text.chars() {
            match ch {
                '|' => out.push_str("\\|"),
                '\\' => out.push_str("\\\\"),
                '\n' | '\r' | '\t' => out.push(' '),
                c if (0x20..0x7F).contains(&(c as u32)) => out.push(c),
                _ => out.push('?'),
            }
        }
    };
    let ms = if rep.elapsed_ms.is_finite() && rep.elapsed_ms >= 0.0 { rep.elapsed_ms } else { 0.0 };
    let spills: usize = rep.compiled.iter().map(|c| c.spill_count).sum();
    let s = &rep.summary;
    let mut out = String::with_capacity(256 + rep.blockers.len().min(32) * 120);
    out.push_str("# zero-cc Catalyze Report\n\n");
    out.push_str(
        "| Root | CPU | Elapsed_ms | Core_Permille | Count_Permille | Compiled | Blockers | HostShell | Spills |\n\
         | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n| ",
    );
    push_md_cell(&mut out, &rep.root);
    out.push_str(" | ");
    push_md_cell(&mut out, &rep.cpu);
    let _ = writeln!(
        out,
        " | {ms:.3} | {} | {} | {} | {} | {} | {spills} |",
        s.core_lowering_mass_permille, s.lowering_mass_permille,
        s.compiled_count, s.blocker_count, s.host_shell_fns,
    );
    if !rep.blockers.is_empty() {
        out.push_str(
            "\n## Blockers\n\n\
             | Location | Fn | Kind | Detail | Fix |\n\
             | :--- | :--- | :--- | :--- | :--- |\n",
        );
        for b in &rep.blockers {
            out.push_str("| ");
            push_md_cell(&mut out, &b.file);
            let _ = write!(out, ":{} | ", b.line);
            push_md_cell(&mut out, &b.fn_name);
            let _ = write!(out, " | {} | ", b.error_kind.as_str());
            push_md_cell(&mut out, &b.detail);
            out.push_str(" | ");
            push_md_cell(&mut out, &b.fix_hint);
            out.push_str(" |\n");
        }
    }
    out
}
fn push_jkv(out: &mut String, prefix: &str, key: &str, val: &str) {
    let _ = write!(out, "{prefix}\"{key}\": \"");
    for ch in val.chars() {
        match ch {
            '"' => out.push_str("\\\""), '\\' => out.push_str("\\\\"), '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"), '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || (c as u32) >= 0x7F => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) { let _ = write!(out, "\\u{u:04x}"); }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
pub fn format_catalyze_json(report: &CatalyzeCrateReport) -> String {
    let mut out = String::with_capacity(512 + report.compiled.len() * 160 + report.blockers.len() * 140);
    let ms = if report.elapsed_ms.is_finite() && report.elapsed_ms >= 0.0 { report.elapsed_ms } else { 0.0 };
    push_jkv(&mut out, "{\n  ", "schema", report.schema);
    push_jkv(&mut out, ",\n  ", "root", &report.root);
    push_jkv(&mut out, ",\n  ", "cpu", &report.cpu);
    let _ = write!(out, ",\n  \"elapsed_ms\": {ms:.3},\n  \"compiled\": [");
    for (i, c) in report.compiled.iter().enumerate() {
        if i > 0 { out.push(','); }
        push_jkv(&mut out, "\n    {", "fn_name", &c.fn_name);
        push_jkv(&mut out, ", ", "file", &c.file);
        let rp = &c.reg_pressure;
        let _ = write!(
            out, ", \"line\": {}, \"et_exec_cycles\": {}, \"reg_pressure\": \
             {{\"peak_gprs\": {}, \"max_gprs\": {}, \"peak_vecs\": {}, \"max_vecs\": {}}}, \
             \"spill_count\": {}}}",
            c.line, c.et_exec_cycles, rp.peak_gprs, rp.max_gprs, rp.peak_vecs, rp.max_vecs, c.spill_count
        );
    }
    if !report.compiled.is_empty() { out.push_str("\n  "); }
    out.push_str("],\n  \"blockers\": [");
    for (i, b) in report.blockers.iter().enumerate() {
        if i > 0 { out.push(','); }
        push_jkv(&mut out, "\n    {", "fn_name", &b.fn_name);
        push_jkv(&mut out, ", ", "file", &b.file);
        let _ = write!(out, ", \"line\": {}", b.line);
        push_jkv(&mut out, ", ", "error_kind", b.error_kind.as_str());
        push_jkv(&mut out, ", ", "detail", &b.detail);
        push_jkv(&mut out, ", ", "fix_hint", &b.fix_hint);
        out.push('}');
    }
    if !report.blockers.is_empty() { out.push_str("\n  "); }
    let s = &report.summary;
    let _ = write!(
        out, "],\n  \"summary\": {{\"total_fns\": {}, \"compiled_count\": {}, \"blocker_count\": {}, \
         \"skipped_count\": {}, \"lowering_mass_permille\": {}, \"core_fns\": {}, \
         \"host_shell_fns\": {}, \"extracted_sub_loops\": {}, \"delegated_fns\": {}, \
         \"covered_op_mass\": {}, \"total_core_op_mass\": {}, \"core_lowering_mass_permille\": {}}}\n}}",
        s.total_fns, s.compiled_count, s.blocker_count, s.skipped_count, s.lowering_mass_permille,
        s.core_fns, s.host_shell_fns, s.extracted_sub_loops, s.delegated_fns,
        s.covered_op_mass, s.total_core_op_mass, s.core_lowering_mass_permille
    );
    out
}
enum JVal { Str(String), Num(String), Obj(BTreeMap<String, JVal>), Arr(Vec<JVal>) }
type JObj = BTreeMap<String, JVal>;
const JSON_ESCS: &[(u8, char)] = &[
    (b'"', '"'), (b'\\', '\\'), (b'/', '/'), (b'b', '\x08'),
    (b'f', '\x0C'), (b'n', '\n'), (b'r', '\r'), (b't', '\t'),
];
struct JsonCursor<'a> { bytes: &'a [u8], pos: usize }
impl<'a> JsonCursor<'a> {
    fn peek(&mut self) -> Option<u8> {
        while self.bytes.get(self.pos).is_some_and(|b| matches!(b, b' ' | b'\n' | b'\r' | b'\t')) {
            self.pos += 1;
        }
        self.bytes.get(self.pos).copied()
    }
    fn expect(&mut self, want: u8) -> Result<(), String> {
        match self.peek() {
            Some(b) if b == want => { self.pos += 1; Ok(()) }
            got => Err(format!("expected '{}' at byte {}, got {got:?}", want as char, self.pos)),
        }
    }
    fn parse_string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self.bytes.get(self.pos).ok_or("truncated escape in JSON string")?;
                    self.pos += 1;
                    if let Some(&(_, ch)) = JSON_ESCS.iter().find(|&&(k, _)| k == esc) { out.push(ch); }
                    else if esc == b'u' {
                        let sl = self.bytes.get(self.pos..self.pos + 4).ok_or("truncated \\uXXXX escape")?;
                        let hex = std::str::from_utf8(sl).map_err(|_| "non-utf8 \\uXXXX escape")?;
                        self.pos += 4;
                        let code = u16::from_str_radix(hex, 16)
                            .map_err(|_| format!("invalid hex escape '\\u{hex}'"))?;
                        out.push(char::from_u32(u32::from(code))
                            .ok_or_else(|| format!("invalid unicode scalar 0x{code:04x}"))?);
                    } else { return Err(format!("invalid JSON escape '\\{}'", esc as char)); }
                }
                c if c < 0x20 => return Err(format!("unescaped control byte 0x{c:02x} in string")),
                c => out.push(c as char),
            }
        }
        Err("unterminated JSON string".into())
    }
    fn parse_delimited(
        &mut self, open: u8, close: u8, mut on_elem: impl FnMut(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        self.expect(open)?;
        if self.peek() == Some(close) { self.pos += 1; return Ok(()); }
        loop {
            on_elem(self)?;
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b) if b == close => { self.pos += 1; return Ok(()); }
                got => return Err(format!(
                    "expected ',' or '{}' at byte {}, got {got:?}", close as char, self.pos
                )),
            }
        }
    }
    fn parse_val(&mut self, depth: usize) -> Result<JVal, String> {
        if depth > 16 { return Err("JSON nesting depth exceeded".into()); }
        match self.peek() {
            Some(b'"') => Ok(JVal::Str(self.parse_string()?)),
            Some(b'{') => {
                let mut m = BTreeMap::new();
                self.parse_delimited(b'{', b'}', |c| {
                    let k = c.parse_string()?;
                    if m.contains_key(&k) { return Err(format!("duplicate JSON field '{k}'")); }
                    c.expect(b':')?;
                    m.insert(k, c.parse_val(depth + 1)?);
                    Ok(())
                })?;
                Ok(JVal::Obj(m))
            }
            Some(b'[') => {
                let mut a = Vec::new();
                self.parse_delimited(b'[', b']', |c| { a.push(c.parse_val(depth + 1)?); Ok(()) })?;
                Ok(JVal::Arr(a))
            }
            Some(b'0'..=b'9' | b'-' | b'+' | b'.') => {
                let s0 = self.pos;
                while self.bytes.get(self.pos)
                    .is_some_and(|b| matches!(b, b'0'..=b'9' | b'.' | b'+' | b'-' | b'e' | b'E'))
                { self.pos += 1; }
                let s = std::str::from_utf8(&self.bytes[s0..self.pos]).map_err(|_| "invalid utf8")?;
                Ok(JVal::Num(s.into()))
            }
            got => Err(format!("unexpected JSON token at byte {}: {got:?}", self.pos)),
        }
    }
}
fn j_obj<'a>(v: &'a JVal, tag: &[u8], allowed: &[&str], ctx: &str) -> Result<&'a JObj, String> {
    let _ = tag.len();
    let JVal::Obj(m) = v else { return Err(format!("expected object for {ctx}")); };
    if let Some(b) = m.keys().find(|k| !allowed.contains(&k.as_str())) {
        return Err(format!("unknown {ctx} field '{b}'"));
    }
    Ok(m)
}
fn j_strs<const N: usize>(m: &JObj, keys: [&str; N]) -> Result<[String; N], String> {
    let mut out: [String; N] = std::array::from_fn(|_| String::new());
    for idx in 0..N {
        let key = keys[idx];
        match m.get(key) {
            Some(JVal::Str(val)) => out[idx].clone_from(val),
            Some(_) => return Err(format!("expected string for '{key}'")),
            None => return Err(format!("missing required JSON field '{key}'")),
        }
    }
    Ok(out)
}
fn j_arr<'a>(m: &'a JObj, tag: &[u8], k: &str) -> Result<&'a [JVal], String> {
    let _ = tag.len();
    match m.get(k) {
        Some(JVal::Arr(a)) => Ok(a),
        Some(_) => Err(format!("expected array for '{k}'")),
        None => Err(format!("missing required JSON field '{k}'")),
    }
}
fn j_int<T: TryFrom<u64>>(m: &JObj, tag: &[u8], k: &str) -> Result<T, String> {
    let _ = tag.len();
    let s = match m.get(k) {
        Some(JVal::Num(s)) => s,
        Some(_) => return Err(format!("expected unsigned integer for '{k}'")),
        None => return Err(format!("missing required JSON field '{k}'")),
    };
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("expected unsigned integer for '{k}', got '{s}'"));
    }
    let v = s.parse::<u64>().map_err(|_| format!("integer out of range '{s}'"))?;
    T::try_from(v).map_err(|_| format!("integer out of range '{v}'"))
}
fn j_f64(m: &JObj, tag: &[u8], k: &str) -> Result<f64, String> {
    let _ = tag.len();
    let s = match m.get(k) {
        Some(JVal::Num(s)) => s,
        Some(_) => return Err(format!("expected number for '{k}'")),
        None => return Err(format!("missing required JSON field '{k}'")),
    };
    let v = s.parse::<f64>().map_err(|_| format!("invalid float '{s}'"))?;
    if !v.is_finite() || v < 0.0 { return Err(format!("non-finite or negative {k} '{s}'")); }
    Ok(v)
}
pub fn parse_check_certs_json(raw: &str) -> Result<Vec<CheckProofCert>, String> {
    if !raw.is_ascii() { return Err("check JSON must be pure 7-bit ASCII".into()); }
    let mut cur = JsonCursor { bytes: raw.as_bytes(), pos: 0 };
    let root_val = cur.parse_val(0)?;
    if cur.peek().is_some() { return Err(format!("trailing bytes after JSON object at byte {}", cur.pos)); }
    let JVal::Obj(root) = &root_val else { return Err("expected object for check JSON root".into()); };
    if let Some(JVal::Str(sc)) = root.get("schema") {
        if sc != "tri_oracle_check_v1" {
            return Err(format!("unsupported check schema '{sc}' (expected 'tri_oracle_check_v1')"));
        }
    }
    let Some(certs_val) = root.get("proven_certs") else { return Ok(Vec::new()); };
    let JVal::Arr(arr) = certs_val else { return Err("expected array for 'proven_certs'".into()); };
    const CERT_KEYS: &[&str] = &["file", "fn_name", "line", "weight"];
    arr.iter().map(|item| {
        let o = j_obj(item, b"", CERT_KEYS, "proven_certs entry")?;
        let [file, fn_name] = j_strs(o, ["file", "fn_name"])?;
        Ok(CheckProofCert { file, fn_name, line: j_int(o, b"", "line")?, weight: j_int(o, b"", "weight")? })
    }).collect()
}
fn split_md_pipe_row(line: &str, cap: usize) -> Option<Vec<String>> {
    let inner = line.trim().strip_prefix('|')?.strip_suffix('|')?;
    let (mut cells, mut cur, mut esc) = (Vec::with_capacity(cap), String::new(), false);
    for ch in inner.chars() {
        if esc {
            if ch != '|' && ch != '\\' { cur.push('\\'); }
            cur.push(ch);
            esc = false;
        } else if ch == '\\' {
            esc = true;
        } else if ch == '|' {
            cells.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    if esc { cur.push('\\'); }
    cells.push(cur.trim().to_string());
    Some(cells)
}
pub fn parse_check_certs_md(raw: &str) -> Result<Vec<CheckProofCert>, String> {
    if !raw.is_ascii() { return Err("check Markdown must be pure 7-bit ASCII".into()); }
    let has_sec = raw.lines().any(|l| l.trim() == "## Proven Certificates");
    let has_hdr = raw.lines().any(|l| l.trim().starts_with("# zero-check"));
    let (mut in_sec, mut saw_tbl, mut out) = (!has_sec, false, Vec::new());
    for (ln_idx, raw_line) in raw.lines().enumerate() {
        let tr = raw_line.trim();
        if tr.is_empty() { continue; }
        if has_sec {
            if tr == "## Proven Certificates" { in_sec = true; continue; }
            if in_sec && tr.starts_with('#') { break; }
            if !in_sec { continue; }
        } else if tr.starts_with('#') {
            continue;
        }
        let Some(cells) = split_md_pipe_row(tr, 4) else {
            if has_sec || saw_tbl {
                return Err(format!("malformed Markdown certificate row at line {}", ln_idx + 1));
            }
            continue;
        };
        if cells.len() != 4 {
            if has_sec || saw_tbl {
                return Err(format!("expected 4 columns in Proven Certificates at line {}", ln_idx + 1));
            }
            continue;
        }
        let is_hdr = cells[0].eq_ignore_ascii_case("File")
            && cells[1].eq_ignore_ascii_case("Fn")
            && cells[2].eq_ignore_ascii_case("Line")
            && cells[3].eq_ignore_ascii_case("Weight");
        if is_hdr { saw_tbl = true; continue; }
        let is_sep = cells.iter().all(|c| !c.is_empty() && c.bytes().all(|b| b == b'-' || b == b':'));
        if is_sep || (!has_sec && !saw_tbl) { continue; }
        if cells[0].is_empty() || cells[1].is_empty() {
            return Err(format!("empty File or Fn in Proven Certificates at line {}", ln_idx + 1));
        }
        let line = cells[2].parse::<usize>()
            .map_err(|_| format!("invalid Line '{}' at line {}", cells[2], ln_idx + 1))?;
        let weight = cells[3].parse::<u64>()
            .map_err(|_| format!("invalid Weight '{}' at line {}", cells[3], ln_idx + 1))?;
        out.push(CheckProofCert { file: cells[0].clone(), fn_name: cells[1].clone(), line, weight });
    }
    if !has_sec && !saw_tbl && !has_hdr {
        return Err("missing '## Proven Certificates' table in check Markdown".into());
    }
    Ok(out)
}
pub fn parse_check_certs_auto(raw: &str) -> Result<Vec<CheckProofCert>, String> {
    if raw.trim_start().starts_with('{') { parse_check_certs_json(raw) } else { parse_check_certs_md(raw) }
}
pub fn parse_catalyze_markdown(raw: &str) -> Result<CatalyzeCrateReport, String> {
    if !raw.is_ascii() { return Err("catalyze Markdown must be pure 7-bit ASCII".into()); }
    let (mut saw_title, mut in_blk, mut kpi) = (false, false, None);
    let mut blockers = Vec::new();
    for (ln_idx, raw_line) in raw.lines().enumerate() {
        let tr = raw_line.trim();
        if tr.is_empty() { continue; }
        if tr == "# zero-cc Catalyze Report" { saw_title = true; in_blk = false; continue; }
        if tr == "## Blockers" { in_blk = true; continue; }
        if tr.starts_with('#') { in_blk = false; continue; }
        let Some(cells) = split_md_pipe_row(tr, 9) else {
            return Err(format!("malformed Markdown table row at line {}", ln_idx + 1));
        };
        if !cells.is_empty() && cells.iter().all(|c| !c.is_empty() && c.bytes().all(|b| b == b'-' || b == b':')) {
            continue;
        }
        if !in_blk {
            if cells.len() != 9 {
                return Err(format!("expected 9 KPI columns at line {}", ln_idx + 1));
            }
            if cells[0] == "Root" && cells[1] == "CPU" { continue; }
            let ms = cells[2].parse::<f64>().map_err(|_| format!("invalid Elapsed_ms '{}'", cells[2]))?;
            if !ms.is_finite() || ms < 0.0 { return Err(format!("non-finite Elapsed_ms '{}'", cells[2])); }
            let core_pm = cells[3].parse::<u32>().map_err(|_| format!("invalid Core_Permille '{}'", cells[3]))?;
            let cnt_pm = cells[4].parse::<u32>().map_err(|_| format!("invalid Count_Permille '{}'", cells[4]))?;
            let comp_n = cells[5].parse::<usize>().map_err(|_| format!("invalid Compiled '{}'", cells[5]))?;
            let blk_n = cells[6].parse::<usize>().map_err(|_| format!("invalid Blockers '{}'", cells[6]))?;
            let shell_n = cells[7].parse::<usize>().map_err(|_| format!("invalid HostShell '{}'", cells[7]))?;
            let spills = cells[8].parse::<usize>().map_err(|_| format!("invalid Spills '{}'", cells[8]))?;
            kpi = Some((cells[0].clone(), cells[1].clone(), ms, core_pm, cnt_pm, comp_n, blk_n, shell_n, spills));
        } else {
            if cells.len() != 4 && cells.len() != 5 {
                return Err(format!("expected 4 or 5 Blocker columns at line {}", ln_idx + 1));
            }
            if cells[0] == "Location" && cells[1] == "Fn" { continue; }
            let (file, ln_s) = cells[0].rsplit_once(':')
                .ok_or_else(|| format!("missing ':line' in Blocker Location '{}'", cells[0]))?;
            let line = ln_s.parse::<usize>().map_err(|_| format!("invalid blocker line '{ln_s}'"))?;
            let error_kind = BlockerErrorKind::parse_str(&cells[2])
                .ok_or_else(|| format!("unknown BlockerErrorKind '{}'", cells[2]))?;
            let fix_hint = cells.get(4).cloned().unwrap_or_default();
            blockers.push(BlockerEntry {
                fn_name: cells[1].clone(), file: file.to_string(), line, error_kind,
                detail: cells[3].clone(), fix_hint,
            });
        }
    }
    if !saw_title { return Err("missing '# zero-cc Catalyze Report' header".into()); }
    let (root, cpu, elapsed_ms, core_pm, cnt_pm, comp_n, blk_n, shell_n, spills) =
        kpi.ok_or_else(|| String::from("missing KPI row in catalyze Markdown"))?;
    if blockers.len() != blk_n {
        return Err(format!("Markdown Blockers count ({blk_n}) != parsed rows ({})", blockers.len()));
    }
    let compiled: Vec<CompiledKernelEntry> = (0..comp_n).map(|idx| CompiledKernelEntry {
        fn_name: format!("compiled_{idx}"), file: String::new(), line: 1, et_exec_cycles: 0,
        reg_pressure: RegPressure { peak_gprs: 0, max_gprs: 14, peak_vecs: 0, max_vecs: 16 },
        spill_count: if idx == 0 { spills } else { 0 },
    }).collect();
    let core_fns = comp_n.saturating_add(blk_n);
    let summary = CatalyzeSummary {
        total_fns: core_fns.saturating_add(shell_n), compiled_count: comp_n, blocker_count: blk_n,
        skipped_count: shell_n, lowering_mass_permille: cnt_pm, core_fns, host_shell_fns: shell_n,
        extracted_sub_loops: 0, delegated_fns: 0,
        covered_op_mass: u64::from(core_pm), total_core_op_mass: 1000, core_lowering_mass_permille: core_pm,
    };
    Ok(CatalyzeCrateReport { schema: CATALYZE_SCHEMA_V1, root, cpu, elapsed_ms, compiled, blockers, summary })
}
pub fn parse_catalyze_json(raw: &str) -> Result<CatalyzeCrateReport, String> {
    if !raw.is_ascii() { return Err("catalyze JSON must be pure 7-bit ASCII".into()); }
    let mut cur = JsonCursor { bytes: raw.as_bytes(), pos: 0 };
    let root_val = cur.parse_val(0)?;
    if cur.peek().is_some() { return Err(format!("trailing bytes after JSON object at byte {}", cur.pos)); }
    const RK: &[&str] = &["schema", "root", "cpu", "elapsed_ms", "compiled", "blockers", "summary"];
    const CK: &[&str] = &["fn_name", "file", "line", "et_exec_cycles", "reg_pressure", "spill_count"];
    const PK: &[&str] = &["peak_gprs", "max_gprs", "peak_vecs", "max_vecs"];
    const BK: &[&str] = &["fn_name", "file", "line", "error_kind", "detail", "fix_hint"];
    const SK: &[&str] = &[
        "total_fns", "compiled_count", "blocker_count", "skipped_count", "lowering_mass_permille",
        "core_fns", "host_shell_fns", "extracted_sub_loops", "delegated_fns",
        "covered_op_mass", "total_core_op_mass", "core_lowering_mass_permille",
    ];
    let root = j_obj(&root_val, b"", RK, "root")?;
    let [schema, root_path, cpu_name] = j_strs(root, ["schema", "root", "cpu"])?;
    if schema != CATALYZE_SCHEMA_V1 {
        return Err(format!("unsupported schema '{schema}' (expected '{CATALYZE_SCHEMA_V1}')"));
    }
    let compiled: Vec<_> = j_arr(root, b"", "compiled")?.iter().map(|item| {
        let o = j_obj(item, b"", CK, "compiled entry")?;
        let rp_val = o.get("reg_pressure").ok_or_else(|| String::from("missing required JSON field 'reg_pressure'"))?;
        let rp = j_obj(rp_val, b"", PK, "reg_pressure")?;
        let [fn_name, file] = j_strs(o, ["fn_name", "file"])?;
        Ok(CompiledKernelEntry {
            fn_name, file, line: j_int(o, b"", "line")?,
            et_exec_cycles: j_int(o, b"", "et_exec_cycles")?, spill_count: j_int(o, b"", "spill_count")?,
            reg_pressure: RegPressure {
                peak_gprs: j_int(rp, b"", "peak_gprs")?, max_gprs: j_int(rp, b"", "max_gprs")?,
                peak_vecs: j_int(rp, b"", "peak_vecs")?, max_vecs: j_int(rp, b"", "max_vecs")?,
            },
        })
    }).collect::<Result<_, String>>()?;
    let blockers: Vec<_> = j_arr(root, b"", "blockers")?.iter().map(|item| {
        let o = j_obj(item, b"", BK, "blocker entry")?;
        let [fn_name, file, tag, detail] = j_strs(o, ["fn_name", "file", "error_kind", "detail"])?;
        let fix_hint = match o.get("fix_hint") {
            Some(JVal::Str(val)) => val.clone(),
            Some(_) => return Err(String::from("expected string for 'fix_hint'")),
            None => String::new(),
        };
        let error_kind = BlockerErrorKind::parse_str(&tag)
            .ok_or_else(|| format!("unknown BlockerErrorKind '{tag}'"))?;
        Ok(BlockerEntry {
            fn_name, file, line: j_int(o, b"", "line")?,
            error_kind, detail, fix_hint,
        })
    }).collect::<Result<_, String>>()?;
    let sm_val = root.get("summary").ok_or_else(|| String::from("missing required JSON field 'summary'"))?;
    let sm = j_obj(sm_val, b"", SK, "summary")?;
    let summary = CatalyzeSummary {
        total_fns: j_int(sm, b"", "total_fns")?, compiled_count: j_int(sm, b"", "compiled_count")?,
        blocker_count: j_int(sm, b"", "blocker_count")?, skipped_count: j_int(sm, b"", "skipped_count")?,
        lowering_mass_permille: j_int(sm, b"", "lowering_mass_permille")?,
        core_fns: j_int(sm, b"", "core_fns")?, host_shell_fns: j_int(sm, b"", "host_shell_fns")?,
        extracted_sub_loops: j_int(sm, b"", "extracted_sub_loops")?,
        delegated_fns: j_int(sm, b"", "delegated_fns")?, covered_op_mass: j_int(sm, b"", "covered_op_mass")?,
        total_core_op_mass: j_int(sm, b"", "total_core_op_mass")?,
        core_lowering_mass_permille: j_int(sm, b"", "core_lowering_mass_permille")?,
    };
    let (cc, bc) = (summary.compiled_count, summary.blocker_count);
    let exp_tot = cc.saturating_add(bc).saturating_add(summary.skipped_count);
    let exp_mass = permille_ratio(cc, cc.saturating_add(bc));
    let exp_core = scaled_permille(summary.covered_op_mass, summary.total_core_op_mass);
    for (fld, got, want) in [
        ("compiled_count", cc, compiled.len()), ("blocker_count", bc, blockers.len()),
        ("total_fns", summary.total_fns, exp_tot),
        ("lowering_mass_permille", summary.lowering_mass_permille as usize, exp_mass as usize),
        ("core_lowering_mass_permille", summary.core_lowering_mass_permille as usize, exp_core as usize),
    ] {
        if got != want { return Err(format!("summary.{fld} ({got}) != expected ({want})")); }
    }
    Ok(CatalyzeCrateReport {
        schema: CATALYZE_SCHEMA_V1, root: root_path, cpu: cpu_name,
        elapsed_ms: j_f64(root, b"", "elapsed_ms")?, compiled, blockers, summary,
    })
}
