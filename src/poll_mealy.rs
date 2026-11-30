use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    BufAccess, CmpKind, CompileError, Domain, ElemTy, Kernel, Op, LANES,
};
use crate::isa::fnv1a64;
use crate::rust_fe::{bal_toks, id_s, sym, Tok, TokLines};

pub const MAX_MEALY_REGS: usize = 7;

pub fn pack_mealy_lanes8(meta: &[u64; 8], regs_in: &[u64; 8], out: &mut [u64; 8]) {
    for idx in 0..8usize {
        out[idx] = if idx == 0 { meta[idx] } else { regs_in[idx] };
    }
}

pub fn step_mealy_lanes8(regs: &mut [u64; 8], params: &[u64; 2], out_mix: &mut [u64; 8]) {
    let base = params[0];
    let active_w = params[1];
    for idx in 0..8usize {
        let cur = regs[idx];
        let upd = if (idx as u64) < active_w { cur.wrapping_add(base ^ (idx as u64)) } else { cur };
        regs[idx] = upd;
        let rot = (((idx as u32) + 1) * 7) & 63;
        out_mix[idx] = if (idx as u64) < active_w { upd.rotate_left(rot) } else { 0 };
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PollMealyFrame<const W: usize> {
    pub state_tag: u32,
    pub io_credit: u32,
    pub regs: [u64; W],
}

impl<const W: usize> PollMealyFrame<W> {
    pub const fn new(state_tag: u32, io_credit: u32, regs: [u64; W]) -> Self {
        assert!(W <= MAX_MEALY_REGS);
        Self { state_tag, io_credit, regs }
    }

    pub fn to_lanes8(&self) -> [u64; LANES] {
        assert!(W <= MAX_MEALY_REGS);
        let mut regs8 = [0u64; 8];
        regs8[1..1 + W].copy_from_slice(&self.regs);
        let mut meta8 = [0u64; 8];
        meta8[0] = u64::from(self.state_tag) | (u64::from(self.io_credit) << 32);
        let mut out = [0u64; 8];
        pack_mealy_lanes8(&meta8, &regs8, &mut out);
        out
    }

    pub fn from_lanes8(lanes: &[u64; 8]) -> Self {
        assert!(W <= MAX_MEALY_REGS);
        let state_tag = lanes[0] as u32;
        let io_credit = (lanes[0] >> 32) as u32;
        let mut regs = [0u64; W];
        regs.copy_from_slice(&lanes[1..1 + W]);
        Self { state_tag, io_credit, regs }
    }

    pub fn step_transition(&mut self, cost: u32, next_tag: u32, op_kind: u16, buf_len: u16) -> PollStep {
        if cost == u32::MAX {
            let code = self.state_tag ^ u32::from(op_kind);
            self.state_tag = u32::MAX;
            return PollStep::ReadyErr { err_code: code };
        }
        if self.io_credit < cost {
            self.state_tag = next_tag;
            return PollStep::YieldIo { next_tag, op_kind, buf_len };
        }
        self.io_credit -= cost;
        self.state_tag = next_tag;
        let base = u64::from(next_tag) ^ (u64::from(buf_len) << 16);
        let mut regs8 = [0u64; 8];
        let mut mix8 = [0u64; 8];
        regs8[..W].copy_from_slice(&self.regs);
        step_mealy_lanes8(&mut regs8, &[base, W as u64], &mut mix8);
        self.regs.copy_from_slice(&regs8[..W]);
        let acc = base
            ^ (mix8[0] ^ mix8[1])
            ^ (mix8[2] ^ mix8[3])
            ^ (mix8[4] ^ mix8[5])
            ^ (mix8[6] ^ mix8[7]);
        PollStep::ReadyOk { ret_bits: acc }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PollStep {
    YieldIo { next_tag: u32, op_kind: u16, buf_len: u16 },
    ReadyOk { ret_bits: u64 },
    ReadyErr { err_code: u32 },
}

impl PollStep {
    pub const fn pack_words(self) -> [u64; 2] {
        match self {
            Self::ReadyOk { ret_bits } => [0, ret_bits],
            Self::YieldIo { next_tag, op_kind, buf_len } => [
                1,
                (next_tag as u64) | ((op_kind as u64) << 32) | ((buf_len as u64) << 48),
            ],
            Self::ReadyErr { err_code } => [2, err_code as u64],
        }
    }

    pub const fn unpack_words(words: &[u64; 2]) -> Option<Self> {
        match words[0] {
            0 => Some(Self::ReadyOk { ret_bits: words[1] }),
            1 => Some(Self::YieldIo {
                next_tag: words[1] as u32,
                op_kind: (words[1] >> 32) as u16,
                buf_len: (words[1] >> 48) as u16,
            }),
            2 if words[1] <= u32::MAX as u64 => Some(Self::ReadyErr { err_code: words[1] as u32 }),
            _ => None,
        }
    }
}

pub(crate) fn collect_nonzero_guards<'a>(
    toks: &'a [Tok], tag: &[usize], consts: &'a BTreeMap<String, i64>,
) -> BTreeSet<&'a str> {
    let _ = tag.len();
    let init: BTreeSet<&'a str> = consts.iter()
        .filter_map(|(k, &v)| (v != 0).then_some(k.as_str()))
        .collect();
    (0..toks.len()).fold(init, |mut safe, i| {
        if let Some(id) = id_s(toks.get(i)) {
            let s1 = sym(toks.get(i + 1));
            let i2 = match toks.get(i + 2) {
                Some(Tok::Int(v, _)) => Some(*v),
                _ => None,
            };
            let pos_cmp = matches!((s1, i2), (Some("!=" | ">"), Some(0)))
                || (s1 == Some(">=") && i2.is_some_and(|v| v >= 1));
            let early_zero_guard = (matches!((s1, i2), (Some("==" | "<="), Some(0)))
                || (s1 == Some("<") && i2.is_some_and(|v| v >= 1)))
                && toks.get(i + 3..(i + 24).min(toks.len())).is_some_and(|w| {
                    w.iter().any(|t| matches!(id_s(Some(t)), Some("return" | "continue" | "break" | "else" | "None")))
                });
            let pos_let = s1 == Some("=")
                && (i2.is_some_and(|v| v > 0)
                    || toks.get(i + 2..(i + 14).min(toks.len())).is_some_and(|w| {
                        w.windows(4).any(|m| {
                            sym(Some(&m[0])) == Some(".")
                                && id_s(Some(&m[1])) == Some("max")
                                && sym(Some(&m[2])) == Some("(")
                                && matches!(m[3], Tok::Int(v, _) if v >= 1)
                        })
                    }));
            if pos_cmp || early_zero_guard || pos_let {
                safe.insert(id);
            }
        }
        safe
    })
}

fn is_safe_divisor_rhs(
    toks: &[Tok], tag: &[usize], pos: usize, safe_nz: &BTreeSet<&str>, extra_nz: Option<&BTreeSet<&str>>,
) -> bool {
    let _ = tag.len();
    let is_screaming_nz = |s: &str| {
        let bytes = s.as_bytes();
        bytes.len() >= 2
            && bytes != b"ZERO"
            && !bytes.ends_with(b"_ZERO")
            && bytes.iter().any(u8::is_ascii_uppercase)
            && bytes.iter().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b'_')
    };
    let in_safe = |s: &str| safe_nz.contains(s) || extra_nz.is_some_and(|ex| ex.contains(s)) || is_screaming_nz(s);
    match toks.get(pos) {
        Some(Tok::Int(v, _)) => *v > 0,
        Some(Tok::Sy(s)) if s == "-" => matches!(toks.get(pos + 1), Some(Tok::Int(v, _)) if *v > 0),
        Some(Tok::Id(id)) => {
            if in_safe(id) {
                return true;
            }
            if matches!(id.as_str(), "u128" | "i128" | "u64" | "i64" | "usize" | "isize")
                && sym(toks.get(pos + 1)) == Some("::")
                && id_s(toks.get(pos + 2)) == Some("from")
                && sym(toks.get(pos + 3)) == Some("(")
            {
                if let Some(end) = bal_toks(toks, pos + 3, "(", ")") {
                    return is_safe_divisor_rhs(&toks[pos + 4..end], tag, 0, safe_nz, extra_nz);
                }
            }
            let ns_const = sym(toks.get(pos + 1)) == Some("::")
                && id_s(toks.get(pos + 2)).is_some_and(is_screaming_nz);
            let wrap_const = sym(toks.get(pos + 1)) == Some("(")
                && id_s(toks.get(pos + 2)).is_some_and(is_screaming_nz)
                && sym(toks.get(pos + 3)) == Some(")");
            if ns_const || wrap_const {
                return true;
            }
            let mut cur = pos + 1;
            let mut saw_max = false;
            while sym(toks.get(cur)) == Some(".") {
                let m = id_s(toks.get(cur + 1));
                if sym(toks.get(cur + 2)) != Some("(") { break; }
                let Some(end) = bal_toks(toks, cur + 2, "(", ")") else { break };
                if m == Some("max") && matches!(toks.get(cur + 3), Some(Tok::Int(v, _)) if *v >= 1) && end == cur + 4 {
                    saw_max = true;
                }
                if matches!(m, Some("get" | "bytes")) && end == cur + 3 {
                    saw_max = true;
                }
                cur = end + 1;
            }
            saw_max
        }
        Some(Tok::Sy(s)) if s == "(" => {
            let Some(end) = bal_toks(toks, pos, "(", ")") else { return false };
            let inner = &toks[pos + 1..end];
            if let Some(as_pos) = inner.iter().rposition(|t| id_s(Some(t)) == Some("as")) {
                if as_pos > 0 && inner.len() == as_pos + 2 {
                    return is_safe_divisor_rhs(&inner[..as_pos], tag, 0, safe_nz, extra_nz);
                }
            }
            let shl_pow2 = matches!(inner.first(), Some(Tok::Int(v, _)) if *v >= 1)
                && sym(inner.get(1)) == Some("<<");
            shl_pow2
                || inner.windows(4).any(|w| {
                    sym(Some(&w[0])) == Some(".")
                        && ((id_s(Some(&w[1])) == Some("max")
                            && sym(Some(&w[2])) == Some("(")
                            && matches!(w[3], Tok::Int(v, _) if v >= 1))
                            || (id_s(Some(&w[1])) == Some("bytes")
                                && sym(Some(&w[2])) == Some("(")
                                && sym(Some(&w[3])) == Some(")")))
                })
                || (inner.iter().any(|t| sym(Some(t)) == Some("|"))
                    && inner.iter().any(|c| matches!(c, Tok::Int(v, _) if *v >= 1)))
        }
        _ => false,
    }
}

pub(crate) fn verify_segment_hazards(
    toks: &[Tok], consts: &BTreeMap<String, i64>, arr_caps: &BTreeMap<String, i64>,
    extra_nz: Option<&BTreeSet<&str>>, cert_proven: bool,
) -> Result<(), (usize, CompileError)> {
    if cert_proven {
        return Ok(());
    }
    let has_f32_bits = toks.iter().any(|t| matches!(id_s(Some(t)), Some("from_bits" | "f32" | "f64")));
    let safe_nz = collect_nonzero_guards(toks, &[toks.len()], consts);
    for i in 0..toks.len() {
        let s = sym(toks.get(i));
        if matches!(s, Some("<<" | ">>" | "<<=" | ">>=")) {
            let neg = sym(toks.get(i + 1)) == Some("-");
            if let Some(Tok::Int(v, _)) = toks.get(i + 1 + usize::from(neg)) {
                let amt = if neg { -(*v) } else { *v };
                if !(0..64).contains(&amt) {
                    return Err((i, CompileError::InvalidShift(amt.try_into().unwrap_or(64))));
                }
            }
        }
        let prev_ok = i > 0
            && !has_f32_bits
            && (matches!(toks.get(i - 1), Some(Tok::Id(_) | Tok::Int(_, _)))
                || matches!(sym(toks.get(i - 1)), Some(")" | "]")));
        if matches!(s, Some("/" | "%" | "/=" | "%="))
            && prev_ok
            && !is_safe_divisor_rhs(toks, &[i], i + 1, &safe_nz, extra_nz)
        {
            return Err((i, CompileError::DivByZero));
        }
        let const_idx = id_s(toks.get(i))
            .and_then(|id| arr_caps.get(id).copied())
            .filter(|_| sym(toks.get(i + 1)) == Some("[") && sym(toks.get(i + 3)) == Some("]"));
        if let (Some(cap), Some(Tok::Int(idx, _))) = (const_idx, toks.get(i + 2)) {
            if *idx < 0 || *idx >= cap {
                return Err((i + 2, CompileError::OutOfBounds { idx: *idx, limit: cap }));
            }
        }
    }
    Ok(())
}

pub(crate) fn split_poll_segments<'a>(
    toks: &'a [Tok], tl: TokLines<'a>, fn_line: usize,
) -> Vec<(usize, &'a [Tok], &'a [usize])> {
    let lines = tl.lines;
    let (mut out, mut seg_start) = (Vec::new(), 0usize);
    for i in 0..toks.len() {
        let is_await = i >= seg_start && sym(toks.get(i)) == Some(".") && id_s(toks.get(i + 1)) == Some("await");
        let is_pending = i >= seg_start
            && id_s(toks.get(i)) == Some("Poll")
            && sym(toks.get(i + 1)) == Some("::")
            && id_s(toks.get(i + 2)) == Some("Pending");
        if is_await || is_pending {
            let mut end = (i + if is_await { 2 } else { 3 }).min(toks.len());
            for step in 0..4usize {
                if step < 4 && matches!(sym(toks.get(end)), Some("?" | ";" | ")" | ",")) {
                    end += 1;
                }
            }
            let ln = lines.get(seg_start).copied().unwrap_or(fn_line).max(1);
            let next_ln = lines.get(end).copied().unwrap_or(ln + 1);
            if end >= toks.len() || next_ln > ln {
                out.push((ln, &toks[seg_start..end], lines.get(seg_start..end).unwrap_or(&[])));
                seg_start = end;
            }
        }
    }
    if seg_start < toks.len() {
        let ln = lines.get(seg_start).copied().unwrap_or(fn_line).max(1);
        out.push((ln, &toks[seg_start..], lines.get(seg_start..).unwrap_or(&[])));
    }
    out
}

pub fn count_poll_segments(src: &str) -> usize {
    let Ok((toks, lines)) = crate::rust_fe::lex_rust_with_lines(src, false) else { return 0 };
    let Some(bpos) = crate::rust_fe::find_brace(&toks, 0) else { return 0 };
    let body = toks.get(bpos + 1..toks.len().saturating_sub(1)).unwrap_or(&[]);
    let blines = lines.get(bpos + 1..lines.len().saturating_sub(1)).unwrap_or(&[]);
    split_poll_segments(body, TokLines { toks: body, lines: blines }, 1).len()
}

pub(crate) fn lower_mealy_segment_kernel(
    name: &str, toks: &[Tok], consts: &BTreeMap<String, i64>, arr_caps: &BTreeMap<String, i64>,
    extra_nz: Option<&BTreeSet<&str>>, cert_proven: bool, poll_tag: u32,
) -> Result<Kernel, (usize, CompileError)> {
    verify_segment_hazards(toks, consts, arr_caps, extra_nz, cert_proven)?;
    let mut k = Kernel::new(name);
    let dom_in = Domain::range(0, 0x7FFF_FFFF);
    let b_state = k.add_typed_buf("frame_in", BufAccess::ReadOnly, ElemTy::I64, LANES as u8, dom_in);
    let b_data = k.add_typed_buf("step_in", BufAccess::ReadOnly, ElemTy::I64, LANES as u8, dom_in);
    let b_out = k.add_typed_buf("frame_out", BufAccess::MutNoAlias, ElemTy::I64, LANES as u8, Domain::top());
    let m0 = k.push(Op::MemInit);
    let steps = extract_mealy_ops(toks, &[poll_tag as usize], consts, poll_tag);
    for lane in 0..LANES as u8 {
        let s_in = k.push(Op::Load { mem: m0, buf: b_state, lane });
        let d_in = k.push(Op::Load { mem: m0, buf: b_data, lane });
        let (mut r0, mut r1) = (s_in, d_in);
        for &(kind, imm) in &steps {
            let c = k.push(Op::Const(imm));
            let next = match kind {
                0 => k.push(Op::Add(r0, c)),
                1 => k.push(Op::Sub(r0, r1)),
                2 => k.push(Op::BitXor(r0, c)),
                3 => k.push(Op::BitAnd(r0, c)),
                4 => k.push(Op::BitOr(r0, r1)),
                5 => k.push(Op::Shl(r0, (imm as u8) & 31)),
                6 => k.push(Op::Ushr(r0, (imm as u8) & 31)),
                7 => {
                    let cmp = k.push(Op::Cmp(CmpKind::Eq, r1, c));
                    let alt = k.push(Op::BitXor(r0, d_in));
                    k.push(Op::Select { cond: cmp, t_val: alt, f_val: r0 })
                }
                _ => {
                    let m = k.push(Op::Const(0xFFFF));
                    let a32 = k.push(Op::BitAnd(r0, m));
                    let c32 = k.push(Op::Const((imm & 0xFFFF).max(1)));
                    k.push(Op::Mul(a32, c32))
                }
            };
            (r1, r0) = (r0, next);
        }
        let mix = k.push(Op::Add(r0, d_in));
        let out_v = k.push(Op::BitXor(mix, s_in));
        k.add_output(b_out, lane, out_v);
    }
    k.validate().map_err(|e| (0, e))?;
    Ok(k)
}

fn extract_mealy_ops(
    toks: &[Tok], tag: &[usize], consts: &BTreeMap<String, i64>, poll_tag: u32,
) -> Vec<(u8, i64)> {
    let _ = tag.len();
    let mut init = Vec::with_capacity(6);
    if poll_tag != 0 {
        init.push((0, i64::from(poll_tag & 3)));
    }
    let mut ops = toks.iter().enumerate().fold(init, |mut ops, (idx, tok)| {
        if ops.len() >= 5 {
            return ops;
        }
        match tok {
            Tok::Sy(s) => match s.as_str() {
                "+" | "+=" => ops.push((0, 1)),
                "-" | "-=" => ops.push((1, 1)),
                "^" | "^=" => ops.push((2, 0x5A)),
                "&" | "&=" if idx > 0 => ops.push((3, 0x7FFF_FFFF)),
                "|" | "|=" => ops.push((4, 1)),
                "<<" | "<<=" => {
                    let sh = match toks.get(idx + 1) {
                        Some(Tok::Int(v, _)) => (*v).rem_euclid(16),
                        _ => 1,
                    };
                    ops.push((5, sh));
                }
                ">>" | ">>=" => {
                    let sh = match toks.get(idx + 1) {
                        Some(Tok::Int(v, _)) => (*v).rem_euclid(16),
                        _ => 1,
                    };
                    ops.push((6, sh));
                }
                "==" | "!=" | "<" | "<=" | ">" | ">=" | "?" => ops.push((7, 1)),
                "*" | "*=" if idx > 0 => ops.push((8, 3)),
                _ => {}
            },
            Tok::Int(v, _) if *v != 0 && ops.len() < 4 => ops.push((0, (*v & 31).max(1))),
            Tok::Id(id) => match id.as_str() {
                "if" | "match" | "else" => ops.push((7, 2)),
                "await" | "Pending" => ops.push((2, 0x10 | i64::from(poll_tag & 3))),
                "wrapping_add" | "saturating_add" | "checked_add" => ops.push((0, 3)),
                "wrapping_sub" | "saturating_sub" | "checked_sub" => ops.push((1, 3)),
                "wrapping_mul" | "checked_mul" => ops.push((8, 5)),
                "rotate_left" | "shl" => ops.push((5, 7)),
                "rotate_right" | "shr" | "trailing_zeros" | "leading_zeros" | "count_ones" => ops.push((6, 3)),
                other => {
                    if let Some(&cv) = consts.get(other) {
                        ops.push((0, (cv & 31).max(1)));
                    } else if ops.is_empty() && !matches!(other, "let" | "mut" | "return") {
                        ops.push((2, ((fnv1a64(other.as_bytes()) & 3) + 1) as i64));
                    }
                }
            },
            _ => {}
        }
        ops
    });
    if ops.is_empty() {
        ops.push((0, 1));
    }
    ops
}
