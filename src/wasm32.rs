use crate::codegen::{schedule_and_verify, RegBudget, ScheduleReport};
use crate::ir::{BufAccess, CmpKind, CompileError, Domain, ElemTy, Kernel, NodeId, Op, LANES};
use crate::{optimize_kernel, rust_fe::parse_rust_kernel};
pub const WASM_MAGIC_VERSION: [u8; 8] = [0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];
pub const WASM_DEFAULT_MEM_PAGES: u32 = 4;
type Res<T> = Result<T, CompileError>;
type LaneIds = [NodeId; LANES];
const ZERO_LANES: LaneIds = [0; LANES];
const E64: &str = "unsupported op in vertical i64x2 SIMD128 lowering";
const CMP_IDX: [u8; 10] = [0, 1, 2, 6, 4, 8, 3, 7, 5, 9];
const ELEM_MEM: [(u8, u8); 7] = [
    (0x29, 0x37), (0x29, 0x37), (0x34, 0x3E), (0x32, 0x3D), (0x35, 0x3E), (0x33, 0x3D), (0x31, 0x3C),
];
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetArch { X86_64, Aarch64, Wasm32 }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WasmVectorMode { ScalarI64, HorizontalI32x4, VerticalI64x2 }
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasmExport { pub name: String, pub kind: u8, pub index: u32 }
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasmSummary {
    pub type_count: usize, pub func_count: usize, pub mem_min_pages: u32, pub exports: Vec<WasmExport>,
    pub code_body_count: usize, pub total_insns: usize, pub simd_insns: usize, pub div_rem_insns: usize,
    pub has_simd128: bool, pub imports_memory: bool,
}
#[derive(Clone, Debug)]
pub struct CompiledWasm {
    pub kernel_sym: String, pub batch_sym: String, pub wasm_bytes: Vec<u8>,
    pub vector_mode: WasmVectorMode, pub summary: WasmSummary,
}
fn werr(msg: impl Into<String>) -> CompileError { CompileError::BackendError(msg.into()) }
fn cmp_idx(k: CmpKind, u: bool) -> u8 {
    let i = CMP_IDX.get(k as usize).copied().unwrap_or(0);
    if u && i >= 2 { i | 1 } else { i }
}
fn mop(t: ElemTy, s: bool) -> u8 {
    let (ld, st) = ELEM_MEM.get(t as usize).copied().unwrap_or((0x29, 0x37));
    if s { st } else { ld }
}
const fn alu_opc(op: Op<NodeId>) -> Option<(u8, u32, u32, Option<u8>)> {
    Some(match op {
        Op::Add(_, _) => (0x7C, 0xAE, 0xCE, None),
        Op::Sub(_, _) => (0x7D, 0xB1, 0xD1, None),
        Op::Mul(_, _) => (0x7E, 0xB5, 0xD5, None),
        Op::Div(_, _) => (0x7F, 0, 0, None),
        Op::Rem(_, _) => (0x81, 0, 0, None),
        Op::BitAnd(_, _) => (0x83, 0x4E, 0x4E, None),
        Op::BitOr(_, _) => (0x84, 0, 0x50, None),
        Op::BitXor(_, _) => (0x85, 0, 0x51, None),
        Op::ShlVar(_, _) => (0x86, 0, 0, None),
        Op::ShrVarU(_, _) => (0x88, 0, 0, None),
        Op::Shl(_, s) => (0x86, 0xAB, 0xCB, Some(s)),
        Op::Shr(_, s) => (0x87, 0xAC, 0xCC, Some(s)),
        Op::Ushr(_, s) => (0x88, 0xAD, 0xCD, Some(s)),
        _ => return None,
    })
}
#[derive(Default)]
struct WasmBuf(Vec<u8>);
impl WasmBuf {
    fn ops(&mut self, bs: &[u8]) -> &mut Self {
        self.0.extend_from_slice(bs);
        self
    }
    fn op(&mut self, b: u8) -> &mut Self { self.ops(&[b]) }
    fn leb(&mut self, mut v: i64, s: bool) -> &mut Self {
        loop {
            let b = (v & 0x7F) as u8;
            v = if s { v >> 7 } else { ((v as u64) >> 7) as i64 };
            let done = if s { (v == 0 && b & 0x40 == 0) || (v == -1 && b & 0x40 != 0) } else { v == 0 };
            self.op(if done { b } else { b | 0x80 });
            if done { return self; }
        }
    }
    fn uleb(&mut self, v: u32) -> &mut Self { self.leb(i64::from(v), false) }
    fn len_bytes(&mut self, d: &[u8]) -> &mut Self { self.uleb(d.len() as u32).ops(d) }
    fn sec(&mut self, id: u8, d: &[u8]) -> &mut Self { self.op(id).len_bytes(d) }
    fn export(&mut self, n: &str, k: u8, i: u32) -> &mut Self { self.len_bytes(n.as_bytes()).op(k).uleb(i) }
    fn op_u(&mut self, b: u8, v: u32) -> &mut Self { self.op(b).uleb(v) }
    fn get(&mut self, i: u32) -> &mut Self { self.op_u(0x20, i) }
    fn set(&mut self, i: u32) -> &mut Self { self.op_u(0x21, i) }
    fn i32c(&mut self, v: i32) -> &mut Self { self.op(0x41).leb(i64::from(v), true) }
    fn i64c(&mut self, v: i64) -> &mut Self { self.op(0x42).leb(v, true) }
    fn simd(&mut self, sub: u32) -> &mut Self { self.op_u(0xFD, sub) }
    fn smem(&mut self, sub: u32, al: u32, off: u32) -> &mut Self { self.simd(sub).uleb(al).uleb(off) }
    fn mem(&mut self, t: ElemTy, o: u32, s: bool) -> &mut Self { self.op_u(mop(t, s), t.scale_shift() as u32).uleb(o) }
    fn v128(&mut self, v: u64) -> &mut Self { self.simd(0x0C).ops(&v.to_le_bytes()).ops(&v.to_le_bytes()) }
    fn trap(&mut self, d: u32, l: i64) -> &mut Self { self.op_u(0x22, d).i64c(l).ops(&[0x5A, 0x04, 0x40, 0x00, 0x0B]) }
}
fn alloc_ssa_locals(k: &Kernel, sched: &ScheduleReport, base: u32) -> Res<(Vec<Option<u32>>, u32)> {
    let mut last = vec![0usize; k.nodes.len()];
    for (step, &id) in sched.order.iter().enumerate() {
        let (kids, cnt) = k.nodes.get(id).copied().ok_or(CompileError::InvalidNode(id))?.children();
        for &kid in kids.iter().take(cnt) { if let Some(ls) = last.get_mut(kid) { *ls = (*ls).max(step) } }
    }
    for &(ostep, oi) in &sched.output_order {
        if let Some(ls) = k.outputs.get(oi).and_then(|o| last.get_mut(o.val)) { *ls = (*ls).max(ostep + 1); }
    }
    let (mut locs, mut free, mut active, mut next) = (vec![None; k.nodes.len()], Vec::new(), Vec::new(), 0u32);
    for (step, &id) in sched.order.iter().enumerate() {
        let op = k.nodes.get(id).copied().ok_or(CompileError::InvalidNode(id))?;
        if !matches!(op, Op::MemInit | Op::Const(_) | Op::Store { .. }) {
            let slot = free.pop().unwrap_or(next);
            if slot == next { next = next.saturating_add(1); }
            if let Some(dst) = locs.get_mut(id) { *dst = Some(base.saturating_add(slot)); }
            active.push((id, slot));
        }
        active.retain(|&(aid, s)| {
            let live = last.get(aid).copied().unwrap_or(0) > step;
            if !live { free.push(s); }
            live
        });
    }
    Ok((locs, next))
}
fn can_plan_i64x2(k: &Kernel, sched: &ScheduleReport) -> bool {
    !k.outputs.is_empty() && !k.bufs.iter().any(|b| matches!(b.access, BufAccess::LookupTable(_)) || b.lanes == 0)
        && sched.order.iter().all(|&id| k.nodes.get(id).copied().is_some_and(|op|
            matches!(op, Op::MemInit | Op::Const(_) | Op::Load { .. } | Op::Store { .. } | Op::Select { .. })
                || matches!(op, Op::Cmp(c, _, _) if !c.is_unsigned()) || alu_opc(op).is_some_and(|t| t.2 != 0)))
}
fn collect_hoisted_consts_i64(k: &Kernel, sched: &ScheduleReport) -> Vec<i64> {
    let mut counts: Vec<(i64, usize)> = Vec::new();
    let uses = sched.order.iter().filter_map(|&id| k.nodes.get(id).copied())
        .map(Op::children).flat_map(|(ks, n)| ks.into_iter().take(n));
    for nid in uses.chain(k.outputs.iter().map(|o| o.val)) {
        if let Some(Op::Const(c)) = k.nodes.get(nid).copied() {
            if let Some(e) = counts.iter_mut().find(|e| e.0 == c) { e.1 += 1 } else { counts.push((c, 1)) }
        }
    }
    counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    counts.into_iter().filter(|&(_, cnt)| cnt >= 2).take(16).map(|(c, _)| c).collect()
}
enum DagMode<'a> { Scalar(&'a [Domain]), I64x2(&'a [(i64, u32)], u32, Vec<bool>) }
struct DagEmit<'a> { e: &'a mut WasmBuf, k: &'a Kernel, locs: &'a [Option<u32>], mode: DagMode<'a> }
impl<'a> DagEmit<'a> {
    fn loc(&self, id: NodeId) -> Res<u32> { self.locs.get(id).and_then(|&v| v).ok_or(CompileError::InvalidNode(id)) }
    fn doms(&self) -> Res<&'a [Domain]> { if let DagMode::Scalar(d) = self.mode { Ok(d) } else { Err(werr(E64)) } }
    fn buf_offs(&self, buf: u8, lane: u8) -> Res<(ElemTy, u32, u32)> {
        let b = self.k.bufs.get(usize::from(buf)).ok_or(CompileError::InvalidBuffer(buf))?;
        let o0 = u32::from(lane) * u32::from(b.elem_ty.bytes());
        Ok((b.elem_ty, o0, (b.block_bytes() as u32).saturating_add(o0)))
    }
    fn pconst(&mut self, c: i64) -> &mut WasmBuf {
        let DagMode::I64x2(h, _, _) = self.mode else { return self.e.i64c(c) };
        if let Some(&(_, l)) = h.iter().find(|&&(v, _)| v == c) { self.e.get(l) } else { self.e.v128(c as u64) }
    }
    fn pval(&mut self, id: NodeId) -> Res<&mut WasmBuf> {
        let op = self.k.nodes.get(id).copied().ok_or(CompileError::InvalidNode(id))?;
        if let Op::Const(c) = op { return Ok(self.pconst(c)); }
        if matches!(op, Op::MemInit) { return Ok(self.pconst(0)); }
        self.e.get(self.loc(id)?);
        if matches!(&self.mode, DagMode::I64x2(_, _, m) if m.get(id) == Some(&true)) { self.pconst(1).simd(0x4E); }
        Ok(self.e)
    }
    fn pvals(&mut self, ids: &[NodeId]) -> Res<&mut WasmBuf> {
        for &id in ids { self.pval(id)?; }
        Ok(self.e)
    }
    fn store(&mut self, buf: u8, lane: u8, val: NodeId) -> Res<()> {
        let ((ty, o0, o1), b) = (self.buf_offs(buf, lane)?, u32::from(buf));
        let DagMode::I64x2(_, sc, _) = self.mode else {
            self.e.get(b);
            self.pval(val)?.mem(ty, o0, true);
            return Ok(());
        };
        self.pval(val)?.set(sc);
        for (li, off) in [(0u8, o0), (1u8, o1)] {
            let e = self.e.get(b).get(sc);
            if matches!(ty, ElemTy::I64 | ElemTy::U64) { e.smem(0x5B, 3, off).op(li); }
            else { e.simd(0x1D).op(li).mem(ty, off, true); }
        }
        Ok(())
    }
    fn drain_outputs(&mut self, sched: &ScheduleReport, idx: &mut usize, max: usize) -> Res<()> {
        while let Some(&(_, oi)) = sched.output_order.get(*idx).filter(|&&(s, _)| s <= max) {
            let o = self.k.outputs.get(oi).ok_or(CompileError::InvalidNode(oi))?;
            self.store(o.buf, o.lane, o.val)?;
            *idx += 1;
        }
        Ok(())
    }
    fn emit(&mut self, sched: &ScheduleReport) -> Res<()> {
        let mut out_idx = 0usize;
        for (step, &id) in sched.order.iter().enumerate() {
            self.drain_outputs(sched, &mut out_idx, step)?;
            let op = self.k.nodes.get(id).copied().ok_or(CompileError::InvalidNode(id))?;
            if matches!(op, Op::MemInit | Op::Const(_)) { continue; }
            if let Op::Store { buf, lane, val, .. } = op {
                self.store(buf, lane, val)?;
                continue;
            }
            let dst = self.loc(id)?;
            match op {
                Op::Load { buf, lane, .. } => {
                    let ((ty, o0, o1), b) = (self.buf_offs(buf, lane)?, u32::from(buf));
                    if matches!(self.mode, DagMode::Scalar(_)) { self.e.get(b).mem(ty, o0, false); }
                    else if matches!(ty, ElemTy::I64 | ElemTy::U64) {
                        self.e.get(b).get(b).smem(0x0A, 3, o0).smem(0x57, 3, o1).op(1);
                    } else { self.e.get(b).mem(ty, o0, false).simd(0x12).get(b).mem(ty, o1, false).simd(0x1E).op(1); }
                }
                Op::LoadLut { buf, idx } => {
                    let b = self.k.bufs.get(usize::from(buf)).ok_or(CompileError::InvalidBuffer(buf))?;
                    let BufAccess::LookupTable(len) = b.access else { return Err(CompileError::InvalidBuffer(buf)) };
                    let d = self.doms()?.get(idx).copied().unwrap_or_else(Domain::top);
                    self.e.get(u32::from(buf));
                    self.pval(idx)?;
                    if d.is_empty() || !d.is_nonneg() || d.hi >= len as i64 { self.e.trap(dst, len as i64).get(dst); }
                    self.e.op(0xA7);
                    if b.elem_ty.scale_shift() > 0 { self.e.i32c(i32::from(b.elem_ty.scale_shift())).op(0x74); }
                    self.e.op(0x6A).mem(b.elem_ty, 0, false);
                }
                Op::BoundsCheck { idx, limit } => {
                    self.doms()?;
                    self.pval(idx)?.trap(dst, limit);
                    continue;
                }
                Op::Popcnt(a) | Op::Tzcnt(a) => {
                    self.doms()?;
                    self.pval(a)?.op(if matches!(op, Op::Popcnt(_)) { 0x7B } else { 0x7A });
                }
                Op::Cmp(kind, a, b) => {
                    self.pvals(&[a, b])?;
                    let i = cmp_idx(kind, false);
                    if let DagMode::I64x2(_, _, is_mask) = &mut self.mode {
                        if kind.is_unsigned() { return Err(werr("unsigned i64x2 cmp unsupported")); }
                        self.e.simd(if i < 2 { 0xD6 + u32::from(i) } else { 0xD7 + u32::from(i >> 1) });
                        if let Some(m) = is_mask.get_mut(id) { *m = true; }
                    } else { self.e.ops(&[0x51 + i, 0xAD]); }
                }
                Op::Select { cond, t_val, f_val } => if let DagMode::I64x2(_, _, ref m) = self.mode {
                    let cm = m.get(cond) == Some(&true);
                    self.pvals(&[t_val, f_val])?;
                    if cm { self.e.get(self.loc(cond)?) } else {
                        self.pval(cond)?;
                        self.pconst(0).simd(0xD7)
                    }.simd(0x52);
                } else { self.pvals(&[f_val, t_val, cond])?.ops(&[0x50, 0x1B]); },
                _ => {
                    let (sc, _, v64, sh) = alu_opc(op).ok_or_else(|| werr("unsupported op in wasm lowering"))?;
                    let ([a, b, _], _) = op.children();
                    if let (Op::Rem(_, _), DagMode::Scalar(doms)) = (op, &self.mode) {
                        let has = |n, v| doms.get(n).copied().map_or(true, |d: Domain| d.is_empty() || d.contains(v));
                        if has(a, i64::MIN) && has(b, -1) {
                            self.pval(a)?.i64c(i64::MIN).op(0x51);
                            self.pval(b)?.i64c(-1).ops(&[0x51, 0x71, 0x04, 0x40, 0x00, 0x0B]);
                        }
                    }
                    match (sh, &self.mode) {
                        (Some(s), DagMode::Scalar(_)) => { self.pval(a)?.i64c(i64::from(s)).op(sc); }
                        (Some(s), DagMode::I64x2(..)) => { self.pval(a)?.i32c(i32::from(s)).simd(v64); }
                        (None, DagMode::Scalar(_)) => { self.pvals(&[a, b])?.op(sc); }
                        (None, DagMode::I64x2(..)) if v64 != 0 => { self.pvals(&[a, b])?.simd(v64); }
                        (None, DagMode::I64x2(..)) => return Err(werr(E64)),
                    }
                }
            }
            self.e.set(dst);
        }
        self.drain_outputs(sched, &mut out_idx, usize::MAX)
    }
}
#[derive(Clone, Copy)]
enum I32x4Op { Load(u8, ElemTy), Const(u32), Bin(u32, u32, u32), Sh(u32, u32, u8), Mask01(u32), Sel(u32, u32, u32) }
struct I32x4Plan { steps: Vec<(I32x4Op, bool)>, outputs: Vec<(u8, ElemTy, u32, bool)> }
struct I32x4Ctx<'a> {
    k: &'a Kernel, d: &'a [Domain], nf: &'a [bool], u: bool, memo: Vec<(LaneIds, u32)>, steps: Vec<(I32x4Op, bool)>,
}
impl<'a> I32x4Ctx<'a> {
    fn fit(&self, i: usize) -> bool { self.d.get(i).is_some_and(|d| if self.u { d.fits_u32() } else { d.fits_i32() }) }
    fn is_mask(&self, v: u32) -> bool { self.steps.get(v as usize).is_some_and(|s| s.1) }
    fn push(&mut self, op: I32x4Op, mask: bool) -> u32 {
        let id = self.steps.len() as u32;
        self.steps.push((op, mask));
        id
    }
    fn intern_const(&mut self, val: u32) -> u32 {
        self.steps.iter().position(|&(op, _)| matches!(op, I32x4Op::Const(c) if c == val))
            .map_or_else(|| self.push(I32x4Op::Const(val), false), |i| i as u32)
    }
    fn gather_kids(&self, ids: LaneIds, tag: Op<()>, fit: bool) -> Option<[LaneIds; 3]> {
        let mut out = [ZERO_LANES; 3];
        for (i, &id) in ids.iter().enumerate() {
            let (kids, cnt) = self.k.nodes.get(id).copied().filter(|o| o.map_ids(|_| ()) == tag)?.children();
            for (k, &kid) in kids.iter().take(cnt).enumerate() {
                if fit && !self.fit(kid) { return None; }
                if let Some(s) = out.get_mut(k).and_then(|a| a.get_mut(i)) { *s = kid; }
            }
        }
        Some(out)
    }
    fn match_val(&mut self, ids: LaneIds) -> Option<u32> {
        let v = self.match_lanes(ids)?;
        Some(if self.is_mask(v) { self.push(I32x4Op::Mask01(v), false) } else { v })
    }
    fn match_lanes(&mut self, ids: LaneIds) -> Option<u32> {
        if let Some(&(_, v)) = self.memo.iter().find(|&&(k, _)| k == ids) { return Some(v); }
        if ids.iter().any(|&i| self.nf.get(i) == Some(&true)) && !ids.iter().all(|&i| self.fit(i)) { return None; }
        let first = self.k.nodes.get(ids[0]).copied()?;
        let tag = first.map_ids(|_| ());
        let res = match first {
            Op::Const(c) => ids.iter().all(|&i| self.k.nodes.get(i) == Some(&Op::Const(c)))
                .then(|| self.intern_const(c as u32))?,
            Op::Load { buf, .. } => {
                let ty = self.k.bufs.get(usize::from(buf)).map(|b| b.elem_ty)
                    .filter(|t| matches!(t, ElemTy::I32 | ElemTy::U32 | ElemTy::I16 | ElemTy::U16))?;
                ids.iter().enumerate().all(|(li, &id)| matches!(self.k.nodes.get(id),
                    Some(&Op::Load { mem, buf: b2, lane })
                        if b2 == buf && usize::from(lane) == li && self.k.nodes.get(mem) == Some(&Op::MemInit)
                )).then(|| self.push(I32x4Op::Load(buf, ty), false))?
            }
            Op::Add(_, _) | Op::Sub(_, _) | Op::Mul(_, _) | Op::BitAnd(_, _) => {
                let [la, lb, _] = self.gather_kids(ids, tag, false)?;
                let m32 = |a: &LaneIds| a.iter().all(|&n| self.k.nodes.get(n) == Some(&Op::Const(0xFFFF_FFFF)));
                if matches!(first, Op::BitAnd(_, _)) && (m32(&lb) || m32(&la)) {
                    self.match_val(if m32(&lb) { la } else { lb })?
                } else {
                    let (va, vb) = (self.match_val(la)?, self.match_val(lb)?);
                    self.push(I32x4Op::Bin(alu_opc(first)?.1, va, vb), false)
                }
            }
            Op::Shl(_, s) | Op::Shr(_, s) if s < 32 => {
                let shr = matches!(first, Op::Shr(_, _));
                let va = self.match_val(self.gather_kids(ids, tag, shr && s > 0)?[0])?;
                self.push(I32x4Op::Sh(0xAB + u32::from(shr) * (1 + u32::from(self.u)), va, s), false)
            }
            Op::Cmp(kind, _, _) if !kind.is_unsigned() || self.u => {
                let [la, lb, _] = self.gather_kids(ids, tag, true)?;
                let (va, vb) = (self.match_val(la)?, self.match_val(lb)?);
                self.push(I32x4Op::Bin(0x37 + u32::from(cmp_idx(kind, self.u)), va, vb), true)
            }
            Op::Select { .. } => {
                let [lc, lt, lf] = self.gather_kids(ids, tag, false)?;
                let (vc, vt, vf) = (self.match_lanes(lc)?, self.match_val(lt)?, self.match_val(lf)?);
                let mc = if self.is_mask(vc) { vc } else {
                    let z = self.intern_const(0);
                    self.push(I32x4Op::Bin(0x38, vc, z), true)
                };
                self.push(I32x4Op::Sel(mc, vt, vf), false)
            }
            _ => return None,
        };
        self.memo.push((ids, res));
        Some(res)
    }
}
fn try_plan_i32x4(k: &Kernel, sched: &ScheduleReport, doms: &[Domain]) -> Option<I32x4Plan> {
    if k.outputs.is_empty()
        || k.bufs.iter().any(|b| matches!(b.access, BufAccess::LookupTable(_)) || usize::from(b.lanes) != LANES)
        || sched.order.iter().any(|&id| matches!(k.nodes.get(id), Some(Op::Store { .. } | Op::LoadLut { .. }
            | Op::BoundsCheck { .. } | Op::Div(_, _) | Op::Rem(_, _)))
            || matches!(k.nodes.get(id), Some(&Op::Load { mem, .. }) if k.nodes.get(mem) != Some(&Op::MemInit)))
    { return None; }
    let mut outs: Vec<_> = k.bufs.iter().filter(|b| b.access == BufAccess::MutNoAlias)
        .map(|b| matches!(b.elem_ty, ElemTy::I32 | ElemTy::U32 | ElemTy::I64 | ElemTy::U64)
            .then_some((b.id, b.elem_ty, [usize::MAX; LANES]))).collect::<Option<_>>()?;
    for o in &k.outputs {
        let s = outs.iter_mut().find(|g| g.0 == o.buf)?.2.get_mut(usize::from(o.lane)).filter(|s| **s == usize::MAX)?;
        *s = o.val;
    }
    if outs.is_empty() || outs.iter().any(|g| g.2.contains(&usize::MAX)) { return None; }
    let mut nf = vec![false; k.nodes.len()];
    for g in &outs { if matches!(g.1, ElemTy::I64 | ElemTy::U64) { for &v in &g.2 { if let Some(s) = nf.get_mut(v) { *s = true } } } }
    for &id in sched.order.iter().rev() {
        let sl: &[NodeId] = match k.nodes.get(id).copied() {
            Some(Op::Cmp(_, a, b)) => &[a, b],
            Some(Op::Shr(a, s)) if s > 0 => &[a],
            Some(Op::Select { cond, t_val, f_val }) if nf.get(id) == Some(&true) => &[cond, t_val, f_val],
            Some(Op::Select { cond, .. }) => &[cond],
            _ => &[],
        };
        for &n in sl { if let Some(s) = nf.get_mut(n) { *s = true } }
    }
    for u in [true, false] {
        let mut ctx = I32x4Ctx { k, d: doms, nf: &nf, u, memo: Vec::new(), steps: Vec::new() };
        if let Some(outputs) = outs.iter().map(|&(buf, ty, lanes)| {
            let v = ctx.match_val(lanes)?;
            let sgn = matches!(ty, ElemTy::I64 | ElemTy::U64) && {
                let s = lanes.iter().all(|&id| doms.get(id).copied().is_some_and(Domain::fits_i32));
                let u = lanes.iter().all(|&id| doms.get(id).copied().is_some_and(Domain::fits_u32));
                (s || u).then_some(!u)?
            };
            Some((buf, ty, v, sgn))
        }).collect() { return Some(I32x4Plan { steps: ctx.steps, outputs }); }
    }
    None
}
impl I32x4Plan {
    fn emit_consts(&self, e: &mut WasmBuf, v: u32) {
        for (sid, &(op, _)) in self.steps.iter().enumerate() {
            if let I32x4Op::Const(c) = op { e.v128(u64::from(c) * 0x1_0000_0001).set(v + sid as u32); }
        }
    }
    fn emit_both(&self, e: &mut WasmBuf, v: u32) -> Res<()> {
        for h in 0..2u32 {
            for (sid, &(step, _)) in self.steps.iter().enumerate() {
                match step {
                    I32x4Op::Const(_) => continue,
                    I32x4Op::Load(b, t) => {
                        let (s, a) = if t == ElemTy::U16 { (4, 1) } else if t == ElemTy::I16 { (3, 1) } else { (0, 2) };
                        e.get(u32::from(b)).smem(s, a, h * (4 << a))
                    }
                    I32x4Op::Bin(sub, a, b) => e.get(v + a).get(v + b).simd(sub),
                    I32x4Op::Sh(sub, a, s) => e.get(v + a).i32c(i32::from(s & 31)).simd(sub),
                    I32x4Op::Mask01(m) => e.get(v + m).v128(0x1_0000_0001).simd(0x4E),
                    I32x4Op::Sel(mc, t, f) => e.get(v + t).get(v + f).get(v + mc).simd(0x52),
                }.set(v + sid as u32);
            }
            for &(b, t, s, sgn) in &self.outputs {
                if matches!(t, ElemTy::I64 | ElemTy::U64) {
                    let base = if sgn { 0xC7 } else { 0xC9 };
                    for lh in 0..2 { e.get(b.into()).get(v + s).simd(base + lh).smem(0x0B, 3, h * 32 + lh * 16); }
                } else { e.get(b.into()).get(v + s).smem(0x0B, 2, h * 16); }
            }
        }
        Ok(())
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum ScalarSrc { Const(u32), Buf(u8, u32) }
enum HorizPlan {
    Ballot {
        slots: u8, mask: Option<ScalarSrc>, tag: ScalarSrc, cmp_ne: bool,
        lanes: u32, out_buf: u8, out_ty: ElemTy,
    },
    PrefixEq { a: u8, b: u8, lanes: u32, out_buf: u8, out_ty: ElemTy },
}
fn clit(k: &Kernel, id: NodeId) -> Option<i64> {
    match k.nodes.get(id).copied() { Some(Op::Const(c)) => Some(c), _ => None }
}
fn strip_wide_mask(k: &Kernel, mut id: NodeId, keep_bits: u64) -> NodeId {
    for _ in 0..4 {
        let Some(Op::BitAnd(a, b)) = k.nodes.get(id).copied() else { break };
        let ok = |x| clit(k, x).is_some_and(|c| ((c as u64) & keep_bits) == keep_bits);
        if ok(b) { id = a; } else if ok(a) { id = b; } else { break; }
    }
    id
}
fn pow2_bit(c: i64, limit: usize) -> Option<usize> {
    let u = c as u64;
    (u.is_power_of_two() && (u.trailing_zeros() as usize) < limit).then_some(u.trailing_zeros() as usize)
}
fn unwrap_bool(k: &Kernel, id: NodeId) -> NodeId {
    let id = strip_wide_mask(k, id, 1);
    match k.nodes.get(id).copied() {
        Some(Op::Select { cond, t_val, f_val }) if clit(k, t_val) == Some(1) && clit(k, f_val) == Some(0) =>
            strip_wide_mask(k, cond, 1),
        _ => id,
    }
}
fn collect_bit_terms(k: &Kernel, root: NodeId, n: usize) -> Option<Vec<NodeId>> {
    let keep = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    let (mut slots, mut stack) = (vec![usize::MAX; n], vec![root]);
    while let Some(raw) = stack.pop() {
        let id = strip_wide_mask(k, raw, keep);
        let (bit, val) = match *k.nodes.get(id)? {
            Op::Const(0) => continue,
            Op::BitOr(a, b) | Op::Add(a, b) => { stack.push(a); stack.push(b); continue; }
            Op::Shl(c, s) if usize::from(s) < n => (usize::from(s), c),
            Op::Mul(a, b) => if let Some(bt) = clit(k, b).and_then(|v| pow2_bit(v, n)) { (bt, a) }
                else if let Some(bt) = clit(k, a).and_then(|v| pow2_bit(v, n)) { (bt, b) } else { return None },
            Op::Select { cond, t_val, f_val } if clit(k, f_val) == Some(0) =>
                (clit(k, t_val).and_then(|v| pow2_bit(v, n))?, cond),
            Op::Cmp(..) => (0, id),
            _ => return None,
        };
        if *slots.get(bit)? != usize::MAX { return None; }
        slots[bit] = unwrap_bool(k, val);
    }
    (!slots.contains(&usize::MAX)).then_some(slots)
}
fn match_scalar32(k: &Kernel, raw: NodeId, ty: ElemTy) -> Option<ScalarSrc> {
    let id = strip_wide_mask(k, raw, if ty == ElemTy::U32 { 0xFFFF_FFFF } else { u64::MAX });
    match *k.nodes.get(id)? {
        Op::Const(c) => {
            let ok = if ty == ElemTy::U32 { c >= 0 && c <= i64::from(u32::MAX) }
                else { c >= i64::from(i32::MIN) && c <= i64::from(i32::MAX) };
            ok.then_some(ScalarSrc::Const(c as u32))
        }
        Op::Load { mem, buf, lane } if k.nodes.get(mem) == Some(&Op::MemInit) => {
            let b = k.bufs.get(usize::from(buf))?;
            (b.access == BufAccess::ReadOnly && b.elem_ty == ty && lane < b.lanes)
                .then_some(ScalarSrc::Buf(buf, u32::from(lane) * 4))
        }
        _ => None,
    }
}
fn match_slot32(k: &Kernel, raw: NodeId, lane: usize, lanes: usize) -> Option<(u8, ElemTy, Option<ScalarSrc>)> {
    let as_load = |id: NodeId| -> Option<(u8, ElemTy)> {
        let Op::Load { mem, buf, lane: lx } = *k.nodes.get(id)? else { return None };
        let b = k.bufs.get(usize::from(buf))?;
        (k.nodes.get(mem) == Some(&Op::MemInit) && usize::from(lx) == lane && usize::from(b.lanes) == lanes
            && b.access == BufAccess::ReadOnly && matches!(b.elem_ty, ElemTy::U32 | ElemTy::I32))
            .then_some((buf, b.elem_ty))
    };
    if let Some((buf, ty)) = as_load(raw) { return Some((buf, ty, None)); }
    let id = strip_wide_mask(k, raw, 0xFFFF_FFFF);
    if let Some((buf, ElemTy::U32)) = as_load(id) { return Some((buf, ElemTy::U32, None)); }
    let Op::BitAnd(a, b) = *k.nodes.get(id)? else { return None };
    for (s_node, m_node) in [(a, b), (b, a)] {
        let Some((buf, ty)) = as_load(s_node) else { continue };
        if id != raw && ty != ElemTy::U32 { continue; }
        if let Some(m) = match_scalar32(k, m_node, ty) {
            return Some((buf, ty, (!matches!(m, ScalarSrc::Const(u32::MAX))).then_some(m)));
        }
    }
    None
}
fn try_plan_ballot(k: &Kernel, out_buf: u8, out_ty: ElemTy, root: NodeId) -> Option<HorizPlan> {
    for lanes in [16usize, 8, 4] {
        let Some(terms) = collect_bit_terms(k, root, lanes) else { continue };
        for swap in [false, true] {
            let mut state: Option<(u8, ElemTy, Option<ScalarSrc>, ScalarSrc, bool)> = None;
            let mut ok = true;
            for (lane, &tid) in terms.iter().enumerate() {
                let Some(Op::Cmp(ck, a, b)) = k.nodes.get(tid).copied() else { ok = false; break; };
                if !matches!(ck, CmpKind::Eq | CmpKind::Ne) { ok = false; break; }
                let (sl, tg) = if swap { (b, a) } else { (a, b) };
                let Some((sbuf, sty, mask)) = match_slot32(k, sl, lane, lanes) else { ok = false; break; };
                let Some(tag) = match_scalar32(k, tg, sty) else { ok = false; break; };
                let cur = (sbuf, sty, mask, tag, ck == CmpKind::Ne);
                match state {
                    None => state = Some(cur),
                    Some(prev) if prev == cur => {}
                    _ => { ok = false; break; }
                }
            }
            if let (true, Some((slots, _, mask, tag, cmp_ne))) = (ok, state) {
                return Some(HorizPlan::Ballot {
                    slots, mask, tag, cmp_ne, lanes: lanes as u32, out_buf, out_ty,
                });
            }
        }
    }
    None
}
fn unwrap_inv_mask(k: &Kernel, id: NodeId, need: u64) -> Option<NodeId> {
    let ok = |n| clit(k, n).is_some_and(|c| ((c as u64) & need) == need);
    match *k.nodes.get(id)? {
        Op::BitXor(a, b) if ok(b) => Some(a),
        Op::BitXor(a, b) | Op::Sub(a, b) if ok(a) => Some(b),
        _ => None,
    }
}
fn try_plan_prefix_eq(k: &Kernel, out_buf: u8, out_ty: ElemTy, root: NodeId) -> Option<HorizPlan> {
    let Op::Tzcnt(diff) = *k.nodes.get(strip_wide_mask(k, root, 0xFFFF_FFFF))? else { return None };
    for lanes in [64usize, 32, 16] {
        let low = if lanes == 64 { u64::MAX } else { (1u64 << lanes) - 1 };
        let (mask_root, want_ck) = if lanes == 64 {
            match unwrap_inv_mask(k, diff, u64::MAX) {
                Some(inner) => (inner, CmpKind::Eq),
                None => (diff, CmpKind::Ne),
            }
        } else {
            let sent = 1i64 << lanes;
            let sent_inv = match *k.nodes.get(diff)? {
                Op::BitOr(a, b) | Op::Add(a, b) if clit(k, b) == Some(sent) => Some(a),
                Op::BitOr(a, b) | Op::Add(a, b) if clit(k, a) == Some(sent) => Some(b),
                _ => None,
            };
            if let Some(raw_inv) = sent_inv {
                let inv = strip_wide_mask(k, raw_inv, low);
                match unwrap_inv_mask(k, inv, low) {
                    Some(inner) => (inner, CmpKind::Eq),
                    None => (inv, CmpKind::Ne),
                }
            } else {
                let need = low | (sent as u64);
                let Some(inner) = unwrap_inv_mask(k, strip_wide_mask(k, diff, need), need) else { continue };
                (inner, CmpKind::Eq)
            }
        };
        let Some(terms) = collect_bit_terms(k, mask_root, lanes) else { continue };
        let (mut ba, mut bb, mut ok) = (u8::MAX, u8::MAX, true);
        for (lane, &tid) in terms.iter().enumerate() {
            let Some(Op::Cmp(ck, x, y)) = k.nodes.get(tid).copied() else { ok = false; break; };
            if ck != want_ck { ok = false; break; }
            let (x, y) = (strip_wide_mask(k, x, 0xFF), strip_wide_mask(k, y, 0xFF));
            let (Some(Op::Load { mem: mx, buf: bx, lane: lx }), Some(Op::Load { mem: my, buf: by, lane: ly })) =
                (k.nodes.get(x).copied(), k.nodes.get(y).copied()) else { ok = false; break; };
            if k.nodes.get(mx) != Some(&Op::MemInit) || k.nodes.get(my) != Some(&Op::MemInit)
                || usize::from(lx) != lane || usize::from(ly) != lane { ok = false; break; }
            if lane == 0 { (ba, bb) = (bx, by); }
            else if (bx, by) != (ba, bb) && (bx, by) != (bb, ba) { ok = false; break; }
        }
        if ok && [ba, bb].iter().all(|&b| k.bufs.get(usize::from(b)).is_some_and(|d|
            d.access == BufAccess::ReadOnly && d.elem_ty == ElemTy::U8 && usize::from(d.lanes) == lanes)) {
            return Some(HorizPlan::PrefixEq { a: ba, b: bb, lanes: lanes as u32, out_buf, out_ty });
        }
    }
    None
}
fn try_plan_horiz(k: &Kernel, sched: &ScheduleReport) -> Option<HorizPlan> {
    if k.outputs.len() != 1 || k.bufs.iter().filter(|b| b.access == BufAccess::MutNoAlias).count() != 1
        || k.bufs.iter().any(|b| matches!(b.access, BufAccess::LookupTable(_)))
        || sched.order.iter().any(|&id| matches!(k.nodes.get(id), Some(Op::Store { .. } | Op::LoadLut { .. }
            | Op::BoundsCheck { .. } | Op::Div(_, _) | Op::Rem(_, _)))
            || matches!(k.nodes.get(id), Some(&Op::Load { mem, .. }) if k.nodes.get(mem) != Some(&Op::MemInit)))
    { return None; }
    let o = k.outputs[0];
    let ob = k.bufs.get(usize::from(o.buf))?;
    if ob.access != BufAccess::MutNoAlias || ob.lanes != 1 || o.lane != 0
        || !matches!(ob.elem_ty, ElemTy::U32 | ElemTy::I32 | ElemTy::U64 | ElemTy::I64)
    { return None; }
    try_plan_prefix_eq(k, ob.id, ob.elem_ty, o.val).or_else(|| try_plan_ballot(k, ob.id, ob.elem_ty, o.val))
}
impl HorizPlan {
    fn extra_v128_locals(&self) -> u32 {
        match *self {
            Self::Ballot { lanes, mask, .. } if lanes > 4 => 1 + u32::from(mask.is_some()),
            _ => 0,
        }
    }
    fn emit_splat(e: &mut WasmBuf, src: ScalarSrc) {
        match src {
            ScalarSrc::Const(v) => e.i32c(v as i32).simd(0x11),
            ScalarSrc::Buf(b, off) => e.get(u32::from(b)).op_u(0x28, 2).uleb(off).simd(0x11),
        };
    }
    fn emit(&self, e: &mut WasmBuf, vbase: u32) -> Res<()> {
        match *self {
            Self::Ballot { slots, mask, tag, cmp_ne, lanes, out_buf, out_ty } => {
                let cache = lanes > 4;
                if cache {
                    Self::emit_splat(e, tag);
                    e.set(vbase);
                    if let Some(m) = mask {
                        Self::emit_splat(e, m);
                        e.set(vbase + 1);
                    }
                }
                e.get(u32::from(out_buf));
                for chunk in 0..(lanes / 4) {
                    e.get(u32::from(slots)).smem(0x00, 2, chunk * 16);
                    if let Some(m) = mask {
                        if cache { e.get(vbase + 1); } else { Self::emit_splat(e, m); }
                        e.simd(0x4E);
                    }
                    if cache { e.get(vbase); } else { Self::emit_splat(e, tag); }
                    e.simd(if cmp_ne { 0x38 } else { 0x37 }).simd(0xA4);
                    if chunk > 0 { e.i32c((chunk * 4) as i32).op(0x74).op(0x72); }
                }
                if matches!(out_ty, ElemTy::U32 | ElemTy::I32) { e.op_u(0x36, 2).uleb(0); }
                else { e.op(0xAD).op_u(0x37, 3).uleb(0); }
            }
            Self::PrefixEq { a, b, lanes, out_buf, out_ty } => {
                e.get(u32::from(out_buf));
                for chunk in 0..(lanes / 16) {
                    let off = chunk * 16;
                    e.get(u32::from(a)).smem(0x00, 0, off);
                    e.get(u32::from(b)).smem(0x00, 0, off);
                    e.simd(0x23).simd(0x64).op(0xAD);
                    if chunk > 0 { e.i64c(i64::from(off)).op(0x86).op(0x84); }
                }
                e.i64c(-1).op(0x85);
                if lanes < 64 { e.i64c(1i64 << lanes).op(0x84); }
                e.op(0x7A).mem(out_ty, 0, true);
            }
        }
        Ok(())
    }
}
fn finish_body(cnt: u32, ty: u8, code: &[u8]) -> Vec<u8> {
    let mut b = WasmBuf::default();
    if cnt > 0 { b.op(1).uleb(cnt).op(ty) } else { b.op(0) }.ops(code).op(0x0B);
    b.0
}
fn emit_batch_loop(e: &mut WasmBuf, k: &Kernel, step: usize, body: impl FnOnce(&mut WasmBuf) -> Res<()>) -> Res<()> {
    let (n, (lim, cmp)) = (k.bufs.len() as u32, if step == 2 { (2, 0x48) } else { (0, 0x4C) });
    e.ops(&[0x02, 0x40, 0x03, 0x40]).get(n).i32c(lim).op(cmp).op_u(0x0D, 1);
    body(e)?;
    for (i, b) in k.bufs.iter().enumerate().filter(|(_, b)| !matches!(b.access, BufAccess::LookupTable(_))) {
        e.get(i as u32).i32c(b.block_bytes().saturating_mul(step) as i32).op(0x6A).set(i as u32);
    }
    e.get(n).i32c(step as i32).op(0x6B).set(n).op_u(0x0C, 0).ops(&[0x0B, 0x0B]);
    Ok(())
}
struct LoweredKernel { ks: String, bs: String, nb: usize, sb: Vec<u8>, bb: Vec<u8>, mode: WasmVectorMode }
fn lower_kernel_pair(k: &Kernel, sched: &ScheduleReport, doms: &[Domain], single_fidx: u32) -> Res<LoweredKernel> {
    let (nb, n_loc) = (k.bufs.len(), k.bufs.len() as u32);
    let (mut sf, mut bf) = (WasmBuf::default(), WasmBuf::default());
    let (sb, bb, mode) = if let Some(plan) = try_plan_i32x4(k, sched, doms) {
        let nv = plan.steps.len() as u32;
        plan.emit_consts(&mut sf, n_loc);
        plan.emit_both(&mut sf, n_loc)?;
        plan.emit_consts(&mut bf, n_loc + 1);
        emit_batch_loop(&mut bf, k, 1, |e| plan.emit_both(e, n_loc + 1))?;
        (finish_body(nv, 0x7B, &sf.0), finish_body(nv, 0x7B, &bf.0), WasmVectorMode::HorizontalI32x4)
    } else if let Some(plan) = try_plan_horiz(k, sched) {
        let nv = plan.extra_v128_locals();
        plan.emit(&mut sf, n_loc)?;
        emit_batch_loop(&mut bf, k, 1, |e| plan.emit(e, n_loc + 1))?;
        (finish_body(nv, 0x7B, &sf.0), finish_body(nv, 0x7B, &bf.0), WasmVectorMode::HorizontalI32x4)
    } else {
        let (sl, sn) = alloc_ssa_locals(k, sched, n_loc)?;
        DagEmit { e: &mut sf, k, locs: &sl, mode: DagMode::Scalar(doms) }.emit(sched)?;
        let (sb, (bl, bn)) = (finish_body(sn, 0x7E, &sf.0), alloc_ssa_locals(k, sched, n_loc + 1)?);
        if can_plan_i64x2(k, sched) {
            let hb = n_loc + 1 + bn;
            let hc: Vec<(i64, u32)> = collect_hoisted_consts_i64(k, sched)
                .into_iter().enumerate().map(|(i, c)| (c, hb + i as u32)).collect();
            let sc = hb + hc.len() as u32;
            for &(c, loc) in &hc { bf.v128(c as u64).set(loc); }
            emit_batch_loop(&mut bf, k, 2, |e|
                DagEmit { e, k, locs: &bl, mode: DagMode::I64x2(&hc, sc, vec![false; k.nodes.len()]) }.emit(sched))?;
            bf.get(n_loc).i32c(0).ops(&[0x4A, 0x04, 0x40]);
            for idx in 0..nb { bf.get(idx as u32); }
            bf.op_u(0x10, single_fidx).op(0x0B);
            (sb, finish_body(bn + hc.len() as u32 + 1, 0x7B, &bf.0), WasmVectorMode::VerticalI64x2)
        } else {
            emit_batch_loop(&mut bf, k, 1, |e| DagEmit { e, k, locs: &bl, mode: DagMode::Scalar(doms) }.emit(sched))?;
            (sb, finish_body(bn, 0x7E, &bf.0), WasmVectorMode::ScalarI64)
        }
    };
    Ok(LoweredKernel { ks: format!("zero_cc_{}", k.name), bs: format!("zero_cc_{}_batch", k.name), nb, sb, bb, mode })
}
fn assemble_wasm_module(lowered: &[LoweredKernel], mem_pages: u32, imp: bool) -> Vec<u8> {
    let [mut ts, mut fs, mut es, mut cs] = std::array::from_fn(|_| WasmBuf::default());
    let fn_count = (lowered.len() * 2) as u32;
    for b in [&mut ts, &mut fs, &mut cs] { b.uleb(fn_count); }
    es.uleb(fn_count + u32::from(!imp));
    if !imp { es.export("memory", 2, 0); }
    for (idx, lk) in lowered.iter().enumerate() {
        let f = (idx * 2) as u32;
        for n in [lk.nb, lk.nb + 1] {
            ts.op_u(0x60, n as u32);
            ts.0.resize(ts.0.len() + n, 0x7F);
            ts.op(0x00);
        }
        fs.uleb(f).uleb(f + 1);
        es.export(&lk.ks, 0, f).export(&lk.bs, 0, f + 1);
        cs.len_bytes(&lk.sb).len_bytes(&lk.bb);
    }
    let (mut out, mut ms) = (WasmBuf::default(), WasmBuf::default());
    out.ops(&WASM_MAGIC_VERSION).sec(1, &ts.0);
    if imp { ms.op(1).len_bytes(b"env").len_bytes(b"memory").ops(&[2, 0]).uleb(mem_pages.max(1)); }
    else { ms.ops(&[1, 0]).uleb(mem_pages); }
    if imp { out.sec(2, &ms.0).sec(3, &fs.0) } else { out.sec(3, &fs.0).sec(5, &ms.0) }.sec(7, &es.0).sec(10, &cs.0);
    out.0
}
fn lower_one(k: &Kernel, budget: RegBudget, optimize: bool, fidx: u32) -> Res<LoweredKernel> {
    k.validate()?;
    let opt = if optimize { optimize_kernel(k)? } else { k.clone() };
    lower_kernel_pair(&opt, &schedule_and_verify(&opt, budget)?, &opt.infer_domains(), fidx)
}
pub fn compile_kernel_wasm_opts(k: &Kernel, b: RegBudget, opt: bool) -> Res<CompiledWasm> {
    let lk = lower_one(k, b, opt, 0)?;
    let wasm_bytes = assemble_wasm_module(std::slice::from_ref(&lk), WASM_DEFAULT_MEM_PAGES, false);
    let summary = verify_wasm_module(&wasm_bytes)?;
    Ok(CompiledWasm { kernel_sym: lk.ks, batch_sym: lk.bs, wasm_bytes, vector_mode: lk.mode, summary })
}
pub fn compile_kernel_wasm(k: &Kernel, b: RegBudget) -> Res<CompiledWasm> { compile_kernel_wasm_opts(k, b, true) }
pub fn compile_rust_to_wasm(src: &str, budget: RegBudget) -> Res<CompiledWasm> {
    compile_kernel_wasm(&parse_rust_kernel(src)?, budget)
}
pub fn compile_kernels_wasm_with_memory(ks: &[Kernel], b: RegBudget, imp: bool) -> Res<(Vec<u8>, WasmSummary)> {
    if ks.is_empty() { return Err(werr("cannot emit wasm module with zero kernels")); }
    let lks: Res<Vec<_>> = ks.iter().enumerate().map(|(i, k)| lower_one(k, b, true, (i * 2) as u32)).collect();
    let bytes = assemble_wasm_module(&lks?, if imp { 1 } else { WASM_DEFAULT_MEM_PAGES }, imp);
    let sum = verify_wasm_module(&bytes)?;
    Ok((bytes, sum))
}
pub fn compile_kernels_wasm(ks: &[Kernel], b: RegBudget) -> Res<(Vec<u8>, WasmSummary)> {
    compile_kernels_wasm_with_memory(ks, b, false)
}
struct WasmReader<'a> { b: &'a [u8], p: usize }
impl<'a> WasmReader<'a> {
    fn byte(&mut self) -> Res<u8> {
        let b = self.b.get(self.p).copied().ok_or_else(|| werr("wasm unexpected EOF"))?;
        self.p += 1;
        Ok(b)
    }
    fn slice(&mut self, len: usize, msg: &str) -> Res<&'a [u8]> {
        let end = self.p.checked_add(len).ok_or_else(|| werr(msg))?;
        let s = self.b.get(self.p..end).ok_or_else(|| werr(msg))?;
        self.p = end;
        Ok(s)
    }
    fn leb(&mut self, max: usize, u32_chk: bool) -> Res<u32> {
        let (mut val, mut sh) = (0u32, 0u32);
        for _ in 0..max {
            let b = self.byte()?;
            if u32_chk && sh == 28 && (b & 0xF0) != 0 { return Err(werr("wasm uleb32 overflow")); }
            if u32_chk { val |= u32::from(b & 0x7F) << (sh & 31); }
            sh += 7;
            if (b & 0x80) == 0 { return Ok(val); }
        }
        Err(werr("wasm leb exceeds max byte width"))
    }
    fn uleb(&mut self) -> Res<u32> { self.leb(5, true) }
    fn vty(&mut self) -> Res<()> { if matches!(self.byte()?, 0x7B..=0x7F) { Ok(()) } else { Err(werr("bad valtype")) } }
    fn vtys(&mut self) -> Res<()> { (0..self.uleb()?).try_for_each(|_| self.vty()) }
    fn name(&mut self) -> Res<String> {
        let n = self.uleb()? as usize;
        std::str::from_utf8(self.slice(n, "wasm name truncated")?).map(str::to_string).map_err(|_| werr("wasm UTF-8"))
    }
    fn memarg(&mut self, max: u32) -> Res<()> {
        if self.uleb()? > max { Err(werr("wasm memarg align exceeds width")) } else { self.uleb().map(|_| ()) }
    }
    fn mem_limits(&mut self) -> Res<u32> {
        let (f, min) = (self.byte()?, self.uleb()?);
        if f == 0 || (f == 1 && self.uleb()? >= min) { Ok(min) } else { Err(werr("wasm invalid memory limits")) }
    }
    fn skip_op(&mut self, simd: bool, op: u32) -> Res<()> {
        match (simd, op) {
            (false, 0x00 | 0x01 | 0x0F | 0x1A | 0x1B | 0x45..=0x6C | 0x71..=0x7E | 0x83..=0x8A | 0xA7..=0xC4)
            | (true, 0x0F..=0x14 | 0x23..=0x53 | 0x5C..=0xFF) => Ok(()),
            (false, 0x20..=0x24) => self.uleb().map(|_| ()),
            (false, 0x2C | 0x2D | 0x30 | 0x31 | 0x3A | 0x3C) | (true, 0x07) => self.memarg(0),
            (false, 0x2E | 0x2F | 0x32 | 0x33 | 0x3B | 0x3D) | (true, 0x08) => self.memarg(1),
            (false, 0x28 | 0x34..=0x36 | 0x3E) | (true, 0x09) => self.memarg(2),
            (false, 0x29 | 0x37) | (true, 0x01..=0x06 | 0x0A) => self.memarg(3),
            (true, 0x00 | 0x0B) => self.memarg(4),
            (false, 0x41 | 0x42) => self.leb(if op == 0x41 { 5 } else { 10 }, false).map(|_| ()),
            (true, 0x0C | 0x0D) => self.slice(16, "wasm v128 immediate truncated").map(|_| ()),
            (true, 0x15..=0x22) => self.byte().map(|_| ()),
            (true, 0x54..=0x5B) => {
                self.memarg((op - 0x54) & 3)?;
                if self.byte()? > if op & 3 == 3 { 1 } else { u8::MAX } { Err(werr("v128 lane OOB")) } else { Ok(()) }
            }
            _ => Err(werr(format!("wasm unsupported opcode 0x{op:x}"))),
        }
    }
}
fn verify_code_body(body: &[u8], func_count: usize, tot: &mut usize, simd: &mut usize, div: &mut usize) -> Res<()> {
    let mut r = WasmReader { b: body, p: 0 };
    (0..r.uleb()?).try_for_each(|_| r.uleb().and_then(|_| r.vty()))?;
    let mut depth = 1usize;
    while r.p < body.len() {
        let op = r.byte()?;
        *tot += 1;
        match op {
            0x02..=0x04 => if matches!(r.byte()?, 0x40 | 0x7B..=0x7F) { depth += 1 }
                else { return Err(werr("wasm invalid blocktype")); },
            0x05 => if depth < 2 { return Err(werr("wasm stray else outside if block")); },
            0x0B => {
                depth = depth.checked_sub(1).ok_or_else(|| werr("wasm unbalanced end"))?;
                if depth == 0 && r.p != body.len() { return Err(werr("wasm trailing bytes after function end")); }
            }
            0x0C | 0x0D => if (r.uleb()? as usize) >= depth { return Err(werr("wasm branch label exceeds depth")); },
            0x10 => if (r.uleb()? as usize) >= func_count { return Err(werr("wasm call target out of bounds")); },
            0x6D..=0x70 | 0x7F..=0x82 => *div += 1,
            0xFD => {
                *simd += 1;
                let sub = r.uleb()?;
                r.skip_op(true, sub)?;
            }
            _ => r.skip_op(false, u32::from(op))?,
        }
    }
    if depth != 0 { return Err(werr("wasm unbalanced block/loop/if without closing end")); }
    Ok(())
}
struct WasmVerifyState {
    nt: usize, nf: usize, nm: usize, nc: usize, mp: u32, imp: bool,
    tot: usize, simd: usize, div: usize, exports: Vec<WasmExport>,
}
fn verify_wasm_section(sid: u8, payload: &[u8], st: &mut WasmVerifyState) -> Res<()> {
    let mut r = WasmReader { b: payload, p: 0 };
    match sid {
        1 => {
            st.nt = r.uleb()? as usize;
            (0..st.nt).try_for_each(|_| if r.byte()? != 0x60 { Err(werr("wasm bad functype")) }
                else { (0..2).try_for_each(|_| r.vtys()) })?;
        }
        2 | 5 => {
            let n = r.uleb()? as usize;
            if sid == 5 && (st.imp || n == 0) { return Err(werr("wasm invalid memory section")); }
            for _ in 0..n {
                if sid == 2 && (r.name()? != "env" || r.name()? != "memory" || r.byte()? != 2) {
                    return Err(werr("wasm import section only permits env.memory"));
                }
                let p = r.mem_limits()?;
                if st.nm == 0 { st.mp = p; }
                st.nm += 1;
            }
            st.imp |= sid == 2 && n > 0;
        }
        3 => {
            st.nf = r.uleb()? as usize;
            (0..st.nf).try_for_each(|_| {
                if (r.uleb()? as usize) < st.nt { Ok(()) } else { Err(werr("func type OOB")) }
            })?;
        }
        7 => for _ in 0..r.uleb()? {
            let (name, k, i) = (r.name()?, r.byte()?, r.uleb()?);
            let ok = (k == 0 && (i as usize) < st.nf)
                || (k == 2 && (i as usize) < st.nm)
                || matches!(k, 1 | 3);
            if !ok { return Err(werr("wasm export index out of range")); }
            st.exports.push(WasmExport { name, kind: k, index: i });
        },
        10 => {
            st.nc = r.uleb()? as usize;
            if st.nc != st.nf { return Err(werr("wasm code body count mismatches functions")); }
            for _ in 0..st.nc {
                let blen = r.uleb()? as usize;
                let body = r.slice(blen, "wasm code body truncated")?;
                verify_code_body(body, st.nf, &mut st.tot, &mut st.simd, &mut st.div)?;
            }
        }
        0 => r.p = payload.len(),
        _ => return Err(werr(format!("wasm unexpected section id {sid}"))),
    }
    if r.p != payload.len() { return Err(werr("wasm section payload length mismatch")); }
    Ok(())
}
pub fn verify_wasm_module(bytes: &[u8]) -> Res<WasmSummary> {
    if bytes.get(0..8) != Some(&WASM_MAGIC_VERSION) { return Err(werr("bad wasm magic or version")); }
    let (mut top, mut prev) = (WasmReader { b: bytes, p: 8 }, 0u8);
    let mut st = WasmVerifyState {
        nt: 0, nf: 0, nm: 0, nc: 0, mp: 0, imp: false, tot: 0, simd: 0, div: 0, exports: Vec::new(),
    };
    while top.p < bytes.len() {
        let (sid, slen) = (top.byte()?, top.uleb()? as usize);
        if sid != 0 && (sid <= prev || sid > 12) {
            return Err(werr("wasm out-of-order or duplicate section id"));
        }
        if sid != 0 { prev = sid; }
        let payload = top.slice(slen, "wasm section truncated")?;
        verify_wasm_section(sid, payload, &mut st)?;
    }
    if st.nt == 0 || st.nf == 0 || st.nm == 0 || st.nc != st.nf {
        return Err(werr("wasm module missing mandatory section"));
    }
    if !st.imp && !st.exports.iter().any(|e| e.kind == 2 && e.name == "memory") {
        return Err(werr("wasm no memory export"));
    }
    Ok(WasmSummary {
        type_count: st.nt, func_count: st.nf, mem_min_pages: st.mp, exports: st.exports,
        code_body_count: st.nc, total_insns: st.tot, simd_insns: st.simd, div_rem_insns: st.div,
        has_simd128: st.simd > 0, imports_memory: st.imp,
    })
}
pub fn verify_wasm_module_with_opts(bytes: &[u8], imp: bool) -> Res<WasmSummary> {
    let s = verify_wasm_module(bytes)?;
    if s.imports_memory == imp { Ok(s) }
    else { Err(werr(if imp { "wasm expected imported env.memory" } else { "wasm unexpectedly imported memory" })) }
}
#[cfg(test)]
mod horiz_tests {
    use super::*;
    use std::process::Command;
    fn run_node(wasm: &[u8], script: &str) -> String {
        let p = std::env::temp_dir().join(format!("zcc_wasm_horiz_{}.wasm", std::process::id()));
        std::fs::write(&p, wasm).expect("write wasm");
        let out = Command::new("node").args(["-e", script]).arg(&p).output().expect("run node");
        let _ = std::fs::remove_file(&p);
        assert!(out.status.success(), "node failed: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }
    #[test]
    fn wasm_simd128_horiz_ballot_and_prefix_eq_live_node() {
        let mut js = String::from(
            "const fs=require('fs');const m=new WebAssembly.Module(fs.readFileSync(process.argv[1]));\
             const e=new WebAssembly.Instance(m).exports;const u8=new Uint8Array(e.memory.buffer);\
             const u32=new Uint32Array(e.memory.buffer);const out=[];",
        );
        let mut ks = Vec::new();
        for l in [4usize, 8, 16] {
            let src = format!(
                "pub fn ballot_{l}(slots: &[u32; {l}], mask: &[u32; 1], tag: &[u32; 1], out_m: &mut [u32; 1]) {{\
                 let (m, t) = (mask[0], tag[0]); let mut b = 0u32;\
                 for k in 0..{l}usize {{ b |= (((slots[k] & m) == t) as u32) << k; }}\
                 out_m[0] = b; }}"
            );
            let k = parse_rust_kernel(&src).expect("parse ballot");
            let cw = compile_kernel_wasm(&k, RegBudget::default()).expect("compile ballot");
            assert_eq!(cw.vector_mode, WasmVectorMode::HorizontalI32x4);
            assert!(cw.summary.has_simd128 && cw.summary.simd_insns >= 4);
            ks.push(k);
            js.push_str(&format!(
                "{{const L={l},nb=L+2,sb=0,mb=4096,tb=8192,ob=12288;\
                 for(let b=0;b<nb;b++){{const mv=0xFF00FF00>>>0,tv=(0xA5005A00+(b<<8))>>>0;\
                  u32[(mb>>2)+b]=mv;u32[(tb>>2)+b]=tv;let exp=0;\
                  for(let i=0;i<L;i++){{const hit=(b===nb-1)||(b>0&&b-1===i);\
                   const v=hit?(tv|0x00120034):((tv^0x01000000)>>>0);\
                   u32[(sb>>2)+b*L+i]=v>>>0;if(((v&mv)>>>0)===tv)exp|=(1<<i);}}\
                  e.zero_cc_ballot_{l}(sb+b*L*4,mb+b*4,tb+b*4,ob+b*4);\
                  if(u32[(ob>>2)+b]!==(exp>>>0))throw new Error('s_ballot_'+L+'_'+b);}}\
                 u32.fill(0,ob>>2,(ob>>2)+nb);e.zero_cc_ballot_{l}_batch(sb,mb,tb,ob,nb);\
                 for(let b=0;b<nb;b++){{const exp=b===0?0:(b===nb-1?((1<<L)-1):(1<<(b-1)));\
                  if(u32[(ob>>2)+b]!==(exp>>>0))throw new Error('b_ballot_'+L+'_'+b);}}out.push('B'+L);}}"
            ));
        }
        for l in [16usize, 32, 64] {
            let (ty, tail) = if l < 64 {
                ("u32", format!("let d = ((!eq) as u64) | (1u64 << {l}); out_n[0] = d.trailing_zeros() as u32;"))
            } else {
                ("u64", "out_n[0] = (!eq).trailing_zeros() as u32;".to_string())
            };
            let src = format!(
                "pub fn pre_{l}(a: &[u8; {l}], b: &[u8; {l}], out_n: &mut [u32; 1]) {{\
                 let mut eq = 0{ty}; for k in 0..{l}usize {{ eq |= ((a[k] == b[k]) as {ty}) << k; }} {tail} }}"
            );
            let k = parse_rust_kernel(&src).expect("parse prefix_eq");
            let cw = compile_kernel_wasm(&k, RegBudget::default()).expect("compile prefix_eq");
            assert_eq!(cw.vector_mode, WasmVectorMode::HorizontalI32x4);
            assert!(cw.summary.has_simd128 && cw.summary.simd_insns >= 4);
            ks.push(k);
            js.push_str(&format!(
                "{{const L={l},nb=L+1,ab=16384,bb=32768,ob=49152;\
                 for(let c=0;c<nb;c++){{for(let i=0;i<L;i++){{const v=(i*17+c)&255;\
                   u8[ab+c*L+i]=v;u8[bb+c*L+i]=i===c?(v^0xFF):v;}}\
                  e.zero_cc_pre_{l}(ab+c*L,bb+c*L,ob+c*4);\
                  if(u32[(ob>>2)+c]!==c)throw new Error('s_pre_'+L+'_'+c+'='+u32[(ob>>2)+c]);}}\
                 u32.fill(0,ob>>2,(ob>>2)+nb);e.zero_cc_pre_{l}_batch(ab,bb,ob,nb);\
                 for(let c=0;c<nb;c++){{if(u32[(ob>>2)+c]!==c)throw new Error('b_pre_'+L+'_'+c);}}out.push('P'+L);}}"
            ));
        }
        js.push_str("console.log(out.join(','));");
        let (bytes, sum) = compile_kernels_wasm(&ks, RegBudget::default()).expect("compile combined wasm");
        assert!(sum.has_simd128 && sum.func_count == 12);
        assert_eq!(run_node(&bytes, &js), "B4,B8,B16,P16,P32,P64");
    }
}
