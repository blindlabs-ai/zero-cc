use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use crate::ir::{barrett_params, CmpKind, CompileError, Domain, Kernel, NodeId, Op, OutputWrite};
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EClassId(pub usize);
pub type ENode = Op<EClassId>;
#[derive(Clone, Debug)]
struct EClass {
    nodes: Vec<ENode>,
    domain: Domain,
    parents: Vec<(ENode, EClassId)>,
}
pub struct EGraph {
    uf: Vec<usize>,
    classes: Vec<Option<EClass>>,
    memo: BTreeMap<ENode, EClassId>,
    pending: Vec<EClassId>,
    buf_domains: Vec<Domain>,
}
/// 1D descriptor for associative/commutative bitwise ALU binary operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BitOp {
    And,
    Or,
    Xor,
}
struct BitOpDesc {
    identity: i64,
    absorber: Option<i64>,
    self_is_zero: bool,
}
const BIT_OP_DESCS: [BitOpDesc; 3] = [
    BitOpDesc { identity: -1, absorber: Some(0), self_is_zero: false },
    BitOpDesc { identity: 0, absorber: Some(-1), self_is_zero: false },
    BitOpDesc { identity: 0, absorber: None, self_is_zero: true },
];
impl BitOp {
    const fn desc(self) -> &'static BitOpDesc {
        &BIT_OP_DESCS[self as usize]
    }
    const fn eval(self, a: i64, b: i64) -> i64 {
        match self {
            Self::And => a & b,
            Self::Or => a | b,
            Self::Xor => a ^ b,
        }
    }
    const fn build(self, a: EClassId, b: EClassId) -> ENode {
        match self {
            Self::And => Op::BitAnd(a, b),
            Self::Or => Op::BitOr(a, b),
            Self::Xor => Op::BitXor(a, b),
        }
    }
}
/// 1D classification for constant-amount integer bit-shifts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShiftKind {
    Shl,
    Shr,
    Ushr,
}
/// Unified classifier for bitwise binary ALU nodes and constant-amount bit-shifts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BitShiftNode {
    Bit(BitOp, EClassId, EClassId),
    Shift(ShiftKind, EClassId, u8),
}
const fn classify_bit_shift(node: ENode) -> Option<BitShiftNode> {
    match node {
        Op::BitAnd(a, b) => Some(BitShiftNode::Bit(BitOp::And, a, b)),
        Op::BitOr(a, b) => Some(BitShiftNode::Bit(BitOp::Or, a, b)),
        Op::BitXor(a, b) => Some(BitShiftNode::Bit(BitOp::Xor, a, b)),
        Op::Shl(x, s) => Some(BitShiftNode::Shift(ShiftKind::Shl, x, s)),
        Op::Shr(x, s) => Some(BitShiftNode::Shift(ShiftKind::Shr, x, s)),
        Op::Ushr(x, s) => Some(BitShiftNode::Shift(ShiftKind::Ushr, x, s)),
        _ => None,
    }
}
enum Act {
    Alias(EClassId, EClassId),
    Node(EClassId, ENode),
    BitConst(EClassId, BitOp, EClassId, i64),
    Barrett(EClassId, EClassId, i64, u8, Option<i64>),
    ShiftPair(EClassId, EClassId, u8, u8, bool),
    Factor(EClassId, EClassId, EClassId, bool, Option<EClassId>, u8),
}
impl EGraph {
    pub fn new(buf_domains: Vec<Domain>) -> Self {
        Self {
            uf: Vec::new(),
            classes: Vec::new(),
            memo: BTreeMap::new(),
            pending: Vec::new(),
            buf_domains,
        }
    }
    pub fn find(&self, mut id: EClassId) -> EClassId {
        while let Some(&p) = self.uf.get(id.0) {
            if p == id.0 {
                break;
            }
            id = EClassId(p);
        }
        id
    }
    fn find_mut(&mut self, mut cur: EClassId) -> EClassId {
        let root = self.find(cur);
        while let Some(slot) = self.uf.get_mut(cur.0) {
            if *slot == root.0 {
                break;
            }
            cur = EClassId(std::mem::replace(slot, root.0));
        }
        root
    }
    fn class(&self, id: EClassId) -> Option<&EClass> {
        self.classes.get(self.find(id).0).and_then(Option::as_ref)
    }
    fn nodes(&self, id: EClassId) -> &[ENode] {
        self.class(id).map_or(&[], |c| &c.nodes)
    }
    pub fn domain(&self, id: EClassId) -> Domain {
        self.class(id).map_or(Domain::top(), |c| c.domain)
    }
    fn const_of(&self, id: EClassId) -> Option<i64> {
        self.domain(id).is_const()
    }
    fn is_mem_init(&self, id: EClassId) -> bool {
        self.nodes(id).contains(&Op::MemInit)
    }
    fn canonicalize(&mut self, node: ENode) -> ENode {
        node.map_ids(|c| self.find_mut(c))
    }
    fn is_bool(&self, id: EClassId) -> bool {
        let d = self.domain(id);
        !d.is_empty() && d.lo >= 0 && d.hi <= 1
    }
    fn eval_dom(&self, n: ENode) -> Domain {
        n.eval_domain(
            |c| self.domain(c),
            |b| self.buf_domains.get(b as usize).copied().unwrap_or_else(Domain::top),
            |c| self.is_mem_init(c),
        )
    }
    pub fn add(&mut self, node: ENode) -> EClassId {
        let canon = self.canonicalize(node);
        if let Some(&existing) = self.memo.get(&canon) {
            return self.find_mut(existing);
        }
        let dom = self.eval_dom(canon);
        let id = EClassId(self.uf.len());
        self.uf.push(id.0);
        self.classes.push(Some(EClass { nodes: vec![canon], domain: dom, parents: Vec::new() }));
        self.memo.insert(canon, id);
        let (kids, cnt) = canon.children();
        for &kid in &kids[..cnt] {
            if let Some(kc) = self.classes[kid.0].as_mut() {
                kc.parents.push((canon, id));
            }
        }
        id
    }
    pub fn union(&mut self, a: EClassId, b: EClassId) -> bool {
        let (mut ra, mut rb) = (self.find_mut(a), self.find_mut(b));
        if ra == rb {
            return false;
        }
        if ra.0 > rb.0 {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.uf[rb.0] = ra.0;
        let Some(cb) = self.classes[rb.0].take() else {
            return false;
        };
        if let Some(ca) = self.classes[ra.0].as_mut() {
            ca.nodes.extend(cb.nodes);
            ca.parents.extend(cb.parents);
            ca.domain = ca.domain.meet(cb.domain);
        }
        self.pending.push(ra);
        true
    }
    pub fn rebuild(&mut self) {
        while !self.pending.is_empty() {
            let mut roots: Vec<_> = std::mem::take(&mut self.pending)
                .into_iter()
                .map(|c| self.find_mut(c))
                .collect();
            roots.sort();
            roots.dedup();
            for root in roots {
                self.repair_class(root);
            }
        }
    }
    fn repair_class(&mut self, root: EClassId) {
        let Some(cls) = self.classes[root.0].as_mut() else {
            return;
        };
        let old_nodes = std::mem::take(&mut cls.nodes);
        let old_parents = std::mem::take(&mut cls.parents);
        let mut new_nodes: Vec<ENode> = old_nodes.into_iter().map(|n| self.canonicalize(n)).collect();
        new_nodes.sort();
        new_nodes.dedup();
        if let Some(c) = self.classes.get_mut(root.0).and_then(Option::as_mut) {
            c.nodes = new_nodes;
        }
        let mut new_parents: BTreeMap<ENode, EClassId> = BTreeMap::new();
        for (p_node, p_id) in old_parents {
            self.memo.remove(&p_node);
            let canon = self.canonicalize(p_node);
            let p_root = self.find_mut(p_id);
            if let Some(&prev) = self.memo.get(&canon) {
                self.union(prev, p_root);
            } else {
                self.memo.insert(canon, p_root);
            }
            if let Some(prev) = new_parents.insert(canon, p_root) {
                self.union(prev, p_root);
            }
            let d = self.eval_dom(canon);
            let pr = self.find_mut(p_root);
            if let Some(pc) = self.classes.get_mut(pr.0).and_then(Option::as_mut)
                .filter(|pc| pc.domain.meet(d) != pc.domain)
            {
                pc.domain = pc.domain.meet(d);
                self.pending.push(pr);
            }
        }
        let res: Vec<_> = new_parents.into_iter().map(|(pn, pid)| (pn, self.find_mut(pid))).collect();
        let fr = self.find_mut(root);
        if let Some(c) = self.classes.get_mut(fr.0).and_then(Option::as_mut) {
            c.parents.extend(res);
        }
    }
    fn apply_action(&mut self, act: Act) -> (EClassId, EClassId) {
        match act {
            Act::Alias(l, r) => (l, r),
            Act::Node(l, op) => (l, self.add(op)),
            Act::BitConst(l, op, x, mask) => {
                let mc = self.add(Op::Const(mask));
                (l, self.add(op.build(x, mc)))
            }
            Act::Barrett(l, x, m, s, d) => {
                let mc = self.add(Op::Const(m));
                let xm = self.add(Op::Mul(x, mc));
                let q = self.add(Op::Shr(xm, s));
                let Some(dv) = d else {
                    return (l, q);
                };
                let dc = self.add(Op::Const(dv));
                let qd = self.add(Op::Mul(q, dc));
                (l, self.add(Op::Sub(x, qd)))
            }
            Act::ShiftPair(l, x, s1, s2, is_sub) => {
                let t1 = self.add(Op::Shl(x, s1));
                let t2 = if s2 == 0 { x } else { self.add(Op::Shl(x, s2)) };
                (l, self.add(if is_sub { Op::Sub(t1, t2) } else { Op::Add(t1, t2) }))
            }
            Act::Factor(l, u, v, is_sub, mul_c, shl_k) => {
                let inner = self.add(if is_sub { Op::Sub(u, v) } else { Op::Add(u, v) });
                let op = mul_c.map_or(Op::Shl(inner, shl_k), |c| Op::Mul(inner, c));
                (l, self.add(op))
            }
        }
    }
    fn match_class_nodes(&self, cid: EClassId, cls: &EClass, acts: &mut Vec<Act>) {
        if let Some(c) = cls.domain.is_const().filter(|c| !cls.nodes.contains(&Op::Const(*c))) {
            acts.push(Act::Node(cid, Op::Const(c)));
        }
        for &node in &cls.nodes { self.match_node(cid, node, acts); }
    }
    fn apply_rewrites(&mut self) -> usize {
        let mut acts = Vec::new();
        for idx in 0..self.classes.len() {
            if let Some(cls) = &self.classes[idx] { self.match_class_nodes(EClassId(idx), cls, &mut acts); }
        }
        let mut changed = 0usize;
        for act in acts {
            let (lhs, rhs) = self.apply_action(act);
            if self.union(lhs, rhs) { changed += 1; }
        }
        if changed > 0 { self.rebuild(); }
        changed
    }
    fn match_node(&self, cid: EClassId, node: ENode, out: &mut Vec<Act>) {
        if let Some(bs) = classify_bit_shift(node) {
            match bs {
                BitShiftNode::Bit(bop, a, b) => self.match_bitop(cid, bop, a, b, out),
                BitShiftNode::Shift(sk, x, s) => self.match_shift(cid, sk, x, s, out),
            }
            return;
        }
        match node {
            Op::BoundsCheck { idx, limit } => {
                let d = self.domain(idx);
                if !d.is_empty() && d.lo >= 0 && d.hi < limit {
                    out.push(Act::Alias(cid, idx));
                }
            }
            Op::Load { mem, buf, lane } => self.match_load(cid, mem, buf, lane, out),
            Op::Add(a, b) | Op::Sub(a, b) => self.match_add_sub(cid, a, b, matches!(node, Op::Sub(_, _)), out),
            Op::Mul(a, b) => {
                self.match_mul_const(cid, a, b, out);
                self.match_mul_const(cid, b, a, out);
            }
            Op::Div(x, d) | Op::Rem(x, d) => self.match_div_rem(cid, x, d, matches!(node, Op::Rem(_, _)), out),
            Op::ShlVar(x, s_id) | Op::ShrVarU(x, s_id) => {
                self.match_shift_var(cid, x, s_id, matches!(node, Op::ShrVarU(_, _)), out);
            }
            Op::Popcnt(a) | Op::Tzcnt(a) => {
                self.match_bit_count(cid, a, matches!(node, Op::Popcnt(_)), out);
            }
            Op::Cmp(k, a, b) => self.match_cmp(cid, k, a, b, out),
            Op::Select { cond, t_val, f_val } => self.match_select(cid, cond, t_val, f_val, out),
            Op::FAdd(..)
            | Op::FSub(..)
            | Op::FMul(..)
            | Op::FDiv(..)
            | Op::FFma(..)
            | Op::FNeg(..)
            | Op::FAbs(..)
            | Op::FSqrt(..)
            | Op::FMax(..)
            | Op::FMin(..) => self.match_float(cid, node, out),
            Op::MemInit
            | Op::Const(_)
            | Op::FConst(_)
            | Op::FCmp(..)
            | Op::Store { .. }
            | Op::LoadLut { .. }
            | Op::BitAnd(..)
            | Op::BitOr(..)
            | Op::BitXor(..)
            | Op::Shl(..)
            | Op::Shr(..)
            | Op::Ushr(..) => {}
        }
    }
    fn match_load(&self, cid: EClassId, mem: EClassId, buf: u8, lane: u8, out: &mut Vec<Act>) {
        for &mn in self.nodes(mem) {
            let Op::Store { mem: prev, buf: sb, lane: sl, val } = mn else {
                continue;
            };
            let act = if sb == buf && sl == lane {
                Act::Alias(cid, val)
            } else {
                Act::Node(cid, Op::Load { mem: prev, buf, lane })
            };
            out.push(act);
        }
    }
    fn match_add_sub(&self, cid: EClassId, a: EClassId, b: EClassId, is_sub: bool, out: &mut Vec<Act>) {
        if self.const_of(b) == Some(0) {
            out.push(Act::Alias(cid, a));
        } else if !is_sub && self.const_of(a) == Some(0) {
            out.push(Act::Alias(cid, b));
        } else if is_sub && a == b {
            out.push(Act::Node(cid, Op::Const(0)));
        }
        self.match_distributive(cid, a, b, is_sub, out);
    }
    fn match_shift_var(&self, cid: EClassId, x: EClassId, s_id: EClassId, is_shr: bool, out: &mut Vec<Act>) {
        if let Some(s) = self.const_of(s_id) {
            let sh = (s as u8) & 63;
            let op = if is_shr { Op::Ushr(x, sh) } else { Op::Shl(x, sh) };
            out.push(Act::Node(cid, op));
        } else if self.const_of(x) == Some(0) {
            out.push(Act::Node(cid, Op::Const(0)));
        }
    }
    fn match_bit_count(&self, cid: EClassId, a: EClassId, is_popcnt: bool, out: &mut Vec<Act>) {
        let Some(c) = self.const_of(a) else {
            return;
        };
        let v = if is_popcnt { (c as u64).count_ones() } else { (c as u64).trailing_zeros() };
        out.push(Act::Node(cid, Op::Const(i64::from(v))));
    }
    fn match_cmp(&self, cid: EClassId, k: CmpKind, a: EClassId, b: EClassId, out: &mut Vec<Act>) {
        for (v, ci) in [(a, b), (b, a)] {
            let c = self.const_of(ci);
            let redundant = (k == CmpKind::Ne && c == Some(0)) || (k == CmpKind::Eq && c == Some(1));
            if self.is_bool(v) && redundant {
                out.push(Act::Alias(cid, v));
            }
        }
    }
    fn match_select(&self, cid: EClassId, cond: EClassId, t_val: EClassId, f_val: EClassId, out: &mut Vec<Act>) {
        let d = self.domain(cond);
        let dst = if t_val == f_val || (!d.is_empty() && !d.contains(0)) {
            Some(t_val)
        } else if d.is_const() == Some(0) {
            Some(f_val)
        } else if self.is_bool(cond) && self.const_of(t_val) == Some(1) && self.const_of(f_val) == Some(0) {
            Some(cond)
        } else {
            None
        };
        if let Some(target) = dst {
            out.push(Act::Alias(cid, target));
        }
    }
    fn fconst_of(&self, id: EClassId) -> Option<f32> {
        self.nodes(id).iter().find_map(|&n| match n {
            Op::FConst(b) => Some(f32::from_bits(b)),
            _ => None,
        })
    }
    fn fold_fconst(&self, node: ENode) -> Option<f32> {
        let bin = |a, b, f: fn(f32, f32) -> f32| Some(f(self.fconst_of(a)?, self.fconst_of(b)?));
        match node {
            Op::FAdd(a, b) => bin(a, b, |x, y| x + y),
            Op::FSub(a, b) => bin(a, b, |x, y| x - y),
            Op::FMul(a, b) => bin(a, b, |x, y| x * y),
            Op::FDiv(a, b) => bin(a, b, |x, y| x / y),
            Op::FMax(a, b) => bin(a, b, |x, y| if x > y { x } else { y }),
            Op::FMin(a, b) => bin(a, b, |x, y| if x < y { x } else { y }),
            Op::FFma(a, b, c) => Some(self.fconst_of(a)?.mul_add(self.fconst_of(b)?, self.fconst_of(c)?)),
            Op::FNeg(a) => Some(-self.fconst_of(a)?),
            Op::FAbs(a) => Some(self.fconst_of(a)?.abs()),
            Op::FSqrt(a) => Some(self.fconst_of(a)?.sqrt()),
            _ => None,
        }
    }
    fn match_fma_pair(&self, cid: EClassId, m: EClassId, c: EClassId, out: &mut Vec<Act>) {
        for &mn in self.nodes(m) {
            if let Op::FMul(x, y) = mn { out.push(Act::Node(cid, Op::FFma(x, y, c))); }
        }
    }
    fn match_float(&self, cid: EClassId, node: ENode, out: &mut Vec<Act>) {
        let folded = self.fold_fconst(node);
        if let Some(v) = folded { out.push(Act::Node(cid, Op::FConst(v.to_bits()))); }
        match node {
            Op::FAdd(a, b) => { self.match_fma_pair(cid, a, b, out); self.match_fma_pair(cid, b, a, out); }
            Op::FMul(a, b) if folded.is_none() => {
                if self.fconst_of(b) == Some(1.0) {
                    out.push(Act::Alias(cid, a));
                } else if self.fconst_of(a) == Some(1.0) {
                    out.push(Act::Alias(cid, b));
                }
            }
            Op::FDiv(a, b) if folded.is_none() && self.fconst_of(b) == Some(1.0) => {
                out.push(Act::Alias(cid, a));
            }
            Op::FNeg(a) => {
                for &an in self.nodes(a) {
                    if let Op::FNeg(x) = an {
                        out.push(Act::Alias(cid, x));
                    }
                }
            }
            _ => {}
        }
    }
    fn match_div_rem(&self, cid: EClassId, x: EClassId, d_id: EClassId, is_rem: bool, out: &mut Vec<Act>) {
        let Some(d) = self.const_of(d_id) else {
            return;
        };
        if d == 1 {
            out.push(if is_rem { Act::Node(cid, Op::Const(0)) } else { Act::Alias(cid, x) });
            return;
        }
        let dx = self.domain(x);
        if d <= 1 || !dx.is_nonneg() {
            return;
        }
        let act = if is_rem {
            self.match_rem_pos(cid, x, dx, d)
        } else {
            self.match_div_pos(cid, x, dx, d)
        };
        if let Some(a) = act {
            out.push(a);
        }
    }
    fn match_rem_pos(&self, cid: EClassId, x: EClassId, dx: Domain, d: i64) -> Option<Act> {
        if let Some(r) = dx.rem_mod(d) {
            return Some(Act::Node(cid, Op::Const(r)));
        }
        if dx.hi < d {
            return Some(Act::Alias(cid, x));
        }
        if (d as u64).is_power_of_two() {
            return Some(Act::BitConst(cid, BitOp::And, x, d - 1));
        }
        barrett_params(d, dx.hi).map(|(m, s)| Act::Barrett(cid, x, m, s, Some(d)))
    }
    fn match_div_pos(&self, cid: EClassId, x: EClassId, dx: Domain, d: i64) -> Option<Act> {
        if dx.hi < d {
            return Some(Act::Node(cid, Op::Const(0)));
        }
        if (d as u64).is_power_of_two() {
            return Some(Act::Node(cid, Op::Shr(x, d.trailing_zeros() as u8)));
        }
        barrett_params(d, dx.hi).map(|(m, s)| Act::Barrett(cid, x, m, s, None))
    }
    fn match_shift(&self, cid: EClassId, kind: ShiftKind, x: EClassId, s: u8, out: &mut Vec<Act>) {
        if s == 0 {
            out.push(Act::Alias(cid, x));
        }
        for &xn in self.nodes(x) {
            if let Some(coalesced) = self.coalesce_shift(kind, s, xn) {
                out.push(Act::Node(cid, coalesced));
            }
            self.match_shift_mask_align(cid, kind, s, xn, out);
            if kind == ShiftKind::Shl && s > 0 && s < 64 {
                if let Op::BitAnd(u, v) = xn {
                    self.match_shl_and_shr(cid, u, v, s, out);
                }
            }
            if kind == ShiftKind::Shr {
                if let Op::Shl(base, s0) = xn {
                    self.match_shr_shl_cancel(cid, base, s0, s, out);
                }
            }
        }
    }
    /// Coalesce chained constant shifts when combined shift stays strictly within 64-bit width.
    fn coalesce_shift(&self, outer: ShiftKind, s: u8, inner: ENode) -> Option<ENode> {
        let Some(BitShiftNode::Shift(ik, b, s0)) = classify_bit_shift(inner) else {
            return None;
        };
        let total = s0.saturating_add(s);
        if total >= 64 {
            return None;
        }
        match (outer, ik) {
            (ShiftKind::Shl, ShiftKind::Shl) => Some(Op::Shl(b, total)),
            (ShiftKind::Shr, ShiftKind::Shr) => Some(Op::Shr(b, total)),
            (ShiftKind::Ushr, ShiftKind::Ushr) => Some(Op::Ushr(b, total)),
            (ShiftKind::Shr, ShiftKind::Ushr) if s0 > 0 => Some(Op::Ushr(b, total)),
            (ShiftKind::Ushr, ShiftKind::Shr) if self.domain(b).is_nonneg() => Some(Op::Ushr(b, total)),
            _ => None,
        }
    }
    /// Power-of-two shift-mask alignment for logical unsigned right shifts only:
    /// - `((x >> k) << k) -> x & (!0u64 << k) as i64` when `>>` is logical (`Ushr`, or `Shr` on non-negative `x`)
    /// - `((x << k) >> k) -> x & (u64::MAX >> k) as i64` for logical `Ushr` (never signed arithmetic `Shr`)
    fn match_shift_mask_align(&self, cid: EClassId, outer: ShiftKind, s: u8, inner: ENode, out: &mut Vec<Act>) {
        if !(1..=62).contains(&s) {
            return;
        }
        let Some(BitShiftNode::Shift(ik, b, k)) = classify_bit_shift(inner) else {
            return;
        };
        if k != s {
            return;
        }
        let mask = match (outer, ik) {
            (ShiftKind::Shl, ShiftKind::Ushr) => Some((!0u64 << k) as i64),
            (ShiftKind::Shl, ShiftKind::Shr) if self.domain(b).is_nonneg() => Some((!0u64 << k) as i64),
            (ShiftKind::Ushr, ShiftKind::Shl) => Some((u64::MAX >> k) as i64),
            _ => None,
        };
        if let Some(m) = mask {
            out.push(Act::BitConst(cid, BitOp::And, b, m));
        }
    }
    fn match_shl_and_shr_one(&self, cid: EClassId, vid: EClassId, mid: EClassId, s: u8, out: &mut Vec<Act>) {
        let Some(m) = self.const_of(mid) else { return; };
        let mask = ((m as u64) << s) as i64;
        for &vn in self.nodes(vid) {
            if let Op::Shr(b, k) | Op::Ushr(b, k) = vn {
                if k == s { out.push(Act::BitConst(cid, BitOp::And, b, mask)); }
            }
        }
    }
    fn match_shl_and_shr(&self, cid: EClassId, u: EClassId, v: EClassId, s: u8, out: &mut Vec<Act>) {
        self.match_shl_and_shr_one(cid, u, v, s, out);
        self.match_shl_and_shr_one(cid, v, u, s, out);
    }
    fn match_shr_shl_cancel(&self, cid: EClassId, base: EClassId, s0: u8, s: u8, out: &mut Vec<Act>) {
        let db = self.domain(base);
        if !db.is_nonneg() || s0 >= 63 || ((db.hi as u128) << s0) > i64::MAX as u128 {
            return;
        }
        let act = match s0.cmp(&s) {
            Ordering::Equal => Act::Alias(cid, base),
            Ordering::Greater => Act::Node(cid, Op::Shl(base, s0 - s)),
            Ordering::Less => Act::Node(cid, Op::Shr(base, s - s0)),
        };
        out.push(act);
    }
    fn mask_is_redundant(&self, val: EClassId, m: i64) -> bool {
        if m < 0 || !((m as u64).wrapping_add(1)).is_power_of_two() {
            return false;
        }
        let d = self.domain(val);
        d.is_nonneg() && d.hi <= m
    }
    fn match_bitop(&self, cid: EClassId, op: BitOp, a: EClassId, b: EClassId, out: &mut Vec<Act>) {
        let desc = op.desc();
        if a == b {
            out.push(if desc.self_is_zero { Act::Node(cid, Op::Const(0)) } else { Act::Alias(cid, a) });
            return;
        }
        for (val, cid_m) in [(a, b), (b, a)] {
            if let Some(m) = self.const_of(cid_m) {
                self.match_bitop_const(cid, op, val, m, out);
            }
        }
    }
    fn match_bitop_const(&self, cid: EClassId, op: BitOp, val: EClassId, m: i64, out: &mut Vec<Act>) {
        let desc = op.desc();
        if Some(m) == desc.absorber {
            out.push(Act::Node(cid, Op::Const(m)));
            return;
        }
        if m == desc.identity || (op == BitOp::And && self.mask_is_redundant(val, m)) {
            out.push(Act::Alias(cid, val));
            return;
        }
        self.match_nested_bitconst(cid, op, val, m, out);
    }
    fn match_nested_bitconst_pair(
        &self, cid: EClassId, op: BitOp, x: EClassId, inner_c: EClassId, m2: i64, out: &mut Vec<Act>,
    ) {
        let Some(m1) = self.const_of(inner_c) else { return; };
        let desc = op.desc();
        let combined = op.eval(m1, m2);
        let act = if Some(combined) == desc.absorber { Act::Node(cid, Op::Const(combined)) }
            else if combined == desc.identity { Act::Alias(cid, x) }
            else { Act::BitConst(cid, op, x, combined) };
        out.push(act);
    }
    /// Fold nested constant bitwise masks: `(x op m1) op m2 -> x op (m1 op m2)` for `&`, `|`, `^`.
    fn match_nested_bitconst(&self, cid: EClassId, op: BitOp, val: EClassId, m2: i64, out: &mut Vec<Act>) {
        for &vn in self.nodes(val) {
            let Some(BitShiftNode::Bit(inner_op, u, v)) = classify_bit_shift(vn) else { continue; };
            if inner_op != op { continue; }
            self.match_nested_bitconst_pair(cid, op, u, v, m2, out);
            self.match_nested_bitconst_pair(cid, op, v, u, m2, out);
        }
    }
    fn match_mul_const(&self, cid: EClassId, x: EClassId, c_id: EClassId, out: &mut Vec<Act>) {
        let Some(c) = self.const_of(c_id) else { return; };
        if let Some(act) = classify_mul_const(cid, x, c) { out.push(act); }
    }
    fn match_distributive_rhs(
        &self, cid: EClassId, ln: ENode, r: EClassId, is_sub: bool, out: &mut Vec<Act>,
    ) {
        for &rn in self.nodes(r) {
            if let (Op::Mul(a1, b1), Op::Mul(a2, b2)) = (ln, rn) {
                let pair = [(a1, a2, b1, b2), (b1, b2, a1, a2), (a1, b2, b1, a2), (b1, a2, a1, b2)]
                    .into_iter().find(|&(_, _, c1, c2)| c1 == c2);
                if let Some((u, v, c, _)) = pair { out.push(Act::Factor(cid, u, v, is_sub, Some(c), 0)); }
            } else if let (Op::Shl(u, k1), Op::Shl(v, k2)) = (ln, rn) {
                if k1 == k2 { out.push(Act::Factor(cid, u, v, is_sub, None, k1)); }
            }
        }
    }
    fn match_distributive(&self, cid: EClassId, l: EClassId, r: EClassId, is_sub: bool, out: &mut Vec<Act>) {
        for &ln in self.nodes(l) { self.match_distributive_rhs(cid, ln, r, is_sub, out); }
    }
    fn self_cost(&self, node: ENode) -> u64 {
        let (l, r) = node.hw_cost(|c| self.domain(c), |c| self.is_mem_init(c));
        l + r
    }
    fn dag_cost(&self, best: &[Option<ENode>], root: usize, node: ENode) -> Option<u64> {
        let mut seen = BTreeSet::from([root]);
        let mut total = self.self_cost(node);
        let (kids, cnt) = node.children();
        let mut stack: Vec<usize> = kids[..cnt].iter().map(|&k| self.find(k).0).collect();
        while let Some(cur) = stack.pop() {
            if cur == root {
                return None;
            }
            if !seen.insert(cur) {
                continue;
            }
            let bn = (*best.get(cur)?)?;
            total = total.saturating_add(self.self_cost(bn));
            let (bk, bc) = bn.children();
            stack.extend(bk.get(..bc).unwrap_or(&[]).iter().map(|&k| self.find(k).0));
        }
        Some(total)
    }
    fn extract_best(&self) -> Vec<Option<ENode>> {
        let n = self.classes.len();
        let mut best_cost = vec![u64::MAX; n];
        let mut best_node = vec![None; n];
        for _ in 0..=n {
            let mut updated = false;
            for (idx, cls) in self.classes.iter().enumerate() {
                let Some(cls) = cls else { continue; };
                let (mut cur_c, mut cur_n) = (
                    best_cost.get(idx).copied().unwrap_or(u64::MAX),
                    best_node.get(idx).copied().flatten(),
                );
                for chunk in cls.nodes.chunks(8) {
                    let costs = core::array::from_fn(|k| {
                        chunk.get(k)
                            .and_then(|&nd| self.dag_cost(&best_node, idx, nd))
                            .unwrap_or(u64::MAX)
                    });
                    let (mut nb, mut mask) = ([0u64], [0u64]);
                    select_min_cost_lane8(&costs, &[cur_c], &mut nb, &mut mask);
                    let (bc, bm) = (nb[0], mask[0]);
                    if bm != 0 && bc < u64::MAX {
                        if let Some(cand) = chunk.iter().enumerate()
                            .filter_map(|(k, &nd)| ((bm >> k) & 1 != 0).then_some(nd))
                            .min()
                        {
                            if bc < cur_c || cur_n.is_none_or(|b| cand < b) {
                                (cur_c, cur_n, updated) = (bc, Some(cand), true);
                                if let Some(sl) = best_node.get_mut(idx) { *sl = cur_n; }
                            }
                        }
                    }
                }
                if let Some(sl) = best_cost.get_mut(idx) { *sl = cur_c; }
            }
            if !updated { break; }
        }
        best_node
    }
}
fn select_min_cost_lane8(
    costs: &[u64; 8], cur_best: &[u64; 1], out_best: &mut [u64; 1], out_mask: &mut [u64; 1],
) {
    let mut best = cur_best[0];
    let mut mask = 0u64;
    for k in 0..8usize {
        let c = costs[k];
        let bit = 1u64 << (k as u64);
        let lt = c < best;
        let eq = c == best;
        let m_lt = 0u64.wrapping_sub(lt as u64);
        let m_eq = 0u64.wrapping_sub(eq as u64);
        best = (c & m_lt) | (best & !m_lt);
        mask = (bit & m_lt) | ((mask | (bit & m_eq)) & !m_lt);
    }
    out_best[0] = best;
    out_mask[0] = mask;
}
fn classify_mul_const(cid: EClassId, x: EClassId, c: i64) -> Option<Act> {
    if c == 0 {
        return Some(Act::Node(cid, Op::Const(0)));
    }
    if c == 1 {
        return Some(Act::Alias(cid, x));
    }
    if c < 2 {
        return None;
    }
    let cu = c as u64;
    let tz = |u: u64| u.trailing_zeros() as u8;
    if cu.is_power_of_two() {
        return Some(Act::Node(cid, Op::Shl(x, tz(cu))));
    }
    if (cu - 1).is_power_of_two() {
        return Some(Act::ShiftPair(cid, x, tz(cu - 1), 0, false));
    }
    if (cu + 1).is_power_of_two() {
        return Some(Act::ShiftPair(cid, x, tz(cu + 1), 0, true));
    }
    if cu.count_ones() == 2 {
        let lo = tz(cu);
        let hi = tz(cu ^ (1u64 << lo));
        return Some(Act::ShiftPair(cid, x, hi, lo, false));
    }
    None
}
fn emit_dag(
    eg: &EGraph,
    best: &[Option<ENode>],
    cid: EClassId,
    memo: &mut BTreeMap<EClassId, NodeId>,
    out: &mut Kernel,
) -> Result<NodeId, CompileError> {
    let root = eg.find(cid);
    if let Some(&id) = memo.get(&root) {
        return Ok(id);
    }
    let node = best[root.0].ok_or(CompileError::InvalidNode(root.0))?;
    let (kids, cnt) = node.children();
    let mut mapped = [0usize; 3];
    for i in 0..cnt {
        mapped[i] = emit_dag(eg, best, kids[i], memo, out)?;
    }
    let mut it = mapped[..cnt].iter().copied();
    let id = out.nodes.len();
    out.nodes.push(node.map_ids(|_| it.next().unwrap_or(0)));
    out.proven_domains.push(eg.domain(root));
    memo.insert(root, id);
    Ok(id)
}
pub fn optimize_kernel(kernel: &Kernel) -> Result<Kernel, CompileError> {
    kernel.validate()?;
    let mut eg = EGraph::new(kernel.bufs.iter().map(|b| b.domain).collect());
    let mut node_map = Vec::with_capacity(kernel.nodes.len());
    for (id, &op) in kernel.nodes.iter().enumerate() {
        let cid = eg.add(op.map_ids(|k| node_map.get(k).copied().unwrap_or(EClassId(0))));
        if let Some(&p) = kernel.proven_domains.get(id) {
            let root = eg.find_mut(cid);
            if let Some(c) = eg.classes.get_mut(root.0).and_then(Option::as_mut) {
                c.domain = c.domain.meet(p);
            }
        }
        node_map.push(cid);
    }
    for _ in 0..16 {
        if eg.classes.len() > 4096 || eg.apply_rewrites() == 0 {
            break;
        }
    }
    let best = eg.extract_best();
    let mut memo = BTreeMap::new();
    let mut opt = Kernel {
        name: kernel.name.clone(),
        bufs: kernel.bufs.clone(),
        nodes: Vec::new(),
        outputs: Vec::with_capacity(kernel.outputs.len()),
        proven_domains: Vec::new(),
    };
    for o in &kernel.outputs {
        let &root_id = node_map.get(o.val).ok_or(CompileError::InvalidNode(o.val))?;
        let val = emit_dag(&eg, &best, root_id, &mut memo, &mut opt)?;
        opt.outputs.push(OutputWrite { buf: o.buf, lane: o.lane, val });
    }
    opt.validate()?;
    Ok(opt)
}
