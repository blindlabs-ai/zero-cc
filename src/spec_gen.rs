use crate::codegen::{emit_rust, remat_readonly_loads, schedule_and_verify, RegBudget, ScheduleReport};
use crate::cpu_spec::{CpuProfile, SimdTier};
use crate::egraph::optimize_kernel;
use crate::elf64::TargetIsa;
use crate::ir::{CompileError, ElemTy, Kernel, KernelCost};
use crate::isa::{
    build_bench_inputs, compile_kernel_direct_for_profile, emit_kernel_elf_with_pf,
    eval_primary_output_checksum,
};
use crate::ntf1::{export_kernel_ntf1, verify_ntf1_airlock};
use crate::rust_fe::{kernel_reg_budget, parse_rust_kernel, parse_rust_pipeline};
use crate::wasm32::compile_kernel_wasm;
use crate::CompiledKernel;

pub(crate) const BENCH_BLOCKS: usize = 16;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KernelSpec {
    MaskedEqBallot { name: String, elem_ty: ElemTy },
    PrefixEqLen { name: String, elem_ty: ElemTy },
    AffineMap { name: String, elem_ty: ElemTy, mul: i64, add: i64, mask: i64 },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelfGenArtifact {
    pub profile: String, pub simd: SimdTier, pub lanes: usize,
    pub bootstrap_rust: String, pub self_emitted_rust: String,
    pub live_cost_r1: KernelCost, pub live_cost_r2: KernelCost,
    pub fixed_point_ok: bool, pub zero_spills: bool, pub ntf1_spec: String, pub checksum: u64,
}

fn perr(msg: impl Into<String>) -> CompileError { CompileError::ParseError(msg.into()) }
fn spec_header(spec: &KernelSpec) -> (&str, ElemTy) {
    match spec {
        KernelSpec::MaskedEqBallot { name, elem_ty }
        | KernelSpec::PrefixEqLen { name, elem_ty }
        | KernelSpec::AffineMap { name, elem_ty, .. } => (name.as_str(), *elem_ty),
    }
}
fn spec_lanes(spec: &KernelSpec, profile: &CpuProfile) -> Result<usize, CompileError> {
    let (name, ty) = spec_header(spec);
    let mut cs = name.chars();
    let first = cs.next().ok_or_else(|| perr("spec kernel name must not be empty"))?;
    if !(first.is_ascii_alphabetic() || first == '_') || !cs.all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(perr(format!("invalid spec kernel name '{name}'")));
    }
    let l = profile.optimal_lanes(ty);
    let (tag, req, ty_ok, l_ok) = match spec {
        KernelSpec::MaskedEqBallot { .. } => (
            "MaskedEqBallot", "U32 or I32",
            matches!(ty, ElemTy::U32 | ElemTy::I32), matches!(l, 4 | 8 | 16),
        ),
        KernelSpec::PrefixEqLen { .. } =>
            ("PrefixEqLen", "U8", ty == ElemTy::U8, matches!(l, 16 | 32 | 64)),
        KernelSpec::AffineMap { .. } => (
            "AffineMap", "U32/I32/U64/I64",
            matches!(ty, ElemTy::U32 | ElemTy::I32 | ElemTy::U64 | ElemTy::I64), l > 0 && l <= ty.max_lanes(),
        ),
    };
    if !ty_ok { return Err(perr(format!("{tag} requires {req}, got {}", ty.rust_name()))); }
    if !l_ok { return Err(perr(format!("{tag} unsupported lane count {l}"))); }
    Ok(l)
}
pub fn spec_entry_fn_name(spec: &KernelSpec, profile: &CpuProfile) -> String {
    let (name, ty) = spec_header(spec);
    format!("{name}_{}", profile.optimal_lanes(ty))
}
fn fmt_lit(ty: ElemTy, v: i64) -> String {
    match ty {
        ElemTy::U32 => format!("{}u32", v as u32), ElemTy::I32 => format!("{}i32", v as i32),
        ElemTy::U64 => format!("{}u64", v as u64), ElemTy::I64 => format!("{v}i64"),
        _ => format!("{v}"),
    }
}
pub fn emit_spec_rust(spec: &KernelSpec, profile: &CpuProfile) -> Result<String, CompileError> {
    let l = spec_lanes(spec, profile)?;
    Ok(match spec {
        KernelSpec::MaskedEqBallot { name: n, elem_ty } => {
            let t = elem_ty.rust_name();
            format!(
                "pub fn {n}_{l}(slots: &[{t}; {l}], mask: &[{t}; 1], tag: &[{t}; 1], \
                 out_mask: &mut [u32; 1]) {{\n    let mut eq_mask: u32 = 0u32;\n    for k in 0..{l} {{\n\
                 \x20       eq_mask |= (((slots[k] & mask[0]) == tag[0]) as u32) << k;\n    }}\n\
                 \x20   out_mask[0] = eq_mask;\n}}\n\npub fn {n}_slice(slots: &[{t}], mask: {t}, tag: {t}) \
                 -> Option<usize> {{\n    let (m, t, mut out, mut base) = ([mask], [tag], [0u32; 1], 0usize);\
                 \n    let mut chunks = slots.chunks_exact({l});\n    for chunk in &mut chunks {{\n\
                 \x20       if let Ok(arr) = <&[{t}; {l}]>::try_from(chunk) {{\n\
                 \x20           {n}_{l}(arr, &m, &t, &mut out);\n            if out[0] != 0 {{\n\
                 \x20               return Some(base + out[0].trailing_zeros() as usize);\n            }}\n\
                 \x20       }}\n        base += {l};\n    }}\n\
                 \x20   for (idx, &slot) in chunks.remainder().iter().enumerate() {{\n\
                 \x20       if (slot & mask) == tag {{ return Some(base + idx); }}\n    }}\n    None\n}}\n"
            )
        }
        KernelSpec::PrefixEqLen { name: n, .. } => {
            let (mty, tail) = if l < 64 {
                ("u32", format!(
                    "    let diff = (!eq_mask as u64) | (1u64 << {l});\n    \
                     out_len[0] = diff.trailing_zeros();"
                ))
            } else { ("u64", "    out_len[0] = (!eq_mask).trailing_zeros();".into()) };
            format!(
                "pub fn {n}_{l}(a: &[u8; {l}], b: &[u8; {l}], out_len: &mut [u32; 1]) {{\n\
                 \x20   let mut eq_mask: {mty} = 0{mty};\n    for k in 0..{l} {{\n\
                 \x20       eq_mask |= ((a[k] == b[k]) as {mty}) << k;\n    }}\n{tail}\n}}\n"
            )
        }
        KernelSpec::AffineMap { name: n, elem_ty: ty, mul, add, mask } => {
            let (t, m, a, mk) = (ty.rust_name(), fmt_lit(*ty, *mul), fmt_lit(*ty, *add), fmt_lit(*ty, *mask));
            format!(
                "pub fn {n}_{l}(src: &[{t}; {l}], out: &mut [{t}; {l}]) {{\n    for i in 0..{l} {{\n\
                 \x20       out[i] = src[i].wrapping_mul({m}).wrapping_add({a}) & {mk};\n    }}\n}}\n"
            )
        }
    })
}
fn schedule_for_reemit(opt: &Kernel, p: &CpuProfile) -> Result<(Kernel, ScheduleReport), CompileError> {
    let base = kernel_reg_budget(opt, p.reg_budget());
    if let Ok(sched) = schedule_and_verify(opt, base) { return Ok((opt.clone(), sched)); }
    let remat = remat_readonly_loads(opt, 8);
    let sched = schedule_and_verify(&remat, base)
        .or_else(|_| schedule_and_verify(&remat, RegBudget { max_gprs: 32, max_vecs: 160 }))?;
    Ok((remat, sched))
}
fn verify_hw_zero_spills(opt: &Kernel, p: &CpuProfile) -> bool {
    let b = kernel_reg_budget(opt, p.reg_budget());
    match p.simd {
        SimdTier::WasmSimd128 => compile_kernel_wasm(opt, b).is_ok(),
        SimdTier::Neon128 => emit_kernel_elf_with_pf(
            opt, b, TargetIsa::Aarch64, false, false, p.prefetch_distance_bytes(),
        ).map_or(false, |o| o.zero_spills),
        _ => compile_kernel_direct_for_profile(opt, p, TargetIsa::X86_64).map_or(false, |o| o.zero_spills),
    }
}
/// @domain blk: 0..=64, ln0: 0..=1024
fn fill_masked_ballot_lane4(dst: &mut [i64; 4], blk: i64, ln0: i64, m: i64, t: i64) {
    for k in 0..4usize {
        let ln = ln0 + (k as i64);
        dst[k] = if ((ln + blk) % 3) == 0 { (blk * 256) | t } else { (t ^ 0x55) & m };
    }
}
/// @domain blk: 0..=64, ln0: 0..=1024, plen: 0..=1024
fn fill_prefix_eq_lane4(d0: &mut [i64; 4], d1: &mut [i64; 4], blk: i64, ln0: i64, plen: i64) {
    for k in 0..4usize {
        let ln = ln0 + (k as i64);
        let base = (blk * 31 + ln * 7) & 0xFF;
        d0[k] = base;
        let v1 = if ln < plen { base } else { base ^ 0x01 };
        d1[k] = v1;
    }
}
pub(crate) fn build_spec_inputs(spec: &KernelSpec, k: &Kernel, lanes: usize) -> Vec<Vec<i64>> {
    let mut inp = build_bench_inputs(k, BENCH_BLOCKS, 0x5E1F_6E40_u64 ^ (lanes as u64));
    match spec {
        KernelSpec::MaskedEqBallot { .. } if inp.len() >= 3 => {
            for blk in 0..8usize.min(BENCH_BLOCKS) {
                let (m, t) = (0xFFi64, (blk as i64 * 17) & 0xFF);
                if let Some(s1) = inp.get_mut(1).and_then(|v| v.get_mut(blk)) { *s1 = m; }
                if let Some(s2) = inp.get_mut(2).and_then(|v| v.get_mut(blk)) { *s2 = t; }
                if let Some(row0) = inp.get_mut(0).and_then(|v| v.get_mut(blk * lanes..(blk + 1) * lanes)) {
                    for (ci, ch) in row0.chunks_mut(4).enumerate() {
                        let mut tmp = [0i64; 4];
                        fill_masked_ballot_lane4(&mut tmp, blk as i64, (ci * 4) as i64, m, t);
                        for j in 0..ch.len().min(4) {
                            if let Some(d) = ch.get_mut(j) { *d = tmp[j]; }
                        }
                    }
                }
            }
        }
        KernelSpec::PrefixEqLen { .. } if inp.len() >= 2 => {
            let tgts = [0, 1, 3, lanes / 2, lanes.saturating_sub(1), lanes, 7.min(lanes), 15.min(lanes)];
            let (s0, rest) = inp.split_at_mut(1);
            for (blk, &plen) in tgts.iter().enumerate().take(BENCH_BLOCKS) {
                if let (Some(r0), Some(r1)) = (
                    s0.first_mut().and_then(|v| v.get_mut(blk * lanes..(blk + 1) * lanes)),
                    rest.first_mut().and_then(|v| v.get_mut(blk * lanes..(blk + 1) * lanes)),
                ) {
                    for (ci, (c0, c1)) in r0.chunks_mut(4).zip(r1.chunks_mut(4)).enumerate() {
                        let (mut t0, mut t1) = ([0i64; 4], [0i64; 4]);
                        fill_prefix_eq_lane4(&mut t0, &mut t1, blk as i64, (ci * 4) as i64, plen as i64);
                        for j in 0..c0.len().min(4) {
                            if let Some(d) = c0.get_mut(j) { *d = t0[j]; }
                        }
                        for j in 0..c1.len().min(4) {
                            if let Some(d) = c1.get_mut(j) { *d = t1[j]; }
                        }
                    }
                }
            }
        }
        _ => {}
    }
    inp
}
pub fn bootstrap_spec_for_profile(
    spec: &KernelSpec, p: &CpuProfile,
) -> Result<SelfGenArtifact, CompileError> {
    let (lanes, entry) = (spec_lanes(spec, p)?, spec_entry_fn_name(spec, p));
    let bootstrap_rust = emit_spec_rust(spec, p)?;
    let k1 = parse_rust_pipeline(&bootstrap_rust, &entry)?;
    let opt1 = optimize_kernel(&k1)?;
    let live_cost_r1 = opt1.live_cost();
    let (sched_k, sched1) = schedule_for_reemit(&opt1, p)?;
    let zero_spills = verify_hw_zero_spills(&opt1, p);
    let self_emitted_rust = emit_rust(&sched_k, &sched1)?;
    let opt2 = optimize_kernel(&parse_rust_kernel(&self_emitted_rust)?)?;
    let live_cost_r2 = opt2.live_cost();
    let fixed_point_ok = live_cost_r2.total_latency <= live_cost_r1.total_latency
        && live_cost_r2.total_nodes <= live_cost_r1.total_nodes;
    let compiled = CompiledKernel {
        optimized: sched_k, original_cost: k1.live_cost(), optimized_cost: live_cost_r1,
        schedule: sched1, rust_source: self_emitted_rust.clone(),
    };
    let ntf1_spec = verify_ntf1_airlock(&export_kernel_ntf1(&compiled))
        .map_err(|e| CompileError::BackendError(format!("ntf1 airlock: {e}")))?;
    let inp = build_spec_inputs(spec, &k1, lanes);
    let c1 = eval_primary_output_checksum(&k1, &inp, BENCH_BLOCKS)?.0;
    let c2 = eval_primary_output_checksum(&opt1, &inp, BENCH_BLOCKS)?.0;
    let c3 = eval_primary_output_checksum(&opt2, &inp, BENCH_BLOCKS)?.0;
    if c1 != c2 || c1 != c3 {
        return Err(CompileError::BackendError(format!(
            "self-gen checksum mismatch for {entry}: k1={c1:#x} opt1={c2:#x} opt2={c3:#x}"
        )));
    }
    Ok(SelfGenArtifact {
        profile: p.name.clone(), simd: p.simd, lanes, bootstrap_rust, self_emitted_rust,
        live_cost_r1, live_cost_r2, fixed_point_ok, zero_spills, ntf1_spec, checksum: c1,
    })
}
