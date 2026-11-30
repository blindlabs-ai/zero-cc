use crate::codegen::RegBudget;
use crate::cpu_spec::CpuProfile;
use crate::ir::CompileError;
pub const UOPC_EPI_NONE: i32 = 0;
pub const UOPC_EPI_ADD: i32 = 1;
pub const UOPC_EPI_GELU: i32 = 2;
pub const UOPC_EPI_FMA: i32 = 3;
pub const UOPC_EPI_GELU_FWD: i32 = 4;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EpilogueKind { None, Add, GeluBwd, Fma, GeluFwd, Dynamic }
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TilePlan {
    pub mr: usize,
    pub nr_wide: usize,
    pub nr_mid: usize,
    pub nr_narrow: usize,
    pub k_unroll: usize,
    pub kc: usize,
    pub peak_gprs: usize,
    pub peak_vecs: usize,
    pub spills: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorKernel {
    pub name: String,
    pub epilogue: EpilogueKind,
    pub export_uopc_abi: bool,
    pub tile: TilePlan,
}
fn perr(m: impl Into<String>) -> CompileError { CompileError::ParseError(m.into()) }
pub fn plan_gemm_tiles(budget: RegBudget) -> Result<TilePlan, CompileError> {
    let plan = TilePlan {
        mr: 8, nr_wide: 48, nr_mid: 32, nr_narrow: 16, k_unroll: 4, kc: 256,
        peak_gprs: 11, peak_vecs: 29, spills: 0,
    };
    let max_v = budget.max_vecs.max(32);
    if plan.peak_gprs > budget.max_gprs || plan.peak_vecs > max_v {
        return Err(CompileError::RegisterSpill {
            peak_gprs: plan.peak_gprs, max_gprs: budget.max_gprs,
            peak_vecs: plan.peak_vecs, max_vecs: max_v,
        });
    }
    Ok(plan)
}
/// Selects GEMM K-block (`kc`) from AVX-512 support and L1D size in KiB.
/// @domain l1d_kib: 8..=1024
pub const fn gemm_kc_for_l1d(supports_avx512: bool, l1d_kib: usize) -> usize {
    if supports_avx512 { if l1d_kib >= 48 { 384 } else { 256 } } else { 128 }
}
pub fn plan_gemm_tiles_for_profile(profile: &CpuProfile) -> Result<TilePlan, CompileError> {
    let budget = profile.reg_budget();
    let kc = gemm_kc_for_l1d(profile.supports_avx512(), profile.l1d_kib);
    let plan = if profile.supports_avx512() {
        TilePlan {
            mr: 8, nr_wide: 48, nr_mid: 32, nr_narrow: 16, k_unroll: 4, kc,
            peak_gprs: 11, peak_vecs: 29, spills: 0,
        }
    } else {
        TilePlan {
            mr: 4, nr_wide: 24, nr_mid: 16, nr_narrow: 8, k_unroll: 4, kc,
            peak_gprs: 11, peak_vecs: 15, spills: 0,
        }
    };
    if plan.peak_gprs > budget.max_gprs || plan.peak_vecs > budget.max_vecs {
        return Err(CompileError::RegisterSpill {
            peak_gprs: plan.peak_gprs, max_gprs: budget.max_gprs,
            peak_vecs: plan.peak_vecs, max_vecs: budget.max_vecs,
        });
    }
    Ok(plan)
}
fn has_triple_loop(body: &str) -> bool {
    body.match_indices("for ").count() >= 3
        && (body.contains("*=") || body.contains("+=") || body.contains("mul_add"))
}
fn detect_epilogue(sig: &str, body: &str) -> EpilogueKind {
    if sig.contains("kind:") || sig.contains("kind :") { EpilogueKind::Dynamic }
    else if body.contains("gelu_fwd") { EpilogueKind::GeluFwd }
    else if body.contains("gelu") { EpilogueKind::GeluBwd }
    else if body.contains("e[") && (sig.contains("s: f32") || sig.contains("s:f32")) { EpilogueKind::Fma }
    else if body.contains("e[") { EpilogueKind::Add }
    else { EpilogueKind::None }
}
fn extract_fn_blocks(src: &str) -> Vec<(String, String, String)> {
    if !src.is_ascii() { return Vec::new(); }
    let (mut out, mut pos) = (Vec::new(), 0usize);
    while let Some(rel) = src[pos..].find("fn ") {
        let i = pos + rel;
        let prev_ok = i == 0 || src.as_bytes().get(i - 1)
            .map_or(true, |&b| !b.is_ascii_alphanumeric() && b != b'_');
        if !prev_ok { pos = i + 3; continue; }
        let after_fn = &src[i + 3..];
        let trimmed = after_fn.trim_start();
        let name_len = trimmed.bytes().take_while(|b| b.is_ascii_alphanumeric() || *b == b'_').count();
        let rest_off = i + 3 + (after_fn.len() - trimmed.len()) + name_len;
        let Some(lp_rel) = src[rest_off..].find('(') else { pos = rest_off; continue };
        let lp = rest_off + lp_rel;
        let Some(lb_rel) = src[lp..].find('{') else { pos = lp + 1; continue };
        let lb = lp + lb_rel;
        let body_len = src[lb + 1..].bytes().enumerate().try_fold(1usize, |d, (k, b)| {
            let nd = if b == b'{' { d + 1 } else if b == b'}' { d - 1 } else { d };
            if nd == 0 { Err(k + 1) } else { Ok(nd) }
        }).err();
        let Some(body_len) = body_len else { break };
        let end = lb + 1 + body_len;
        out.push((trimmed[..name_len].to_string(), src[lp..lb].to_string(), src[lb..end].to_string()));
        pos = end;
    }
    out
}
pub fn parse_rust_tensor_kernels(src: &str, budget: RegBudget) -> Result<Vec<TensorKernel>, CompileError> {
    if !src.is_ascii() { return Err(perr("non-ASCII tensor source")); }
    let tile = plan_gemm_tiles(budget)?;
    let mut out = Vec::new();
    let has_uopc_tag = src.contains("@zero_tensor uopc_sgemm");
    for (name, sig, body) in extract_fn_blocks(src) {
        let is_gemm_sig = sig.contains("f32") && (sig.contains("lda") && sig.contains("ldb") && sig.contains("ldc"));
        if !is_gemm_sig { continue; }
        let is_contraction = has_triple_loop(&body)
            || body.contains("sgemm_direct2")
            || body.contains("sgemm_dispatch");
        if !is_contraction { continue; }
        let epilogue = detect_epilogue(&sig, &body);
        let export_uopc_abi = has_uopc_tag || name.starts_with("sgemm");
        out.push(TensorKernel { name, epilogue, export_uopc_abi, tile });
    }
    if out.is_empty() { return Err(perr("no tensor GEMM kernels found")); }
    Ok(out)
}
pub fn parse_rust_tensor_kernel(src: &str, budget: RegBudget) -> Result<TensorKernel, CompileError> {
    parse_rust_tensor_kernels(src, budget)?.into_iter().next().ok_or_else(|| perr("no tensor kernel"))
}
fn exp2_frac_poly_f32(f: f32) -> f32 {
    let p = f.mul_add(0.001_333_355_8_f32, 0.009_618_129_f32);
    let p = f.mul_add(p, 0.055_504_11_f32);
    let p = f.mul_add(p, 0.240_226_5_f32);
    let p = f.mul_add(p, 0.693_147_18_f32);
    f.mul_add(p, 1.0_f32)
}
pub fn fast_exp_f32_ref(x: f32) -> f32 {
    let t = (x * 1.442_695_04_f32).min(127.0_f32).max(-126.0_f32);
    let k = t + 12_582_912.0_f32;
    let p = exp2_frac_poly_f32(t - (k - 12_582_912.0_f32));
    let bits = k.to_bits().wrapping_sub(0x4B40_0000_u32).wrapping_shl(23);
    f32::from_bits(p.to_bits().wrapping_add(bits))
}
fn gelu_erf_poly_f32(ax: f32) -> f32 {
    let t = 1.0_f32 / (0.327_591_1_f32 * ax + 1.0_f32);
    let poly = t.mul_add(1.061_405_4_f32, -1.453_152_1_f32);
    let poly = t.mul_add(poly, 1.421_413_8_f32);
    let poly = t.mul_add(poly, -0.284_496_72_f32);
    let poly = t.mul_add(poly, 0.254_829_6_f32);
    poly * t
}
pub fn gelu_fwd_f32_ref(z: f32) -> (f32, f32) {
    let x = z * 0.707_106_78_f32;
    let ax = x.abs();
    let e = fast_exp_f32_ref(-(ax * ax));
    let erf_abs = (-gelu_erf_poly_f32(ax)).mul_add(e, 1.0_f32);
    let er = f32::from_bits(erf_abs.to_bits() ^ (x.to_bits() & 0x8000_0000_u32));
    let half = (er + 1.0_f32) * 0.5_f32;
    (z * half, (z * e).mul_add(0.398_942_3_f32, half))
}
pub struct GemmMat<'a> {
    pub m: usize, pub n: usize, pub k: usize,
    pub a: &'a [f32], pub lda: usize,
    pub b: &'a [f32], pub ldb: usize, pub ldc: usize,
}
fn gemm_axpy8_f32(a: &[f32; 1], b: &[f32; 8], acc: &mut [f32; 8]) {
    for q in 0..8usize {
        acc[q] = a[0].mul_add(b[q], acc[q]);
    }
}
fn gemm_k4_axpy8_f32(
    a: &[f32; 4], b0: &[f32; 8], b1: &[f32; 8], b2: &[f32; 8], b3: &[f32; 8], acc: &mut [f32; 8],
) {
    for q in 0..8usize {
        let t0 = a[0].mul_add(b0[q], acc[q]);
        let t1 = a[1].mul_add(b1[q], t0);
        let t2 = a[2].mul_add(b2[q], t1);
        acc[q] = a[3].mul_add(b3[q], t2);
    }
}
fn gemm_epi_fma8_f32(e: &[f32; 8], s: &[f32; 1], acc: &mut [f32; 8]) {
    for q in 0..8usize {
        acc[q] = acc[q] + (s[0] * e[q]);
    }
}
fn load_b4_panel(
    b: &[f32], bp: usize, ldb: usize, take: usize,
    b0: &mut [f32; 8], b1: &mut [f32; 8], b2: &mut [f32; 8], b3: &mut [f32; 8],
) {
    let (bp1, bp2, bp3) = (bp + ldb, bp + 2 * ldb, bp + 3 * ldb);
    if let (Some(d), Some(s)) = (b0.get_mut(..take), b.get(bp..bp + take)) { d.copy_from_slice(s); }
    if let (Some(d), Some(s)) = (b1.get_mut(..take), b.get(bp1..bp1 + take)) { d.copy_from_slice(s); }
    if let (Some(d), Some(s)) = (b2.get_mut(..take), b.get(bp2..bp2 + take)) { d.copy_from_slice(s); }
    if let (Some(d), Some(s)) = (b3.get_mut(..take), b.get(bp3..bp3 + take)) { d.copy_from_slice(s); }
}
fn eval_gemm_slices(
    a: &[f32], b: &[f32], c: &mut [f32],
    m: usize, n: usize, k: usize, lda: usize, ldb: usize, ldc: usize,
) {
    let (mut b0, mut b1, mut b2, mut b3) = ([0.0_f32; 8], [0.0_f32; 8], [0.0_f32; 8], [0.0_f32; 8]);
    let (mut a4, mut a1, k4, step4) = ([0.0_f32; 4], [0.0_f32], k & !3usize, 4 * ldb);
    for i in 0..m {
        let Some(a_row) = a.get(i * lda..i * lda + k) else { continue; };
        let Some(c_row) = c.get_mut(i * ldc..i * ldc + n) else { continue; };
        for (jb, c_tile) in c_row.chunks_mut(8).enumerate() {
            let (j, take) = (jb * 8, c_tile.len());
            let mut acc = [0.0_f32; 8];
            b0.fill(0.0_f32); b1.fill(0.0_f32); b2.fill(0.0_f32); b3.fill(0.0_f32);
            for (bi, a_blk) in a_row.get(..k4).unwrap_or(&[]).chunks_exact(4).enumerate() {
                for t in 0..4usize {
                    a4[t] = a_blk.get(t).copied().unwrap_or(0.0_f32);
                }
                load_b4_panel(b, j + bi * step4, ldb, take, &mut b0, &mut b1, &mut b2, &mut b3);
                gemm_k4_axpy8_f32(&a4, &b0, &b1, &b2, &b3, &mut acc);
            }
            for (ti, &ap) in a_row.get(k4..).unwrap_or(&[]).iter().enumerate() {
                let bp = j + (k4 + ti) * ldb;
                if let Some(s) = b.get(bp..bp + take) {
                    for t in 0..take.min(8) {
                        if let Some(&v) = s.get(t) {
                            b0[t] = v;
                        }
                    }
                }
                a1[0] = ap;
                gemm_axpy8_f32(&a1, &b0, &mut acc);
            }
            for t in 0..take.min(8) {
                if let Some(d) = c_tile.get_mut(t) {
                    *d = acc[t];
                }
            }
        }
    }
}
pub fn eval_gemm_ref(g: &GemmMat<'_>, c: &mut [f32]) {
    eval_gemm_slices(g.a, g.b, c, g.m, g.n, g.k, g.lda, g.ldb, g.ldc);
}
fn apply_gelu_fwd_row(c_row: &mut [f32], eo_row: Option<&mut [f32]>) {
    if let Some(eo) = eo_row {
        for (cv, ev) in c_row.iter_mut().zip(eo.iter_mut()) {
            let (o, gv) = gelu_fwd_f32_ref(*cv);
            (*ev, *cv) = (gv, o);
        }
    } else {
        for cv in c_row.iter_mut() { *cv = gelu_fwd_f32_ref(*cv).0; }
    }
}
fn apply_gelu_mul_row(c_row: &mut [f32], e_row: &[f32]) {
    for (cv, &ev) in c_row.iter_mut().zip(e_row.iter()) {
        *cv *= gelu_fwd_f32_ref(ev).1;
    }
}
pub fn eval_gemm_epi_ref(
    g: &GemmMat<'_>, c: &mut [f32], kind: i32,
    e_in: &[f32], mut e_out: Option<&mut [f32]>, lde: usize, s: f32,
) {
    eval_gemm_slices(g.a, g.b, c, g.m, g.n, g.k, g.lda, g.ldb, g.ldc);
    if kind == UOPC_EPI_NONE { return; }
    let (m, n, ldc) = (g.m, g.n, g.ldc);
    let (mut cb, mut eb) = ([0.0_f32; 8], [0.0_f32; 8]);
    let sv = [if kind == UOPC_EPI_ADD { 1.0_f32 } else { s }];
    for i in 0..m {
        let c_row = &mut c[i * ldc..i * ldc + n];
        let e_off = i * lde;
        if kind == UOPC_EPI_GELU_FWD {
            let eo_row = e_out.as_deref_mut().map(|eo| &mut eo[e_off..e_off + n]);
            apply_gelu_fwd_row(c_row, eo_row);
        } else if kind == UOPC_EPI_ADD || kind == UOPC_EPI_FMA {
            let mut j = 0usize;
            while j < n {
                let take = (n - j).min(8);
                cb[..take].copy_from_slice(&c_row[j..j + take]);
                eb[..take].copy_from_slice(&e_in[e_off + j..e_off + j + take]);
                gemm_epi_fma8_f32(&eb, &sv, &mut cb);
                c_row[j..j + take].copy_from_slice(&cb[..take]);
                j += take;
            }
        } else if kind == UOPC_EPI_GELU {
            apply_gelu_mul_row(c_row, &e_in[e_off..e_off + n]);
        }
    }
}
pub fn export_tensor_ntf1(tk: &TensorKernel) -> String {
    let t = &tk.tile;
    format!(
        "NTF1 tensor.{}\n\
         +t Tensor.{} -> RustSrc.Parse |> Tensor.IR |> Tile.ZeroSpillPlan |> Isa.Avx512Evex |> Elf64.Emit\n\
         +t Tile/mr={}_nr={} -> Regs/gprs={}_zmm={}\n\
         -t Fault.Avx512Spill <- Guard.RegBudget_gprs={}_zmm={}\n\
         -t Fault.TailOOB <- Guard.Avx512OpmaskK1\n\
         0t Tensor.{} >< Isa.Avx512Evex\n",
        tk.name, tk.name, t.mr, t.nr_wide, t.peak_gprs, t.peak_vecs,
        t.peak_gprs, t.peak_vecs, tk.name
    )
}
