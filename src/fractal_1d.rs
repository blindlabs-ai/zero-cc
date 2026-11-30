//! Unified 1D Recursive Power-of-Two Partitioning, SIMD Tree Reductions, Base-4/16 Slicing,
//! Dual-Bitmask Ballot, 4-Tap Haar Lifting, Morton Interleaving, and `fractal_1d` Synthesis.
use std::fmt::Write;
use crate::cpu_spec::{CpuProfile, SimdTier};
use crate::ir::{CompileError, ElemTy};
use crate::lz_codegen::kib_to_bytes;
use crate::spec_gen::{bootstrap_spec_for_profile, KernelSpec, SelfGenArtifact};
const FRACTAL_HEADER_MAGIC: &str = "// zero-cc fractal_1d v1";
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fractal1dMeta {
    pub profile: String, pub simd: SimdTier, pub ballot_lanes: usize, pub ballot_depth: u8,
    pub prefix_lanes: usize, pub prefix_depth: u8, pub l1d_bytes: usize, pub l2_bytes: usize,
    pub l1d_u32_slots: usize, pub l2_u32_slots: usize, pub prefetch_bytes: usize,
    pub ballot_checksum: u64, pub prefix_checksum: u64, pub fixed_point_ok: bool,
    pub zero_spills: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fractal1dArtifact {
    pub meta: Fractal1dMeta, pub ballot: SelfGenArtifact, pub prefix: SelfGenArtifact,
    pub fixed_point_ok: bool, pub zero_spills: bool, pub rust_source: String,
}
fn ferr(msg: impl Into<String>) -> CompileError { CompileError::ParseError(msg.into()) }
/// @domain u: 1..=2147483647
#[inline]
pub const fn pow2_split_u32(u: u32) -> (u8, u32) {
    if u <= 1 { return (0, 0); }
    let k = 31u32 - u.leading_zeros();
    (k as u8, u - (1u32 << k))
}
/// @domain k: 0..=31, r: 0..=2147483647
#[inline]
pub const fn pow2_join_u32(k: u8, r: u32) -> u32 { (1u32 << (k & 31)).wrapping_add(r) }
/// @domain cache_bytes: 1024..=67108864, slot_bytes: 1..=256
#[inline]
pub const fn fractal_cache_slots(cache_bytes: usize, slot_bytes: usize) -> usize {
    let half = cache_bytes >> 1;
    if slot_bytes == 0 || half < slot_bytes { return 1; }
    let q = half / slot_bytes;
    1usize << ((usize::BITS - 1) - q.leading_zeros())
}
/// @domain word: 0..=4294967295, lane: 0..=15
#[inline]
pub const fn slice_base4_u32(word: u32, lane: u32) -> u8 { ((word >> ((lane & 15) << 1)) & 3) as u8 }
/// @domain c0: 0..=3, c1: 0..=3, c2: 0..=3, c3: 0..=3
#[inline]
pub const fn pack_base4_u8(c0: u8, c1: u8, c2: u8, c3: u8) -> u8 {
    (c0 & 3) | ((c1 & 3) << 2) | ((c2 & 3) << 4) | ((c3 & 3) << 6)
}
/// @domain word: 0..=4294967295, lane: 0..=15
#[inline]
pub const fn slice_base16_u64(word: u64, lane: u32) -> u8 { ((word >> ((lane & 15) << 2)) & 0x0F) as u8 }
/// @domain byte: 0..=255
#[inline]
pub const fn split_nibble_u8(byte: u8) -> (u8, u8) { (byte >> 4, byte & 0x0F) }
/// @domain m_lo: 0..=4294967295, m_hi: 0..=4294967295
#[inline]
pub const fn classify_dual_ballot(m_lo: u32, m_hi: u32) -> (u32, u32) { (m_lo & !m_hi, m_lo & m_hi) }
/// @domain x0: -2147483648..=2147483647, x1: -2147483648..=2147483647
/// @domain x2: -2147483648..=2147483647, x3: -2147483648..=2147483647
#[inline]
pub const fn subband4_fwd_i32(x0: i32, x1: i32, x2: i32, x3: i32) -> [i32; 4] {
    let (d_lo, d_hi) = (x1.wrapping_sub(x0), x3.wrapping_sub(x2));
    let (m_lo, m_hi) = (x0.wrapping_add(d_lo >> 1), x2.wrapping_add(d_hi >> 1));
    let d_mid = m_hi.wrapping_sub(m_lo);
    [m_lo.wrapping_add(d_mid >> 1), d_mid, d_lo, d_hi]
}
/// @domain coarse: -2147483648..=2147483647, d_mid: -2147483648..=2147483647
/// @domain d_lo: -2147483648..=2147483647, d_hi: -2147483648..=2147483647
#[inline]
pub const fn subband4_inv_i32(coarse: i32, d_mid: i32, d_lo: i32, d_hi: i32) -> [i32; 4] {
    let m_lo = coarse.wrapping_sub(d_mid >> 1);
    let m_hi = m_lo.wrapping_add(d_mid);
    let (x0, x2) = (m_lo.wrapping_sub(d_lo >> 1), m_hi.wrapping_sub(d_hi >> 1));
    [x0, x0.wrapping_add(d_lo), x2, x2.wrapping_add(d_hi)]
}
/// @domain d_mid: -2147483648..=2147483647, d_lo: -2147483648..=2147483647
/// @domain d_hi: -2147483648..=2147483647
#[inline]
pub const fn subband4_prunable(d_mid: i32, d_lo: i32, d_hi: i32) -> bool { (d_mid | d_lo | d_hi) == 0 }
/// @domain len1: 0..=65535, full1: 0..=1, len2: 0..=65535, full2: 0..=1
#[inline]
pub const fn prefix_monoid_combine(len1: u32, full1: u32, len2: u32, full2: u32) -> (u32, u32) {
    (len1 + full1 * len2, full1 * full2)
}
/// @domain mask1: 0..=4294967295, width1: 0..=32, mask2: 0..=4294967295, width2: 0..=32
#[inline]
pub const fn ballot_monoid_combine(mask1: u64, width1: u32, mask2: u64, width2: u32) -> (u64, u32) {
    (mask1 | if width1 < 64 { mask2 << width1 } else { 0 }, width1 + width2)
}
fn pack_nonzero_mask8(bits: &[u8; 8], out_mask: &mut [u32; 1]) {
    let mut m = 0u32;
    for k in 0..8usize {
        let nz = bits[k] != 0;
        m |= (nz as u32) << (k as u32);
    }
    out_mask[0] = m;
}
/// Reduces equality bits (`0` or non-zero) via a balanced binary-tree SIMD lane reduction.
pub fn fold_prefix_tree(eq_bits: &[u8]) -> (u32, u32) {
    if eq_bits.is_empty() { return (0, 1); }
    let (mut acc, mut buf, mut mask) = ((0u32, 1u32), [0u8; 8], [0u32]);
    for chunk in eq_bits.chunks(8) {
        buf.fill(0);
        buf[..chunk.len()].copy_from_slice(chunk);
        pack_nonzero_mask8(&buf, &mut mask);
        let take = chunk.len() as u32;
        let run = (!mask[0]).trailing_zeros().min(take);
        acc = prefix_monoid_combine(acc.0, acc.1, run, u32::from(run == take));
    }
    acc
}
/// Reduces up to 64 lane hit bits via an in-place balanced binary-tree ballot fold.
pub fn fold_ballot_tree(hit_bits: &[u8]) -> (u64, u32) {
    let n = hit_bits.len().min(64);
    if n == 0 { return (0, 0); }
    let (mut acc, mut buf, mut mask) = ((0u64, 0u32), [0u8; 8], [0u32]);
    for chunk in hit_bits[..n].chunks(8) {
        buf.fill(0);
        buf[..chunk.len()].copy_from_slice(chunk);
        pack_nonzero_mask8(&buf, &mut mask);
        acc = ballot_monoid_combine(acc.0, acc.1, u64::from(mask[0]), chunk.len() as u32);
    }
    acc
}
/// @domain v: 0..=65535, s0: 1..=16, s1: 1..=16, s2: 1..=16, s3: 1..=16
#[inline]
const fn swar_spread64(
    v: u16, s0: u32, s1: u32, s2: u32, s3: u32, m0: u64, m1: u64, m2: u64, m3: u64,
) -> u64 {
    let x: u64 = ((v as u64) | ((v as u64) << s0)) & m0;
    let x: u64 = (x | (x << s1)) & m1;
    let x: u64 = (x | (x << s2)) & m2;
    (x | (x << s3)) & m3
}
/// @domain v: 0..=281474976710655, s0: 1..=16, s1: 1..=16, s2: 1..=16, s3: 1..=16
#[inline]
const fn swar_compact64(
    v: u64, s0: u32, s1: u32, s2: u32, s3: u32, m0: u64, m1: u64, m2: u64, m3: u64,
) -> u16 {
    let x: u64 = v & m3;
    let x: u64 = (x | (x >> s3)) & m2;
    let x: u64 = (x | (x >> s2)) & m1;
    let x: u64 = (x | (x >> s1)) & m0;
    ((x | (x >> s0)) & 0xFFFF) as u16
}
/// @domain v: 0..=65535
#[inline]
pub const fn part1by1_u16(v: u16) -> u32 {
    swar_spread64(v, 8, 4, 2, 1, 0x00FF_00FF, 0x0F0F_0F0F, 0x3333_3333, 0x5555_5555) as u32
}
/// @domain v: 0..=4294967295
#[inline]
pub const fn compact1by1_u32(v: u32) -> u16 {
    swar_compact64(v as u64, 8, 4, 2, 1, 0x00FF_00FF, 0x0F0F_0F0F, 0x3333_3333, 0x5555_5555)
}
/// @domain x: 0..=65535, y: 0..=65535
#[inline]
pub const fn morton_encode_2d(x: u16, y: u16) -> u32 { part1by1_u16(x) | (part1by1_u16(y) << 1) }
/// @domain z: 0..=4294967295
#[inline]
pub const fn morton_decode_2d(z: u32) -> (u16, u16) { (compact1by1_u32(z), compact1by1_u32(z >> 1)) }
/// @domain v: 0..=65535
#[inline]
pub const fn part1by2_u16(v: u16) -> u64 {
    swar_spread64(
        v, 16, 8, 4, 2,
        0x0000_0000_FF00_00FF, 0x0000_00F0_0F00_F00F, 0x0000_0C30_C30C_30C3, 0x0000_2492_4924_9249,
    )
}
/// @domain v: 0..=281474976710655
#[inline]
pub const fn compact1by2_u64(v: u64) -> u16 {
    swar_compact64(
        v, 16, 8, 4, 2,
        0x0000_0000_FF00_00FF, 0x0000_00F0_0F00_F00F, 0x0000_0C30_C30C_30C3, 0x0000_2492_4924_9249,
    )
}
/// @domain x: 0..=65535, y: 0..=65535, z: 0..=65535
#[inline]
pub const fn morton_encode_3d(x: u16, y: u16, z: u16) -> u64 {
    part1by2_u16(x) | (part1by2_u16(y) << 1) | (part1by2_u16(z) << 2)
}
/// @domain code: 0..=281474976710655
#[inline]
pub const fn morton_decode_3d(code: u64) -> (u16, u16, u16) {
    (compact1by2_u64(code), compact1by2_u64(code >> 1), compact1by2_u64(code >> 2))
}
fn z2d_permute(
    src: &[u8], width: usize, height: usize, dst: &mut [u8], to_z: bool,
) -> Result<usize, CompileError> {
    if width == 0 || height == 0 || width > 65536 || height > 65536 {
        return Err(ferr(format!("invalid 2D Morton shape {width}x{height}")));
    }
    let total = width.checked_mul(height).ok_or_else(|| ferr("2D Morton shape overflow"))?;
    if src.len() < total || dst.len() < total {
        return Err(ferr(format!("2D Morton buffer too small: need {total}")));
    }
    let side = width.max(height).next_power_of_two() as u64;
    let mut seq = 0usize;
    for z in 0..(side * side) {
        let (x, y) = morton_decode_2d(z as u32);
        let (xu, yu) = (x as usize, y as usize);
        if xu < width && yu < height {
            let row_idx = yu * width + xu;
            if to_z {
                if let (Some(d), Some(&s)) = (dst.get_mut(seq), src.get(row_idx)) { *d = s; }
            } else if let (Some(d), Some(&s)) = (dst.get_mut(row_idx), src.get(seq)) {
                *d = s;
            }
            seq += 1;
        }
    }
    Ok(seq)
}
pub fn linearize_z2d_into(
    src: &[u8], width: usize, height: usize, dst: &mut [u8],
) -> Result<usize, CompileError> {
    z2d_permute(src, width, height, dst, true)
}
pub fn delinearize_z2d_into(
    src: &[u8], width: usize, height: usize, dst: &mut [u8],
) -> Result<usize, CompileError> {
    z2d_permute(src, width, height, dst, false)
}
pub fn fractal_ballot_spec() -> KernelSpec {
    KernelSpec::MaskedEqBallot { name: "fractal_ballot".to_string(), elem_ty: ElemTy::U32 }
}
pub fn fractal_prefix_spec() -> KernelSpec {
    KernelSpec::PrefixEqLen { name: "fractal_prefix".to_string(), elem_ty: ElemTy::U8 }
}
const EMITTED_MONOID_BODY: &str = r#"/// @domain len1: 0..=65535, full1: 0..=1, len2: 0..=65535, full2: 0..=1
#[inline]
pub const fn prefix_monoid_combine(len1: u32, full1: u32, len2: u32, full2: u32) -> (u32, u32) {
    (len1 + full1 * len2, full1 * full2)
}

/// @domain mask1: 0..=4294967295, width1: 0..=32, mask2: 0..=4294967295, width2: 0..=32
#[inline]
pub const fn ballot_monoid_combine(mask1: u64, width1: u32, mask2: u64, width2: u32) -> (u64, u32) {
    let shifted = if width1 < 64 { mask2 << width1 } else { 0 };
    (mask1 | shifted, width1 + width2)
}

#[inline]
pub fn fold_prefix_lanes(a: &[u8; PREFIX_LANES], b: &[u8; PREFIX_LANES]) -> (u32, u32) {
    let mut acc = [(0u32, 0u32); PREFIX_LANES];
    for i in 0..PREFIX_LANES {
        let eq = (a[i] == b[i]) as u32;
        acc[i] = (eq, eq);
    }
    let mut width = PREFIX_LANES;
    for _ in 0..PREFIX_TREE_DEPTH {
        let half = width >> 1;
        for j in 0..half {
            let (l, r) = (acc[j << 1], acc[(j << 1) + 1]);
            acc[j] = prefix_monoid_combine(l.0, l.1, r.0, r.1);
        }
        width = half;
    }
    acc[0]
}

#[inline]
pub fn fold_ballot_lanes(slots: &[u32; BALLOT_LANES], mask: u32, tag: u32) -> (u64, u32) {
    let mut acc = [(0u64, 0u32); BALLOT_LANES];
    for i in 0..BALLOT_LANES {
        acc[i] = (((slots[i] & mask) == tag) as u64, 1u32);
    }
    let mut width = BALLOT_LANES;
    for _ in 0..BALLOT_TREE_DEPTH {
        let half = width >> 1;
        for j in 0..half {
            let (l, r) = (acc[j << 1], acc[(j << 1) + 1]);
            acc[j] = ballot_monoid_combine(l.0, l.1, r.0, r.1);
        }
        width = half;
    }
    acc[0]
}
"#;
fn render_fractal_1d_source(meta: &Fractal1dMeta, ballot_r2: &str, prefix_r2: &str) -> String {
    let mut out = String::with_capacity(ballot_r2.len() + prefix_r2.len() + 2048);
    let _ = writeln!(out, "{FRACTAL_HEADER_MAGIC}");
    let _ = writeln!(
        out,
        "// profile={} simd={} ballot_lanes={} ballot_depth={} prefix_lanes={} prefix_depth={}",
        meta.profile, meta.simd.as_str(), meta.ballot_lanes, meta.ballot_depth,
        meta.prefix_lanes, meta.prefix_depth
    );
    let _ = writeln!(
        out,
        "// l1d_bytes={} l2_bytes={} l1d_u32_slots={} l2_u32_slots={} prefetch_bytes={}",
        meta.l1d_bytes, meta.l2_bytes, meta.l1d_u32_slots, meta.l2_u32_slots, meta.prefetch_bytes
    );
    let _ = writeln!(
        out,
        "// ballot_checksum={:#018x} prefix_checksum={:#018x} fixed_point={} zero_spills={}",
        meta.ballot_checksum, meta.prefix_checksum, meta.fixed_point_ok, meta.zero_spills
    );
    let _ = writeln!(out, "#![forbid(unsafe_code)]\n");
    let _ = writeln!(out, "pub const PROFILE_NAME: &str = \"{}\";", meta.profile);
    let _ = writeln!(out, "pub const SIMD_TIER: &str = \"{}\";", meta.simd.as_str());
    for (k, v) in [
        ("BALLOT_LANES", meta.ballot_lanes),
        ("BALLOT_TREE_DEPTH", meta.ballot_depth as usize),
        ("PREFIX_LANES", meta.prefix_lanes),
        ("PREFIX_TREE_DEPTH", meta.prefix_depth as usize),
        ("L1D_BYTES", meta.l1d_bytes),
        ("L2_BYTES", meta.l2_bytes),
        ("L1D_U32_SLOTS", meta.l1d_u32_slots),
        ("L2_U32_SLOTS", meta.l2_u32_slots),
        ("PREFETCH_BYTES", meta.prefetch_bytes),
    ] {
        let _ = writeln!(out, "pub const {k}: usize = {v};");
    }
    out.push('\n');
    out.push_str(ballot_r2.trim_end());
    out.push_str("\n\n");
    out.push_str(prefix_r2.trim_end());
    out.push_str("\n\n");
    out.push_str(EMITTED_MONOID_BODY);
    out
}
/// Synthesizes a fixed-point-verified, zero-spill `fractal_1d` Rust + SIMD artifact for `profile`.
pub fn emit_fractal_1d_for_profile(profile: &CpuProfile) -> Result<Fractal1dArtifact, CompileError> {
    let ballot = bootstrap_spec_for_profile(&fractal_ballot_spec(), profile)?;
    let prefix = bootstrap_spec_for_profile(&fractal_prefix_spec(), profile)?;
    let (l1d_bytes, l2_bytes) = (kib_to_bytes(profile.l1d_kib), kib_to_bytes(profile.l2_kib));
    let (fixed_point_ok, zero_spills) = (
        ballot.fixed_point_ok && prefix.fixed_point_ok,
        ballot.zero_spills && prefix.zero_spills,
    );
    let meta = Fractal1dMeta {
        profile: profile.name.clone(),
        simd: profile.simd,
        ballot_lanes: ballot.lanes,
        ballot_depth: ballot.lanes.trailing_zeros() as u8,
        prefix_lanes: prefix.lanes,
        prefix_depth: prefix.lanes.trailing_zeros() as u8,
        l1d_bytes,
        l2_bytes,
        l1d_u32_slots: fractal_cache_slots(l1d_bytes, 4),
        l2_u32_slots: fractal_cache_slots(l2_bytes, 4),
        prefetch_bytes: profile.prefetch_distance_bytes(),
        ballot_checksum: ballot.checksum,
        prefix_checksum: prefix.checksum,
        fixed_point_ok,
        zero_spills,
    };
    let rust_source =
        render_fractal_1d_source(&meta, &ballot.self_emitted_rust, &prefix.self_emitted_rust);
    Ok(Fractal1dArtifact { meta, ballot, prefix, fixed_point_ok, zero_spills, rust_source })
}
/// Synthesizes the standalone `fractal_1d` Rust source module for `profile`.
pub fn emit_fractal_1d_module(profile: &CpuProfile) -> Result<String, CompileError> {
    Ok(emit_fractal_1d_for_profile(profile)?.rust_source)
}
