//! Multi-CPU deterministic LZ codec kernel & helper bundle synthesis.
//!
//! For any supported [`CpuProfile`] across all 13 x86_64, AArch64 NEON, and Wasm32 SIMD128
//! targets, synthesizes the width-optimal `MaskedEqBallot` + `PrefixEqLen` fixed-point `R_2`
//! kernel pair together with cache geometry constants and `@domain`-annotated pure-`log2`
//! power-of-two offset & iso-tag `u16` delta-chain helpers.

use std::collections::BTreeMap;
use std::fmt::Write;

use crate::cpu_spec::{CpuProfile, SimdTier};
use crate::egraph::optimize_kernel;
use crate::ir::{CompileError, ElemTy};
use crate::isa::eval_primary_output_checksum;
use crate::rust_fe::parse_rust_pipeline;
use crate::spec_gen::{
    bootstrap_spec_for_profile, build_spec_inputs, spec_entry_fn_name, KernelSpec, SelfGenArtifact,
    BENCH_BLOCKS,
};

const BUNDLE_HEADER_MAGIC: &str = "// zero-cc lz_bundle v1";

/// Deterministic metadata header for an emitted multi-CPU LZ codec bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LzBundleMeta {
    pub profile: String,
    pub simd: SimdTier,
    pub ballot_lanes: usize,
    pub lce_lanes: usize,
    pub l1d_bytes: usize,
    pub l2_bytes: usize,
    pub prefetch_bytes: usize,
    pub ballot_checksum: u64,
    pub lce_checksum: u64,
    pub fixed_point_ok: bool,
    pub zero_spills: bool,
}

/// Verified multi-CPU LZ codec bundle emitted by `zero-cc`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LzBundleArtifact {
    pub meta: LzBundleMeta,
    pub ballot: SelfGenArtifact,
    pub lce: SelfGenArtifact,
    pub fixed_point_ok: bool,
    pub zero_spills: bool,
    pub rust_source: String,
}

fn berr(msg: impl Into<String>) -> CompileError {
    CompileError::ParseError(msg.into())
}

/// Canonical `MaskedEqBallot` specification for LZ hash-bucket tag probing.
pub fn lz_ballot_spec() -> KernelSpec {
    KernelSpec::MaskedEqBallot {
        name: "slot_ballot".to_string(),
        elem_ty: ElemTy::U32,
    }
}

/// Canonical `PrefixEqLen` specification for LZ longest-common-extension scanning.
pub fn lz_lce_spec() -> KernelSpec {
    KernelSpec::PrefixEqLen {
        name: "prefix_lce".to_string(),
        elem_ty: ElemTy::U8,
    }
}

/// Converts a bounded cache capacity in KiB to bytes without overflow.
/// @domain kib: 1..=65536
pub const fn kib_to_bytes(kib: usize) -> usize {
    kib * 1024
}

/// Validates supported LZ ballot/LCE SIMD lane geometries (`4|8|16` and `16|32|64`).
/// @domain ballot_lanes: 0..=256, lce_lanes: 0..=256
pub(crate) const fn is_valid_lz_lane_geometry(ballot_lanes: usize, lce_lanes: usize) -> bool {
    (ballot_lanes == 4 || ballot_lanes == 8 || ballot_lanes == 16)
        && (lce_lanes == 16 || lce_lanes == 32 || lce_lanes == 64)
}

fn emit_lz_bundle_source(
    meta: &LzBundleMeta,
    ballot_entry: &str,
    ballot_r2: &str,
    lce_r2: &str,
) -> String {
    let mut s = String::with_capacity(ballot_r2.len() + lce_r2.len() + 2048);
    let _ = write!(
        s,
        "{magic}\n\
         // profile={prof} simd={simd} ballot_lanes={bl} lce_lanes={ll}\n\
         // l1d_bytes={l1d} l2_bytes={l2} prefetch_bytes={pf}\n\
         // ballot_checksum={bchk:#018x} lce_checksum={lchk:#018x} fixed_point={fp} zero_spills={zs}\n\
         #![forbid(unsafe_code)]\n\n\
         pub const PROFILE_NAME: &str = \"{prof}\";\n\
         pub const SIMD_TIER: &str = \"{simd}\";\n\
         pub const BALLOT_LANES: usize = {bl};\n\
         pub const LCE_LANES: usize = {ll};\n\
         pub const L1D_BYTES: usize = {l1d};\n\
         pub const L2_BYTES: usize = {l2};\n\
         pub const PREFETCH_BYTES: usize = {pf};\n\
         pub const TAG_MASK: u32 = 0xFF00_0000;\n\
         pub const EPOCH_MASK: u32 = 0x00FF_FFFF;\n\n",
        magic = BUNDLE_HEADER_MAGIC,
        prof = meta.profile,
        simd = meta.simd.as_str(),
        bl = meta.ballot_lanes,
        ll = meta.lce_lanes,
        l1d = meta.l1d_bytes,
        l2 = meta.l2_bytes,
        pf = meta.prefetch_bytes,
        bchk = meta.ballot_checksum,
        lchk = meta.lce_checksum,
        fp = meta.fixed_point_ok,
        zs = meta.zero_spills,
    );
    s.push_str(ballot_r2.trim_end());
    s.push_str("\n\n");
    s.push_str(lce_r2.trim_end());
    let _ = write!(
        s,
        "\n\n\
         /// Pure-`log2` power-of-two offset decomposition: maps `offset >= 1` to `(slot, extra)`\n\
         /// where `slot = floor(log2(offset))` and `offset == (1u32 << slot) + extra`.\n\
         /// @domain offset: 1..=16777215\n\
         #[inline]\n\
         pub const fn offset_to_log2_slot_extra(offset: u32) -> (u8, u32) {{\n\
             if offset <= 1 {{\n\
                 return (0, 0);\n\
             }}\n\
             let slot = 31u32 - offset.leading_zeros();\n\
             let extra = offset ^ (1u32 << slot);\n\
             (slot as u8, extra)\n\
         }}\n\n\
         /// Ballot-filtered iso-tag `u16` delta-chain linker over a `BALLOT_LANES`-way bucket.\n\
         /// Calls `{ballot_entry}` to select the newest matching-tag lane and returns the\n\
         /// bounded `1..=65535` position delta, or `0` when absent or out of range.\n\
         /// @domain epoch_base: 0..=16777215, pos: 0..=16777215\n\
         #[inline]\n\
         pub fn link_iso_tag_delta_u16(\n\
             slots: &[u32; BALLOT_LANES],\n\
             tag: u32,\n\
             epoch_base: u32,\n\
             pos: u32,\n\
         ) -> u16 {{\n\
             let mut hit_mask = [0u32; 1];\n\
             {ballot_entry}(slots, &[TAG_MASK], &[tag & TAG_MASK], &mut hit_mask);\n\
             let hits = hit_mask[0];\n\
             if hits == 0 {{\n\
                 return 0;\n\
             }}\n\
             let idx = (hits.trailing_zeros() as usize) & (BALLOT_LANES - 1);\n\
             let prev_epoch_pos = slots[idx] & EPOCH_MASK;\n\
             let Some(prev_pos) = prev_epoch_pos.checked_sub(epoch_base) else {{\n\
                 return 0;\n\
             }};\n\
             if prev_pos < pos {{\n\
                 let delta = pos - prev_pos;\n\
                 if delta <= u16::MAX as u32 {{\n\
                     return delta as u16;\n\
                 }}\n\
             }}\n\
             0\n\
         }}\n"
    );
    s
}

/// Synthesizes a complete, fixed-point-verified, zero-spill LZ codec Rust bundle for `profile`.
pub fn emit_lz_bundle_for_profile(profile: &CpuProfile) -> Result<LzBundleArtifact, CompileError> {
    let ballot_spec = lz_ballot_spec();
    let lce_spec = lz_lce_spec();
    let ballot = bootstrap_spec_for_profile(&ballot_spec, profile)?;
    let lce = bootstrap_spec_for_profile(&lce_spec, profile)?;
    let fixed_point_ok = ballot.fixed_point_ok && lce.fixed_point_ok;
    let zero_spills = ballot.zero_spills && lce.zero_spills;
    let meta = LzBundleMeta {
        profile: profile.name.clone(),
        simd: profile.simd,
        ballot_lanes: ballot.lanes,
        lce_lanes: lce.lanes,
        l1d_bytes: kib_to_bytes(profile.l1d_kib),
        l2_bytes: kib_to_bytes(profile.l2_kib),
        prefetch_bytes: profile.prefetch_distance_bytes(),
        ballot_checksum: ballot.checksum,
        lce_checksum: lce.checksum,
        fixed_point_ok,
        zero_spills,
    };
    let ballot_entry = spec_entry_fn_name(&ballot_spec, profile);
    let rust_source = emit_lz_bundle_source(
        &meta,
        &ballot_entry,
        &ballot.self_emitted_rust,
        &lce.self_emitted_rust,
    );
    Ok(LzBundleArtifact {
        meta,
        ballot,
        lce,
        fixed_point_ok,
        zero_spills,
        rust_source,
    })
}

fn fetch_hdr<'a>(kv: &BTreeMap<&'a str, &'a str>, key: &str) -> Result<&'a str, CompileError> {
    kv.get(key)
        .copied()
        .ok_or_else(|| berr(format!("lz_bundle header missing '{key}'")))
}

fn parse_hdr_usize(kv: &BTreeMap<&str, &str>, key: &str) -> Result<usize, CompileError> {
    let raw = fetch_hdr(kv, key)?;
    raw.parse::<usize>()
        .map_err(|_| berr(format!("lz_bundle header invalid integer for '{key}': '{raw}'")))
}

fn parse_hdr_hex_u64(kv: &BTreeMap<&str, &str>, key: &str) -> Result<u64, CompileError> {
    let raw = fetch_hdr(kv, key)?;
    let hex = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .ok_or_else(|| berr(format!("lz_bundle header '{key}' must start with 0x: '{raw}'")))?;
    u64::from_str_radix(hex, 16)
        .map_err(|_| berr(format!("lz_bundle header invalid hex u64 for '{key}': '{raw}'")))
}

fn parse_hdr_bool(kv: &BTreeMap<&str, &str>, key: &str) -> Result<bool, CompileError> {
    match fetch_hdr(kv, key)? {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(berr(format!("lz_bundle header invalid bool for '{key}': '{other}'"))),
    }
}

fn parse_const_usize(src: &str, name: &str) -> Result<usize, CompileError> {
    let prefix = format!("pub const {name}: usize = ");
    for line in src.lines() {
        if let Some(rest) = line.trim().strip_prefix(&prefix) {
            let num = rest.strip_suffix(';')
                .ok_or_else(|| berr(format!("malformed const line for {name}")))?;
            return num.trim().parse::<usize>()
                .map_err(|_| berr(format!("invalid integer in const {name}: '{num}'")));
        }
    }
    Err(berr(format!("lz_bundle missing required 'pub const {name}: usize'")))
}

/// Parses and cross-checks the structured metadata header of an emitted LZ codec bundle.
pub fn parse_lz_bundle_header(src: &str) -> Result<LzBundleMeta, CompileError> {
    if !src.is_ascii() { return Err(berr("lz_bundle source must be pure 7-bit ASCII")); }
    let mut lines = src.lines().map(str::trim).filter(|l| !l.is_empty());
    let Some(magic) = lines.next() else { return Err(berr("empty lz_bundle source")); };
    if magic != BUNDLE_HEADER_MAGIC {
        return Err(berr(format!("unexpected lz_bundle magic '{magic}' (expected '{BUNDLE_HEADER_MAGIC}')")));
    }
    let mut kv: BTreeMap<&str, &str> = BTreeMap::new();
    for line in lines {
        let Some(body) = line.strip_prefix("//") else { break; };
        for tok in body.split_whitespace() {
            let Some((k, v)) = tok.split_once('=') else {
                return Err(berr(format!("bad lz_bundle header token '{tok}'")));
            };
            if kv.insert(k, v).is_some() { return Err(berr(format!("duplicate lz_bundle header key '{k}'"))); }
        }
    }
    let meta = LzBundleMeta {
        profile: fetch_hdr(&kv, "profile")?.to_string(),
        simd: SimdTier::parse_spec(fetch_hdr(&kv, "simd")?)?,
        ballot_lanes: parse_hdr_usize(&kv, "ballot_lanes")?,
        lce_lanes: parse_hdr_usize(&kv, "lce_lanes")?,
        l1d_bytes: parse_hdr_usize(&kv, "l1d_bytes")?,
        l2_bytes: parse_hdr_usize(&kv, "l2_bytes")?,
        prefetch_bytes: parse_hdr_usize(&kv, "prefetch_bytes")?,
        ballot_checksum: parse_hdr_hex_u64(&kv, "ballot_checksum")?,
        lce_checksum: parse_hdr_hex_u64(&kv, "lce_checksum")?,
        fixed_point_ok: parse_hdr_bool(&kv, "fixed_point")?,
        zero_spills: parse_hdr_bool(&kv, "zero_spills")?,
    };
    if !is_valid_lz_lane_geometry(meta.ballot_lanes, meta.lce_lanes) {
        return Err(berr(format!(
            "unsupported lz_bundle lane geometry ballot={} lce={}", meta.ballot_lanes, meta.lce_lanes
        )));
    }
    if meta.l1d_bytes == 0 || meta.l2_bytes == 0 || meta.prefetch_bytes == 0 {
        return Err(berr("lz_bundle cache geometry must be strictly positive"));
    }
    for (name, val) in [
        ("BALLOT_LANES", meta.ballot_lanes), ("LCE_LANES", meta.lce_lanes),
        ("L1D_BYTES", meta.l1d_bytes), ("L2_BYTES", meta.l2_bytes), ("PREFETCH_BYTES", meta.prefetch_bytes),
    ] {
        let got = parse_const_usize(src, name)?;
        if got != val {
            return Err(berr(format!("const {name}={got} disagrees with header value {val}")));
        }
    }
    Ok(meta)
}

fn verify_kernel_in_bundle(
    src: &str,
    spec: &KernelSpec,
    profile: &CpuProfile,
    expected: &SelfGenArtifact,
) -> Result<(), CompileError> {
    let entry = spec_entry_fn_name(spec, profile);
    let parsed = parse_rust_pipeline(src, &entry)?;
    let opt = optimize_kernel(&parsed)?;
    let live_cost = opt.live_cost();
    if live_cost.total_latency > expected.live_cost_r1.total_latency
        || live_cost.total_nodes > expected.live_cost_r1.total_nodes
    {
        return Err(CompileError::BackendError(format!(
            "lz_bundle roundtrip regression on {entry}: cost {live_cost:?} > {:?}",
            expected.live_cost_r1
        )));
    }
    let inputs = build_spec_inputs(spec, &parsed, expected.lanes);
    let (chk, _) = eval_primary_output_checksum(&opt, &inputs, BENCH_BLOCKS)?;
    if chk != expected.checksum {
        return Err(CompileError::BackendError(format!(
            "lz_bundle roundtrip checksum mismatch on {entry}: got {chk:#018x}, want {:#018x}",
            expected.checksum
        )));
    }
    Ok(())
}

/// Verifies full metadata + `R_2` kernel roundtrip equivalence on an emitted LZ bundle.
pub fn verify_lz_bundle_roundtrip(
    bundle: &LzBundleArtifact,
    profile: &CpuProfile,
) -> Result<LzBundleMeta, CompileError> {
    let parsed_meta = parse_lz_bundle_header(&bundle.rust_source)?;
    if parsed_meta != bundle.meta {
        return Err(berr(format!("lz_bundle metadata mismatch for {}", profile.name)));
    }
    verify_kernel_in_bundle(&bundle.rust_source, &lz_ballot_spec(), profile, &bundle.ballot)?;
    verify_kernel_in_bundle(&bundle.rust_source, &lz_lce_spec(), profile, &bundle.lce)?;
    Ok(parsed_meta)
}
