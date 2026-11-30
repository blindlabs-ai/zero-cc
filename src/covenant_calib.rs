//! Semi-Permeable Covenant Hardware Reality Sensor & Dead-Man's Switch Calibration.
//!
//! Anchors analytical LZ kernel cost estimates (`I(src; Theta*) = 0`) against live
//! standalone `ET_EXEC` silicon measurements on `x86_64` Unix hosts and trips explicit
//! authority-revocation fuses when manual tuning exceeds the 2-wave cap or when model
//! predictions drift beyond tolerance from hardware reality.

use std::env;
use std::fmt::Write;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::cpu_spec::{parse_proc_cpuinfo, CpuProfile, SimdTier};
use crate::ir::{CompileError, Kernel};
use crate::isa::{
    bench_tile_blocks, build_bench_inputs, compile_bench_elf_exec_for_profile,
    eval_primary_output_checksum, fnv1a64, BenchExec,
};
use crate::lz_codegen::{
    emit_lz_bundle_for_profile, is_valid_lz_lane_geometry, kib_to_bytes, lz_ballot_spec, lz_lce_spec,
};
use crate::rust_fe::parse_rust_pipeline;
use crate::spec_gen::{emit_spec_rust, spec_entry_fn_name, KernelSpec};

const CONTRACT_MAGIC: &str = "# zero-cc covenant_calib v1";
const CALIB_SEED: u64 = 0x243F_6A88_85A3_08D3;
const L1_WARMUP_ITERS: usize = 32;
const L1_BENCH_ITERS: usize = 1024;
const SPILL_WARMUP_ITERS: usize = 2;
const SPILL_BENCH_ITERS: usize = 16;

/// Default maximum allowed relative drift between analytical model and silicon (`15%`).
pub const DEFAULT_MAX_DRIFT_PERMILLE: u64 = 150;
/// Fuse A threshold: maximum allowed manual codec micro-tuning waves (`2`).
pub const MAX_MANUAL_WAVES: u32 = 2;

static CALIB_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Dead-Man's Switch authority state for the Semi-Permeable Covenant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SwitchState {
    Nominal,
    RevokeCodecAuthority,
    RevokeModelAuthority,
}

impl SwitchState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nominal => "nominal",
            Self::RevokeCodecAuthority => "revoke_codec_authority",
            Self::RevokeModelAuthority => "revoke_model_authority",
        }
    }

    pub fn parse_str(raw: &str) -> Result<Self, CompileError> {
        match raw.trim() {
            "nominal" => Ok(Self::Nominal),
            "revoke_codec_authority" => Ok(Self::RevokeCodecAuthority),
            "revoke_model_authority" => Ok(Self::RevokeModelAuthority),
            other => Err(cerr(format!("unknown switch_state '{other}'"))),
        }
    }
}

/// Live measurement collected from executing a compiled standalone `ET_EXEC` benchmark.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveKernelProbe {
    pub kernel_name: String,
    pub vector_mode: String,
    pub tile_bytes: usize,
    pub tile_blocks: usize,
    pub total_blocks: u64,
    pub bytes_per_block: usize,
    pub elapsed_ns: u64,
    pub ns_per_block_q8: u64,
    pub mb_per_sec: u64,
    pub checksum: u64,
    pub zero_spills: bool,
}

/// Paired L1D-resident (`l1d / 2`) vs L2-spill (`l2 * 2`) live `ET_EXEC` silicon probe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveHostCalib {
    pub profile: String,
    pub ballot_l1: LiveKernelProbe,
    pub ballot_l2_spill: LiveKernelProbe,
    pub lce_l1: LiveKernelProbe,
    pub lce_l2_spill: LiveKernelProbe,
    pub zero_spills: bool,
    pub live_l1_ns_per_kb_q8: u64,
    pub live_spill_ns_per_kb_q8: u64,
}

/// Deterministic analytical + optional live calibration contract for a [`CpuProfile`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LzCalibRecord {
    pub profile: String,
    pub simd: SimdTier,
    pub ballot_lanes: usize,
    pub lce_lanes: usize,
    pub l1d_bytes: usize,
    pub l2_bytes: usize,
    pub ballot_live_lat: u64,
    pub lce_live_lat: u64,
    pub est_l1_cyc_per_kb_q8: u64,
    pub est_l2_cyc_per_kb_q8: u64,
    pub est_spill_cyc_per_kb_q8: u64,
    pub live_l1_ns_per_kb_q8: u64,
    pub live_spill_ns_per_kb_q8: u64,
    pub drift_permille: u64,
    pub manual_waves: u32,
    pub switch_state: SwitchState,
    pub zero_spills: bool,
}

fn cerr(msg: impl Into<String>) -> CompileError {
    CompileError::ParseError(msg.into())
}

fn berr(msg: impl Into<String>) -> CompileError {
    CompileError::BackendError(msg.into())
}

pub(crate) const fn simd_tier_scale_q8(simd: SimdTier) -> u64 {
    match simd {
        SimdTier::Avx512Native512 => 224,
        SimdTier::Avx512Split256 => 256,
        SimdTier::Avx2 => 272,
        SimdTier::Neon128 => 288,
        SimdTier::Avx2Split128 => 352,
        SimdTier::WasmSimd128 => 416,
    }
}

/// Computes bounded integer relative divergence `|est - live| * 1000 / live` in permille.
/// @domain est_rate_q8: 1..=1000000000, live_rate_q8: 1..=1000000000
pub const fn compute_drift_permille(est_rate_q8: u64, live_rate_q8: u64) -> u64 {
    let diff = if est_rate_q8 >= live_rate_q8 {
        est_rate_q8 - live_rate_q8
    } else {
        live_rate_q8 - est_rate_q8
    };
    (diff * 1000) / live_rate_q8
}

/// Estimates L1D-resident cycles per KiB in Q8 fixed point from IR latency and SIMD width.
/// @domain ir_lat: 1..=10000, bytes_per_iter: 4..=128, tier_scale_q8: 64..=1024, l1d_kib: 8..=1024
pub const fn est_l1_cycles_per_kb_q8(
    ir_lat: u64,
    bytes_per_iter: u64,
    tier_scale_q8: u64,
    l1d_kib: u64,
) -> u64 {
    let iters_per_kb = (1024 + bytes_per_iter - 1) / bytes_per_iter;
    let base_q8 = iters_per_kb * ir_lat * tier_scale_q8;
    let l1_bonus = if l1d_kib >= 128 {
        24
    } else if l1d_kib >= 64 {
        16
    } else if l1d_kib >= 48 {
        8
    } else {
        0
    };
    (base_q8 * (256 - l1_bonus)) / 256
}

/// Estimates incremental L2 fetch penalty per KiB in Q8 fixed point from cache geometry.
/// @domain line_bytes: 32..=256, l2_kib: 64..=16384, l1d_ways: 1..=32
pub const fn est_l2_penalty_q8(line_bytes: u64, l2_kib: u64, l1d_ways: u64) -> u64 {
    let lines_per_kb = (1024 + line_bytes - 1) / line_bytes;
    let l2_cyc = if l2_kib >= 2048 {
        10
    } else if l2_kib >= 1024 {
        11
    } else {
        13
    };
    let assoc_pen = if l1d_ways < 8 { 2 } else { 0 };
    lines_per_kb * (l2_cyc + assoc_pen) * 256
}

/// Estimates incremental L2-spill (L3/DRAM) penalty per KiB in Q8 fixed point.
/// @domain line_bytes: 32..=256, l2_kib: 64..=16384, l3_ccx_mib: 0..=1024
pub const fn est_spill_penalty_q8(line_bytes: u64, l2_kib: u64, l3_ccx_mib: u64) -> u64 {
    let lines_per_kb = (1024 + line_bytes - 1) / line_bytes;
    let l3_cyc = if l3_ccx_mib >= 48 {
        28
    } else if l3_ccx_mib >= 32 {
        32
    } else if l3_ccx_mib >= 16 {
        38
    } else {
        44
    };
    let l2_relief = if l2_kib >= 2048 { 4 } else if l2_kib >= 1024 { 2 } else { 0 };
    lines_per_kb * (l3_cyc - l2_relief) * 256
}

/// Total panic-free wrapper computing integer relative divergence in permille over all `u64`.
pub fn drift_permille_u64(est_rate_q8: u64, live_rate_q8: u64) -> u64 {
    if live_rate_q8 == 0 {
        return if est_rate_q8 == 0 { 0 } else { u64::MAX };
    }
    if est_rate_q8 >= 1
        && est_rate_q8 <= 1_000_000_000
        && live_rate_q8 <= 1_000_000_000
    {
        return compute_drift_permille(est_rate_q8, live_rate_q8);
    }
    let diff = u128::from(est_rate_q8).abs_diff(u128::from(live_rate_q8));
    let perm = diff.saturating_mul(1000) / u128::from(live_rate_q8.max(1));
    u64::try_from(perm).unwrap_or(u64::MAX)
}

/// Computes bounded Q8 scaled ratio `(num * 256) / den` without overflow.
/// @domain num: 0..=1000000000000, den: 1..=1000000000000
const fn scale_ratio_q8_bounded(num: u64, den: u64) -> u64 { (num * 256) / den }

/// Evaluates bounded Dead-Man's Switch code (`0=Nominal`, `1=RevokeModel`, `2=RevokeCodec`).
/// @domain est_q8: 1..=1000000000, live_q8: 1..=1000000000, max_drift: 0..=1000000, waves: 0..=1000000
const fn eval_switch_code_bounded(est_q8: u64, live_q8: u64, max_drift: u64, waves: u32) -> u8 {
    if waves > MAX_MANUAL_WAVES { 2 }
    else if compute_drift_permille(est_q8, live_q8) > max_drift { 1 }
    else { 0 }
}

/// Evaluates the two-fuse Semi-Permeable Covenant Dead-Man's Switch:
/// - Fuse A (`manual_waves > 2`) -> `RevokeCodecAuthority`
/// - Fuse B (`drift_permille > max_drift_permille`) -> `RevokeModelAuthority`
pub fn evaluate_calibration_switch(
    est_rate_q8: u64, live_rate_q8: u64, max_drift_permille: u64, manual_waves: u32,
) -> SwitchState {
    if (1..=1_000_000_000).contains(&est_rate_q8) && (1..=1_000_000_000).contains(&live_rate_q8)
        && max_drift_permille <= 1_000_000 && manual_waves <= 1_000_000
    {
        return match eval_switch_code_bounded(est_rate_q8, live_rate_q8, max_drift_permille, manual_waves) {
            2 => SwitchState::RevokeCodecAuthority,
            1 => SwitchState::RevokeModelAuthority,
            _ => SwitchState::Nominal,
        };
    }
    if manual_waves > MAX_MANUAL_WAVES { return SwitchState::RevokeCodecAuthority; }
    if drift_permille_u64(est_rate_q8, live_rate_q8) > max_drift_permille {
        return SwitchState::RevokeModelAuthority;
    }
    SwitchState::Nominal
}

fn bound_u64(val: u64, lo: u64, hi: u64) -> u64 {
    if val < lo { lo } else if val > hi { hi } else { val }
}

/// Computes deterministic analytical LZ calibration costs for any of the 13 CPU profiles.
pub fn calibrate_lz_profile(profile: &CpuProfile) -> Result<LzCalibRecord, CompileError> {
    let bundle = emit_lz_bundle_for_profile(profile)?;
    let ballot_lanes = bundle.meta.ballot_lanes;
    let lce_lanes = bundle.meta.lce_lanes;
    let ballot_lat = bundle.ballot.live_cost_r2.total_latency.max(1);
    let lce_lat = bundle.lce.live_cost_r2.total_latency.max(1);
    let scale = simd_tier_scale_q8(profile.simd);
    let l1d_kib = bound_u64(profile.l1d_kib as u64, 8, 1024);
    let l2_kib = bound_u64(profile.l2_kib as u64, 64, 16384);
    let line_bytes = bound_u64(profile.line_bytes as u64, 32, 256);
    let l1d_ways = bound_u64(profile.l1d_ways as u64, 1, 32);
    let l3_mib = bound_u64(profile.l3_ccx_mib as u64, 0, 1024);

    let ballot_bpi = bound_u64((ballot_lanes as u64).saturating_mul(4), 4, 128);
    let lce_bpi = bound_u64(lce_lanes as u64, 4, 128);
    let est_ballot = est_l1_cycles_per_kb_q8(bound_u64(ballot_lat, 1, 10000), ballot_bpi, scale, l1d_kib);
    let est_lce = est_l1_cycles_per_kb_q8(bound_u64(lce_lat, 1, 10000), lce_bpi, scale, l1d_kib);
    let est_l1 = est_ballot.saturating_add(est_lce);
    let est_l2 = est_l1.saturating_add(est_l2_penalty_q8(line_bytes, l2_kib, l1d_ways));
    let est_spill = est_l2.saturating_add(est_spill_penalty_q8(line_bytes, l2_kib, l3_mib));

    Ok(LzCalibRecord {
        profile: profile.name.clone(),
        simd: profile.simd,
        ballot_lanes,
        lce_lanes,
        l1d_bytes: kib_to_bytes(profile.l1d_kib),
        l2_bytes: kib_to_bytes(profile.l2_kib),
        ballot_live_lat: ballot_lat,
        lce_live_lat: lce_lat,
        est_l1_cyc_per_kb_q8: est_l1,
        est_l2_cyc_per_kb_q8: est_l2,
        est_spill_cyc_per_kb_q8: est_spill,
        live_l1_ns_per_kb_q8: 0,
        live_spill_ns_per_kb_q8: 0,
        drift_permille: 0,
        manual_waves: 0,
        switch_state: SwitchState::Nominal,
        zero_spills: bundle.zero_spills,
    })
}

#[cfg(unix)]
fn set_exec_perms(p: &Path) -> Result<(), CompileError> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(p, fs::Permissions::from_mode(0o755))
        .map_err(|e| berr(format!("chmod 0755 '{}': {e}", p.display())))
}

#[cfg(not(unix))]
fn set_exec_perms(_: &Path) -> Result<(), CompileError> {
    Ok(())
}

fn decode_bench_stdout_le64(buf: &[u8; 24], out: &mut [u64; 3]) {
    for w in 0..3 {
        let base = w * 8;
        out[w] = (buf[base] as u64)
            | ((buf[base + 1] as u64) << 8)
            | ((buf[base + 2] as u64) << 16)
            | ((buf[base + 3] as u64) << 24)
            | ((buf[base + 4] as u64) << 32)
            | ((buf[base + 5] as u64) << 40)
            | ((buf[base + 6] as u64) << 48)
            | ((buf[base + 7] as u64) << 56);
    }
}

fn ns_per_kb_q8_from_probe(probe: &LiveKernelProbe) -> u64 {
    let total_bytes = u128::from(probe.total_blocks).saturating_mul(probe.bytes_per_block as u128);
    if total_bytes == 0 {
        return 0;
    }
    let num = u128::from(probe.elapsed_ns).saturating_mul(1024 * 256);
    let q8 = num / total_bytes;
    u64::try_from(q8.max(u128::from(probe.elapsed_ns > 0))).unwrap_or(u64::MAX)
}

/// Executes a compiled standalone `ET_EXEC` benchmark binary and optionally verifies exact checksum.
pub fn exec_bench_elf_live(
    k: &Kernel,
    be: &BenchExec,
    inputs: &[Vec<i64>],
    verify_checksum: bool,
) -> Result<LiveKernelProbe, CompileError> {
    if !cfg!(all(unix, target_arch = "x86_64")) {
        return Err(berr("live ET_EXEC benchmark execution requires an x86_64 Unix host"));
    }
    let seq = CALIB_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let bin_path = env::temp_dir().join(format!("zero_cc_calib_{}_{}_{seq}", k.name, std::process::id()));
    {
        use std::io::Write;
        let mut f = fs::File::create(&bin_path)
            .map_err(|e| berr(format!("create '{}': {e}", bin_path.display())))?;
        f.write_all(&be.exec.elf_bytes)
            .map_err(|e| berr(format!("write '{}': {e}", bin_path.display())))?;
        let _ = f.sync_data();
    }
    set_exec_perms(&bin_path)?;
    let mut out_res = Err(berr(format!("exec '{}': not run", bin_path.display())));
    for _ in 0..16 {
        match Command::new(&bin_path).output() {
            Ok(o) => { out_res = Ok(o); break; }
            Err(e) if e.raw_os_error() == Some(26) => {
                out_res = Err(berr(format!("exec '{}': {e}", bin_path.display())));
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            Err(e) => { out_res = Err(berr(format!("exec '{}': {e}", bin_path.display()))); break; }
        }
    }
    let _ = fs::remove_file(&bin_path);
    let out = out_res?;
    if !out.status.success() {
        return Err(berr(format!("bench '{}' exited with {:?}", k.name, out.status.code())));
    }
    let Ok(raw): Result<&[u8; 24], _> = out.stdout.as_slice().try_into() else {
        return Err(berr(format!("bench '{}' returned {} bytes (expected 24)", k.name, out.stdout.len())));
    };
    let mut fields = [0u64; 3];
    decode_bench_stdout_le64(raw, &mut fields);
    let [elapsed_ns, total_blocks, checksum] = fields;
    if total_blocks != be.total_blocks {
        return Err(berr(format!(
            "bench '{}' block count mismatch: got {total_blocks}, expected {}",
            k.name, be.total_blocks
        )));
    }
    if verify_checksum {
        let (exp_ck, _) = eval_primary_output_checksum(k, inputs, be.tile_blocks)?;
        if checksum != exp_ck {
            return Err(berr(format!(
                "bench '{}' checksum mismatch: got {checksum:#018x}, expected {exp_ck:#018x}",
                k.name
            )));
        }
    }
    let ns_per_block_q8 = if total_blocks == 0 {
        0
    } else if elapsed_ns <= 1_000_000_000_000 && total_blocks <= 1_000_000_000_000 {
        scale_ratio_q8_bounded(elapsed_ns, total_blocks)
    } else {
        u64::try_from(u128::from(elapsed_ns).saturating_mul(256) / u128::from(total_blocks.max(1)))
            .unwrap_or(u64::MAX)
    };
    let mb_per_sec = if elapsed_ns > 0 {
        let bytes = u128::from(total_blocks).saturating_mul(be.bytes_per_block as u128);
        u64::try_from(bytes.saturating_mul(1000) / u128::from(elapsed_ns.max(1))).unwrap_or(u64::MAX)
    } else {
        0
    };
    Ok(LiveKernelProbe {
        kernel_name: k.name.clone(),
        vector_mode: be.exec.vector_mode.as_str().to_string(),
        tile_bytes: be.l1_tile_bytes,
        tile_blocks: be.tile_blocks,
        total_blocks,
        bytes_per_block: be.bytes_per_block,
        elapsed_ns,
        ns_per_block_q8,
        mb_per_sec,
        checksum,
        zero_spills: be.exec.zero_spills,
    })
}

fn check_host_can_exec(profile: &CpuProfile) -> Result<(), CompileError> {
    if !cfg!(all(unix, target_arch = "x86_64")) {
        return Err(berr("calibrate_lz_host_live requires an x86_64 Unix host"));
    }
    if matches!(profile.simd, SimdTier::Neon128 | SimdTier::WasmSimd128) {
        return Err(berr(format!(
            "cannot execute {} ({}) ET_EXEC on x86_64 host",
            profile.name,
            profile.simd.as_str()
        )));
    }
    if profile.supports_avx512() {
        let has_avx512 = fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|txt| parse_proc_cpuinfo(&txt))
            .is_some_and(|info| info.has_avx512f);
        if !has_avx512 {
            return Err(berr(format!(
                "profile '{}' requires AVX-512F which is absent on this host",
                profile.name
            )));
        }
    }
    Ok(())
}

fn probe_spec_tile(
    spec: &KernelSpec,
    profile: &CpuProfile,
    tile_bytes: usize,
    warmup: usize,
    iters: usize,
) -> Result<LiveKernelProbe, CompileError> {
    let entry = spec_entry_fn_name(spec, profile);
    let src = emit_spec_rust(spec, profile)?;
    let kernel = parse_rust_pipeline(&src, &entry)?;
    let (tile_blocks, _) = bench_tile_blocks(&kernel, tile_bytes);
    let inputs = build_bench_inputs(&kernel, tile_blocks, CALIB_SEED);
    let refs: Vec<&[i64]> = inputs.iter().map(Vec::as_slice).collect();
    let be = compile_bench_elf_exec_for_profile(&kernel, profile, &refs, tile_bytes, warmup, iters)?;
    exec_bench_elf_live(&kernel, &be, &inputs, true)
}

/// Compiles and executes real standalone `ET_EXEC` binaries for `lz_ballot_spec()` and
/// `lz_lce_spec()` across L1D-resident (`l1d / 2`) vs L2-spill (`l2 * 2`) tile sizes.
pub fn calibrate_lz_host_live(profile: &CpuProfile) -> Result<LiveHostCalib, CompileError> {
    check_host_can_exec(profile)?;
    let l1_tile = kib_to_bytes(profile.l1d_kib) / 2;
    let l2_spill_tile = kib_to_bytes(profile.l2_kib).saturating_mul(2);
    let (ballot_spec, lce_spec) = (lz_ballot_spec(), lz_lce_spec());
    let ballot_l1 = probe_spec_tile(&ballot_spec, profile, l1_tile, L1_WARMUP_ITERS, L1_BENCH_ITERS)?;
    let ballot_l2_spill = probe_spec_tile(&ballot_spec, profile, l2_spill_tile, SPILL_WARMUP_ITERS, SPILL_BENCH_ITERS)?;
    let lce_l1 = probe_spec_tile(&lce_spec, profile, l1_tile, L1_WARMUP_ITERS, L1_BENCH_ITERS)?;
    let lce_l2_spill = probe_spec_tile(&lce_spec, profile, l2_spill_tile, SPILL_WARMUP_ITERS, SPILL_BENCH_ITERS)?;
    let zero_spills = ballot_l1.zero_spills && ballot_l2_spill.zero_spills
        && lce_l1.zero_spills && lce_l2_spill.zero_spills;
    let live_l1_ns_per_kb_q8 =
        ns_per_kb_q8_from_probe(&ballot_l1).saturating_add(ns_per_kb_q8_from_probe(&lce_l1));
    let live_spill_ns_per_kb_q8 =
        ns_per_kb_q8_from_probe(&ballot_l2_spill).saturating_add(ns_per_kb_q8_from_probe(&lce_l2_spill));
    Ok(LiveHostCalib {
        profile: profile.name.clone(),
        ballot_l1, ballot_l2_spill, lce_l1, lce_l2_spill,
        zero_spills, live_l1_ns_per_kb_q8, live_spill_ns_per_kb_q8,
    })
}

/// Attaches live silicon measurements to an analytical calibration record and evaluates
/// the Dead-Man's Switch on the clock-frequency-invariant L2-spill/L1 slowdown ratio.
pub fn attach_live_calibration(
    rec: &mut LzCalibRecord, live: &LiveHostCalib, max_drift_permille: u64, manual_waves: u32,
) {
    rec.live_l1_ns_per_kb_q8 = live.live_l1_ns_per_kb_q8;
    rec.live_spill_ns_per_kb_q8 = live.live_spill_ns_per_kb_q8;
    rec.manual_waves = manual_waves;
    rec.zero_spills = rec.zero_spills && live.zero_spills;
    let ratio = |num: u64, den: u64| {
        let d = den.max(1);
        if num <= 1_000_000_000_000 && d <= 1_000_000_000_000 { scale_ratio_q8_bounded(num, d) }
        else { num.saturating_mul(256) / d }
    };
    let est_ratio_q8 = ratio(rec.est_spill_cyc_per_kb_q8, rec.est_l1_cyc_per_kb_q8);
    let live_ratio_q8 = ratio(live.live_spill_ns_per_kb_q8, live.live_l1_ns_per_kb_q8);
    rec.drift_permille = drift_permille_u64(est_ratio_q8, live_ratio_q8);
    rec.switch_state =
        evaluate_calibration_switch(est_ratio_q8, live_ratio_q8, max_drift_permille, manual_waves);
}

fn format_contract_body(rec: &LzCalibRecord) -> String {
    let mut s = String::with_capacity(512);
    let _ = write!(
        s,
        "{}\nprofile={}\nsimd={}\nballot_lanes={}\nlce_lanes={}\nl1d_bytes={}\nl2_bytes={}\n\
         ballot_live_lat={}\nlce_live_lat={}\nest_l1_cyc_per_kb_q8={}\nest_l2_cyc_per_kb_q8={}\n\
         est_spill_cyc_per_kb_q8={}\nlive_l1_ns_per_kb_q8={}\nlive_spill_ns_per_kb_q8={}\n\
         drift_permille={}\nmanual_waves={}\nswitch_state={}\nzero_spills={}\n",
        CONTRACT_MAGIC, rec.profile, rec.simd.as_str(), rec.ballot_lanes, rec.lce_lanes,
        rec.l1d_bytes, rec.l2_bytes, rec.ballot_live_lat, rec.lce_live_lat,
        rec.est_l1_cyc_per_kb_q8, rec.est_l2_cyc_per_kb_q8, rec.est_spill_cyc_per_kb_q8,
        rec.live_l1_ns_per_kb_q8, rec.live_spill_ns_per_kb_q8, rec.drift_permille,
        rec.manual_waves, rec.switch_state.as_str(), rec.zero_spills,
    );
    s
}

/// Emits a canonical 7-bit ASCII tamper-checked calibration contract for `rec`.
pub fn emit_calib_contract(rec: &LzCalibRecord) -> String {
    let mut body = format_contract_body(rec);
    let ck = fnv1a64(body.as_bytes());
    let _ = writeln!(body, "checksum={ck:#018x}");
    body
}

/// Parses and fail-closed verifies a canonical calibration contract emitted by [`emit_calib_contract`].
pub fn parse_calib_contract(src: &str) -> Result<LzCalibRecord, CompileError> {
    if !src.is_ascii() { return Err(cerr("covenant_calib contract must be pure 7-bit ASCII")); }
    let mut lines = src.lines();
    let Some(magic) = lines.next() else { return Err(cerr("empty covenant_calib contract")); };
    if magic.trim() != CONTRACT_MAGIC { return Err(cerr(format!("bad covenant_calib magic '{magic}'"))); }
    let (mut seen, mut got_checksum) = (0u32, None::<u64>);
    let mut rec = LzCalibRecord {
        profile: String::new(), simd: SimdTier::Avx2, ballot_lanes: 0, lce_lanes: 0,
        l1d_bytes: 0, l2_bytes: 0, ballot_live_lat: 0, lce_live_lat: 0,
        est_l1_cyc_per_kb_q8: 0, est_l2_cyc_per_kb_q8: 0, est_spill_cyc_per_kb_q8: 0,
        live_l1_ns_per_kb_q8: 0, live_spill_ns_per_kb_q8: 0, drift_permille: 0,
        manual_waves: 0, switch_state: SwitchState::Nominal, zero_spills: false,
    };
    let mut body = String::with_capacity(src.len());
    body.push_str(CONTRACT_MAGIC);
    body.push('\n');
    let p_u64 = |k, v: &str| v.parse::<u64>().map_err(|_| cerr(format!("bad {k} '{v}'")));
    let p_usize = |k, v: &str| v.parse::<usize>().map_err(|_| cerr(format!("bad {k} '{v}'")));

    for raw in lines {
        let line = raw.trim();
        if line.is_empty() { continue; }
        let Some((k, v)) = line.split_once('=') else {
            return Err(cerr(format!("malformed covenant_calib line '{line}'")));
        };
        if k == "checksum" {
            let hex = v.strip_prefix("0x").ok_or_else(|| cerr(format!("checksum must start with 0x: '{v}'")))?;
            if got_checksum.is_some() { return Err(cerr("duplicate checksum field")); }
            got_checksum = Some(u64::from_str_radix(hex, 16)
                .map_err(|_| cerr(format!("invalid checksum hex '{v}'")))?);
            continue;
        }
        if got_checksum.is_some() {
            return Err(cerr(format!("unexpected trailing field '{k}' after checksum")));
        }
        let bit: u32 = match k {
            "profile" => { if v.is_empty() { return Err(cerr("empty profile name")); } rec.profile = v.to_string(); 0 }
            "simd" => { rec.simd = SimdTier::parse_spec(v)?; 1 }
            "ballot_lanes" => { rec.ballot_lanes = p_usize(k, v)?; 2 }
            "lce_lanes" => { rec.lce_lanes = p_usize(k, v)?; 3 }
            "l1d_bytes" => { rec.l1d_bytes = p_usize(k, v)?; 4 }
            "l2_bytes" => { rec.l2_bytes = p_usize(k, v)?; 5 }
            "ballot_live_lat" => { rec.ballot_live_lat = p_u64(k, v)?; 6 }
            "lce_live_lat" => { rec.lce_live_lat = p_u64(k, v)?; 7 }
            "est_l1_cyc_per_kb_q8" => { rec.est_l1_cyc_per_kb_q8 = p_u64("est_l1", v)?; 8 }
            "est_l2_cyc_per_kb_q8" => { rec.est_l2_cyc_per_kb_q8 = p_u64("est_l2", v)?; 9 }
            "est_spill_cyc_per_kb_q8" => { rec.est_spill_cyc_per_kb_q8 = p_u64("est_spill", v)?; 10 }
            "live_l1_ns_per_kb_q8" => { rec.live_l1_ns_per_kb_q8 = p_u64("live_l1", v)?; 11 }
            "live_spill_ns_per_kb_q8" => { rec.live_spill_ns_per_kb_q8 = p_u64("live_spill", v)?; 12 }
            "drift_permille" => { rec.drift_permille = p_u64(k, v)?; 13 }
            "manual_waves" => { rec.manual_waves = v.parse().map_err(|_| cerr(format!("bad {k} '{v}'")))?; 14 }
            "switch_state" => { rec.switch_state = SwitchState::parse_str(v)?; 15 }
            "zero_spills" => {
                rec.zero_spills = match v {
                    "true" => true,
                    "false" => false,
                    _ => return Err(cerr(format!("bad zero_spills '{v}'"))),
                };
                16
            }
            other => return Err(cerr(format!("unknown covenant_calib field '{other}'"))),
        };
        let mask = 1u32 << bit;
        if (seen & mask) != 0 { return Err(cerr(format!("duplicate covenant_calib field '{k}'"))); }
        seen |= mask;
        body.push_str(line);
        body.push('\n');
    }

    const ALL_FIELDS_MASK: u32 = (1u32 << 17) - 1;
    if seen != ALL_FIELDS_MASK { return Err(cerr(format!("incomplete covenant_calib contract (mask={seen:#x})"))); }
    let Some(want_ck) = got_checksum else { return Err(cerr("missing covenant_calib checksum")); };
    let got_ck = fnv1a64(body.as_bytes());
    if got_ck != want_ck {
        return Err(cerr(format!("covenant_calib checksum tamper: got {got_ck:#018x}, header {want_ck:#018x}")));
    }
    if !is_valid_lz_lane_geometry(rec.ballot_lanes, rec.lce_lanes) {
        return Err(cerr(format!("invalid lane geometry ballot={} lce={}", rec.ballot_lanes, rec.lce_lanes)));
    }
    if rec.l1d_bytes == 0 || rec.l2_bytes == 0 { return Err(cerr("cache bytes must be strictly positive")); }
    if !(rec.est_l1_cyc_per_kb_q8 > 0
        && rec.est_l1_cyc_per_kb_q8 < rec.est_l2_cyc_per_kb_q8
        && rec.est_l2_cyc_per_kb_q8 < rec.est_spill_cyc_per_kb_q8)
    {
        return Err(cerr("monotonic cost invariant 0 < est_l1 < est_l2 < est_spill violated"));
    }
    if rec.manual_waves > MAX_MANUAL_WAVES && rec.switch_state == SwitchState::Nominal {
        return Err(cerr("Fuse A violation: manual_waves > 2 cannot carry Nominal state"));
    }
    Ok(rec)
}
