#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero_cc::{
    all_supported_cpu_specs, compile_kernel_direct_for_profile, compile_kernel_wasm,
    emit_lz_bundle_for_profile, find_cpu_profile, lz_ballot_spec, lz_lce_spec, parse_catalyze_json,
    parse_lz_bundle_header, parse_rust_pipeline, spec_entry_fn_name, verify_elf64_object,
    verify_lz_bundle_roundtrip, verify_wasm_module, CpuProfile, ElemTy, RegBudget, SimdTier,
    TargetIsa, CATALYZE_SCHEMA_V1, EM_AARCH64, EM_X86_64,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("zcc_lz_bundle_{pid}_{seq}_{tag}.{ext}"))
}

fn load_all_13_specs() -> Vec<CpuProfile> {
    let specs = all_supported_cpu_specs().expect("load all 13 supported cpu specs");
    assert_eq!(specs.len(), 13, "expected exactly 13 supported CPU profiles");
    specs
}

fn by_name<'a>(specs: &'a [CpuProfile], name: &str) -> &'a CpuProfile {
    find_cpu_profile(specs, name).unwrap_or_else(|| panic!("missing cpu profile {name}"))
}

fn check_rustc_lib_zero_warnings(tag: &str, src: &str) {
    let rs_path = temp_path(tag, "rs");
    let rlib_path = temp_path(tag, "rlib");
    fs::write(&rs_path, src).expect("write temp rust source");
    let out = Command::new("rustc")
        .args([
            "--edition",
            "2021",
            "--crate-type",
            "lib",
            "-D",
            "warnings",
            "-D",
            "unused-parens",
        ])
        .arg(&rs_path)
        .arg("-o")
        .arg(&rlib_path)
        .output()
        .expect("invoke rustc");
    let _ = fs::remove_file(&rs_path);
    let _ = fs::remove_file(&rlib_path);
    assert!(
        out.status.success(),
        "rustc failed on {tag}:\nstderr:\n{}\nsource:\n{src}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn law1_all_13_cpus_lz_bundle_fixed_point_zero_spills_and_rustc_clean() {
    let specs = load_all_13_specs();
    let mut verified = 0usize;
    for profile in &specs {
        let bundle = emit_lz_bundle_for_profile(profile)
            .unwrap_or_else(|e| panic!("emit_lz_bundle_for_profile({}) failed: {e:?}", profile.name));
        let bundle2 = emit_lz_bundle_for_profile(profile)
            .unwrap_or_else(|e| panic!("second emit({}) failed: {e:?}", profile.name));
        assert_eq!(bundle.meta, bundle2.meta, "non-deterministic meta for {}", profile.name);
        assert_eq!(
            bundle.rust_source, bundle2.rust_source,
            "non-deterministic rust_source for {}",
            profile.name
        );

        assert!(bundle.fixed_point_ok, "fixed_point_ok false on {}", profile.name);
        assert!(bundle.zero_spills, "zero_spills false on {}", profile.name);
        assert!(bundle.ballot.fixed_point_ok && bundle.ballot.zero_spills);
        assert!(bundle.lce.fixed_point_ok && bundle.lce.zero_spills);

        let exp_ballot = profile.optimal_lanes(ElemTy::U32);
        let exp_lce = profile.optimal_lanes(ElemTy::U8);
        assert_eq!(bundle.meta.profile, profile.name);
        assert_eq!(bundle.meta.simd, profile.simd);
        assert_eq!(bundle.meta.ballot_lanes, exp_ballot);
        assert_eq!(bundle.meta.lce_lanes, exp_lce);
        assert_eq!(bundle.meta.l1d_bytes, profile.l1d_kib * 1024);
        assert_eq!(bundle.meta.l2_bytes, profile.l2_kib * 1024);
        assert_eq!(bundle.meta.prefetch_bytes, profile.prefetch_distance_bytes());

        let src = &bundle.rust_source;
        assert!(src.contains("#![forbid(unsafe_code)]"));
        assert!(src.contains("pub const BALLOT_LANES: usize ="));
        assert!(src.contains("pub const LCE_LANES: usize ="));
        assert!(src.contains("pub const L1D_BYTES: usize ="));
        assert!(src.contains("pub const L2_BYTES: usize ="));
        assert!(src.contains("pub const PREFETCH_BYTES: usize ="));
        assert!(src.contains(&format!("pub fn slot_ballot_{exp_ballot}_batch(")));
        assert!(src.contains(&format!("pub fn prefix_lce_{exp_lce}_batch(")));
        assert!(src.contains("/// @domain offset: 1..=16777215"));
        assert!(src.contains("pub const fn offset_to_log2_slot_extra("));
        assert!(src.contains("pub fn link_iso_tag_delta_u16("));
        assert!(!src.contains("#[allow("));
        assert!(!src.contains(".clamp("));

        let roundtrip_meta = verify_lz_bundle_roundtrip(&bundle, profile)
            .unwrap_or_else(|e| panic!("roundtrip failed on {}: {e:?}", profile.name));
        assert_eq!(roundtrip_meta, bundle.meta);

        check_rustc_lib_zero_warnings(&format!("lz_bundle_{}", profile.name), src);
        verified += 1;
    }
    assert_eq!(verified, 13, "must certify all 13/13 CPU bundles");
}

fn compile_native_bytes_for_profile(
    bundle_src: &str,
    entry: &str,
    profile: &CpuProfile,
) -> Vec<u8> {
    let k = parse_rust_pipeline(bundle_src, entry)
        .unwrap_or_else(|e| panic!("re-parse {entry} for {}: {e:?}", profile.name));
    match profile.simd {
        SimdTier::WasmSimd128 => {
            let budget = RegBudget { max_gprs: 32, max_vecs: 160 };
            let cw = compile_kernel_wasm(&k, budget)
                .unwrap_or_else(|e| panic!("wasm compile {entry}: {e:?}"));
            let sum = verify_wasm_module(&cw.wasm_bytes).expect("verify wasm module");
            assert!(sum.has_simd128 && sum.simd_insns > 0);
            cw.wasm_bytes
        }
        SimdTier::Neon128 => {
            let obj = compile_kernel_direct_for_profile(&k, profile, TargetIsa::Aarch64)
                .unwrap_or_else(|e| panic!("aarch64 compile {entry}: {e:?}"));
            assert!(obj.zero_spills, "aarch64 {entry} must be zero-spill");
            let sum = verify_elf64_object(&obj.elf_bytes).expect("verify aarch64 ELF64");
            assert_eq!(sum.machine, EM_AARCH64);
            assert!(sum.text_size > 0);
            obj.code_bytes
        }
        _ => {
            let obj = compile_kernel_direct_for_profile(&k, profile, TargetIsa::X86_64)
                .unwrap_or_else(|e| panic!("x86_64 compile {entry} for {}: {e:?}", profile.name));
            assert!(obj.zero_spills, "x86_64 {entry} for {} must be zero-spill", profile.name);
            let sum = verify_elf64_object(&obj.elf_bytes).expect("verify x86_64 ELF64");
            assert_eq!(sum.machine, EM_X86_64);
            assert!(sum.text_size > 0);
            obj.code_bytes
        }
    }
}

#[test]
fn law2_counterfactual_multi_cpu_and_native_machine_code_knockouts() {
    let specs = load_all_13_specs();
    let targets = [
        by_name(&specs, "zen1_naples"),
        by_name(&specs, "zen2_rome"),
        by_name(&specs, "zen5_turin"),
        by_name(&specs, "arm_neoverse_v2"),
        by_name(&specs, "wasm32_simd128"),
    ];
    let apple = by_name(&specs, "apple_m_neon");

    let bundles: Vec<_> = targets
        .iter()
        .map(|p| emit_lz_bundle_for_profile(p).expect("emit target bundle"))
        .collect();
    let b_apple = emit_lz_bundle_for_profile(apple).expect("emit apple bundle");

    // Counterfactual lane geometry knockouts: zen1 (4/16) != zen2_rome (8/32) != zen5_turin (16/64).
    assert_eq!(
        (bundles[0].meta.ballot_lanes, bundles[1].meta.ballot_lanes, bundles[2].meta.ballot_lanes),
        (4, 8, 16)
    );
    assert_ne!(bundles[0].meta.ballot_lanes, bundles[1].meta.ballot_lanes);
    assert_ne!(bundles[1].meta.ballot_lanes, bundles[2].meta.ballot_lanes);
    assert_eq!(
        (bundles[0].meta.lce_lanes, bundles[1].meta.lce_lanes, bundles[2].meta.lce_lanes),
        (16, 32, 64)
    );
    assert_ne!(bundles[0].meta.lce_lanes, bundles[1].meta.lce_lanes);
    assert_ne!(bundles[1].meta.lce_lanes, bundles[2].meta.lce_lanes);

    // Counterfactual L2 cache knockouts across x86_64, ARM Neoverse/Apple, and Wasm32.
    assert_ne!(bundles[1].meta.l2_bytes, bundles[2].meta.l2_bytes);
    assert_ne!(bundles[3].meta.l2_bytes, b_apple.meta.l2_bytes);
    assert_ne!(bundles[3].meta.l2_bytes, bundles[4].meta.l2_bytes);

    // Counterfactual native ELF64 / Wasm32 machine-code knockouts across all 5 targets.
    let ballot_spec = lz_ballot_spec();
    let lce_spec = lz_lce_spec();
    let mut ballot_code = Vec::with_capacity(targets.len());
    let mut lce_code = Vec::with_capacity(targets.len());
    for (profile, bundle) in targets.iter().zip(&bundles) {
        let b_entry = spec_entry_fn_name(&ballot_spec, profile);
        let l_entry = spec_entry_fn_name(&lce_spec, profile);
        ballot_code.push(compile_native_bytes_for_profile(&bundle.rust_source, &b_entry, profile));
        lce_code.push(compile_native_bytes_for_profile(&bundle.rust_source, &l_entry, profile));
    }
    for i in 0..targets.len() {
        for j in (i + 1)..targets.len() {
            assert_ne!(
                ballot_code[i], ballot_code[j],
                "ballot machine bytes must differ between {} and {}",
                targets[i].name, targets[j].name
            );
            assert_ne!(
                lce_code[i], lce_code[j],
                "lce machine bytes must differ between {} and {}",
                targets[i].name, targets[j].name
            );
        }
    }
}

fn run_emitted_bundle_driver(profile: &CpuProfile) {
    let bundle = emit_lz_bundle_for_profile(profile).expect("emit bundle for live driver");
    let lce_fn = format!("prefix_lce_{}", bundle.meta.lce_lanes);
    let driver = format!(
        r#"
pub mod gen_bundle {{
{src}
}}

fn main() {{
    use gen_bundle::{{
        link_iso_tag_delta_u16, offset_to_log2_slot_extra, {lce_fn},
        BALLOT_LANES, EPOCH_MASK, LCE_LANES, TAG_MASK,
    }};

    assert_eq!(offset_to_log2_slot_extra(0), (0, 0));
    assert_eq!(offset_to_log2_slot_extra(1), (0, 0));
    assert_eq!(offset_to_log2_slot_extra(2), (1, 0));
    assert_eq!(offset_to_log2_slot_extra(3), (1, 1));
    assert_eq!(offset_to_log2_slot_extra(16_777_215), (23, 8_388_607));
    for off in 1u32..=4096u32 {{
        let (slot, extra) = offset_to_log2_slot_extra(off);
        let base = 1u32 << slot;
        assert!(extra < base, "extra out of range for {{off}}");
        assert_eq!(base + extra, off, "pow2 roundtrip failed for {{off}}");
    }}

    let epoch_base = 1000u32;
    let pos = 1234u32;
    let want_tag = 0xAB00_0000u32;
    let other_tag = 0xCD00_0000u32;
    let empty_slots = [other_tag | ((epoch_base + 1200) & EPOCH_MASK); BALLOT_LANES];
    assert_eq!(link_iso_tag_delta_u16(&empty_slots, want_tag, epoch_base, pos), 0);

    for hit_lane in 0..BALLOT_LANES {{
        let mut slots = [other_tag | ((epoch_base + 1200) & EPOCH_MASK); BALLOT_LANES];
        let prev_pos = pos - (hit_lane as u32 + 5);
        slots[hit_lane] = want_tag | ((epoch_base + prev_pos) & EPOCH_MASK);
        if hit_lane + 1 < BALLOT_LANES {{
            slots[hit_lane + 1] = want_tag | ((epoch_base + prev_pos - 10) & EPOCH_MASK);
        }}
        let got = link_iso_tag_delta_u16(&slots, want_tag, epoch_base, pos);
        assert_eq!(got, (hit_lane as u16) + 5, "lane {{hit_lane}} delta mismatch");
    }}

    // Boundary deltas: 65535 fits in u16; 65536 and stale epochs return 0.
    let mut slots_max = [other_tag; BALLOT_LANES];
    let hi_pos = 100_000u32;
    slots_max[0] = (want_tag & TAG_MASK) | ((epoch_base + hi_pos - 65535) & EPOCH_MASK);
    assert_eq!(link_iso_tag_delta_u16(&slots_max, want_tag, epoch_base, hi_pos), 65535);
    slots_max[0] = (want_tag & TAG_MASK) | ((epoch_base + hi_pos - 65536) & EPOCH_MASK);
    assert_eq!(link_iso_tag_delta_u16(&slots_max, want_tag, epoch_base, hi_pos), 0);
    slots_max[0] = (want_tag & TAG_MASK) | ((epoch_base - 1) & EPOCH_MASK);
    assert_eq!(link_iso_tag_delta_u16(&slots_max, want_tag, epoch_base, hi_pos), 0);

    for mismatch in 0..=LCE_LANES {{
        let mut a = [0u8; LCE_LANES];
        let mut b = [0u8; LCE_LANES];
        for k in 0..LCE_LANES {{
            let v = ((k * 13 + mismatch * 7 + 3) & 0xFF) as u8;
            a[k] = v;
            b[k] = if k == mismatch {{ v ^ 1 }} else {{ v }};
        }}
        let mut out = [0u32; 1];
        {lce_fn}(&a, &b, &mut out);
        assert_eq!(out[0] as usize, mismatch);
    }}
}}
"#,
        src = bundle.rust_source,
    );
    let rs_path = temp_path(&format!("drv_{}", profile.name), "rs");
    let bin_path = temp_path(&format!("drv_{}", profile.name), "bin");
    fs::write(&rs_path, &driver).expect("write driver source");
    let compile = Command::new("rustc")
        .args(["--edition", "2021", "-D", "warnings", "-D", "unused-parens"])
        .arg(&rs_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .expect("compile live driver");
    let _ = fs::remove_file(&rs_path);
    assert!(
        compile.status.success(),
        "driver rustc failed for {}:\n{}",
        profile.name,
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = Command::new(&bin_path).output().expect("execute live driver");
    let _ = fs::remove_file(&bin_path);
    assert!(
        run.status.success(),
        "driver execution failed for {}:\n{}",
        profile.name,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn law3_emitted_helpers_live_runtime_and_header_fail_closed() {
    let specs = load_all_13_specs();
    for name in ["zen1_naples", "zen2_rome", "zen5_turin"] {
        run_emitted_bundle_driver(by_name(&specs, name));
    }

    // Fail-closed header parser checks.
    assert!(parse_lz_bundle_header("").is_err());
    assert!(parse_lz_bundle_header("// wrong magic\n").is_err());
    let valid = emit_lz_bundle_for_profile(by_name(&specs, "zen2_rome")).expect("zen2 bundle");
    let tampered_lanes = valid
        .rust_source
        .replace("pub const BALLOT_LANES: usize = 8;", "pub const BALLOT_LANES: usize = 16;");
    assert!(
        parse_lz_bundle_header(&tampered_lanes).is_err(),
        "tampered BALLOT_LANES must fail closed"
    );
    let tampered_l2 = valid
        .rust_source
        .replace("pub const L2_BYTES: usize = 524288;", "pub const L2_BYTES: usize = 1048576;");
    assert!(
        parse_lz_bundle_header(&tampered_l2).is_err(),
        "tampered L2_BYTES must fail closed"
    );
    let non_ascii = format!("{}\n// \u{00E9}\n", valid.rust_source);
    assert!(
        parse_lz_bundle_header(&non_ascii).is_err(),
        "non-ASCII bundle must fail closed"
    );
}

#[test]
fn law4_cli_rejects_emit_spec_lz_bundle_and_supports_plain_and_emit_json() {
    let bin = env!("CARGO_BIN_EXE_zero-cc");

    // Anti-Goodhart Law 1: bespoke --emit-spec lz_bundle must fail closed with non-zero exit.
    let bad = Command::new(bin)
        .args(["--emit-spec", "lz_bundle", "--cpu", "all"])
        .output()
        .expect("run removed zero-cc --emit-spec lz_bundle");
    assert!(
        !bad.status.success(),
        "removed --emit-spec lz_bundle must exit non-zero, stdout={}",
        String::from_utf8_lossy(&bad.stdout)
    );

    let tmp_rs = temp_path("cli_plain_json", "rs");
    let src = "\
pub fn xor_lanes8(a: &[u64; 8], b: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = a[k] ^ b[k];
    }
}
";
    fs::write(&tmp_rs, src).expect("write temp kernel");

    // Plain `zero-cc <path>` exits 0 and emits catalysis + et_exec_cycles lines.
    let plain = Command::new(bin)
        .arg(&tmp_rs)
        .args(["--cpu", "zen2_rome"])
        .output()
        .expect("run plain zero-cc <path>");
    assert!(
        plain.status.success(),
        "plain zero-cc <path> failed: {}",
        String::from_utf8_lossy(&plain.stderr)
    );
    let plain_stdout = String::from_utf8_lossy(&plain.stdout);
    assert!(plain_stdout.contains("[ZERO-CC-CATALYZE-SUMMARY]"), "stdout={plain_stdout}");
    assert!(plain_stdout.contains("fn=xor_lanes8"), "stdout={plain_stdout}");
    assert!(plain_stdout.contains("et_exec_cycles="), "stdout={plain_stdout}");

    // `zero-cc <path> --emit-json` is an exact alias for `--format json`.
    let json_out = Command::new(bin)
        .arg(&tmp_rs)
        .args(["--cpu", "zen2_rome", "--emit-json"])
        .output()
        .expect("run zero-cc <path> --emit-json");
    let _ = fs::remove_file(&tmp_rs);
    assert!(
        json_out.status.success(),
        "zero-cc --emit-json failed: {}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let json_stdout = String::from_utf8_lossy(&json_out.stdout);
    let rep = parse_catalyze_json(&json_stdout).expect("parse --emit-json output");
    assert_eq!(rep.schema, CATALYZE_SCHEMA_V1);
    assert_eq!(rep.summary.compiled_count, 1);
    assert_eq!(rep.summary.blocker_count, 0);
    assert_eq!(rep.compiled[0].fn_name, "xor_lanes8");
    assert!(rep.compiled[0].et_exec_cycles > 0);

    // Unreadable/missing path must exit non-zero.
    let missing = Command::new(bin)
        .args(["/tmp/zero_cc_nonexistent_path_999999.rs", "--emit-json"])
        .output()
        .expect("run zero-cc on missing path");
    assert!(!missing.status.success(), "missing path must exit non-zero");
}
