#![forbid(unsafe_code)]

use std::fs;
use std::process::Command;

use zero_cc::{
    all_supported_cpu_specs, attach_live_calibration, calibrate_lz_host_live, calibrate_lz_profile,
    compute_drift_permille, detect_host_profile, drift_permille_u64, emit_calib_contract,
    evaluate_calibration_switch, find_cpu_profile, fnv1a64, parse_calib_contract,
    parse_catalyze_json, CpuProfile, ElemTy, SwitchState, CATALYZE_SCHEMA_V1,
    DEFAULT_MAX_DRIFT_PERMILLE, MAX_MANUAL_WAVES,
};

fn load_all_13_specs() -> Vec<CpuProfile> {
    let specs = all_supported_cpu_specs().expect("load all 13 supported cpu specs");
    assert_eq!(specs.len(), 13, "expected exactly 13 supported CPU profiles");
    specs
}

fn by_name<'a>(specs: &'a [CpuProfile], name: &str) -> &'a CpuProfile {
    find_cpu_profile(specs, name).unwrap_or_else(|| panic!("missing cpu profile '{name}'"))
}

#[test]
fn law1_all_13_cpus_deterministic_calibration_and_contract_roundtrip() {
    let specs = load_all_13_specs();
    let mut verified = 0usize;
    for profile in &specs {
        let rec1 = calibrate_lz_profile(profile)
            .unwrap_or_else(|e| panic!("calibrate_lz_profile({}) failed: {e:?}", profile.name));
        let rec2 = calibrate_lz_profile(profile)
            .unwrap_or_else(|e| panic!("second calibrate_lz_profile({}) failed: {e:?}", profile.name));
        assert_eq!(rec1, rec2, "calibration must be deterministic for {}", profile.name);

        assert_eq!(rec1.profile, profile.name);
        assert_eq!(rec1.simd, profile.simd);
        assert_eq!(rec1.ballot_lanes, profile.optimal_lanes(ElemTy::U32));
        assert_eq!(rec1.lce_lanes, profile.optimal_lanes(ElemTy::U8));
        assert_eq!(rec1.l1d_bytes, profile.l1d_kib * 1024);
        assert_eq!(rec1.l2_bytes, profile.l2_kib * 1024);
        assert!(rec1.ballot_live_lat > 0 && rec1.lce_live_lat > 0);
        assert!(rec1.est_l1_cyc_per_kb_q8 > 0);
        assert!(
            rec1.est_l1_cyc_per_kb_q8 < rec1.est_l2_cyc_per_kb_q8,
            "{}: est_l1 {} must be < est_l2 {}",
            profile.name,
            rec1.est_l1_cyc_per_kb_q8,
            rec1.est_l2_cyc_per_kb_q8
        );
        assert!(
            rec1.est_l2_cyc_per_kb_q8 < rec1.est_spill_cyc_per_kb_q8,
            "{}: est_l2 {} must be < est_spill {}",
            profile.name,
            rec1.est_l2_cyc_per_kb_q8,
            rec1.est_spill_cyc_per_kb_q8
        );
        assert!(rec1.zero_spills, "{} must be zero_spills", profile.name);
        assert_eq!(rec1.switch_state, SwitchState::Nominal);

        let text = emit_calib_contract(&rec1);
        assert!(text.is_ascii(), "contract for {} must be 7-bit ASCII", profile.name);
        let parsed = parse_calib_contract(&text)
            .unwrap_or_else(|e| panic!("parse_calib_contract({}) failed: {e:?}", profile.name));
        assert_eq!(parsed, rec1, "roundtrip mismatch for {}", profile.name);
        verified += 1;
    }
    assert_eq!(verified, 13, "all 13 CPU profiles must calibrate and roundtrip");
}

#[test]
fn law2_contract_fail_closed_tamper_rejection() {
    let specs = load_all_13_specs();
    let zen2 = by_name(&specs, "zen2_rome");
    let rec = calibrate_lz_profile(zen2).expect("calibrate zen2_rome");
    let good = emit_calib_contract(&rec);
    assert_eq!(parse_calib_contract(&good).expect("good contract"), rec);

    // 1. Mutate numeric field without updating checksum -> rejected.
    let bad_num = good.replace(
        &format!("est_l1_cyc_per_kb_q8={}", rec.est_l1_cyc_per_kb_q8),
        &format!("est_l1_cyc_per_kb_q8={}", rec.est_l1_cyc_per_kb_q8 + 1),
    );
    assert!(parse_calib_contract(&bad_num).is_err(), "tampered est_l1 must fail");

    // 2. Bad magic header -> rejected.
    let bad_magic = good.replacen("# zero-cc covenant_calib v1", "# zero-cc bogus v9", 1);
    assert!(parse_calib_contract(&bad_magic).is_err(), "bad magic must fail");

    // 3. Missing required field -> rejected.
    let missing_field: String = good
        .lines()
        .filter(|l| !l.starts_with("drift_permille="))
        .map(|l| format!("{l}\n"))
        .collect();
    assert!(parse_calib_contract(&missing_field).is_err(), "missing field must fail");

    // 4. Unknown field -> rejected.
    let unknown_field = good.replace("zero_spills=true\n", "zero_spills=true\nextra=1\n");
    assert!(parse_calib_contract(&unknown_field).is_err(), "unknown field must fail");

    // 5. Trailing field after checksum -> rejected.
    let trailing = format!("{good}manual_waves=0\n");
    assert!(parse_calib_contract(&trailing).is_err(), "trailing field must fail");

    // 6. Non-ASCII byte -> rejected.
    let non_ascii = format!("{good}# \u{00B5}\n");
    assert!(parse_calib_contract(&non_ascii).is_err(), "non-ASCII must fail");

    // 7. Re-signed Fuse A contradiction (manual_waves=3 with switch_state=nominal) -> rejected.
    let forged_body = good
        .lines()
        .filter(|l| !l.starts_with("checksum="))
        .map(|l| if l == "manual_waves=0" { "manual_waves=3" } else { l })
        .map(|l| format!("{l}\n"))
        .collect::<String>();
    let forged_ck = fnv1a64(forged_body.as_bytes());
    let forged = format!("{forged_body}checksum={forged_ck:#018x}\n");
    assert!(
        parse_calib_contract(&forged).is_err(),
        "re-signed Fuse A violation must still fail closed"
    );
}

#[test]
fn law3_counterfactual_cpu_tier_and_dead_mans_switch_knockouts() {
    let specs = load_all_13_specs();
    let tier_names = [
        "zen5_turin",
        "zen2_rome",
        "arm_neoverse_v2",
        "zen1_naples",
        "wasm32_simd128",
    ];
    let recs: Vec<_> = tier_names
        .iter()
        .map(|name| calibrate_lz_profile(by_name(&specs, name)).expect("calibrate tier"))
        .collect();

    // Pairwise counterfactual assert_ne! knockouts across all 5 CPU tiers.
    for i in 0..recs.len() {
        for j in (i + 1)..recs.len() {
            assert_ne!(
                recs[i].est_l1_cyc_per_kb_q8, recs[j].est_l1_cyc_per_kb_q8,
                "est_l1 must differ between {} and {}",
                recs[i].profile, recs[j].profile
            );
            assert_ne!(
                recs[i].est_spill_cyc_per_kb_q8, recs[j].est_spill_cyc_per_kb_q8,
                "est_spill must differ between {} and {}",
                recs[i].profile, recs[j].profile
            );
        }
    }

    // Strict physical ordering: 512b Zen5 < 256b Zen2 < 128b NEON < split-128b Zen1 < Wasm128.
    assert!(recs[0].est_l1_cyc_per_kb_q8 < recs[1].est_l1_cyc_per_kb_q8);
    assert!(recs[1].est_l1_cyc_per_kb_q8 < recs[2].est_l1_cyc_per_kb_q8);
    assert!(recs[2].est_l1_cyc_per_kb_q8 < recs[3].est_l1_cyc_per_kb_q8);
    assert!(recs[3].est_l1_cyc_per_kb_q8 < recs[4].est_l1_cyc_per_kb_q8);

    // Lane geometry knockouts across x86_64 tiers.
    assert_ne!(recs[3].ballot_lanes, recs[1].ballot_lanes);
    assert_ne!(recs[1].ballot_lanes, recs[0].ballot_lanes);
    assert_eq!((recs[3].ballot_lanes, recs[1].ballot_lanes, recs[0].ballot_lanes), (4, 8, 16));
    assert_eq!((recs[3].lce_lanes, recs[1].lce_lanes, recs[0].lce_lanes), (16, 32, 64));

    // Dead-Man's Switch counterfactual knockouts across Nominal, Fuse A, and Fuse B.
    let s_nom = evaluate_calibration_switch(1000, 1000, DEFAULT_MAX_DRIFT_PERMILLE, 0);
    let s_nom_edge = evaluate_calibration_switch(1150, 1000, DEFAULT_MAX_DRIFT_PERMILLE, MAX_MANUAL_WAVES);
    let s_fuse_a = evaluate_calibration_switch(1000, 1000, DEFAULT_MAX_DRIFT_PERMILLE, MAX_MANUAL_WAVES + 1);
    let s_fuse_a_prio = evaluate_calibration_switch(5000, 1000, DEFAULT_MAX_DRIFT_PERMILLE, MAX_MANUAL_WAVES + 1);
    let s_fuse_b_hi = evaluate_calibration_switch(1151, 1000, DEFAULT_MAX_DRIFT_PERMILLE, MAX_MANUAL_WAVES);
    let s_fuse_b_lo = evaluate_calibration_switch(849, 1000, DEFAULT_MAX_DRIFT_PERMILLE, 1);
    let s_fuse_b_zero = evaluate_calibration_switch(100, 0, DEFAULT_MAX_DRIFT_PERMILLE, 0);

    assert_eq!(s_nom, SwitchState::Nominal);
    assert_eq!(s_nom_edge, SwitchState::Nominal);
    assert_eq!(s_fuse_a, SwitchState::RevokeCodecAuthority);
    assert_eq!(s_fuse_a_prio, SwitchState::RevokeCodecAuthority);
    assert_eq!(s_fuse_b_hi, SwitchState::RevokeModelAuthority);
    assert_eq!(s_fuse_b_lo, SwitchState::RevokeModelAuthority);
    assert_eq!(s_fuse_b_zero, SwitchState::RevokeModelAuthority);

    assert_ne!(s_nom, s_fuse_a);
    assert_ne!(s_nom, s_fuse_b_hi);
    assert_ne!(s_fuse_a, s_fuse_b_hi);

    // @domain-proven helper parity with total wrapper.
    for &(est, live, want) in &[
        (1000u64, 1000u64, 0u64),
        (1150, 1000, 150),
        (1151, 1000, 151),
        (850, 1000, 150),
        (849, 1000, 151),
        (2500, 1000, 1500),
    ] {
        assert_eq!(compute_drift_permille(est, live), want);
        assert_eq!(drift_permille_u64(est, live), want);
    }
}

#[test]
fn law4_live_et_exec_silicon_probe_on_x86_64_host() {
    let specs = load_all_13_specs();
    // Non-x86_64 targets must fail closed on x86_64 live execution.
    assert!(calibrate_lz_host_live(by_name(&specs, "arm_neoverse_v2")).is_err());
    assert!(calibrate_lz_host_live(by_name(&specs, "wasm32_simd128")).is_err());

    if !cfg!(all(unix, target_arch = "x86_64")) {
        return;
    }
    let host = detect_host_profile(&specs);
    let mut rec = calibrate_lz_profile(&host).expect("analytical calibration for host");
    let live = calibrate_lz_host_live(&host)
        .unwrap_or_else(|e| panic!("calibrate_lz_host_live({}) failed: {e:?}", host.name));

    assert_eq!(live.profile, host.name);
    assert!(live.zero_spills, "all 4 live ET_EXEC probes must be zero_spills");
    for probe in [
        &live.ballot_l1,
        &live.ballot_l2_spill,
        &live.lce_l1,
        &live.lce_l2_spill,
    ] {
        assert!(probe.elapsed_ns > 0, "{} live_ns must be > 0", probe.kernel_name);
        assert!(probe.total_blocks > 0, "{} total_blocks must be > 0", probe.kernel_name);
        assert!(probe.mb_per_sec > 0, "{} mb_per_sec must be > 0", probe.kernel_name);
        assert!(probe.zero_spills, "{} must be zero_spills", probe.kernel_name);
    }
    assert_eq!(live.ballot_l1.tile_bytes, host.l1d_kib * 512);
    assert_eq!(live.ballot_l2_spill.tile_bytes, host.l2_kib * 2048);
    assert_ne!(live.ballot_l1.tile_bytes, live.ballot_l2_spill.tile_bytes);
    assert_ne!(live.lce_l1.tile_bytes, live.lce_l2_spill.tile_bytes);
    assert!(live.live_l1_ns_per_kb_q8 > 0);
    assert!(live.live_spill_ns_per_kb_q8 > 0);

    attach_live_calibration(&mut rec, &live, DEFAULT_MAX_DRIFT_PERMILLE, 0);
    assert!(rec.zero_spills);
    assert_eq!(rec.live_l1_ns_per_kb_q8, live.live_l1_ns_per_kb_q8);
    assert_eq!(rec.live_spill_ns_per_kb_q8, live.live_spill_ns_per_kb_q8);

    // Live-augmented contract must roundtrip cleanly.
    let contract = emit_calib_contract(&rec);
    assert_eq!(parse_calib_contract(&contract).expect("roundtrip live contract"), rec);
}

#[test]
fn law5_cli_rejects_calibrate_lz_and_supports_plain_and_json_catalyze() {
    let bin = env!("CARGO_BIN_EXE_zero-cc");

    // Anti-Goodhart Law 1: bespoke --calibrate-lz flag must fail closed with non-zero exit.
    let bad = Command::new(bin)
        .args(["--calibrate-lz", "--cpu", "all"])
        .output()
        .expect("invoke removed zero-cc --calibrate-lz");
    assert!(
        !bad.status.success(),
        "removed --calibrate-lz must exit non-zero, stdout={}",
        String::from_utf8_lossy(&bad.stdout)
    );

    let tmp_rs = std::env::temp_dir().join(format!("zcc_calib_law5_{}.rs", std::process::id()));
    let src = "\
pub fn add_lanes8(a: &[i64; 8], b: &[i64; 8], out: &mut [i64; 8]) {
    for k in 0..8usize {
        out[k] = a[k] + b[k];
    }
}
";
    fs::write(&tmp_rs, src).expect("write temp kernel");

    // Plain `zero-cc <path>` routes to structured catalysis + et_exec_cycles telemetry.
    let text_out = Command::new(bin)
        .args(["--cpu", "zen2_rome"])
        .arg(&tmp_rs)
        .output()
        .expect("invoke plain zero-cc <path>");
    assert!(
        text_out.status.success(),
        "plain zero-cc <path> failed:\n{}",
        String::from_utf8_lossy(&text_out.stderr)
    );
    let text_stdout = String::from_utf8_lossy(&text_out.stdout);
    assert!(text_stdout.contains("[ZERO-CC-CATALYZE-SUMMARY]"), "stdout={text_stdout}");
    assert!(text_stdout.contains("lowering_mass_permille=1000"), "stdout={text_stdout}");
    assert!(text_stdout.contains("et_exec_cycles="), "stdout={text_stdout}");

    // `zero-cc <path> --format json` emits pure tri_oracle_catalyze_v1 JSON on stdout.
    let json_out = Command::new(bin)
        .arg(&tmp_rs)
        .args(["--cpu", "zen2_rome", "--format", "json"])
        .output()
        .expect("invoke zero-cc <path> --format json");
    let _ = fs::remove_file(&tmp_rs);
    assert!(
        json_out.status.success(),
        "zero-cc --format json failed:\n{}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let json_stdout = String::from_utf8_lossy(&json_out.stdout);
    assert!(json_stdout.trim_start().starts_with('{'), "stdout={json_stdout}");
    let rep = parse_catalyze_json(&json_stdout).expect("parse tri_oracle_catalyze_v1");
    assert_eq!(rep.schema, CATALYZE_SCHEMA_V1);
    assert_eq!(rep.cpu, "zen2_rome");
    assert_eq!(rep.summary.compiled_count, 1);
    assert_eq!(rep.summary.blocker_count, 0);
    assert_eq!(rep.summary.lowering_mass_permille, 1000);
    assert_eq!(rep.compiled[0].fn_name, "add_lanes8");
    assert!(rep.compiled[0].et_exec_cycles > 0);
    assert_eq!(rep.compiled[0].spill_count, 0);
}
