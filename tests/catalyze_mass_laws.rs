use std::path::Path;
use zero_cc::catalyze::{
    build_crate_report, catalyze_rust_source, compute_core_mass, compute_lowering_mass,
    format_catalyze_json, is_host_shell_fn_source, op_cycle_mass, parse_catalyze_json,
    BlockerErrorKind,
};
use zero_cc::cpu_spec::resolve_cpu_profile;

fn rome() -> zero_cc::cpu_spec::CpuProfile {
    resolve_cpu_profile(Some("zen2_rome"), None).expect("zen2_rome profile")
}

#[test]
fn law_1_strathern_split_invariance_and_wrapper_anti_goodhart() {
    let cpu = rome();

    // Part A: 40 compiled 2-line scalar wrappers + 1 uncompiled depth-2 hot loop must score
    // < 200 permille (never > 900).
    let mut wrappers_only = String::new();
    for i in 0..40usize {
        wrappers_only.push_str(&format!(
            "pub fn wrap_{i}(a: i32, b: i32) -> i32 {{\n    a + b\n}}\n"
        ));
    }
    let depth2_dark = r#"
pub fn hot_depth2_dark(a: &[i32], b: &[i32], out: &mut [i32]) {
    for i in 0..a.len() {
        for j in 0..b.len() {
            out[i] = out[i].wrapping_add(a[i] ^ b[j]);
        }
    }
}
"#;
    let gamed_src = format!("{wrappers_only}{depth2_dark}");
    let gamed_rep = catalyze_rust_source("gamed.rs", &gamed_src, &cpu).expect("catalyze gamed");
    let gamed_low = compute_lowering_mass(&gamed_src, &gamed_rep);
    let gamed_core = compute_core_mass("gamed.rs", &gamed_src, &gamed_rep);

    assert!(
        gamed_low.lowering_mass_permille < 200,
        "40 scalar wrappers + 1 depth-2 dark loop must score < 200 permille, got {}",
        gamed_low.lowering_mass_permille
    );
    assert!(
        gamed_core.core_lowering_mass_permille < 200,
        "core op-density mass must score < 200 permille on 40 wrappers + 1 depth-2 loop, got {}",
        gamed_core.core_lowering_mass_permille
    );

    // Counterfactual knockout: removing the dark depth-2 loop lifts coverage to 1000.
    let clean_rep =
        catalyze_rust_source("clean_wrappers.rs", &wrappers_only, &cpu).expect("clean wrappers");
    let clean_core = compute_core_mass("clean_wrappers.rs", &wrappers_only, &clean_rep);
    assert_eq!(clean_core.core_lowering_mass_permille, 1000);
    assert_ne!(
        gamed_core.core_lowering_mass_permille, clean_core.core_lowering_mass_permille,
        "dark depth-2 loop must sharply drop core mass relative to wrappers-only counterfactual"
    );

    // Part B: Strathern Split-Invariance (splitting 1 compiled kernel into 2 halves preserves
    // op_cycle_mass, covered_op_mass, total_core_op_mass, and core_lowering_mass_permille with
    // exact delta == 0, while naive kernel count changes!).
    let whole_src = r#"
pub fn combined_leaf(a: &[i32; 8], b: &[i32; 8], o1: &mut [i32; 8], o2: &mut [i32; 8]) {
    for k in 0..8usize {
        o1[k] = a[k] + b[k];
        o2[k] = a[k] ^ b[k];
    }
}

pub fn dark_scan(a: &[u8], b: &[u8]) -> usize {
    let mut i = 0usize;
    while i < a.len() && i < b.len() && a[i] == b[i] {
        i += 1;
    }
    i
}
"#;
    let split_src = r#"
pub fn half_add(a: &[i32; 8], b: &[i32; 8], o1: &mut [i32; 8]) {
    for k in 0..8usize {
        o1[k] = a[k] + b[k];
    }
}

pub fn half_xor(a: &[i32; 8], b: &[i32; 8], o2: &mut [i32; 8]) {
    for k in 0..8usize {
        o2[k] = a[k] ^ b[k];
    }
}

pub fn dark_scan(a: &[u8], b: &[u8]) -> usize {
    let mut i = 0usize;
    while i < a.len() && i < b.len() && a[i] == b[i] {
        i += 1;
    }
    i
}
"#;
    let whole_rep = catalyze_rust_source("whole.rs", whole_src, &cpu).expect("whole");
    let split_rep = catalyze_rust_source("split.rs", split_src, &cpu).expect("split");
    let whole_core = compute_core_mass("whole.rs", whole_src, &whole_rep);
    let split_core = compute_core_mass("split.rs", split_src, &split_rep);

    assert_eq!(whole_rep.kernels.len(), 1);
    assert_eq!(split_rep.kernels.len(), 2);
    assert_ne!(
        whole_rep.kernels.len(),
        split_rep.kernels.len(),
        "naive function count inflates on splitting"
    );
    assert_eq!(op_cycle_mass(whole_src), op_cycle_mass(split_src));
    assert_eq!(whole_core.covered_op_mass, split_core.covered_op_mass);
    assert_eq!(whole_core.total_core_op_mass, split_core.total_core_op_mass);
    assert_eq!(
        whole_core.core_lowering_mass_permille, split_core.core_lowering_mass_permille,
        "Strathern split-invariance violated: delta != 0"
    );
}

#[test]
fn law_2_sub_loop_extraction_zero_spill_aliasing_guard_and_knockout() {
    let cpu = rome();

    let extractable_src = r#"
pub fn outer_vec_inplace(a: &[i32; 8], out: &mut [i32; 8]) {
    let mut scratch = Vec::with_capacity(8);
    scratch.push(a[0]);
    for k in 0..8usize {
        out[k] = out[k] + a[k];
    }
    let _ = scratch.len();
}

pub fn outer_vec_return(a: &[i32; 8], b: &[i32; 8]) -> Vec<i32> {
    let mut out = vec![0i32; 8];
    for k in 0..8usize {
        out[k] = a[k] ^ b[k];
    }
    out
}
"#;
    let rep = catalyze_rust_source("extract.rs", extractable_src, &cpu).expect("extract");
    let low = compute_lowering_mass(extractable_src, &rep);
    let core = compute_core_mass("extract.rs", extractable_src, &rep);

    let inplace_row = rep
        .kernels
        .iter()
        .find(|k| k.fn_name.starts_with("outer_vec_inplace__loop_L"))
        .expect("must extract outer_vec_inplace__loop_L* with single &mut [i32; 8] param");
    let ret_row = rep
        .kernels
        .iter()
        .find(|k| k.fn_name.starts_with("outer_vec_return__loop_L"))
        .expect("must extract outer_vec_return__loop_L*");

    for row in [inplace_row, ret_row] {
        assert_eq!(row.spill_count, 0, "extracted sub-loop {} must have 0 spills", row.fn_name);
        assert!(row.bit_exact, "extracted sub-loop {} must be bit-exact", row.fn_name);
    }
    assert_eq!(core.extracted_sub_loops, 2);
    assert_eq!(low.lowering_mass_permille, 1000);
    assert!(
        core.core_lowering_mass_permille >= 900,
        "extracted sub-loops must lift core mass >= 900, got {}",
        core.core_lowering_mass_permille
    );

    // Counterfactual knockout: unextractable loop with heap Vec::push inside the loop body.
    let broken_src = r#"
pub fn outer_vec_broken(a: &[i32; 8], b: &[i32; 8]) -> Vec<i32> {
    let mut out = Vec::with_capacity(8);
    for k in 0..8usize {
        out.push(a[k] ^ b[k]);
    }
    out
}
"#;
    let bad_rep = catalyze_rust_source("broken.rs", broken_src, &cpu).expect("broken");
    let bad_low = compute_lowering_mass(broken_src, &bad_rep);
    let bad_core = compute_core_mass("broken.rs", broken_src, &bad_rep);

    assert!(bad_rep.kernels.is_empty(), "heap-pushing inner loop must NOT extract");
    assert_eq!(bad_core.extracted_sub_loops, 0);
    assert_eq!(bad_low.lowering_mass_permille, 0);
    assert_eq!(bad_core.core_lowering_mass_permille, 0);
    assert_ne!(low.lowering_mass_permille, bad_low.lowering_mass_permille);
    assert_ne!(core.core_lowering_mass_permille, bad_core.core_lowering_mass_permille);
}

#[test]
fn law_3_klein_cut_and_matzinger_polarity2_safety_brake() {
    let cpu = rome();

    let host_plus_core_src = r#"
pub fn pure_leaf_xor(a: &[i32; 8], b: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        out[k] = a[k] ^ b[k];
    }
}

pub fn dump_cli_report(path: &std::path::Path, label: &str) -> std::io::Result<()> {
    let text = format!("report: {label}");
    println!("{text}");
    std::fs::write(path, text)
}
"#;
    assert!(is_host_shell_fn_source("src/io_util.rs", "dump_cli_report", host_plus_core_src));
    assert!(!is_host_shell_fn_source("src/io_util.rs", "pure_leaf_xor", host_plus_core_src));

    let clean_rep =
        catalyze_rust_source("src/io_util.rs", host_plus_core_src, &cpu).expect("host+core");
    let clean_core = compute_core_mass("src/io_util.rs", host_plus_core_src, &clean_rep);
    assert_eq!(clean_rep.blockers.len(), 0, "HostShell must route to skipped, not blockers");
    assert_eq!(clean_core.host_shell_fns, 1);
    assert_eq!(clean_core.core_fns, 1);
    assert_eq!(clean_core.core_lowering_mass_permille, 1000);

    // Matzinger Polarity-2 Safety Brake: a &[u8] function using Vec::push + format! in its body
    // is NEVER exempted as HostShell, even if placed under bin/!
    let entangled_src = format!(
        "{host_plus_core_src}\n{}",
        r#"
pub fn entangled_codec_push(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len());
    for i in 0..src.len() {
        out.push(src[i] ^ 0x5Au8);
    }
    let _msg = format!("len={}", out.len());
    out
}
"#
    );
    assert!(
        !is_host_shell_fn_source("src/codec.rs", "entangled_codec_push", &entangled_src),
        "Matzinger Safety Brake: &[u8] function with Vec::push/format! must NEVER be HostShell"
    );
    assert!(
        !is_host_shell_fn_source("bin/cli.rs", "entangled_codec_push", &entangled_src),
        "Matzinger Safety Brake must hold even under bin/"
    );

    let ent_rep = catalyze_rust_source("src/codec.rs", &entangled_src, &cpu).expect("entangled");
    let ent_core = compute_core_mass("src/codec.rs", &entangled_src, &ent_rep);
    assert_eq!(ent_core.host_shell_fns, 1);
    assert_eq!(ent_core.core_fns, 2);
    assert!(
        ent_core.blocked_op_mass + ent_core.skipped_op_mass > 0,
        "entangled &[u8] loop must remain in dark Core mass"
    );
    assert!(ent_core.core_lowering_mass_permille < 1000);
    assert_ne!(
        ent_core.core_lowering_mass_permille, clean_core.core_lowering_mass_permille,
        "counterfactual knockout: Safety Brake must prevent hiding &[u8] Vec::push loop as HostShell"
    );
}

#[test]
fn law_4_delegated_call_accounting_anti_goodhart() {
    let cpu = rome();

    let thin_delegator_src = r#"
pub fn leaf_add8(a: &[i32; 8], b: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        out[k] = a[k] + b[k];
    }
}

pub fn dispatch_batches(a: &[[i32; 8]], b: &[[i32; 8]], out: &mut [[i32; 8]]) {
    for i in 0..a.len() {
        leaf_add8(&a[i], &b[i], &mut out[i]);
    }
}
"#;
    let thin_rep =
        catalyze_rust_source("dispatch.rs", thin_delegator_src, &cpu).expect("thin dispatch");
    let thin_core = compute_core_mass("dispatch.rs", thin_delegator_src, &thin_rep);
    assert_eq!(thin_core.delegated_fns, 1);
    assert_eq!(thin_core.core_lowering_mass_permille, 1000);

    // Counterfactual anti-Goodhart knockout: a heavy uncompiled nested loop that calls a compiled
    // kernel as cover must NOT be credited as a thin delegator!
    let heavy_fake_src = r#"
pub fn leaf_add8(a: &[i32; 8], b: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        out[k] = a[k] + b[k];
    }
}

pub fn heavy_fake_delegator(a: &[i32; 8], b: &[i32; 8], out: &mut [i32; 8], buf: &mut [i32]) {
    leaf_add8(a, b, out);
    for i in 0..buf.len() {
        for j in 0..buf.len() {
            buf[i] = buf[i].wrapping_add(buf[j] ^ (i as i32));
        }
    }
}
"#;
    let heavy_rep =
        catalyze_rust_source("heavy_fake.rs", heavy_fake_src, &cpu).expect("heavy fake");
    let heavy_core = compute_core_mass("heavy_fake.rs", heavy_fake_src, &heavy_rep);
    assert_eq!(heavy_core.delegated_fns, 0, "heavy loop must never be credited as thin delegator");
    assert!(heavy_core.skipped_op_mass + heavy_core.blocked_op_mass > 0);
    assert_ne!(
        thin_core.core_lowering_mass_permille, heavy_core.core_lowering_mass_permille,
        "anti-Goodhart knockout: heavy dark loop with dummy call must not score 1000"
    );
}

#[test]
fn law_5_callee_credit_zero_loop_knockout_and_json_tamper() {
    let cpu = rome();

    // Part A: a 0-loop scalar helper called inside a depth-2 loop grants 0 delegated_fns credit,
    // whereas a compiled zero-spill 8-lane loop kernel lifts covered_op_mass.
    let scalar_helper_src = r#"
pub fn scalar_mix(a: i32, b: i32) -> i32 {
    (a ^ b).wrapping_add(a & b)
}

pub fn host_depth2_scalar(a: &[i32], b: &[i32], out: &mut [i32]) {
    for i in 0..a.len() {
        for j in 0..b.len() {
            out[i] = out[i].wrapping_add(scalar_mix(a[i], b[j]));
        }
    }
}
"#;
    let loop_kernel_src = r#"
pub fn vec_mix8(a: &[i32; 8], b: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        out[k] = (a[k] ^ b[k]).wrapping_add(a[k] & b[k]);
    }
}

pub fn host_depth2_vec(a: &[[i32; 8]], b: &[[i32; 8]], out: &mut [[i32; 8]]) {
    for i in 0..a.len() {
        for j in 0..b.len() {
            vec_mix8(&a[i], &b[j], &mut out[i]);
        }
    }
}
"#;
    let sc_rep = catalyze_rust_source("scalar_helper.rs", scalar_helper_src, &cpu)
        .expect("catalyze scalar_helper");
    let lp_rep = catalyze_rust_source("loop_kernel.rs", loop_kernel_src, &cpu)
        .expect("catalyze loop_kernel");
    let sc_core = compute_core_mass("scalar_helper.rs", scalar_helper_src, &sc_rep);
    let lp_core = compute_core_mass("loop_kernel.rs", loop_kernel_src, &lp_rep);

    assert_eq!(sc_core.delegated_fns, 0, "0-loop scalar helper must grant 0 delegated_fns credit");
    let vec_row = lp_rep
        .kernels
        .iter()
        .find(|k| k.fn_name == "vec_mix8")
        .expect("vec_mix8 must compile as 8-lane kernel");
    assert_eq!(vec_row.spill_count, 0, "vec_mix8 must have 0 spills");
    assert!(vec_row.bit_exact, "vec_mix8 must be bit-exact");
    assert!(
        lp_core.covered_op_mass > sc_core.covered_op_mass,
        "compiled 8-lane loop kernel must lift covered_op_mass ({} vs {})",
        lp_core.covered_op_mass,
        sc_core.covered_op_mass
    );
    assert_ne!(lp_core.covered_op_mass, sc_core.covered_op_mass);
    assert_ne!(lp_core.core_lowering_mass_permille, sc_core.core_lowering_mass_permille);

    // Part B: adding an uncompiled dynamic-index Core sibling loop lowers core mass.
    let with_dark_sibling_src = format!(
        "{loop_kernel_src}\n{}",
        r#"
pub fn dynamic_dark_sibling(xs: &[i32], idx: &[usize], out: &mut [i32]) {
    for i in 0..idx.len() {
        let p = idx[i] % xs.len();
        out[i] = xs[p].wrapping_mul(3) ^ (i as i32);
    }
}
"#
    );
    let dark_rep = catalyze_rust_source("with_dark_sibling.rs", &with_dark_sibling_src, &cpu)
        .expect("catalyze with_dark_sibling");
    let dark_core = compute_core_mass("with_dark_sibling.rs", &with_dark_sibling_src, &dark_rep);
    assert!(
        dark_core.core_lowering_mass_permille < lp_core.core_lowering_mass_permille,
        "dynamic-index Core sibling loop must lower core_lowering_mass_permille ({} vs {})",
        dark_core.core_lowering_mass_permille,
        lp_core.core_lowering_mass_permille
    );
    assert_ne!(dark_core.core_lowering_mass_permille, lp_core.core_lowering_mass_permille);

    // Part C: JSON roundtrip succeeds and tampering core_lowering_mass_permille fails closed.
    let crate_rep = build_crate_report(Path::new("law5_fixture"), &cpu.name, &[dark_rep], 1.25);
    let canon = format_catalyze_json(&crate_rep);
    let parsed = parse_catalyze_json(&canon).expect("canonical law5 JSON must parse");
    assert_eq!(
        parsed.summary.core_lowering_mass_permille,
        crate_rep.summary.core_lowering_mass_permille
    );

    let real_field = format!(
        "\"core_lowering_mass_permille\": {}",
        crate_rep.summary.core_lowering_mass_permille
    );
    let fake_val = if crate_rep.summary.core_lowering_mass_permille == 999 { 998 } else { 999 };
    let fake_field = format!("\"core_lowering_mass_permille\": {fake_val}");
    let tampered = canon.replacen(&real_field, &fake_field, 1);
    assert_ne!(tampered, canon, "tamper must modify core_lowering_mass_permille field");
    assert!(
        parse_catalyze_json(&tampered).is_err(),
        "parse_catalyze_json must reject tampered core_lowering_mass_permille"
    );
}

#[test]
fn law_6_transitive_fixed_point_credit_and_cycle_guard_knockout() {
    let cpu = rome();

    // Part A: multi-hop chain outer -> row_helper (depth-1 loop >= 85% covered)
    // -> thin_wrapper (loopless) -> leaf_core (zero-spill 8-lane kernel).
    let with_kernel_src = r#"
pub fn leaf_core(a: &[u32; 8], b: &[u32; 8], out: &mut [u32; 8]) {
    for k in 0..8usize {
        out[k] = a[k].wrapping_add(b[k]);
    }
}

pub fn thin_wrapper(dst: &mut [u32; 16], src: &[u32; 16]) {
    let a0 = [dst[0], dst[1], dst[2], dst[3], dst[4], dst[5], dst[6], dst[7]];
    let b0 = [src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7]];
    let a1 = [dst[8], dst[9], dst[10], dst[11], dst[12], dst[13], dst[14], dst[15]];
    let b1 = [src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15]];
    let (mut o0, mut o1) = ([0u32; 8], [0u32; 8]);
    leaf_core(&a0, &b0, &mut o0);
    leaf_core(&a1, &b1, &mut o1);
    dst[..8].copy_from_slice(&o0);
    dst[8..].copy_from_slice(&o1);
}

pub fn row_helper(rows: &mut [[u32; 16]], add: &[[u32; 16]]) {
    let mut i = 0usize;
    while i < rows.len() && i < add.len() {
        thin_wrapper(&mut rows[i], &add[i]);
        i += 1;
    }
}

pub fn outer_pipeline(frames: &mut [Vec<[u32; 16]>], add: &[[u32; 16]]) {
    for f in 0..frames.len() {
        row_helper(&mut frames[f], add);
    }
}
"#;
    let without_kernel_src = r#"
pub fn leaf_core(a: &[u32], b: &[u32], out: &mut [u32]) {
    let mut k = 0usize;
    while k < a.len() && k < b.len() && k < out.len() {
        out[k] = a[k].wrapping_add(b[k]);
        k += 1;
    }
}

pub fn thin_wrapper(dst: &mut [u32; 16], src: &[u32; 16]) {
    let a0 = [dst[0], dst[1], dst[2], dst[3], dst[4], dst[5], dst[6], dst[7]];
    let b0 = [src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7]];
    let a1 = [dst[8], dst[9], dst[10], dst[11], dst[12], dst[13], dst[14], dst[15]];
    let b1 = [src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15]];
    let (mut o0, mut o1) = ([0u32; 8], [0u32; 8]);
    leaf_core(&a0, &b0, &mut o0);
    leaf_core(&a1, &b1, &mut o1);
    dst[..8].copy_from_slice(&o0);
    dst[8..].copy_from_slice(&o1);
}

pub fn row_helper(rows: &mut [[u32; 16]], add: &[[u32; 16]]) {
    let mut i = 0usize;
    while i < rows.len() && i < add.len() {
        thin_wrapper(&mut rows[i], &add[i]);
        i += 1;
    }
}

pub fn outer_pipeline(frames: &mut [Vec<[u32; 16]>], add: &[[u32; 16]]) {
    for f in 0..frames.len() {
        row_helper(&mut frames[f], add);
    }
}
"#;
    let with_rep = catalyze_rust_source("trans_ok.rs", with_kernel_src, &cpu).expect("trans_ok");
    let without_rep =
        catalyze_rust_source("trans_ko.rs", without_kernel_src, &cpu).expect("trans_ko");
    let with_core = compute_core_mass("trans_ok.rs", with_kernel_src, &with_rep);
    let without_core = compute_core_mass("trans_ko.rs", without_kernel_src, &without_rep);

    assert!(with_core.delegated_fns >= 1, "loopless thin_wrapper must count as delegated_fns");
    assert!(
        with_core.core_lowering_mass_permille >= 900,
        "3-hop chain outer -> row_helper -> thin_wrapper -> leaf_core must score >= 900, got {}",
        with_core.core_lowering_mass_permille
    );
    assert_eq!(without_core.core_lowering_mass_permille, 0);
    assert_eq!(without_core.delegated_fns, 0);
    assert!(
        with_core.core_lowering_mass_permille > without_core.core_lowering_mass_permille,
        "transitive credit must strictly exceed knockout baseline"
    );
    assert_ne!(
        with_core.core_lowering_mass_permille, without_core.core_lowering_mass_permille,
        "counterfactual knockout: removing leaf_core must drop transitive credit"
    );

    // Part B: Pure mutual-recursion cycle with no compiled leaf gets 0 credit and terminates.
    let cycle_src = r#"
pub fn cyc_a(xs: &mut [u32], n: usize) {
    if n > 0 { cyc_b(xs, n - 1); }
}

pub fn cyc_b(xs: &mut [u32], n: usize) {
    if n > 0 { cyc_a(xs, n - 1); }
}

pub fn call_cycle(xs: &mut [u32]) {
    for i in 0..xs.len() {
        cyc_a(xs, i);
    }
}
"#;
    let cyc_rep = catalyze_rust_source("cycle.rs", cycle_src, &cpu).expect("cycle");
    let cyc_core = compute_core_mass("cycle.rs", cycle_src, &cyc_rep);
    assert_eq!(cyc_core.core_lowering_mass_permille, 0);
    assert_eq!(cyc_core.delegated_fns, 0);
}

#[test]
fn law_7_prescriptive_register_spill_lane_narrowing_diagnostic() {
    let cpu = rome();

    let spill_src = r#"
/// @domain inp: 0..=1000
pub fn spill_8_lanes(inp: &[i64; 8], out: &mut [i64; 8]) {
    let m0 = inp[0] * 3 + inp[3]; let m1 = inp[1] * 4 + inp[4]; let m2 = inp[2] * 5 + inp[5];
    let m3 = inp[3] * 6 + inp[6]; let m4 = inp[4] * 7 + inp[7]; let m5 = inp[5] * 8 + inp[0];
    let m6 = inp[6] * 9 + inp[1]; let m7 = inp[7] * 10 + inp[2]; let m8 = inp[0] * 11 + inp[3];
    let m9 = inp[1] * 12 + inp[4]; let m10 = inp[2] * 13 + inp[5]; let m11 = inp[3] * 14 + inp[6];
    let all = m0 + m1 + m2 + m3 + m4 + m5 + m6 + m7 + m8 + m9 + m10 + m11;
    out[0] = all - m0; out[1] = all - m1; out[2] = all - m2; out[3] = all - m3;
    out[4] = all - m4; out[5] = all - m5; out[6] = all - m6; out[7] = all - m7;
}
"#;
    let rep = catalyze_rust_source("spill.rs", spill_src, &cpu).expect("catalyze spill");
    let blk = rep
        .blockers
        .iter()
        .find(|b| b.fn_name == "spill_8_lanes")
        .expect("spill_8_lanes must emit RegisterSpill blocker");
    assert_eq!(blk.error_kind, BlockerErrorKind::RegisterSpill);
    assert!(
        blk.reason.contains("narrow SIMD loop lanes by 2x (8 -> 4 lanes)")
            && blk.reason.contains("split accumulator pass")
            && blk.reason.contains("<= 14 GPRs / <= 16 YMMs"),
        "RegisterSpill reason must include prescriptive lane-narrowing hint, got: {}",
        blk.reason
    );
    assert!(
        blk.fix_hint.contains("narrow SIMD loop lanes by 2x (8 -> 4 lanes)"),
        "RegisterSpill fix_hint must prescribe 8 -> 4 lanes, got: {}",
        blk.fix_hint
    );

    let crate_rep = build_crate_report(Path::new("spill_fixture"), &cpu.name, &[rep], 0.5);
    assert_eq!(crate_rep.blockers.len(), 1);
    assert_eq!(crate_rep.blockers[0].error_kind, BlockerErrorKind::RegisterSpill);
    assert!(
        crate_rep.blockers[0].detail.contains("narrow SIMD loop lanes by 2x (8 -> 4 lanes)")
            && crate_rep.blockers[0].detail.contains("<= 14 GPRs / <= 16 YMMs"),
        "BlockerEntry.detail must include prescriptive lane-narrowing hint, got: {}",
        crate_rep.blockers[0].detail
    );

    // Counterfactual knockout: narrowing to 4 lanes clears the RegisterSpill blocker.
    let narrowed_src = r#"
/// @domain inp: 0..=1000
pub fn ok_4_lanes(inp: &[i64; 4], out: &mut [i64; 4]) {
    let m0 = inp[0] * 3 + inp[1]; let m1 = inp[1] * 4 + inp[2];
    let m2 = inp[2] * 5 + inp[3]; let m3 = inp[3] * 6 + inp[0];
    let all = m0 + m1 + m2 + m3;
    out[0] = all - m0; out[1] = all - m1; out[2] = all - m2; out[3] = all - m3;
}
"#;
    let ok_rep = catalyze_rust_source("narrowed.rs", narrowed_src, &cpu).expect("catalyze ok");
    assert!(ok_rep.blockers.is_empty(), "narrowed 4-lane kernel must compile with 0 blockers");
    assert_eq!(ok_rep.kernels.len(), 1);
    assert_eq!(ok_rep.kernels[0].spill_count, 0);
    assert_ne!(crate_rep.blockers.len(), ok_rep.blockers.len());
}
