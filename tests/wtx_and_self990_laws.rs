use std::collections::BTreeMap;
use std::mem::{align_of, size_of};
use std::path::Path;
use std::process::Command;

use zero_cc::catalyze::{
    build_crate_report, catalyze_crate, catalyze_rust_source, catalyze_rust_source_with_certs,
    format_catalyze_json, format_catalyze_markdown, parse_catalyze_json, parse_catalyze_markdown,
    parse_check_certs_auto, parse_check_certs_json, parse_check_certs_md, BlockerErrorKind,
    CheckProofCert,
};
use zero_cc::{
    build_bench_inputs, compile_kernel, count_poll_segments, default_cpu_specs,
    eval_primary_output_checksum, find_cpu_profile, monomorphize_fn_tokens,
    project_discriminants8, project_param_types, ElemTy, MonoParamKind, PollMealyFrame, PollStep,
    MAX_MEALY_REGS,
};

fn rome_profile() -> zero_cc::CpuProfile {
    let specs = default_cpu_specs().expect("default cpu specs");
    find_cpu_profile(&specs, "zen2_rome").expect("zen2_rome profile").clone()
}

#[test]
fn law_1_poll_mealy_frame_alignment_lanes_and_poll_step_bijection() {
    assert_eq!(MAX_MEALY_REGS, 7);
    assert_eq!(size_of::<PollMealyFrame<7>>(), 64);
    assert_eq!(align_of::<PollMealyFrame<7>>(), 64);
    assert_eq!(align_of::<PollMealyFrame<4>>(), 64);

    let mut frame = PollMealyFrame::new(3, 10, [11, 22, 33, 44, 55, 66, 77]);
    let lanes = frame.to_lanes8();
    let rt = PollMealyFrame::<7>::from_lanes8(&lanes);
    assert_eq!(rt, frame);

    let ok_step = frame.step_transition(4, 5, 2, 128);
    assert_eq!(frame.io_credit, 6);
    assert_eq!(frame.state_tag, 5);
    assert!(matches!(ok_step, PollStep::ReadyOk { .. }));
    assert_ne!(frame.to_lanes8(), lanes, "ReadyOk transition must mutate frame lanes");

    let yield_step = frame.step_transition(9, 8, 3, 256);
    assert_eq!(yield_step, PollStep::YieldIo { next_tag: 8, op_kind: 3, buf_len: 256 });
    assert_eq!(frame.io_credit, 6, "YieldIo must preserve remaining io_credit");
    assert_eq!(frame.state_tag, 8);

    let err_step = frame.step_transition(u32::MAX, 9, 7, 0);
    assert_eq!(err_step, PollStep::ReadyErr { err_code: 8 ^ 7 });
    assert_eq!(frame.state_tag, u32::MAX);
    assert_ne!(ok_step, yield_step);
    assert_ne!(yield_step, err_step);

    for step in [ok_step, yield_step, err_step] {
        let words = step.pack_words();
        let unpacked = PollStep::unpack_words(&words).expect("valid PollStep encoding");
        assert_eq!(unpacked, step);
    }
    assert_eq!(PollStep::unpack_words(&[3, 0]), None);
    assert_eq!(PollStep::unpack_words(&[2, (u32::MAX as u64) + 1]), None);
}

#[test]
fn law_2_mir_mono_const_generics_and_adt_slice_projection() {
    let src_a = br#"
pub fn frame_mask<const IS_CLIENT: bool, const N: usize = 16, T>(
    buf: &mut Vector<u8>,
    iter: impl Iterator<Item = T>,
    hdr: FrameHeader,
    len: usize,
) -> Result<u64, ProtoErr> {
    let base = (len as u64) + 5;
    let flag = if IS_CLIENT { base ^ (N as u64) } else { base };
    Ok(flag)
}
"#;
    let src_b = br#"
pub fn frame_mask<const IS_CLIENT: bool, const N: usize = 16, T>(
    buf: &mut Vector<u8>,
    iter: impl Iterator<Item = T>,
    hdr: FrameHeader,
    len: usize,
) -> Result<u64, ProtoErr> {
    let base = (len as u64) + 19;
    let flag = if IS_CLIENT { base & (N as u64) } else { base };
    Ok(flag)
}
"#;

    let plan = project_param_types(src_a).expect("project_param_types must parse generic signature");
    assert_eq!(plan.fn_name, "frame_mask");
    assert!(plan.has_generics);
    assert!(plan.has_poly_or_adt);
    assert!(plan.ret_checked);
    assert_eq!(plan.const_bindings, vec![("IS_CLIENT".to_string(), 1), ("N".to_string(), 16)]);
    assert_eq!(plan.params.len(), 4);
    assert_eq!(plan.params[0].kind, MonoParamKind::ByteSlice8 { mutable: true });
    assert_eq!(plan.params[1].kind, MonoParamKind::WordFrame8 { mutable: false });
    assert_eq!(plan.params[2].kind, MonoParamKind::Discriminant64);
    assert_eq!(plan.params[3].kind, MonoParamKind::Scalar(ElemTy::I64));

    let cpu = rome_profile();
    let ka = monomorphize_fn_tokens(src_a).expect("monomorphize A");
    let kb = monomorphize_fn_tokens(src_b).expect("monomorphize B");
    let ca = compile_kernel(&ka, cpu.reg_budget()).expect("compile A");
    let cb = compile_kernel(&kb, cpu.reg_budget()).expect("compile B");
    assert!(ca.schedule.peak_gprs <= cpu.reg_budget().max_gprs);
    assert!(ca.schedule.peak_vecs <= cpu.reg_budget().max_vecs);
    assert!(cb.schedule.peak_vecs <= cpu.reg_budget().max_vecs);

    let in_a = build_bench_inputs(&ka, 4, 0x1234_5678);
    let in_b = build_bench_inputs(&kb, 4, 0x1234_5678);
    let csum_a = eval_primary_output_checksum(&ca.optimized, &in_a, 4).expect("eval A").0;
    let csum_b = eval_primary_output_checksum(&cb.optimized, &in_b, 4).expect("eval B").0;
    assert_ne!(csum_a, csum_b, "counterfactual mutation of body arithmetic must alter checksum");
    let mut proj_out = [0u64; 8];
    project_discriminants8(&[0xFF; 8], &[0x0F; 8], &mut proj_out);
    assert_eq!(proj_out, [0x0F; 8]);
}

#[test]
fn law_3_async_await_poll_segments_and_mealy_loop_lowering() {
    let async_src = r#"
pub async fn ws_read_frame<const IS_CLIENT: bool, SR>(
    stream: &mut SR,
    payload: &mut Vector<u8>,
    mask_key: u32,
) -> Result<usize, WsError> {
    let hdr = stream.read_u16().await?;
    let fin = (hdr >> 15) & 1;
    let mut acc = (mask_key as usize) ^ (fin as usize);
    for chunk in payload.chunks_exact(4) {
        acc = acc.wrapping_add(chunk.len() ^ 3);
    }
    let tail = stream.read_tail(acc).await?;
    match tail {
        0 => Ok(acc),
        n => Ok(acc ^ n),
    }
}
"#;
    assert_eq!(count_poll_segments(async_src), 3);

    let cpu = rome_profile();
    let rep = catalyze_rust_source("ws_proto.rs", async_src, &cpu).expect("catalyze async proto");
    assert!(rep.blockers.is_empty(), "expected 0 blockers, got {:?}", rep.blockers);
    assert!(rep.kernels.iter().any(|k| k.fn_name.starts_with("ws_read_frame__loop_L")));
    let poll_rows: Vec<_> = rep
        .kernels
        .iter()
        .filter(|k| k.fn_name.starts_with("ws_read_frame__poll_L"))
        .collect();
    assert!(poll_rows.len() >= 2, "expected >= 2 __poll_L segments, got {}", poll_rows.len());
    for row in &rep.kernels {
        assert_eq!(row.spill_count, 0, "kernel {} spilled", row.fn_name);
        assert!(row.zero_spills);
        assert!(row.putget_ok, "kernel {} failed putget", row.fn_name);
        assert!(row.bit_exact, "kernel {} failed 3-way checksum parity", row.fn_name);
    }
    assert_eq!(rep.core_mass.core_lowering_mass_permille, 1000);
    assert_ne!(
        poll_rows[0].checksum_opt, poll_rows[1].checksum_opt,
        "distinct poll segments with distinct ops and tags must yield distinct checksums"
    );
}

#[test]
fn law_4_fail_closed_hazard_and_spill_counterfactual_knockouts() {
    let cpu = rome_profile();

    let bad_div = r#"
pub async fn bad_async_div(stream: &mut NetStream, x: u64, d: u64) -> Result<u64, NetErr> {
    let hdr = stream.read_u64().await?;
    Ok((hdr + x) / d)
}
"#;
    let good_div = r#"
pub async fn good_async_div(stream: &mut NetStream, x: u64, d: u64) -> Result<u64, NetErr> {
    if d == 0 { return Err(NetErr::Zero); }
    let hdr = stream.read_u64().await?;
    Ok((hdr + x) / d)
}
"#;
    let r_bad_div = catalyze_rust_source("bad_div.rs", bad_div, &cpu).expect("bad_div");
    let r_good_div = catalyze_rust_source("good_div.rs", good_div, &cpu).expect("good_div");
    assert_eq!(r_bad_div.blockers.len(), 1);
    assert_eq!(r_bad_div.blockers[0].error_kind, BlockerErrorKind::DivByZero);
    assert_eq!(r_bad_div.core_mass.core_lowering_mass_permille, 0);
    assert!(r_good_div.blockers.is_empty());
    assert_eq!(r_good_div.core_mass.core_lowering_mass_permille, 1000);
    assert_ne!(r_bad_div.core_mass.core_lowering_mass_permille, r_good_div.core_mass.core_lowering_mass_permille);

    let bad_shift = r#"
pub fn bad_gen_shift<T>(ctx: &mut Ctx<T>, x: u64) -> u64 {
    x << 64
}
"#;
    let r_bad_sh = catalyze_rust_source("bad_sh.rs", bad_shift, &cpu).expect("bad_sh");
    assert_eq!(r_bad_sh.blockers.len(), 1);
    assert_eq!(r_bad_sh.blockers[0].error_kind, BlockerErrorKind::InvalidShift);
    assert_eq!(r_bad_sh.core_mass.core_lowering_mass_permille, 0);

    let bad_oob = r#"
pub fn bad_gen_oob<T>(ctx: &mut Ctx<T>, tbl: &[u64; 8]) -> u64 {
    tbl[8]
}
"#;
    let r_bad_oob = catalyze_rust_source("bad_oob.rs", bad_oob, &cpu).expect("bad_oob");
    assert_eq!(r_bad_oob.blockers.len(), 1);
    assert_eq!(r_bad_oob.blockers[0].error_kind, BlockerErrorKind::OutOfBounds);
    assert_eq!(r_bad_oob.core_mass.core_lowering_mass_permille, 0);

    let spill_src = r#"
pub fn spill_many_bufs(
    a0: &[i64; 8], a1: &[i64; 8], a2: &[i64; 8], a3: &[i64; 8], a4: &[i64; 8],
    a5: &[i64; 8], a6: &[i64; 8], a7: &[i64; 8], a8: &[i64; 8], a9: &[i64; 8],
    b0: &[i64; 8], b1: &[i64; 8], b2: &[i64; 8], b3: &[i64; 8], out: &mut [i64; 8],
) {
    for k in 0..8usize {
        out[k] = (a0[k] * a1[k]) + (a2[k] * a3[k]) + (a4[k] * a5[k])
            + (a6[k] * a7[k]) + (a8[k] * a9[k]) + (b0[k] * b1[k]) + (b2[k] * b3[k]);
    }
}
"#;
    let r_spill = catalyze_rust_source("spill.rs", spill_src, &cpu).expect("spill");
    assert_eq!(r_spill.blockers.len(), 1);
    assert_eq!(r_spill.blockers[0].error_kind, BlockerErrorKind::RegisterSpill);
    assert_eq!(r_spill.core_mass.core_lowering_mass_permille, 0);
}

#[test]
fn law_5_self_closure_990_permille_and_strathern_host_shell_cap() {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let rep = catalyze_crate(&src_dir, "zen2_rome").expect("self-catalyze zero-cc/src");
    assert!(
        rep.summary.core_lowering_mass_permille >= 990,
        "self core_lowering_mass_permille {} < 990",
        rep.summary.core_lowering_mass_permille
    );
    assert!(
        rep.summary.lowering_mass_permille >= 980,
        "self count lowering_mass_permille {} < 980",
        rep.summary.lowering_mass_permille
    );
    assert!(
        rep.summary.host_shell_fns <= 475,
        "Strathern anti-exemption violated: host_shell_fns {} > 475",
        rep.summary.host_shell_fns
    );
    let total_spills: usize = rep.compiled.iter().map(|c| c.spill_count).sum();
    assert_eq!(total_spills, 0, "expected 0 spills across self-compiled kernels");

    let json = format_catalyze_json(&rep);
    let roundtrip = parse_catalyze_json(&json).expect("wire JSON roundtrip");
    assert_eq!(roundtrip.summary, rep.summary);
    assert_eq!(roundtrip.compiled.len(), rep.compiled.len());
    assert_eq!(roundtrip.blockers.len(), rep.blockers.len());
    assert_ne!(roundtrip.summary.covered_op_mass, 0);
}

#[test]
fn law_6_bidirectional_check_cert_unlocks_nonlinear_divisor_knockout() {
    let cpu = rome_profile();
    let quad_src = r#"
pub fn quad_scale<T>(ctx: &mut Ctx<T>, x: u64, k: u64) -> u64 {
    x / (k * k + 1)
}
"#;
    let check_json = r#"{"schema":"tri_oracle_check_v1","root":"quad_div.rs","proven_certs":[{"file":"quad_div.rs","fn_name":"quad_scale","line":2,"weight":16}]}"#;
    let check_md = concat!(
        "# zero-check Tri-Oracle Report\n\n",
        "| Root | CPU | Elapsed_ms | M_obs_Permille | Lowering_Permille | Proven_Loops | Censored_Loops | Findings | Hot_Blockers |\n",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
        "| quad_div.rs | zen2_rome | 1.250 | 1000 | 1000 | 1 | 0 | 0 | 0 |\n\n",
        "## Proven Certificates\n\n",
        "| File | Fn | Line | Weight |\n",
        "| :--- | :--- | ---: | ---: |\n",
        "| quad_div.rs | quad_scale | 2 | 16 |\n",
    );
    let certs = parse_check_certs_json(check_json).expect("parse check certs JSON");
    let md_certs = parse_check_certs_md(check_md).expect("parse check certs Markdown");
    assert_eq!(certs, md_certs);
    assert_eq!(parse_check_certs_auto(check_md), parse_check_certs_auto(check_json));
    assert_eq!(
        certs,
        vec![CheckProofCert {
            file: String::from("quad_div.rs"),
            fn_name: String::from("quad_scale"),
            line: 2,
            weight: 16,
        }]
    );
    let escaped_md = "## Proven Certificates\n| File | Fn | Line | Weight |\n| --- | --- | --- | --- |\n| dir\\|a.rs | f\\|g | 7 | 32 |\n";
    let esc_certs = parse_check_certs_auto(escaped_md).expect("parse escaped pipe Markdown");
    assert_eq!(esc_certs[0].file, "dir|a.rs");
    assert_eq!(esc_certs[0].fn_name, "f|g");
    assert!(parse_check_certs_auto("not a valid certificate table").is_err());

    let without_cert = catalyze_rust_source("quad_div.rs", quad_src, &cpu).expect("without cert");
    let with_cert = catalyze_rust_source_with_certs(
        "quad_div.rs", quad_src, &cpu, &BTreeMap::new(), &certs,
    ).expect("with cert");

    assert_eq!(without_cert.kernels.len(), 0);
    assert_eq!(without_cert.blockers.len(), 1);
    assert_eq!(without_cert.blockers[0].error_kind, BlockerErrorKind::DivByZero);
    assert_eq!(with_cert.blockers.len(), 0, "blockers={:?}", with_cert.blockers);
    assert_eq!(with_cert.kernels.len(), 1);
    assert_eq!(with_cert.kernels[0].spill_count, 0);
    assert_ne!(without_cert.kernels.len(), with_cert.kernels.len());
    assert_ne!(without_cert.core_mass.core_lowering_mass_permille, with_cert.core_mass.core_lowering_mass_permille);

    let spill_src = r#"
pub fn spill_with_cert(
    a0: &[i64; 8], a1: &[i64; 8], a2: &[i64; 8], a3: &[i64; 8], a4: &[i64; 8],
    a5: &[i64; 8], a6: &[i64; 8], a7: &[i64; 8], a8: &[i64; 8], a9: &[i64; 8],
    b0: &[i64; 8], b1: &[i64; 8], b2: &[i64; 8], b3: &[i64; 8], out: &mut [i64; 8],
) {
    for k in 0..8usize {
        out[k] = (a0[k] * a1[k]) + (a2[k] * a3[k]) + (a4[k] * a5[k])
            + (a6[k] * a7[k]) + (a8[k] * a9[k]) + (b0[k] * b1[k]) + (b2[k] * b3[k]);
    }
}
"#;
    let spill_certs = vec![CheckProofCert {
        file: String::from("spill.rs"),
        fn_name: String::from("spill_with_cert"),
        line: 2,
        weight: 64,
    }];
    let spill_rep = catalyze_rust_source_with_certs(
        "spill.rs", spill_src, &cpu, &BTreeMap::new(), &spill_certs,
    ).expect("spill with cert");
    assert_eq!(spill_rep.kernels.len(), 0, "CheckProofCert must NEVER bypass RegisterSpill");
    assert_eq!(spill_rep.blockers.len(), 1);
    assert_eq!(spill_rep.blockers[0].error_kind, BlockerErrorKind::RegisterSpill);
}

#[test]
fn law_7_markdown_output_format_compact_ascii_and_cli_gate() {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let rep = catalyze_crate(&src_dir, "zen2_rome").expect("self-catalyze");
    let json = format_catalyze_json(&rep);
    let md = format_catalyze_markdown(&rep);

    assert!(md.is_ascii(), "markdown output must be pure 7-bit ASCII");
    assert!(md.starts_with("# zero-cc Catalyze Report\n"));
    assert!(md.contains("| Root | CPU | Elapsed_ms | Core_Permille | Count_Permille | Compiled | Blockers | HostShell | Spills |"));
    assert!(md.len() < json.len(), "markdown ({}) must be more compact than JSON ({})", md.len(), json.len());
    assert_ne!(md, json);
    let md_rt = parse_catalyze_markdown(&md).expect("parse_catalyze_markdown roundtrip");
    assert_eq!(md_rt.root, rep.root);
    assert_eq!(md_rt.cpu, rep.cpu);
    assert_eq!(md_rt.summary.core_lowering_mass_permille, rep.summary.core_lowering_mass_permille);
    assert_eq!(md_rt.summary.lowering_mass_permille, rep.summary.lowering_mass_permille);
    assert_eq!(md_rt.summary.compiled_count, rep.summary.compiled_count);
    assert_eq!(md_rt.summary.blocker_count, rep.summary.blocker_count);
    assert_eq!(md_rt.summary.host_shell_fns, rep.summary.host_shell_fns);
    assert_eq!(md_rt.blockers, rep.blockers);
    let md_spills: usize = md_rt.compiled.iter().map(|c| c.spill_count).sum();
    assert_eq!(md_spills, 0);

    let bin = env!("CARGO_BIN_EXE_zero-cc");
    let single_file = src_dir.join("poll_mealy.rs");
    let out_md = Command::new(bin)
        .args(["--catalyze", "--format", "md", "--cpu", "zen2_rome"])
        .arg(&single_file)
        .output()
        .expect("run --format md");
    let out_markdown = Command::new(bin)
        .args(["--catalyze", "--format", "markdown", "--cpu", "zen2_rome"])
        .arg(&single_file)
        .output()
        .expect("run --format markdown");
    assert!(out_md.status.success());
    assert!(out_markdown.status.success());
    let s_md = String::from_utf8(out_md.stdout).expect("utf8 md");
    let s_markdown = String::from_utf8(out_markdown.stdout).expect("utf8 markdown");
    assert!(s_md.starts_with("# zero-cc Catalyze Report\n"));
    assert!(s_markdown.starts_with("# zero-cc Catalyze Report\n"));

    let out_bad = Command::new(bin)
        .args(["--catalyze", "--format", "xml"])
        .arg(&single_file)
        .output()
        .expect("run --format xml");
    assert!(!out_bad.status.success(), "unknown --format xml must fail closed");

    let pid = std::process::id();
    let tmp_rs = std::env::temp_dir().join(format!("zcc_md_cert_{pid}.rs"));
    let tmp_md = std::env::temp_dir().join(format!("zcc_md_cert_{pid}.md"));
    std::fs::write(&tmp_rs, "pub fn quad_cli<T>(c: &mut Ctx<T>, x: u64, k: u64) -> u64 { x / (k * k + 1) }\n")
        .expect("write tmp_rs");
    std::fs::write(
        &tmp_md,
        format!(
            "## Proven Certificates\n| File | Fn | Line | Weight |\n| :--- | :--- | ---: | ---: |\n| {} | quad_cli | 1 | 16 |\n",
            tmp_rs.display()
        ),
    ).expect("write tmp_md");
    let out_no_cert = Command::new(bin)
        .args(["--catalyze", "--format", "md", "--cpu", "zen2_rome"])
        .arg(&tmp_rs)
        .output()
        .expect("run without --check");
    let out_with_md = Command::new(bin)
        .args(["--catalyze", "--format", "md", "--cpu", "zen2_rome", "--check"])
        .arg(&tmp_md)
        .arg(&tmp_rs)
        .output()
        .expect("run with --check cert.md");
    let _ = std::fs::remove_file(&tmp_rs);
    let _ = std::fs::remove_file(&tmp_md);
    assert!(out_no_cert.status.success());
    assert!(out_with_md.status.success());
    let md_no = String::from_utf8(out_no_cert.stdout).expect("utf8 no cert");
    let md_yes = String::from_utf8(out_with_md.stdout).expect("utf8 with cert");
    assert!(md_no.contains("## Blockers"), "expected blocker without --check: {md_no}");
    assert!(!md_yes.contains("## Blockers"), "expected 0 blockers with --check <cert.md>: {md_yes}");
    assert_ne!(md_no, md_yes);
}

#[test]
fn law_8_exact_offending_line_and_markdown_fix_column_roundtrip() {
    let cpu = rome_profile();
    let multi_src = concat!(
        "// synthetic multi-line blocker precision fixture\n",                          // line 1
        "pub fn multi_div(a: &[u64; 8], d: &[u64; 8], out: &mut [u64; 8]) {\n",          // line 2
        "    let c0 = 8u64;\n",                                                         // line 3
        "    let half = c0 / 2;\n",                                                     // line 4
        "    let c1 = half + 3;\n",                                                     // line 5
        "    let c2 = c1 ^ 5;\n",                                                       // line 6
        "    let c3 = c2 + 7;\n",                                                       // line 7
        "    for k in 0..8usize {\n",                                                   // line 8
        "        out[k] = (a[k] + c3) / d[k];\n",                                       // line 9
        "    }\n",                                                                      // line 10
        "}\n",                                                                          // line 11
        "pub fn multi_unsup(inp: &[u64; 8], out: &mut [u64; 8]) {\n",                   // line 12
        "    let s0 = inp[0] + 1;\n",                                                   // line 13
        "    let s1 = inp[1] + 2;\n",                                                   // line 14
        "    let s2 = inp[2] + 3;\n",                                                   // line 15
        "    let s3 = inp[3] + 4;\n",                                                   // line 16
        "    let acc = s0 + s1 + s2 + s3;\n",                                           // line 17
        "    for k in 0..8usize {\n",                                                   // line 18
        "        out[k] = (inp[k] + acc).checked_rem(3).unwrap_or(0);\n",               // line 19
        "    }\n",                                                                      // line 20
        "}\n",                                                                          // line 21
        "pub fn multi_spill(\n",                                                        // line 22
        "    a0: &[i64; 8], a1: &[i64; 8], a2: &[i64; 8], a3: &[i64; 8],\n",            // line 23
        "    a4: &[i64; 8], a5: &[i64; 8], a6: &[i64; 8], a7: &[i64; 8],\n",            // line 24
        "    a8: &[i64; 8], a9: &[i64; 8], b0: &[i64; 8], b1: &[i64; 8],\n",            // line 25
        "    b2: &[i64; 8], b3: &[i64; 8], out: &mut [i64; 8],\n",                      // line 26
        ") {\n",                                                                        // line 27
        "    for k in 0..8usize {\n",                                                   // line 28
        "        out[k] = (a0[k] * a1[k]) + (a2[k] * a3[k]) + (a4[k] * a5[k])\n",       // line 29
        "            + (a6[k] * a7[k]) + (a8[k] * a9[k]) + (b0[k] * b1[k]) + (b2[k] * b3[k]);\n",
        "    }\n",
        "}\n",
    );

    let srep = catalyze_rust_source("multi_hint.rs", multi_src, &cpu).expect("catalyze multi_src");
    let crep = build_crate_report(Path::new("multi_hint.rs"), &cpu.name, &[srep], 1.0);
    assert_eq!(crep.blockers.len(), 3);

    let b_div = crep.blockers.iter().find(|b| b.fn_name == "multi_div").expect("multi_div");
    let b_unsup = crep.blockers.iter().find(|b| b.fn_name == "multi_unsup").expect("multi_unsup");
    let b_spill = crep.blockers.iter().find(|b| b.fn_name == "multi_spill").expect("multi_spill");

    assert_eq!(b_div.error_kind, BlockerErrorKind::DivByZero);
    assert!(b_div.line > 2);
    assert_ne!(b_div.line, 2, "DivByZero line must not default to fn_line");
    assert_ne!(b_div.line, 4, "DivByZero line must skip proven constant `/ 2`");
    assert_eq!(b_div.line, 9);
    assert!(!b_div.detail.is_empty() && !b_div.fix_hint.is_empty());

    assert_eq!(b_unsup.error_kind, BlockerErrorKind::UnsupportedIR);
    assert!(b_unsup.line > 12);
    assert_ne!(b_unsup.line, 12, "UnsupportedIR line must not default to fn_line");
    assert_eq!(b_unsup.line, 19);
    assert!(b_unsup.detail.contains("checked_rem"), "detail={}", b_unsup.detail);
    assert!(b_unsup.fix_hint.contains("unsupported method call"), "fix={}", b_unsup.fix_hint);

    assert_eq!(b_spill.error_kind, BlockerErrorKind::RegisterSpill);
    assert!(b_spill.line > 22);
    assert_ne!(b_spill.line, 22, "RegisterSpill line must locate loop keyword line");
    assert_eq!(b_spill.line, 28);
    assert!(!b_spill.fix_hint.is_empty());

    let synth_md = format_catalyze_markdown(&crep);
    assert!(synth_md.contains("| Location | Fn | Kind | Detail | Fix |"));
    let synth_rt = parse_catalyze_markdown(&synth_md).expect("roundtrip 5-col markdown");
    assert_eq!(synth_rt.blockers, crep.blockers);

    let legacy_md = concat!(
        "# zero-cc Catalyze Report\n\n",
        "| Root | CPU | Elapsed_ms | Core_Permille | Count_Permille | Compiled | Blockers | HostShell | Spills |\n",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
        "| legacy.rs | zen2_rome | 1.000 | 0 | 0 | 0 | 1 | 0 | 0 |\n\n",
        "## Blockers\n\n",
        "| Location | Fn | Kind | Detail |\n",
        "| :--- | :--- | :--- | :--- |\n",
        "| legacy.rs:9 | multi_div | DivByZero | unproven divisor |\n",
    );
    let legacy_rt = parse_catalyze_markdown(legacy_md).expect("parse legacy 4-col markdown");
    assert_eq!(legacy_rt.blockers.len(), 1);
    assert!(legacy_rt.blockers[0].fix_hint.is_empty());
    assert_ne!(synth_rt.blockers[0].fix_hint, legacy_rt.blockers[0].fix_hint);

    let split_unescaped = |row: &str| -> Vec<String> {
        let inner = row.trim().strip_prefix('|').expect("row prefix").strip_suffix('|').expect("row suffix");
        let (mut cells, mut cur, mut esc) = (Vec::new(), String::new(), false);
        for ch in inner.chars() {
            if esc {
                cur.push(ch);
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '|' {
                cells.push(cur.trim().to_string());
                cur.clear();
            } else {
                cur.push(ch);
            }
        }
        cells.push(cur.trim().to_string());
        cells
    };

    let zchk_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../zero-check/src");
    assert!(zchk_src.is_dir(), "expected zero-check/src at {}", zchk_src.display());
    let zchk_rep = catalyze_crate(&zchk_src, "zen2_rome").expect("catalyze zero-check/src");
    assert_eq!(zchk_rep.summary.lowering_mass_permille, 1000);
    assert_eq!(zchk_rep.blockers.len(), 0);
    assert_eq!(
        parse_catalyze_markdown(&format_catalyze_markdown(&zchk_rep))
            .expect("parse clean md")
            .blockers
            .len(),
        0
    );

    let synth_dir = std::env::temp_dir().join(format!("zcc_law8_multi_{}", std::process::id()));
    std::fs::create_dir_all(&synth_dir).expect("create synth dir");
    std::fs::write(synth_dir.join("lib.rs"), multi_src).expect("write synth multi_src");

    let mut corpora = vec![synth_dir.clone()];
    let wtx_src = Path::new("/tmp/wtx_repo/wtx/src");
    if wtx_src.is_dir() {
        corpora.push(wtx_src.to_path_buf());
    }
    for root in &corpora {
        let rep = catalyze_crate(root, "zen2_rome").expect("catalyze corpus");
        assert!(!rep.blockers.is_empty(), "expected blockers on {}", root.display());
        for b in &rep.blockers {
            assert!(!b.detail.is_empty(), "empty detail on {}:{}", b.file, b.line);
            assert!(!b.fix_hint.is_empty(), "empty fix_hint on {}:{}", b.file, b.line);
        }
        let md = format_catalyze_markdown(&rep);
        assert!(md.is_ascii());
        assert!(md.contains("| Location | Fn | Kind | Detail | Fix |"));
        let mut in_blk = false;
        let mut data_rows = 0usize;
        for line in md.lines() {
            let tr = line.trim();
            if tr == "## Blockers" {
                in_blk = true;
                continue;
            }
            if !in_blk || tr.is_empty() {
                continue;
            }
            if tr.starts_with('#') {
                break;
            }
            let cells = split_unescaped(tr);
            assert_eq!(cells.len(), 5, "expected 5 columns in row: {tr}");
            if cells[0] == "Location" || cells.iter().all(|c| c.bytes().all(|b| b == b'-' || b == b':')) {
                continue;
            }
            for cell in &cells {
                assert!(!cell.is_empty(), "empty cell in blocker row: {tr}");
            }
            data_rows += 1;
        }
        assert_eq!(data_rows, rep.blockers.len());
        let rt = parse_catalyze_markdown(&md).expect("roundtrip corpus markdown");
        assert_eq!(rt.blockers, rep.blockers);
    }
    let _ = std::fs::remove_dir_all(&synth_dir);
}
