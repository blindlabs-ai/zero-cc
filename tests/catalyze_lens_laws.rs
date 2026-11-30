#![forbid(unsafe_code)]

use std::process::Command;

use zero_cc::{
    build_bench_inputs, catalyze_crate, catalyze_rust_source, compile_kernel_direct_for_profile,
    compile_standalone_elf_exec, default_cpu_specs, eval_primary_output_checksum, find_cpu_profile,
    fnv1a64, format_catalyze_json, parse_catalyze_json, parse_rust_kernel, schedule_and_verify,
    verify_elf64_executable, verify_elf64_object, verify_ntf1_airlock, BlockerErrorKind, RegBudget,
    TargetIsa, X86VectorMode, CATALYZE_SCHEMA_V1,
};

fn profile_by_name(name: &str) -> zero_cc::CpuProfile {
    let specs = default_cpu_specs().expect("default cpu specs");
    find_cpu_profile(&specs, name)
        .unwrap_or_else(|| panic!("missing cpu profile {name}"))
        .clone()
}

#[test]
fn falsifier_a_egraph_putget_ntf1_and_bit_exact_counterfactual() {
    let src = r#"
/// @domain x: 0..=4095
pub fn barrett_and_redundant(x: &[i64; 8], out: &mut [i64; 8]) {
    for k in 0..8usize {
        let q = x[k] / 7;
        let r = x[k] % 7;
        let redundant = (x[k] + 0) * 1 + (x[k] * 4 - x[k] * 4);
        out[k] = q * 7 + r + redundant;
    }
}
"#;
    let mutated_src = r#"
/// @domain x: 0..=4095
pub fn barrett_and_redundant(x: &[i64; 8], out: &mut [i64; 8]) {
    for k in 0..8usize {
        let q = x[k] / 7;
        let r = x[k] % 7;
        let redundant = (x[k] + 0) * 1 + (x[k] * 4 - x[k] * 4);
        out[k] = (q * 7 + r + redundant) ^ 1;
    }
}
"#;
    let cpu = profile_by_name("zen2_rome");
    let rep = catalyze_rust_source("test_div.rs", src, &cpu).expect("catalyze clean kernel");
    assert_eq!(rep.kernels.len(), 1);
    assert_eq!(rep.blockers.len(), 0);
    let row = &rep.kernels[0];

    assert_ne!(row.optimized_cost.total_latency, row.original_cost.total_latency);
    assert!(
        row.optimized_cost.total_latency < row.original_cost.total_latency,
        "expected E-Graph speedup: orig={} opt={}",
        row.original_cost.total_latency,
        row.optimized_cost.total_latency
    );
    assert_ne!(row.original_cost.divs_rems, row.optimized_cost.divs_rems);
    assert_eq!(row.optimized_cost.divs_rems, 0, "Barrett must eliminate constant /7 and %7");
    assert!(row.net_cycles_saved > 0);
    assert!(row.zero_spills);
    assert!(row.putget_ok, "Pierce PutGet idempotence must pass");
    assert!(row.reparsed_cost.total_latency <= row.optimized_cost.total_latency);

    let reparsed = parse_rust_kernel(&row.optimized_rust).expect("reparse emitted Rust");
    let resched = schedule_and_verify(&reparsed, cpu.reg_budget()).expect("0-spill reschedule");
    assert!(resched.peak_vecs <= cpu.vec_regs);
    let canon_ntf1 = verify_ntf1_airlock(&row.ntf1_spec).expect("NTF1 airlock");
    assert_eq!(canon_ntf1, row.ntf1_spec);

    assert!(row.bit_exact);
    assert_eq!(row.checksum_orig, row.checksum_opt);
    assert_eq!(row.checksum_opt, row.checksum_reparsed);

    let orig_k = parse_rust_kernel(src).expect("parse orig");
    let mut_k = parse_rust_kernel(mutated_src).expect("parse mutated");
    let inputs = build_bench_inputs(&orig_k, 8, 0x243f_6a88_85a3_08d3);
    let (mut_ck, _) = eval_primary_output_checksum(&mut_k, &inputs, 8).expect("eval mutated");
    assert_ne!(mut_ck, row.checksum_orig, "counterfactual mutation must change checksum");
}

#[test]
fn falsifier_b_sethi_ullman_k_unroll_avx2_vs_avx512() {
    let heavy_src = r#"
/// @domain a: 0..=255, b: 0..=255, c: 0..=255, d: 0..=255
pub fn reg_heavy_mix(a: &[i64; 8], b: &[i64; 8], c: &[i64; 8], d: &[i64; 8], out: &mut [i64; 8]) {
    for k in 0..8usize {
        let t0 = a[k] + b[k];
        let t1 = b[k] ^ c[k];
        let t2 = c[k] + d[k];
        let t3 = d[k] ^ a[k];
        let t4 = (t0 + t1) ^ (t2 + t3);
        let t5 = (t0 * 3 + t2) ^ (t1 * 5 + t3);
        out[k] = (t4 + t5) ^ (t0 + t3) ^ (t1 + t2);
    }
}
"#;
    let rome = profile_by_name("zen2_rome");
    let genoa = profile_by_name("zen4_genoa");
    let spr = profile_by_name("intel_sapphire_rapids");
    assert_eq!(rome.vec_regs, 16);
    assert_eq!(genoa.vec_regs, 32);
    assert_eq!(spr.vec_regs, 32);

    let r_rome = catalyze_rust_source("heavy.rs", heavy_src, &rome).expect("rome");
    let r_genoa = catalyze_rust_source("heavy.rs", heavy_src, &genoa).expect("genoa");
    let r_spr = catalyze_rust_source("heavy.rs", heavy_src, &spr).expect("spr");
    assert_eq!(r_rome.kernels.len(), 1);
    assert_eq!(r_genoa.kernels.len(), 1);
    assert_eq!(r_spr.kernels.len(), 1);

    let k_rome = &r_rome.kernels[0];
    let k_genoa = &r_genoa.kernels[0];
    let k_spr = &r_spr.kernels[0];

    assert_ne!(k_rome.vec_budget, k_genoa.vec_budget);
    assert_ne!(
        k_rome.k_unroll, k_genoa.k_unroll,
        "16-YMM AVX2 ({}, peak_vecs={}) vs 32-ZMM AVX-512 ({}, peak_vecs={}) must differ",
        k_rome.k_unroll, k_rome.peak_vecs, k_genoa.k_unroll, k_genoa.peak_vecs
    );
    assert!(k_rome.k_unroll < k_genoa.k_unroll);
    assert_eq!(k_genoa.k_unroll, k_spr.k_unroll);
    assert!(k_rome.zero_spills && k_genoa.zero_spills && k_spr.zero_spills);
    assert!(usize::from(k_rome.k_unroll) * k_rome.peak_vecs.max(1) <= 16);
    assert!(usize::from(k_genoa.k_unroll) * k_genoa.peak_vecs.max(1) <= 32);
    assert!(k_rome.putget_ok && k_genoa.putget_ok);
    assert!(k_rome.bit_exact && k_genoa.bit_exact);
}

#[test]
fn falsifier_b2_typed_i32_u8_f32_putget_and_bit_exact() {
    let typed_src = r#"
/// @domain w: 0..=255, n: 0..=255, nw: 0..=255
pub fn paeth_i32_8(w: &[i32; 8], n: &[i32; 8], nw: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        let d_n = n[k] - nw[k];
        let d_w = w[k] - nw[k];
        let pa = d_n.max(-d_n);
        let pb = d_w.max(-d_w);
        let pc = (d_w + d_n).max(-(d_w + d_n));
        let m_ab = (pa - pb - 1) >> 31;
        let m_ac = (pa - pc - 1) >> 31;
        let m_bc = (pb - pc - 1) >> 31;
        let n_or_nw = nw[k] ^ ((n[k] ^ nw[k]) & m_bc);
        out[k] = n_or_nw ^ ((w[k] ^ n_or_nw) & (m_ab & m_ac));
    }
}

pub fn f32_scale_add(a: &[f32; 8], b: &[f32; 8], out: &mut [f32; 8]) {
    for k in 0..8usize {
        out[k] = a[k].mul_add(2.5f32, b[k]).max(0.0f32);
    }
}
"#;
    let genoa = profile_by_name("zen4_genoa");
    let rep = catalyze_rust_source("typed.rs", typed_src, &genoa).expect("typed catalyze");
    assert_eq!(rep.kernels.len(), 2, "blockers={:?}", rep.blockers);
    for row in &rep.kernels {
        assert!(row.zero_spills, "spills on {}", row.fn_name);
        assert!(row.putget_ok, "PutGet failed on {}: {}", row.fn_name, row.optimized_rust);
        assert!(row.bit_exact, "bit_exact failed on {}", row.fn_name);
        assert!(verify_ntf1_airlock(&row.ntf1_spec).is_ok());
    }
}

#[test]
fn falsifier_c_line_numbered_blockers_and_cli_catalyze() {
    let clean_src = "pub fn clean_add(a: &[i64; 8], b: &[i64; 8], out: &mut [i64; 8]) {\n\
        for k in 0..8usize { out[k] = a[k] + b[k]; }\n\
    }\n";
    let mixed_src = concat!(
        "pub fn clean_add(a: &[i64; 8], b: &[i64; 8], out: &mut [i64; 8]) {\n", // line 1
        "    for k in 0..8usize { out[k] = a[k] + b[k]; }\n",                   // line 2
        "}\n",                                                                   // line 3
        "\n",                                                                    // line 4
        "pub fn blocked_while(inp: &[i32; 8], out: &mut [i32; 8]) {\n",          // line 5
        "    for k in 0..8usize {\n",                                            // line 6
        "        let mut x = inp[k];\n",                                         // line 7
        "        while x > 0 { x -= 1; }\n",                                     // line 8
        "        out[k] = x;\n",                                                 // line 9
        "    }\n",                                                               // line 10
        "}\n",                                                                   // line 11
        "\n",                                                                    // line 12
        "pub fn blocked_dyn_idx(inp: &[i32], idx: &[i32], out: &mut [i32]) {\n", // line 13
        "    for k in 0..8usize {\n",                                            // line 14
        "        out[k] = inp[idx[k] as usize];\n",                              // line 15
        "    }\n",                                                               // line 16
        "}\n",                                                                   // line 17
        "\n",                                                                    // line 18
        "pub fn blocked_rt_bound(inp: &[i32; 8], out: &mut [i32; 8], n: usize) {\n", // line 19
        "    for k in 0..n { out[k] = inp[k]; }\n",                              // line 20
        "}\n",                                                                   // line 21
        "\n",                                                                    // line 22
        "pub fn non_candidate(name: &str) -> bool {\n",                          // line 23
        "    name.is_empty()\n",                                                 // line 24
        "}\n",                                                                   // line 25
    );
    let cpu = profile_by_name("zen2_rome");
    let clean_rep = catalyze_rust_source("clean.rs", clean_src, &cpu).expect("clean");
    let mixed_rep = catalyze_rust_source("mixed.rs", mixed_src, &cpu).expect("mixed");

    assert_eq!(clean_rep.blockers.len(), 0);
    assert_eq!(mixed_rep.kernels.len(), 1);
    assert_eq!(mixed_rep.blockers.len(), 3);
    assert_eq!(mixed_rep.skipped_non_candidates, 1);
    assert_ne!(mixed_rep.blockers.len(), clean_rep.blockers.len());

    let b_while = mixed_rep.blockers.iter().find(|b| b.fn_name == "blocked_while").expect("while blocker");
    let b_dyn = mixed_rep.blockers.iter().find(|b| b.fn_name == "blocked_dyn_idx").expect("dyn blocker");
    let b_rt = mixed_rep.blockers.iter().find(|b| b.fn_name == "blocked_rt_bound").expect("rt blocker");

    assert_eq!(b_while.line, 8, "while blocker must pinpoint line 8: {b_while:?}");
    assert_eq!(b_dyn.line, 15, "dyn idx blocker must pinpoint line 15: {b_dyn:?}");
    assert_eq!(b_rt.line, 19, "mixed param blocker must pinpoint line 19: {b_rt:?}");
    for b in [b_while, b_dyn, b_rt] {
        assert!(b.line > 0);
        assert!(!b.reason.is_empty());
        assert!(!b.fix_hint.is_empty());
    }

    let tmp_path = std::env::temp_dir().join(format!("zero_cc_catalyze_cli_{}.rs", std::process::id()));
    std::fs::write(&tmp_path, mixed_src).expect("write tmp rs");
    let bin = env!("CARGO_BIN_EXE_zero-cc");
    let out = Command::new(bin)
        .arg("--catalyze")
        .arg("--cpu")
        .arg("zen2_rome")
        .arg(&tmp_path)
        .output()
        .expect("run zero-cc --catalyze");
    let _ = std::fs::remove_file(&tmp_path);
    assert!(out.status.success(), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("[ZERO-CC-CATALYZE-SUMMARY]"), "stdout={stdout}");
    assert!(stdout.contains("[ZERO-CC-CATALYZE]"), "stdout={stdout}");
    assert!(stdout.contains("[ZERO-CC-BLOCKER]"), "stdout={stdout}");
    assert!(stdout.contains("fn=blocked_while line=8"), "stdout={stdout}");
    assert!(stdout.contains("putget=true bit_exact=true ntf1=ok"), "stdout={stdout}");
}

fn check_rustc_no_unused_parens(tag: &str, code: &str) -> std::process::Output {
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let rs = dir.join(format!("zero_cc_paren_{tag}_{pid}.rs"));
    let rlib = dir.join(format!("libzero_cc_paren_{tag}_{pid}.rlib"));
    std::fs::write(&rs, code).expect("write emitted rust");
    let out = Command::new("rustc")
        .args(["--edition", "2021", "--crate-type", "lib", "-D", "warnings", "-D", "unused-parens", "-o"])
        .arg(&rlib)
        .arg(&rs)
        .output()
        .expect("invoke rustc");
    let _ = std::fs::remove_file(&rs);
    let _ = std::fs::remove_file(&rlib);
    out
}

#[test]
fn falsifier_d_emit_rust_zero_warnings_and_no_unused_parens() {
    let src = r#"
pub fn neg_select_and_recv(x: &[i64; 8], out: &mut [i64; 8]) {
    for k in 0..8usize {
        let neg_recv = (-7i64).wrapping_sub(x[k]).wrapping_add(-13i64);
        let picked = if x[k] < 0 { -65536i64 } else { neg_recv };
        let bits = (x[k] as u64).count_ones() as i64 + (x[k] as u64).trailing_zeros() as i64;
        out[k] = picked ^ bits;
    }
}

/// @domain a: 0..=255, b: 0..=255
pub fn i32_u8_stores(a: &[i32; 8], b: &[u8; 8], out_i32: &mut [i32; 8], out_u8: &mut [u8; 8]) {
    for k in 0..8usize {
        let s = (a[k] as i64) * (b[k] as i64) + ((b[k] as u64) >> 1) as i64;
        out_i32[k] = (if a[k] > 100 { -42i64 } else { s }) as i32;
        out_u8[k] = ((a[k] + b[k] as i32) & 255) as u8;
    }
}

pub fn f32_max_min_chain(a: &[f32; 8], b: &[f32; 8], out: &mut [f32; 8]) {
    for k in 0..8usize {
        out[k] = a[k].max(b[k]).min(10.0f32).max(-10.0f32);
    }
}
"#;
    let cpu = profile_by_name("zen2_rome");
    let rep = catalyze_rust_source("paren_guard.rs", src, &cpu).expect("catalyze paren guard");
    assert_eq!(rep.kernels.len(), 3, "blockers={:?}", rep.blockers);

    let mut combined = String::from("#![deny(warnings, unused_parens)]\n");
    for row in &rep.kernels {
        assert!(row.zero_spills, "spills on {}", row.fn_name);
        assert!(row.putget_ok, "PutGet failed on {}: {}", row.fn_name, row.optimized_rust);
        assert!(row.bit_exact, "bit_exact failed on {}", row.fn_name);
        assert!(verify_ntf1_airlock(&row.ntf1_spec).is_ok());
        assert!(!row.optimized_rust.contains("(-65536_i64)"), "unused parens in {}", row.optimized_rust);
        combined.push_str(&row.optimized_rust);
        combined.push('\n');
    }

    let ok_out = check_rustc_no_unused_parens("clean", &combined);
    assert!(
        ok_out.status.success(),
        "emitted Rust failed rustc -D warnings -D unused-parens:\n{}\n--- CODE ---\n{}",
        String::from_utf8_lossy(&ok_out.stderr),
        combined
    );

    let bad_src = combined.replacen("-65536_i64", "(-65536_i64)", 1);
    assert_ne!(bad_src, combined, "counterfactual injection must mutate emitted Rust");
    let bad_out = check_rustc_no_unused_parens("bad", &bad_src);
    assert!(
        !bad_out.status.success(),
        "rustc -D unused-parens must reject injected (-65536_i64)"
    );
    assert!(
        String::from_utf8_lossy(&bad_out.stderr).contains("unused_parens"),
        "expected unused_parens diagnostic, got: {}",
        String::from_utf8_lossy(&bad_out.stderr)
    );
}

const PROBE_TAG8_BALLOT_SRC: &str = r#"
pub fn probe_tag8_ballot(
    slots: &[u32; 8], mask: &[u32; 1], tag: &[u32; 1], out_mask: &mut [u32; 1],
) {
    let (m_val, t_val) = (mask[0], tag[0]);
    let mut bits = 0u32;
    for k in 0..8usize {
        bits |= (((slots[k] & m_val) == t_val) as u32) << k;
    }
    out_mask[0] = bits;
}
"#;

const MATCH_EQ32_LEN_SRC: &str = r#"
pub fn match_eq32_len(a: &[u8; 32], b: &[u8; 32], out_len: &mut [u32; 1]) {
    let mut eq_mask = 0u32;
    for k in 0..32usize {
        eq_mask |= ((a[k] == b[k]) as u32) << k;
    }
    let diff = ((!eq_mask) as u64) | (1u64 << 32);
    out_len[0] = diff.trailing_zeros() as u32;
}
"#;

fn disassemble_elf_intel(tag: &str, elf_bytes: &[u8]) -> String {
    let p = std::env::temp_dir().join(format!("zero_cc_obj_{tag}_{}.o", std::process::id()));
    std::fs::write(&p, elf_bytes).expect("write elf object");
    let out = Command::new("objdump")
        .args(["-d", "-M", "intel"])
        .arg(&p)
        .output()
        .expect("invoke objdump");
    let _ = std::fs::remove_file(&p);
    assert!(out.status.success(), "objdump failed on {tag}");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[cfg(target_arch = "x86_64")]
fn run_standalone_exec_bytes(tag: &str, elf_bytes: &[u8]) -> Vec<u8> {
    use std::os::unix::fs::PermissionsExt;
    let p = std::env::temp_dir().join(format!("zero_cc_exec_{tag}_{}.bin", std::process::id()));
    std::fs::write(&p, elf_bytes).expect("write standalone elf");
    let mut perms = std::fs::metadata(&p).expect("stat elf").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&p, perms).expect("chmod elf");
    let out = Command::new(&p).output().expect("run standalone elf");
    let _ = std::fs::remove_file(&p);
    let exp_exit = i32::from(out.stdout.iter().fold(0u8, |a, &b| a.wrapping_add(b)) & 0x7F);
    assert_eq!(out.status.code(), Some(exp_exit), "standalone {tag} exit mismatch: {:?}", out.status);
    out.stdout
}

#[cfg(target_arch = "x86_64")]
fn decode_u32_le(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "expected 4-byte aligned u32 output, got {}", bytes.len());
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn falsifier_e_horizontal_ballot8_and_eq32_avx2_putget_and_exec() {
    let cpu = profile_by_name("zen2_rome");
    let combined_src = format!("{PROBE_TAG8_BALLOT_SRC}\n{MATCH_EQ32_LEN_SRC}");

    // (a) Catalyze lens PutGet + bit_exact + zero_spills + NTF1 airlock + rustc -D warnings -D unused-parens
    let rep = catalyze_rust_source("horiz_contractions.rs", &combined_src, &cpu)
        .expect("catalyze horizontal contraction kernels");
    assert_eq!(rep.kernels.len(), 2, "blockers={:?}", rep.blockers);
    assert_eq!(rep.blockers.len(), 0, "unexpected blockers: {:?}", rep.blockers);

    let mut emitted = String::from("#![deny(warnings, unused_parens)]\n");
    for row in &rep.kernels {
        assert!(row.zero_spills, "spills on {}", row.fn_name);
        assert!(row.putget_ok, "PutGet failed on {}: {}", row.fn_name, row.optimized_rust);
        assert!(row.bit_exact, "bit_exact failed on {}", row.fn_name);
        assert!(
            verify_ntf1_airlock(&row.ntf1_spec).is_ok(),
            "NTF1 airlock failed on {}: {:?}",
            row.fn_name,
            verify_ntf1_airlock(&row.ntf1_spec)
        );
        emitted.push_str(&row.optimized_rust);
        emitted.push('\n');
    }
    let rc_out = check_rustc_no_unused_parens("horiz_e", &emitted);
    assert!(
        rc_out.status.success(),
        "emitted horizontal Rust failed rustc:\n{}\n--- CODE ---\n{}",
        String::from_utf8_lossy(&rc_out.stderr),
        emitted
    );

    // (b) Direct x86_64 ELF64: HorizontalI32x8 vector mode + exact AVX2 ISA mnemonics via objdump
    let probe_k = parse_rust_kernel(PROBE_TAG8_BALLOT_SRC).expect("parse probe_tag8_ballot");
    let probe_obj = compile_kernel_direct_for_profile(&probe_k, &cpu, TargetIsa::X86_64)
        .expect("compile probe_tag8_ballot");
    verify_elf64_object(&probe_obj.elf_bytes).expect("verify probe_tag8_ballot elf");
    assert_ne!(probe_obj.vector_mode, X86VectorMode::ScalarFallback);
    assert_eq!(probe_obj.vector_mode, X86VectorMode::HorizontalI32x8);
    assert!(probe_obj.zero_spills);
    let probe_asm = disassemble_elf_intel("probe_tag8_ballot", &probe_obj.elf_bytes);
    assert!(!probe_asm.contains("(bad)"), "invalid opcode in probe_tag8_ballot:\n{probe_asm}");
    for mnemonic in ["vpbroadcastd", "vpcmpeqd", "vmovmskps"] {
        assert!(
            probe_asm.contains(mnemonic),
            "probe_tag8_ballot missing {mnemonic}:\n{probe_asm}"
        );
    }

    let eq32_k = parse_rust_kernel(MATCH_EQ32_LEN_SRC).expect("parse match_eq32_len");
    let eq32_obj = compile_kernel_direct_for_profile(&eq32_k, &cpu, TargetIsa::X86_64)
        .expect("compile match_eq32_len");
    verify_elf64_object(&eq32_obj.elf_bytes).expect("verify match_eq32_len elf");
    assert_ne!(eq32_obj.vector_mode, X86VectorMode::ScalarFallback);
    assert_eq!(eq32_obj.vector_mode, X86VectorMode::HorizontalI32x8);
    assert!(eq32_obj.zero_spills);
    let eq32_asm = disassemble_elf_intel("match_eq32_len", &eq32_obj.elf_bytes);
    assert!(!eq32_asm.contains("(bad)"), "invalid opcode in match_eq32_len:\n{eq32_asm}");
    for mnemonic in ["vpcmpeqb", "vpmovmskb", "tzcnt"] {
        assert!(
            eq32_asm.contains(mnemonic),
            "match_eq32_len missing {mnemonic}:\n{eq32_asm}"
        );
    }

    // (c) Live ET_EXEC execution across adversarial blocks + assert_ne! mutated counterfactuals
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        let budget = RegBudget::default();

        // 10 adversarial blocks for probe_tag8_ballot: 0 hits, single-lane 0..7, all-8 (0xFF)
        let probe_blocks = 10usize;
        let mut slots = Vec::with_capacity(probe_blocks * 8);
        let mut masks = Vec::with_capacity(probe_blocks);
        let mut tags = Vec::with_capacity(probe_blocks);
        let mut exp_masks = Vec::with_capacity(probe_blocks);
        for blk in 0..probe_blocks {
            let (m_val, t_val): (u32, u32) = if blk % 2 == 0 {
                (0xFFFF_0000, 0xDEAD_0000)
            } else {
                (0x8000_FFFF, 0x8000_BEEF)
            };
            masks.push(i64::from(m_val));
            tags.push(i64::from(t_val));
            let expected: u32 = match blk {
                0 => 0x00,
                1..=8 => 1u32 << (blk - 1),
                _ => 0xFF,
            };
            exp_masks.push(expected);
            for lane in 0..8usize {
                let hit = ((expected >> lane) & 1) != 0;
                let payload = if blk % 2 == 0 {
                    (lane as u32 * 0x1111 + blk as u32) & 0xFFFF
                } else {
                    ((lane as u32 + 1) << 16) & 0x7FFF_0000
                };
                let val = if hit { t_val | payload } else { (t_val ^ m_val) | payload };
                slots.push(i64::from(val));
            }
        }
        let p_out = vec![0i64; probe_blocks];
        let p_exec = compile_standalone_elf_exec(
            &probe_k,
            budget,
            TargetIsa::X86_64,
            &[&slots, &masks, &tags, &p_out],
        )
        .expect("standalone probe_tag8_ballot");
        verify_elf64_executable(&p_exec.elf_bytes).expect("verify probe_tag8_ballot exec");
        let p_got = run_standalone_exec_bytes("probe_tag8_ballot", &p_exec.elf_bytes);
        let (p_ck, p_len) = eval_primary_output_checksum(
            &probe_k,
            &[slots.clone(), masks.clone(), tags.clone(), p_out.clone()],
            probe_blocks,
        )
        .expect("ref probe_tag8_ballot");
        assert_eq!(p_got.len(), p_len);
        assert_eq!(fnv1a64(&p_got), p_ck);
        assert_eq!(decode_u32_le(&p_got), exp_masks);

        let mut slots_mut = slots.clone();
        slots_mut[0] = i64::from(0xDEAD_0042u32);
        let p_mut_exec = compile_standalone_elf_exec(
            &probe_k,
            budget,
            TargetIsa::X86_64,
            &[&slots_mut, &masks, &tags, &p_out],
        )
        .expect("standalone probe_tag8_ballot mutated");
        let p_mut_got = run_standalone_exec_bytes("probe_tag8_ballot_mut", &p_mut_exec.elf_bytes);
        let (p_mut_ck, _) = eval_primary_output_checksum(
            &probe_k,
            &[slots_mut, masks, tags, p_out],
            probe_blocks,
        )
        .expect("ref probe_tag8_ballot mutated");
        assert_ne!(p_mut_ck, p_ck, "mutated probe_tag8_ballot checksum must change");
        assert_ne!(p_mut_got, p_got, "mutated probe_tag8_ballot live output must change");
        assert_eq!(fnv1a64(&p_mut_got), p_mut_ck);
        assert_eq!(decode_u32_le(&p_mut_got)[0], 1);

        // 33 adversarial blocks for match_eq32_len: 0-byte mismatch, 1..=31 partial, all-32-equal (32)
        let eq_blocks = 33usize;
        let mut a_buf = Vec::with_capacity(eq_blocks * 32);
        let mut b_buf = Vec::with_capacity(eq_blocks * 32);
        let mut exp_lens = Vec::with_capacity(eq_blocks);
        for blk in 0..eq_blocks {
            exp_lens.push(blk as u32);
            for j in 0..32usize {
                let av = ((blk * 13 + j * 7 + 5) & 0xFF) as i64;
                let mut bv = av;
                if blk < 32 && j == blk {
                    bv ^= 0x5A;
                } else if blk < 30 && blk % 2 == 1 && j == 31 {
                    bv ^= 0x01;
                }
                a_buf.push(av);
                b_buf.push(bv);
            }
        }
        let eq_out = vec![0i64; eq_blocks];
        let eq_exec = compile_standalone_elf_exec(
            &eq32_k,
            budget,
            TargetIsa::X86_64,
            &[&a_buf, &b_buf, &eq_out],
        )
        .expect("standalone match_eq32_len");
        verify_elf64_executable(&eq_exec.elf_bytes).expect("verify match_eq32_len exec");
        let eq_got = run_standalone_exec_bytes("match_eq32_len", &eq_exec.elf_bytes);
        let (eq_ck, eq_len) = eval_primary_output_checksum(
            &eq32_k,
            &[a_buf.clone(), b_buf.clone(), eq_out.clone()],
            eq_blocks,
        )
        .expect("ref match_eq32_len");
        assert_eq!(eq_got.len(), eq_len);
        assert_eq!(fnv1a64(&eq_got), eq_ck);
        assert_eq!(decode_u32_le(&eq_got), exp_lens);

        let mut b_mut = b_buf.clone();
        b_mut[32 * 32 + 31] ^= 0x01;
        let eq_mut_exec = compile_standalone_elf_exec(
            &eq32_k,
            budget,
            TargetIsa::X86_64,
            &[&a_buf, &b_mut, &eq_out],
        )
        .expect("standalone match_eq32_len mutated");
        let eq_mut_got = run_standalone_exec_bytes("match_eq32_len_mut", &eq_mut_exec.elf_bytes);
        let (eq_mut_ck, _) = eval_primary_output_checksum(
            &eq32_k,
            &[a_buf, b_mut, eq_out],
            eq_blocks,
        )
        .expect("ref match_eq32_len mutated");
        assert_ne!(eq_mut_ck, eq_ck, "mutated match_eq32_len checksum must change");
        assert_ne!(eq_mut_got, eq_got, "mutated match_eq32_len live output must change");
        assert_eq!(fnv1a64(&eq_mut_got), eq_mut_ck);
        assert_eq!(decode_u32_le(&eq_mut_got)[32], 31);
    }
}

#[test]
fn falsifier_f_div_by_zero_non_aborting_and_json_contract() {
    let sibling_kernels = concat!(
        "pub fn lane_add8(a: &[i64; 8], b: &[i64; 8], out: &mut [i64; 8]) {\n",
        "    for k in 0..8usize { out[k] = a[k] + b[k]; }\n",
        "}\n\n",
        "pub fn lane_xor8(a: &[u64; 8], b: &[u64; 8], out: &mut [u64; 8]) {\n",
        "    for k in 0..8usize { out[k] = a[k] ^ b[k]; }\n",
        "}\n",
    );
    let with_div_blocker = format!(
        "{sibling_kernels}\n\
         pub fn stride_mod(pos: usize, stride: usize) -> u8 {{\n\
             if stride < 2 {{ 0 }} else {{ (pos % stride) as u8 }}\n\
         }}\n"
    );

    let pid = std::process::id();
    let p_blocked = std::env::temp_dir().join(format!("zero_cc_div_blocker_{pid}.rs"));
    let p_clean = std::env::temp_dir().join(format!("zero_cc_div_clean_{pid}.rs"));
    std::fs::write(&p_blocked, &with_div_blocker).expect("write blocked rs");
    std::fs::write(&p_clean, sibling_kernels).expect("write clean rs");

    let bin = env!("CARGO_BIN_EXE_zero-cc");
    let out_b = Command::new(bin)
        .arg(&p_blocked)
        .args(["--cpu", "zen2_rome", "--format", "json"])
        .output()
        .expect("run zero-cc --format json with DivByZero");
    let out_c = Command::new(bin)
        .arg(&p_clean)
        .args(["--cpu", "zen2_rome", "--format", "json"])
        .output()
        .expect("run zero-cc --format json clean counterfactual");

    let direct_rep = catalyze_crate(&p_blocked, "zen2_rome").expect("catalyze_crate direct");
    let _ = std::fs::remove_file(&p_blocked);
    let _ = std::fs::remove_file(&p_clean);

    assert!(
        out_b.status.success(),
        "DivByZero must NOT abort zero-cc: stderr={}",
        String::from_utf8_lossy(&out_b.stderr)
    );
    assert!(
        out_c.status.success(),
        "clean counterfactual failed: stderr={}",
        String::from_utf8_lossy(&out_c.stderr)
    );

    let raw_b = String::from_utf8_lossy(&out_b.stdout);
    let raw_c = String::from_utf8_lossy(&out_c.stdout);
    assert!(raw_b.trim_start().starts_with('{'), "stdout must be pure JSON: {raw_b}");
    let rep_b = parse_catalyze_json(&raw_b).expect("parse blocked JSON");
    let rep_c = parse_catalyze_json(&raw_c).expect("parse clean JSON");

    assert_eq!(rep_b.schema, CATALYZE_SCHEMA_V1);
    assert_eq!(rep_b.summary.compiled_count, 2);
    assert_eq!(rep_b.summary.blocker_count, 1);
    assert_eq!(rep_b.summary.total_fns, 3);
    assert_eq!(rep_b.summary.lowering_mass_permille, 666);
    assert_eq!(direct_rep.summary, rep_b.summary);
    assert_eq!(direct_rep.blockers, rep_b.blockers);

    let blk = rep_b
        .blockers
        .iter()
        .find(|b| b.fn_name == "stride_mod")
        .expect("stride_mod must be recorded in blockers");
    assert_eq!(blk.error_kind, BlockerErrorKind::DivByZero);

    for k in &rep_b.compiled {
        assert!(k.et_exec_cycles > 0, "compiled kernel {} must have et_exec_cycles > 0", k.fn_name);
        assert_eq!(k.spill_count, 0);
        assert!(k.reg_pressure.max_gprs > 0 && k.reg_pressure.max_vecs > 0);
    }

    // Counterfactual assert_ne! knockout: removing stride_mod drops blockers and lifts lowering mass.
    assert_ne!(rep_b.summary.blocker_count, rep_c.summary.blocker_count);
    assert_ne!(rep_b.summary.lowering_mass_permille, rep_c.summary.lowering_mass_permille);
    assert_eq!(rep_c.summary.blocker_count, 0);
    assert_eq!(rep_c.summary.lowering_mass_permille, 1000);

    // Fail-closed JSON schema and accounting tamper checks.
    let canon = format_catalyze_json(&rep_b);
    assert!(canon.is_ascii());
    assert!(parse_catalyze_json(&canon).is_ok());
    assert!(parse_catalyze_json(&canon.replace(CATALYZE_SCHEMA_V1, "wrong_schema")).is_err());
    assert!(parse_catalyze_json(&canon.replace("DivByZero", "UnknownKind")).is_err());
    let bad_mass = canon.replace("\"lowering_mass_permille\": 666", "\"lowering_mass_permille\": 999");
    assert!(parse_catalyze_json(&bad_mass).is_err());
}
