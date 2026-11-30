#![forbid(unsafe_code)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero_cc::{
    all_supported_cpu_specs, bootstrap_spec_for_profile, compile_kernel_direct_for_profile,
    compile_kernel_wasm, compile_standalone_elf_exec, emit_spec_rust, eval_primary_output_checksum,
    find_cpu_profile, fnv1a64, parse_rust_pipeline, spec_entry_fn_name, verify_elf64_executable,
    verify_elf64_object, verify_ntf1_airlock, verify_wasm_module, CpuProfile, ElemTy, Kernel,
    KernelSpec, RegBudget, SimdTier, TargetIsa, WasmVectorMode, EM_AARCH64, EM_X86_64,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("zcc_multi_laws_{pid}_{seq}_{tag}.{ext}"))
}

fn load_specs() -> Vec<CpuProfile> {
    let specs = all_supported_cpu_specs().expect("load all 13 supported cpu specs");
    assert_eq!(specs.len(), 13, "expected exactly 13 supported CPU profiles");
    specs
}

fn by_name<'a>(specs: &'a [CpuProfile], name: &str) -> &'a CpuProfile {
    find_cpu_profile(specs, name).unwrap_or_else(|| panic!("missing cpu profile {name}"))
}

fn kernel_from_spec(spec: &KernelSpec, profile: &CpuProfile) -> Kernel {
    let r1 = emit_spec_rust(spec, profile).expect("emit R1 spec rust");
    let entry = spec_entry_fn_name(spec, profile);
    parse_rust_pipeline(&r1, &entry)
        .unwrap_or_else(|e| panic!("parse R1 {entry} for {}: {e:?}", profile.name))
}

fn check_rustc_zero_warnings(tag: &str, src: &str) {
    let rs_path = temp_path(tag, "rs");
    let rlib_path = temp_path(tag, "rlib");
    fs::write(&rs_path, src).expect("write temp rust source");
    let out = Command::new("rustc")
        .args(["--edition", "2021", "--crate-type", "lib", "-D", "warnings", "-D", "unused-parens"])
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

fn disasm_x86_obj(tag: &str, elf_bytes: &[u8]) -> String {
    let sum = verify_elf64_object(elf_bytes).expect("verify x86_64 ELF64 object");
    assert_eq!(sum.machine, EM_X86_64);
    assert!(sum.text_size > 0);
    let obj_path = temp_path(tag, "o");
    fs::write(&obj_path, elf_bytes).expect("write temp ELF object");
    let out = Command::new("objdump")
        .args(["-d", "-M", "intel"])
        .arg(&obj_path)
        .output()
        .expect("run objdump -d -M intel");
    let _ = fs::remove_file(&obj_path);
    assert!(
        out.status.success(),
        "objdump failed on {tag}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).to_ascii_lowercase()
}

fn run_et_exec(tag: &str, elf_bytes: &[u8]) -> Vec<u8> {
    use std::io::Write;
    let sum = verify_elf64_executable(elf_bytes).expect("verify ELF64 executable");
    assert_eq!(sum.machine, EM_X86_64);
    let exe_path = temp_path(tag, "bin");
    {
        let mut f = fs::File::create(&exe_path).expect("create temp ET_EXEC");
        f.write_all(elf_bytes).expect("write temp ET_EXEC");
        f.sync_data().expect("sync temp ET_EXEC");
    }
    fs::set_permissions(&exe_path, fs::Permissions::from_mode(0o755)).expect("chmod +x");
    let mut out_opt = None;
    for _ in 0..16 {
        match Command::new(&exe_path).output() {
            Ok(o) => { out_opt = Some(o); break; }
            Err(e) if e.raw_os_error() == Some(26) => std::thread::sleep(std::time::Duration::from_millis(2)),
            Err(e) => panic!("execute ET_EXEC binary: {e:?}"),
        }
    }
    let _ = fs::remove_file(&exe_path);
    let out = out_opt.expect("ET_EXEC remained ETXTBSY");
    let expected_exit = i32::from(out.stdout.iter().fold(0u8, |a, &b| a.wrapping_add(b)) & 0x7F);
    assert_eq!(
        out.status.code(),
        Some(expected_exit),
        "ET_EXEC {tag} exit mismatch (got {:?}, expected {expected_exit}): {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

fn build_ballot_cases(lanes: usize) -> (Vec<Vec<i64>>, Vec<u32>) {
    let mask_val: u32 = 0x00FF_00FF;
    let tag_val: u32 = 0x00A5_005A;
    let non_match: u32 = 0x00A5_005B;
    let mut blocks_slots = Vec::new();
    let mut blocks_mask = Vec::new();
    let mut blocks_tag = Vec::new();
    let mut blocks_out = Vec::new();
    let mut expected = Vec::new();

    // Case 0: no match, Case 1: all match, Cases 2..2+lanes: single-lane match,
    // Case 2+lanes: alternating even lanes, Case 3+lanes: alternating odd lanes.
    let total_cases = lanes + 4;
    for c in 0..total_cases {
        let mut exp_mask = 0u32;
        for k in 0..lanes {
            let hit = match c {
                0 => false,
                1 => true,
                n if n < lanes + 2 => k == (n - 2),
                n if n == lanes + 2 => k % 2 == 0,
                _ => k % 2 == 1,
            };
            let hi_noise = ((c as u32).wrapping_mul(17) ^ (k as u32).wrapping_mul(31)) & 0xFF;
            let raw = if hit {
                tag_val | (hi_noise << 24) | ((hi_noise ^ 0x3C) << 8)
            } else {
                non_match | (hi_noise << 24)
            };
            blocks_slots.push(raw as i64);
            if (raw & mask_val) == tag_val {
                exp_mask |= 1u32 << k;
            }
        }
        blocks_mask.push(mask_val as i64);
        blocks_tag.push(tag_val as i64);
        blocks_out.push(0i64);
        expected.push(exp_mask);
    }
    (vec![blocks_slots, blocks_mask, blocks_tag, blocks_out], expected)
}

fn build_lce_cases(lanes: usize) -> (Vec<Vec<i64>>, Vec<u32>) {
    let mut blocks_a = Vec::new();
    let mut blocks_b = Vec::new();
    let mut blocks_out = Vec::new();
    let mut expected = Vec::new();

    // Cover EVERY mismatch position 0..=lanes (lanes = full match).
    for mismatch in 0..=lanes {
        for k in 0..lanes {
            let va = ((mismatch.wrapping_mul(7) + k.wrapping_mul(13) + 5) & 0xFF) as u8;
            let vb = if k == mismatch { va ^ 0x01 } else { va };
            blocks_a.push(va as i64);
            blocks_b.push(vb as i64);
        }
        blocks_out.push(0i64);
        expected.push(mismatch as u32);
    }
    (vec![blocks_a, blocks_b, blocks_out], expected)
}

fn unpack_u32_le(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "expected 4-byte aligned u32 output");
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn verify_live_et_exec(tag: &str, k: &Kernel, profile: &CpuProfile, inputs: &[Vec<i64>], exp: &[u32]) {
    let refs: Vec<&[i64]> = inputs.iter().map(Vec::as_slice).collect();
    let exec = compile_standalone_elf_exec(k, profile.reg_budget(), TargetIsa::X86_64, &refs)
        .unwrap_or_else(|e| panic!("compile ET_EXEC {tag}: {e:?}"));
    assert!(exec.zero_spills, "ET_EXEC {tag} must be zero-spill");
    let raw = run_et_exec(tag, &exec.elf_bytes);
    let (exp_ck, exp_len) = eval_primary_output_checksum(k, inputs, exp.len()).expect("scalar ref");
    assert_eq!(raw.len(), exp_len, "output byte length mismatch on {tag}");
    assert_eq!(fnv1a64(&raw), exp_ck, "checksum mismatch on {tag}");
    let got = unpack_u32_le(&raw);
    assert_eq!(got, exp, "exact u32 vector parity mismatch on {tag}");
}

fn pack_buf_bytes(elem: ElemTy, vals: &[i64]) -> Vec<u8> {
    let width = match elem {
        ElemTy::U8 => 1,
        ElemTy::U16 | ElemTy::I16 => 2,
        ElemTy::U32 | ElemTy::I32 | ElemTy::F32 => 4,
        ElemTy::U64 | ElemTy::I64 => 8,
    };
    let mut out = Vec::with_capacity(vals.len() * width);
    for &v in vals {
        match elem {
            ElemTy::U8 => out.push((v & 0xFF) as u8),
            ElemTy::U16 | ElemTy::I16 => out.extend_from_slice(&(v as u16).to_le_bytes()),
            ElemTy::U32 | ElemTy::I32 | ElemTy::F32 => {
                out.extend_from_slice(&(v as u32).to_le_bytes());
            }
            ElemTy::U64 | ElemTy::I64 => out.extend_from_slice(&(v as u64).to_le_bytes()),
        }
    }
    out
}

fn verify_wasm_node_live(tag: &str, k: &Kernel, inputs: &[Vec<i64>], exp: &[u32]) {
    let budget = RegBudget { max_gprs: 32, max_vecs: 160 };
    let cw = compile_kernel_wasm(k, budget)
        .unwrap_or_else(|e| panic!("compile_kernel_wasm {tag}: {e:?}"));
    assert_eq!(
        cw.vector_mode,
        WasmVectorMode::HorizontalI32x4,
        "expected HorizontalI32x4 on {tag}, got {:?}",
        cw.vector_mode
    );
    assert!(cw.summary.has_simd128, "{tag} must emit WASM SIMD128");
    assert!(cw.summary.simd_insns > 0, "{tag} must execute SIMD128 instructions");
    verify_wasm_module(&cw.wasm_bytes)
        .unwrap_or_else(|e| panic!("verify_wasm_module {tag}: {e:?}"));

    let wasm_path = temp_path(tag, "wasm");
    fs::write(&wasm_path, &cw.wasm_bytes).expect("write temp wasm");
    let mut buf_paths = Vec::with_capacity(k.bufs.len());
    let mut stride_list = Vec::with_capacity(k.bufs.len());
    for (idx, b) in k.bufs.iter().enumerate() {
        let p = temp_path(&format!("{tag}_b{idx}"), "bin");
        fs::write(&p, pack_buf_bytes(b.elem_ty, &inputs[idx])).expect("write wasm input buf");
        buf_paths.push(p);
        stride_list.push(b.block_bytes());
    }
    let out_idx = k.bufs.len() - 1;
    let n_blocks = exp.len();
    let paths_json: Vec<String> = buf_paths
        .iter()
        .map(|p| format!("{:?}", p.to_string_lossy()))
        .collect();
    let strides_json: Vec<String> = stride_list.iter().map(|s| s.to_string()).collect();

    let script = format!(
        r#"
const fs = require('fs');
(async () => {{
  const wasmBytes = fs.readFileSync({wasm_p:?});
  const {{ instance }} = await WebAssembly.instantiate(wasmBytes, {{}});
  const mem = instance.exports.memory;
  const singleFn = instance.exports[{ksym:?}];
  const batchFn = instance.exports[{bsym:?}];
  const paths = [{paths}];
  const strides = [{strides}];
  const raws = paths.map(p => fs.readFileSync(p));
  let off = 64;
  const ptrs = [];
  for (let i = 0; i < raws.length; i++) {{
    off = (off + 15) & ~15;
    ptrs.push(off);
    off += raws[i].length + 64;
  }}
  const need = Math.ceil(off / 65536);
  const cur = mem.buffer.byteLength / 65536;
  if (need > cur) mem.grow(need - cur);
  const view = new Uint8Array(mem.buffer);
  for (let i = 0; i < raws.length; i++) view.set(raws[i], ptrs[i]);
  const outIdx = {out_idx};
  const n = {n_blocks};
  const singleRes = [];
  for (let b = 0; b < n; b++) {{
    const args = ptrs.map((p, i) => p + b * strides[i]);
    singleFn(...args);
    const dv = new DataView(mem.buffer, ptrs[outIdx] + b * strides[outIdx], 4);
    singleRes.push(dv.getUint32(0, true));
  }}
  view.fill(0, ptrs[outIdx], ptrs[outIdx] + n * strides[outIdx]);
  batchFn(...ptrs, n);
  const batchRes = [];
  for (let b = 0; b < n; b++) {{
    const dv = new DataView(mem.buffer, ptrs[outIdx] + b * strides[outIdx], 4);
    batchRes.push(dv.getUint32(0, true));
  }}
  process.stdout.write(JSON.stringify({{ singleRes, batchRes }}));
}})().catch(e => {{ console.error(e); process.exit(1); }});
"#,
        wasm_p = wasm_path.to_string_lossy(),
        ksym = cw.kernel_sym,
        bsym = cw.batch_sym,
        paths = paths_json.join(","),
        strides = strides_json.join(","),
        out_idx = out_idx,
        n_blocks = n_blocks,
    );

    let out = Command::new("node")
        .args(["-e", &script])
        .output()
        .expect("run node v22 wasm harness");
    let _ = fs::remove_file(&wasm_path);
    for p in buf_paths {
        let _ = fs::remove_file(p);
    }
    assert!(
        out.status.success(),
        "node wasm execution failed on {tag}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let exp_arr: String = exp.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
    let exp_json = format!("{{\"singleRes\":[{exp_arr}],\"batchRes\":[{exp_arr}]}}");
    assert_eq!(stdout.trim(), exp_json, "Node WASM SIMD128 parity mismatch on {tag}");
}

#[test]
fn law1_all_13_cpus_fixed_point_self_gen_and_rustc_zero_warn() {
    let specs = load_specs();
    let kernel_specs = [
        KernelSpec::MaskedEqBallot { name: "probe_tag".to_string(), elem_ty: ElemTy::U32 },
        KernelSpec::PrefixEqLen { name: "prefix_lce".to_string(), elem_ty: ElemTy::U8 },
        KernelSpec::AffineMap {
            name: "affine_mix".to_string(),
            elem_ty: ElemTy::U32,
            mul: 3,
            add: 7,
            mask: 0xFFFF,
        },
    ];

    let rustc_tiers = [
        "zen1_naples",
        "zen2_rome",
        "zen4_genoa",
        "zen5_turin",
        "arm_neoverse_v2",
        "wasm32_simd128",
    ];

    let mut total_verified = 0usize;
    for profile in &specs {
        for spec in &kernel_specs {
            let art = bootstrap_spec_for_profile(spec, profile)
                .unwrap_or_else(|e| panic!("bootstrap {} failed: {e:?}", profile.name));
            assert_eq!(art.profile, profile.name);
            assert_eq!(art.simd, profile.simd);
            assert!(art.fixed_point_ok, "fixed point failed on {} {:?}", profile.name, spec);
            assert!(art.zero_spills, "zero_spills failed on {} {:?}", profile.name, spec);
            assert!(art.live_cost_r2.total_latency <= art.live_cost_r1.total_latency);
            let canon = verify_ntf1_airlock(&art.ntf1_spec)
                .unwrap_or_else(|e| panic!("NTF1 airlock failed on {}: {e:?}", profile.name));
            assert_eq!(canon, art.ntf1_spec);
            let entry = spec_entry_fn_name(spec, profile);
            assert!(art.bootstrap_rust.contains(&entry));
            assert!(art.self_emitted_rust.contains(&entry));
            if rustc_tiers.contains(&profile.name.as_str()) {
                let tag_r1 = format!("{}_{}_r1", profile.name, entry);
                let tag_r2 = format!("{}_{}_r2", profile.name, entry);
                check_rustc_zero_warnings(&tag_r1, &art.bootstrap_rust);
                check_rustc_zero_warnings(&tag_r2, &art.self_emitted_rust);
            }
            total_verified += 1;
        }
    }
    assert_eq!(total_verified, 39, "must certify all 13 CPUs x 3 specs = 39 artifacts");

    // Counterfactual lane geometry & emitted machine code knockout: zen1 != zen2 != zen5.
    let zen1 = by_name(&specs, "zen1_naples");
    let zen2 = by_name(&specs, "zen2_rome");
    let zen5 = by_name(&specs, "zen5_turin");

    let ballot = &kernel_specs[0];
    let lce = &kernel_specs[1];

    let b1 = bootstrap_spec_for_profile(ballot, zen1).expect("zen1 ballot");
    let b2 = bootstrap_spec_for_profile(ballot, zen2).expect("zen2 ballot");
    let b5 = bootstrap_spec_for_profile(ballot, zen5).expect("zen5 ballot");
    assert_eq!((b1.lanes, b2.lanes, b5.lanes), (4, 8, 16));
    assert_ne!(b1.lanes, b2.lanes);
    assert_ne!(b2.lanes, b5.lanes);
    assert_ne!(b1.bootstrap_rust, b2.bootstrap_rust);
    assert_ne!(b2.bootstrap_rust, b5.bootstrap_rust);

    let l1 = bootstrap_spec_for_profile(lce, zen1).expect("zen1 lce");
    let l2 = bootstrap_spec_for_profile(lce, zen2).expect("zen2 lce");
    let l5 = bootstrap_spec_for_profile(lce, zen5).expect("zen5 lce");
    assert_eq!((l1.lanes, l2.lanes, l5.lanes), (16, 32, 64));
    assert_ne!(l1.lanes, l2.lanes);
    assert_ne!(l2.lanes, l5.lanes);

    let obj1 = compile_kernel_direct_for_profile(&kernel_from_spec(ballot, zen1), zen1, TargetIsa::X86_64)
        .expect("zen1 ballot obj");
    let obj2 = compile_kernel_direct_for_profile(&kernel_from_spec(ballot, zen2), zen2, TargetIsa::X86_64)
        .expect("zen2 ballot obj");
    let obj5 = compile_kernel_direct_for_profile(&kernel_from_spec(ballot, zen5), zen5, TargetIsa::X86_64)
        .expect("zen5 ballot obj");
    assert_ne!(obj1.code_bytes, obj2.code_bytes);
    assert_ne!(obj2.code_bytes, obj5.code_bytes);
    assert_ne!(obj1.code_bytes, obj5.code_bytes);
}

#[test]
fn law2_six_simd_tiers_disasm_and_live_execution_parity() {
    let specs = load_specs();
    let ballot_spec = KernelSpec::MaskedEqBallot { name: "probe_tag".to_string(), elem_ty: ElemTy::U32 };
    let lce_spec = KernelSpec::PrefixEqLen { name: "prefix_lce".to_string(), elem_ty: ElemTy::U8 };
    let affine_spec = KernelSpec::AffineMap {
        name: "affine_mix".to_string(),
        elem_ty: ElemTy::U32,
        mul: 5,
        add: 11,
        mask: 0xFFFF,
    };

    // Tier 1: Avx2Split128 (zen1_naples) -- pure XMM (0 ymm/zmm) + live ET_EXEC parity.
    let zen1 = by_name(&specs, "zen1_naples");
    assert_eq!(zen1.simd, SimdTier::Avx2Split128);
    let k_b4 = kernel_from_spec(&ballot_spec, zen1);
    let obj_b4 = compile_kernel_direct_for_profile(&k_b4, zen1, TargetIsa::X86_64).expect("zen1 b4");
    assert!(obj_b4.zero_spills);
    let asm_b4 = disasm_x86_obj("zen1_b4", &obj_b4.elf_bytes);
    assert!(asm_b4.contains("vmovmskps") && asm_b4.contains("xmm"), "zen1 b4 asm:\n{asm_b4}");
    assert!(!asm_b4.contains("ymm") && !asm_b4.contains("zmm"), "zen1 b4 must not emit ymm/zmm:\n{asm_b4}");
    let (b4_in, b4_exp) = build_ballot_cases(4);
    verify_live_et_exec("zen1_b4", &k_b4, zen1, &b4_in, &b4_exp);

    let k_l16 = kernel_from_spec(&lce_spec, zen1);
    let obj_l16 = compile_kernel_direct_for_profile(&k_l16, zen1, TargetIsa::X86_64).expect("zen1 l16");
    assert!(obj_l16.zero_spills);
    let asm_l16 = disasm_x86_obj("zen1_l16", &obj_l16.elf_bytes);
    assert!(
        asm_l16.contains("vpmovmskb") && asm_l16.contains("xmm") && asm_l16.contains("tzcnt"),
        "zen1 l16 asm:\n{asm_l16}"
    );
    assert!(!asm_l16.contains("ymm") && !asm_l16.contains("zmm"), "zen1 l16 must not emit ymm/zmm:\n{asm_l16}");
    let (l16_in, l16_exp) = build_lce_cases(16);
    verify_live_et_exec("zen1_l16", &k_l16, zen1, &l16_in, &l16_exp);

    // Tier 2: Avx2 (zen2_rome, zen3_milan, intel_skylake_sp) -- YMM + live ET_EXEC parity.
    let (b8_in, b8_exp) = build_ballot_cases(8);
    let (l32_in, l32_exp) = build_lce_cases(32);
    for name in ["zen2_rome", "zen3_milan", "intel_skylake_sp"] {
        let p = by_name(&specs, name);
        assert_eq!(p.simd, SimdTier::Avx2);
        let kb = kernel_from_spec(&ballot_spec, p);
        let ob = compile_kernel_direct_for_profile(&kb, p, TargetIsa::X86_64).expect("avx2 ballot");
        assert!(ob.zero_spills);
        let ab = disasm_x86_obj(&format!("{name}_b8"), &ob.elf_bytes);
        assert!(ab.contains("ymm") && ab.contains("vmovmskps"), "{name} b8 asm:\n{ab}");
        assert!(!ab.contains("zmm"), "{name} b8 must not emit zmm:\n{ab}");

        let kl = kernel_from_spec(&lce_spec, p);
        let ol = compile_kernel_direct_for_profile(&kl, p, TargetIsa::X86_64).expect("avx2 lce");
        assert!(ol.zero_spills);
        let al = disasm_x86_obj(&format!("{name}_l32"), &ol.elf_bytes);
        assert!(al.contains("ymm") && al.contains("vpmovmskb") && al.contains("tzcnt"), "{name} l32:\n{al}");
        assert!(!al.contains("zmm"), "{name} l32 must not emit zmm:\n{al}");

        if name == "zen2_rome" {
            verify_live_et_exec("zen2_b8", &kb, p, &b8_in, &b8_exp);
            verify_live_et_exec("zen2_l32", &kl, p, &l32_in, &l32_exp);
        }
    }

    // Tier 3: Avx512Split256 (zen4_genoa, zen4c_bergamo) -- EVEX YMM vpcmpd/vpcmpb + kmov.
    for name in ["zen4_genoa", "zen4c_bergamo"] {
        let p = by_name(&specs, name);
        assert_eq!(p.simd, SimdTier::Avx512Split256);
        let kb = kernel_from_spec(&ballot_spec, p);
        let ob = compile_kernel_direct_for_profile(&kb, p, TargetIsa::X86_64).expect("zen4 ballot");
        assert!(ob.zero_spills);
        let ab = disasm_x86_obj(&format!("{name}_b8"), &ob.elf_bytes);
        let has_cmpd = ab.contains("vpcmpd") || ab.contains("vpcmpeqd");
        assert!(ab.contains("ymm") && has_cmpd && ab.contains("kmov"), "{name} b8 asm:\n{ab}");
        assert!(!ab.contains("zmm"), "{name} b8 must stay 256b ymm:\n{ab}");

        let kl = kernel_from_spec(&lce_spec, p);
        let ol = compile_kernel_direct_for_profile(&kl, p, TargetIsa::X86_64).expect("zen4 lce");
        assert!(ol.zero_spills);
        let al = disasm_x86_obj(&format!("{name}_l32"), &ol.elf_bytes);
        let has_cmpb = al.contains("vpcmpb") || al.contains("vpcmpeqb");
        assert!(
            al.contains("ymm") && has_cmpb && al.contains("kmov") && al.contains("tzcnt"),
            "{name} l32 asm:\n{al}"
        );
        assert!(!al.contains("zmm"), "{name} l32 must stay 256b ymm:\n{al}");
    }

    // Tier 4: Avx512Native512 (zen5_turin, intel_icelake_sp, intel_sapphire_rapids, intel_granite_rapids).
    for name in ["zen5_turin", "intel_icelake_sp", "intel_sapphire_rapids", "intel_granite_rapids"] {
        let p = by_name(&specs, name);
        assert_eq!(p.simd, SimdTier::Avx512Native512);
        let kb = kernel_from_spec(&ballot_spec, p);
        let ob = compile_kernel_direct_for_profile(&kb, p, TargetIsa::X86_64).expect("512 ballot");
        assert!(ob.zero_spills);
        let ab = disasm_x86_obj(&format!("{name}_b16"), &ob.elf_bytes);
        let has_cmpd = ab.contains("vpcmpd") || ab.contains("vpcmpeqd");
        assert!(ab.contains("zmm") && has_cmpd && ab.contains("kmov"), "{name} b16 asm:\n{ab}");

        let kl = kernel_from_spec(&lce_spec, p);
        let ol = compile_kernel_direct_for_profile(&kl, p, TargetIsa::X86_64).expect("512 lce");
        assert!(ol.zero_spills);
        let al = disasm_x86_obj(&format!("{name}_l64"), &ol.elf_bytes);
        let has_cmpb = al.contains("vpcmpb") || al.contains("vpcmpeqb");
        assert!(
            al.contains("zmm") && has_cmpb && al.contains("kmov") && al.contains("tzcnt"),
            "{name} l64 asm:\n{al}"
        );
    }

    // Tier 5: Neon128 (arm_neoverse_v2, apple_m_neon) -- EM_AARCH64 ELF64 + zero_spills.
    for name in ["arm_neoverse_v2", "apple_m_neon"] {
        let p = by_name(&specs, name);
        assert_eq!(p.simd, SimdTier::Neon128);
        for spec in [&ballot_spec, &lce_spec, &affine_spec] {
            let k = kernel_from_spec(spec, p);
            let obj = compile_kernel_direct_for_profile(&k, p, TargetIsa::Aarch64)
                .unwrap_or_else(|e| panic!("aarch64 compile {name} failed: {e:?}"));
            assert!(obj.zero_spills, "{name} AArch64 must be zero-spill");
            let sum = verify_elf64_object(&obj.elf_bytes).expect("verify EM_AARCH64 ELF64");
            assert_eq!(sum.machine, EM_AARCH64);
            assert!(sum.text_size > 0);
            assert_ne!(obj.code_bytes, obj_b4.code_bytes, "AArch64 code must differ from x86_64");
        }
    }

    // Tier 6: WasmSimd128 (wasm32_simd128) -- live Node v22 parity across 4/8/16 ballot & 16/32/64 LCE.
    let wasm_p = by_name(&specs, "wasm32_simd128");
    assert_eq!(wasm_p.simd, SimdTier::WasmSimd128);
    let zen2 = by_name(&specs, "zen2_rome");
    let zen5 = by_name(&specs, "zen5_turin");
    let (b16_in, b16_exp) = build_ballot_cases(16);
    let (l64_in, l64_exp) = build_lce_cases(64);

    verify_wasm_node_live("wasm_b4", &kernel_from_spec(&ballot_spec, wasm_p), &b4_in, &b4_exp);
    verify_wasm_node_live("wasm_b8", &kernel_from_spec(&ballot_spec, zen2), &b8_in, &b8_exp);
    verify_wasm_node_live("wasm_b16", &kernel_from_spec(&ballot_spec, zen5), &b16_in, &b16_exp);
    verify_wasm_node_live("wasm_l16", &kernel_from_spec(&lce_spec, wasm_p), &l16_in, &l16_exp);
    verify_wasm_node_live("wasm_l32", &kernel_from_spec(&lce_spec, zen2), &l32_in, &l32_exp);
    verify_wasm_node_live("wasm_l64", &kernel_from_spec(&lce_spec, zen5), &l64_in, &l64_exp);
}

#[test]
fn law3_cli_emit_spec_all_cpu_all_smoke() {
    let specs = load_specs();
    let bin = env!("CARGO_BIN_EXE_zero-cc");
    let out = Command::new(bin)
        .args(["--emit-spec", "all", "--cpu", "all"])
        .output()
        .expect("run zero-cc --emit-spec all --cpu all");
    assert!(
        out.status.success(),
        "CLI --emit-spec all --cpu all failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    for profile in &specs {
        assert!(
            combined.contains(&profile.name),
            "CLI output missing profile section for {}",
            profile.name
        );
    }
    assert!(combined.contains("fixed_point=true"), "CLI output missing fixed_point=true");
    assert!(combined.contains("zero_spills=true"), "CLI output missing zero_spills=true");
    assert!(!combined.contains("fixed_point=false"), "CLI reported fixed_point=false");
    assert!(!combined.contains("zero_spills=false"), "CLI reported zero_spills=false");
}
