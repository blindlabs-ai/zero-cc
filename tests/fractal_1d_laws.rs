#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero_cc::{
    all_supported_cpu_specs, ballot_monoid_combine, classify_dual_ballot,
    compile_kernel_direct_for_profile, compile_kernel_wasm, delinearize_z2d_into,
    emit_fractal_1d_for_profile, emit_fractal_1d_module, find_cpu_profile, fold_ballot_tree,
    fold_prefix_tree, fractal_ballot_spec, fractal_cache_slots, fractal_prefix_spec,
    linearize_z2d_into, morton_decode_2d, morton_decode_3d, morton_encode_2d, morton_encode_3d,
    pack_base4_u8, parse_rust_pipeline, pow2_join_u32, pow2_split_u32, prefix_monoid_combine,
    slice_base16_u64, slice_base4_u32, spec_entry_fn_name, split_nibble_u8, subband4_fwd_i32,
    subband4_inv_i32, subband4_prunable, verify_elf64_object, verify_wasm_module, CpuProfile,
    ElemTy, RegBudget, SimdTier, TargetIsa, EM_AARCH64, EM_X86_64,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("zcc_fractal1d_{pid}_{seq}_{tag}.{ext}"))
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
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
fn law1_pow2_split_join_and_fractal_cache_slots() {
    assert_eq!(pow2_split_u32(0), (0, 0));
    assert_eq!(pow2_split_u32(1), (0, 0));
    assert_eq!(pow2_join_u32(0, 0), 1);

    for u in 1u32..=65536u32 {
        let (k, r) = pow2_split_u32(u);
        assert!(r < (1u32 << k), "remainder out of octave for u={u}: k={k} r={r}");
        assert_eq!(pow2_join_u32(k, r), u, "pow2 roundtrip failed for u={u}");
    }

    for k in 0u32..32u32 {
        let pow2 = 1u32 << k;
        for u in [pow2.saturating_sub(1), pow2, pow2.saturating_add(1)] {
            if u == 0 {
                continue;
            }
            let (dk, dr) = pow2_split_u32(u);
            assert!(dr < (1u32 << dk), "octave invariant failed for u={u}");
            assert_eq!(pow2_join_u32(dk, dr), u, "boundary roundtrip failed for u={u}");
        }
    }
    let (k_max, r_max) = pow2_split_u32(u32::MAX);
    assert_eq!((k_max, r_max), (31, 0x7FFF_FFFF));
    assert_eq!(pow2_join_u32(k_max, r_max), u32::MAX);

    let mut rng = 0xD1AD_1C00_1234_5678u64;
    for _ in 0..4096 {
        let u = (splitmix64(&mut rng) as u32).max(1);
        let (k, r) = pow2_split_u32(u);
        assert!(r < (1u32 << k));
        assert_eq!(pow2_join_u32(k, r), u);
    }

    // Closed-form half-cache power-of-two slot sizing invariants.
    assert_eq!(fractal_cache_slots(0, 4), 1);
    assert_eq!(fractal_cache_slots(32 * 1024, 0), 1);
    assert_eq!(fractal_cache_slots(4, 4), 1);
    assert_eq!(fractal_cache_slots(32 * 1024, 4), 4096);
    assert_eq!(fractal_cache_slots(48 * 1024, 4), 4096);
    assert_eq!(fractal_cache_slots(64 * 1024, 4), 8192);
    assert_eq!(fractal_cache_slots(128 * 1024, 4), 16384);
    assert_eq!(fractal_cache_slots(512 * 1024, 4), 65536);

    for cache_kib in [16usize, 32, 48, 64, 128, 256, 512, 1024, 2048, 4096] {
        let cache_bytes = cache_kib * 1024;
        for slot_bytes in [1usize, 2, 4, 8, 16, 32, 64] {
            let slots = fractal_cache_slots(cache_bytes, slot_bytes);
            assert!(slots.is_power_of_two(), "slots must be power of two");
            assert!(slots * slot_bytes <= cache_bytes / 2);
            assert!(slots * 2 * slot_bytes > cache_bytes / 2);
        }
    }
}

#[test]
fn law2_morton_2d_3d_bijections_pow2_locality_and_z2d_buffers() {
    // 2D bijection exhaustive small grid + corners + random sweep.
    for x in 0u16..=64 {
        for y in 0u16..=64 {
            let z = morton_encode_2d(x, y);
            assert_eq!(morton_decode_2d(z), (x, y));
        }
    }
    for (x, y) in [(0, 0), (u16::MAX, 0), (0, u16::MAX), (u16::MAX, u16::MAX), (0xAAAA, 0x5555)] {
        let z = morton_encode_2d(x, y);
        assert_eq!(morton_decode_2d(z), (x, y));
    }
    assert_eq!(morton_encode_2d(u16::MAX, u16::MAX), u32::MAX);

    let mut rng = 0x4D4F_5254_4F4E_2D33u64;
    for _ in 0..4096 {
        let z = splitmix64(&mut rng) as u32;
        let (x, y) = morton_decode_2d(z);
        assert_eq!(morton_encode_2d(x, y), z);
    }

    // 3D bijection exhaustive small cube + corners + random 48-bit sweep.
    for x in 0u16..=15 {
        for y in 0u16..=15 {
            for z in 0u16..=15 {
                let code = morton_encode_3d(x, y, z);
                assert_eq!(morton_decode_3d(code), (x, y, z));
            }
        }
    }
    assert_eq!(morton_encode_3d(u16::MAX, u16::MAX, u16::MAX), 0x0000_FFFF_FFFF_FFFF);
    assert_eq!(morton_decode_3d(0x0000_FFFF_FFFF_FFFF), (u16::MAX, u16::MAX, u16::MAX));
    for _ in 0..4096 {
        let code = splitmix64(&mut rng) & 0x0000_FFFF_FFFF_FFFF;
        let (x, y, z) = morton_decode_3d(code);
        assert_eq!(morton_encode_3d(x, y, z), code);
    }

    // Power-of-two cube locality: aligned ||p - q||_inf < 2^r => |Z(p) - Z(q)| < 2^(D*r).
    for r in 1u32..=8 {
        let step = 1u16 << r;
        let mask = step - 1;
        let bound_2d = 1u32 << (2 * r);
        for _ in 0..256 {
            let bx = (splitmix64(&mut rng) as u16) & !mask;
            let by = (splitmix64(&mut rng) as u16) & !mask;
            let px = bx | ((splitmix64(&mut rng) as u16) & mask);
            let py = by | ((splitmix64(&mut rng) as u16) & mask);
            let qx = bx | ((splitmix64(&mut rng) as u16) & mask);
            let qy = by | ((splitmix64(&mut rng) as u16) & mask);
            let dz = morton_encode_2d(px, py).abs_diff(morton_encode_2d(qx, qy));
            assert!(dz < bound_2d, "2D pow2 locality violated at r={r}: dz={dz} >= {bound_2d}");
            // Tight corner bound check.
            let corner_dz = morton_encode_2d(bx, by).abs_diff(morton_encode_2d(bx | mask, by | mask));
            assert_eq!(corner_dz, bound_2d - 1);
        }
    }
    for r in 1u32..=5 {
        let step = 1u16 << r;
        let mask = step - 1;
        let bound_3d = 1u64 << (3 * r);
        for _ in 0..256 {
            let bx = (splitmix64(&mut rng) as u16) & !mask;
            let by = (splitmix64(&mut rng) as u16) & !mask;
            let bz = (splitmix64(&mut rng) as u16) & !mask;
            let px = bx | ((splitmix64(&mut rng) as u16) & mask);
            let py = by | ((splitmix64(&mut rng) as u16) & mask);
            let pz = bz | ((splitmix64(&mut rng) as u16) & mask);
            let qx = bx | ((splitmix64(&mut rng) as u16) & mask);
            let qy = by | ((splitmix64(&mut rng) as u16) & mask);
            let qz = bz | ((splitmix64(&mut rng) as u16) & mask);
            let dz = morton_encode_3d(px, py, pz).abs_diff(morton_encode_3d(qx, qy, qz));
            assert!(dz < bound_3d, "3D pow2 locality violated at r={r}: dz={dz} >= {bound_3d}");
            let corner_dz = morton_encode_3d(bx, by, bz)
                .abs_diff(morton_encode_3d(bx | mask, by | mask, bz | mask));
            assert_eq!(corner_dz, bound_3d - 1);
        }
    }

    // 2D linearization / delinearization roundtrip + exact Z-order placement + fail-closed checks.
    for (w, h) in [(4usize, 4usize), (8, 8), (16, 16), (7, 5), (16, 8), (13, 9)] {
        let n = w * h;
        let src: Vec<u8> = (0..n).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        let mut zbuf = vec![0u8; n];
        let mut restored = vec![0u8; n];
        assert_eq!(linearize_z2d_into(&src, w, h, &mut zbuf).expect("linearize"), n);
        if w == h && w.is_power_of_two() {
            for y in 0..h {
                for x in 0..w {
                    let z = morton_encode_2d(x as u16, y as u16) as usize;
                    assert_eq!(zbuf[z], src[y * w + x]);
                }
            }
        }
        assert_eq!(delinearize_z2d_into(&zbuf, w, h, &mut restored).expect("delinearize"), n);
        assert_eq!(restored, src, "Z2D roundtrip mismatch for {w}x{h}");
    }
    let mut tiny = [0u8; 3];
    assert!(linearize_z2d_into(&[1, 2, 3, 4], 0, 4, &mut [0; 4]).is_err());
    assert!(linearize_z2d_into(&[1, 2, 3, 4], 2, 2, &mut tiny).is_err());
    assert!(delinearize_z2d_into(&[1, 2, 3], 2, 2, &mut [0; 4]).is_err());
}

fn seq_prefix_scan(bits: &[u8]) -> (u32, u32) {
    let mut len = 0u32;
    for &b in bits {
        if b != 0 {
            len += 1;
        } else {
            return (len, 0);
        }
    }
    (len, 1)
}

fn seq_ballot_scan(bits: &[u8]) -> (u64, u32) {
    let mut mask = 0u64;
    for (i, &b) in bits.iter().enumerate() {
        if b != 0 {
            mask |= 1u64 << i;
        }
    }
    (mask, bits.len() as u32)
}

#[test]
fn law3_monoid_associativity_and_tree_fold_equivalence() {
    // Prefix monoid identity & associativity.
    let mut rng = 0xA550_C1A7_104E_0001u64;
    for _ in 0..2048 {
        let a = ((splitmix64(&mut rng) % 1024) as u32, (splitmix64(&mut rng) & 1) as u32);
        let b = ((splitmix64(&mut rng) % 1024) as u32, (splitmix64(&mut rng) & 1) as u32);
        let c = ((splitmix64(&mut rng) % 1024) as u32, (splitmix64(&mut rng) & 1) as u32);
        assert_eq!(prefix_monoid_combine(0, 1, a.0, a.1), a);
        assert_eq!(prefix_monoid_combine(a.0, a.1, 0, 1), a);
        let ab = prefix_monoid_combine(a.0, a.1, b.0, b.1);
        let bc = prefix_monoid_combine(b.0, b.1, c.0, c.1);
        assert_eq!(
            prefix_monoid_combine(ab.0, ab.1, c.0, c.1),
            prefix_monoid_combine(a.0, a.1, bc.0, bc.1),
            "prefix monoid associativity failed"
        );
    }

    // Ballot monoid identity & associativity across total width <= 64.
    for _ in 0..2048 {
        let w1 = (splitmix64(&mut rng) % 22) as u32;
        let w2 = (splitmix64(&mut rng) % 22) as u32;
        let w3 = (splitmix64(&mut rng) % 21) as u32;
        let m1 = splitmix64(&mut rng) & ((1u64 << w1) - 1);
        let m2 = splitmix64(&mut rng) & ((1u64 << w2) - 1);
        let m3 = splitmix64(&mut rng) & ((1u64 << w3) - 1);
        assert_eq!(ballot_monoid_combine(0, 0, m1, w1), (m1, w1));
        assert_eq!(ballot_monoid_combine(m1, w1, 0, 0), (m1, w1));
        let ab = ballot_monoid_combine(m1, w1, m2, w2);
        let bc = ballot_monoid_combine(m2, w2, m3, w3);
        assert_eq!(
            ballot_monoid_combine(ab.0, ab.1, m3, w3),
            ballot_monoid_combine(m1, w1, bc.0, bc.1),
            "ballot monoid associativity failed"
        );
    }

    // Tree-fold == sequential scan across L in {0, 1, 3, 4, 8, 16, 32, 64}.
    assert_eq!(fold_prefix_tree(&[]), (0, 1));
    assert_eq!(fold_ballot_tree(&[]), (0, 0));
    for len in [1usize, 3, 4, 8, 16, 32, 64] {
        for mismatch in 0..=len {
            let mut bits = vec![1u8; len];
            if mismatch < len {
                bits[mismatch] = 0;
            }
            assert_eq!(fold_prefix_tree(&bits), seq_prefix_scan(&bits));
            assert_eq!(fold_ballot_tree(&bits), seq_ballot_scan(&bits));
        }
        for _ in 0..64 {
            let bits: Vec<u8> = (0..len).map(|_| (splitmix64(&mut rng) & 1) as u8).collect();
            assert_eq!(fold_prefix_tree(&bits), seq_prefix_scan(&bits));
            assert_eq!(fold_ballot_tree(&bits), seq_ballot_scan(&bits));
        }
    }
}

fn compile_native_bytes_for_profile(src: &str, entry: &str, profile: &CpuProfile) -> Vec<u8> {
    let k = parse_rust_pipeline(src, entry)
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
                .unwrap_or_else(|e| panic!("x86_64 compile {entry}: {e:?}"));
            assert!(obj.zero_spills, "x86_64 {entry} for {} must be zero-spill", profile.name);
            let sum = verify_elf64_object(&obj.elf_bytes).expect("verify x86_64 ELF64");
            assert_eq!(sum.machine, EM_X86_64);
            assert!(sum.text_size > 0);
            obj.code_bytes
        }
    }
}

#[test]
fn law4_all_13_cpus_fractal_1d_zero_spills_rustc_clean_and_counterfactuals() {
    let specs = load_all_13_specs();
    let mut verified = 0usize;
    for profile in &specs {
        let art = emit_fractal_1d_for_profile(profile)
            .unwrap_or_else(|e| panic!("emit_fractal_1d_for_profile({}) failed: {e:?}", profile.name));
        let src_direct = emit_fractal_1d_module(profile)
            .unwrap_or_else(|e| panic!("emit_fractal_1d_module({}) failed: {e:?}", profile.name));
        assert_eq!(art.rust_source, src_direct, "non-deterministic fractal_1d for {}", profile.name);
        assert!(art.fixed_point_ok, "fixed_point_ok false on {}", profile.name);
        assert!(art.zero_spills, "zero_spills false on {}", profile.name);

        let exp_b = profile.optimal_lanes(ElemTy::U32);
        let exp_p = profile.optimal_lanes(ElemTy::U8);
        assert_eq!(art.meta.ballot_lanes, exp_b);
        assert_eq!(art.meta.ballot_depth, exp_b.trailing_zeros() as u8);
        assert_eq!(art.meta.prefix_lanes, exp_p);
        assert_eq!(art.meta.prefix_depth, exp_p.trailing_zeros() as u8);
        assert_eq!(art.meta.l1d_u32_slots, fractal_cache_slots(profile.l1d_kib * 1024, 4));
        assert_eq!(art.meta.l2_u32_slots, fractal_cache_slots(profile.l2_kib * 1024, 4));
        assert!(art.rust_source.contains("#![forbid(unsafe_code)]"));
        assert!(!art.rust_source.contains("#[allow("));
        assert!(!art.rust_source.contains(".clamp("));

        check_rustc_lib_zero_warnings(&format!("fractal1d_{}", profile.name), &art.rust_source);
        verified += 1;
    }
    assert_eq!(verified, 13, "must certify all 13/13 CPU fractal_1d modules");

    // Counterfactual knockouts across zen1_naples / zen2_rome / zen5_turin / arm_neoverse_v2 / wasm32_simd128.
    let targets = [
        by_name(&specs, "zen1_naples"),
        by_name(&specs, "zen2_rome"),
        by_name(&specs, "zen5_turin"),
        by_name(&specs, "arm_neoverse_v2"),
        by_name(&specs, "wasm32_simd128"),
    ];
    let arts: Vec<_> = targets
        .iter()
        .map(|p| emit_fractal_1d_for_profile(p).expect("emit target fractal_1d"))
        .collect();

    assert_eq!((arts[0].meta.ballot_lanes, arts[1].meta.ballot_lanes, arts[2].meta.ballot_lanes), (4, 8, 16));
    assert_eq!((arts[0].meta.ballot_depth, arts[1].meta.ballot_depth, arts[2].meta.ballot_depth), (2, 3, 4));
    assert_eq!((arts[0].meta.prefix_lanes, arts[1].meta.prefix_lanes, arts[2].meta.prefix_lanes), (16, 32, 64));
    assert_eq!((arts[0].meta.prefix_depth, arts[1].meta.prefix_depth, arts[2].meta.prefix_depth), (4, 5, 6));
    assert_ne!(arts[0].meta.ballot_depth, arts[1].meta.ballot_depth);
    assert_ne!(arts[1].meta.ballot_depth, arts[2].meta.ballot_depth);
    assert_ne!(arts[1].meta.l2_u32_slots, arts[2].meta.l2_u32_slots);
    assert_ne!(arts[3].meta.l1d_u32_slots, arts[4].meta.l1d_u32_slots);

    let b_spec = fractal_ballot_spec();
    let p_spec = fractal_prefix_spec();
    let mut b_code = Vec::with_capacity(targets.len());
    let mut p_code = Vec::with_capacity(targets.len());
    for (prof, art) in targets.iter().zip(&arts) {
        b_code.push(compile_native_bytes_for_profile(
            &art.rust_source,
            &spec_entry_fn_name(&b_spec, prof),
            prof,
        ));
        p_code.push(compile_native_bytes_for_profile(
            &art.rust_source,
            &spec_entry_fn_name(&p_spec, prof),
            prof,
        ));
    }
    for i in 0..targets.len() {
        for j in (i + 1)..targets.len() {
            assert_ne!(
                b_code[i], b_code[j],
                "ballot machine bytes must differ: {} vs {}",
                targets[i].name, targets[j].name
            );
            assert_ne!(
                p_code[i], p_code[j],
                "prefix machine bytes must differ: {} vs {}",
                targets[i].name, targets[j].name
            );
        }
    }
}

fn run_emitted_fractal_driver(profile: &CpuProfile) {
    let art = emit_fractal_1d_for_profile(profile).expect("emit fractal_1d for driver");
    let b_fn = format!("fractal_ballot_{}", art.meta.ballot_lanes);
    let p_fn = format!("fractal_prefix_{}", art.meta.prefix_lanes);
    let driver = format!(
        r#"
pub mod gen_fractal {{
{src}
}}

fn main() {{
    use gen_fractal::{{
        fold_ballot_lanes, fold_prefix_lanes, {b_fn}, {p_fn}, BALLOT_LANES, PREFIX_LANES,
    }};

    for mismatch in 0..=PREFIX_LANES {{
        let mut a = [0u8; PREFIX_LANES];
        let mut b = [0u8; PREFIX_LANES];
        for i in 0..PREFIX_LANES {{
            let v = ((i * 19 + mismatch * 5 + 1) & 0xFF) as u8;
            a[i] = v;
            b[i] = if i == mismatch {{ v ^ 1 }} else {{ v }};
        }}
        let mut out_len = [0u32; 1];
        {p_fn}(&a, &b, &mut out_len);
        let (tree_len, tree_full) = fold_prefix_lanes(&a, &b);
        assert_eq!(out_len[0], tree_len);
        assert_eq!(tree_len as usize, mismatch);
        assert_eq!(tree_full, u32::from(mismatch == PREFIX_LANES));
    }}

    let mask = 0xFF00_0000u32;
    let tag = 0x5A00_0000u32;
    for pat in 0u32..16u32 {{
        let mut slots = [0u32; BALLOT_LANES];
        for lane in 0..BALLOT_LANES {{
            let hit = ((pat >> (lane & 3)) & 1) == 1;
            slots[lane] = if hit {{ tag | (lane as u32) }} else {{ 0xA500_0000u32 | (lane as u32) }};
        }}
        let mut out_mask = [0u32; 1];
        {b_fn}(&slots, &[mask], &[tag], &mut out_mask);
        let (tree_mask, tree_width) = fold_ballot_lanes(&slots, mask, tag);
        assert_eq!(tree_width as usize, BALLOT_LANES);
        assert_eq!(out_mask[0] as u64, tree_mask);
    }}
}}
"#,
        src = art.rust_source,
    );
    let rs_path = temp_path(&format!("drv_{}", profile.name), "rs");
    let bin_path = temp_path(&format!("drv_{}", profile.name), "bin");
    fs::write(&rs_path, &driver).expect("write fractal driver");
    let compile = Command::new("rustc")
        .args(["--edition", "2021", "-D", "warnings", "-D", "unused-parens"])
        .arg(&rs_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .expect("compile fractal driver");
    let _ = fs::remove_file(&rs_path);
    assert!(
        compile.status.success(),
        "driver rustc failed for {}:\n{}",
        profile.name,
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = Command::new(&bin_path).output().expect("execute fractal driver");
    let _ = fs::remove_file(&bin_path);
    assert!(
        run.status.success(),
        "driver execution failed for {}:\n{}",
        profile.name,
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn law5_cli_emit_spec_fractal_1d_and_live_driver_parity() {
    let specs = load_all_13_specs();
    for name in ["zen1_naples", "zen2_rome", "zen5_turin"] {
        run_emitted_fractal_driver(by_name(&specs, name));
    }

    let bin = env!("CARGO_BIN_EXE_zero-cc");
    let out = Command::new(bin)
        .args(["--emit-spec", "fractal_1d", "--cpu", "all"])
        .output()
        .expect("run zero-cc --emit-spec fractal_1d --cpu all");
    assert!(
        out.status.success(),
        "CLI --emit-spec fractal_1d --cpu all failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().filter(|l| l.contains("spec=fractal_1d")).collect();
    assert_eq!(lines.len(), 13, "expected 13 fractal_1d lines, got:\n{stdout}");
    for profile in &specs {
        assert!(stdout.contains(&format!("profile={}", profile.name)));
    }
    assert!(stdout.contains("fixed_point=true"));
    assert!(stdout.contains("zero_spills=true"));
    assert!(!stdout.contains("fixed_point=false"));
    assert!(!stdout.contains("zero_spills=false"));

    let single_rs = temp_path("cli_zen2_fractal", "rs");
    let out_single = Command::new(bin)
        .args(["--emit-spec", "fractal_1d", "--cpu", "zen2_rome", "--emit-opt-rust"])
        .arg(&single_rs)
        .output()
        .expect("run CLI single fractal_1d");
    assert!(out_single.status.success(), "{}", String::from_utf8_lossy(&out_single.stderr));
    let single_src = fs::read_to_string(&single_rs).expect("read single fractal_1d");
    let _ = fs::remove_file(&single_rs);
    assert!(single_src.contains("pub const BALLOT_TREE_DEPTH: usize = 3;"));
    assert!(single_src.contains("pub const PREFIX_TREE_DEPTH: usize = 5;"));
    check_rustc_lib_zero_warnings("cli_zen2_fractal", &single_src);

    let all_rs = temp_path("cli_all_fractal", "rs");
    let out_all = Command::new(bin)
        .args(["--emit-spec", "fractal_1d", "--cpu", "all", "--emit-opt-rust"])
        .arg(&all_rs)
        .output()
        .expect("run CLI all fractal_1d");
    assert!(out_all.status.success(), "{}", String::from_utf8_lossy(&out_all.stderr));
    let all_src = fs::read_to_string(&all_rs).expect("read all fractal_1d");
    let _ = fs::remove_file(&all_rs);
    check_rustc_lib_zero_warnings("cli_all_fractal", &all_src);
}

#[test]
fn law6_pow2_base4_base16_dual_ballot_and_subband4_lifting() {
    // Exhaustive base-4 (2^2) 4-digit byte packing <-> slicing bijection (all 256 bytes).
    let mut seen_b4 = [false; 256];
    for c3 in 0u8..4 {
        for c2 in 0u8..4 {
            for c1 in 0u8..4 {
                for c0 in 0u8..4 {
                    let byte = pack_base4_u8(c0, c1, c2, c3);
                    assert!(!seen_b4[byte as usize], "duplicate packed base-4 byte {byte}");
                    seen_b4[byte as usize] = true;
                    let w = u32::from(byte);
                    assert_eq!(slice_base4_u32(w, 0), c0);
                    assert_eq!(slice_base4_u32(w, 1), c1);
                    assert_eq!(slice_base4_u32(w, 2), c2);
                    assert_eq!(slice_base4_u32(w, 3), c3);
                    // Counterfactual knockout: flipping c0 must change the packed byte.
                    assert_ne!(pack_base4_u8(c0 ^ 1, c1, c2, c3), byte);
                }
            }
        }
    }
    assert!(seen_b4.iter().all(|&s| s), "all 256 packed base-4 bytes must be covered");

    // Exhaustive base-16 (2^4) byte nibble splitting across all 256 bytes.
    for byte in 0u8..=u8::MAX {
        let (hi, lo) = split_nibble_u8(byte);
        assert!(hi < 16 && lo < 16);
        assert_eq!((hi << 4) | lo, byte);
        assert_eq!(slice_base16_u64(u64::from(byte), 0), lo);
        assert_eq!(slice_base16_u64(u64::from(byte), 1), hi);
        assert_ne!(split_nibble_u8(byte ^ 0x11), (hi, lo));
    }

    // SplitMix64 16-lane base-4 (u32) and base-16 (u64) full-word roundtrip + lane masking.
    let mut rng = 0x2024_0016_0004_0002u64;
    for _ in 0..4096 {
        let w32 = splitmix64(&mut rng) as u32;
        let mut rebuilt32 = 0u32;
        for lane in 0u32..16 {
            let d = slice_base4_u32(w32, lane);
            assert!(d < 4);
            assert_eq!(slice_base4_u32(w32, lane + 16), d);
            rebuilt32 |= u32::from(d) << (lane << 1);
        }
        assert_eq!(rebuilt32, w32);
        assert_ne!(slice_base4_u32(w32 ^ (1u32 << 14), 7), slice_base4_u32(w32, 7));

        let w64 = splitmix64(&mut rng);
        let mut rebuilt64 = 0u64;
        for lane in 0u32..16 {
            let n = slice_base16_u64(w64, lane);
            assert!(n < 16);
            assert_eq!(slice_base16_u64(w64, lane + 16), n);
            rebuilt64 |= u64::from(n) << (lane << 2);
        }
        assert_eq!(rebuilt64, w64);
        assert_ne!(slice_base16_u64(w64 ^ (1u64 << 36), 9), slice_base16_u64(w64, 9));
    }

    // Dual-bitmask 3-state ballot classification: exhaustive 8-bit pairs + 8,192 u32 pairs.
    for lo in 0u32..=255 {
        for hi in 0u32..=255 {
            let (short, full) = classify_dual_ballot(lo, hi);
            assert_eq!(short & full, 0, "short and full masks must be disjoint");
            assert_eq!(short | full, lo, "short | full must equal m_lo");
            assert_eq!(short | full | !lo, u32::MAX);
        }
    }
    for _ in 0..8192 {
        let m_lo = splitmix64(&mut rng) as u32;
        let m_hi = splitmix64(&mut rng) as u32;
        let (short, full) = classify_dual_ballot(m_lo, m_hi);
        assert_eq!(short & full, 0);
        assert_eq!(short | full, m_lo);
        if m_lo != 0 {
            let bit = 1u32 << m_lo.trailing_zeros();
            let (s_flip, f_flip) = classify_dual_ballot(m_lo, m_hi ^ bit);
            assert_ne!((s_flip, f_flip), (short, full), "toggling m_hi on active lane must flip class");
            let (s_drop, f_drop) = classify_dual_ballot(m_lo ^ bit, m_hi);
            assert_ne!((s_drop, f_drop), (short, full), "clearing m_lo on active lane must drop class");
        }
    }

    // Exhaustive small 4D hypercube for exact 2-level Haar 4-tap sub-band lifting + pruning iff law.
    for x0 in -6i32..=6 {
        for x1 in -6i32..=6 {
            for x2 in -6i32..=6 {
                for x3 in -6i32..=6 {
                    let [coarse, d_mid, d_lo, d_hi] = subband4_fwd_i32(x0, x1, x2, x3);
                    let orig = [x0, x1, x2, x3];
                    assert_eq!(subband4_inv_i32(coarse, d_mid, d_lo, d_hi), orig);
                    let is_const = x0 == x1 && x1 == x2 && x2 == x3;
                    assert_eq!(subband4_prunable(d_mid, d_lo, d_hi), is_const);
                    if is_const {
                        assert_eq!((coarse, d_mid, d_lo, d_hi), (x0, 0, 0, 0));
                    }
                }
            }
        }
    }

    // Full i32 boundary corners (7^4 = 2,401) + 8,192 SplitMix64 full-range i32 4-tuples + knockouts.
    let corners = [i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX];
    for &x0 in &corners {
        for &x1 in &corners {
            for &x2 in &corners {
                for &x3 in &corners {
                    let [coarse, d_mid, d_lo, d_hi] = subband4_fwd_i32(x0, x1, x2, x3);
                    assert_eq!(subband4_inv_i32(coarse, d_mid, d_lo, d_hi), [x0, x1, x2, x3]);
                    assert_eq!(
                        subband4_prunable(d_mid, d_lo, d_hi),
                        x0 == x1 && x1 == x2 && x2 == x3
                    );
                }
            }
        }
    }
    for _ in 0..8192 {
        let x0 = splitmix64(&mut rng) as i32;
        let x1 = splitmix64(&mut rng) as i32;
        let x2 = splitmix64(&mut rng) as i32;
        let x3 = splitmix64(&mut rng) as i32;
        let orig = [x0, x1, x2, x3];
        let [coarse, d_mid, d_lo, d_hi] = subband4_fwd_i32(x0, x1, x2, x3);
        assert_eq!(subband4_inv_i32(coarse, d_mid, d_lo, d_hi), orig);
        assert_eq!(subband4_prunable(d_mid, d_lo, d_hi), x0 == x1 && x1 == x2 && x2 == x3);
        // Counterfactual knockouts: perturbing any single coefficient must break reconstruction.
        assert_ne!(subband4_inv_i32(coarse.wrapping_add(1), d_mid, d_lo, d_hi), orig);
        assert_ne!(subband4_inv_i32(coarse, d_mid.wrapping_add(1), d_lo, d_hi), orig);
        assert_ne!(subband4_inv_i32(coarse, d_mid, d_lo.wrapping_add(1), d_hi), orig);
        assert_ne!(subband4_inv_i32(coarse, d_mid, d_lo, d_hi.wrapping_add(1)), orig);
    }
}
