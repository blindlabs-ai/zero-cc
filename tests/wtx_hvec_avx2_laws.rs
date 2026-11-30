#![forbid(unsafe_code)]

use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use zero_cc::{
    bench_tile_blocks, build_bench_inputs, compile_bench_elf_exec_for_profile,
    compile_kernel_direct, compile_kernel_direct_for_profile, compile_standalone_elf_exec,
    default_cpu_specs, eval_primary_output_checksum, find_cpu_profile, fnv1a64, parse_rust_kernel,
    verify_elf64_executable, verify_elf64_object, CpuProfile, RegBudget, TargetIsa, X86VectorMode,
};

const DECODED_HEADER_SIZE_SRC: &str = r#"
pub fn decoded_header_size(name: &[u64; 8], value: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = name[k].wrapping_add(value[k]).wrapping_add(32);
    }
}
"#;

const BASE64_DECODED_LEN_UB_SRC: &str = r#"
/// @domain encoded_len: 0..=9223372036854775807
pub fn base64_decoded_len_ub(encoded_len: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        let v = encoded_len[k];
        let q = v >> 2;
        let rem = v & 3;
        let extra = if rem > 0 { 1u64 } else { 0u64 };
        let t = q.wrapping_add(extra);
        out[k] = (t << 1).wrapping_add(t);
    }
}
"#;

const DAY_OF_YEAR_BITS_SRC: &str = r#"
pub fn day_of_year_bits(rest_num: &[u64; 8], out: &mut [u16; 8]) {
    for k in 0..8usize {
        out[k] = ((rest_num[k] >> 47) & 511) as u16;
    }
}
"#;

const BYTE_CMP_CT_SRC: &str = r#"
pub fn byte_cmp_ct(lhs: &[u8; 8], rhs: &[u8; 8], out: &mut [u8; 8]) {
    for k in 0..8usize {
        let diff = lhs[k] ^ rhs[k];
        out[k] = if diff < 1 { 1u8 } else { 0u8 };
    }
}
"#;

const BACKWARD_DEQUE_IDX_FOLD_SRC: &str = r#"
pub fn backward_deque_idx(elem_idx: &[u64; 8], elem_idx_last: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = elem_idx_last[k].wrapping_sub(elem_idx[k]) % 9223372036854775807u64;
    }
}
"#;

const U64_CMP_SEL_MSB_SRC: &str = r#"
pub fn u64_cmp_sel_msb(a: &[u64; 8], b: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        let x = a[k];
        let y = b[k];
        let c_eq = if x == y { 1u64 } else { 0u64 };
        let c_ne = if x != y { 2u64 } else { 0u64 };
        let c_lt = if x < y { 4u64 } else { 0u64 };
        let c_le = if x <= y { 8u64 } else { 0u64 };
        let c_gt = if x > y { 16u64 } else { 0u64 };
        let c_ge = if x >= y { 32u64 } else { 0u64 };
        let c_sgt = (if (x as i64) > (y as i64) { 1u64 } else { 0u64 }) << 6;
        let unfused_cond = (x ^ y) & 1;
        let sel_u = if unfused_cond != 0 { x ^ 0x5555_5555 } else { y ^ 0xAAAA_AAAA };
        out[k] = (c_eq | c_ne | c_lt | c_le | c_gt | c_ge | c_sgt).wrapping_add(sel_u);
    }
}
"#;

const U64_SCRATCH_PRESSURE_SRC: &str = r#"
pub fn u64_scratch_pressure(a: &[u64; 8], b: &[u64; 8], out: &mut [u16; 8]) {
    for k in 0..8usize {
        let x = a[k];
        let y = b[k];
        let t0 = x.wrapping_add(y);
        let t1 = x ^ y;
        let t2 = x.wrapping_sub(y);
        let t3 = t0 ^ (x >> 3);
        let t4 = t1.wrapping_add(y >> 5);
        let t5 = t2 ^ (t0 >> 7);
        let bias_cmp = if x > y { t3 ^ t4 } else { t4.wrapping_add(t5) };
        let cond = (t0 ^ t5) & 1;
        let sel = if cond != 0 { bias_cmp ^ t1 } else { bias_cmp.wrapping_add(t2) };
        let mix = sel ^ t0 ^ t1 ^ t2 ^ t3 ^ t4 ^ t5 ^ x ^ y;
        out[k] = mix as u16;
    }
}
"#;

const U64_TO_U32_NARROW_SRC: &str = r#"
pub fn u64_to_u32_narrow(x: &[u64; 8], out: &mut [u32; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] ^ (x[k] >> 17)) as u32;
    }
}
"#;

const U64_TO_U16_TRUNC_SRC: &str = r#"
pub fn u64_to_u16_trunc(x: &[u64; 8], out: &mut [u16; 8]) {
    for k in 0..8usize {
        out[k] = x[k].wrapping_add(0x1234_0000) as u16;
    }
}
"#;

const U64_TO_U8_TRUNC_SRC: &str = r#"
pub fn u64_to_u8_trunc(x: &[u64; 8], out: &mut [u8; 8]) {
    for k in 0..8usize {
        out[k] = x[k].wrapping_add(0xABCD_0100) as u8;
    }
}
"#;

const I32_TO_U16_TRUNC_SRC: &str = r#"
pub fn i32_to_u16_trunc(x: &[i32; 8], out: &mut [u16; 8]) {
    for k in 0..8usize {
        out[k] = (x[k].wrapping_add(0x0012_3456)) as u16;
    }
}
"#;

const I32_TO_U8_EXACT_SRC: &str = r#"
/// @domain x: 0..=255
pub fn i32_to_u8_exact(x: &[i32; 8], out: &mut [u8; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] ^ 0x5A) as u8;
    }
}
"#;

const U8_ORDER_CMP_ALL_SRC: &str = r#"
pub fn u8_order_cmp_all(a: &[u8; 8], b: &[u8; 8], out: &mut [u8; 8]) {
    for k in 0..8usize {
        let x = a[k];
        let y = b[k];
        let m0 = if x == y { 1u8 } else { 0u8 };
        let m1 = if x != y { 1u8 } else { 0u8 };
        let m2 = if x < y { 1u8 } else { 0u8 };
        let m3 = if x <= y { 1u8 } else { 0u8 };
        let m4 = if x > y { 1u8 } else { 0u8 };
        let m5 = if x >= y { 1u8 } else { 0u8 };
        let s = if x > y { x.wrapping_sub(y) } else { y.wrapping_sub(x) };
        let h = if (s & 1) != 0 { 1u8 } else { 0u8 };
        let g = if x > 127 { 1u8 } else { 0u8 };
        let r0 = g.wrapping_add(g).wrapping_add(h);
        let r1 = r0.wrapping_add(r0).wrapping_add(m5);
        let r2 = r1.wrapping_add(r1).wrapping_add(m4);
        let r3 = r2.wrapping_add(r2).wrapping_add(m3);
        let r4 = r3.wrapping_add(r3).wrapping_add(m2);
        let r5 = r4.wrapping_add(r4).wrapping_add(m1);
        out[k] = r5.wrapping_add(r5).wrapping_add(m0);
    }
}
"#;

const NEON_I32X4_SRC: &str = r#"
pub fn neon_i32x4(a: &[i32; 4], b: &[i32; 4], out: &mut [i32; 4]) {
    for k in 0..4usize {
        out[k] = a[k].wrapping_add(b[k]) ^ (a[k] >> 3);
    }
}
"#;

#[cfg(unix)]
fn set_exec_mode(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod 0755");
}

#[cfg(not(unix))]
fn set_exec_mode(_path: &Path) {}

static ELF_SEQ: AtomicU64 = AtomicU64::new(0);

fn exec_elf(tag: &str, elf_bytes: &[u8]) -> std::process::Output {
    let seq = ELF_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("zero_cc_hvec_{tag}_{}_{seq}", std::process::id()));
    {
        let mut f = fs::File::create(&p).expect("create elf");
        f.write_all(elf_bytes).expect("write elf");
        f.sync_data().expect("sync elf");
    }
    set_exec_mode(&p);
    let mut last_err = None;
    let mut out_opt = None;
    for _ in 0..16 {
        match Command::new(&p).output() {
            Ok(o) => {
                out_opt = Some(o);
                break;
            }
            Err(e) if e.raw_os_error() == Some(26) => {
                last_err = Some(e);
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(e) => panic!("exec elf {tag}: {e:?}"),
        }
    }
    let _ = fs::remove_file(&p);
    out_opt.unwrap_or_else(|| panic!("exec elf {tag} busy: {last_err:?}"))
}

fn run_standalone(tag: &str, elf_bytes: &[u8]) -> Vec<u8> {
    let out = exec_elf(tag, elf_bytes);
    let expected_exit = i32::from(out.stdout.iter().fold(0u8, |a, &b| a.wrapping_add(b)) & 0x7F);
    assert_eq!(out.status.code(), Some(expected_exit), "exec {tag} exit mismatch: {:?}", out.status);
    out.stdout
}

fn run_bench(tag: &str, elf_bytes: &[u8]) -> (u64, u64, u64) {
    let out = exec_elf(tag, elf_bytes);
    assert!(out.status.success(), "bench {tag} failed: {:?}", out.status);
    assert_eq!(out.stdout.len(), 24, "bench {tag} stdout len");
    let elapsed_ns = u64::from_le_bytes(out.stdout[0..8].try_into().expect("elapsed"));
    let total_blocks = u64::from_le_bytes(out.stdout[8..16].try_into().expect("blocks"));
    let checksum = u64::from_le_bytes(out.stdout[16..24].try_into().expect("checksum"));
    (elapsed_ns, total_blocks, checksum)
}

fn rome_profile() -> CpuProfile {
    let specs = default_cpu_specs().expect("default specs");
    find_cpu_profile(&specs, "zen2_rome").expect("zen2_rome").clone()
}

fn check_standalone_parity(
    tag: &str,
    src: &str,
    want_mode: X86VectorMode,
    inputs: &[Vec<i64>],
    blocks: usize,
) -> u64 {
    let cpu = rome_profile();
    let k = parse_rust_kernel(src).unwrap_or_else(|e| panic!("parse {tag}: {e:?}"));
    let obj = compile_kernel_direct_for_profile(&k, &cpu, TargetIsa::X86_64)
        .unwrap_or_else(|e| panic!("compile {tag}: {e:?}"));
    verify_elf64_object(&obj.elf_bytes).unwrap_or_else(|e| panic!("verify obj {tag}: {e:?}"));
    assert_eq!(obj.vector_mode, want_mode, "{tag}: unexpected vector mode");
    assert_ne!(obj.vector_mode, X86VectorMode::ScalarFallback, "{tag}: must not fall back to scalar");
    assert_ne!(obj.vector_mode, X86VectorMode::Batch4I64x4, "{tag}: must not fall back to Batch4I64x4");
    assert!(obj.zero_spills, "{tag}: must have zero spills");

    let (exp_ck, exp_len) =
        eval_primary_output_checksum(&k, inputs, blocks).unwrap_or_else(|e| panic!("eval {tag}: {e:?}"));

    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        let refs: Vec<&[i64]> = inputs.iter().map(Vec::as_slice).collect();
        let exec = compile_standalone_elf_exec(&k, cpu.reg_budget(), TargetIsa::X86_64, &refs)
            .unwrap_or_else(|e| panic!("standalone {tag}: {e:?}"));
        verify_elf64_executable(&exec.elf_bytes).unwrap_or_else(|e| panic!("verify exec {tag}: {e:?}"));
        assert_eq!(exec.vector_mode, want_mode, "{tag}: exec vector mode mismatch");
        let got = run_standalone(tag, &exec.elf_bytes);
        assert_eq!(got.len(), exp_len, "{tag}: output length mismatch");
        assert_eq!(fnv1a64(&got), exp_ck, "{tag}: ET_EXEC checksum mismatch vs IR evaluator");
    }
    exp_ck
}

#[test]
fn law_1_wtx_horizontal_vector_modes_and_counterfactual_knockouts() {
    let cases = [
        ("decoded_header_size", DECODED_HEADER_SIZE_SRC, X86VectorMode::HorizontalI64x4),
        ("base64_decoded_len_ub", BASE64_DECODED_LEN_UB_SRC, X86VectorMode::HorizontalI64x4),
        ("day_of_year_bits", DAY_OF_YEAR_BITS_SRC, X86VectorMode::HorizontalI64x4),
        ("byte_cmp_ct", BYTE_CMP_CT_SRC, X86VectorMode::HorizontalI32x8),
        ("backward_deque_idx", BACKWARD_DEQUE_IDX_FOLD_SRC, X86VectorMode::HorizontalI64x4),
    ];

    for (name, src, want_mode) in cases {
        let k = parse_rust_kernel(src).expect("parse wtx kernel");
        let in_a = build_bench_inputs(&k, 17, 0x243F_6A88_85A3_08D3);
        let in_b = build_bench_inputs(&k, 17, 0x9E37_79B9_7F4A_7C15);
        let ck_a = check_standalone_parity(&format!("{name}_a"), src, want_mode, &in_a, 17);
        let ck_b = check_standalone_parity(&format!("{name}_b"), src, want_mode, &in_b, 17);
        assert_ne!(ck_a, ck_b, "{name}: counterfactual seed flip must change checksum");
    }
}

#[test]
fn law_2_u64_cmp_select_msb_and_ymm_scratch_non_clobber() {
    let msb_corners: [u64; 16] = [
        0,
        1,
        2,
        255,
        0x7FFF_FFFF,
        0x8000_0000,
        0xFFFF_FFFF,
        0x7FFF_FFFF_FFFF_FFFE,
        0x7FFF_FFFF_FFFF_FFFF,
        0x8000_0000_0000_0000,
        0x8000_0000_0000_0001,
        0xAAAA_AAAA_AAAA_AAAA,
        0x5555_5555_5555_5555,
        0xFFFF_FFFF_FFFF_FFFD,
        0xFFFF_FFFF_FFFF_FFFE,
        0xFFFF_FFFF_FFFF_FFFF,
    ];
    let mut a = Vec::with_capacity(256);
    let mut b = Vec::with_capacity(256);
    for &x in &msb_corners {
        for &y in &msb_corners {
            a.push(x as i64);
            b.push(y as i64);
        }
    }
    let out = vec![0i64; 256];
    let ck_msb = check_standalone_parity(
        "u64_cmp_sel_msb",
        U64_CMP_SEL_MSB_SRC,
        X86VectorMode::HorizontalI64x4,
        &[a.clone(), b.clone(), out.clone()],
        32,
    );
    let ck_swapped = check_standalone_parity(
        "u64_cmp_sel_msb_swap",
        U64_CMP_SEL_MSB_SRC,
        X86VectorMode::HorizontalI64x4,
        &[b.clone(), a.clone(), out.clone()],
        32,
    );
    assert_ne!(ck_msb, ck_swapped, "swapping MSB operands must change cmp/sel checksum");

    // Multi-live high register pressure across biased Cmp + unfused Sel + StoreNarrow
    let ck_p1 = check_standalone_parity(
        "u64_scratch_pressure_1",
        U64_SCRATCH_PRESSURE_SRC,
        X86VectorMode::HorizontalI64x4,
        &[a, b, out],
        32,
    );
    let k_p = parse_rust_kernel(U64_SCRATCH_PRESSURE_SRC).expect("parse pressure");
    let alt = build_bench_inputs(&k_p, 32, 0xCAFE_BABE_1234_5678);
    let ck_p2 = check_standalone_parity(
        "u64_scratch_pressure_2",
        U64_SCRATCH_PRESSURE_SRC,
        X86VectorMode::HorizontalI64x4,
        &alt,
        32,
    );
    assert_ne!(ck_p1, ck_p2, "scratch pressure counterfactual knockout");
}

#[test]
fn law_3_paired_and_32bit_narrow_store_unbounded_truncation() {
    let trunc_vals: [i64; 16] = [
        0,
        1,
        0x7F,
        0x80,
        0xFF,
        0x0100,
        0x7FFF,
        0x8000,
        0xFFFF,
        0x0001_0000,
        0x1234_ABCD,
        0x1234_7FFF,
        0x1234_8000,
        0x1234_FFFF,
        -1i64,
        i64::MIN,
    ];
    let x64: Vec<i64> = (0..64).map(|i| trunc_vals[i % trunc_vals.len()]).collect();
    let o64 = vec![0i64; 64];

    for (tag, src) in [
        ("u64_to_u32_narrow", U64_TO_U32_NARROW_SRC),
        ("u64_to_u16_trunc", U64_TO_U16_TRUNC_SRC),
        ("u64_to_u8_trunc", U64_TO_U8_TRUNC_SRC),
    ] {
        let ck1 = check_standalone_parity(
            tag,
            src,
            X86VectorMode::HorizontalI64x4,
            &[x64.clone(), o64.clone()],
            8,
        );
        let mut x_alt = x64.clone();
        x_alt[0] ^= 0x55;
        let ck2 = check_standalone_parity(
            &format!("{tag}_alt"),
            src,
            X86VectorMode::HorizontalI64x4,
            &[x_alt, o64.clone()],
            8,
        );
        assert_ne!(ck1, ck2, "{tag}: counterfactual knockout");
    }

    let x32: Vec<i64> = (0..64)
        .map(|i| {
            let v = trunc_vals[i % trunc_vals.len()];
            i64::from(v as i32)
        })
        .collect();
    let ck32_a = check_standalone_parity(
        "i32_to_u16_trunc",
        I32_TO_U16_TRUNC_SRC,
        X86VectorMode::HorizontalI32x8,
        &[x32.clone(), o64.clone()],
        8,
    );
    let mut x32_alt = x32;
    x32_alt[3] ^= 0x101;
    let ck32_b = check_standalone_parity(
        "i32_to_u16_trunc_alt",
        I32_TO_U16_TRUNC_SRC,
        X86VectorMode::HorizontalI32x8,
        &[x32_alt, o64.clone()],
        8,
    );
    assert_ne!(ck32_a, ck32_b, "i32_to_u16_trunc counterfactual knockout");

    let xu8: Vec<i64> = (0..64).map(|i| (i * 4) as i64).collect();
    let ck_u8_a = check_standalone_parity(
        "i32_to_u8_exact",
        I32_TO_U8_EXACT_SRC,
        X86VectorMode::HorizontalI32x8,
        &[xu8.clone(), o64.clone()],
        8,
    );
    let mut xu8_alt = xu8;
    xu8_alt[7] ^= 1;
    let ck_u8_b = check_standalone_parity(
        "i32_to_u8_exact_alt",
        I32_TO_U8_EXACT_SRC,
        X86VectorMode::HorizontalI32x8,
        &[xu8_alt, o64],
        8,
    );
    assert_ne!(ck_u8_a, ck_u8_b, "i32_to_u8_exact counterfactual knockout");
}

#[test]
fn law_4_native_u8_avx2_bias_xor_and_exact_tail_bounds() {
    // Exhaustive 256 x 256 (u8, u8) pair test: 65,536 pairs = 8,192 blocks
    let mut lhs_all = Vec::with_capacity(65_536);
    let mut rhs_all = Vec::with_capacity(65_536);
    for a in 0..=255i64 {
        for b in 0..=255i64 {
            lhs_all.push(a);
            rhs_all.push(b);
        }
    }
    let out_all = vec![0i64; 65_536];
    let ck_ex = check_standalone_parity(
        "u8_order_cmp_exhaustive",
        U8_ORDER_CMP_ALL_SRC,
        X86VectorMode::HorizontalI32x8,
        &[lhs_all, rhs_all, out_all],
        8192,
    );

    // Exact tail sweep across 1..=3, 4, 5, 7, 8, 9, 15, 16, 17 blocks
    let mut prev_ck = 0u64;
    for blocks in [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17] {
        let n = blocks * 8;
        let a: Vec<i64> = (0..n).map(|i| ((i * 37 + 129) & 255) as i64).collect();
        let b: Vec<i64> = (0..n).map(|i| ((i * 53 + 127) & 255) as i64).collect();
        let o = vec![0i64; n];
        let ck_cmp = check_standalone_parity(
            &format!("byte_cmp_ct_blk{blocks}"),
            BYTE_CMP_CT_SRC,
            X86VectorMode::HorizontalI32x8,
            &[a.clone(), b.clone(), o.clone()],
            blocks,
        );
        let ck_ord = check_standalone_parity(
            &format!("u8_order_blk{blocks}"),
            U8_ORDER_CMP_ALL_SRC,
            X86VectorMode::HorizontalI32x8,
            &[a, b, o],
            blocks,
        );
        if prev_ck != 0 {
            assert_ne!(ck_ord, prev_ck, "distinct block counts must yield distinct checksums");
        }
        assert_ne!(ck_cmp, ck_ord, "byte_cmp_ct vs u8_order_cmp must differ");
        prev_ck = ck_ord;
    }
    assert_ne!(ck_ex, prev_ck);
}

#[test]
fn law_5_aarch64_neon_regression_gate() {
    let budget = RegBudget::default();
    for (name, src) in [
        ("neon_i32x4", NEON_I32X4_SRC),
        ("byte_cmp_ct", BYTE_CMP_CT_SRC),
        ("day_of_year_bits", DAY_OF_YEAR_BITS_SRC),
        ("base64_decoded_len_ub", BASE64_DECODED_LEN_UB_SRC),
        ("decoded_header_size", DECODED_HEADER_SIZE_SRC),
        ("u8_order_cmp_all", U8_ORDER_CMP_ALL_SRC),
    ] {
        let k = parse_rust_kernel(src).unwrap_or_else(|e| panic!("parse {name}: {e:?}"));
        let obj = compile_kernel_direct(&k, budget, TargetIsa::Aarch64)
            .unwrap_or_else(|e| panic!("compile arm64 {name}: {e:?}"));
        verify_elf64_object(&obj.elf_bytes).unwrap_or_else(|e| panic!("verify arm64 {name}: {e:?}"));
        assert!(obj.zero_spills, "arm64 {name} must have zero spills");
    }
}

#[test]
fn law_6_live_zen2_rome_l1_benchmark_shootout() {
    let cpu = rome_profile();
    let tile_bytes = 16_384usize;
    let warmup_iters = 64usize;
    let bench_iters = 2048usize;

    let cases = [
        ("decoded_header_size", DECODED_HEADER_SIZE_SRC, X86VectorMode::HorizontalI64x4),
        ("base64_decoded_len_ub", BASE64_DECODED_LEN_UB_SRC, X86VectorMode::HorizontalI64x4),
        ("day_of_year_bits", DAY_OF_YEAR_BITS_SRC, X86VectorMode::HorizontalI64x4),
        ("byte_cmp_ct", BYTE_CMP_CT_SRC, X86VectorMode::HorizontalI32x8),
        ("backward_deque_idx", BACKWARD_DEQUE_IDX_FOLD_SRC, X86VectorMode::HorizontalI64x4),
    ];

    for (name, src, want_mode) in cases {
        let k = parse_rust_kernel(src).expect("parse bench kernel");
        let (tile_blocks, bpb) = bench_tile_blocks(&k, tile_bytes);
        let inputs = build_bench_inputs(&k, tile_blocks, 0x243F_6A88_85A3_08D3);
        let refs: Vec<&[i64]> = inputs.iter().map(Vec::as_slice).collect();
        let be = compile_bench_elf_exec_for_profile(&k, &cpu, &refs, tile_bytes, warmup_iters, bench_iters)
            .unwrap_or_else(|e| panic!("compile bench {name}: {e:?}"));
        assert_eq!(be.exec.vector_mode, want_mode, "{name}: bench vector mode");
        assert_ne!(be.exec.vector_mode, X86VectorMode::ScalarFallback);
        assert_ne!(be.exec.vector_mode, X86VectorMode::Batch4I64x4);
        assert!(be.exec.zero_spills, "{name}: bench must have zero spills");

        let (exp_ck, _) = eval_primary_output_checksum(&k, &inputs, tile_blocks).expect("eval bench");

        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            let mut ns_trials = [0u64; 3];
            for t in 0..3 {
                let (elapsed_ns, total_blocks, got_ck) =
                    run_bench(&format!("l1_{name}_t{t}"), &be.exec.elf_bytes);
                assert_eq!(total_blocks, be.total_blocks, "{name}: total_blocks");
                assert_eq!(got_ck, exp_ck, "{name}: live bench checksum parity");
                assert!(elapsed_ns > 0, "{name}: elapsed_ns > 0");
                ns_trials[t] = elapsed_ns;
            }
            ns_trials.sort_unstable();
            let med_ns = ns_trials[1];
            let ns_per_blk = (med_ns as f64) / (be.total_blocks as f64);
            let total_bytes = (be.total_blocks as f64) * (bpb as f64);
            let gb_s = total_bytes / (med_ns as f64);
            eprintln!(
                "WTX_BENCH kernel={name} mode={} insns={} tile_blk={} total_blk={} med_ns={} ns/blk={ns_per_blk:.3} GB/s={gb_s:.2} ck=0x{exp_ck:016x} parity=EXACT",
                be.exec.vector_mode,
                be.exec.direct_insns,
                tile_blocks,
                be.total_blocks,
                med_ns
            );
        }
    }
}
