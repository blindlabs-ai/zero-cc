#![forbid(unsafe_code)]

use zero_cc::{eval_primary_output_checksum, optimize_kernel, parse_rust_kernel, Kernel};

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn build_boundary_and_splitmix_blocks(blocks: usize, seed: u64) -> Vec<i64> {
    let edges: [i64; 16] = [
        i64::MIN,
        i64::MAX,
        -1,
        0,
        1,
        u32::MAX as i64,
        i32::MIN as i64,
        0x8000_0000_0000_0001u64 as i64,
        0xFFFF_FFFF_8000_0000u64 as i64,
        0x0000_0000_8000_0000i64,
        0x4000_0000_0000_0000i64,
        0xC000_0000_0000_0000u64 as i64,
        0x7FFF_FFFF_FFFF_FFE0i64,
        -33,
        -32,
        31,
    ];
    let total = blocks * 8;
    let mut out = Vec::with_capacity(total);
    let mut st = seed;
    for i in 0..total {
        if i < edges.len() {
            out.push(edges[i]);
        } else {
            out.push(splitmix64(&mut st) as i64);
        }
    }
    out
}

fn check_live_cost_reduction(name: &str, src: &str, mutated_src: &str, inputs: &[Vec<i64>], blocks: usize) {
    let orig = parse_rust_kernel(src).unwrap_or_else(|e| panic!("parse orig {name}: {e}"));
    let opt = optimize_kernel(&orig).unwrap_or_else(|e| panic!("optimize {name}: {e}"));
    let orig_live = orig.live_cost();
    let opt_live = opt.live_cost();
    let orig_all = orig.cost();
    let opt_all = opt.cost();

    assert_ne!(
        opt_live.total_nodes, orig_live.total_nodes,
        "{name}: expected live node reduction, got orig={} opt={}",
        orig_live.total_nodes, opt_live.total_nodes
    );
    assert!(
        opt_live.total_nodes < orig_live.total_nodes,
        "{name}: live nodes must drop: orig={} opt={}",
        orig_live.total_nodes, opt_live.total_nodes
    );
    assert_ne!(
        opt_live.total_latency, orig_live.total_latency,
        "{name}: expected live latency reduction, got orig={} opt={}",
        orig_live.total_latency, opt_live.total_latency
    );
    assert!(
        opt_live.total_latency < orig_live.total_latency,
        "{name}: live latency must drop: orig={} opt={}",
        orig_live.total_latency, opt_live.total_latency
    );
    assert!(
        opt_all.total_nodes < orig_all.total_nodes && opt_all.total_latency < orig_all.total_latency,
        "{name}: total cost must drop: orig=({},{}) opt=({},{})",
        orig_all.total_nodes, orig_all.total_latency, opt_all.total_nodes, opt_all.total_latency
    );

    let (orig_ck, _) = eval_primary_output_checksum(&orig, inputs, blocks).expect("eval orig checksum");
    let (opt_ck, _) = eval_primary_output_checksum(&opt, inputs, blocks).expect("eval opt checksum");
    assert_eq!(orig_ck, opt_ck, "{name}: optimized checksum diverged from original");

    let mutated = parse_rust_kernel(mutated_src).unwrap_or_else(|e| panic!("parse mutated {name}: {e}"));
    let (mut_ck, _) = eval_primary_output_checksum(&mutated, inputs, blocks).expect("eval mutated checksum");
    assert_ne!(mut_ck, opt_ck, "{name}: counterfactual mutation must change output checksum");

    eprintln!(
        "[cost-law] {name}: live_nodes {} -> {}, live_lat {} -> {}, ck={opt_ck:#018x}",
        orig_live.total_nodes, opt_live.total_nodes, orig_live.total_latency, opt_live.total_latency
    );
}

fn eval_single_in_out(k: &Kernel, x_block: &[i64]) -> Vec<i64> {
    let zero = vec![0i64; x_block.len()];
    let res = k.eval_lanes(&[x_block, &zero]).expect("eval_lanes");
    res[1].clone()
}

#[test]
fn law_1_live_dag_cost_reduction_bit_masks_shifts_and_pow2_alignment() {
    let blocks = 16;
    let x_data = build_boundary_and_splitmix_blocks(blocks, 0x243f_6a88_85a3_08d3);
    let zeros = vec![0i64; blocks * 8];
    let inputs = vec![x_data, zeros];

    let cases: &[(&str, &str, &str)] = &[
        (
            "chained_and_mask",
            r#"
pub fn chained_and_mask(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] & 0x00FF_FF0Fu64) & 0x000F_FFFFu64;
    }
}
"#,
            r#"
pub fn chained_and_mask(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = ((x[k] & 0x00FF_FF0Fu64) & 0x000F_FFFFu64) ^ 1u64;
    }
}
"#,
        ),
        (
            "chained_or_mask",
            r#"
pub fn chained_or_mask(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] | 0x0000_0F00u64) | 0x0000_00F0u64;
    }
}
"#,
            r#"
pub fn chained_or_mask(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = ((x[k] | 0x0000_0F00u64) | 0x0000_00F0u64) ^ 1u64;
    }
}
"#,
        ),
        (
            "chained_xor_mask",
            r#"
pub fn chained_xor_mask(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] ^ 0x0000_55AAu64) ^ 0x0000_AA55u64;
    }
}
"#,
            r#"
pub fn chained_xor_mask(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = ((x[k] ^ 0x0000_55AAu64) ^ 0x0000_AA55u64) ^ 1u64;
    }
}
"#,
        ),
        (
            "idempotent_bit_identities",
            r#"
pub fn idempotent_bit_identities(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        let a = x[k] & x[k];
        let b = x[k] | x[k];
        let z = x[k] ^ x[k];
        out[k] = (a & b) | z;
    }
}
"#,
            r#"
pub fn idempotent_bit_identities(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = x[k] ^ 1u64;
    }
}
"#,
        ),
        (
            "nested_u64_shr_4_4",
            r#"
pub fn nested_u64_shr_4_4(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] >> 4) >> 4;
    }
}
"#,
            r#"
pub fn nested_u64_shr_4_4(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = ((x[k] >> 4) >> 4) ^ 1u64;
    }
}
"#,
        ),
        (
            "nested_i64_shr_4_4",
            r#"
pub fn nested_i64_shr_4_4(x: &[i64; 8], out: &mut [i64; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] >> 4) >> 4;
    }
}
"#,
            r#"
pub fn nested_i64_shr_4_4(x: &[i64; 8], out: &mut [i64; 8]) {
    for k in 0..8usize {
        out[k] = ((x[k] >> 4) >> 4) ^ 1;
    }
}
"#,
        ),
        (
            "nested_u64_shl_3_5",
            r#"
pub fn nested_u64_shl_3_5(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] << 3) << 5;
    }
}
"#,
            r#"
pub fn nested_u64_shl_3_5(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = ((x[k] << 3) << 5) ^ 1u64;
    }
}
"#,
        ),
        (
            "pow2_align_u64_5",
            r#"
pub fn pow2_align_u64_5(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] >> 5) << 5;
    }
}
"#,
            r#"
pub fn pow2_align_u64_5(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = ((x[k] >> 5) << 5) ^ 1u64;
    }
}
"#,
        ),
        (
            "pow2_align_u32_5",
            r#"
pub fn pow2_align_u32_5(x: &[u32; 8], out: &mut [u32; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] >> 5) << 5;
    }
}
"#,
            r#"
pub fn pow2_align_u32_5(x: &[u32; 8], out: &mut [u32; 8]) {
    for k in 0..8usize {
        out[k] = ((x[k] >> 5) << 5) ^ 1u32;
    }
}
"#,
        ),
        (
            "pow2_align_u64_62",
            r#"
pub fn pow2_align_u64_62(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] >> 62) << 62;
    }
}
"#,
            r#"
pub fn pow2_align_u64_62(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = ((x[k] >> 62) << 62) ^ 1u64;
    }
}
"#,
        ),
        (
            "pow2_clear_high_u64_5",
            r#"
pub fn pow2_clear_high_u64_5(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] << 5) >> 5;
    }
}
"#,
            r#"
pub fn pow2_clear_high_u64_5(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = ((x[k] << 5) >> 5) ^ 1u64;
    }
}
"#,
        ),
    ];

    for &(name, src, mutated) in cases {
        check_live_cost_reduction(name, src, mutated, &inputs, blocks);
    }
}

#[test]
fn law_2_splitmix64_boundary_checksum_and_signed_sar_soundness() {
    let blocks = 64;
    let x_data = build_boundary_and_splitmix_blocks(blocks, 0x1319_8a2e_0370_7344);
    let zeros = vec![0i64; blocks * 8];
    let inputs = vec![x_data.clone(), zeros];

    let signed_sext_src = r#"
pub fn signed_sext32(x: &[i64; 8], out: &mut [i64; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] << 32) >> 32;
    }
}
"#;
    let unsigned_zext_src = r#"
pub fn unsigned_zext32(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] << 32) >> 32;
    }
}
"#;

    let s_orig = parse_rust_kernel(signed_sext_src).expect("parse signed sext32");
    let s_opt = optimize_kernel(&s_orig).expect("opt signed sext32");
    let u_orig = parse_rust_kernel(unsigned_zext_src).expect("parse unsigned zext32");
    let u_opt = optimize_kernel(&u_orig).expect("opt unsigned zext32");

    let (s_orig_ck, _) = eval_primary_output_checksum(&s_orig, &inputs, blocks).expect("s_orig ck");
    let (s_opt_ck, _) = eval_primary_output_checksum(&s_opt, &inputs, blocks).expect("s_opt ck");
    let (u_orig_ck, _) = eval_primary_output_checksum(&u_orig, &inputs, blocks).expect("u_orig ck");
    let (u_opt_ck, _) = eval_primary_output_checksum(&u_opt, &inputs, blocks).expect("u_opt ck");

    assert_eq!(s_orig_ck, s_opt_ck, "signed ((x << 32) >> 32) must preserve exact checksum");
    assert_eq!(u_orig_ck, u_opt_ck, "unsigned ((x << 32) >> 32) must preserve exact checksum");
    assert_ne!(
        s_opt_ck, u_opt_ck,
        "signed arithmetic ((x << 32) >> 32) must NOT collapse to unsigned 32-bit mask"
    );

    let probe: [i64; 8] = [
        0x0000_0000_8000_0000i64,
        -1,
        i64::MIN,
        u32::MAX as i64,
        i32::MIN as i64,
        0x7FFF_FFFF,
        0x8000_0001u64 as i64,
        0,
    ];
    let s_out = eval_single_in_out(&s_opt, &probe);
    let u_out = eval_single_in_out(&u_opt, &probe);
    for lane in 0..8 {
        let expect_s = (probe[lane] << 32) >> 32;
        let expect_u = (((probe[lane] as u64) << 32) >> 32) as i64;
        assert_eq!(s_out[lane], expect_s, "signed sext32 lane {lane} mismatch");
        assert_eq!(u_out[lane], expect_u, "unsigned zext32 lane {lane} mismatch");
    }
    assert_ne!(s_out[0], u_out[0], "bit-31 sign extension must differ from unsigned mask");
    assert_eq!(s_out[0], -0x8000_0000i64);
    assert_eq!(u_out[0], 0x8000_0000i64);

    let parity_cases: &[(&str, &str, fn(i64) -> i64)] = &[
        (
            "signed_align_5",
            r#"
pub fn signed_align_5(x: &[i64; 8], out: &mut [i64; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] >> 5) << 5;
    }
}
"#,
            |v| (v >> 5) << 5,
        ),
        (
            "unsigned_align_5",
            r#"
pub fn unsigned_align_5(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] >> 5) << 5;
    }
}
"#,
            |v| (((v as u64) >> 5) << 5) as i64,
        ),
        (
            "unsigned_align_62",
            r#"
pub fn unsigned_align_62(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] >> 62) << 62;
    }
}
"#,
            |v| (((v as u64) >> 62) << 62) as i64,
        ),
        (
            "unsigned_u32_align_5",
            r#"
pub fn unsigned_u32_align_5(x: &[u32; 8], out: &mut [u32; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] >> 5) << 5;
    }
}
"#,
            |v| ((((v as u32) >> 5) << 5) as u64) as i64,
        ),
        (
            "signed_nested_shr_4_4",
            r#"
pub fn signed_nested_shr_4_4(x: &[i64; 8], out: &mut [i64; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] >> 4) >> 4;
    }
}
"#,
            |v| (v >> 4) >> 4,
        ),
        (
            "unsigned_nested_shr_4_4",
            r#"
pub fn unsigned_nested_shr_4_4(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] >> 4) >> 4;
    }
}
"#,
            |v| (((v as u64) >> 4) >> 4) as i64,
        ),
        (
            "chained_masks_mix",
            r#"
pub fn chained_masks_mix(x: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        let a = (x[k] & 0xFFFF_00FFu64) & 0x0FFF_FFFFu64;
        let b = (a | 0x0000_00F0u64) | 0x0000_0F00u64;
        out[k] = (b ^ 0x00AA_0055u64) ^ 0x0055_00AAu64;
    }
}
"#,
            |v| {
                let a = (v as u64 & 0xFFFF_00FFu64) & 0x0FFF_FFFFu64;
                let b = (a | 0x0000_00F0u64) | 0x0000_0F00u64;
                ((b ^ 0x00AA_0055u64) ^ 0x0055_00AAu64) as i64
            },
        ),
    ];

    for &(name, src, ref_fn) in parity_cases {
        let orig = parse_rust_kernel(src).unwrap_or_else(|e| panic!("parse {name}: {e}"));
        let opt = optimize_kernel(&orig).unwrap_or_else(|e| panic!("opt {name}: {e}"));
        let (ck_orig, _) = eval_primary_output_checksum(&orig, &inputs, blocks).expect("ck orig");
        let (ck_opt, _) = eval_primary_output_checksum(&opt, &inputs, blocks).expect("ck opt");
        assert_eq!(ck_orig, ck_opt, "{name}: checksum mismatch between orig and opt");

        for b in 0..blocks {
            let slice = &x_data[b * 8..(b + 1) * 8];
            let got = eval_single_in_out(&opt, slice);
            for lane in 0..8 {
                assert_eq!(got[lane], ref_fn(slice[lane]), "{name}: block {b} lane {lane} mismatch");
            }
        }
    }
}

#[test]
fn law_3_rust_fe_table_driven_ops_methods_casts_and_const_parity() {
    let int_methods_src = r#"
const BASE_OFF: i64 = (10 + 6) * 2 - 4;

pub fn int_method_table_kernel(a: &[u32; 8], b: &[u32; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        let x = a[k];
        let y = b[k];
        let w = x.wrapping_add(y).wrapping_sub(3u32).wrapping_mul(5u32);
        let s = x.saturating_add(y).saturating_sub(1u32);
        let sh = x.wrapping_shl(3u32) ^ y.wrapping_shr(2u32);
        let rot = x.rotate_left(7u32) ^ y.rotate_right(5u32);
        let bits = x.count_ones() + y.leading_zeros() + x.trailing_zeros();
        let sw = x.swap_bytes();
        let mm = x.min(y) + x.max(y) + x.abs_diff(y);
        let dc = x.div_ceil(4u32);
        let sneg = (x as i32).wrapping_neg().abs() as u32;
        let lim = (u16::MAX as u32) ^ (i32::MAX as u32 & 0xFFu32);
        out[k] = (w as u64)
            .wrapping_add(s as u64)
            .wrapping_add(sh as u64)
            .wrapping_add(rot as u64)
            .wrapping_add(bits as u64)
            .wrapping_add(sw as u64)
            .wrapping_add(mm as u64)
            .wrapping_add(dc as u64)
            .wrapping_add(sneg as u64)
            .wrapping_add(lim as u64)
            .wrapping_add(BASE_OFF as u64);
    }
}
"#;

    let orig = parse_rust_kernel(int_methods_src).expect("parse int_method_table_kernel");
    let opt = optimize_kernel(&orig).expect("opt int_method_table_kernel");

    let a_vals: [i64; 8] = [0, 1, 7, 42, 0x1234_5678, 0x7FFF_0001, 0x8000_0005u32 as i64, u32::MAX as i64];
    let b_vals: [i64; 8] = [1, 2, 13, 99, 0x9ABC_DEF0u32 as i64, 0x0001_FFFF, 0xFFFF_0000u32 as i64, 17];
    let z_vals = [0i64; 8];

    let orig_out = &orig.eval_lanes(&[&a_vals, &b_vals, &z_vals]).expect("eval orig int")[2];
    let opt_out = &opt.eval_lanes(&[&a_vals, &b_vals, &z_vals]).expect("eval opt int")[2];
    assert_eq!(orig_out, opt_out, "optimized int_method_table_kernel diverged");

    let base_off: u64 = ((10 + 6) * 2 - 4) as u64;
    for lane in 0..8 {
        let x = a_vals[lane] as u32;
        let y = b_vals[lane] as u32;
        let w = x.wrapping_add(y).wrapping_sub(3u32).wrapping_mul(5u32);
        let s = x.saturating_add(y).saturating_sub(1u32);
        let sh = x.wrapping_shl(3u32) ^ y.wrapping_shr(2u32);
        let rot = x.rotate_left(7u32) ^ y.rotate_right(5u32);
        let bits = x.count_ones() + y.leading_zeros() + x.trailing_zeros();
        let sw = x.swap_bytes();
        let mm = x.min(y) + x.max(y) + x.abs_diff(y);
        let dc = x.div_ceil(4u32);
        let sneg = (x as i32).wrapping_neg().abs() as u32;
        let lim = (u16::MAX as u32) ^ (i32::MAX as u32 & 0xFFu32);
        let expected = (w as u64)
            .wrapping_add(s as u64)
            .wrapping_add(sh as u64)
            .wrapping_add(rot as u64)
            .wrapping_add(bits as u64)
            .wrapping_add(sw as u64)
            .wrapping_add(mm as u64)
            .wrapping_add(dc as u64)
            .wrapping_add(sneg as u64)
            .wrapping_add(lim as u64)
            .wrapping_add(base_off);
        assert_eq!(opt_out[lane] as u64, expected, "int method table lane {lane} mismatch");
    }

    let f32_src = r#"
pub fn f32_table_kernel(a: &[f32; 8], b: &[f32; 8], out: &mut [f32; 8]) {
    for k in 0..8usize {
        let sum = a[k] + b[k];
        let diff = (a[k] - b[k]).abs();
        let prod = a[k] * b[k];
        let quot = prod / (b[k].abs() + 1.0f32);
        let root = (diff + 1.0f32).sqrt();
        out[k] = sum.max(root).min(quot + 16.0f32);
    }
}
"#;
    let f_orig = parse_rust_kernel(f32_src).expect("parse f32_table_kernel");
    let f_opt = optimize_kernel(&f_orig).expect("opt f32_table_kernel");
    let fa: [f32; 8] = [-4.5, -1.0, 0.0, 1.5, 3.25, 8.0, 12.5, 25.0];
    let fb: [f32; 8] = [2.0, -3.0, 0.5, 4.0, -1.25, 2.5, 5.0, 10.0];
    let fz = [0.0f32; 8];
    let f_orig_out = &f_orig.eval_f32(&[&fa, &fb, &fz]).expect("eval orig f32")[2];
    let f_opt_out = &f_opt.eval_f32(&[&fa, &fb, &fz]).expect("eval opt f32")[2];
    for lane in 0..8 {
        let sum = fa[lane] + fb[lane];
        let diff = (fa[lane] - fb[lane]).abs();
        let prod = fa[lane] * fb[lane];
        let quot = prod / (fb[lane].abs() + 1.0f32);
        let root = (diff + 1.0f32).sqrt();
        let expected = sum.max(root).min(quot + 16.0f32);
        assert_eq!(f_orig_out[lane].to_bits(), expected.to_bits(), "f32 orig lane {lane}");
        assert_eq!(f_opt_out[lane].to_bits(), expected.to_bits(), "f32 opt lane {lane}");
    }
}
