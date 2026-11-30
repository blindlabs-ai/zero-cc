#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use zero_cc::rust_fe::kernel_reg_budget;
use zero_cc::{
    catalyze_rust_source, compile_kernel_direct, compile_standalone_elf_exec, default_cpu_specs,
    parse_rust_kernel, parse_rust_pipeline, verify_elf64_executable, verify_elf64_object,
    BlockerErrorKind, Kernel, RegBudget, TargetIsa,
};

fn verify_direct_elf(k: &Kernel) {
    let kb = kernel_reg_budget(k, RegBudget::default());
    let obj = compile_kernel_direct(k, kb, TargetIsa::X86_64)
        .unwrap_or_else(|e| panic!("direct obj failed for {}: {e}", k.name));
    let exe = compile_standalone_elf_exec(k, kb, TargetIsa::X86_64, &[])
        .unwrap_or_else(|e| panic!("direct exec failed for {}: {e}", k.name));
    assert!(obj.zero_spills && exe.zero_spills, "spill detected in {}", k.name);
    verify_elf64_object(&obj.elf_bytes).unwrap_or_else(|e| panic!("bad obj {}: {e}", k.name));
    verify_elf64_executable(&exe.elf_bytes).unwrap_or_else(|e| panic!("bad exe {}: {e}", k.name));
}

fn eval_named(k: &Kernel, init: &[(&str, &[i64])]) -> BTreeMap<String, Vec<i64>> {
    let mut bufs = Vec::with_capacity(k.bufs.len());
    for b in &k.bufs {
        let mut lane_vals = vec![0i64; usize::from(b.lanes)];
        if let Some((_, src)) = init.iter().find(|(n, _)| *n == b.name) {
            for (dst, &val) in lane_vals.iter_mut().zip(src.iter()) {
                *dst = val;
            }
        }
        bufs.push(lane_vals);
    }
    let refs: Vec<&[i64]> = bufs.iter().map(Vec::as_slice).collect();
    let res = k.eval_lanes(&refs).unwrap_or_else(|e| panic!("eval_lanes {}: {e}", k.name));
    k.bufs.iter().zip(res).map(|(b, v)| (b.name.clone(), v)).collect()
}

#[test]
fn ir1_mealy_while_types_arrays_bitops_and_rejections() {
    let while_src = r#"
pub fn mealy_while(a: &[u32; 8], tag: i8, off: isize, out: &mut [u32; 8]) {
    let mut scratch = [0u32; 8];
    let mut i: usize = 0;
    let mut acc: u32 = u32::from(tag as u8).wrapping_add(off as u32);
    while i < 8 && a[i] != 0 {
        let x = a[i];
        acc = acc.wrapping_add(x);
        if (x & 0x80) != 0 { break; }
        i = i + 1;
    }
    for k in 0..8usize { scratch[k] = acc.wrapping_add(k as u32); }
    for k in 0..8usize { out[k] = scratch[k] ^ 0x5A; }
}
"#;
    let kw = parse_rust_kernel(while_src).expect("parse IR-1 mealy_while");
    verify_direct_elf(&kw);
    let a_vals: [u32; 8] = [4, 7, 16, 130, 99, 0, 12, 8];
    let a_i64: Vec<i64> = a_vals.iter().map(|&v| i64::from(v)).collect();
    let rw = eval_named(&kw, &[("a", &a_i64), ("tag", &[-3]), ("off", &[5])]);
    let (mut i, mut acc) = (0usize, u32::from((-3i8) as u8).wrapping_add(5u32));
    while i < 8 && a_vals[i] != 0 {
        acc = acc.wrapping_add(a_vals[i]);
        if (a_vals[i] & 0x80) != 0 { break; }
        i += 1;
    }
    let exp_w: Vec<i64> = (0..8u32).map(|k| i64::from(acc.wrapping_add(k) ^ 0x5A)).collect();
    assert_eq!(rw["out"], exp_w, "IR-1 mealy_while parity");
    let mut a_mut = a_i64.clone();
    a_mut[2] = 17;
    assert_ne!(eval_named(&kw, &[("a", &a_mut), ("tag", &[-3]), ("off", &[5])])["out"], rw["out"]);

    let bit_src = r#"
pub fn bitops_arith(x: u32, y: u32) -> u32 {
    let b = if x.is_power_of_two() { x.trailing_zeros() } else { x.leading_zeros() };
    let m = x.wrapping_mul(3).saturating_add(x.abs_diff(y)).wrapping_add(x.count_ones());
    m.saturating_sub(b)
}
"#;
    let kb = parse_rust_kernel(bit_src).expect("parse IR-1 bitops_arith");
    verify_direct_elf(&kb);
    let xs = [0u32, 1, 8, 13, 255, 1024, u32::MAX - 2, 0x8000_0000];
    let ys = [5u32, 1, 3, 20, 128, 7, 100, 15];
    let xi: Vec<i64> = xs.iter().map(|&v| i64::from(v)).collect();
    let yi: Vec<i64> = ys.iter().map(|&v| i64::from(v)).collect();
    let rb = eval_named(&kb, &[("x", &xi), ("y", &yi)]);
    let exp_b: Vec<i64> = xs.iter().zip(ys.iter()).map(|(&x, &y)| {
        let b = if x.is_power_of_two() { x.trailing_zeros() } else { x.leading_zeros() };
        let m = x.wrapping_mul(3).saturating_add(x.abs_diff(y)).wrapping_add(x.count_ones());
        i64::from(m.saturating_sub(b))
    }).collect();
    assert_eq!(rb["out"], exp_b, "IR-1 bitops_arith parity");
    let mut xm = xi.clone();
    xm[3] = 14;
    assert_ne!(eval_named(&kb, &[("x", &xm), ("y", &yi)])["out"], rb["out"]);

    let unbounded = "pub fn bad_unbounded(a: &[u32; 8], out: &mut [u32; 8]) {\n\
        let mut i = 0usize; while a[i & 7] != 0 { i = i + 1; } out[0] = i as u32; }";
    assert!(parse_rust_kernel(unbounded).is_err(), "unbounded while must be rejected");

    let too_many_acc = r#"
pub fn bad_9_acc(x: &[u32; 8], out: &mut [u32; 8]) {
    let (mut a0, mut a1, mut a2) = (0u32, 0u32, 0u32);
    let (mut a3, mut a4, mut a5) = (0u32, 0u32, 0u32);
    let (mut a6, mut a7, mut a8) = (0u32, 0u32, 0u32);
    let mut i = 0usize;
    while i < 8 {
        let v = x[i];
        a0 = a0.wrapping_add(v); a1 = a1.wrapping_add(a0); a2 = a2.wrapping_add(a1);
        a3 = a3.wrapping_add(a2); a4 = a4.wrapping_add(a3); a5 = a5.wrapping_add(a4);
        a6 = a6.wrapping_add(a5); a7 = a7.wrapping_add(a6); a8 = a8.wrapping_add(a7);
        i = i + 1;
    }
    out[0] = a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7 ^ a8;
}"#;
    assert!(parse_rust_kernel(too_many_acc).is_err(), ">8 loop-carried accumulators must be rejected");
}

#[test]
fn ir2_mutable_struct_impl_and_non_candidate_lines() {
    let src = r#"
pub struct State {
    pub pos: usize,
    pub acc: u32,
    pub buf: [u32; 8],
}

pub fn describe_tag(label: &str) -> usize {
    label.len()
}

impl State {
    pub fn step(&mut self, bias: u32) -> u32 {
        let mut s = self.acc;
        for k in 0..8usize {
            let cur = self.buf[k].wrapping_add(bias);
            self.buf[k] = cur;
            s = s.wrapping_add(cur);
        }
        self.acc = s;
        self.pos = self.pos + 1;
        s
    }
}
"#;
    let k = parse_rust_pipeline(src, "State::step").expect("parse State::step");
    verify_direct_elf(&k);

    let buf_init = [10i64, 20, 30, 40, 50, 60, 70, 80];
    let res = eval_named(&k, &[("self_pos", &[2]), ("self_acc", &[7]), ("self_buf", &buf_init), ("bias", &[5])]);
    let exp_acc = 7 + buf_init.iter().map(|&v| v + 5).sum::<i64>();
    assert_eq!(res["out_val"][0], exp_acc, "IR-2 return value parity");
    assert_eq!(res["self_acc"][0], exp_acc, "IR-2 mutated acc parity");
    assert_eq!(res["self_pos"][0], 3, "IR-2 mutated pos parity");
    assert_eq!(res["self_buf"][2], 35, "IR-2 mutated buf[2] parity");

    let cf = eval_named(&k, &[("self_pos", &[2]), ("self_acc", &[7]), ("self_buf", &buf_init), ("bias", &[6])]);
    assert_ne!(cf["out_val"][0], res["out_val"][0], "IR-2 counterfactual bias mutation must change output");

    let specs = default_cpu_specs().expect("cpu specs");
    let profile = &specs[0];
    let report = catalyze_rust_source("state_mealy.rs", src, profile).expect("catalyze IR-2");
    assert_eq!(report.skipped_non_candidates, 1, "&str item must be NonCandidate");
    assert_eq!(report.blockers.len(), 0, "no blockers expected for IR-2 source");
    assert_eq!(report.kernels.len(), 1, "State::step must compile");
    assert_eq!(report.kernels[0].fn_name, "step");
    assert_eq!(report.kernels[0].line, 13, "exact source line number must be preserved");
}

#[test]
fn ir3_total_checked_guards_and_unguarded_rejections() {
    let guard_src = r#"
pub fn safe_lut_div(lut: &[u32; 16], idx: usize, d: u32) -> Result<u32, ()> {
    if idx >= 16 || d == 0 { return Err(()); }
    Ok(lut[idx] / d)
}
"#;
    let k_guard = parse_rust_kernel(guard_src).expect("parse safe_lut_div");
    verify_direct_elf(&k_guard);
    let lut: Vec<i64> = (0..16).map(|i| (i + 1) * 12).collect();
    let ok_res = eval_named(&k_guard, &[("lut", &lut), ("idx", &[3]), ("d", &[4])]);
    assert_eq!(ok_res["out_ok"][0], 1);
    assert_eq!(ok_res["out_val"][0], 12);
    let oob_res = eval_named(&k_guard, &[("lut", &lut), ("idx", &[20]), ("d", &[4])]);
    assert_eq!(oob_res["out_ok"][0], 0, "idx==20 must fail closed without trap");
    let div0_res = eval_named(&k_guard, &[("lut", &lut), ("idx", &[3]), ("d", &[0])]);
    assert_eq!(div0_res["out_ok"][0], 0, "d==0 must fail closed without trap");
    let cf_res = eval_named(&k_guard, &[("lut", &lut), ("idx", &[4]), ("d", &[4])]);
    assert_ne!(cf_res["out_val"][0], ok_res["out_val"][0], "IR-3 counterfactual idx must alter value");

    let let_else_src = r#"
pub fn safe_get_copy(lut: &[u32; 16], idx: usize) -> Result<u32, ()> {
    let Some(v) = lut.get(idx).copied() else { return Err(()); };
    Ok(v.wrapping_add(7))
}
"#;
    let k_get = parse_rust_kernel(let_else_src).expect("parse safe_get_copy");
    verify_direct_elf(&k_get);
    let g_ok = eval_named(&k_get, &[("lut", &lut), ("idx", &[2])]);
    assert_eq!((g_ok["out_ok"][0], g_ok["out_val"][0]), (1, 43));
    let g_oob = eval_named(&k_get, &[("lut", &lut), ("idx", &[20])]);
    assert_eq!(g_oob["out_ok"][0], 0);

    let checked_chain_src = r#"
pub fn checked_div_add(a: u32, b: u32) -> Option<u32> {
    a.checked_div(b)?.checked_add(1)
}
"#;
    let k_chain = parse_rust_kernel(checked_chain_src).expect("parse checked_div_add");
    verify_direct_elf(&k_chain);
    let a_lanes = [20i64, 15, 100, u32::MAX as i64, 9, 0, 42, 8];
    let b_lanes = [4i64, 0, 5, 1, 3, 7, 0, 2];
    let c_res = eval_named(&k_chain, &[("a", &a_lanes), ("b", &b_lanes)]);
    for lane in 0..8 {
        let native = (a_lanes[lane] as u32).checked_div(b_lanes[lane] as u32).and_then(|q| q.checked_add(1));
        assert_eq!(c_res["out_ok"][lane], i64::from(native.is_some()), "lane {lane} ok parity");
        if let Some(v) = native { assert_eq!(c_res["out"][lane], i64::from(v), "lane {lane} val parity"); }
    }

    let specs = default_cpu_specs().expect("cpu specs");
    let profile = &specs[0];
    let bad_oob = "pub fn u_oob(lut: &[u32; 16], idx: usize) -> Result<u32, ()> { Ok(lut[idx]) }";
    let rep_oob = catalyze_rust_source("bad_oob.rs", bad_oob, profile).expect("catalyze bad_oob");
    assert_eq!(rep_oob.blockers.len(), 1);
    assert_eq!(rep_oob.blockers[0].error_kind, BlockerErrorKind::OutOfBounds);

    let bad_off1 = "pub fn u_off1(lut: &[u32; 16], idx: usize) -> Result<u32, ()> {\n\
        if idx > 16 { return Err(()); } Ok(lut[idx]) }";
    let rep_off1 = catalyze_rust_source("bad_off1.rs", bad_off1, profile).expect("catalyze bad_off1");
    assert_eq!(rep_off1.blockers.len(), 1);
    assert_eq!(rep_off1.blockers[0].error_kind, BlockerErrorKind::OutOfBounds);

    let bad_div = "pub fn u_div(a: u32, d: u32) -> Result<u32, ()> { Ok(a / d) }";
    let rep_div = catalyze_rust_source("bad_div.rs", bad_div, profile).expect("catalyze bad_div");
    assert_eq!(rep_div.blockers.len(), 1);
    assert_eq!(rep_div.blockers[0].error_kind, BlockerErrorKind::DivByZero);
}

#[test]
fn ir4_const_helpers_self_consts_result_chain_and_depth4() {
    let make_src = |seed_c: u32| format!(
        r#"
pub struct Pipe;
impl Pipe {{
    const SEED: u32 = {seed_c};
    const fn bias0() -> u32 {{ Self::SEED }}
    const fn sum12(
        a0: u32, a1: u32, a2: u32, a3: u32, a4: u32, a5: u32,
        a6: u32, a7: u32, a8: u32, a9: u32, a10: u32, a11: u32,
    ) -> u32 {{
        a0.wrapping_add(a1).wrapping_add(a2).wrapping_add(a3)
            .wrapping_add(a4).wrapping_add(a5).wrapping_add(a6).wrapping_add(a7)
            .wrapping_add(a8).wrapping_add(a9).wrapping_add(a10).wrapping_add(a11)
    }}
    fn d4(v: u32) -> Result<u32, ()> {{ Ok(v.wrapping_add(Self::bias0())) }}
    fn d3(v: u32) -> Result<u32, ()> {{ let t = Self::d4(v)?; Ok(t ^ 0x55) }}
    fn d2(v: u32, d: u32) -> Result<u32, ()> {{
        if d == 0 {{ return Err(()); }}
        let t = Self::d3(v)?;
        Ok(t / d)
    }}
    fn d1(v: u32, d: u32) -> Result<u32, ()> {{
        let t = Self::d2(v, d)?;
        Ok(Self::sum12(t, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11))
    }}
}}
pub fn entry_chain(x: u32, d: u32) -> Result<u32, ()> {{
    Pipe::d1(x, d)
}}
"#
    );
    let k = parse_rust_pipeline(&make_src(17), "entry_chain").expect("parse IR-4 entry_chain");
    verify_direct_elf(&k);

    let x_lanes = [10i64, 25, 0, 100, 7, 512, 33, 99];
    let d_lanes = [2i64, 0, 3, 5, 1, 4, 0, 7];
    let res = eval_named(&k, &[("x", &x_lanes), ("d", &d_lanes)]);
    for lane in 0..8 {
        let (x, d) = (x_lanes[lane] as u32, d_lanes[lane] as u32);
        if d == 0 {
            assert_eq!(res["out_ok"][lane], 0, "IR-4 div0 fail closed lane {lane}");
        } else {
            let expected = (((x.wrapping_add(17) ^ 0x55) / d).wrapping_add(66)) as i64;
            assert_eq!(res["out_ok"][lane], 1, "IR-4 ok lane {lane}");
            assert_eq!(res["out"][lane], expected, "IR-4 parity lane {lane}");
        }
    }

    let k_cf = parse_rust_pipeline(&make_src(19), "entry_chain").expect("parse IR-4 counterfactual");
    let cf = eval_named(&k_cf, &[("x", &x_lanes), ("d", &d_lanes)]);
    assert_ne!(cf["out"], res["out"], "IR-4 counterfactual Self::SEED mutation must change output");
}
