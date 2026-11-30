#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use zero_cc::{
    compile_kernel, compile_kernel_direct, compile_standalone_elf_exec, optimize_kernel,
    parse_rust_kernel, verify_elf64_executable, CompileError, Domain, Kernel, Op, RegBudget,
    TargetIsa, X86VectorMode, LANES,
};

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zero_cc_usize_mersenne_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", not(miri)))]
fn run_et_exec_u64(dir: &Path, tag: &str, kernel: &Kernel, inputs: &[&[i64]], expected_u64: &[u64]) {
    let budget = zero_cc::rust_fe::kernel_reg_budget(kernel, RegBudget::default());
    let exec = compile_standalone_elf_exec(kernel, budget, TargetIsa::X86_64, inputs)
        .unwrap_or_else(|e| panic!("{tag}: compile_standalone_elf_exec failed: {e:?}"));
    assert!(exec.zero_spills, "{tag}: expected zero spills");
    assert_eq!(exec.direct_share_pct, 100, "{tag}: expected 100% direct ET_EXEC");
    verify_elf64_executable(&exec.elf_bytes).unwrap_or_else(|e| panic!("{tag}: verify_elf64_executable: {e:?}"));

    let bin_path = dir.join(tag);
    fs::write(&bin_path, &exec.elf_bytes).expect("write ET_EXEC");
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(&bin_path, fs::Permissions::from_mode(0o755)).expect("chmod +x");

    let mut out_opt = None;
    for _ in 0..16 {
        match Command::new(&bin_path).output() {
            Ok(o) => { out_opt = Some(o); break; }
            Err(e) if e.raw_os_error() == Some(26) => std::thread::sleep(std::time::Duration::from_millis(2)),
            Err(e) => panic!("{tag}: run ET_EXEC failed: {e}"),
        }
    }
    let out = out_opt.unwrap_or_else(|| panic!("{tag}: run ET_EXEC failed: Text file busy after retries"));
    let mut expected_bytes = Vec::with_capacity(expected_u64.len() * 8);
    for &v in expected_u64 {
        expected_bytes.extend_from_slice(&v.to_le_bytes());
    }
    assert_eq!(
        out.stdout.as_slice(),
        expected_bytes.as_slice(),
        "{tag}: live ET_EXEC output mismatch vs native Rust oracle"
    );
    let expected_exit = (expected_bytes.iter().fold(0u64, |a, &b| a + u64::from(b)) & 0x7F) as i32;
    assert_eq!(out.status.code(), Some(expected_exit), "{tag}: exit code mismatch");
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64", not(miri))))]
fn run_et_exec_u64(_dir: &Path, _tag: &str, _kernel: &Kernel, _inputs: &[&[i64]], _expected_u64: &[u64]) {}

fn eval_u64_blocks(kernel: &Kernel, xs: &[u64], ys: Option<&[u64]>) -> Vec<u64> {
    assert_eq!(xs.len() % LANES, 0);
    let mut out = Vec::with_capacity(xs.len());
    let zero_out = [0i64; LANES];
    for blk in 0..(xs.len() / LANES) {
        let base = blk * LANES;
        let x_blk: Vec<i64> = xs[base..base + LANES].iter().map(|&v| v as i64).collect();
        let res = if let Some(y_all) = ys {
            let y_blk: Vec<i64> = y_all[base..base + LANES].iter().map(|&v| v as i64).collect();
            kernel.eval(&[x_blk.as_slice(), y_blk.as_slice(), &zero_out]).expect("kernel.eval 2-arg")
        } else {
            kernel.eval(&[x_blk.as_slice(), &zero_out]).expect("kernel.eval 1-arg")
        };
        let out_buf = res.last().expect("output buffer");
        for &v in out_buf.iter().take(LANES) {
            out.push(v as u64);
        }
    }
    out
}

fn compile_and_run_emit_rust(dir: &Path, tag: &str, rust_body: &str, harness_main: &str) {
    let rs_path = dir.join(format!("{tag}.rs"));
    let bin_path = dir.join(format!("{tag}_rustc_bin"));
    let full = format!("#![forbid(unsafe_code)]\n{rust_body}\n{harness_main}\n");
    fs::write(&rs_path, &full).expect("write emit_rust harness");
    let build = Command::new("rustc")
        .args(["-O", "-D", "warnings", "-o"])
        .arg(&bin_path)
        .arg(&rs_path)
        .output()
        .expect("invoke rustc");
    assert!(
        build.status.success(),
        "{tag}: rustc failed on emit_rust:\n{}\n--- SOURCE ---\n{full}",
        String::from_utf8_lossy(&build.stderr)
    );
    let run = Command::new(&bin_path).output().expect("run emit_rust binary");
    assert!(
        run.status.success(),
        "{tag}: emit_rust binary failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn law_1_mersenne_k2_to_k63_all_7_boundaries_ir_emit_rust_and_et_exec() {
    let dir = temp_dir("law1_mersenne");
    let mut rng = SplitMix64(0x6363_2026_1129_0001);

    // Sweep EVERY k in 2..=63 (62 Mersenne divisors d = 2^k - 1) for BOTH % and /!
    for k in 2u32..=63u32 {
        let d: u64 = (1u64 << k) - 1;
        let two_d: u64 = d.wrapping_mul(2);
        let pts: [u64; LANES] = [0, d - 1, d, 1u64 << 63, two_d - 1, two_d, u64::MAX, 1];
        let pts_i64: Vec<i64> = pts.iter().map(|&v| v as i64).collect();
        let zero_i64 = [0i64; LANES];

        for &(is_rem, op_sym, fname) in &[(true, "%", "mersenne_rem"), (false, "/", "mersenne_div")] {
            let src = format!(
                "pub fn {fname}_k{k}(x: usize) -> usize {{ x {op_sym} {d}usize }}"
            );
            let kern = parse_rust_kernel(&src).unwrap_or_else(|e| panic!("k={k} {op_sym}: parse failed: {e:?}"));
            let budget = zero_cc::rust_fe::kernel_reg_budget(&kern, RegBudget::default());
            let ck = compile_kernel(&kern, budget)
                .unwrap_or_else(|e| panic!("k={k} {op_sym}: compile_kernel failed: {e:?}"));

            assert_eq!(kern.cost().divs_rems, 0, "k={k} {op_sym}: expected 0 raw div/rem ops");
            assert_eq!(ck.optimized_cost.divs_rems, 0, "k={k} {op_sym}: expected 0 opt div/rem ops");
            assert!(!ck.rust_source.contains(" / ") && !ck.rust_source.contains(" % "),
                "k={k} {op_sym}: emit_rust must not contain / or %:\n{}", ck.rust_source);

            let exp: Vec<u64> = pts.iter().map(|&x| if is_rem { x % d } else { x / d }).collect();
            let got_raw = eval_u64_blocks(&kern, &pts, None);
            let got_opt = eval_u64_blocks(&ck.optimized, &pts, None);
            assert_eq!(got_raw, exp, "k={k} (d={d}) {op_sym}: raw IR mismatch on 7 Mersenne boundaries");
            assert_eq!(got_opt, exp, "k={k} (d={d}) {op_sym}: opt IR mismatch on 7 Mersenne boundaries");

            // Verify zero-spill direct ELF64 and live ET_EXEC bit-exact parity for every k in 2..=63.
            let obj = compile_kernel_direct(&kern, budget, TargetIsa::X86_64)
                .unwrap_or_else(|e| panic!("k={k} {op_sym}: compile_kernel_direct failed: {e:?}"));
            assert!(obj.zero_spills, "k={k} {op_sym}: expected zero spills");
            run_et_exec_u64(
                &dir,
                &format!("{fname}_k{k}"),
                &kern,
                &[pts_i64.as_slice(), &zero_i64],
                &exp,
            );

            // Compile and run emit_rust output via rustc on critical Mersenne widths.
            if matches!(k, 2 | 8 | 31 | 32 | 33 | 62 | 63) {
                let harness = format!(
                    "fn main() {{\n    let x: [u64; 8] = {:?};\n    let mut out = [0u64; 8];\n    {fname}_k{k}(&x, &mut out);\n    let exp: [u64; 8] = {:?};\n    for i in 0..8 {{ assert_eq!(out[i], exp[i], \"k={k} lane {{i}}\"); }}\n}}",
                    pts, exp
                );
                compile_and_run_emit_rust(&dir, &format!("emit_{fname}_k{k}"), &ck.rust_source, &harness);
            }
        }
    }

    // 4,096 SplitMix64 inputs on k in {2, 8, 32, 63} for both % and /.
    let samples: Vec<u64> = (0..4096).map(|_| rng.next_u64()).collect();
    let samples_i64: Vec<i64> = samples.iter().map(|&v| v as i64).collect();
    let zeros_4096 = vec![0i64; 4096];
    for &k in &[2u32, 8, 32, 63] {
        let d = (1u64 << k) - 1;
        for &(is_rem, op_sym, tag) in &[(true, "%", "rem"), (false, "/", "div")] {
            let src = format!("pub fn sm_{tag}_k{k}(x: u64) -> u64 {{ x {op_sym} {d}u64 }}");
            let kern = parse_rust_kernel(&src).expect("parse splitmix mersenne");
            let exp: Vec<u64> = samples.iter().map(|&x| if is_rem { x % d } else { x / d }).collect();
            assert_eq!(eval_u64_blocks(&kern, &samples, None), exp, "SplitMix64 4096 IR mismatch k={k} {op_sym}");
            run_et_exec_u64(&dir, &format!("sm_{tag}_k{k}"), &kern, &[&samples_i64, &zeros_4096], &exp);
        }
    }

    // Counterfactual knockout #1 (k=63): replacing Op::Ushr with signed Op::Shr MUST fail at x=u64::MAX and x=d!
    let d63 = (1u64 << 63) - 1;
    let k63_src = format!("pub fn k63_rem(x: u64) -> u64 {{ x % {d63}u64 }}");
    let k63 = parse_rust_kernel(&k63_src).expect("parse k63");
    let mut k63_bad = k63.clone();
    let mut replaced = 0usize;
    for node in &mut k63_bad.nodes {
        if let Op::Ushr(a, s) = *node {
            *node = Op::Shr(a, s);
            replaced += 1;
        }
    }
    assert!(replaced > 0, "k=63 Mersenne kernel must contain explicit Op::Ushr nodes");
    let bad_pts = [0u64, d63 - 1, d63, 1u64 << 63, d63 * 2 - 1, d63 * 2, u64::MAX, 1];
    let good_res = eval_u64_blocks(&k63, &bad_pts, None);
    let bad_res = eval_u64_blocks(&k63_bad, &bad_pts, None);
    assert_eq!(good_res[2], 0, "true (2^63-1) % (2^63-1) == 0");
    assert_eq!(good_res[6], 1, "true u64::MAX % (2^63-1) == 1");
    assert_ne!(bad_res[2], good_res[2], "knockout: signed Shr must corrupt x = 2^63 - 1");
    assert_ne!(bad_res[6], good_res[6], "knockout: signed Shr must corrupt x = u64::MAX");

    // Counterfactual knockout #2 (k=32): 1-fold fails at x = u64::MAX (gives d instead of 0), 2-fold gives exact 0!
    let d32 = (1u64 << 32) - 1;
    let x_max = u64::MAX;
    let s1 = (x_max & d32) + (x_max >> 32);
    let one_fold_carry = (s1 + 1) >> 32;
    let one_fold_rem = (s1 + one_fold_carry) & d32;
    assert_eq!(one_fold_rem, d32, "1-fold at k=32, x=u64::MAX produces unreduced d");
    assert_ne!(one_fold_rem, x_max % d32, "1-fold counterfactual must differ from true 0");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn law_2_backward_deque_idx_boundaries_splitmix4096_and_knockouts() {
    let dir = temp_dir("law2_deque");
    let src = "pub fn backward_deque_idx(x: usize, y: usize) -> usize { x.wrapping_sub(y) % (usize::MAX >> 1) }";
    let kern = parse_rust_kernel(src).expect("parse backward_deque_idx");
    let budget = zero_cc::rust_fe::kernel_reg_budget(&kern, RegBudget::default());
    let ck = compile_kernel(&kern, budget).expect("compile backward_deque_idx");
    let opt = optimize_kernel(&kern).expect("optimize backward_deque_idx");

    assert_eq!(kern.cost().divs_rems, 0, "backward_deque_idx raw divs_rems must be 0");
    assert_eq!(opt.cost().divs_rems, 0, "backward_deque_idx opt divs_rems must be 0");

    let obj = compile_kernel_direct(&kern, budget, TargetIsa::X86_64).expect("direct elf64 backward_deque_idx");
    assert!(obj.zero_spills, "backward_deque_idx must have zero spills");
    assert_ne!(obj.vector_mode, X86VectorMode::ScalarFallback, "backward_deque_idx must vectorize (not scalar)");

    let d = usize::MAX >> 1;
    let xs = [1u64, u64::MAX, 0, u64::MAX, 0, 0, 1u64 << 63, d as u64];
    let ys = [0u64, 0, u64::MAX, u64::MAX, 1, 2, 0, 0];
    let exp: Vec<u64> = xs.iter().zip(ys.iter())
        .map(|(&x, &y)| ((x as usize).wrapping_sub(y as usize) % d) as u64)
        .collect();
    assert_eq!(exp[0], 1, "backward_deque_idx(1, 0) == 1");
    assert_eq!(exp[1], 1, "backward_deque_idx(usize::MAX, 0) == 1");
    assert_eq!(exp[2], 1, "backward_deque_idx(0, usize::MAX) == 1");
    assert_eq!(exp[3], 0, "backward_deque_idx(usize::MAX, usize::MAX) == 0");
    assert_eq!(exp[4], 1, "backward_deque_idx(0, 1) == 1");
    assert_eq!(exp[5], 0, "backward_deque_idx(0, 2) == 0");

    // Counterfactual knockout: wrapping unsigned (0 - 1) % (2^63-1) == 1 != signed (-1i64 % i64::MAX) == -1!
    let signed_wrong = (-1i64 % i64::MAX) as u64;
    assert_ne!(exp[4], signed_wrong, "counterfactual: unsigned wrapping rem 1 != signed -1");

    assert_eq!(eval_u64_blocks(&kern, &xs, Some(&ys)), exp, "raw IR mismatch on backward_deque_idx boundaries");
    assert_eq!(eval_u64_blocks(&opt, &xs, Some(&ys)), exp, "opt IR mismatch on backward_deque_idx boundaries");

    let xs_i64: Vec<i64> = xs.iter().map(|&v| v as i64).collect();
    let ys_i64: Vec<i64> = ys.iter().map(|&v| v as i64).collect();
    let z8 = [0i64; LANES];
    run_et_exec_u64(&dir, "deque_bounds", &kern, &[&xs_i64, &ys_i64, &z8], &exp);

    let harness = format!(
        "fn main() {{\n    let x: [u64; 8] = {:?};\n    let y: [u64; 8] = {:?};\n    let mut out = [0u64; 8];\n    backward_deque_idx(&x, &y, &mut out);\n    let exp: [u64; 8] = {:?};\n    for i in 0..8 {{ assert_eq!(out[i], exp[i]); }}\n}}",
        xs, ys, exp
    );
    compile_and_run_emit_rust(&dir, "emit_backward_deque_idx", &ck.rust_source, &harness);

    // 4,096 SplitMix64 (x, y) pairs bit-exact across IR + live ET_EXEC.
    let mut rng = SplitMix64(0xDE0E_1234_5678_9ABC);
    let sm_x: Vec<u64> = (0..4096).map(|_| rng.next_u64()).collect();
    let sm_y: Vec<u64> = (0..4096).map(|_| rng.next_u64()).collect();
    let sm_exp: Vec<u64> = sm_x.iter().zip(sm_y.iter())
        .map(|(&x, &y)| ((x as usize).wrapping_sub(y as usize) % d) as u64)
        .collect();
    assert_eq!(eval_u64_blocks(&kern, &sm_x, Some(&sm_y)), sm_exp, "4096 SplitMix64 IR mismatch");
    let sm_xi: Vec<i64> = sm_x.iter().map(|&v| v as i64).collect();
    let sm_yi: Vec<i64> = sm_y.iter().map(|&v| v as i64).collect();
    let sm_z = vec![0i64; 4096];
    run_et_exec_u64(&dir, "deque_sm4096", &kern, &[&sm_xi, &sm_yi, &sm_z], &sm_exp);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn law_3_unsigned_general_div_rem_msb_divisors_splitmix4096_and_checked_div() {
    let dir = temp_dir("law3_general_unsigned");
    let mut rng = SplitMix64(0xABCD_EF01_2345_6789);

    // 1. Non-Mersenne constant unsigned divisors (including MSB-set >= 2^63 and u64::MAX).
    let const_divs = [3u64, 5, 7, 10, 255, 1000, 1u64 << 63, (1u64 << 63) + 17, u64::MAX - 1, u64::MAX];
    let mut test_xs = vec![0u64, 1, 2, (1u64 << 63) - 1, 1u64 << 63, (1u64 << 63) + 17, u64::MAX - 1, u64::MAX];
    for _ in 0..(512 * LANES - 8) { test_xs.push(rng.next_u64()); }
    let test_xi: Vec<i64> = test_xs.iter().map(|&v| v as i64).collect();
    let test_z = vec![0i64; test_xs.len()];

    for (di, &d) in const_divs.iter().enumerate() {
        for &(is_rem, op_sym, tag) in &[(true, "%", "crem"), (false, "/", "cdiv")] {
            let src = format!("pub fn {tag}_{di}(x: u64) -> u64 {{ x {op_sym} {d}u64 }}");
            let kern = parse_rust_kernel(&src).unwrap_or_else(|e| panic!("d={d} {op_sym}: {e:?}"));
            let exp: Vec<u64> = test_xs.iter().map(|&x| if is_rem { x % d } else { x / d }).collect();
            assert_eq!(eval_u64_blocks(&kern, &test_xs, None), exp, "const d={d} {op_sym} IR mismatch");
            run_et_exec_u64(&dir, &format!("{tag}_{di}"), &kern, &[&test_xi, &test_z], &exp);
            if is_rem && matches!(d, 3 | 5 | 7 | 10 | 255 | 9_223_372_036_854_775_825) {
                for blks in 1..=8usize {
                    let n = blks * LANES;
                    run_et_exec_u64(&dir, &format!("{tag}_{di}_b{blks}"), &kern, &[&test_xi[..n], &test_z[..n]], &exp[..n]);
                }
                if d == 5 {
                    let mut bad_zero_tail = exp.clone();
                    for v in &mut bad_zero_tail[2 * LANES..] { *v = 0; }
                    assert_ne!(exp, bad_zero_tail, "counterfactual knockout: zeroing blocks >= 2 must fail");
                }
            }
        }
    }

    // 2. Variable unsigned / and % with MSB-set divisors (2^63, 2^63 + 17, u64::MAX - 1, u64::MAX) + 4,096 SplitMix64.
    let mut var_x = vec![
        0u64, u64::MAX, 1u64 << 63, (1u64 << 63) + 17,
        u64::MAX, (1u64 << 63) - 1, u64::MAX - 1, u64::MAX,
    ];
    let mut var_d = vec![
        1u64 << 63, u64::MAX, 1u64 << 63, (1u64 << 63) + 17,
        (1u64 << 63) + 17, 1u64 << 63, u64::MAX, 3,
    ];
    for _ in 0..(512 * LANES - 8) {
        var_x.push(rng.next_u64());
        let mut d = rng.next_u64();
        if d == 0 { d = 1; }
        var_d.push(d);
    }
    let var_xi: Vec<i64> = var_x.iter().map(|&v| v as i64).collect();
    let var_di: Vec<i64> = var_d.iter().map(|&v| v as i64).collect();
    let var_z = vec![0i64; var_x.len()];

    for &(is_rem, op_sym, tag, ty_name) in &[
        (false, "/", "vdiv_u64", "u64"),
        (true, "%", "vrem_u64", "u64"),
        (false, "/", "vdiv_usize", "usize"),
        (true, "%", "vrem_usize", "usize"),
    ] {
        let src = format!("pub fn {tag}(x: {ty_name}, d: {ty_name}) -> {ty_name} {{ x {op_sym} d }}");
        let kern = parse_rust_kernel(&src).expect("parse var unsigned div/rem");
        let budget = zero_cc::rust_fe::kernel_reg_budget(&kern, RegBudget::default());
        let ck = compile_kernel(&kern, budget).expect("compile var unsigned div/rem");
        let exp: Vec<u64> = var_x.iter().zip(var_d.iter())
            .map(|(&x, &d)| if is_rem { x % d } else { x / d })
            .collect();
        assert_eq!(eval_u64_blocks(&kern, &var_x, Some(&var_d)), exp, "{tag}: raw IR mismatch");
        assert_eq!(eval_u64_blocks(&ck.optimized, &var_x, Some(&var_d)), exp, "{tag}: opt IR mismatch");
        run_et_exec_u64(&dir, tag, &kern, &[&var_xi, &var_di, &var_z], &exp);

        // Also compile and run emit_rust on the first 8 MSB-set divisor boundary lanes.
        let b_x = &var_x[..8];
        let b_d = &var_d[..8];
        let b_exp = &exp[..8];
        let harness = format!(
            "fn main() {{\n    let x: [u64; 8] = {:?};\n    let d: [u64; 8] = {:?};\n    let mut out = [0u64; 8];\n    {tag}(&x, &d, &mut out);\n    let exp: [u64; 8] = {:?};\n    for i in 0..8 {{ assert_eq!(out[i], exp[i]); }}\n}}",
            b_x, b_d, b_exp
        );
        compile_and_run_emit_rust(&dir, &format!("emit_{tag}"), &ck.rust_source, &harness);

        // d == 0 MUST still trap DivByZero (verifying d_lo = Select(Cmp(Lt, d, 0), 1, d) never masks 0)!
        let z_in = [12345i64; LANES];
        let zero_d = [0i64; LANES];
        let z_out = [0i64; LANES];
        let err = kern.eval(&[&z_in, &zero_d, &z_out]).unwrap_err();
        assert_eq!(err, CompileError::DivByZero, "{tag}: runtime d == 0 must trap DivByZero");
    }

    // Constant d == 0 must also trap DivByZero.
    for src in [
        "pub fn c0_div(x: u64) -> u64 { x / 0u64 }",
        "pub fn c0_rem(x: usize) -> usize { x % 0usize }",
    ] {
        let kern = parse_rust_kernel(src).expect("parse const 0 div/rem");
        let x_in = [42i64; LANES];
        let z_out = [0i64; LANES];
        assert_eq!(kern.eval(&[&x_in, &z_out]).unwrap_err(), CompileError::DivByZero);
    }

    // 3. checked_div(i64::MIN as u64, u64::MAX) == Some(0) (no SIGFPE!) + d == 0 -> None.
    let cdiv_src = "pub fn u64_cdiv(x: u64, d: u64) -> u64 { x.checked_div(d).unwrap_or(999_999) }";
    let k_cd = parse_rust_kernel(cdiv_src).expect("parse checked_div");
    let cd_x = [i64::MIN as u64, u64::MAX, u64::MAX, 12345, 0, u64::MAX, (1u64 << 63) + 5, 100];
    let cd_d = [u64::MAX, u64::MAX, 1u64 << 63, 0, 0, 1, (1u64 << 63) + 5, 7];
    let cd_exp: Vec<u64> = cd_x.iter().zip(cd_d.iter())
        .map(|(&x, &d)| x.checked_div(d).unwrap_or(999_999))
        .collect();
    assert_eq!(cd_exp[0], 0, "checked_div(i64::MIN as u64, u64::MAX) == Some(0)");
    assert_eq!(cd_exp[1], 1, "checked_div(u64::MAX, u64::MAX) == Some(1)");
    assert_eq!(cd_exp[3], 999_999, "checked_div(_, 0) == None");
    assert_eq!(eval_u64_blocks(&k_cd, &cd_x, Some(&cd_d)), cd_exp, "checked_div IR mismatch");
    let cd_xi: Vec<i64> = cd_x.iter().map(|&v| v as i64).collect();
    let cd_di: Vec<i64> = cd_d.iter().map(|&v| v as i64).collect();
    let z8 = [0i64; LANES];
    run_et_exec_u64(&dir, "u64_cdiv", &k_cd, &[&cd_xi, &cd_di, &z8], &cd_exp);

    // 4. Domain-proven non-negative unsigned division skips Warren half-range vs unproven Domain::top().
    let k_nonneg = parse_rust_kernel(
        "/// @domain x: 0..=9223372036854775807, d: 1..=9223372036854775807\npub fn udiv_nn(x: u64, d: u64) -> u64 { x / d }",
    ).expect("parse udiv_nn");
    let k_top = parse_rust_kernel("pub fn udiv_top(x: u64, d: u64) -> u64 { x / d }").expect("parse udiv_top");
    assert_ne!(k_nonneg.nodes.len(), k_top.nodes.len(), "proven non-neg div must skip Warren nodes vs top");
    assert!(k_nonneg.nodes.len() < k_top.nodes.len(), "proven non-neg div must emit strictly fewer nodes");
    let k_isqrt = parse_rust_kernel(r#"
pub fn isqrt_i64(n: i64) -> Option<i64> {
    if n < 0 { return None; }
    if n < 2 { return Some(n); }
    let shift = 64u32.saturating_sub((n as u64).leading_zeros()).div_ceil(2).min(32);
    let (nu, mut x) = (n as u64, 1u64 << shift);
    for _ in 0..8 {
        let d = x.max(1);
        let q = nu / d;
        let nx = (x >> 1) + (q >> 1) + (x & q & 1);
        if nx < x { x = nx; }
    }
    Some(x as i64)
}
"#).expect("parse isqrt_i64");
    let isqrt_obj = compile_kernel_direct(&k_isqrt, RegBudget::default(), TargetIsa::X86_64)
        .expect("isqrt_i64 must compile with zero spills");
    assert!(isqrt_obj.zero_spills, "isqrt_i64 must have zero spills");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn law_4_u128_shift_fold_narrowing_vs_u64_invalid_shift_knockout() {
    let dir = temp_dir("law4_u128_shift");
    let xs = [0u64, 1, 42, (1u64 << 63) - 1, 1u64 << 63, u64::MAX - 1, u64::MAX, 0xDEAD_BEEF_CAFE_BABEu64];
    let xi: Vec<i64> = xs.iter().map(|&v| v as i64).collect();
    let z8 = [0i64; LANES];

    let cases: [(&str, &str, Vec<u64>); 7] = [
        ("u128_as_shr64", "pub fn u128_as_shr64(x: u64) -> u64 { ((x as u128) >> 64) as u64 }", vec![0; 8]),
        ("u128_from_shr64", "pub fn u128_from_shr64(x: u64) -> u64 { (u128::from(x) >> 64) as u64 }", vec![0; 8]),
        ("u128_c_shl68_shr64", "pub fn u128_c_shl68_shr64(_x: u64) -> u64 { ((1u128 << 68) >> 64) as u64 }", vec![16; 8]),
        ("u128_c_mask_shr64", "pub fn u128_c_mask_shr64(_x: u64) -> u64 { (((1u128 << 68) - 1) >> 64) as u64 }", vec![15; 8]),
        ("u128_let_ann", "pub fn u128_let_ann(_x: u64) -> u64 { let w: u128 = (1u128 << 68) - 1; (w >> 64) as u64 }", vec![15; 8]),
        ("u128_mask_id", "pub fn u128_mask_id(x: u64) -> u64 { ((x as u128) & ((1u128 << 68) - 1)) as u64 }", xs.to_vec()),
        ("u128_zext_shr1", "pub fn u128_zext_shr1(x: u64) -> u64 { ((x as u128) >> 1) as u64 }", xs.iter().map(|&v| v >> 1).collect()),
    ];

    for (tag, src, exp) in &cases {
        let kern = parse_rust_kernel(src).unwrap_or_else(|e| panic!("{tag}: parse failed: {e:?}"));
        assert_eq!(eval_u64_blocks(&kern, &xs, None), *exp, "{tag}: IR mismatch");
        run_et_exec_u64(&dir, tag, &kern, &[&xi, &z8], exp);
    }

    // Knockout 1: u64 >> 64 MUST fail with Err(CompileError::InvalidShift(64)) (assert_ne! vs u128 >> 64!).
    let u64_err = parse_rust_kernel("pub fn bad_u64_shr(x: u64) -> u64 { x >> 64 }").unwrap_err();
    assert_eq!(u64_err, CompileError::InvalidShift(64), "u64 >> 64 must return InvalidShift(64)");

    // Knockout 2: runtime u128 parameter must return ParseError (NEVER InvalidShift(64)!).
    let rt_u128_err = parse_rust_kernel("pub fn rt_u128(x: u128) -> u64 { (x >> 64) as u64 }").unwrap_err();
    assert!(matches!(rt_u128_err, CompileError::ParseError(_)), "runtime u128 param must be ParseError, got {rt_u128_err:?}");
    assert_ne!(rt_u128_err, CompileError::InvalidShift(64));

    // Knockout 3: irreducible signed i64 widened to u128 then >> 64 must return ParseError (NOT InvalidShift(64)!).
    let sgn_u128_err = parse_rust_kernel("pub fn sgn_u128(x: i64) -> u64 { ((x as u128) >> 64) as u64 }").unwrap_err();
    assert!(matches!(sgn_u128_err, CompileError::ParseError(_)), "signed widen u128 shift must be ParseError, got {sgn_u128_err:?}");
    assert_ne!(sgn_u128_err, CompileError::InvalidShift(64));

    let _ = fs::remove_dir_all(&dir);
}

fn domain_samples(d: Domain, rng: &mut SplitMix64) -> Vec<i64> {
    if d.is_empty() { return Vec::new(); }
    let mut out = vec![d.lo, d.hi];
    if d.lo < d.hi {
        let mid = d.lo.saturating_add(((i128::from(d.hi) - i128::from(d.lo)) / 2) as i64);
        for cand in [mid, d.lo.saturating_add(1), d.hi.saturating_sub(1)] {
            if d.contains(cand) { out.push(cand); }
        }
    }
    for cand in [-2i64, -1, 0, 1, 2, 31, 32, 62, 63, 64] {
        if d.contains(cand) { out.push(cand); }
    }
    let span = (i128::from(d.hi) - i128::from(d.lo)) as u128;
    if span > 0 {
        for _ in 0..4 {
            let off = u128::from(rng.next_u64()) % (span + 1);
            let v = (i128::from(d.lo) + off as i128) as i64;
            if d.contains(v) { out.push(v); }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

#[test]
fn law_5_abstract_domain_div_shift_soundness_and_dead_lane_divisor() {
    let mut rng = SplitMix64(0xC050_7D01_A110_CAFE);
    let mut doms = vec![
        Domain::empty(),
        Domain::exact(i64::MIN),
        Domain::exact(-1),
        Domain::exact(0),
        Domain::exact(1),
        Domain::exact(62),
        Domain::exact(63),
        Domain::exact(64),
        Domain::exact(i64::MAX),
        Domain::range(i64::MIN, -1),
        Domain::range(i64::MIN, 0),
        Domain::range(i64::MIN, i64::MAX),
        Domain::range(-17, -1),
        Domain::range(-17, 17),
        Domain::range(-1, 0),
        Domain::range(-1, 1),
        Domain::range(0, 1),
        Domain::range(0, 32),
        Domain::range(0, 62),
        Domain::range(0, 63),
        Domain::range(0, 64),
        Domain::range(0, 1000),
        Domain::range(0, 1i64 << 32),
        Domain::range(0, i64::MAX),
        Domain::range(1, 32),
        Domain::range(1, 62),
        Domain::range(1, 63),
        Domain::range(1, 64),
        Domain::range(1, 1000),
        Domain::range(1, i64::MAX),
        Domain::range(5, 19),
        Domain::range(62, 63),
        Domain::range(i64::MAX - 7, i64::MAX),
        Domain::congruent(0, 100, 4, 2),
        Domain::congruent(-20, 20, 3, 1),
    ];
    for _ in 0..48 {
        let (a, b) = (rng.next_u64() as i64, rng.next_u64() as i64);
        doms.push(Domain::range(a.min(b), a.max(b)));
        let (c, d) = ((rng.next_u64() & 0xFFFF) as i64, (rng.next_u64() & 0xFFFF) as i64);
        doms.push(Domain::range(c.min(d), c.max(d)));
        let (s0, s1) = ((rng.next_u64() % 70) as i64, (rng.next_u64() % 70) as i64);
        doms.push(Domain::range(s0.min(s1), s0.max(s1)));
    }
    let samples: Vec<Vec<i64>> = doms.iter().map(|&d| domain_samples(d, &mut rng)).collect();
    let mut div_checks = 0u64;
    let mut shl_checks = 0u64;
    let mut shr_checks = 0u64;

    for (i, &da) in doms.iter().enumerate() {
        for (j, &db) in doms.iter().enumerate() {
            let out_div = da.eval_div(db);
            let out_shl = da.eval_shl_var(db);
            let out_shr = da.eval_shr_var_u(db);
            for &x in &samples[i] {
                for &y in &samples[j] {
                    if y != 0 && !(x == i64::MIN && y == -1) {
                        let q = x / y;
                        assert!(
                            out_div.contains(q),
                            "eval_div UNSOUND: da={da:?} db={db:?} x={x} y={y} q={q} not in {out_div:?}"
                        );
                        div_checks += 1;
                    }
                    let sh = (y as u32) & 63;
                    let sl = ((x as u64).wrapping_shl(sh)) as i64;
                    assert!(
                        out_shl.contains(sl),
                        "eval_shl_var UNSOUND: da={da:?} db={db:?} x={x} y={y} sl={sl} not in {out_shl:?}"
                    );
                    shl_checks += 1;
                    let sr = ((x as u64).wrapping_shr(sh)) as i64;
                    assert!(
                        out_shr.contains(sr),
                        "eval_shr_var_u UNSOUND: da={da:?} db={db:?} x={x} y={y} sr={sr} not in {out_shr:?}"
                    );
                    shr_checks += 1;
                }
            }
        }
    }
    assert!(div_checks > 100_000 && shl_checks > 100_000 && shr_checks > 100_000);
    eprintln!("domain_soundness PASS: div={div_checks} shl={shl_checks} shr={shr_checks}");

    // Dead-lane safe_divisor soundness: (a = -1, b = i64::MIN) MUST return None without ud2/SIGFPE!
    let dir = temp_dir("law5_dead_lane_div");
    let dead_src = r#"
pub fn dead_lane_div(a: i64, b: i64) -> Option<u64> {
    if a < 0 || b < 0 { return None; }
    let d = (a as u64).max(1);
    Some((b as u64) / d)
}
"#;
    let k_dead = parse_rust_kernel(dead_src).expect("parse dead_lane_div");
    let a_in = [-1i64, -1, 0, 1, 5, -7, i64::MIN, 9];
    let b_in = [i64::MIN, -1, i64::MIN, 42, 100, i64::MIN, i64::MIN, 81];
    let z8 = [0i64; LANES];
    let ev_dead = k_dead.eval(&[&a_in, &b_in, &z8, &z8]).expect("eval dead_lane_div must not trap");
    assert_eq!(ev_dead[3], [0, 0, 0, 1, 1, 0, 0, 1], "dead_lane_div valid flags");
    assert_eq!(ev_dead[2], [0, 0, 0, 42, 20, 0, 0, 9], "dead_lane_div values");

    // Live ET_EXEC check for dead_lane_div (confirming no SIGILL/ud2 on (a=-1, b=i64::MIN)).
    let ex_dead = compile_standalone_elf_exec(
        &k_dead,
        RegBudget::default(),
        TargetIsa::X86_64,
        &[&a_in, &b_in, &z8, &z8],
    )
    .expect("compile dead_lane_div");
    verify_elf64_executable(&ex_dead.elf_bytes).expect("verify dead_lane_div ELF");
    let bin = dir.join("dead_lane_div");
    fs::write(&bin, &ex_dead.elf_bytes).expect("write dead_lane_div");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).expect("chmod");
    }
    let out = Command::new(&bin).output().expect("exec dead_lane_div");
    assert!(out.status.code().is_some(), "dead_lane_div ET_EXEC trapped by signal: {:?}", out.status);

    // Live IR eval check for isqrt_i64 across negative/extreme/edge inputs (no trap on dead lanes!).
    let k_isqrt = parse_rust_kernel(r#"
pub fn isqrt_i64(n: i64) -> Option<i64> {
    if n < 0 { return None; }
    if n < 2 { return Some(n); }
    let shift = 64u32.saturating_sub((n as u64).leading_zeros()).div_ceil(2).min(32);
    let (nu, mut x) = (n as u64, 1u64 << shift);
    for _ in 0..8 {
        let d = x.max(1);
        let q = nu / d;
        let nx = (x >> 1) + (q >> 1) + (x & q & 1);
        if nx < x { x = nx; }
    }
    Some(x as i64)
}
"#).expect("parse isqrt_i64");
    let n_in = [i64::MIN, -(1i64 << 32), -1, 0, 1, 2, 15, i64::MAX];
    let ev_sq = k_isqrt.eval(&[&n_in, &z8, &z8]).expect("eval isqrt_i64 must not trap");
    assert_eq!(ev_sq[2], [0, 0, 0, 1, 1, 1, 1, 1], "isqrt_i64 valid flags");
    assert_eq!(ev_sq[1][3], 0);
    assert_eq!(ev_sq[1][4], 1);
    assert_eq!(ev_sq[1][5], 1);
    assert_eq!(ev_sq[1][6], 3);
    assert_eq!(ev_sq[1][7], 3_037_000_499);

    let _ = fs::remove_dir_all(&dir);
}
