#![forbid(unsafe_code)]

use zero_cc::catalyze::{
    catalyze_rust_source, compute_lowering_mass, hot_loop_weight, lowering_mass_permille,
    prescribe_spec_fission, FissionPattern,
};
use zero_cc::{
    all_supported_cpu_specs, bootstrap_spec_for_profile, build_bench_inputs,
    eval_primary_output_checksum, find_cpu_profile, parse_rust_pipeline, CpuProfile, ElemTy,
    KernelSpec,
};

fn load_all_profiles() -> Vec<CpuProfile> {
    let specs = all_supported_cpu_specs().expect("load all 13 CPU specs");
    assert_eq!(specs.len(), 13, "expected exactly 13 supported CPU profiles");
    specs
}

fn profile_named<'a>(specs: &'a [CpuProfile], name: &str) -> &'a CpuProfile {
    find_cpu_profile(specs, name).unwrap_or_else(|| panic!("missing CPU profile {name}"))
}

const PURE_KERNEL_SRC: &str = r#"
/// @domain x: 0..=4095
pub fn pure_barrett_leaf(x: &[i64; 8], out: &mut [i64; 8]) {
    for k in 0..8usize {
        out[k] = (x[k] / 7) * 7 + (x[k] % 7);
    }
}

pub fn pure_add_leaf(a: &[i64; 8], b: &[i64; 8], out: &mut [i64; 8]) {
    for k in 0..8usize {
        out[k] = a[k] + b[k];
    }
}

pub fn trivial_non_loop_helper(name: &str) -> bool {
    name.is_empty()
}

#[cfg(test)]
mod tests {
    fn ignored_test_loop(mut n: usize) -> usize {
        while n > 0 {
            n -= 1;
        }
        n
    }
}
"#;

const MIXED_STATEFUL_LZ_SRC: &str = r#"
pub struct LzState {
    pub pos: usize,
    pub end: usize,
    pub acc: usize,
}

pub fn pure_add_leaf(a: &[i64; 8], b: &[i64; 8], out: &mut [i64; 8]) {
    for k in 0..8usize {
        out[k] = a[k] + b[k];
    }
}

pub fn compress_lz_stateful(state: &mut LzState) {
    while state.pos < state.end {
        for step in 0..16usize {
            state.acc = state.acc.wrapping_add(step ^ state.pos);
        }
        state.pos += 1;
    }
}
"#;

const MIXED_WITH_BLOCKED_SRC: &str = r#"
pub struct LzState {
    pub pos: usize,
    pub end: usize,
    pub acc: usize,
}

pub fn pure_add_leaf(a: &[i64; 8], b: &[i64; 8], out: &mut [i64; 8]) {
    for k in 0..8usize {
        out[k] = a[k] + b[k];
    }
}

pub fn compress_lz_stateful(state: &mut LzState) {
    while state.pos < state.end {
        for step in 0..16usize {
            state.acc = state.acc.wrapping_add(step ^ state.pos);
        }
        state.pos += 1;
    }
}

pub fn blocked_prefix_scan(a: &[u8], b: &[u8]) -> usize {
    let mut len = 0usize;
    while len < a.len() && len < b.len() && a[len] == b[len] {
        len += 1;
    }
    len
}
"#;

const BLOCKED_FISSION_SUITE_SRC: &str = r#"
pub fn probe_tag_scalar(slots: &[u32], mask: u32, tag: u32) -> u32 {
    let mut bits = 0u32;
    for k in 0..slots.len() {
        if (slots[k] & mask) == tag {
            bits |= 1u32 << k;
        }
    }
    bits
}

pub fn match_prefix_scalar(a: &[u8], b: &[u8]) -> usize {
    let mut len = 0usize;
    while len < a.len() && len < b.len() && a[len] == b[len] {
        len += 1;
    }
    len
}

pub fn mix_affine_scalar(src: &[u32], out: &mut [u32]) {
    for i in 0..src.len() {
        out[i] = src[i].wrapping_mul(2654435761).wrapping_add(17) & 65535;
    }
}
"#;

const MONOLITHIC_IMPL_LZ_SRC: &str = r#"
pub struct LzEncoder {
    pub tag_mask: u32,
}

impl LzEncoder {
    pub fn find_and_extend(&self, bucket: &[u32], tag: u32, src: &[u8], p1: usize, p2: usize) -> usize {
        let mut hit_bits = 0u32;
        for w in 0..bucket.len() {
            if (bucket[w] & self.tag_mask) == tag {
                hit_bits |= 1u32 << w;
            }
        }
        if hit_bits == 0 {
            return 0;
        }
        let mut len = 0usize;
        while p1 + len < src.len() && p2 + len < src.len() && src[p1 + len] == src[p2 + len] {
            len += 1;
        }
        len
    }
}
"#;

#[test]
fn law_1_domain_proven_permille_and_loop_weight_axioms() {
    assert_eq!(lowering_mass_permille(0, 0), 0);
    assert_eq!(lowering_mass_permille(0, 100), 0);
    assert_eq!(lowering_mass_permille(1, 10), 100);
    assert_eq!(lowering_mass_permille(500, 1000), 500);
    assert_eq!(lowering_mass_permille(1000, 1000), 1000);
    assert_eq!(lowering_mass_permille(2500, 1000), 1000);
    assert_eq!(lowering_mass_permille(1_000_000_000, 1_000_000_000), 1000);
    assert_eq!(lowering_mass_permille(250_000_000, 1_000_000_000), 250);

    let mut prev_bounded = 0u64;
    for depth in 1..=5u32 {
        let bounded = hot_loop_weight(depth, 0);
        let unbounded = hot_loop_weight(depth, 1);
        assert!(bounded > prev_bounded, "loop weight must strictly increase with depth");
        assert_eq!(unbounded, bounded * 4, "unbounded loop weight must be 4x bounded at depth {depth}");
        prev_bounded = bounded;
    }
}

#[test]
fn law_2_lowering_mass_vs_survivorship_counterfactual_knockout() {
    let specs = load_all_profiles();
    let rome = profile_named(&specs, "zen2_rome");

    let pure_rep = catalyze_rust_source("pure_kernels.rs", PURE_KERNEL_SRC, rome)
        .expect("catalyze pure kernel crate");
    let pure_mass = compute_lowering_mass(PURE_KERNEL_SRC, &pure_rep);
    assert_eq!(pure_rep.kernels.len(), 2, "blockers={:?}", pure_rep.blockers);
    assert_eq!(pure_rep.blockers.len(), 0);
    assert_eq!(pure_rep.lowering_mass_permille, 1000);
    assert_eq!(pure_mass.lowering_mass_permille, 1000);
    assert_eq!(pure_mass.survivorship_pass_permille, 1000);
    assert_eq!(pure_mass.skipped_hot_loop_fns, 0);
    assert_eq!(pure_mass.skipped_loop_weight, 0);
    assert_eq!(pure_mass.covered_loop_weight, pure_mass.total_hot_loop_weight);

    let mixed_rep = catalyze_rust_source("mixed_lz.rs", MIXED_STATEFUL_LZ_SRC, rome)
        .expect("catalyze mixed stateful LZ + leaf kernel");
    let mixed_mass = compute_lowering_mass(MIXED_STATEFUL_LZ_SRC, &mixed_rep);
    assert_eq!(mixed_rep.kernels.len(), 1);
    assert_eq!(mixed_rep.blockers.len(), 0);
    assert_eq!(mixed_rep.skipped_non_candidates, 1);

    // Survivorship pass-rate is fooled into 1000 (1/1), whereas cycle-weighted lowering mass
    // exposes the skipped stateful LZ while+for loop nest!
    assert_eq!(mixed_mass.survivorship_pass_permille, 1000);
    assert!(
        mixed_mass.lowering_mass_permille > 0 && mixed_mass.lowering_mass_permille < 1000,
        "expected 0 < lowering_mass_permille < 1000, got {}",
        mixed_mass.lowering_mass_permille
    );
    assert_ne!(
        mixed_mass.lowering_mass_permille, pure_mass.lowering_mass_permille,
        "counterfactual knockout: adding stateful LZ loop must drop lowering mass below 1000"
    );
    assert_ne!(
        mixed_mass.lowering_mass_permille, mixed_mass.survivorship_pass_permille,
        "lowering mass must disagree with naive survivorship pass-rate on skipped stateful loops"
    );
    assert_eq!(mixed_rep.lowering_mass_permille, mixed_mass.lowering_mass_permille);
    assert_eq!(mixed_mass.skipped_hot_loop_fns, 1);
    assert_eq!(mixed_mass.covered_loop_weight, 10);
    assert_eq!(mixed_mass.skipped_loop_weight, 140);
    assert_eq!(mixed_mass.total_hot_loop_weight, 150);
    assert_eq!(mixed_mass.lowering_mass_permille, 66);

    let blocked_rep = catalyze_rust_source("mixed_blocked.rs", MIXED_WITH_BLOCKED_SRC, rome)
        .expect("catalyze mixed + blocked source");
    let blocked_mass = compute_lowering_mass(MIXED_WITH_BLOCKED_SRC, &blocked_rep);
    assert_eq!(blocked_rep.kernels.len(), 1);
    assert_eq!(blocked_rep.blockers.len(), 1);
    assert_eq!(blocked_mass.survivorship_pass_permille, 500);
    assert_eq!(blocked_mass.blocked_loop_weight, 40);
    assert_eq!(blocked_mass.total_hot_loop_weight, 190);
    assert!(blocked_mass.lowering_mass_permille > 0);
    assert!(blocked_mass.lowering_mass_permille < mixed_mass.lowering_mass_permille);
    assert_ne!(blocked_mass.lowering_mass_permille, blocked_mass.survivorship_pass_permille);
}

#[test]
fn law_3_fission_prescriber_recovers_specs_and_compiles_zero_spills_multi_arch() {
    let specs = load_all_profiles();
    let rome = profile_named(&specs, "zen2_rome");
    let turin = profile_named(&specs, "zen5_turin");
    let neoverse = profile_named(&specs, "arm_neoverse_v2");
    let wasm = profile_named(&specs, "wasm32_simd128");

    // Clean already-compiled kernels must produce zero fission prescriptions.
    let clean_rx = prescribe_spec_fission(PURE_KERNEL_SRC, rome).expect("fission on pure source");
    assert!(clean_rx.is_empty(), "pure kernels must not trigger fission: {clean_rx:?}");

    let targets = [
        (rome, 8usize, 32usize, 8usize),
        (turin, 16usize, 64usize, 16usize),
        (neoverse, 4usize, 16usize, 4usize),
        (wasm, 4usize, 16usize, 4usize),
    ];

    let mut ballot_lanes_seen = Vec::new();
    let mut prefix_lanes_seen = Vec::new();
    let mut ballot_entries_seen = Vec::new();

    for (prof, exp_ballot_lanes, exp_prefix_lanes, exp_affine_lanes) in targets {
        let rx1 = prescribe_spec_fission(BLOCKED_FISSION_SUITE_SRC, prof)
            .unwrap_or_else(|e| panic!("fission on {}: {e:?}", prof.name));
        let rx2 = prescribe_spec_fission(BLOCKED_FISSION_SUITE_SRC, prof)
            .expect("second deterministic fission run");
        assert_eq!(rx1, rx2, "prescribe_spec_fission must be bit-deterministic");
        assert_ne!(rx1.len(), clean_rx.len());
        assert_eq!(rx1.len(), 3, "expected Ballot + Prefix + Affine on {}", prof.name);

        let p_ballot = rx1
            .iter()
            .find(|p| p.pattern == FissionPattern::HorizontalBallot)
            .expect("recover HorizontalBallot");
        assert_eq!(p_ballot.fn_name, "probe_tag_scalar");
        assert_eq!(
            p_ballot.spec,
            KernelSpec::MaskedEqBallot {
                name: "probe_tag_scalar".to_string(),
                elem_ty: ElemTy::U32,
            }
        );
        assert_eq!(p_ballot.optimal_lanes, exp_ballot_lanes);
        assert_eq!(p_ballot.entry_fn_name, format!("probe_tag_scalar_{exp_ballot_lanes}"));

        let p_prefix = rx1
            .iter()
            .find(|p| p.pattern == FissionPattern::EarlyBranch)
            .expect("recover EarlyBranch");
        assert_eq!(p_prefix.fn_name, "match_prefix_scalar");
        assert_eq!(
            p_prefix.spec,
            KernelSpec::PrefixEqLen {
                name: "match_prefix_scalar".to_string(),
                elem_ty: ElemTy::U8,
            }
        );
        assert_eq!(p_prefix.optimal_lanes, exp_prefix_lanes);
        assert_eq!(p_prefix.entry_fn_name, format!("match_prefix_scalar_{exp_prefix_lanes}"));

        let p_affine = rx1
            .iter()
            .find(|p| p.pattern == FissionPattern::AffineMap)
            .expect("recover AffineMap");
        assert_eq!(p_affine.fn_name, "mix_affine_scalar");
        assert_eq!(
            p_affine.spec,
            KernelSpec::AffineMap {
                name: "mix_affine_scalar".to_string(),
                elem_ty: ElemTy::U32,
                mul: 2654435761,
                add: 17,
                mask: 65535,
            }
        );
        assert_eq!(p_affine.optimal_lanes, exp_affine_lanes);
        assert_eq!(p_affine.entry_fn_name, format!("mix_affine_scalar_{exp_affine_lanes}"));

        for p in &rx1 {
            let parsed_k = parse_rust_pipeline(&p.replacement_rust, &p.entry_fn_name)
                .unwrap_or_else(|e| panic!("parse emitted {} on {}: {e:?}", p.entry_fn_name, prof.name));
            assert_eq!(parsed_k.name, p.entry_fn_name);
            let art = bootstrap_spec_for_profile(&p.spec, prof)
                .unwrap_or_else(|e| panic!("bootstrap {} on {}: {e:?}", p.entry_fn_name, prof.name));
            assert!(
                art.zero_spills,
                "expected zero_spills=true for {} on {}",
                p.entry_fn_name, prof.name
            );
            assert!(
                art.fixed_point_ok,
                "expected fixed_point_ok=true for {} on {}",
                p.entry_fn_name, prof.name
            );
            assert_eq!(p.replacement_rust, art.bootstrap_rust);
        }

        ballot_lanes_seen.push((prof.name.as_str(), p_ballot.optimal_lanes));
        prefix_lanes_seen.push((prof.name.as_str(), p_prefix.optimal_lanes));
        ballot_entries_seen.push(p_ballot.entry_fn_name.clone());
    }

    // Counterfactual lane-width assert_ne! across 128b / 256b / 512b architectures.
    assert_ne!(ballot_lanes_seen[0].1, ballot_lanes_seen[1].1, "zen2_rome(8) != zen5_turin(16)");
    assert_ne!(ballot_lanes_seen[0].1, ballot_lanes_seen[2].1, "zen2_rome(8) != arm_neoverse_v2(4)");
    assert_ne!(ballot_lanes_seen[1].1, ballot_lanes_seen[3].1, "zen5_turin(16) != wasm32_simd128(4)");
    assert_ne!(prefix_lanes_seen[0].1, prefix_lanes_seen[1].1, "zen2_rome(32) != zen5_turin(64)");
    assert_ne!(prefix_lanes_seen[0].1, prefix_lanes_seen[2].1, "zen2_rome(32) != arm_neoverse_v2(16)");
    assert_ne!(prefix_lanes_seen[1].1, prefix_lanes_seen[3].1, "zen5_turin(64) != wasm32_simd128(16)");
    assert_ne!(ballot_entries_seen[0], ballot_entries_seen[1]);
    assert_ne!(ballot_entries_seen[0], ballot_entries_seen[2]);
}

#[test]
fn law_4_monolithic_impl_fission_all_13_profiles_and_mutation_knockout() {
    let specs = load_all_profiles();
    for prof in &specs {
        let rx = prescribe_spec_fission(MONOLITHIC_IMPL_LZ_SRC, prof)
            .unwrap_or_else(|e| panic!("monolithic fission on {}: {e:?}", prof.name));
        assert_eq!(
            rx.len(),
            2,
            "monolithic impl LZ method must recover Ballot + Prefix on {}: {rx:?}",
            prof.name
        );
        assert_eq!(rx[0].pattern, FissionPattern::HorizontalBallot);
        assert_eq!(rx[1].pattern, FissionPattern::EarlyBranch);
        assert_eq!(
            rx[0].spec,
            KernelSpec::MaskedEqBallot {
                name: "find_and_extend_ballot".to_string(),
                elem_ty: ElemTy::U32,
            }
        );
        assert_eq!(
            rx[1].spec,
            KernelSpec::PrefixEqLen {
                name: "find_and_extend_prefix".to_string(),
                elem_ty: ElemTy::U8,
            }
        );
        for p in &rx {
            let art = bootstrap_spec_for_profile(&p.spec, prof)
                .unwrap_or_else(|e| panic!("bootstrap {} on {}: {e:?}", p.entry_fn_name, prof.name));
            assert!(art.zero_spills, "zero_spills failed for {} on {}", p.entry_fn_name, prof.name);
            assert!(art.fixed_point_ok, "fixed_point failed for {} on {}", p.entry_fn_name, prof.name);
        }
    }

    // Counterfactual mutation knockout on emitted replacement kernel checksum.
    let rome = profile_named(&specs, "zen2_rome");
    let rx = prescribe_spec_fission(BLOCKED_FISSION_SUITE_SRC, rome).expect("fission on rome");
    let affine = rx
        .iter()
        .find(|p| p.pattern == FissionPattern::AffineMap)
        .expect("affine prescription");
    let orig_k = parse_rust_pipeline(&affine.replacement_rust, &affine.entry_fn_name)
        .expect("parse emitted affine kernel");
    let mutated_src = affine.replacement_rust.replacen("17u32", "19u32", 1);
    assert_ne!(mutated_src, affine.replacement_rust, "mutation must modify emitted Rust");
    let mut_k = parse_rust_pipeline(&mutated_src, &affine.entry_fn_name)
        .expect("parse mutated affine kernel");
    let inputs = build_bench_inputs(&orig_k, 8, 0x243f_6a88_85a3_08d3);
    let (ck_orig, _) = eval_primary_output_checksum(&orig_k, &inputs, 8).expect("eval orig");
    let (ck_mut, _) = eval_primary_output_checksum(&mut_k, &inputs, 8).expect("eval mut");
    assert_ne!(ck_orig, ck_mut, "counterfactual mutation must change emitted kernel checksum");
}
