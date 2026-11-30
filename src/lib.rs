#![forbid(unsafe_code)]
macro_rules! define_errors { ($name:ident, $(
    $v:ident $(($($tt:ty),*))? $({$($sf:ident: $st:ty),*})? | $pat:pat => $fmt:literal;
)*) => {
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum $name { $($v $(($($tt),*))? $({$($sf: $st),*})?,)* }
    impl std::fmt::Display for $name { fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self { $($pat => write!(f, $fmt),)* }
    }}
    impl std::error::Error for $name {}
};}
macro_rules! define_ops { ($f:ident, $(
    $v:ident $(($($tt:ty),*))? $({$($sf:ident: $st:ty),*})? | $pat:pat => $me:expr;
)*) => {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum Op<Id> { $($v $(($($tt),*))? $({$($sf: $st),*})?,)* }
    impl<Id: Copy> Op<Id> {
        pub fn children(self) -> ([Id; 3], usize) where Id: Default {
            let (mut out, mut n) = ([Id::default(); 3], 0usize);
            let _ = self.map_ids(|id| if let Some(s) = out.get_mut(n) { (*s, n) = (id, n + 1) });
            (out, n)
        }
        pub fn map_ids<Out>(self, mut $f: impl FnMut(Id) -> Out) -> Op<Out> { match self { $($pat => $me,)* } }
    }
};}
pub mod avx512;
pub(crate) mod batch8;
pub mod catalyze;
pub mod codegen;
pub mod covenant_calib;
pub mod cpu_spec;
pub mod egraph;
pub mod elf64;
pub mod fractal_1d;
pub mod ir;
pub mod isa;
pub mod lz_codegen;
pub mod mir_mono;
pub mod ntf1;
pub mod poll_mealy;
pub mod rust_fe;
pub mod spec_gen;
pub mod tensor;
pub mod wasm32;
pub mod x86_common;
pub use crate::{
    avx512::{compile_tensor_to_elf, compile_uopc_sgemm_elf, x86_evex4, CompiledTensorObject},
    catalyze::{
        build_crate_report, catalyze_crate, catalyze_crate_with_certs, catalyze_crate_with_domains,
        catalyze_path, catalyze_path_with_certs, catalyze_rust_source,
        catalyze_rust_source_with_certs, catalyze_rust_source_with_domains, format_catalyze_json,
        format_catalyze_markdown, max_spill_free_k_unroll, parse_catalyze_json,
        parse_catalyze_markdown, parse_check_certs_auto, parse_check_certs_json,
        parse_check_certs_md, permille_ratio, BlockerEntry, BlockerErrorKind,
        CatalyzeCrateReport, CatalyzeKernelRow, CatalyzeSourceReport, CatalyzeSummary,
        CheckProofCert, CompiledKernelEntry, KernelBlocker, RegPressure, CATALYZE_SCHEMA_V1,
    },
    codegen::{emit_rust, schedule_and_verify, RegBudget, ScheduleReport},
    covenant_calib::{
        attach_live_calibration, calibrate_lz_host_live, calibrate_lz_profile, compute_drift_permille,
        drift_permille_u64, emit_calib_contract, est_l1_cycles_per_kb_q8, est_l2_penalty_q8,
        est_spill_penalty_q8, evaluate_calibration_switch, exec_bench_elf_live, parse_calib_contract,
        LiveHostCalib, LiveKernelProbe, LzCalibRecord, SwitchState, DEFAULT_MAX_DRIFT_PERMILLE,
        MAX_MANUAL_WAVES,
    },
    cpu_spec::{all_supported_cpu_specs, default_cpu_specs, detect_host_profile, find_cpu_profile,
        load_cpu_specs_from_path, overlay_sysfs_cache, parse_cpu_specs, parse_proc_cpuinfo,
        parse_sysfs_cache_size_kib, resolve_cpu_profile, select_profile_for_host, CpuProfile, HostCpuInfo,
        ModelRange, SimdTier, DEFAULT_AMD_ZEN_EPYC_SPEC},
    egraph::optimize_kernel,
    elf64::{elf64_exec_data_vaddr, emit_elf64_executable, emit_elf64_object, verify_elf64_executable,
        verify_elf64_object, ElfExecSummary, ElfReloc, ElfSummary, ElfSymbol, TargetIsa, ELF_EXEC_BASE,
        ELF_EXEC_TEXT_OFF, ELF_EXEC_TEXT_VADDR, EM_AARCH64, EM_X86_64, ET_EXEC, ET_REL},
    fractal_1d::{
        ballot_monoid_combine, classify_dual_ballot, compact1by1_u32, compact1by2_u64,
        delinearize_z2d_into, emit_fractal_1d_for_profile, emit_fractal_1d_module,
        fold_ballot_tree, fold_prefix_tree, fractal_ballot_spec, fractal_cache_slots,
        fractal_prefix_spec, linearize_z2d_into, morton_decode_2d, morton_decode_3d,
        morton_encode_2d, morton_encode_3d, pack_base4_u8, part1by1_u16, part1by2_u16,
        pow2_join_u32, pow2_split_u32, prefix_monoid_combine, slice_base16_u64, slice_base4_u32,
        split_nibble_u8, subband4_fwd_i32, subband4_inv_i32, subband4_prunable, Fractal1dArtifact,
        Fractal1dMeta,
    },
    ir::{barrett_params, fuse_kernels, BufAccess, BufDecl, CmpKind, CompileError, Domain, ElemTy, IrOp, Kernel,
        KernelCost, NodeId, Op, OutputWrite, AVX2_U8_LANES, AVX512_F32_LANES, AVX512_U8_LANES, LANES},
    isa::{allocate_registers, bench_tile_blocks, build_bench_inputs, compile_bench_elf_exec,
        compile_bench_elf_exec_for_profile, compile_bench_elf_exec_with_pf, compile_kernel_direct,
        compile_kernel_direct_for_profile, compile_rust_to_elf, compile_rust_to_elf_exec,
        compile_standalone_elf_exec, compile_standalone_elf_exec_with_pf, emit_kernel_elf,
        emit_kernel_elf_with_pf, eval_primary_output_checksum, fnv1a64, BenchExec, CompiledObject, RegAlloc,
        StandaloneExec, X86VectorMode},
    lz_codegen::{
        emit_lz_bundle_for_profile, kib_to_bytes, lz_ballot_spec, lz_lce_spec, parse_lz_bundle_header,
        verify_lz_bundle_roundtrip, LzBundleArtifact, LzBundleMeta,
    },
    mir_mono::{
        monomorphize_fn_tokens, project_discriminants8, project_param_types, MonoFnPlan, MonoParam,
        MonoParamKind,
    },
    ntf1::{emit_ntf1, export_kernel_ntf1, parse_ntf1, verify_ntf1_airlock, Ntf1Error, Ntf1Spec, Ntf1Stmt},
    poll_mealy::{
        count_poll_segments, pack_mealy_lanes8, step_mealy_lanes8, PollMealyFrame, PollStep,
        MAX_MEALY_REGS,
    },
    rust_fe::{compile_rust_source, parse_rust_kernel, parse_rust_pipeline},
    spec_gen::*,
    tensor::{eval_gemm_epi_ref, eval_gemm_ref, export_tensor_ntf1, fast_exp_f32_ref, gelu_fwd_f32_ref,
        parse_rust_tensor_kernel, parse_rust_tensor_kernels, plan_gemm_tiles, plan_gemm_tiles_for_profile,
        EpilogueKind, GemmMat, TensorKernel, TilePlan, UOPC_EPI_ADD, UOPC_EPI_FMA, UOPC_EPI_GELU,
        UOPC_EPI_GELU_FWD, UOPC_EPI_NONE},
    wasm32::{compile_kernel_wasm, compile_kernel_wasm_opts, compile_kernels_wasm, compile_kernels_wasm_with_memory,
        compile_rust_to_wasm, verify_wasm_module, verify_wasm_module_with_opts, CompiledWasm, TargetArch, WasmExport,
        WasmSummary, WasmVectorMode, WASM_DEFAULT_MEM_PAGES, WASM_MAGIC_VERSION},
};
#[derive(Clone, Debug)] pub struct CompiledKernel {
    pub optimized: Kernel, pub original_cost: KernelCost, pub optimized_cost: KernelCost,
    pub schedule: ScheduleReport, pub rust_source: String,
}
pub fn compile_kernel(kernel: &Kernel, budget: RegBudget) -> Result<CompiledKernel, CompileError> {
    kernel.validate()?;
    let (original_cost, optimized) = (kernel.cost(), optimize_kernel(kernel)?);
    let (optimized_cost, schedule) = (optimized.cost(), schedule_and_verify(&optimized, budget)?);
    Ok(CompiledKernel { rust_source: emit_rust(&optimized, &schedule)?,
        optimized, original_cost, optimized_cost, schedule })
}
