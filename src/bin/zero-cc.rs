#![forbid(unsafe_code)]
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;
use std::{env, fs};
use zero_cc::rust_fe::{
    extract_and_compile_crate, extract_crate_kernels, kernel_reg_budget, parse_domain_spec,
    parse_rust_kernel_with_domains, ExtractedKernel,
};
use zero_cc::*;
#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum OutputFormat { #[default] Text, Json, Markdown }
#[derive(Default)]
struct CliArgs {
    input: PathBuf, emit_elf: Option<PathBuf>, emit_exec: Option<PathBuf>,
    emit_pipe_exec: Option<PathBuf>, emit_wasm: Option<PathBuf>, emit_opt_rust: Option<PathBuf>,
    cpu_spec: Option<PathBuf>, check_cert: Option<PathBuf>, emit_spec: Option<String>,
    cpu: Option<String>, kernel_filter: Option<String>, target_opt: Option<TargetArch>,
    domains: BTreeMap<String, Domain>, wasm_import_memory: bool, bench: bool, bench_ram: bool,
    catalyze: bool, deps: bool, format: OutputFormat,
}
const USAGE: &str = "Usage: zero-cc [<file_or_dir>] [--deps] [--format <text|json|markdown|md>] \
    [--emit-json] [--check <path>] [--check-md <path>] [--check-json <path>] \
    [--emit-spec <ballot|lce|affine|all|fractal_1d>] [--catalyze] \
    [--emit-opt-rust <out.rs|dir>] [--emit-elf <out.o>] [--emit-exec <out_bin>] \
    [--emit-pipe-exec <out_bin>] [--emit-wasm <out.wasm|dir>] [--wasm-import-memory] \
    [--target x86_64|aarch64|wasm32] [--isa x86_64|aarch64|wasm32] [--cpu <profile|auto|all>] \
    [--cpu-spec <path>] [--kernel <name[,name...]>] [--domain <spec>] [--bench] [--bench-ram]";
fn write_file(p: &Path, b: &[u8], exec: bool) -> Result<(), String> {
    fs::write(p, b).map_err(|e| format!("write '{}': {e}", p.display()))?;
    #[cfg(unix)]
    if exec {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(p, fs::Permissions::from_mode(0o755))
            .map_err(|e| format!("chmod 0755 '{}': {e}", p.display()))?;
    }
    let _ = exec;
    Ok(())
}
struct Fb8(TargetIsa, usize, usize);
impl Fb8 {
    fn tag(&mut self, is8: bool, mode: X86VectorMode, cpu: &str) -> String {
        if self.0 != TargetIsa::X86_64 { return String::new(); }
        if is8 { self.1 += 1; self.2 += usize::from(mode == X86VectorMode::ScalarFallback); }
        format!(" cpu={cpu} mode={mode}")
    }
    fn warn(&self) {
        if self.0 == TargetIsa::X86_64 && self.2 > 0 {
            eprintln!("warning: {}/{} 8-lane kernel(s) fell back to ScalarFallback", self.2, self.1);
        }
    }
}
fn parse_args() -> Result<CliArgs, String> {
    let (mut args, mut input, mut c) = (env::args().skip(1), None, CliArgs::default());
    let next_val = |a: &mut std::iter::Skip<env::Args>, f: &str| -> Result<String, String> {
        a.next().ok_or_else(|| format!("missing value after {f}"))
    };
    while let Some(arg) = args.next() {
        let a = arg.as_str();
        match a {
            "-h" | "--help" => return Err(String::from(USAGE)),
            "--emit-json" => c.format = OutputFormat::Json, "--catalyze" => c.catalyze = true,
            "--deps" => c.deps = true, "--wasm-import-memory" => c.wasm_import_memory = true,
            "--bench" => c.bench = true, "--bench-ram" => c.bench_ram = true,
            "--emit-opt-rust" | "--emit-elf" | "--emit-exec" | "--emit-pipe-exec"
            | "--emit-wasm" | "--cpu-spec" | "--check" | "--check-md" | "--check-json" => *match a {
                "--emit-opt-rust" => &mut c.emit_opt_rust, "--emit-elf" => &mut c.emit_elf,
                "--emit-exec" => &mut c.emit_exec, "--emit-pipe-exec" => &mut c.emit_pipe_exec,
                "--emit-wasm" => &mut c.emit_wasm,
                "--check" | "--check-md" | "--check-json" => &mut c.check_cert,
                _ => &mut c.cpu_spec,
            } = Some(PathBuf::from(next_val(&mut args, a)?)),
            "--emit-spec" | "--cpu" | "--kernel" => *match a {
                "--emit-spec" => &mut c.emit_spec, "--cpu" => &mut c.cpu, _ => &mut c.kernel_filter,
            } = Some(next_val(&mut args, a)?),
            "--format" => c.format = match next_val(&mut args, a)?.as_str() {
                "text" => OutputFormat::Text, "json" => OutputFormat::Json,
                "markdown" | "md" => OutputFormat::Markdown,
                v => return Err(format!(
                    "unsupported --format '{v}' (expected text, json, markdown, or md)"
                )),
            },
            "--isa" | "--target" => c.target_opt = Some(match next_val(&mut args, a)?.as_str() {
                "x86_64" => TargetArch::X86_64, "aarch64" => TargetArch::Aarch64,
                "wasm32" => TargetArch::Wasm32,
                v => return Err(format!("unsupported target '{v}' (expected x86_64, aarch64, or wasm32)")),
            }),
            "--domain" => {
                let v = next_val(&mut args, a)?;
                c.domains.extend(parse_domain_spec(&v).map_err(|e| format!("bad --domain '{v}': {e}"))?);
            }
            s if s.starts_with('-') => return Err(format!("unknown flag '{s}'\n{USAGE}")),
            p if input.replace(PathBuf::from(p)).is_some() => return Err(format!("extra argument '{p}'")),
            _ => {}
        }
    }
    c.input = input.or_else(|| c.emit_spec.as_ref().map(|_| PathBuf::new()))
        .ok_or_else(|| String::from(USAGE))?;
    Ok(c)
}
fn select_by_filter<'a>(
    ks: &'a [ExtractedKernel], filter: Option<&str>, path: &Path, all: bool,
) -> Result<Vec<&'a ExtractedKernel>, String> {
    let p = path.display();
    let names: Option<Vec<&str>> = filter.map(|s| {
        s.split(',').map(str::trim).filter(|x| !x.is_empty()).collect()
    });
    match names {
        Some(ns) => ns.into_iter().map(|w| {
            ks.iter().find(|k| k.name == w).ok_or_else(|| format!("kernel '{w}' not found in '{p}'"))
        }).collect(),
        None if all => Ok(ks.iter().collect()),
        None => Ok(vec![ks.first().ok_or_else(|| format!("no pure kernels found in '{p}'"))?]),
    }
}
fn load_selected_many(cfg: &CliArgs) -> Result<Vec<(ExtractedKernel, KernelCost, KernelCost)>, String> {
    let direct = (cfg.input.is_file() && cfg.kernel_filter.is_none()).then(|| {
        let s = fs::read_to_string(&cfg.input).map_err(|e| format!("read '{}': {e}", cfg.input.display()))?;
        Ok::<_, String>(parse_rust_kernel_with_domains(&s, &cfg.domains).ok().map(|k| ExtractedKernel {
            file: cfg.input.display().to_string(), name: k.name.clone(), kernel: k,
        }))
    }).transpose()?.flatten();
    let sel = if let Some(ek) = direct { vec![ek] } else {
        let dmap = if cfg.domains.is_empty() { BTreeMap::new() }
            else { BTreeMap::from([("*".into(), cfg.domains.clone())]) };
        let (_, _, ks) = extract_crate_kernels(&cfg.input, &dmap).map_err(|e| e.to_string())?;
        select_by_filter(&ks, cfg.kernel_filter.as_deref(), &cfg.input, false)?.into_iter().cloned().collect()
    };
    sel.into_iter().map(|ek| {
        let (o, opt) = (ek.kernel.cost(), optimize_kernel(&ek.kernel).map_err(|e| e.to_string())?.cost());
        Ok((ek, o, opt))
    }).collect()
}
fn run_bench(k: &Kernel, budget: RegBudget, cpu: &CpuProfile, ram: bool) -> Result<(), String> {
    let (tb, warm, iters, lbl) = if ram { (cpu.streaming_ram_tile_bytes(), 4, 64, "bench-ram") }
        else { (cpu.l1_bench_tile_bytes(), 64, 2048, "bench") };
    let (pf, (t_blks, _)) = (cpu.prefetch_distance_bytes(), bench_tile_blocks(k, tb));
    let inputs = build_bench_inputs(k, t_blks, 0x243f_6a88_85a3_08d3);
    let refs: Vec<&[i64]> = inputs.iter().map(Vec::as_slice).collect();
    let be = compile_bench_elf_exec_with_pf(k, budget, &refs, tb, warm, iters, pf).map_err(|e| e.to_string())?;
    let in_place = k.nodes.iter().any(|op| matches!(op, Op::Load { mem: 0, buf, .. }
        if k.bufs.get(*buf as usize).is_some_and(|b| b.access == BufAccess::MutNoAlias)));
    let pr = exec_bench_elf_live(k, &be, &inputs, !in_place).map_err(|e| e.to_string())?;
    let ns_blk = if pr.total_blocks > 0 { pr.elapsed_ns as f64 / pr.total_blocks as f64 } else { 0.0 };
    let gb_s = if pr.elapsed_ns > 0 {
        (pr.total_blocks as f64 * pr.bytes_per_block as f64) / pr.elapsed_ns as f64
    } else { 0.0 };
    println!(
        "zero-cc {lbl} kernel={} cpu={} mode={} pf_bytes={} tile_bytes={} tile_blocks={} \
         total_blocks={} elapsed_ns={} ns/blk={ns_blk:.3} GB/s={gb_s:.2} checksum=0x{:016x} parity={}",
        k.name, cpu.name, be.exec.vector_mode, pf, tb, pr.tile_blocks, pr.total_blocks, pr.elapsed_ns,
        pr.checksum, if in_place { "IN_PLACE" } else { "EXACT" }
    );
    Ok(())
}
fn run_wasm_crate_scan(cfg: &CliArgs, budget: RegBudget, t0: Instant) -> Result<(), String> {
    let dmap = if cfg.domains.is_empty() { BTreeMap::new() }
        else { BTreeMap::from([("*".into(), cfg.domains.clone())]) };
    let (files, fns, kernels) = extract_crate_kernels(&cfg.input, &dmap).map_err(|e| e.to_string())?;
    let (mut comp, mut skip) = (Vec::new(), 0usize);
    for ek in select_by_filter(&kernels, cfg.kernel_filter.as_deref(), &cfg.input, true)? {
        match compile_kernel_wasm(&ek.kernel, kernel_reg_budget(&ek.kernel, budget)) {
            Ok(cw) => comp.push((
                ek, cw, ek.kernel.cost(), optimize_kernel(&ek.kernel).map_err(|e| e.to_string())?.cost(),
            )),
            Err(e) if cfg.kernel_filter.is_some() => {
                return Err(format!("kernel '{}' wasm failed: {e}", ek.name));
            }
            Err(_) => skip += 1,
        }
    }
    if let Some(out_p) = &cfg.emit_wasm {
        if out_p.extension().and_then(|s| s.to_str()) == Some("wasm") {
            let mut seen = BTreeSet::new();
            let ks: Vec<Kernel> = comp.iter().map(|(ek, _, _, _)| {
                let mut k = ek.kernel.clone();
                if !seen.insert(k.name.clone()) {
                    let st = Path::new(&ek.file).file_stem().and_then(|s| s.to_str()).unwrap_or("dup");
                    if let Some(c) = std::iter::once(format!("{st}_{}", k.name))
                        .chain((2..).map(|n| format!("{st}_{}_{n}", k.name)))
                        .find(|c| seen.insert(c.clone())) { k.name = c; }
                }
                k
            }).collect();
            let mb = ks.iter().map(|k| kernel_reg_budget(k, budget)).fold(budget, |a, b| RegBudget {
                max_gprs: a.max_gprs.max(b.max_gprs), max_vecs: a.max_vecs.max(b.max_vecs),
            });
            let (b, _) = compile_kernels_wasm_with_memory(&ks, mb, cfg.wasm_import_memory)
                .map_err(|e| e.to_string())?;
            write_file(out_p, &b, false)?;
        } else {
            fs::create_dir_all(out_p).map_err(|e| format!("mkdir '{}': {e}", out_p.display()))?;
            for (ek, cw, _, _) in &comp {
                let b = if cfg.wasm_import_memory {
                    compile_kernels_wasm_with_memory(
                        std::slice::from_ref(&ek.kernel), kernel_reg_budget(&ek.kernel, budget), true,
                    ).map_err(|e| e.to_string())?.0
                } else {
                    verify_wasm_module(&cw.wasm_bytes).map_err(|e| e.to_string())?;
                    cw.wasm_bytes.clone()
                };
                write_file(&out_p.join(format!("{}.wasm", ek.name)), &b, false)?;
            }
        }
    }
    println!(
        "zero-cc scan root={} target=Wasm32 files={files} fns={fns} extracted={} compiled={} \
         skipped={skip} import_mem={} elapsed_ms={:.2}",
        cfg.input.display(), kernels.len(), comp.len(), cfg.wasm_import_memory,
        t0.elapsed().as_secs_f64() * 1000.0
    );
    for (ek, cw, o, opt) in &comp {
        let s = &cw.summary;
        println!(
            "  kernel={} file={} ops={}->{} divs={}->{} mode={:?} wasm={}B insns={} simd={} wasm_divs={}",
            ek.name, ek.file, o.total_nodes, opt.total_nodes, o.divs_rems, opt.divs_rems,
            cw.vector_mode, cw.wasm_bytes.len(), s.total_insns, s.simd_insns, s.div_rem_insns
        );
    }
    Ok(())
}
fn write_rust_emit(out_p: &Path, files: &[(String, String)], merged: Option<&str>) -> Result<(), String> {
    if out_p.extension().and_then(|e| e.to_str()) == Some("rs") {
        let body = merged.map(str::to_string)
            .unwrap_or_else(|| files.iter().map(|(_, s)| s.as_str()).collect());
        return write_file(out_p, body.as_bytes(), false);
    }
    fs::create_dir_all(out_p).map_err(|e| format!("mkdir '{}': {e}", out_p.display()))?;
    for (name, body) in files { write_file(&out_p.join(name), body.as_bytes(), false)?; }
    Ok(())
}
fn run_catalyze(cfg: &CliArgs, cpu: &CpuProfile, t0: Instant) -> Result<(), String> {
    let certs: Vec<CheckProofCert> = match &cfg.check_cert {
        Some(p) => {
            let raw = fs::read_to_string(p).map_err(|e| format!("read '{}': {e}", p.display()))?;
            parse_check_certs_auto(&raw)?
        }
        None => Vec::new(),
    };
    let dmap = if cfg.domains.is_empty() { BTreeMap::new() }
        else { BTreeMap::from([("*".into(), cfg.domains.clone())]) };
    let wanted: Option<BTreeSet<&str>> = cfg.kernel_filter.as_deref().map(|s| {
        s.split(',').map(str::trim).filter(|x| !x.is_empty()).collect()
    });
    if cfg.format != OutputFormat::Text {
        let mut rep = catalyze_crate_with_certs(&cfg.input, cpu, &dmap, &certs)
            .map_err(|e| e.to_string())?;
        if let Some(w) = &wanted {
            rep.compiled.retain(|c| w.contains(c.fn_name.as_str()));
            rep.blockers.retain(|b| w.contains(b.fn_name.as_str()));
            let (cc, bc) = (rep.compiled.len(), rep.blockers.len());
            (rep.summary.compiled_count, rep.summary.blocker_count) = (cc, bc);
            rep.summary.total_fns = cc.saturating_add(bc).saturating_add(rep.summary.skipped_count);
            rep.summary.lowering_mass_permille = permille_ratio(cc, cc.saturating_add(bc));
        }
        let rendered = if cfg.format == OutputFormat::Markdown {
            format_catalyze_markdown(&rep)
        } else {
            format_catalyze_json(&rep)
        };
        println!("{}", rendered.trim_end_matches('\n'));
        return Ok(());
    }
    let meta = fs::metadata(&cfg.input).map_err(|e| format!("stat '{}': {e}", cfg.input.display()))?;
    if meta.is_file() {
        fs::read_to_string(&cfg.input).map_err(|e| format!("read '{}': {e}", cfg.input.display()))?;
    } else if meta.is_dir() {
        fs::read_dir(&cfg.input).map_err(|e| format!("readdir '{}': {e}", cfg.input.display()))?;
    }
    let reports = catalyze_path_with_certs(&cfg.input, cpu, &dmap, &certs).map_err(|e| e.to_string())?;
    let keep = |name: &str| wanted.as_ref().is_none_or(|w| w.contains(name));
    let (mut fns_tot, mut skip_tot, mut rows, mut blockers) = (0, 0, Vec::new(), Vec::new());
    let (mut cov_op, mut tot_op) = (0u64, 0u64);
    for r in &reports {
        fns_tot += r.functions_seen;
        skip_tot += r.skipped_non_candidates;
        cov_op = cov_op.saturating_add(r.core_mass.covered_op_mass);
        tot_op = tot_op.saturating_add(r.core_mass.total_core_op_mass);
        rows.extend(r.kernels.iter().filter(|k| keep(&k.fn_name)));
        blockers.extend(r.blockers.iter().filter(|b| keep(&b.fn_name)).map(|b| (&r.file, b)));
    }
    let mass = permille_ratio(rows.len(), rows.len().saturating_add(blockers.len()));
    let core_m = zero_cc::catalyze::lowering_mass_permille(
        cov_op.min(1_000_000_000), tot_op.min(1_000_000_000),
    );
    println!(
        "[ZERO-CC-CATALYZE-SUMMARY] root={} cpu={} vec_budget={} files={} fns={} kernels={} \
         blockers={} skipped={} lowering_mass_permille={mass} core_lowering_mass_permille={core_m} \
         elapsed_ms={:.2}",
        cfg.input.display(), cpu.name, cpu.vec_regs, reports.len(), fns_tot, rows.len(),
        blockers.len(), skip_tot, t0.elapsed().as_secs_f64() * 1000.0
    );
    for r in &rows {
        let (o, p) = (&r.original_cost, &r.optimized_cost);
        println!(
            "[ZERO-CC-CATALYZE] file={} fn={} line={} cpu={} ops={}->{} lat={}->{} divs={}->{} \
             peak_gprs={} peak_vecs={}/{} k_unroll={} spills={} et_exec_cycles={} zero_spills={} \
             putget={} bit_exact={} ntf1=ok net_cycles_saved={} checksum=0x{:016x}",
            r.file, r.fn_name, r.line, r.cpu_profile, o.total_nodes, p.total_nodes, o.total_latency,
            p.total_latency, o.divs_rems, p.divs_rems, r.peak_gprs, r.peak_vecs, r.vec_budget, r.k_unroll,
            r.spill_count, r.et_exec_cycles, r.zero_spills, r.putget_ok, r.bit_exact, r.net_cycles_saved,
            r.checksum_opt
        );
    }
    for (file, b) in &blockers {
        println!(
            "[ZERO-CC-BLOCKER] file={file} fn={} line={} error_kind={} reason=\"{}\" fix_hint=\"{}\"",
            b.fn_name, b.line, b.error_kind.as_str(), b.reason, b.fix_hint
        );
    }
    if let Some(out_p) = &cfg.emit_opt_rust {
        let items: Vec<_> = rows.iter()
            .map(|r| (format!("{}.rs", r.fn_name), format!("{}\n", r.optimized_rust))).collect();
        write_rust_emit(out_p, &items, None)?;
    }
    Ok(())
}
fn run_emit_spec(cfg: &CliArgs, kind: &str, t0: Instant) -> Result<(), String> {
    let profiles = if cfg.cpu.as_deref() == Some("all") {
        cfg.cpu_spec.as_deref()
            .map_or_else(all_supported_cpu_specs, load_cpu_specs_from_path)
            .map_err(|e| e.to_string())?
    } else {
        vec![resolve_cpu_profile(cfg.cpu.as_deref(), cfg.cpu_spec.as_deref()).map_err(|e| e.to_string())?]
    };
    let (mut files, mut merged) = (Vec::new(), String::new());
    if kind == "fractal_1d" {
        for prof in &profiles {
            let art = emit_fractal_1d_for_profile(prof).map_err(|e| e.to_string())?;
            if profiles.len() == 1 { merged.push_str(&art.rust_source); }
            else { merged.push_str(&format!("pub mod {} {{\n{}}}\n\n", prof.name, art.rust_source)); }
            let m = &art.meta;
            println!(
                "zero-cc spec=fractal_1d profile={} simd={} ballot_lanes={} ballot_depth={} \
                 prefix_lanes={} prefix_depth={} l1d_slots={} l2_slots={} fixed_point={} \
                 zero_spills={} ballot_chk={:#018x} prefix_chk={:#018x} compile_us={}",
                m.profile, m.simd.as_str(), m.ballot_lanes, m.ballot_depth, m.prefix_lanes, m.prefix_depth,
                m.l1d_u32_slots, m.l2_u32_slots, art.fixed_point_ok, art.zero_spills, m.ballot_checksum,
                m.prefix_checksum, t0.elapsed().as_micros()
            );
            files.push((format!("{}_fractal_1d.rs", prof.name), art.rust_source));
        }
    } else {
        const PRESETS: [(&str, fn() -> KernelSpec); 3] = [
            ("ballot", || KernelSpec::MaskedEqBallot { name: "slot_ballot".into(), elem_ty: ElemTy::U32 }),
            ("lce", || KernelSpec::PrefixEqLen { name: "prefix_lce".into(), elem_ty: ElemTy::U8 }),
            ("affine", || KernelSpec::AffineMap {
                name: "affine_map".into(), elem_ty: ElemTy::U32, mul: 3, add: 7, mask: 0xFFFF,
            }),
        ];
        let specs: Vec<_> = if kind == "all" { PRESETS.iter().map(|(_, f)| f()).collect() } else {
            vec![PRESETS.iter().find(|(k, _)| *k == kind).map(|(_, f)| f()).ok_or_else(|| {
                format!("unknown --emit-spec '{kind}' (expected ballot|lce|affine|all|fractal_1d)")
            })?]
        };
        for prof in &profiles {
            for spec in &specs {
                let art = bootstrap_spec_for_profile(spec, prof).map_err(|e| e.to_string())?;
                let entry = spec_entry_fn_name(spec, prof);
                merged.push_str(&format!(
                    "// profile={} spec={entry}\n{}\n", art.profile, art.self_emitted_rust
                ));
                let (c1, c2) = (&art.live_cost_r1, &art.live_cost_r2);
                println!(
                    "zero-cc spec={entry} profile={} simd={} lanes={} lat={}->{} ops={}->{} \
                     fixed_point={} zero_spills={} checksum={:#018x} compile_us={}",
                    art.profile, art.simd.as_str(), art.lanes, c1.total_latency, c2.total_latency,
                    c1.total_nodes, c2.total_nodes, art.fixed_point_ok, art.zero_spills, art.checksum,
                    t0.elapsed().as_micros()
                );
                files.push((format!("{}_{entry}.rs", art.profile), art.self_emitted_rust));
            }
        }
    }
    if let Some(out_p) = &cfg.emit_opt_rust { write_rust_emit(out_p, &files, Some(&merged))?; }
    Ok(())
}
fn run_native_explicit(
    cfg: &CliArgs, isa: TargetIsa, budget: RegBudget, cpu: &CpuProfile, t0: Instant,
) -> Result<(), String> {
    let pf = cpu.prefetch_distance_bytes();
    if let Some(p) = &cfg.emit_pipe_exec {
        let sel = load_selected_many(cfg)?;
        let ks: Vec<_> = sel.iter()
            .map(|(e, _, _)| (&e.kernel, kernel_reg_budget(&e.kernel, budget))).collect();
        let pe = zero_cc::isa::compile_pipe_elf_exec_many(&ks, isa, pf).map_err(|e| e.to_string())?;
        write_file(p, &pe.elf_bytes, true)?;
        println!(
            "zero-cc pipe_exec={} isa={isa:?} kernels={} elf_bytes={} bss_bytes={} max_blocks={} \
             insns={} zero_spills={} entry=0x{:x} compile_us={}",
            p.display(), pe.kernel_syms.join(","), pe.elf_bytes.len(), pe.bss_bytes, pe.max_blocks,
            pe.direct_insns, pe.zero_spills, pe.entry_vaddr, t0.elapsed().as_micros()
        );
        if cfg.emit_elf.is_none() && cfg.emit_exec.is_none() && cfg.emit_wasm.is_none() { return Ok(()); }
    }
    if cfg.input.is_file() && cfg.emit_exec.is_none()
        && isa == TargetIsa::X86_64 && cfg.kernel_filter.is_none()
    {
        if let Ok(Ok(tk)) = fs::read_to_string(&cfg.input).map(|s| parse_rust_tensor_kernel(&s, budget)) {
            let obj = compile_tensor_to_elf(&tk).map_err(|e| e.to_string())?;
            verify_elf64_object(&obj.elf_bytes).map_err(|e| e.to_string())?;
            if let Some(p) = &cfg.emit_elf { write_file(p, &obj.elf_bytes, false)?; }
            println!(
                "zero-cc tensor={} file={} cpu={} isa=X86_64_AVX512 mode=Avx512F32 tile={}x{} \
                 insns={} zero_spills={} rel_bytes={} syms={} compile_us={}",
                tk.name, cfg.input.display(), cpu.name, tk.tile.mr, tk.tile.nr_wide, obj.direct_insns,
                obj.zero_spills, obj.elf_bytes.len(), obj.symbols.join(","), t0.elapsed().as_micros()
            );
            return Ok(());
        }
    }
    let mut fb = Fb8(isa, 0, 0);
    for (ek, o, opt) in load_selected_many(cfg)? {
        let kb = kernel_reg_budget(&ek.kernel, budget);
        let obj = emit_kernel_elf_with_pf(&ek.kernel, kb, isa, true, false, pf).map_err(|e| e.to_string())?;
        verify_elf64_object(&obj.elf_bytes).map_err(|e| e.to_string())?;
        let exec = compile_standalone_elf_exec_with_pf(&ek.kernel, kb, isa, &[], pf)
            .map_err(|e| e.to_string())?;
        let esum = verify_elf64_executable(&exec.elf_bytes).map_err(|e| e.to_string())?;
        if let Some(p) = &cfg.emit_elf { write_file(p, &obj.elf_bytes, false)?; }
        if let Some(p) = &cfg.emit_exec { write_file(p, &exec.elf_bytes, true)?; }
        if let Some(p) = &cfg.emit_wasm {
            let w = compile_kernel_wasm(&ek.kernel, kb).map_err(|e| e.to_string())?;
            verify_wasm_module(&w.wasm_bytes).map_err(|e| e.to_string())?;
            let dest = if p.is_dir() { p.join(format!("{}.wasm", ek.name)) } else { p.into() };
            write_file(&dest, &w.wasm_bytes, false)?;
        }
        let tag = fb.tag(ek.kernel.bufs.iter().any(|b| b.lanes == 8), obj.vector_mode, &cpu.name);
        println!(
            "zero-cc kernel={} file={} isa={isa:?}{tag} ops={}->{} divs={}->{} direct_insns={} \
             rel_share={}% exec_share={}% zero_spills={} rel_bytes={} exec_bytes={} \
             entry=0x{:x} compile_us={}",
            ek.name, ek.file, o.total_nodes, opt.total_nodes, o.divs_rems, opt.divs_rems, obj.direct_insns,
            obj.direct_share_pct, exec.direct_share_pct, obj.zero_spills && exec.zero_spills,
            obj.elf_bytes.len(), exec.elf_bytes.len(), esum.entry_vaddr, t0.elapsed().as_micros()
        );
        if isa == TargetIsa::X86_64 {
            if cfg.bench { run_bench(&ek.kernel, kb, cpu, false)?; }
            if cfg.bench_ram { run_bench(&ek.kernel, kb, cpu, true)?; }
        }
    }
    fb.warn();
    Ok(())
}
fn resolve_cargo_dep_roots(target: &Path) -> Result<Vec<(String, String, String, Option<PathBuf>)>, String> {
    let manifest_path = if target.is_file() && target.file_name().is_some_and(|n| n == "Cargo.toml") {
        target.to_path_buf()
    } else if target.join("Cargo.toml").is_file() {
        target.join("Cargo.toml")
    } else {
        return Err(format!("Cargo.toml not found under '{}'", target.display()));
    };
    let pkg_dir = manifest_path.parent().unwrap_or(Path::new(".")).to_path_buf();
    let mut lock_path = None;
    let mut anc = Some(pkg_dir.as_path());
    for _ in 0..8 {
        if let Some(d) = anc {
            let cand = d.join("Cargo.lock");
            if cand.is_file() {
                lock_path = Some(cand);
                break;
            }
            anc = d.parent();
        }
    }
    let lock_path = lock_path.ok_or_else(|| {
        format!("missing Cargo.lock for '{}' (run cargo generate-lockfile)", pkg_dir.display())
    })?;
    let ws_root = lock_path.parent().unwrap_or(&pkg_dir).to_path_buf();
    let lock_raw = fs::read_to_string(&lock_path)
        .map_err(|e| format!("corrupt Cargo.lock '{}': {e}", lock_path.display()))?;
    let comment_end = |line: &str| -> usize {
        let mut in_q = false;
        let mut esc = false;
        for (i, ch) in line.bytes().enumerate() {
            if esc { esc = false; continue; }
            if ch == b'\\' && in_q { esc = true; continue; }
            if ch == b'"' { in_q = !in_q; continue; }
            if ch == b'#' && !in_q { return i; }
        }
        line.len()
    };
    let unquote = |s: &str| -> Option<String> {
        let t = s.trim();
        let rest = t.strip_prefix('"')?;
        let end = rest.find('"')?;
        Some(rest[..end].to_string())
    };
    let extract_quoted = |s: &str, out: &mut Vec<String>| {
        let b = s.as_bytes();
        let mut i = 0usize;
        while i < b.len() {
            if b[i] == b'"' {
                i += 1;
                let st = i;
                while i < b.len() && b[i] != b'"' {
                    if b[i] == b'\\' && i + 1 < b.len() { i += 2; } else { i += 1; }
                }
                if i < b.len() {
                    out.push(s[st..i].to_string());
                    i += 1;
                }
            } else {
                i += 1;
            }
        }
    };
    type LockEntry = (String, String, Option<String>, Option<String>, Vec<(String, Option<String>)>);
    let mut lock_list: Vec<LockEntry> = Vec::new();
    let mut cur: Option<LockEntry> = None;
    let mut in_deps = false;
    for raw_ln in lock_raw.lines() {
        let ln = raw_ln[..comment_end(raw_ln)].trim();
        if ln.is_empty() { continue; }
        if ln == "[[package]]" {
            if let Some(p) = cur.take() { lock_list.push(p); }
            cur = Some((String::new(), String::new(), None, None, Vec::new()));
            in_deps = false;
            continue;
        }
        if ln.starts_with('[') {
            in_deps = false;
            continue;
        }
        let Some(pkg) = cur.as_mut() else { continue; };
        if in_deps {
            let mut items = Vec::new();
            extract_quoted(ln, &mut items);
            for it in items {
                let mut sp = it.split_whitespace();
                if let Some(dn) = sp.next() {
                    let dv = sp.next().filter(|v| !v.starts_with('(')).map(str::to_string);
                    pkg.4.push((dn.to_string(), dv));
                }
            }
            if ln.contains(']') { in_deps = false; }
            continue;
        }
        if let Some((k, v)) = ln.split_once('=') {
            let (kt, vt) = (k.trim(), v.trim());
            match kt {
                "name" => { if let Some(s) = unquote(vt) { pkg.0 = s; } }
                "version" => { if let Some(s) = unquote(vt) { pkg.1 = s; } }
                "source" => { pkg.2 = unquote(vt); }
                "checksum" => { pkg.3 = unquote(vt); }
                "dependencies" => {
                    let mut items = Vec::new();
                    extract_quoted(vt, &mut items);
                    for it in items {
                        let mut sp = it.split_whitespace();
                        if let Some(dn) = sp.next() {
                            let dv = sp.next().filter(|w| !w.starts_with('(')).map(str::to_string);
                            pkg.4.push((dn.to_string(), dv));
                        }
                    }
                    if !vt.contains(']') { in_deps = true; }
                }
                _ => {}
            }
        }
    }
    if let Some(p) = cur.take() { lock_list.push(p); }
    if lock_list.is_empty() {
        return Err(format!("corrupt Cargo.lock '{}': no [[package]] entries", lock_path.display()));
    }
    let mut lock_pkgs: BTreeMap<String, LockEntry> = BTreeMap::new();
    let mut by_name: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for entry in lock_list {
        if entry.0.is_empty() || entry.1.is_empty() {
            return Err(format!("corrupt Cargo.lock '{}': package missing name or version", lock_path.display()));
        }
        if let Some(chk) = &entry.3 {
            if chk.len() != 64 || !chk.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!(
                    "corrupt Cargo.lock '{}': invalid checksum for {}@{}",
                    lock_path.display(), entry.0, entry.1
                ));
            }
        }
        if entry.2.as_deref().is_some_and(|s| s.starts_with("registry+")) && entry.3.is_none() {
            return Err(format!(
                "corrupt Cargo.lock '{}': registry package {}@{} missing checksum",
                lock_path.display(), entry.0, entry.1
            ));
        }
        let id = format!("{}@{}", entry.0, entry.1);
        by_name.entry(entry.0.clone()).or_default().push(id.clone());
        lock_pkgs.insert(id, entry);
    }
    type ParsedManifest = (
        Option<String>, Option<String>, Vec<String>,
        BTreeMap<String, PathBuf>, BTreeSet<String>,
    );
    let parse_manifest = |mpath: &Path| -> Result<ParsedManifest, String> {
        let raw = fs::read_to_string(mpath)
            .map_err(|e| format!("read '{}': {e}", mpath.display()))?;
        let base = mpath.parent().unwrap_or(Path::new("."));
        let (mut sec, mut in_mem) = (String::new(), false);
        let (mut pname, mut pver, mut members) = (None, None, Vec::new());
        let (mut pdeps, mut ndeps) = (BTreeMap::new(), BTreeSet::new());
        let (mut tab_pkg, mut tab_path, mut tab_opt) = (None::<String>, None::<PathBuf>, false);
        let flush_tab = |sec_s: &str, tp: &mut Option<String>, tpa: &mut Option<PathBuf>,
                         to: &mut bool, pd: &mut BTreeMap<String, PathBuf>, nd: &mut BTreeSet<String>| {
            if let Some(dk) = sec_s.strip_prefix("dependencies.") {
                let real_name = tp.take().unwrap_or_else(|| dk.to_string());
                if let Some(p) = tpa.take() {
                    pd.insert(real_name.clone(), p);
                }
                if !*to {
                    nd.insert(real_name);
                }
                *to = false;
            }
        };
        for raw_ln in raw.lines() {
            let ln = raw_ln[..comment_end(raw_ln)].trim();
            if ln.is_empty() { continue; }
            if ln.starts_with('[') && ln.ends_with(']') {
                flush_tab(&sec, &mut tab_pkg, &mut tab_path, &mut tab_opt, &mut pdeps, &mut ndeps);
                sec = ln[1..ln.len() - 1].trim().to_string();
                in_mem = false;
                continue;
            }
            if in_mem {
                extract_quoted(ln, &mut members);
                if ln.contains(']') { in_mem = false; }
                continue;
            }
            let Some((k, v)) = ln.split_once('=') else { continue; };
            let (kt, vt) = (k.trim(), v.trim());
            if sec == "package" {
                if kt == "name" { pname = unquote(vt); }
                else if kt == "version" { pver = unquote(vt); }
            } else if sec == "workspace" && kt == "members" {
                extract_quoted(vt, &mut members);
                if !vt.contains(']') { in_mem = true; }
            } else if sec.starts_with("dependencies.") {
                if kt == "package" { tab_pkg = unquote(vt); }
                else if kt == "path" { if let Some(p) = unquote(vt) { tab_path = Some(base.join(p)); } }
                else if kt == "optional" && vt == "true" { tab_opt = true; }
            } else if sec == "dependencies" || sec == "workspace.dependencies"
                || (sec.starts_with("target.") && sec.ends_with(".dependencies"))
            {
                let is_req_sec = sec == "dependencies";
                if let Some((dk, sub)) = kt.split_once('.') {
                    let dk = dk.trim();
                    let sub = sub.trim();
                    if sub == "path" {
                        if let Some(p) = unquote(vt) { pdeps.insert(dk.to_string(), base.join(p)); }
                    }
                    if is_req_sec && sub != "optional" && !vt.contains("optional = true") {
                        ndeps.insert(dk.to_string());
                    }
                } else {
                    let mut real_name = kt.to_string();
                    let mut is_opt = false;
                    if vt.starts_with('{') {
                        if let Some(pos) = vt.find("package") {
                            if let Some((_, rhs)) = vt[pos..].split_once('=') {
                                if let Some(pn) = unquote(rhs) { real_name = pn; }
                            }
                        }
                        if let Some(pos) = vt.find("path") {
                            if let Some((_, rhs)) = vt[pos..].split_once('=') {
                                if let Some(pp) = unquote(rhs) { pdeps.insert(real_name.clone(), base.join(pp)); }
                            }
                        }
                        if let Some(pos) = vt.find("optional") {
                            if let Some((_, rhs)) = vt[pos..].split_once('=') {
                                if rhs.trim_start().starts_with("true") { is_opt = true; }
                            }
                        }
                    }
                    if is_req_sec && !is_opt {
                        ndeps.insert(real_name);
                    }
                }
            }
        }
        flush_tab(&sec, &mut tab_pkg, &mut tab_path, &mut tab_opt, &mut pdeps, &mut ndeps);
        Ok((pname, pver, members, pdeps, ndeps))
    };
    let (root_name, root_ver, root_members, root_pdeps, root_ndeps) = parse_manifest(&manifest_path)?;
    let mut path_map: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut scan_queue: VecDeque<PathBuf> = VecDeque::new();
    let mut scanned_dirs: BTreeSet<PathBuf> = BTreeSet::new();
    scan_queue.push_back(pkg_dir.clone());
    if ws_root != pkg_dir && ws_root.join("Cargo.toml").is_file() {
        scan_queue.push_back(ws_root.clone());
    }
    let mut ws_member_dirs: Vec<PathBuf> = Vec::new();
    for (dn, dp) in &root_pdeps {
        if !dp.join("Cargo.toml").is_file() {
            return Err(format!("stale Cargo.lock: missing path dependency '{dn}' at '{}'", dp.display()));
        }
        path_map.insert(dn.clone(), dp.clone());
        scan_queue.push_back(dp.clone());
    }
    while let Some(dir) = scan_queue.pop_front() {
        let canon = fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
        if !scanned_dirs.insert(canon) { continue; }
        let mp = dir.join("Cargo.toml");
        if !mp.is_file() { continue; }
        let Ok((pn, _, mems, pds, _)) = parse_manifest(&mp) else { continue; };
        if let Some(n) = pn { path_map.entry(n).or_insert_with(|| dir.clone()); }
        for (dn, dp) in pds {
            if dp.join("Cargo.toml").is_file() {
                path_map.entry(dn).or_insert_with(|| dp.clone());
                scan_queue.push_back(dp);
            }
        }
        for m in mems {
            if let Some(prefix) = m.strip_suffix("/*") {
                let pdir = dir.join(prefix);
                if let Ok(rd) = fs::read_dir(&pdir) {
                    let mut subs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
                    subs.sort();
                    for sub in subs {
                        if sub.join("Cargo.toml").is_file() {
                            if dir == pkg_dir { ws_member_dirs.push(sub.clone()); }
                            scan_queue.push_back(sub);
                        }
                    }
                }
            } else {
                let sub = dir.join(&m);
                if sub.join("Cargo.toml").is_file() {
                    if dir == pkg_dir { ws_member_dirs.push(sub.clone()); }
                    scan_queue.push_back(sub);
                }
            }
        }
    }
    let mut roots: Vec<String> = Vec::new();
    if let Some(rn) = &root_name {
        let matched = if let Some(rv) = &root_ver {
            let cid = format!("{rn}@{rv}");
            if lock_pkgs.contains_key(&cid) { Some(cid) } else { None }
        } else {
            by_name.get(rn).and_then(|v| v.first().cloned())
        };
        let Some(rid) = matched else {
            return Err(format!("stale Cargo.lock: root package '{rn}' not found in '{}'", lock_path.display()));
        };
        for nd in &root_ndeps {
            if !by_name.contains_key(nd) {
                return Err(format!(
                    "stale Cargo.lock: manifest dependency '{nd}' missing from '{}'", lock_path.display()
                ));
            }
        }
        roots.push(rid);
    } else if !root_members.is_empty() {
        for mdir in &ws_member_dirs {
            let (mn, mv, _, mpds, mnds) = parse_manifest(&mdir.join("Cargo.toml"))?;
            for (dn, dp) in &mpds {
                if !dp.join("Cargo.toml").is_file() {
                    return Err(format!("stale Cargo.lock: missing path dependency '{dn}' at '{}'", dp.display()));
                }
            }
            if let Some(n) = mn {
                let matched = if let Some(v) = mv {
                    let cid = format!("{n}@{v}");
                    if lock_pkgs.contains_key(&cid) { Some(cid) } else { None }
                } else {
                    by_name.get(&n).and_then(|v| v.first().cloned())
                };
                let Some(mid) = matched else {
                    return Err(format!(
                        "stale Cargo.lock: workspace member '{n}' missing from '{}'", lock_path.display()
                    ));
                };
                for nd in &mnds {
                    if !by_name.contains_key(nd) {
                        return Err(format!(
                            "stale Cargo.lock: dependency '{nd}' of '{n}' missing from '{}'", lock_path.display()
                        ));
                    }
                }
                roots.push(mid);
            }
        }
    }
    if roots.is_empty() {
        return Err(format!("stale Cargo.lock: no root packages resolved for '{}'", manifest_path.display()));
    }
    let mut active: BTreeSet<String> = BTreeSet::new();
    let mut bfs: VecDeque<String> = roots.into_iter().collect();
    let mut adj: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut in_deg: BTreeMap<String, usize> = BTreeMap::new();
    while let Some(cid) = bfs.pop_front() {
        if !active.insert(cid.clone()) { continue; }
        in_deg.entry(cid.clone()).or_insert(0);
        let Some(pkg) = lock_pkgs.get(&cid) else { continue; };
        for (dn, dv) in &pkg.4 {
            let dep_id = if let Some(v) = dv {
                let key = format!("{dn}@{v}");
                if lock_pkgs.contains_key(&key) { Some(key) } else { None }
            } else {
                by_name.get(dn).and_then(|v| v.first().cloned())
            };
            let Some(did) = dep_id else {
                return Err(format!(
                    "stale Cargo.lock: unresolved dependency '{dn}' referenced by '{cid}'"
                ));
            };
            if did == cid { continue; }
            if adj.entry(did.clone()).or_default().insert(cid.clone()) {
                *in_deg.entry(cid.clone()).or_insert(0) += 1;
            }
            if !active.contains(&did) {
                bfs.push_back(did);
            }
        }
    }
    let mut ready: BTreeSet<String> = in_deg.iter()
        .filter(|(_, &deg)| deg == 0).map(|(k, _)| k.clone()).collect();
    let mut order: Vec<String> = Vec::with_capacity(active.len());
    while let Some(u) = ready.pop_first() {
        order.push(u.clone());
        if let Some(nexts) = adj.get(&u) {
            for v in nexts {
                if let Some(d) = in_deg.get_mut(v) {
                    *d = d.saturating_sub(1);
                    if *d == 0 { ready.insert(v.clone()); }
                }
            }
        }
    }
    if order.len() != active.len() {
        return Err("dependency cycle detected in Cargo.lock graph".into());
    }
    let cargo_home = env::var_os("CARGO_HOME").map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".cargo")));
    let mut reg_src_dirs: Vec<PathBuf> = Vec::new();
    if let Some(ch) = cargo_home {
        let base = ch.join("registry").join("src");
        if let Ok(rd) = fs::read_dir(&base) {
            let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            dirs.sort();
            reg_src_dirs = dirs;
        }
    }
    let mut out = Vec::with_capacity(order.len());
    for id in order {
        let Some(pkg) = lock_pkgs.get(&id) else { continue; };
        let src_dir = if let Some(pdir) = path_map.get(&pkg.0) {
            let cand = pdir.join("src");
            if cand.is_dir() { Some(cand) } else { Some(pdir.clone()) }
        } else {
            let slug = format!("{}-{}", pkg.0, pkg.1);
            reg_src_dirs.iter().find_map(|base| {
                let cdir = base.join(&slug);
                if cdir.is_dir() {
                    let sdir = cdir.join("src");
                    if sdir.is_dir() { Some(sdir) } else { Some(cdir) }
                } else {
                    None
                }
            })
        };
        out.push((id, pkg.0.clone(), pkg.1.clone(), src_dir));
    }
    Ok(out)
}
fn run_deps_catalyze(cfg: &CliArgs, cpu: &CpuProfile, t0: Instant) -> Result<(), String> {
    let nodes = resolve_cargo_dep_roots(&cfg.input)?;
    let all_certs: Vec<CheckProofCert> = match &cfg.check_cert {
        Some(p) => {
            let raw = fs::read_to_string(p).map_err(|e| format!("read '{}': {e}", p.display()))?;
            parse_check_certs_auto(&raw)?
        }
        None => Vec::new(),
    };
    let dmap = if cfg.domains.is_empty() { BTreeMap::new() }
        else { BTreeMap::from([("*".into(), cfg.domains.clone())]) };
    let wanted: Option<BTreeSet<&str>> = cfg.kernel_filter.as_deref().map(|s| {
        s.split(',').map(str::trim).filter(|x| !x.is_empty()).collect()
    });
    struct CrateRow {
        topo: usize, name: String, version: String, status: &'static str,
        compiled: usize, blockers: usize, core_pm: u32, cnt_pm: u32, spills: usize,
    }
    let (mut rows, mut all_blockers) = (Vec::with_capacity(nodes.len()), Vec::new());
    let (mut tot_audited, mut tot_comp, mut tot_blk, mut tot_spills) = (0usize, 0usize, 0usize, 0usize);
    let (mut tot_cov_op, mut tot_core_op) = (0u64, 0u64);
    for (idx, (_, name, version, src_opt)) in nodes.iter().enumerate() {
        let Some(src_dir) = src_opt else {
            rows.push(CrateRow {
                topo: idx + 1, name: name.clone(), version: version.clone(), status: "Uncached",
                compiled: 0, blockers: 0, core_pm: 0, cnt_pm: 0, spills: 0,
            });
            continue;
        };
        let canon_src = fs::canonicalize(src_dir).ok();
        let name_prefix = format!("{name}/");
        let crate_certs: Vec<CheckProofCert> = all_certs.iter().filter(|c| {
            let tr = c.file.trim();
            if tr.is_empty() || (!tr.contains('/') && !tr.contains('\\')) {
                return false;
            }
            let cp = Path::new(tr);
            cp.starts_with(src_dir)
                || canon_src.as_ref().is_some_and(|cn| cp.starts_with(cn))
                || tr.starts_with(&name_prefix)
        }).cloned().collect();
        let mut rep = catalyze_crate_with_certs(src_dir, cpu, &dmap, &crate_certs)
            .map_err(|e| format!("catalyze '{name}@{version}': {e}"))?;
        if let Some(w) = &wanted {
            rep.compiled.retain(|c| w.contains(c.fn_name.as_str()));
            rep.blockers.retain(|b| w.contains(b.fn_name.as_str()));
            let (cc, bc) = (rep.compiled.len(), rep.blockers.len());
            (rep.summary.compiled_count, rep.summary.blocker_count) = (cc, bc);
            rep.summary.lowering_mass_permille = permille_ratio(cc, cc.saturating_add(bc));
        }
        let sp: usize = rep.compiled.iter().map(|c| c.spill_count).sum();
        tot_audited += 1;
        tot_comp += rep.summary.compiled_count;
        tot_blk += rep.summary.blocker_count;
        tot_spills += sp;
        tot_cov_op = tot_cov_op.saturating_add(rep.summary.covered_op_mass);
        tot_core_op = tot_core_op.saturating_add(rep.summary.total_core_op_mass);
        for b in &rep.blockers {
            all_blockers.push((
                name.clone(), b.file.clone(), b.fn_name.clone(), b.line,
                b.error_kind.as_str().to_string(), b.fix_hint.clone(),
            ));
        }
        rows.push(CrateRow {
            topo: idx + 1, name: name.clone(), version: version.clone(), status: "Cached",
            compiled: rep.summary.compiled_count, blockers: rep.summary.blocker_count,
            core_pm: rep.summary.core_lowering_mass_permille,
            cnt_pm: rep.summary.lowering_mass_permille, spills: sp,
        });
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let agg_cnt_pm = permille_ratio(tot_comp, tot_comp.saturating_add(tot_blk));
    let agg_core_pm = zero_cc::catalyze::lowering_mass_permille(
        tot_cov_op.min(1_000_000_000), tot_core_op.min(1_000_000_000),
    );
    let root_disp = cfg.input.display().to_string();
    let md_cell = |s: &str, fallback: &str| -> String {
        let mut out = String::with_capacity(s.len().max(fallback.len()));
        for ch in s.trim().chars() {
            if ch == '|' || ch == '\n' || ch == '\r' { out.push(' '); }
            else if ch.is_ascii() && !ch.is_ascii_control() { out.push(ch); }
            else { out.push('?'); }
        }
        let cleaned = out.trim();
        if cleaned.is_empty() { fallback.to_string() } else { cleaned.to_string() }
    };
    let json_esc = |s: &str| -> String {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if c.is_ascii() && !c.is_ascii_control() => out.push(c),
                _ => out.push('?'),
            }
        }
        out.push('"');
        out
    };
    match cfg.format {
        OutputFormat::Markdown => {
            let mut md = String::with_capacity(512);
            md.push_str("# zero-cc Dependency Graph Catalyze Report\n\n");
            md.push_str("| Root | CPU | Elapsed_ms | Crates | Audited | Compiled | Blockers | Core_Permille | Count_Permille | Spills |\n");
            md.push_str("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
            let _ = writeln!(
                md, "| {} | {} | {:.2} | {} | {} | {} | {} | {} | {} | {} |",
                md_cell(&root_disp, "<root>"), md_cell(&cpu.name, "<cpu>"), elapsed_ms,
                rows.len(), tot_audited, tot_comp, tot_blk, agg_core_pm, agg_cnt_pm, tot_spills
            );
            md.push_str("\n## Crates\n\n");
            md.push_str("| Topo | Crate | Version | Status | Compiled | Blockers | Core_Permille | Count_Permille | Spills |\n");
            md.push_str("| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |\n");
            for r in &rows {
                let _ = writeln!(
                    md, "| {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                    r.topo, md_cell(&r.name, "<crate>"), md_cell(&r.version, "0.0.0"), r.status,
                    r.compiled, r.blockers, r.core_pm, r.cnt_pm, r.spills
                );
            }
            if !all_blockers.is_empty() {
                md.push_str("\n## Blockers\n\n");
                md.push_str("| Crate | File | Fn | Line | Kind | Fix_Hint |\n");
                md.push_str("| :--- | :--- | :--- | ---: | :--- | :--- |\n");
                for (cn, fl, fnm, ln, kd, fh) in &all_blockers {
                    let _ = writeln!(
                        md, "| {} | {} | {} | {} | {} | {} |",
                        md_cell(cn, "<crate>"), md_cell(fl, "<file>"), md_cell(fnm, "<fn>"),
                        (*ln).max(1), md_cell(kd, "Blocker"), md_cell(fh, "inspect blocker")
                    );
                }
            }
            print!("{md}");
        }
        OutputFormat::Json => {
            let mut js = String::with_capacity(512);
            let _ = write!(
                js,
                "{{\"schema\":\"zero-cc.deps.v1\",\"root\":{},\"cpu\":{},\"elapsed_ms\":{:.3},\
                 \"crates_total\":{},\"crates_audited\":{},\"compiled\":{},\"blockers\":{},\
                 \"core_permille\":{},\"count_permille\":{},\"spills\":{},\"crates\":[",
                json_esc(&root_disp), json_esc(&cpu.name), elapsed_ms,
                rows.len(), tot_audited, tot_comp, tot_blk, agg_core_pm, agg_cnt_pm, tot_spills
            );
            for (i, r) in rows.iter().enumerate() {
                if i > 0 { js.push(','); }
                let _ = write!(
                    js,
                    "{{\"topo\":{},\"crate\":{},\"version\":{},\"status\":{},\"compiled\":{},\
                     \"blockers\":{},\"core_permille\":{},\"count_permille\":{},\"spills\":{}}}",
                    r.topo, json_esc(&r.name), json_esc(&r.version), json_esc(r.status),
                    r.compiled, r.blockers, r.core_pm, r.cnt_pm, r.spills
                );
            }
            js.push_str("]}");
            println!("{js}");
        }
        OutputFormat::Text => {
            println!(
                "[ZERO-CC-DEPS-SUMMARY] root={} cpu={} crates={} audited={} compiled={} blockers={} \
                 core_lowering_mass_permille={} lowering_mass_permille={} spills={} elapsed_ms={:.2}",
                root_disp, cpu.name, rows.len(), tot_audited, tot_comp, tot_blk,
                agg_core_pm, agg_cnt_pm, tot_spills, elapsed_ms
            );
            for r in &rows {
                println!(
                    "[ZERO-CC-DEPS-CRATE] topo={} crate={} version={} status={} compiled={} blockers={} \
                     core_permille={} count_permille={} spills={}",
                    r.topo, r.name, r.version, r.status, r.compiled, r.blockers,
                    r.core_pm, r.cnt_pm, r.spills
                );
            }
            for (cn, fl, fnm, ln, kd, fh) in &all_blockers {
                println!(
                    "[ZERO-CC-DEPS-BLOCKER] crate={cn} file={fl} fn={fnm} line={ln} error_kind={kd} fix_hint=\"{fh}\""
                );
            }
        }
    }
    Ok(())
}
fn run() -> Result<(), String> {
    let (cfg, t0) = (parse_args()?, Instant::now());
    if let Some(kind) = cfg.emit_spec.as_deref() { return run_emit_spec(&cfg, kind, t0); }
    let cpu = resolve_cpu_profile(cfg.cpu.as_deref(), cfg.cpu_spec.as_deref()).map_err(|e| e.to_string())?;
    if cfg.deps { return run_deps_catalyze(&cfg, &cpu, t0); }
    let has_native = cfg.emit_elf.is_some() || cfg.emit_exec.is_some() || cfg.emit_pipe_exec.is_some();
    let target = cfg.target_opt.unwrap_or_else(|| {
        if cfg.emit_wasm.is_some() && !has_native { TargetArch::Wasm32 } else { TargetArch::X86_64 }
    });
    let explicit = has_native || cfg.emit_wasm.is_some()
        || cfg.kernel_filter.is_some() || cfg.bench || cfg.bench_ram || target == TargetArch::Wasm32;
    if cfg.format != OutputFormat::Text
        || cfg.catalyze
        || cfg.check_cert.is_some()
        || cfg.emit_opt_rust.is_some()
        || !explicit
    {
        return run_catalyze(&cfg, &cpu, t0);
    }
    let budget = cpu.reg_budget();
    if target == TargetArch::Wasm32 && !has_native {
        let multi = cfg.kernel_filter.as_deref().is_some_and(|f| f.contains(','));
        if !multi && (cfg.kernel_filter.is_some() || cfg.input.is_file()) {
            let (ek, o, opt) = load_selected_many(&cfg)?.into_iter().next().ok_or("no kernel selected")?;
            let wasm = compile_kernel_wasm(&ek.kernel, kernel_reg_budget(&ek.kernel, budget))
                .map_err(|e| e.to_string())?;
            let (bytes, s) = if cfg.wasm_import_memory {
                compile_kernels_wasm_with_memory(
                    std::slice::from_ref(&ek.kernel), kernel_reg_budget(&ek.kernel, budget), true,
                ).map_err(|e| e.to_string())?
            } else {
                (wasm.wasm_bytes.clone(), verify_wasm_module(&wasm.wasm_bytes).map_err(|e| e.to_string())?)
            };
            if let Some(p) = &cfg.emit_wasm {
                let dest = if p.is_dir() { p.join(format!("{}.wasm", ek.name)) } else { p.into() };
                write_file(&dest, &bytes, false)?;
            }
            println!(
                "zero-cc kernel={} file={} target=Wasm32 mode={:?} ops={}->{} divs={}->{} \
                 wasm_bytes={} insns={} simd_insns={} wasm_divs={} import_mem={} compile_us={}",
                ek.name, ek.file, wasm.vector_mode, o.total_nodes, opt.total_nodes, o.divs_rems,
                opt.divs_rems, bytes.len(), s.total_insns, s.simd_insns, s.div_rem_insns,
                s.imports_memory, t0.elapsed().as_micros()
            );
            return Ok(());
        }
        return run_wasm_crate_scan(&cfg, budget, t0);
    }
    let isa = if target == TargetArch::Aarch64 { TargetIsa::Aarch64 } else { TargetIsa::X86_64 };
    if has_native || cfg.kernel_filter.is_some() {
        return run_native_explicit(&cfg, isa, budget, &cpu, t0);
    }
    let dmap = if cfg.domains.is_empty() { BTreeMap::new() }
        else { BTreeMap::from([("*".into(), cfg.domains.clone())]) };
    let r = extract_and_compile_crate(&cfg.input, isa, budget, &dmap).map_err(|e| e.to_string())?;
    let cpu_tag = if isa == TargetIsa::X86_64 { format!(" cpu={}", cpu.name) } else { String::new() };
    println!(
        "zero-cc scan root={} isa={isa:?}{cpu_tag} files={} fns={} extracted={} compiled={} \
         skipped={} elapsed_ms={:.2}",
        r.root, r.files_scanned, r.functions_seen, r.kernels_extracted, r.compiled.len(), r.skipped,
        t0.elapsed().as_secs_f64() * 1000.0
    );
    let mut fb = Fb8(isa, 0, 0);
    for k in &r.compiled {
        let (o, p) = (&k.original_cost, &k.optimized_cost);
        let tag = fb.tag(k.max_lanes == 8, k.vector_mode, &cpu.name);
        println!(
            "  kernel={} file={}{tag} ops={}->{} divs={}->{} insns={} rel={}B({}%) exec={}B({}%) spills={}",
            k.name, k.file, o.total_nodes, p.total_nodes, o.divs_rems, p.divs_rems, k.direct_insns,
            k.obj_bytes, k.direct_share_pct, k.exec_bytes, k.exec_share_pct, usize::from(!k.zero_spills)
        );
    }
    fb.warn();
    if (cfg.bench || cfg.bench_ram) && isa == TargetIsa::X86_64 {
        for ek in &extract_crate_kernels(&cfg.input, &dmap).map_err(|e| e.to_string())?.2 {
            let kb = kernel_reg_budget(&ek.kernel, budget);
            if compile_kernel_direct(&ek.kernel, kb, isa).is_ok() {
                if cfg.bench { run_bench(&ek.kernel, kb, &cpu, false)?; }
                if cfg.bench_ram { run_bench(&ek.kernel, kb, &cpu, true)?; }
            }
        }
    }
    Ok(())
}
fn main() -> ExitCode {
    if let Err(msg) = run() { eprintln!("error: {msg}"); return ExitCode::FAILURE; }
    ExitCode::SUCCESS
}
