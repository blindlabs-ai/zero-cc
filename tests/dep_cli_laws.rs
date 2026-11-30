#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn fresh_tmp_dir(tag: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "zcc_dep_cli_{tag}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).expect("create temp dir");
    p
}

fn write_text(path: &Path, body: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(path, body).expect("write file");
}

fn assert_zero_blank_md_cells(md: &str, label: &str) {
    assert!(md.is_ascii(), "{label}: Markdown must be pure 7-bit ASCII");
    let mut table_rows = 0usize;
    for (idx, line) in md.lines().enumerate() {
        let tr = line.trim();
        if !tr.starts_with('|') {
            continue;
        }
        assert!(
            tr.ends_with('|'),
            "{label}: malformed table row at line {}: {tr}",
            idx + 1
        );
        table_rows += 1;
        let inner = &tr[1..tr.len() - 1];
        for (col, cell) in inner.split('|').enumerate() {
            assert!(
                !cell.trim().is_empty(),
                "{label}: blank Markdown cell at line {} col {}: {tr}",
                idx + 1,
                col + 1
            );
        }
    }
    assert!(
        table_rows >= 4,
        "{label}: expected at least 4 Markdown table rows, got {table_rows}"
    );
}

fn parse_crate_row_counts(md: &str, crate_name: &str) -> Option<(usize, usize, usize)> {
    let mut in_crates = false;
    for line in md.lines() {
        let tr = line.trim();
        if tr == "## Crates" {
            in_crates = true;
            continue;
        }
        if in_crates && tr.starts_with("## ") {
            break;
        }
        if !in_crates || !tr.starts_with('|') || !tr.ends_with('|') {
            continue;
        }
        let cells: Vec<&str> = tr[1..tr.len() - 1].split('|').map(str::trim).collect();
        if cells.len() == 9 && cells[1] == crate_name {
            let topo = cells[0].parse::<usize>().ok()?;
            let comp = cells[4].parse::<usize>().ok()?;
            let blks = cells[5].parse::<usize>().ok()?;
            return Some((topo, comp, blks));
        }
    }
    None
}

#[test]
fn law_1_two_crate_same_lib_rs_cert_non_collision_and_unlock_knockout() {
    let bin = env!("CARGO_BIN_EXE_zero-cc");
    let root = fresh_tmp_dir("cert_non_collision");
    write_text(
        &root.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crate_a\", \"crate_b\"]\n",
    );
    write_text(
        &root.join("crate_a/Cargo.toml"),
        "[package]\nname = \"crate_a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_text(
        &root.join("crate_b/Cargo.toml"),
        "[package]\nname = \"crate_b\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n\
         [dependencies]\ncrate_a = { path = \"../crate_a\" }\n",
    );
    // Identical relative path (src/lib.rs), identical fn name (quad_cli), identical line (1)!
    let quad_src = "pub fn quad_cli<T>(c: &mut Ctx<T>, x: u64, k: u64) -> u64 { x / (k * k + 1) }\n";
    write_text(&root.join("crate_a/src/lib.rs"), quad_src);
    write_text(&root.join("crate_b/src/lib.rs"), quad_src);
    write_text(
        &root.join("Cargo.lock"),
        "version = 3\n\n\
         [[package]]\nname = \"crate_a\"\nversion = \"0.1.0\"\n\n\
         [[package]]\nname = \"crate_b\"\nversion = \"0.1.0\"\ndependencies = [\n \"crate_a\",\n]\n",
    );

    // 1. Baseline WITHOUT --check: both crate_a and crate_b must be blocked by DivByZero.
    let out_no_cert = Command::new(bin)
        .args(["--deps", "--format", "md", "--cpu", "zen2_rome"])
        .arg(&root)
        .output()
        .expect("run zero-cc --deps without --check");
    assert!(
        out_no_cert.status.success(),
        "baseline --deps failed: {}",
        String::from_utf8_lossy(&out_no_cert.stderr)
    );
    let md_no_cert = String::from_utf8(out_no_cert.stdout).expect("utf8 md");
    assert!(md_no_cert.starts_with("# zero-cc Dependency Graph Catalyze Report\n"));
    assert_zero_blank_md_cells(&md_no_cert, "two_crate_no_cert");
    let (topo_a0, comp_a0, blk_a0) =
        parse_crate_row_counts(&md_no_cert, "crate_a").expect("crate_a row");
    let (topo_b0, comp_b0, blk_b0) =
        parse_crate_row_counts(&md_no_cert, "crate_b").expect("crate_b row");
    assert!(topo_a0 < topo_b0, "dep crate_a must precede dependent crate_b");
    assert_eq!((comp_a0, blk_a0), (0, 1));
    assert_eq!((comp_b0, blk_b0), (0, 1));

    // 2. WITH --check containing ONLY crate_a's canonical cert (plus a bare "lib.rs" decoy!):
    // crate_a MUST unlock (1 compiled, 0 blockers), while crate_b MUST stay blocked (0 compiled, 1 blocker)!
    let canon_a_lib = fs::canonicalize(root.join("crate_a/src/lib.rs")).expect("canon crate_a/src/lib.rs");
    let cert_md = root.join("crate_a_only_certs.md");
    write_text(
        &cert_md,
        &format!(
            "# zero-check Dependency Graph Audit\n\n\
             ## Proven Certificates\n\n\
             | File | Fn | Line | Weight |\n\
             | :--- | :--- | ---: | ---: |\n\
             | {} | quad_cli | 1 | 16 |\n\
             | lib.rs | quad_cli | 1 | 16 |\n",
            canon_a_lib.display()
        ),
    );
    let out_with_cert = Command::new(bin)
        .args(["--deps", "--format", "md", "--cpu", "zen2_rome", "--check"])
        .arg(&cert_md)
        .arg(&root)
        .output()
        .expect("run zero-cc --deps with --check");
    assert!(
        out_with_cert.status.success(),
        "--deps --check failed: {}",
        String::from_utf8_lossy(&out_with_cert.stderr)
    );
    let md_with_cert = String::from_utf8(out_with_cert.stdout).expect("utf8 md");
    assert_zero_blank_md_cells(&md_with_cert, "two_crate_with_cert");
    let (_, comp_a1, blk_a1) =
        parse_crate_row_counts(&md_with_cert, "crate_a").expect("crate_a row with cert");
    let (_, comp_b1, blk_b1) =
        parse_crate_row_counts(&md_with_cert, "crate_b").expect("crate_b row with cert");

    // Live assert_ne! knockouts:
    // (a) Crate A genuinely unlocked vs baseline (0 -> 1 compiled, 1 -> 0 blockers).
    assert_ne!(comp_a1, comp_a0, "crate_a must unlock with its scoped cert");
    assert_ne!(blk_a1, blk_a0, "crate_a blocker must clear with its scoped cert");
    assert_eq!((comp_a1, blk_a1), (1, 0));
    // (b) Crate B did NOT falsely inherit Crate A's src/lib.rs cert or the bare lib.rs decoy!
    assert_ne!(comp_a1, comp_b1, "crate_b must NOT inherit crate_a's src/lib.rs cert");
    assert_eq!((comp_b1, blk_b1), (0, 1));
    assert!(
        md_with_cert.contains("| crate_b |"),
        "expected crate_b blocker row to remain in Markdown report"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn law_2_zero_blank_cell_deps_markdown_json_and_live_wtx() {
    let bin = env!("CARGO_BIN_EXE_zero-cc");
    let root = fresh_tmp_dir("formats");
    write_text(
        &root.join("Cargo.toml"),
        "[package]\nname = \"top\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n\
         [dependencies]\nleaf = { path = \"leaf\" }\n",
    );
    write_text(
        &root.join("src/lib.rs"),
        "pub fn top_add(a: u64, b: u64) -> u64 { a.wrapping_add(b) }\n",
    );
    write_text(
        &root.join("leaf/Cargo.toml"),
        "[package]\nname = \"leaf\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_text(
        &root.join("leaf/src/lib.rs"),
        "pub fn leaf_xor(a: u64, b: u64) -> u64 { a ^ b }\n",
    );
    write_text(
        &root.join("Cargo.lock"),
        "version = 3\n\n\
         [[package]]\nname = \"leaf\"\nversion = \"0.1.0\"\n\n\
         [[package]]\nname = \"top\"\nversion = \"0.1.0\"\ndependencies = [\n \"leaf\",\n]\n",
    );

    let out_md = Command::new(bin)
        .args(["--deps", "--format", "md", "--cpu", "zen2_rome"])
        .arg(&root)
        .output()
        .expect("run --deps --format md");
    assert!(out_md.status.success());
    let md = String::from_utf8(out_md.stdout).expect("utf8 md");
    assert!(md.starts_with("# zero-cc Dependency Graph Catalyze Report\n"));
    assert_zero_blank_md_cells(&md, "fixture_deps_md");
    let (t_leaf, c_leaf, b_leaf) = parse_crate_row_counts(&md, "leaf").expect("leaf row");
    let (t_top, c_top, b_top) = parse_crate_row_counts(&md, "top").expect("top row");
    assert_eq!((t_leaf, t_top), (1, 2));
    assert!(c_leaf >= 1 && b_leaf == 0);
    assert!(c_top >= 1 && b_top == 0);

    let out_json = Command::new(bin)
        .args(["--deps", "--format", "json", "--cpu", "zen2_rome"])
        .arg(&root)
        .output()
        .expect("run --deps --format json");
    assert!(out_json.status.success());
    let js = String::from_utf8(out_json.stdout).expect("utf8 json");
    assert!(js.is_ascii());
    assert!(js.contains("\"schema\":\"zero-cc.deps.v1\""));
    assert!(js.contains("\"crate\":\"leaf\""));
    assert!(js.contains("\"crate\":\"top\""));

    // Live /tmp/wtx_repo/wtx --deps --format md gate.
    let wtx = Path::new("/tmp/wtx_repo/wtx");
    if wtx.join("Cargo.toml").is_file() {
        let out_wtx = Command::new(bin)
            .args(["--deps", "--format", "md", "--cpu", "zen2_rome"])
            .arg(wtx)
            .output()
            .expect("run zero-cc --deps on wtx");
        assert!(
            out_wtx.status.success(),
            "wtx --deps failed: {}",
            String::from_utf8_lossy(&out_wtx.stderr)
        );
        let wtx_md = String::from_utf8(out_wtx.stdout).expect("utf8 wtx md");
        assert!(wtx_md.starts_with("# zero-cc Dependency Graph Catalyze Report\n"));
        assert_zero_blank_md_cells(&wtx_md, "live_wtx_zero_cc_deps");
        assert!(wtx_md.contains("| wtx |"), "expected root crate wtx in report");
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn law_3_fail_closed_cycle_missing_corrupt_stale_cargo_lock_rejection() {
    let bin = env!("CARGO_BIN_EXE_zero-cc");
    let root = fresh_tmp_dir("fail_closed");
    write_text(
        &root.join("Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n\
         [dependencies]\nlib_a = { path = \"lib_a\" }\n",
    );
    write_text(&root.join("src/lib.rs"), "pub fn f(x: u64) -> u64 { x }\n");
    write_text(
        &root.join("lib_a/Cargo.toml"),
        "[package]\nname = \"lib_a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_text(&root.join("lib_a/src/lib.rs"), "pub fn g(x: u64) -> u64 { x }\n");

    // 1. Missing Cargo.lock -> fail closed.
    let miss = Command::new(bin)
        .args(["--deps", "--format", "md"])
        .arg(&root)
        .output()
        .expect("run missing lock");
    assert!(!miss.status.success(), "missing Cargo.lock must fail closed");
    assert!(
        String::from_utf8_lossy(&miss.stderr).contains("missing Cargo.lock"),
        "expected missing Cargo.lock diagnostic, got: {}",
        String::from_utf8_lossy(&miss.stderr)
    );

    // 2. Corrupt Cargo.lock -> fail closed.
    write_text(&root.join("Cargo.lock"), "corrupt-not-toml\n");
    let corrupt = Command::new(bin)
        .args(["--deps", "--format", "md"])
        .arg(&root)
        .output()
        .expect("run corrupt lock");
    assert!(!corrupt.status.success(), "corrupt Cargo.lock must fail closed");
    assert!(
        String::from_utf8_lossy(&corrupt.stderr).contains("corrupt Cargo.lock"),
        "expected corrupt Cargo.lock diagnostic, got: {}",
        String::from_utf8_lossy(&corrupt.stderr)
    );

    // 3. Stale Cargo.lock (missing manifest dependency lib_a) -> fail closed.
    write_text(
        &root.join("Cargo.lock"),
        "version = 3\n[[package]]\nname = \"app\"\nversion = \"0.1.0\"\n",
    );
    let stale = Command::new(bin)
        .args(["--deps", "--format", "md"])
        .arg(&root)
        .output()
        .expect("run stale lock");
    assert!(!stale.status.success(), "stale Cargo.lock must fail closed");
    assert!(
        String::from_utf8_lossy(&stale.stderr).contains("stale Cargo.lock"),
        "expected stale Cargo.lock diagnostic, got: {}",
        String::from_utf8_lossy(&stale.stderr)
    );

    // 4. Cyclic Cargo.lock (app -> lib_a -> app) -> fail closed.
    write_text(
        &root.join("Cargo.lock"),
        "version = 3\n\n\
         [[package]]\nname = \"app\"\nversion = \"0.1.0\"\ndependencies = [\n \"lib_a\",\n]\n\n\
         [[package]]\nname = \"lib_a\"\nversion = \"0.1.0\"\ndependencies = [\n \"app\",\n]\n",
    );
    let cyc = Command::new(bin)
        .args(["--deps", "--format", "md"])
        .arg(&root)
        .output()
        .expect("run cyclic lock");
    assert!(!cyc.status.success(), "cyclic Cargo.lock must fail closed");
    assert!(
        String::from_utf8_lossy(&cyc.stderr).to_lowercase().contains("cycle"),
        "expected cycle diagnostic, got: {}",
        String::from_utf8_lossy(&cyc.stderr)
    );

    // 5. Valid lockfile counterfactual (proves the same fixture succeeds once fixed!).
    write_text(
        &root.join("Cargo.lock"),
        "version = 3\n\n\
         [[package]]\nname = \"app\"\nversion = \"0.1.0\"\ndependencies = [\n \"lib_a\",\n]\n\n\
         [[package]]\nname = \"lib_a\"\nversion = \"0.1.0\"\n",
    );
    let ok = Command::new(bin)
        .args(["--deps", "--format", "md"])
        .arg(&root)
        .output()
        .expect("run valid lock");
    assert_ne!(ok.status.success(), cyc.status.success());
    assert!(ok.status.success(), "valid Cargo.lock must succeed");

    let _ = fs::remove_dir_all(&root);
}
