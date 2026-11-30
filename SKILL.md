---
name: zero-cc
description: Deterministic, zero-dependency Rust kernel compiler and direct machine-code backend (ELF64 ET_EXEC/ET_REL for x86_64 AVX2/AVX-512/AArch64, WASM32+SIMD128, and --emit-opt-rust). Use when compiling pure numeric Rust kernels without LLVM, auditing crate/dependency compilation coverage (--catalyze, --deps), eliminating division/branch/spill bottlenecks, or generating zero-overhead build.rs batch overlays.
---

# zero-cc: Deterministic Rust Kernel Compiler

`zero-cc` parses unmodified Rust source files or full Cargo dependency DAGs into typed Static Single Assignment (SSA) Intermediate Representation (IR), refines value ranges over an interval plus Extended-GCD Chinese Remainder Theorem (CRT) lattice, performs deterministic E-Graph equality saturation, schedules registers with Sethi-Ullman minimum-live-register ordering (`spills == 0`), and emits direct native machine code or optimized safe Rust.

## 1. Core CLI Workflows

Always invoke Cargo with `env -u RUSTFLAGS` when building `zero-cc`. Never invoke Python wrappers; use `--format md` for structured machine- and human-readable reports.

### A. Single-Kernel Direct Compilation & Live Benchmarking
```bash
# Emit relocatable ET_REL (.o) and standalone Linux ET_EXEC, then benchmark in L1/RAM
zero-cc path/to/file.rs \
  --kernel my_kernel \
  --domain "x: 0..=65535, y: -32768..=32767" \
  --emit-elf /tmp/my_kernel.o \
  --emit-exec /tmp/my_kernel \
  --bench
```
- **When to use `--domain`:** Provide tight input intervals whenever the caller guarantees narrower ranges than the Rust primitive type. Narrow domains unlock `u32x8` packing, dead-branch elimination, signed/unsigned Barrett division, and compare-free Mersenne `% (2^k - 1)` reduction.
- **Inspecting emitted machine code:** Always check `objdump -d -M intel /tmp/my_kernel.o` to confirm `0` `div`/`idiv`, `0` stack spills, and the selected lowering mode (`HorizontalI64x4`, `HorizontalI32x8`, `Batch4I64x4`, `Batch8`, or `ScalarFallback`).

### B. Crate-Wide Compilation Audit (`--catalyze`)
```bash
# Audit every function in a crate and print zero-blank-cell Markdown diagnostics
zero-cc --catalyze path/to/crate/src --format md
```
- Reports `Core_Permille`, `Count_Permille`, `Compiled`, `Blockers`, `HostShell`, `Spills`, and exact `File:Line` + `Broken_Line` + `Blocker` + `Fix_Hint` for every non-lowering function.

### C. Zero-Dependency Cargo Workspace & Lockfile DAG Audit (`--deps`)
```bash
# Resolve Cargo.toml + Cargo.lock, verify .crate SHA-256 checksums, and audit bottom-up
zero-cc --deps --format md path/to/crate
```
- Performs pure-Rust RFC 6234 SHA-256 verification and Kahn topological ordering without spawning `cargo` or external tools.

### D. Cargo `build.rs` Integration (Two Modes)
1. **Direct Native `ET_REL` Linking (Zero LLVM on Hot Kernels):**
   - In `build.rs`, run `zero-cc kernel.rs --kernel foo --emit-elf $OUT_DIR/foo.o`, archive with `ar rcs $OUT_DIR/libfoo.a $OUT_DIR/foo.o`, emit `cargo:rustc-link-search=native=$OUT_DIR` and `cargo:rustc-link-lib=static=foo`, and call `unsafe extern "C" { fn zero_cc_foo_batch(dst: *mut T, src: *const T, blocks: u64); }`.
   - Best for contiguous 8-lane elementwise/reduction kernels (e.g., XOR masking, modular indexing, DCT/IDCT, rANS refill) where `zero-cc`'s 2x-unrolled AVX2 `vmovdqu` + `prefetcht0 0x100` loop outperforms LLVM.
2. **Zero-`.o` Safe Rust Overlay (`--emit-opt-rust`):**
   - Emits bounds-check-free `&[[T; 8]]` `.zip` batch functions included via `include!(concat!(env!("OUT_DIR"), "/opt.rs"))`.

### E. Standalone `WASM32` (+`SIMD128`) Emission
```bash
zero-cc path/to/src --emit-wasm /tmp/wasm_out
```

## 2. Writing Kernels That Hit `HorizontalI64x4` / `HorizontalI32x8` (`0` Spills)

1. **Use fixed-lane array signatures** (`&[T; 8]`, `&mut [T; 8]`) for contiguous 256-bit AVX2 lowering:
   - `[u64; 8]` / `[i64; 8]` / `[usize; 8]` -> `HorizontalI64x4` (supports 64-bit `Op::Cmp`, `Op::Select`, paired `vpackusdw` narrow stores to `[u16; 8]`/`[u8; 8]`).
   - `[u32; 8]` / `[i32; 8]` -> `HorizontalI32x8` (2x-unrolled 8-wide AVX2).
   - `[u8; 8]` -> 4-block `u8x32` `HorizontalI32x8` with `vmovq` tail.
2. **Prefer branchless expressions and constant/Mersenne divisors:**
   - `if cond { a } else { b }` lowers directly to `Op::Select` (`vpcmpeqq`/`vpcmpgtd` + `vpblendvb`).
   - `x % ((1u64 << k) - 1)` lowers to compare-free 6-op Mersenne reduction (`0` `div` instructions).
   - `usize` maps to `ElemTy::U64`; `u128` shifts by `64..127` fold cleanly when narrowed to `u64`.
3. **Respect physical register ceilings:** Keep live values within `<= 14` GPRs and `<= 16` YMMs (AVX2) or `<= 32` ZMMs (AVX-512). If `zero-cc` reports `RegisterSpill`, split the kernel into two staged passes or narrow intermediate widths via `/// @domain`.

## 3. Closed-Loop Optimization Pattern (`zero-check` + `zero-cc`)

1. Run `zero-check --catalyze src --format md` and `zero-check --perf src` to locate hot loops, bounds/overflow blockers, and cache-striding or loop-carried latency (`PERF-04`, `PERF-05`).
2. Refactor flagged hot loops into pure fixed-lane kernels with explicit `/// @domain` bounds.
3. Run `zero-cc --catalyze src --format md` and verify `Blockers = 0`, `Spills = 0`.
4. Link via `build.rs` (`--emit-elf` or `--emit-opt-rust`), verify bit-exact parity across boundary inputs + `1`/`3`/`7`-block tails, and benchmark live against `rustc -O3` on an idle CPU.
