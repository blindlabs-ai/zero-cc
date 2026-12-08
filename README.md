# zero-cc

A zero-dependency, deterministic Rust kernel compiler and direct machine-code backend emitting standalone `ELF64` (`ET_EXEC` and `ET_REL` for `x86_64` AVX2, `x86_64` AVX-512 EVEX, and `AArch64`), standalone `WASM32` (+`SIMD128`), and branchless safe Rust (`--emit-opt-rust`) from unmodified Rust source trees (`18,125` LOC across `22` files in `src/`, `0` external crates, `#![forbid(unsafe_code)]`, `100/100` release tests across `23` test binaries).

![zero-cc vs rustc -O3 on c410-f3r/wtx](assets/wtx_speedup.svg)

![zero-cc vs rustc -O3 on zero-rans](assets/zero_rans_speedup.svg)

## Design Principles

- **Mathematical Soundness:** Every pass preserves exact integer and IEEE-754 semantics through typed Static Single Assignment (SSA) Intermediate Representation (IR), interval plus modular-congruence abstract domains (Extended-GCD Chinese Remainder Theorem), and equality-saturation rewrite rules.
- **Deterministic Execution:** Zero external crate dependencies, zero LLVM or linker invocations, deterministic hash-consed `BTreeMap` E-Graphs, and byte-identical reproducible binaries and Markdown reports across runs.
- **Mechanical Sympathy:** Explicit Sethi-Ullman minimum-live-register scheduling, linear-scan physical register allocation proving `spills == 0` (`max_gprs <= 14`, `max_vecs <= 16` on AVX2; `max_vecs <= 32` on AVX-512), 16-byte-aligned counted loops, `prefetcht0` streaming, and zero-copy byte-slice lexing.

## Compiler Pipeline & Module Architecture

`zero-cc` lexes and parses unmodified `.rs` files or full Cargo dependency DAGs (`--deps`), constructs typed SSA DAGs with explicit buffer aliasing contracts (`ReadOnly`, `MutNoAlias`, `LookupTable`), refines value ranges over the interval-and-congruence lattice, applies semantics-preserving algebraic rewrites (Barrett division, compare-free Mersenne `% (2^k - 1)` reduction, Warren Ch. 9 half-range unsigned division, dead-branch elimination, store-forwarding), and lowers directly to four targets:

1. **Standalone Linux `ELF64` `ET_EXEC` Executables:** Strict `W^X` page-aligned `RX`/`RW` `PT_LOAD` segments and non-executable `PT_GNU_STACK`, validated by `verify_elf64_executable` with zero `rustc`, `cc`, or `ld` invocations.
2. **Relocatable `ELF64` `ET_REL` (`.o`) Object Files:** Zero-relocation native code with typed `extern "C"` Rust FFI shims and verified zero-spill register allocation.
3. **Standalone `WASM32` (+`SIMD128`) Modules:** Zero-import (or `--wasm-import-memory`) WebAssembly 2.0 binaries validated by `verify_wasm_module`, lowering to horizontal `i32x4`, vertical 2-block `i64x2`, or scalar `i64` loops.
4. **Optimized Safe Rust (`--emit-opt-rust`):** Bounds-check-free `&[[T; N]]` batch functions for direct `build.rs` Cargo integration with zero `.o` artifacts.

### Source Modules (`src/`, `18,125` LOC across `22` Files, `0` External Crates)

- `src/rust_fe.rs` (`2,657` LOC): Precedence-table Pratt parser and SSA lowerer for multi-file Rust crates; supports narrow/wide scalar types (`i8..i64`, `u8..u64`, `usize -> ElemTy::U64`, `u128`/`i128` shift folding), bounded helper inlining, constant `for` unrolling, `/// @domain` annotations, compare-free Mersenne `% (2^k - 1)` reduction, Warren Ch. 9 unsigned division, and branchless `if`/`else -> Op::Select` lowering.
- `src/catalyze.rs` (`2,450` LOC): Crate-wide deterministic compilation driver (`--catalyze`), per-crate proof-certificate filtering, and zero-blank-cell Markdown/JSON/text reporting (`--format md`).
- `src/avx512.rs` (`2,199` LOC) & `src/tensor.rs` (`300` LOC): Direct `x86_64` AVX-512 EVEX (`zmm0..zmm31`, opmask `k1`, `{1to16}` broadcast) backend for `f32` DAG kernels and Zen 4 SGEMM with BLIS-style 48 KiB stack-packed `B` tiles and zero spills.
- `src/isa.rs` (`1,963` LOC) & `src/batch8.rs` (`950` LOC): Physical GPR/`YMM` linear-scan register allocator (`spills == 0`) and direct machine-code emitters for System V AMD64 scalar/AVX2 (`HorizontalI64x4` with 64-bit `Op::Cmp`/`Op::Select` and paired `vpackusdw` narrow pack-store, 4-block `u8x32` `HorizontalI32x8` with `vmovq` tail, `Batch4I64x4`, `Batch8`) and AAPCS64 `AArch64`.
- `src/ir.rs` (`741` LOC), `src/egraph.rs` (`824` LOC), `src/codegen.rs` (`390` LOC): Typed SSA IR, `i128` Extended-GCD CRT + interval lattice (`Domain::eval_div`, `eval_shl_var`, `eval_shr_var_u`), deterministic `BTreeMap` E-Graph equality saturation, generalized arity-3 Sethi-Ullman register scheduler, and safe Rust emitter.
- `src/wasm32.rs` (`1,016` LOC) & `src/elf64.rs` (`292` LOC): Standalone binary serializers and structural validators for `WASM32` (+`SIMD128`) and `ELF64` (`ET_EXEC` / `ET_REL`).
- `src/cpu_spec.rs` (`476` LOC), `src/poll_mealy.rs` (`435` LOC), `src/mir_mono.rs` (`330` LOC), `src/bin/zero-cc.rs` (`1,140` LOC): Microarchitectural profiles (AMD Zen 1-5/EPYC, Intel Skylake..Granite Rapids), finite-state `Future::poll` lowering, monomorphization helpers, and CLI driver including zero-dependency Cargo workspace/lockfile DAG compilation (`--deps`).

## Benchmarks

### 1. Live `c410-f3r/wtx-bench` WebSocket Suite: `wtx-zcc` vs Stock `wtx` & 6 Rust Frameworks

Measured natively on **AMD Ryzen 9 3900X** (`rustc nightly-2026-11-23`, `opt-level = 3`, `lto = 'fat'`, `-C target-cpu=x86-64-v3`, `64` concurrent connections per case). `wtx-zcc` is exact `wtx 0.52.0` linking `zero-cc`'s 32-instruction 2x-unrolled AVX2 `zero_cc_wtx_mask_xor8_u32_batch` kernel into `mask_op` via `build.rs`. In 3-trial interleaved A/B medians, `wtx-zcc` beats stock `wtx` on **`7/8` cases** (`5774.03 ms` vs `5878.45 ms` summed median, **`-104.4 ms` / `1.018x`** end-to-end across TCP loopback + Tokio + UTF-8 + masking) and wins **`3/3` trials** on all three heavy stress cases (`-1.4%` unfragmented `8 GiB`, `-1.8%` fragmented `8 GiB`, and **`-11.3%` / `1.13x`** on `262,144`-frame `8 KiB`):

| Test Case (`64` Connections, `ms` lower is better) | **`wtx-zcc`** (3-trial med) | `wtx` (`0.52.0`, A/B med) | `tokio-websockets` | `ohkami` | `tokio-tungstenite` | `fastwebsockets` | `sockudo-ws` | `yawc` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1 msg x 8 KiB x 1 frame` | **0.48** | 0.55 | 0.64 | 0.61 | 1.78 | 1.95 | 0.75 | 0.89 |
| `1 msg x 2 MiB x 1 frame` | **51.95** | 53.20 | 58.48 | 64.58 | 57.86 | 119.77 | 70.47 | 77.05 |
| `1 msg x 8 KiB x 64 frames` | **1.03** | 1.95 | 1.78 | 2.20 | 1.61 | 12.63 | 1.66 | 2.89 |
| `1 msg x 2 MiB x 64 frames` | 35.50 | **33.56** | 37.78 | 48.70 | 37.73 | 55.31 | 88.14 | 57.81 |
| `64 msgs x 8 KiB x 1 frame` | 18.52 | 18.75 | 18.28 | 20.83 | 21.70 | 49.83 | **16.70** | 20.41 |
| `64 msgs x 2 MiB x 1 frame` (`8 GiB`) | **3096.11** | 3141.52 | 3310.41 | 4113.34 | 4030.86 | 3426.58 | 4327.27 | 5670.48 |
| `64 msgs x 8 KiB x 64 frames` | **114.77** | 129.44 | 121.59 | 177.47 | 121.55 | 255.97 | 153.44 | 119.31 |
| `64 msgs x 2 MiB x 64 frames` (`8 GiB`) | **2455.67** | 2499.48 | 2461.48 | 3202.02 | 3397.52 | 4544.27 | 5376.19 | 4156.13 |
| **Sum of 8 Cases (`ms`)** | **5774.03** | 5878.45 | 6010.44 | 7629.75 | 7670.61 | 8466.31 | 10034.62 | 10104.97 |

### 2. Isolated `c410-f3r/wtx` Kernels (`ET_EXEC` AVX2 vs `rustc -O3 -C target-cpu=znver2`)

Measured on **AMD Ryzen 9 3900X** (`16 KiB` L1 working set, `2,048` iterations, 3-trial median, bit-exact parity):

| `wtx` Kernel | `rustc -O3` (`ns/blk`) | `zero-cc` `ET_EXEC` (`ns/blk`) | Bandwidth (`GB/s`) | Lowering Mode | Speedup (`rustc / zcc`) |
| :--- | ---: | ---: | ---: | :--- | ---: |
| `backward_deque_idx` | `9.116` | **`1.558`** | `123.23` | `HorizontalI64x4` (6-op Mersenne `%`) | **`5.85x`** |
| `byte_cmp_ct` | `0.332` | **`0.145`** | `165.68` | `HorizontalI32x8` (`u8x32`) | **`2.29x`** |
| `decoded_header_size` | `2.204` | **`1.474`** | `130.22` | `HorizontalI64x4` | **`1.50x`** |
| `base64_decoded_len_ub` | `2.188` | **`1.510`** | `84.76` | `HorizontalI64x4` (`0` divs) | **`1.45x`** |
| `Xorshift64::next_value` | `3.036` | **`2.115`** | `60.52` | `HorizontalI64x4` | **`1.44x`** |
| `day_of_year_bits` | `1.221` | `1.297` | `61.68` | `HorizontalI64x4` (`vpackusdw`) | `0.94x` |

Full Cargo dependency-graph audit (`zero-cc --deps --format md /tmp/wtx_repo/wtx`): `201` crates resolved from `Cargo.lock` with pure-Rust RFC 6234 SHA-256 verification, `76` audited, `26,036` kernels compiled, `0` register spills, `Count_Permille = 993`, in `2.02 s`.

### 3. Real `zero-rans` Kernels: Direct `ELF64` AVX2 & `WASM32` (+`SIMD128`, Node v22)

Measured on **AMD Ryzen 9 3900X** (`rustc 1.91.0 -C opt-level=3`, `512` blocks x `256` iters, median of `9`; full crate `84/84` kernels compiled with `0` spills in `174.47 ms` ELF64 / `128.39 ms` WASM32):

| Kernel (`zero-rans`) | IR Ops (`orig -> opt`) | `idiv` / Spills | `rustc -O3` (`ns/call`) | `zero-cc` `ELF64` (`ns/call`) | Speedup | WASM32 Mode & Size | Node v22 (`ns/call`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `idct8_1d_combine` | `181 -> 17` | `0` / `0` | `9.41` | **`3.87`** | **`2.43x`** | `VerticalI64x2`, `736 B` | `4.74` |
| `dct8_1d_odd` | `101 -> 53` | `0` / `0` | `6.51` | **`3.04`** | **`2.14x`** | `VerticalI64x2`, `1,182 B` | `6.34` |
| `idct8_1d_odd` | `93 -> 71` | `0` / `0` | `7.80` | **`3.95`** | **`1.98x`** | `VerticalI64x2`, `1,460 B` | `9.77` |
| `idct8_1d_even` | `49 -> 37` | `0` / `0` | `3.30` | **`2.05`** | **`1.61x`** | `VerticalI64x2`, `904 B` | `5.78` |
| `dct8_1d_even` | `77 -> 31` | `0` / `0` | `5.35` | **`3.54`** | **`1.51x`** | `VerticalI64x2`, `832 B` | `4.63` |
| `rans_refill_branchless` | `185 -> 67` | `0` / `0` | `3.45` | **`2.76`** | **`1.25x`** | `HorizontalI32x4`, `687 B` | `4.75` |

### 4. `socket_kernels.rs` (`8`-Lane `ELF64` & `WASM32`) and `i64x8` AVX2 Kernels

| Kernel (`socket_kernels.rs`) | IR Ops (`orig -> opt`) | `ET_EXEC` (`insns` / `ymm`) | `rustc -O3` / `zero-cc` (`ns/call`) | Speedup | WASM32 Mode & Size | Node v22 (`ns/call`) |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| `zcc_grad_socket8` | `657 -> 400` | `281` / `214` | `7.39` / **`3.92`** | **`1.89x`** | `HorizontalI32x4`, `2,238 B` | `31.69` |
| `zcc_sub_mod256_8` | `49 -> 34` | `66` / `22` | `0.89` / **`0.75`** | **`1.19x`** | `HorizontalI32x4`, `368 B` | `3.99` |
| `zcc_add_mod256_8` | `49 -> 34` | `66` / `22` | `0.89` / **`0.75`** | **`1.18x`** | `HorizontalI32x4`, `368 B` | `4.36` |
| `zcc_paeth_pred8` | `369 -> 251` | `2,617` / `1,060` | `7.97` / `16.70` | `0.48x` | `VerticalI64x2`, `4,706 B` | `29.11` |
| `zcc_zigzag_u8_8` | `81 -> 42` | `582` / `195` | `0.99` / `4.35` | `0.23x` | `VerticalI64x2`, `1,134 B` | `8.82` |

| Kernel (`i64x8`, `32,768` lanes) | `rustc -O3` (SSE2) | `rustc -O3 -C target-cpu=native` (AVX2) | `objdump -d` (`zero-cc` AVX2) |
| :--- | :---: | :---: | :--- |
| `modular_hash_lut` | `101,687 -> 41,915 ns` (**`2.43x`**) | `93,737 -> 23,984 ns` (**`3.91x`**) | `81` insns, `56` AVX2 vec, `0` spills, `0` `idiv`, `0` calls |
| `butterfly_8lane` | `17,836 -> 18,412 ns` (`0.97x`) | `17,269 -> 7,058 ns` (**`2.45x`**) | `34` insns, `11` AVX2 vec, `0` spills, `0` `idiv`, `0` calls |
| `affine_filter_8lane` | `58,943 -> 32,936 ns` (**`1.79x`**) | `58,860 -> 18,050 ns` (**`3.26x`**) | `305` insns, `266` AVX2 vec, `0` spills, `0` `idiv`, `0` calls |

### 5. Direct `ELF64` AVX-512 `f32` SGEMM (AMD Ryzen 7 PRO 8840U, Zen 4)

Compiled directly from unmodified Rust contraction source in `0.56-0.75 ms` (`0` LLVM, `0` GCC, `0` relocations, `0` spills, `rel <= 1.5e-6` vs OpenBLAS):

| Shape (`MxKxN`) | OpenBLAS (`us`) | `rustc -O3` (`us`) | GCC AVX-512 C (`us`) | `zero-cc` `ELF64` (`us`) | vs OpenBLAS | vs GCC C | vs `rustc -O3` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `6144x64x64` | `651.8` | `12939.9` | `482.0` | `498.6` | **`1.31x`** | `0.97x` | **`25.95x`** |
| `6144x64x192` | `1633.7` | -- | `1449.6` | **`1391.5`** | **`1.17x`** | **`1.04x`** | -- |
| `6144x64x256` | `2076.5` | -- | `1968.5` | **`1924.5`** | **`1.08x`** | **`1.02x`** | -- |
| `6144x64x65` | `654.2` | `12112.4` | `514.1` | **`502.2`** | **`1.30x`** | **`1.02x`** | **`24.12x`** |
| `65x6144x64` | `714.7` | `29923.6` | `575.8` | **`516.5`** | **`1.38x`** | **`1.11x`** | **`57.94x`** |
| `64x6144x64` | `516.5` | `22239.7` | `374.0` | **`368.0`** | **`1.40x`** | **`1.02x`** | **`60.43x`** |
| `256x32x256` | `47.9` | `675.2` | `36.4` | **`35.6`** | **`1.34x`** | **`1.02x`** | **`18.96x`** |
| `512x512x512` | `2020.7` | -- | `2044.5` | **`1974.4`** | **`1.02x`** | **`1.04x`** | -- |
| `1024x1024x1024` | `17227.1` | -- | `19652.7` | **`16582.4`** | **`1.04x`** | **`1.19x`** | -- |
| **Geomean (15 shapes)** | -- | -- | -- | -- | **`1.14x`** | **`1.03x`** | **`32.68x`** |

## Verification & CLI Reference

- **Test & Fuzz Gate (`100/100` PASS across `23` test binaries):** `10,007` hostile parser inputs, `100,032` `PROT_NONE` guard-page + System V ABI canary + ASan/UBSan vectors, `9,522,707` brute-force domain/division checks (`0` violations), `2,000` randomized DAG parity tests, and `ripwire` `0` clones / `0` lint findings.

```bash
# Build release CLI (never export RUSTFLAGS)
env -u RUSTFLAGS cargo build --release --offline

# Compile a single kernel directly to ET_REL (.o) and standalone Linux ET_EXEC
./target/release/zero-cc path/to/file.rs \
  --kernel my_kernel --emit-elf /tmp/my_kernel.o --emit-exec /tmp/my_kernel --bench

# Crate-wide deterministic compilation report or full Cargo.lock DAG audit in Markdown
./target/release/zero-cc --catalyze src --format md
./target/release/zero-cc --deps --format md path/to/crate

# Emit standalone 0-import WASM32 (+SIMD128) modules
./target/release/zero-cc path/to/src --emit-wasm /tmp/wasm_out

# Run full release verification suite
env -u RUSTFLAGS cargo test --release --offline
env -u RUSTFLAGS cargo clippy --all-targets --offline -- -D warnings
ripwire --clones src && ripwire --lint --lint-ignore=naming src
```

## License

Licensed under the PolyForm Noncommercial License 1.0.0 ([LICENSE](LICENSE) and [NOTICE](NOTICE)). Commercial use requires a separate license from Blind Labs (https://blindlabs.ai).
Copyright 2026 Blind Labs (https://blindlabs.ai).

---

## Live Blind Labs Ecosystem

- **Blind Labs Platform:** [https://blindlabs.ai/](https://blindlabs.ai/) | [Drop-In Engine](https://blindlabs.ai/dropin/) | [Managed Hosting](https://blindlabs.ai/host/) | [Engineering Blog](https://blindlabs.ai/blog/)
- **BlindVPN (Powered by Zero-Dependency Rust):** [https://blindvpn.lol/](https://blindvpn.lol/) | [Guides & Benchmarks](https://blindvpn.lol/guides/) | [Linux VPN](https://blindvpn.lol/guides/linux-vpn/) | [Post-Quantum VPN](https://blindvpn.lol/guides/post-quantum-vpn/) | [WASM Lab](https://blindvpn.lol/lab)
