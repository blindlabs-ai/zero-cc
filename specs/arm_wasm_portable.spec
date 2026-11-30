# ARM Neoverse / Apple Silicon NEON & Wasm32 SIMD128 Portable Spec (7-bit ASCII)
# Format: [profile_name] followed by key=value pairs.
# All cache sizes are per-core (L1D, L2) or per-cluster (L3).

[arm_neoverse_v2]
vendor=ARM
family=8
models=1..255
l1d_kib=64
l1d_ways=4
l2_kib=1024
l3_ccx_mib=32
l3_3dv_mib=0
ccx_cores=8
line_bytes=64
simd=neon128
vec_regs=32
vec_bits=128
native_pipe_bits=128
pause_cycles=32

[apple_m_neon]
vendor=Apple
family=8
models=1..255
l1d_kib=128
l1d_ways=8
l2_kib=4096
l3_ccx_mib=24
l3_3dv_mib=0
ccx_cores=8
line_bytes=64
simd=neon128
vec_regs=32
vec_bits=128
native_pipe_bits=128
pause_cycles=32

[wasm32_simd128]
vendor=W3C
family=1
models=1
l1d_kib=32
l1d_ways=8
l2_kib=512
l3_ccx_mib=16
l3_3dv_mib=0
ccx_cores=4
line_bytes=64
simd=wasm_simd128
vec_regs=16
vec_bits=128
native_pipe_bits=128
pause_cycles=64
