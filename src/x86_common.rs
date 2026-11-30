//! Shared x86_64 register encodings, System V ABI tables, horizontal sentinel constants,
//! and `const fn` instruction bit-packers used by `crate::isa` and `crate::avx512`.

/// General-purpose x86_64 register encodings (`0..=15`).
pub const RAX: u8 = 0;
pub const RCX: u8 = 1;
pub const RDX: u8 = 2;
pub const RBX: u8 = 3;
pub const RSP: u8 = 4;
pub const RBP: u8 = 5;
pub const RSI: u8 = 6;
pub const RDI: u8 = 7;
pub const R8: u8 = 8;
pub const R9: u8 = 9;
pub const R10: u8 = 10;
pub const R11: u8 = 11;
pub const R12: u8 = 12;
pub const R13: u8 = 13;
pub const R14: u8 = 14;
pub const R15: u8 = 15;

/// System V AMD64 ABI integer argument registers in positional order.
pub const X86_ARGS: [u8; 6] = [RDI, RSI, RDX, RCX, R8, R9];

/// System V AMD64 ABI callee-saved general-purpose registers.
pub const X86_CALLEE_SAVED: [u8; 6] = [RBX, RBP, R12, R13, R14, R15];

/// Horizontal `tzcnt` sentinel bits used by 16-lane and 32-lane prefix-equality matchers.
pub const SENT16: i64 = 1i64 << 16;
pub const SENT32: i64 = 1i64 << 32;
pub const XOR32_SENT: i64 = SENT32 | 0xFFFF_FFFF;

/// Builds a generic x86_64 REX prefix byte (`0x40 | W | R | X | B`).
/// @domain reg: 0..=15, idx: 0..=15, base: 0..=15
pub const fn x86_rex_byte(w: bool, reg: u8, idx: u8, base: u8) -> u8 {
    let w_bit = if w { 0x08 } else { 0x00 };
    let r_bit = ((reg >> 3) & 1) << 2;
    let x_bit = ((idx >> 3) & 1) << 1;
    let b_bit = (base >> 3) & 1;
    0x40 | w_bit | r_bit | x_bit | b_bit
}

/// Builds a 64-bit operand-size REX.W prefix byte (`0x48 | R | B`).
/// @domain reg: 0..=15, rm: 0..=15
pub const fn x86_rex_w(reg: u8, rm: u8) -> u8 {
    0x48 | (((reg >> 3) & 1) << 2) | ((rm >> 3) & 1)
}

/// Builds a 64-bit operand-size REX.W prefix byte for SIB addressing (`0x48 | R | X | B`).
/// @domain reg: 0..=15, idx: 0..=15, base: 0..=15
pub const fn x86_rex_sib(reg: u8, idx: u8, base: u8) -> u8 {
    x86_rex_byte(true, reg, idx, base)
}

/// Builds an x86_64 ModR/M byte (`(md << 6) | (reg << 3) | rm`).
/// @domain md: 0..=3, reg: 0..=15, rm: 0..=15
pub const fn x86_modrm(md: u8, reg: u8, rm: u8) -> u8 {
    ((md & 3) << 6) | ((reg & 7) << 3) | (rm & 7)
}

/// Builds an x86_64 SIB byte (`(scale << 6) | (idx << 3) | base`).
/// @domain scale: 0..=3, idx: 0..=15, base: 0..=15
pub const fn x86_sib(scale: u8, idx: u8, base: u8) -> u8 {
    ((scale & 3) << 6) | ((idx & 7) << 3) | (base & 7)
}

/// Packs the two payload bytes of a 3-byte VEX prefix (`0xC4, b1, b2`) as a little-endian `u16`.
/// @domain r: 0..=1, b: 0..=1, map: 1..=3, w: 0..=1, vvvv: 0..=15, l: 0..=1, pp: 0..=3
pub const fn x86_vex3_word(r: u8, b: u8, map: u8, w: u8, vvvv: u8, l: u8, pp: u8) -> u16 {
    let b1 = ((!r & 1) << 7) | 0x40 | ((!b & 1) << 5) | (map & 0x1F);
    let b2 = ((w & 1) << 7) | ((!vvvv & 15) << 3) | ((l & 1) << 2) | (pp & 3);
    ((b2 as u16) << 8) | (b1 as u16)
}

/// Computes a signed 32-bit PC-relative displacement from `from_next_ip` to `target`.
/// @domain from_next_ip: 0..=1073741824, target: 0..=1073741824
pub const fn x86_rel32_disp(from_next_ip: usize, target: usize) -> i32 {
    ((target as i64).wrapping_sub(from_next_ip as i64)) as i32
}

/// Computes NOP padding length (`0..align`) for a power-of-two alignment in `1..=64`.
/// @domain len: 0..=1073741824, align: 1..=64
pub const fn x86_align_pad_len(len: usize, align: usize) -> usize {
    let mask = align.wrapping_sub(1);
    align.wrapping_sub(len & mask) & mask
}

/// Patches a 4-byte `rel32` placeholder starting at `placeholder + op_len` to target `code.len()`.
/// @domain placeholder: 0..=1073741820, op_len: 0..=15
pub fn x86_patch_rel32(code: &mut [u8], placeholder: usize, op_len: usize) {
    let disp_off = placeholder.saturating_add(op_len);
    let next_ip = disp_off.saturating_add(4);
    let rel = x86_rel32_disp(next_ip, code.len());
    if let Some(slot) = code.get_mut(disp_off..next_ip) {
        slot.copy_from_slice(&rel.to_le_bytes());
    }
}

/// Back-patches RIP-relative `(disp_offset, entry_index)` slots in `code` against `base`.
pub fn x86_patch_rip_pool_slice(
    code: &mut [u8],
    base: usize,
    entry_bytes: usize,
    patches: &[(usize, usize)],
) {
    for &(disp_off, idx) in patches {
        let target = base.saturating_add(idx.saturating_mul(entry_bytes));
        let next_ip = disp_off.saturating_add(4);
        let rel = x86_rel32_disp(next_ip, target);
        if let Some([s0, s1, s2, s3]) = code.get_mut(disp_off..next_ip) {
            let [b0, b1, b2, b3] = rel.to_le_bytes();
            *s0 = b0;
            *s1 = b1;
            *s2 = b2;
            *s3 = b3;
        }
    }
}

/// Aligns `code` to `entry_bytes` with NOP padding, appends constant pool bytes via `write_pool`,
/// and back-patches each RIP-relative `(disp_offset, entry_index)` reference.
pub fn x86_finalize_rip_pool(
    code: &mut Vec<u8>,
    entry_bytes: usize,
    patches: &[(usize, usize)],
    write_pool: impl FnOnce(&mut Vec<u8>),
) {
    let pad = if entry_bytes.is_power_of_two() && entry_bytes <= 64 {
        x86_align_pad_len(code.len(), entry_bytes)
    } else if entry_bytes > 1 {
        let rem = code.len() % entry_bytes.max(1);
        if rem == 0 { 0 } else { entry_bytes - rem }
    } else {
        0
    };
    code.resize(code.len().saturating_add(pad), 0x90);
    let base = code.len();
    write_pool(code);
    x86_patch_rip_pool_slice(code.as_mut_slice(), base, entry_bytes, patches);
}
