"""Pure raw ARM64 + NEON 128-bit FP64 SIMD Structural Gravity PPML-HDFE kernel emitter.

Emits a standalone, ad-hoc SHA-256 signed macOS ARM64 Mach-O executable directly from
Python stdlib: zero clang, zero as, zero ld, zero codesign, zero libc/libm calls.
All OS interaction uses direct XNU kernel traps (`svc #0x80`).

Implements the Correia, Guimaraes & Zylkin (2020) `ppmlhdfe` estimator on `PPMLHF01`
binaries supporting both 2-way (`G3 == 0`) and 3-way (`G3 > 0`, e.g., exporter-time +
importer-time + bilateral pair) high-dimensional fixed effects:
  1. Direct XNU open + read(64) + mmap(PROT_READ) + mmap(MAP_ANON) workspace
  2. Exact iterative `sep(fe)` all-zero FE cell pruning + cascading singleton dropping
  3. IRLS Poisson PML with inline zero-`libm` FP64 `exp`, `ln`, and Lanczos `lgamma`
  4. Weighted symmetric Conjugate Gradient (CG) HDFE projection (`T = P1 P2 [P3 P2] P1`)
     with NEON 128-bit FP64 fused vector updates, warm-started Z, and loose-to-tight tol
  5. Weighted NEON Gram matrix (X'WX, X'Wz) + partial-pivot Gauss-Jordan inversion
  6. Exact `ppmlhdfe` `vce_asymptotic` HC1 (`vce(robust)`) and CRV1 (`vce(cluster cl)`)
  7. 17-significant-digit scientific FP64 (`%.16e`) stdout + hardware `CNTVCT_EL0` timing
"""

from __future__ import annotations

import math
import pathlib
import struct

from silicon.arm64 import FP, LR, SP, XZR, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    MAP_PRIVATE,
    PROT_READ,
    SYS_CLOSE,
    SYS_EXIT,
    SYS_FSTAT64,
    SYS_MMAP,
    SYS_MUNMAP,
    SYS_OPEN,
    SYS_READ,
    SYS_WRITE,
    emit_exit,
    emit_mmap_anon,
    emit_print_u64_subroutine,
)

# Magic header "PPMLHF01" as little-endian uint64
MAGIC_U64 = struct.unpack("<Q", b"PPMLHF01")[0]
MAX_DIM = 1 << 28  # Overflow guard: N, G1, G2, G3, G_cl <= 268,435,456
STAT64_SIZE_OFFSET = 96  # offsetof(struct stat, st_size) on macOS arm64

# State control block placed at offset 0 of the mmap(MAP_ANON) workspace (held in X28).
# Using mmap for STATE avoids emitting any `mov x*, sp` instruction.
STATE_SIZE = 512
STATE = 28

# Header & file metadata
S_FILE_PTR = 0
S_FILE_SIZE = 8
S_N = 16
S_K = 24
S_G1 = 32
S_G2 = 40
S_G3 = 48
S_GCL = 56

# Input pointers inside read-only mmap
S_IN_Y = 64
S_IN_X = 72
S_IN_FE1 = 80
S_IN_FE2 = 88
S_IN_FE3 = 96
S_IN_CL = 104

S_WS_PTR = 112
S_WS_SIZE = 120

# Contiguous workspace pointers (bump-allocated after STATE_SIZE and relocated by +S_WS_PTR)
S_ACTIVE = 128
S_CNT1 = 136
S_CNT2 = 144
S_CNT3 = 152
S_SUMY1 = 160
S_SUMY2 = 168
S_SUMY3 = 176
S_CNTCL = 184
S_Y_EFF = 192
S_X_EFF = 200
S_Z = 208
S_FE1_EFF = 216
S_FE2_EFF = 224
S_FE3_EFF = 232
S_CL_EFF = 240
S_MU = 248
S_ETA = 256
S_Z_WORK = 264
S_Z_LAST = 272
S_CG_R = 280
S_CG_P = 288
S_CG_Q = 296
S_GSUM = 304
S_INVW1 = 312
S_INVW2 = 320
S_INVW3 = 328
S_U = 336
S_XTX = 344
S_XTX_INV = 352
S_AUG = 360
S_MEAT_HC1 = 368
S_MEAT_CL = 376
S_TMP_MAT = 384
S_XTY = 392
S_BETA = 400
S_SE_HC1 = 408
S_SE_CRV1 = 416
S_EX_TMP = 424
WS_SLOT_FIRST = S_ACTIVE
WS_SLOT_LAST = S_EX_TMP

# Runtime scalars
S_N_EFF = 432
S_N_STRIDE = 440
S_N_DROPPED = 448
S_N_DROP_SEP = 456
S_N_DROP_SING = 464
S_GCL_ACT = 472
S_IRLS_ITERS = 480
S_MAP_SWEEPS = 488
S_T_START = 496

# Extra float scalars (extend STATE to 640 bytes)
STATE_SIZE = 640
S_SUM_Y = 504
S_SUM_Y_LOG_Y = 512
S_SUM_LGAMMA = 520
S_DEV_OLD = 528
S_DEVIANCE = 536
S_INNER_TOL = 544
S_LOG_LIK = 552
S_COMPUTE_MS = 560
S_POLISHED = 568
S_CONVERGED = 576
S_CG_FAILED = 584
S_ETA_CLAMPED = 592

# Paul Godfrey's Lanczos coefficients (g=7, n=9) for double-precision lgamma(z), z >= 1
LANCZOS_COEFFS = [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
]


def _ld_s(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.ldr(reg, STATE, off)


def _st_s(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.str(reg, STATE, off)


def _ld_sd(asm: Arm64Asm, dreg: int, off: int) -> None:
    asm.ldr_d(dreg, STATE, off)


def _st_sd(asm: Arm64Asm, dreg: int, off: int) -> None:
    asm.str_d(dreg, STATE, off)


def _emit_reserve_stack(asm: Arm64Asm, size_reg: int, slot_off: int) -> None:
    """Record bump offset X21 into temporary stack frame [SP + slot_off], advance X21 aligned 16."""
    asm.str(21, SP, slot_off)
    asm.add(21, 21, size_reg)
    asm.add_imm(21, 21, 15)
    asm.movn(9, 15)
    asm.and_reg(21, 21, 9)


def _emit_stage0_open_and_alloc(asm: Arm64Asm) -> None:
    """Parse argv[1], open+fstat64+read(64)+mmap PPMLHF01, validate bounds/finiteness, alloc STATE."""
    # Entry: X0 = argc, X1 = argv
    asm.cmp_imm(0, 2)
    asm.b_cond("ge", "_argc_ok")
    emit_exit(asm, 1)

    asm.label("_argc_ok")
    asm.ldr(19, 1, 8)  # x19 = argv[1]

    # SYS_open(argv[1], O_RDONLY=0, 0)
    asm.mov(0, 19)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    asm.b_cond("cc", "_open_ok")
    emit_exit(asm, 2)

    asm.label("_open_ok")
    asm.mov(20, 0)  # x20 = fd

    # Reserve STATE_SIZE + 160 bytes on stack (640..783 holds macOS arm64 struct stat)
    asm.sub_imm(SP, SP, STATE_SIZE + 160)

    # SYS_fstat64(fd, SP + STATE_SIZE) to verify exact on-disk file length
    asm.mov(0, 20)
    asm.add_imm(1, SP, STATE_SIZE)
    asm.movz(16, SYS_FSTAT64)
    asm.svc(0x80)
    asm.b_cond("cc", "_fstat_ok")
    emit_exit(asm, 3)

    asm.label("_fstat_ok")
    asm.ldr(27, SP, STATE_SIZE + STAT64_SIZE_OFFSET)  # x27 = actual st_size
    asm.cmp_imm(27, 64)
    asm.b_cond("ge", "_stsz_ok")
    emit_exit(asm, 3)

    asm.label("_stsz_ok")
    # Read 64-byte header onto stack at SP + 16 (avoids `mov x*, sp`)
    asm.mov(0, 20)
    asm.add_imm(1, SP, 16)
    asm.movz(2, 64)
    asm.movz(16, SYS_READ)
    asm.svc(0x80)
    asm.b_cond("cc", "_read_ok")
    emit_exit(asm, 3)

    asm.label("_read_ok")
    asm.cmp_imm(0, 64)
    asm.b_cond("eq", "_hdr_len_ok")
    emit_exit(asm, 3)

    asm.label("_hdr_len_ok")
    asm.ldr(0, SP, 16)
    asm.mov_imm64(1, MAGIC_U64)
    asm.cmp(0, 1)
    asm.b_cond("eq", "_magic_ok")
    asm.b("_stage0_exit4")

    asm.label("_magic_ok")
    # Unpack header: N, K, G1, G2, G3, G_cl
    asm.ldr(19, SP, 24)  # x19 = N
    asm.ldr(22, SP, 32)  # x22 = K
    asm.ldr(23, SP, 40)  # x23 = G1
    asm.ldr(24, SP, 48)  # x24 = G2
    asm.ldr(25, SP, 56)  # x25 = G3 (0 for 2-way, >0 for 3-way)
    asm.ldr(26, SP, 64)  # x26 = G_cl

    # Validate 1 <= K <= 16, N > 0, G1 > 0, G2 > 0, G_cl > 0, and overflow caps <= MAX_DIM
    asm.cbz(19, "_stage0_exit4")
    asm.cbz(22, "_stage0_exit4")
    asm.cmp_imm(22, 16)
    asm.b_cond("hi", "_stage0_exit4")
    asm.cbz(23, "_stage0_exit4")
    asm.cbz(24, "_stage0_exit4")
    asm.cbz(26, "_stage0_exit4")
    asm.mov_imm64(9, MAX_DIM)
    for reg in (19, 23, 24, 25, 26):
        asm.cmp(reg, 9)
        asm.b_cond("hi", "_stage0_exit4")

    # Compute overflow-safe expected file_size = 64 + (K + 1) * N * 8 + (3 + (G3 > 0)) * N * 4
    asm.add_imm(1, 22, 1)
    asm.mul(1, 1, 19)
    asm.lsl_imm(1, 1, 3)  # (K+1)*N*8
    asm.movz(2, 3)
    asm.cbz(25, "_fsz_2way")
    asm.movz(2, 4)
    asm.label("_fsz_2way")
    asm.mul(2, 2, 19)
    asm.lsl_imm(2, 2, 2)  # (3 or 4)*N*4
    asm.add(1, 1, 2)
    asm.add_imm(1, 1, 64)

    # Verify actual on-disk st_size (x27) >= expected_size (x1)
    asm.cmp(27, 1)
    asm.b_cond("hs", "_file_len_ok")
    emit_exit(asm, 3)

    asm.label("_file_len_ok")
    asm.mov(27, 1)  # x27 = expected file_size to map

    # SYS_mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0)
    asm.movz(0, 0)
    asm.mov(1, 27)
    asm.movz(2, PROT_READ)
    asm.movz(3, MAP_PRIVATE)
    asm.mov(4, 20)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    asm.b_cond("cc", "_mmap_in_ok")
    emit_exit(asm, 3)

    asm.label("_mmap_in_ok")
    asm.str(0, SP, S_FILE_PTR)
    asm.str(27, SP, S_FILE_SIZE)

    # SYS_close(fd)
    asm.mov(0, 20)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    # Compute bump-allocated workspace layout starting at offset STATE_SIZE (640)
    asm.movz(21, STATE_SIZE)

    _emit_reserve_stack(asm, 19, S_ACTIVE)  # N bytes

    asm.lsl_imm(10, 23, 2)  # G1 * 4
    _emit_reserve_stack(asm, 10, S_CNT1)
    asm.lsl_imm(10, 23, 3)  # G1 * 8
    _emit_reserve_stack(asm, 10, S_SUMY1)
    _emit_reserve_stack(asm, 10, S_INVW1)

    asm.lsl_imm(10, 24, 2)  # G2 * 4
    _emit_reserve_stack(asm, 10, S_CNT2)
    asm.lsl_imm(10, 24, 3)  # G2 * 8
    _emit_reserve_stack(asm, 10, S_SUMY2)
    _emit_reserve_stack(asm, 10, S_INVW2)

    # G3 arrays (reserve at least 16 bytes even if G3 == 0)
    asm.lsl_imm(10, 25, 2)
    _emit_reserve_stack(asm, 10, S_CNT3)
    asm.lsl_imm(10, 25, 3)
    _emit_reserve_stack(asm, 10, S_SUMY3)
    _emit_reserve_stack(asm, 10, S_INVW3)

    asm.lsl_imm(10, 26, 2)  # G_cl * 4
    _emit_reserve_stack(asm, 10, S_CNTCL)

    # Vectors of length N_pad = N + 2 doubles
    asm.add_imm(11, 19, 2)
    asm.lsl_imm(10, 11, 3)  # (N + 2) * 8
    for slot in (S_Y_EFF, S_MU, S_ETA, S_Z_WORK, S_Z_LAST, S_CG_R, S_CG_P, S_CG_Q):
        _emit_reserve_stack(asm, 10, slot)

    # X_eff: K * (N + 2) * 8
    asm.mul(10, 22, 11)
    asm.lsl_imm(10, 10, 3)
    _emit_reserve_stack(asm, 10, S_X_EFF)

    # Z: (K + 1) * (N + 2) * 8
    asm.add_imm(10, 22, 1)
    asm.mul(10, 10, 11)
    asm.lsl_imm(10, 10, 3)
    _emit_reserve_stack(asm, 10, S_Z)

    # Compacted FE & cluster uint32 arrays (N * 4)
    asm.lsl_imm(10, 19, 2)
    for slot in (S_FE1_EFF, S_FE2_EFF, S_FE3_EFF, S_CL_EFF):
        _emit_reserve_stack(asm, 10, slot)

    # gsum: max(G1, G2, G3) * 8
    asm.mov(10, 23)
    asm.cmp(10, 24)
    asm.b_cond("hs", "_gmax12")
    asm.mov(10, 24)
    asm.label("_gmax12")
    asm.cmp(10, 25)
    asm.b_cond("hs", "_gmax123")
    asm.mov(10, 25)
    asm.label("_gmax123")
    asm.lsl_imm(10, 10, 3)
    _emit_reserve_stack(asm, 10, S_GSUM)

    # U: G_cl * K * 8
    asm.mul(10, 26, 22)
    asm.lsl_imm(10, 10, 3)
    _emit_reserve_stack(asm, 10, S_U)

    # K*K*8 matrices
    asm.mul(10, 22, 22)
    asm.lsl_imm(10, 10, 3)
    for slot in (S_XTX, S_XTX_INV, S_MEAT_HC1, S_MEAT_CL, S_TMP_MAT):
        _emit_reserve_stack(asm, 10, slot)

    # AUG: 2 * K * K * 8
    asm.lsl_imm(10, 10, 1)
    _emit_reserve_stack(asm, 10, S_AUG)

    # K*8 vectors
    asm.lsl_imm(10, 22, 3)
    for slot in (S_XTY, S_BETA, S_SE_HC1, S_SE_CRV1, S_EX_TMP):
        _emit_reserve_stack(asm, 10, slot)

    # Round total workspace size up to 16 KiB page boundary
    asm.mov_imm64(10, 0x3FFF)
    asm.add(21, 21, 10)
    asm.movn(10, 0x3FFF)
    asm.and_reg(21, 21, 10)

    emit_mmap_anon(asm, 21, STATE)
    asm.b_cond("cc", "_ws_ok")
    emit_exit(asm, 5)

    asm.label("_ws_ok")
    # Copy temporary stack layout slots into STATE[0..STATE_SIZE-1], then pop stack
    asm.ldr(0, SP, S_FILE_PTR)
    asm.ldr(1, SP, S_FILE_SIZE)
    _st_s(asm, 0, S_FILE_PTR)
    _st_s(asm, 1, S_FILE_SIZE)
    _st_s(asm, 19, S_N)
    _st_s(asm, 22, S_K)
    _st_s(asm, 23, S_G1)
    _st_s(asm, 24, S_G2)
    _st_s(asm, 25, S_G3)
    _st_s(asm, 26, S_GCL)
    _st_s(asm, STATE, S_WS_PTR)
    _st_s(asm, 21, S_WS_SIZE)

    # Relocate workspace pointer slots from SP into STATE (+ STATE base)
    asm.mov_imm64(9, WS_SLOT_FIRST)
    asm.mov_imm64(10, WS_SLOT_LAST)
    asm.label("_reloc_loop")
    asm.add_imm(11, SP, 16)
    asm.sub_imm(11, 11, 16)
    asm.add(11, 11, 9)
    asm.ldr(12, 11, 0)
    asm.add(12, 12, STATE)
    asm.add(13, STATE, 9)
    asm.str(12, 13, 0)
    asm.add_imm(9, 9, 8)
    asm.cmp(9, 10)
    asm.b_cond("ls", "_reloc_loop")

    asm.add_imm(SP, SP, STATE_SIZE + 160)

    # Compute input section pointers inside mapped file (x0 = file_ptr)
    _ld_s(asm, 0, S_FILE_PTR)
    asm.add_imm(0, 0, 64)
    _st_s(asm, 0, S_IN_Y)
    asm.add(0, 0, 19, shift_lsl=3)  # + N*8
    _st_s(asm, 0, S_IN_X)
    asm.mul(1, 22, 19)  # K*N
    asm.add(0, 0, 1, shift_lsl=3)  # + K*N*8
    _st_s(asm, 0, S_IN_FE1)
    asm.add(0, 0, 19, shift_lsl=2)  # + N*4
    _st_s(asm, 0, S_IN_FE2)
    asm.add(0, 0, 19, shift_lsl=2)  # + N*4
    asm.cbz(25, "_in_ptr_2way")
    _st_s(asm, 0, S_IN_FE3)
    asm.add(0, 0, 19, shift_lsl=2)  # + N*4
    asm.b("_in_ptr_cl")
    asm.label("_in_ptr_2way")
    asm.movz(1, 0)
    _st_s(asm, 1, S_IN_FE3)
    asm.label("_in_ptr_cl")
    _st_s(asm, 0, S_IN_CL)

    # Validate y[i] finite & >= 0, FE indices < G_fe, CL index < G_cl, and X finite
    _ld_s(asm, 0, S_IN_Y)
    _ld_s(asm, 1, S_IN_FE1)
    _ld_s(asm, 2, S_IN_FE2)
    _ld_s(asm, 3, S_IN_FE3)
    _ld_s(asm, 4, S_IN_CL)
    asm.movz(5, 0)
    asm.label("_s0_val_row")
    asm.cmp(5, 19)
    asm.b_cond("hs", "_s0_val_x_init")
    asm.ldr_reg_lsl3(9, 0, 5)
    asm.ubfx(10, 9, 52, 11)
    asm.cmp_imm(10, 0x7FF)
    asm.b_cond("eq", "_stage0_exit4")
    asm.fmov_d_x(0, 9)
    asm.fcmp_d_zero(0)
    asm.b_cond("lt", "_stage0_exit4")

    asm.ldr_w_reg_lsl2(9, 1, 5)
    asm.cmp(9, 23)
    asm.b_cond("hs", "_stage0_exit4")
    asm.ldr_w_reg_lsl2(9, 2, 5)
    asm.cmp(9, 24)
    asm.b_cond("hs", "_stage0_exit4")
    asm.cbz(25, "_s0_val_cl")
    asm.ldr_w_reg_lsl2(9, 3, 5)
    asm.cmp(9, 25)
    asm.b_cond("hs", "_stage0_exit4")
    asm.label("_s0_val_cl")
    asm.ldr_w_reg_lsl2(9, 4, 5)
    asm.cmp(9, 26)
    asm.b_cond("hs", "_stage0_exit4")
    asm.add_imm(5, 5, 1)
    asm.b("_s0_val_row")

    asm.label("_s0_val_x_init")
    _ld_s(asm, 0, S_IN_X)
    asm.mul(1, 22, 19)  # K * N
    asm.movz(5, 0)
    asm.label("_s0_val_x")
    asm.cmp(5, 1)
    asm.b_cond("hs", "_s0_val_done")
    asm.ldr_reg_lsl3(9, 0, 5)
    asm.ubfx(10, 9, 52, 11)
    asm.cmp_imm(10, 0x7FF)
    asm.b_cond("eq", "_stage0_exit4")
    asm.add_imm(5, 5, 1)
    asm.b("_s0_val_x")

    asm.label("_stage0_exit4")
    emit_exit(asm, 4)

    asm.label("_s0_val_done")
    # Record compute start hardware counter
    asm.mrs_cntvct_el0(0)
    _st_s(asm, 0, S_T_START)


def _emit_stage1_sep_singletons_compact(asm: Arm64Asm) -> None:
    """Iterative exact sep(fe) all-zero cell pruning + cascading singleton dropping + compaction."""
    _ld_s(asm, 19, S_N)
    _ld_s(asm, 20, S_ACTIVE)
    _ld_s(asm, 21, S_G3)

    # active[0..N-1] = 1
    asm.movz(0, 0)
    asm.movz(1, 1)
    asm.label("_s1_init_act")
    asm.cmp(0, 19)
    asm.b_cond("hs", "_s1_init_drops")
    asm.strb_reg(1, 20, 0)
    asm.add_imm(0, 0, 1)
    asm.b("_s1_init_act")

    asm.label("_s1_init_drops")
    asm.movz(22, 0)  # n_dropped_sep
    asm.movz(23, 0)  # n_dropped_sing

    # Main iterative screening pass
    asm.label("_s1_pass")
    # Zero cnt1/sumy1
    _ld_s(asm, 0, S_CNT1)
    _ld_s(asm, 1, S_SUMY1)
    _ld_s(asm, 2, S_G1)
    asm.movz(3, 0)
    asm.label("_s1_z1")
    asm.cmp(3, 2)
    asm.b_cond("hs", "_s1_z2_init")
    asm.str_w_reg_lsl2(XZR, 0, 3)
    asm.str_reg_lsl3(XZR, 1, 3)
    asm.add_imm(3, 3, 1)
    asm.b("_s1_z1")

    # Zero cnt2/sumy2
    asm.label("_s1_z2_init")
    _ld_s(asm, 0, S_CNT2)
    _ld_s(asm, 1, S_SUMY2)
    _ld_s(asm, 2, S_G2)
    asm.movz(3, 0)
    asm.label("_s1_z2")
    asm.cmp(3, 2)
    asm.b_cond("hs", "_s1_z3_init")
    asm.str_w_reg_lsl2(XZR, 0, 3)
    asm.str_reg_lsl3(XZR, 1, 3)
    asm.add_imm(3, 3, 1)
    asm.b("_s1_z2")

    # Zero cnt3/sumy3 if G3 > 0
    asm.label("_s1_z3_init")
    asm.cbz(21, "_s1_acc_init")
    _ld_s(asm, 0, S_CNT3)
    _ld_s(asm, 1, S_SUMY3)
    asm.movz(3, 0)
    asm.label("_s1_z3")
    asm.cmp(3, 21)
    asm.b_cond("hs", "_s1_acc_init")
    asm.str_w_reg_lsl2(XZR, 0, 3)
    asm.str_reg_lsl3(XZR, 1, 3)
    asm.add_imm(3, 3, 1)
    asm.b("_s1_z3")

    # Accumulate counts & sumy across active rows
    asm.label("_s1_acc_init")
    _ld_s(asm, 4, S_IN_Y)
    _ld_s(asm, 5, S_IN_FE1)
    _ld_s(asm, 6, S_IN_FE2)
    _ld_s(asm, 7, S_IN_FE3)
    _ld_s(asm, 8, S_CNT1)
    _ld_s(asm, 9, S_SUMY1)
    _ld_s(asm, 10, S_CNT2)
    _ld_s(asm, 11, S_SUMY2)
    _ld_s(asm, 12, S_CNT3)
    _ld_s(asm, 13, S_SUMY3)

    asm.movz(0, 0)  # i = 0
    asm.label("_s1_acc_loop")
    asm.cmp(0, 19)
    asm.b_cond("hs", "_s1_drop_init")
    asm.ldrb_reg(1, 20, 0)
    asm.cbz(1, "_s1_acc_next")
    asm.ldr_d_reg_lsl3(0, 4, 0)  # d0 = y[i]

    # FE1
    asm.ldr_w_reg_lsl2(2, 5, 0)
    asm.ldr_w_reg_lsl2(3, 8, 2)
    asm.add_imm(3, 3, 1)
    asm.str_w_reg_lsl2(3, 8, 2)
    asm.ldr_d_reg_lsl3(1, 9, 2)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 9, 2)

    # FE2
    asm.ldr_w_reg_lsl2(2, 6, 0)
    asm.ldr_w_reg_lsl2(3, 10, 2)
    asm.add_imm(3, 3, 1)
    asm.str_w_reg_lsl2(3, 10, 2)
    asm.ldr_d_reg_lsl3(1, 11, 2)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 11, 2)

    # FE3 (optional)
    asm.cbz(21, "_s1_acc_next")
    asm.ldr_w_reg_lsl2(2, 7, 0)
    asm.ldr_w_reg_lsl2(3, 12, 2)
    asm.add_imm(3, 3, 1)
    asm.str_w_reg_lsl2(3, 12, 2)
    asm.ldr_d_reg_lsl3(1, 13, 2)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 13, 2)

    asm.label("_s1_acc_next")
    asm.add_imm(0, 0, 1)
    asm.b("_s1_acc_loop")

    # Mark separated (sumy == 0) and singleton (cnt <= 1) observations inactive
    asm.label("_s1_drop_init")
    asm.movz(0, 0)   # i = 0
    asm.movz(14, 0)  # dropped_this_pass = 0
    asm.label("_s1_drop_loop")
    asm.cmp(0, 19)
    asm.b_cond("hs", "_s1_pass_check")
    asm.ldrb_reg(1, 20, 0)
    asm.cbz(1, "_s1_drop_next")

    # Check separation first (any active FE cell sumy == 0.0)
    asm.ldr_w_reg_lsl2(2, 5, 0)
    asm.ldr_d_reg_lsl3(0, 9, 2)
    asm.fcmp_d_zero(0)
    asm.b_cond("eq", "_s1_mark_sep")

    asm.ldr_w_reg_lsl2(3, 6, 0)
    asm.ldr_d_reg_lsl3(0, 11, 3)
    asm.fcmp_d_zero(0)
    asm.b_cond("eq", "_s1_mark_sep")

    asm.cbz(21, "_s1_chk_sing")
    asm.ldr_w_reg_lsl2(15, 7, 0)
    asm.ldr_d_reg_lsl3(0, 13, 15)
    asm.fcmp_d_zero(0)
    asm.b_cond("eq", "_s1_mark_sep")

    # Check singleton (any active FE cell cnt <= 1)
    asm.label("_s1_chk_sing")
    asm.ldr_w_reg_lsl2(1, 8, 2)
    asm.cmp_imm(1, 1)
    asm.b_cond("ls", "_s1_mark_sing")

    asm.ldr_w_reg_lsl2(1, 10, 3)
    asm.cmp_imm(1, 1)
    asm.b_cond("ls", "_s1_mark_sing")

    asm.cbz(21, "_s1_drop_next")
    asm.ldr_w_reg_lsl2(1, 12, 15)
    asm.cmp_imm(1, 1)
    asm.b_cond("hi", "_s1_drop_next")

    asm.label("_s1_mark_sing")
    asm.strb_reg(XZR, 20, 0)
    asm.add_imm(23, 23, 1)
    asm.add_imm(14, 14, 1)
    asm.b("_s1_drop_next")

    asm.label("_s1_mark_sep")
    asm.strb_reg(XZR, 20, 0)
    asm.add_imm(22, 22, 1)
    asm.add_imm(14, 14, 1)

    asm.label("_s1_drop_next")
    asm.add_imm(0, 0, 1)
    asm.b("_s1_drop_loop")

    asm.label("_s1_pass_check")
    asm.cbnz(14, "_s1_pass")

    # Save drop stats and count N_eff
    _st_s(asm, 22, S_N_DROP_SEP)
    _st_s(asm, 23, S_N_DROP_SING)

    asm.movz(0, 0)
    asm.movz(9, 0)
    asm.label("_s1_neff_loop")
    asm.cmp(0, 19)
    asm.b_cond("hs", "_s1_neff_done")
    asm.ldrb_reg(1, 20, 0)
    asm.add(9, 9, 1)
    asm.add_imm(0, 0, 1)
    asm.b("_s1_neff_loop")

    asm.label("_s1_neff_done")
    asm.cmp_imm(9, 2)
    asm.b_cond("hs", "_s1_neff_ok")
    emit_exit(asm, 6)

    asm.label("_s1_neff_ok")
    _st_s(asm, 9, S_N_EFF)
    asm.sub(10, 19, 9)
    _st_s(asm, 10, S_N_DROPPED)
    # N_stride = (N_eff + 1) & ~1 (16-byte aligned for NEON)
    asm.add_imm(10, 9, 1)
    asm.movn(11, 1)
    asm.and_reg(10, 10, 11)
    _st_s(asm, 10, S_N_STRIDE)

    # Compact y, fe1, fe2, [fe3], cl; compute sum_y (d8), sum_y_log_y (d9), sum_lgamma (d10)
    # Use callee-saved regs x22-x27 across _ln_f64 and _lgamma_f64 calls!
    _ld_s(asm, 22, S_IN_Y)
    _ld_s(asm, 23, S_Y_EFF)
    _ld_s(asm, 24, S_CNTCL)
    asm.fmov_d_x(8, XZR)   # d8 = sum_y
    asm.fmov_d_x(9, XZR)   # d9 = sum_y_log_y
    asm.fmov_d_x(10, XZR)  # d10 = sum_lgamma_y1
    asm.ldr_d_lit(11, "c_one")

    asm.movz(25, 0)  # i = 0
    asm.movz(26, 0)  # w = 0
    asm.label("_s1_comp_y")
    asm.cmp(25, 19)
    asm.b_cond("hs", "_s1_comp_y_done")
    asm.ldrb_reg(1, 20, 25)
    asm.cbz(1, "_s1_comp_y_next")

    asm.ldr_d_reg_lsl3(12, 22, 25)  # d12 = y_i
    asm.str_d_reg_lsl3(12, 23, 26)
    asm.fadd_d(8, 8, 12)

    # Copy FE1, FE2, [FE3], CL and increment cnt_cl
    _ld_s(asm, 2, S_IN_FE1)
    _ld_s(asm, 3, S_FE1_EFF)
    asm.ldr_w_reg_lsl2(4, 2, 25)
    asm.str_w_reg_lsl2(4, 3, 26)

    _ld_s(asm, 2, S_IN_FE2)
    _ld_s(asm, 3, S_FE2_EFF)
    asm.ldr_w_reg_lsl2(4, 2, 25)
    asm.str_w_reg_lsl2(4, 3, 26)

    asm.cbz(21, "_s1_comp_cl")
    _ld_s(asm, 2, S_IN_FE3)
    _ld_s(asm, 3, S_FE3_EFF)
    asm.ldr_w_reg_lsl2(4, 2, 25)
    asm.str_w_reg_lsl2(4, 3, 26)

    asm.label("_s1_comp_cl")
    _ld_s(asm, 2, S_IN_CL)
    _ld_s(asm, 3, S_CL_EFF)
    asm.ldr_w_reg_lsl2(4, 2, 25)
    asm.str_w_reg_lsl2(4, 3, 26)
    asm.ldr_w_reg_lsl2(5, 24, 4)
    asm.add_imm(5, 5, 1)
    asm.str_w_reg_lsl2(5, 24, 4)

    # If y_i > 0: sum_y_log_y += y_i * ln(y_i), sum_lgamma += lgamma(y_i + 1)
    asm.fcmp_d_zero(12)
    asm.b_cond("le", "_s1_comp_y_adv")
    asm.fmov_d(0, 12)
    asm.bl("_ln_f64")
    asm.fmadd_d(9, 12, 0, 9)
    asm.fadd_d(0, 12, 11)  # y_i + 1.0
    asm.bl("_lgamma_f64")
    asm.fadd_d(10, 10, 0)

    asm.label("_s1_comp_y_adv")
    asm.add_imm(26, 26, 1)
    asm.label("_s1_comp_y_next")
    asm.add_imm(25, 25, 1)
    asm.b("_s1_comp_y")

    asm.label("_s1_comp_y_done")
    _st_sd(asm, 8, S_SUM_Y)
    _st_sd(asm, 9, S_SUM_Y_LOG_Y)
    _st_sd(asm, 10, S_SUM_LGAMMA)

    # Compact X columns k = 0..K-1 into X_eff[k * N_stride]
    _ld_s(asm, 22, S_K)
    _ld_s(asm, 23, S_IN_X)
    _ld_s(asm, 24, S_X_EFF)
    _ld_s(asm, 25, S_N_STRIDE)
    asm.movz(10, 0)  # k = 0
    asm.label("_s1_cx_outer")
    asm.cmp(10, 22)
    asm.b_cond("hs", "_s1_gcl_init")
    asm.mul(11, 10, 19)
    asm.add(11, 23, 11, shift_lsl=3)  # src
    asm.mul(12, 10, 25)
    asm.add(12, 24, 12, shift_lsl=3)  # dst
    asm.movz(0, 0)  # i
    asm.movz(1, 0)  # w
    asm.label("_s1_cx_inner")
    asm.cmp(0, 19)
    asm.b_cond("hs", "_s1_cx_next")
    asm.ldrb_reg(2, 20, 0)
    asm.cbz(2, "_s1_cx_skip")
    asm.ldr_d_reg_lsl3(0, 11, 0)
    asm.str_d_reg_lsl3(0, 12, 1)
    asm.add_imm(1, 1, 1)
    asm.label("_s1_cx_skip")
    asm.add_imm(0, 0, 1)
    asm.b("_s1_cx_inner")
    asm.label("_s1_cx_next")
    asm.add_imm(10, 10, 1)
    asm.b("_s1_cx_outer")

    # Count active clusters G_cl_act
    asm.label("_s1_gcl_init")
    _ld_s(asm, 22, S_GCL)
    _ld_s(asm, 23, S_CNTCL)
    asm.movz(0, 0)
    asm.movz(9, 0)
    asm.label("_s1_gcl_loop")
    asm.cmp(0, 22)
    asm.b_cond("hs", "_s1_gcl_done")
    asm.ldr_w_reg_lsl2(1, 23, 0)
    asm.cbz(1, "_s1_gcl_next")
    asm.add_imm(9, 9, 1)
    asm.label("_s1_gcl_next")
    asm.add_imm(0, 0, 1)
    asm.b("_s1_gcl_loop")
    asm.label("_s1_gcl_done")
    _st_s(asm, 9, S_GCL_ACT)
    asm.cmp_imm(9, 2)
    asm.b_cond("hs", "_s1_gcl_ok")
    emit_exit(asm, 8)
    asm.label("_s1_gcl_ok")


def _emit_stage2_irls(asm: Arm64Asm) -> None:
    """Weighted 2-way & 3-way IRLS Poisson PML with Weighted Symmetric CG and warm-starting."""
    _ld_s(asm, 19, S_N_EFF)
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 21, S_N_STRIDE)

    # Initialize mu[i] = max(1e-12, 0.5 * (y_eff[i] + y_mean)), eta[i] = ln(mu[i])
    _ld_sd(asm, 8, S_SUM_Y)
    asm.ucvtf_d_x(0, 19)
    asm.fdiv_d(8, 8, 0)  # d8 = y_mean
    asm.ldr_d_lit(9, "c_half")
    asm.ldr_d_lit(10, "c_1e_12")
    _ld_s(asm, 22, S_Y_EFF)
    _ld_s(asm, 23, S_MU)
    _ld_s(asm, 24, S_ETA)
    asm.movz(25, 0)
    asm.label("_s2_init_mu")
    asm.cmp(25, 19)
    asm.b_cond("hs", "_s2_init_done")
    asm.ldr_d_reg_lsl3(0, 22, 25)
    asm.fadd_d(0, 0, 8)
    asm.fmul_d(0, 0, 9)
    asm.fcmp_d(0, 10)
    asm.b_cond("ge", "_s2_mu_ok")
    asm.fmov_d(0, 10)
    asm.label("_s2_mu_ok")
    asm.str_d_reg_lsl3(0, 23, 25)
    asm.bl("_ln_f64")
    asm.str_d_reg_lsl3(0, 24, 25)
    asm.add_imm(25, 25, 1)
    asm.b("_s2_init_mu")

    asm.label("_s2_init_done")
    asm.ldr_d_lit(0, "c_big")
    _st_sd(asm, 0, S_DEV_OLD)
    _st_sd(asm, 0, S_DEVIANCE)
    asm.ldr_d_lit(0, "c_start_tol")
    _st_sd(asm, 0, S_INNER_TOL)
    asm.movz(0, 0)
    _st_s(asm, 0, S_POLISHED)
    _st_s(asm, 0, S_MAP_SWEEPS)
    _st_s(asm, 0, S_CONVERGED)
    _st_s(asm, 0, S_CG_FAILED)
    _st_s(asm, 0, S_ETA_CLAMPED)

    # ---------------- Main IRLS loop: iter (x27) = 1..100 ----------------
    asm.movz(27, 1)
    asm.label("_irls_loop")
    _st_s(asm, 27, S_IRLS_ITERS)

    # 1) Precompute inverse FE weight sums inv_w1, inv_w2, [inv_w3]
    asm.bl("_update_inv_weights")

    # 2) Working response z[i] = (y_eff[i] > 0) ? (eta[i] - 1 + y_eff[i]/mu[i]) : (eta[i] - 1)
    _ld_s(asm, 22, S_Y_EFF)
    _ld_s(asm, 23, S_MU)
    _ld_s(asm, 24, S_ETA)
    _ld_s(asm, 25, S_Z_WORK)
    asm.ldr_d_lit(4, "c_one")
    asm.movz(0, 0)
    asm.label("_irls_z_loop")
    asm.cmp(0, 19)
    asm.b_cond("hs", "_irls_warm")
    asm.ldr_d_reg_lsl3(0, 24, 0)  # eta[i]
    asm.fsub_d(0, 0, 4)           # eta[i] - 1.0
    asm.ldr_d_reg_lsl3(1, 22, 0)  # y[i]
    asm.fcmp_d_zero(1)
    asm.b_cond("le", "_irls_z_store")
    asm.ldr_d_reg_lsl3(2, 23, 0)  # mu[i]
    asm.fdiv_d(1, 1, 2)
    asm.fadd_d(0, 0, 1)
    asm.label("_irls_z_store")
    asm.str_d_reg_lsl3(0, 25, 0)
    asm.add_imm(0, 0, 1)
    asm.b("_irls_z_loop")

    # 3) Warm-start Z[0..K]
    asm.label("_irls_warm")
    _ld_s(asm, 22, S_Z)
    asm.cmp_imm(27, 1)
    asm.b_cond("ne", "_irls_warm_next")

    # iter == 1: Z[0] = z, Z[k+1] = X_eff[k]
    asm.mov(0, 22)
    asm.mov(1, 25)
    asm.mov(2, 19)
    asm.bl("_memcpy_f64_neon")

    _ld_s(asm, 23, S_X_EFF)
    asm.movz(24, 0)  # k = 0
    asm.label("_irls_cp_x")
    asm.cmp(24, 20)
    asm.b_cond("hs", "_irls_demean")
    asm.add_imm(0, 24, 1)
    asm.mul(0, 0, 21)
    asm.add(0, 22, 0, shift_lsl=3)  # dst = Z + (k+1)*N_stride*8
    asm.mul(1, 24, 21)
    asm.add(1, 23, 1, shift_lsl=3)  # src = X_eff + k*N_stride*8
    asm.mov(2, 19)
    asm.bl("_memcpy_f64_neon")
    asm.add_imm(24, 24, 1)
    asm.b("_irls_cp_x")

    # iter > 1: Z[0][i] += z[i] - z_last[i] (4-wide bottom-tested NEON)
    asm.label("_irls_warm_next")
    _ld_s(asm, 23, S_Z_LAST)
    asm.mov(0, 22)          # p_Z0
    asm.mov(1, 25)          # p_z
    asm.mov(2, 23)          # p_zlast
    asm.lsr_imm(9, 19, 2)   # N_eff // 4
    asm.cbz(9, "_irls_zd_rem2")
    asm.label("_irls_zd_l4")
    asm.ldp_q(0, 1, 0, 0)
    asm.ldp_q_post(2, 3, 1, 32)
    asm.ldp_q_post(4, 5, 2, 32)
    asm.fsub_2d(2, 2, 4)
    asm.fsub_2d(3, 3, 5)
    asm.fadd_2d(0, 0, 2)
    asm.fadd_2d(1, 1, 3)
    asm.stp_q_post(0, 1, 0, 32)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_irls_zd_l4")
    asm.label("_irls_zd_rem2")
    asm.movz(10, 2)
    asm.and_reg(9, 19, 10)
    asm.cbz(9, "_irls_zd_rem1")
    asm.ldr_q(0, 0, 0)
    asm.ldr_q_post(2, 1, 16)
    asm.ldr_q_post(4, 2, 16)
    asm.fsub_2d(2, 2, 4)
    asm.fadd_2d(0, 0, 2)
    asm.str_q_post(0, 0, 16)
    asm.label("_irls_zd_rem1")
    asm.movz(10, 1)
    asm.and_reg(9, 19, 10)
    asm.cbz(9, "_irls_demean")
    asm.ldr_d(0, 0, 0)
    asm.ldr_d(2, 1, 0)
    asm.ldr_d(4, 2, 0)
    asm.fsub_d(2, 2, 4)
    asm.fadd_d(0, 0, 2)
    asm.str_d(0, 0, 0)

    # 4) Weighted symmetric CG demeaning across c = 0..K
    asm.label("_irls_demean")
    asm.movz(24, 0)  # c = 0
    asm.label("_irls_dm_col")
    asm.cmp(24, 20)
    asm.b_cond("hi", "_irls_gram")
    asm.mul(0, 24, 21)
    asm.add(0, 22, 0, shift_lsl=3)  # Z + c*N_stride*8
    _ld_sd(asm, 0, S_INNER_TOL)
    asm.bl("_demean_col_cg")
    _ld_s(asm, 1, S_MAP_SWEEPS)
    asm.add(1, 1, 0)
    _st_s(asm, 1, S_MAP_SWEEPS)
    asm.add_imm(24, 24, 1)
    asm.b("_irls_dm_col")

    # 5) Weighted Gram matrix XtWX, XtWz -> Gauss-Jordan -> beta
    asm.label("_irls_gram")
    asm.bl("_solve_weighted_ols")

    # 6) Update eta, mu = exp(eta), z_last = z, and compute Poisson deviance
    _ld_s(asm, 22, S_Z)
    _ld_s(asm, 23, S_BETA)
    _ld_s(asm, 24, S_Z_WORK)
    _ld_s(asm, 25, S_ETA)
    _ld_s(asm, 26, S_MU)
    asm.fmov_d_x(8, XZR)   # d8 = sum_mu
    asm.fmov_d_x(9, XZR)   # d9 = sum_y_eta
    asm.ldr_d_lit(10, "c_500")
    asm.ldr_d_lit(11, "c_neg500")
    asm.ldr_d_lit(12, "c_eps_mu")
    asm.lsl_imm(15, 21, 3)  # x15 = col byte stride = N_stride * 8
    # Keep i in stack-free callee-saved? Wait: we call _exp_f64 which preserves x19-x28, d8-d15!
    # So save loop counter i in SP-allocated scratch or use x24/x25? We used x19..x27!
    # Let's spill x27 (iter) to stack for this loop and use x27 as i!
    asm.stp_pre(27, 15, SP, -16)  # save iter (x27) and col_stride (x15)
    asm.movz(27, 0)  # i = 0
    asm.label("_irls_upd_obs")
    asm.cmp(27, 19)
    asm.b_cond("hs", "_irls_upd_done")

    # yhat = sum_{k=0..K-1} Z[(k+1)*N_stride + i] * beta[k]
    asm.ldr(15, SP, 8)  # col_stride
    asm.fmov_d_x(1, XZR)
    asm.movz(1, 0)
    asm.add(2, 22, 15)
    asm.add(2, 2, 27, shift_lsl=3)
    asm.label("_irls_yhat")
    asm.cmp(1, 20)
    asm.b_cond("hs", "_irls_yhat_done")
    asm.ldr_d(2, 2, 0)
    asm.ldr_d_reg_lsl3(3, 23, 1)
    asm.fmadd_d(1, 2, 3, 1)
    asm.add(2, 2, 15)
    asm.add_imm(1, 1, 1)
    asm.b("_irls_yhat")

    asm.label("_irls_yhat_done")
    asm.ldr_d_reg_lsl3(0, 22, 27)  # Z[0][i]
    asm.fsub_d(0, 0, 1)            # resid = Z[0][i] - yhat
    asm.ldr_d_reg_lsl3(2, 24, 27)  # z[i]
    asm.fsub_d(13, 2, 0)           # d13 = ei = z[i] - resid

    # Save z_last[i] = z[i]
    _ld_s(asm, 3, S_Z_LAST)
    asm.str_d_reg_lsl3(2, 3, 27)

    # Reject non-finite ei before clamping (NaN must never silently clamp to -500)
    asm.fmov_x_d(3, 13)
    asm.ubfx(3, 3, 52, 11)
    asm.cmp_imm(3, 0x7FF)
    asm.b_cond("eq", "_exit9")

    # Clamp ei to [-500, 500] and record clamp hits (flags regressor-driven separation)
    asm.fcmp_d(13, 10)
    asm.b_cond("le", "_irls_e_lo")
    asm.fmov_d(13, 10)
    _ld_s(asm, 3, S_ETA_CLAMPED)
    asm.add_imm(3, 3, 1)
    _st_s(asm, 3, S_ETA_CLAMPED)
    asm.label("_irls_e_lo")
    asm.fcmp_d(13, 11)
    asm.b_cond("ge", "_irls_e_ok")
    asm.fmov_d(13, 11)
    _ld_s(asm, 3, S_ETA_CLAMPED)
    asm.add_imm(3, 3, 1)
    _st_s(asm, 3, S_ETA_CLAMPED)
    asm.label("_irls_e_ok")
    asm.str_d_reg_lsl3(13, 25, 27)

    # mi = max(eps_mu, exp(ei))
    asm.fmov_d(0, 13)
    asm.bl("_exp_f64")
    asm.fcmp_d(0, 12)
    asm.b_cond("ge", "_irls_mi_ok")
    asm.fmov_d(0, 12)
    asm.label("_irls_mi_ok")
    asm.str_d_reg_lsl3(0, 26, 27)
    asm.fadd_d(8, 8, 0)  # sum_mu += mi

    _ld_s(asm, 3, S_Y_EFF)
    asm.ldr_d_reg_lsl3(1, 3, 27)  # yi
    asm.fcmp_d_zero(1)
    asm.b_cond("le", "_irls_obs_next")
    asm.fmadd_d(9, 1, 13, 9)  # sum_y_eta += yi * ei

    asm.label("_irls_obs_next")
    asm.add_imm(27, 27, 1)
    asm.b("_irls_upd_obs")

    asm.label("_irls_upd_done")
    asm.ldp_post(27, 15, SP, 16)  # restore iter (x27)

    # deviance = max(0.0, 2.0 * (sum_mu - sum_y + sum_y_log_y - sum_y_eta))
    _ld_sd(asm, 0, S_SUM_Y)
    _ld_sd(asm, 1, S_SUM_Y_LOG_Y)
    asm.fsub_d(2, 8, 0)
    asm.fadd_d(2, 2, 1)
    asm.fsub_d(2, 2, 9)
    asm.fadd_d(2, 2, 2)  # * 2.0
    asm.fmov_x_d(3, 2)
    asm.ubfx(3, 3, 52, 11)
    asm.cmp_imm(3, 0x7FF)
    asm.b_cond("eq", "_exit9")
    asm.fcmp_d_zero(2)
    asm.b_cond("ge", "_irls_dev_pos")
    asm.fmov_d_x(2, XZR)
    asm.label("_irls_dev_pos")
    _st_sd(asm, 2, S_DEVIANCE)

    # Stopping check (iter > 1)
    asm.cmp_imm(27, 1)
    asm.b_cond("ls", "_irls_next")

    _ld_sd(asm, 3, S_DEV_OLD)
    asm.fsub_d(4, 3, 2)
    asm.fabs_d(4, 4)  # delta_dev = |dev_old - deviance|

    # denom = max(0.1, min(deviance, dev_old))
    asm.fmov_d(5, 2)
    asm.fcmp_d(3, 2)
    asm.b_cond("ge", "_irls_min_ok")
    asm.fmov_d(5, 3)
    asm.label("_irls_min_ok")
    asm.ldr_d_lit(6, "c_0p1")
    asm.fcmp_d(5, 6)
    asm.b_cond("ge", "_irls_den_ok")
    asm.fmov_d(5, 6)
    asm.label("_irls_den_ok")
    asm.fdiv_d(4, 4, 5)  # d4 = eps

    # next_tol = max(1e-12, min(inner_tol, 0.1 * eps))
    asm.fmul_d(5, 4, 6)  # 0.1 * eps
    _ld_sd(asm, 6, S_INNER_TOL)
    asm.fcmp_d(5, 6)
    asm.b_cond("le", "_irls_nt1")
    asm.fmov_d(5, 6)
    asm.label("_irls_nt1")
    asm.ldr_d_lit(7, "c_target_tol")
    asm.fcmp_d(5, 7)
    asm.b_cond("ge", "_irls_nt2")
    asm.fmov_d(5, 7)
    asm.label("_irls_nt2")

    # If eps < 1e-11: check polished & inner_tol <= 1e-12
    asm.ldr_d_lit(0, "c_outer_tol")
    asm.fcmp_d(4, 0)
    asm.b_cond("ge", "_irls_store_tol")

    _ld_s(asm, 1, S_POLISHED)
    asm.cbz(1, "_irls_set_polish")
    asm.fcmp_d(6, 7)
    asm.b_cond("gt", "_irls_set_polish")
    asm.movz(1, 1)
    _st_s(asm, 1, S_CONVERGED)
    asm.b("_irls_break")

    asm.label("_irls_set_polish")
    _st_sd(asm, 7, S_INNER_TOL)
    asm.movz(1, 1)
    _st_s(asm, 1, S_POLISHED)
    asm.b("_irls_next")

    asm.label("_irls_store_tol")
    _st_sd(asm, 5, S_INNER_TOL)

    asm.label("_irls_next")
    _st_sd(asm, 2, S_DEV_OLD)
    asm.add_imm(27, 27, 1)
    asm.cmp_imm(27, 100)
    asm.b_cond("ls", "_irls_loop")

    asm.label("_irls_break")


def _emit_stage3_vce_and_ll(asm: Arm64Asm) -> None:
    """Final polish of X_tilde at 1e-12, bread=(X'WX)^-1, HC1 & CRV1 sandwich SEs, and LL."""
    _ld_s(asm, 19, S_N_EFF)
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 21, S_N_STRIDE)

    # Update inverse weights at final mu and polish Z[1..K] at TARGET_INNER_TOL
    asm.bl("_update_inv_weights")
    _ld_s(asm, 22, S_Z)
    asm.movz(24, 0)  # k = 0..K-1
    asm.label("_s3_pol_x")
    asm.cmp(24, 20)
    asm.b_cond("hs", "_s3_bread")
    asm.add_imm(0, 24, 1)
    asm.mul(0, 0, 21)
    asm.add(0, 22, 0, shift_lsl=3)
    asm.ldr_d_lit(0, "c_target_tol")
    asm.bl("_demean_col_cg")
    _ld_s(asm, 1, S_MAP_SWEEPS)
    asm.add(1, 1, 0)
    _st_s(asm, 1, S_MAP_SWEEPS)
    asm.add_imm(24, 24, 1)
    asm.b("_s3_pol_x")

    # Recompute final bread = (X_tilde' W X_tilde)^-1 (keep converged beta untouched)
    asm.label("_s3_bread")
    asm.bl("_compute_xtwx_and_inv")

    # Zero meat_hc1, meat_cl, U
    _ld_s(asm, 0, S_MEAT_HC1)
    _ld_s(asm, 1, S_MEAT_CL)
    asm.mul(2, 20, 20)
    asm.movz(3, 0)
    asm.label("_s3_zm")
    asm.cmp(3, 2)
    asm.b_cond("hs", "_s3_zu_init")
    asm.str_reg_lsl3(XZR, 0, 3)
    asm.str_reg_lsl3(XZR, 1, 3)
    asm.add_imm(3, 3, 1)
    asm.b("_s3_zm")

    asm.label("_s3_zu_init")
    _ld_s(asm, 0, S_U)
    _ld_s(asm, 1, S_GCL)
    asm.mul(2, 1, 20)
    asm.movz(3, 0)
    asm.label("_s3_zu")
    asm.cmp(3, 2)
    asm.b_cond("hs", "_s3_obs_init")
    asm.str_reg_lsl3(XZR, 0, 3)
    asm.add_imm(3, 3, 1)
    asm.b("_s3_zu")

    # Single pass over i = 0..N_eff-1: log_lik, cluster scores U, and HC1 meat
    asm.label("_s3_obs_init")
    _ld_sd(asm, 8, S_SUM_LGAMMA)
    asm.fneg_d(8, 8)  # d8 = log_lik = -sum_lgamma_y1
    _ld_s(asm, 22, S_Z)
    asm.lsl_imm(23, 21, 3)  # x23 = col_stride bytes
    _ld_s(asm, 24, S_EX_TMP)
    _ld_s(asm, 25, S_MEAT_HC1)
    _ld_s(asm, 26, S_U)
    _ld_s(asm, 27, S_CL_EFF)

    _ld_s(asm, 12, S_Y_EFF)
    _ld_s(asm, 13, S_MU)
    _ld_s(asm, 14, S_ETA)

    asm.movz(0, 0)  # i = 0
    asm.label("_s3_obs")
    asm.cmp(0, 19)
    asm.b_cond("hs", "_s3_obs_done")

    asm.ldr_d_reg_lsl3(0, 12, 0)  # yi
    asm.ldr_d_reg_lsl3(1, 13, 0)  # mi
    asm.ldr_d_reg_lsl3(2, 14, 0)  # ei

    asm.fsub_d(8, 8, 1)           # log_lik -= mi
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_s3_score_prep")
    asm.fmadd_d(8, 0, 2, 8)       # log_lik += yi * ei

    asm.label("_s3_score_prep")
    asm.fsub_d(2, 0, 1)           # d2 = score = yi - mi

    # u_row = U + cl_eff[i] * K * 8
    asm.ldr_w_reg_lsl2(3, 27, 0)
    asm.mul(3, 3, 20)
    asm.add(3, 26, 3, shift_lsl=3)

    # ex_tmp[k] = score * Z[k+1][i], u_row[k] += ex_tmp[k]
    asm.movz(1, 0)
    asm.add(2, 22, 23)
    asm.add(2, 2, 0, shift_lsl=3)
    asm.label("_s3_score_k")
    asm.cmp(1, 20)
    asm.b_cond("hs", "_s3_hc1_acc")
    asm.ldr_d(3, 2, 0)
    asm.fmul_d(3, 2, 3)
    asm.str_d_reg_lsl3(3, 24, 1)
    asm.ldr_d_reg_lsl3(4, 3, 1)
    asm.fadd_d(4, 4, 3)
    asm.str_d_reg_lsl3(4, 3, 1)
    asm.add(2, 2, 23)
    asm.add_imm(1, 1, 1)
    asm.b("_s3_score_k")

    # Upper triangle of meat_hc1 += ex_tmp * ex_tmp'
    asm.label("_s3_hc1_acc")
    asm.movz(4, 0)
    asm.label("_s3_hc1_a")
    asm.cmp(4, 20)
    asm.b_cond("hs", "_s3_obs_next")
    asm.ldr_d_reg_lsl3(3, 24, 4)
    asm.mul(6, 4, 20)
    asm.add(6, 25, 6, shift_lsl=3)
    asm.mov(5, 4)
    asm.label("_s3_hc1_b")
    asm.cmp(5, 20)
    asm.b_cond("hs", "_s3_hc1_an")
    asm.ldr_d_reg_lsl3(4, 24, 5)
    asm.ldr_d_reg_lsl3(5, 6, 5)
    asm.fmadd_d(5, 3, 4, 5)
    asm.str_d_reg_lsl3(5, 6, 5)
    asm.add_imm(5, 5, 1)
    asm.b("_s3_hc1_b")
    asm.label("_s3_hc1_an")
    asm.add_imm(4, 4, 1)
    asm.b("_s3_hc1_a")

    asm.label("_s3_obs_next")
    asm.add_imm(0, 0, 1)
    asm.b("_s3_obs")

    asm.label("_s3_obs_done")
    _st_sd(asm, 8, S_LOG_LIK)

    # Symmetrize meat_hc1
    asm.mov(0, 25)
    asm.mov(1, 20)
    asm.bl("_symmetrize_mat")

    # SE_HC1 with ppmlhdfe vce_asymptotic scale = N_eff / (N_eff - 1)
    asm.sub_imm(9, 19, 1)
    asm.ucvtf_d_x(0, 19)
    asm.ucvtf_d_x(1, 9)
    asm.fdiv_d(0, 0, 1)
    _ld_s(asm, 0, S_XTX_INV)
    asm.mov(1, 25)
    _ld_s(asm, 2, S_TMP_MAT)
    _ld_s(asm, 3, S_SE_HC1)
    asm.mov(4, 20)
    asm.bl("_sandwich_diag")

    # meat_cl = U'U (upper triangle + symmetrize)
    _ld_s(asm, 22, S_GCL)
    _ld_s(asm, 25, S_MEAT_CL)
    asm.movz(0, 0)  # g
    asm.label("_s3_cl_g")
    asm.cmp(0, 22)
    asm.b_cond("hs", "_s3_cl_sym")
    asm.mul(1, 0, 20)
    asm.add(1, 26, 1, shift_lsl=3)
    asm.movz(4, 0)
    asm.label("_s3_cl_a")
    asm.cmp(4, 20)
    asm.b_cond("hs", "_s3_cl_gn")
    asm.ldr_d_reg_lsl3(3, 1, 4)
    asm.mul(6, 4, 20)
    asm.add(6, 25, 6, shift_lsl=3)
    asm.mov(5, 4)
    asm.label("_s3_cl_b")
    asm.cmp(5, 20)
    asm.b_cond("hs", "_s3_cl_an")
    asm.ldr_d_reg_lsl3(4, 1, 5)
    asm.ldr_d_reg_lsl3(5, 6, 5)
    asm.fmadd_d(5, 3, 4, 5)
    asm.str_d_reg_lsl3(5, 6, 5)
    asm.add_imm(5, 5, 1)
    asm.b("_s3_cl_b")
    asm.label("_s3_cl_an")
    asm.add_imm(4, 4, 1)
    asm.b("_s3_cl_a")
    asm.label("_s3_cl_gn")
    asm.add_imm(0, 0, 1)
    asm.b("_s3_cl_g")

    asm.label("_s3_cl_sym")
    asm.mov(0, 25)
    asm.mov(1, 20)
    asm.bl("_symmetrize_mat")

    # SE_CRV1 with ppmlhdfe vce_asymptotic scale = G_cl_act / (G_cl_act - 1)
    _ld_s(asm, 9, S_GCL_ACT)
    asm.sub_imm(10, 9, 1)
    asm.ucvtf_d_x(0, 9)
    asm.ucvtf_d_x(1, 10)
    asm.fdiv_d(0, 0, 1)
    _ld_s(asm, 0, S_XTX_INV)
    asm.mov(1, 25)
    _ld_s(asm, 2, S_TMP_MAT)
    _ld_s(asm, 3, S_SE_CRV1)
    asm.mov(4, 20)
    asm.bl("_sandwich_diag")

    # Record end hardware counter -> COMPUTE_MS = 1000.0 * (t_end - t_start) / cntfrq
    asm.mrs_cntvct_el0(0)
    _ld_s(asm, 1, S_T_START)
    asm.sub(0, 0, 1)
    asm.mrs_cntfrq_el0(2)
    asm.ucvtf_d_x(0, 0)
    asm.ucvtf_d_x(1, 2)
    asm.ldr_d_lit(2, "c_1000")
    asm.fmul_d(0, 0, 2)
    asm.fdiv_d(0, 0, 1)
    _st_sd(asm, 0, S_COMPUTE_MS)


def _emit_stage4_output_and_exit(asm: Arm64Asm) -> None:
    """Print 17-digit KEY=VALUE stdout, unmap memory, and exit with status code."""
    # Reject non-finite LOG_LIK or DEVIANCE before reporting success
    _ld_sd(asm, 0, S_LOG_LIK)
    asm.fmov_x_d(9, 0)
    asm.ubfx(9, 9, 52, 11)
    asm.cmp_imm(9, 0x7FF)
    asm.b_cond("eq", "_exit9")
    _ld_sd(asm, 0, S_DEVIANCE)
    asm.fmov_x_d(9, 0)
    asm.ubfx(9, 9, 52, 11)
    asm.cmp_imm(9, 0x7FF)
    asm.b_cond("eq", "_exit9")

    u64_fields = [
        ("s_n_input", b"N_INPUT=", S_N),
        ("s_n_used", b"N_USED=", S_N_EFF),
        ("s_n_drop", b"N_DROPPED=", S_N_DROPPED),
        ("s_n_dsep", b"N_DROPPED_SEP=", S_N_DROP_SEP),
        ("s_n_dsing", b"N_DROPPED_SINGLETON=", S_N_DROP_SING),
        ("s_gcl_act", b"G_CL_ACTIVE=", S_GCL_ACT),
        ("s_irls", b"IRLS_ITERS=", S_IRLS_ITERS),
        ("s_sweeps", b"MAP_SWEEPS=", S_MAP_SWEEPS),
        ("s_conv", b"CONVERGED=", S_CONVERGED),
        ("s_cgfail", b"CG_FAILED=", S_CG_FAILED),
        ("s_etaclp", b"ETA_CLAMPED=", S_ETA_CLAMPED),
    ]
    for lbl, text, slot in u64_fields:
        asm.add_rodata(lbl, text, align=4)
        asm.adr(0, lbl)
        asm.movz(1, len(text))
        _ld_s(asm, 2, slot)
        asm.bl("_print_kv_u64")

    f64_fields = [
        ("s_ll", b"LOG_LIK=", S_LOG_LIK),
        ("s_dev", b"DEVIANCE=", S_DEVIANCE),
        ("s_ms", b"COMPUTE_MS=", S_COMPUTE_MS),
    ]
    for lbl, text, slot in f64_fields:
        asm.add_rodata(lbl, text, align=4)
        asm.adr(0, lbl)
        asm.movz(1, len(text))
        _ld_sd(asm, 0, slot)
        asm.bl("_print_kv_f64_17")

    vec_fields = [
        ("s_beta", b"BETA_", S_BETA),
        ("s_se_crv1", b"SE_CRV1_", S_SE_CRV1),
        ("s_se_hc1", b"SE_HC1_", S_SE_HC1),
    ]
    _ld_s(asm, 19, S_K)
    for lbl, text, slot in vec_fields:
        asm.add_rodata(lbl, text, align=4)
        asm.adr(0, lbl)
        asm.movz(1, len(text))
        _ld_s(asm, 2, slot)
        asm.mov(3, 19)
        asm.bl("_print_vec_f64_17")

    # Determine exit code: 0 ok, 9 non-convergence/CG failure, 10 eta-clamped (separation)
    asm.movz(21, 0)
    _ld_s(asm, 0, S_CONVERGED)
    asm.cbnz(0, "_s4_chk_cg")
    asm.movz(21, 9)
    asm.b("_s4_unmap")
    asm.label("_s4_chk_cg")
    _ld_s(asm, 0, S_CG_FAILED)
    asm.cbz(0, "_s4_chk_clamp")
    asm.movz(21, 9)
    asm.b("_s4_unmap")
    asm.label("_s4_chk_clamp")
    _ld_s(asm, 0, S_ETA_CLAMPED)
    asm.cbz(0, "_s4_unmap")
    asm.movz(21, 10)

    # Unmap file, then workspace (save ws_ptr/ws_size into x19/x20 before unmapping STATE!)
    asm.label("_s4_unmap")
    _ld_s(asm, 19, S_WS_PTR)
    _ld_s(asm, 20, S_WS_SIZE)
    _ld_s(asm, 0, S_FILE_PTR)
    _ld_s(asm, 1, S_FILE_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)

    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)

    asm.mov(0, 21)
    asm.movz(16, SYS_EXIT)
    asm.svc(0x80)

    # Shared non-zero error exit pads
    asm.label("_exit7")
    emit_exit(asm, 7)
    asm.label("_exit9")
    emit_exit(asm, 9)


def _emit_subroutines(asm: Arm64Asm) -> None:
    """Emit all compute, NEON, zero-libm math, and 17-digit printing subroutines."""
    asm.add_rodata("s_eq", b"=", align=4)
    asm.add_rodata("s_nl", b"\n", align=4)

    # ------------------------------------------------------------------
    # _update_inv_weights(): compute inv_w1, inv_w2, [inv_w3] from mu
    # ------------------------------------------------------------------
    asm.label("_update_inv_weights")
    _ld_s(asm, 0, S_N_EFF)
    _ld_s(asm, 1, S_MU)
    _ld_s(asm, 2, S_G1)
    _ld_s(asm, 3, S_INVW1)
    _ld_s(asm, 4, S_G2)
    _ld_s(asm, 5, S_INVW2)
    _ld_s(asm, 6, S_G3)
    _ld_s(asm, 7, S_INVW3)

    # Zero inv_w1, inv_w2, [inv_w3]
    asm.movz(9, 0)
    asm.label("_uw_z1")
    asm.cmp(9, 2)
    asm.b_cond("hs", "_uw_z2_init")
    asm.str_reg_lsl3(XZR, 3, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_uw_z1")

    asm.label("_uw_z2_init")
    asm.movz(9, 0)
    asm.label("_uw_z2")
    asm.cmp(9, 4)
    asm.b_cond("hs", "_uw_z3_init")
    asm.str_reg_lsl3(XZR, 5, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_uw_z2")

    asm.label("_uw_z3_init")
    asm.cbz(6, "_uw_acc_init")
    asm.movz(9, 0)
    asm.label("_uw_z3")
    asm.cmp(9, 6)
    asm.b_cond("hs", "_uw_acc_init")
    asm.str_reg_lsl3(XZR, 7, 9)
    asm.add_imm(9, 9, 1)
    asm.b("_uw_z3")

    # Accumulate weights
    asm.label("_uw_acc_init")
    _ld_s(asm, 10, S_FE1_EFF)
    _ld_s(asm, 11, S_FE2_EFF)
    _ld_s(asm, 12, S_FE3_EFF)
    asm.movz(9, 0)
    asm.label("_uw_acc")
    asm.cmp(9, 0)
    asm.b_cond("hs", "_uw_inv_init")
    asm.ldr_d_reg_lsl3(0, 1, 9)  # wi = mu[i]
    asm.ldr_w_reg_lsl2(13, 10, 9)
    asm.ldr_d_reg_lsl3(1, 3, 13)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 3, 13)

    asm.ldr_w_reg_lsl2(13, 11, 9)
    asm.ldr_d_reg_lsl3(1, 5, 13)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 5, 13)

    asm.cbz(6, "_uw_acc_next")
    asm.ldr_w_reg_lsl2(13, 12, 9)
    asm.ldr_d_reg_lsl3(1, 7, 13)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 7, 13)

    asm.label("_uw_acc_next")
    asm.add_imm(9, 9, 1)
    asm.b("_uw_acc")

    # Reciprocals
    asm.label("_uw_inv_init")
    asm.ldr_d_lit(2, "c_one")

    asm.movz(9, 0)
    asm.label("_uw_inv1")
    asm.cmp(9, 2)
    asm.b_cond("hs", "_uw_inv2_init")
    asm.ldr_d_reg_lsl3(0, 3, 9)
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_uw_inv1_n")
    asm.fdiv_d(0, 2, 0)
    asm.str_d_reg_lsl3(0, 3, 9)
    asm.label("_uw_inv1_n")
    asm.add_imm(9, 9, 1)
    asm.b("_uw_inv1")

    asm.label("_uw_inv2_init")
    asm.movz(9, 0)
    asm.label("_uw_inv2")
    asm.cmp(9, 4)
    asm.b_cond("hs", "_uw_inv3_init")
    asm.ldr_d_reg_lsl3(0, 5, 9)
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_uw_inv2_n")
    asm.fdiv_d(0, 2, 0)
    asm.str_d_reg_lsl3(0, 5, 9)
    asm.label("_uw_inv2_n")
    asm.add_imm(9, 9, 1)
    asm.b("_uw_inv2")

    asm.label("_uw_inv3_init")
    asm.cbz(6, "_uw_ret")
    asm.movz(9, 0)
    asm.label("_uw_inv3")
    asm.cmp(9, 6)
    asm.b_cond("hs", "_uw_ret")
    asm.ldr_d_reg_lsl3(0, 7, 9)
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_uw_inv3_n")
    asm.fdiv_d(0, 2, 0)
    asm.str_d_reg_lsl3(0, 7, 9)
    asm.label("_uw_inv3_n")
    asm.add_imm(9, 9, 1)
    asm.b("_uw_inv3")

    asm.label("_uw_ret")
    asm.ret()

    # ------------------------------------------------------------------
    # _weighted_sweep(x0=v, x1=w, x2=fe, x3=N, x4=G, x5=gsum, x6=inv_w, d0=max_delta)
    # NEON 256-bit zeroing (STP Q) + 4x unrolled scalar pointer-stepping scatter/gather.
    # Leaf: updates d0 = max(d0, max_g |mean_g|); preserves x0-x6, x19-x28, d8-d15
    # ------------------------------------------------------------------
    asm.label("_weighted_sweep")
    # 1) Zero gsum[0..G-1] (8 doubles / 64 bytes per iter via dependency-free MOVI.2D #0 + STP Q)
    asm.movi_2d_zero(4)
    asm.mov(9, 5)          # ptr = gsum
    asm.lsr_imm(10, 4, 3)  # G // 8
    asm.cbz(10, "_ws_z_rem4")
    asm.label("_ws_z8")
    asm.stp_q_post(4, 4, 9, 32)
    asm.stp_q_post(4, 4, 9, 32)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_ws_z8")
    asm.label("_ws_z_rem4")
    asm.movz(11, 4)
    asm.and_reg(10, 4, 11)
    asm.cbz(10, "_ws_z_tail")
    asm.stp_q_post(4, 4, 9, 32)
    asm.label("_ws_z_tail")
    asm.movz(11, 3)
    asm.and_reg(10, 4, 11)
    asm.cbz(10, "_ws_acc_init")
    asm.label("_ws_z1")
    asm.str_d_post(4, 9, 8)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_ws_z1")

    # 2) Accumulate gsum[fe[i]] += v[i] * w[i] (4x unrolled, paired LDP W + non-post-index LDP D)
    asm.label("_ws_acc_init")
    asm.mov(9, 0)          # p_v
    asm.mov(10, 1)         # p_w
    asm.mov(11, 2)         # p_fe
    asm.lsr_imm(12, 3, 2)  # N // 4
    asm.cbz(12, "_ws_acc_tail")
    asm.label("_ws_acc4")
    asm.ldp_w(13, 14, 11, 0)
    asm.ldp_d(1, 2, 9, 0)
    asm.ldp_d(3, 4, 10, 0)
    asm.ldr_d_reg_lsl3(5, 5, 13)
    asm.fmadd_d(5, 1, 3, 5)
    asm.str_d_reg_lsl3(5, 5, 13)
    asm.ldr_d_reg_lsl3(6, 5, 14)
    asm.fmadd_d(6, 2, 4, 6)
    asm.str_d_reg_lsl3(6, 5, 14)

    asm.ldp_w(13, 14, 11, 8)
    asm.ldp_d(1, 2, 9, 16)
    asm.ldp_d(3, 4, 10, 16)
    asm.ldr_d_reg_lsl3(5, 5, 13)
    asm.fmadd_d(5, 1, 3, 5)
    asm.str_d_reg_lsl3(5, 5, 13)
    asm.ldr_d_reg_lsl3(6, 5, 14)
    asm.fmadd_d(6, 2, 4, 6)
    asm.str_d_reg_lsl3(6, 5, 14)

    asm.add_imm(9, 9, 32)
    asm.add_imm(10, 10, 32)
    asm.add_imm(11, 11, 16)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_ws_acc4")

    asm.label("_ws_acc_tail")
    asm.movz(15, 3)
    asm.and_reg(12, 3, 15)
    asm.cbz(12, "_ws_mean_init")
    asm.label("_ws_acc1")
    asm.ldr_d_post(1, 9, 8)
    asm.ldr_d_post(2, 10, 8)
    asm.ldr_w(13, 11, 0)
    asm.add_imm(11, 11, 4)
    asm.ldr_d_reg_lsl3(3, 5, 13)
    asm.fmadd_d(3, 1, 2, 3)
    asm.str_d_reg_lsl3(3, 5, 13)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_ws_acc1")

    # 3) gsum[g] *= inv_w[g] and track d0 = max(d0, |gsum[g]|) (4x unrolled branchless FCSEL)
    asm.label("_ws_mean_init")
    asm.mov(9, 5)          # p_gsum
    asm.mov(10, 6)         # p_invw
    asm.lsr_imm(12, 4, 2)  # G // 4
    asm.cbz(12, "_ws_mean_tail")
    asm.fmov_d(7, 0)       # dual max accumulator
    asm.label("_ws_mean4")
    asm.ldp_d(1, 2, 9, 0)
    asm.ldp_d(3, 4, 10, 0)
    asm.fmul_d(1, 1, 3)
    asm.fmul_d(2, 2, 4)
    asm.stp_d(1, 2, 9, 0)
    asm.fabs_d(1, 1)
    asm.fabs_d(2, 2)
    asm.fcmp_d(1, 0)
    asm.fcsel_d(0, 1, 0, "gt")
    asm.fcmp_d(2, 7)
    asm.fcsel_d(7, 2, 7, "gt")

    asm.ldp_d(1, 2, 9, 16)
    asm.ldp_d(3, 4, 10, 16)
    asm.fmul_d(1, 1, 3)
    asm.fmul_d(2, 2, 4)
    asm.stp_d(1, 2, 9, 16)
    asm.fabs_d(1, 1)
    asm.fabs_d(2, 2)
    asm.fcmp_d(1, 0)
    asm.fcsel_d(0, 1, 0, "gt")
    asm.fcmp_d(2, 7)
    asm.fcsel_d(7, 2, 7, "gt")

    asm.add_imm(9, 9, 32)
    asm.add_imm(10, 10, 32)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_ws_mean4")
    asm.fcmp_d(7, 0)
    asm.fcsel_d(0, 7, 0, "gt")

    asm.label("_ws_mean_tail")
    asm.movz(15, 3)
    asm.and_reg(12, 4, 15)
    asm.cbz(12, "_ws_sub_init")
    asm.label("_ws_mean")
    asm.ldr_d(1, 9, 0)
    asm.ldr_d_post(2, 10, 8)
    asm.fmul_d(1, 1, 2)
    asm.str_d_post(1, 9, 8)
    asm.fabs_d(3, 1)
    asm.fcmp_d(3, 0)
    asm.fcsel_d(0, 3, 0, "gt")
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_ws_mean")

    # 4) v[i] -= gsum[fe[i]] (4-wide NEON: paired LDP W + LD1.D lane 1 + LDP/STP Q + FSUB.2D)
    asm.label("_ws_sub_init")
    asm.mov(9, 0)          # p_v
    asm.mov(11, 2)         # p_fe
    asm.lsr_imm(12, 3, 2)  # N // 4
    asm.cbz(12, "_ws_sub_tail")
    asm.label("_ws_sub4")
    asm.ldp_w(13, 14, 11, 0)
    asm.ldp_w(15, 16, 11, 8)
    asm.add_imm(11, 11, 16)
    asm.add(14, 5, 14, shift_lsl=3)
    asm.add(16, 5, 16, shift_lsl=3)
    asm.ldr_d_reg_lsl3(1, 5, 13)
    asm.ld1_d_lane1(1, 14)
    asm.ldp_q(2, 3, 9, 0)
    asm.fsub_2d(2, 2, 1)
    asm.ldr_d_reg_lsl3(4, 5, 15)
    asm.ld1_d_lane1(4, 16)
    asm.fsub_2d(3, 3, 4)
    asm.stp_q_post(2, 3, 9, 32)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_ws_sub4")

    asm.label("_ws_sub_tail")
    asm.movz(15, 3)
    asm.and_reg(12, 3, 15)
    asm.cbz(12, "_ws_ret")
    asm.label("_ws_sub1")
    asm.ldr_d(1, 9, 0)
    asm.ldr_w(13, 11, 0)
    asm.add_imm(11, 11, 4)
    asm.ldr_d_reg_lsl3(2, 5, 13)
    asm.fsub_d(1, 1, 2)
    asm.str_d_post(1, 9, 8)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_ws_sub1")

    asm.label("_ws_ret")
    asm.ret()

    # ------------------------------------------------------------------
    # _sym_map_sweep(x0=v) -> d0 (max_delta)
    # 2-way: FE1 -> FE2 -> FE1; 3-way: FE1 -> FE2 -> FE3 -> FE2 -> FE1
    # Preserves x19-x28, d8-d15
    # ------------------------------------------------------------------
    asm.label("_sym_map_sweep")
    asm.stp_pre(FP, LR, SP, -16)
    asm.fmov_d_x(0, XZR)
    _ld_s(asm, 1, S_MU)
    _ld_s(asm, 3, S_N_EFF)
    _ld_s(asm, 5, S_GSUM)

    # FE1
    _ld_s(asm, 2, S_FE1_EFF)
    _ld_s(asm, 4, S_G1)
    _ld_s(asm, 6, S_INVW1)
    asm.bl("_weighted_sweep")

    # FE2
    _ld_s(asm, 2, S_FE2_EFF)
    _ld_s(asm, 4, S_G2)
    _ld_s(asm, 6, S_INVW2)
    asm.bl("_weighted_sweep")

    # Optional FE3 -> FE2
    _ld_s(asm, 4, S_G3)
    asm.cbz(4, "_sym_fe1_end")
    _ld_s(asm, 2, S_FE3_EFF)
    _ld_s(asm, 6, S_INVW3)
    asm.bl("_weighted_sweep")

    _ld_s(asm, 2, S_FE2_EFF)
    _ld_s(asm, 4, S_G2)
    _ld_s(asm, 6, S_INVW2)
    asm.bl("_weighted_sweep")

    asm.label("_sym_fe1_end")
    _ld_s(asm, 2, S_FE1_EFF)
    _ld_s(asm, 4, S_G1)
    _ld_s(asm, 6, S_INVW1)
    asm.bl("_weighted_sweep")

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # ------------------------------------------------------------------
    # _demean_col_cg(x0=v, d0=tol) -> x0 (sweeps)
    # Exact Weighted Symmetric Conjugate Gradient with NEON 128-bit FP64 loops.
    # Preserves x19-x28, d8-d15.
    # ------------------------------------------------------------------
    asm.label("_demean_col_cg")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.sub_imm(SP, SP, 64)
    asm.stp_d(8, 9, SP, 0)
    asm.stp_d(10, 11, SP, 16)
    asm.stp_d(12, 13, SP, 32)

    asm.mov(19, 0)          # x19 = v
    asm.fmov_d(8, 0)        # d8 = tol
    _ld_s(asm, 20, S_N_EFF) # x20 = N_eff
    _ld_s(asm, 21, S_MU)    # x21 = w = mu
    _ld_s(asm, 22, S_CG_R)  # x22 = r
    _ld_s(asm, 23, S_CG_P)  # x23 = p
    _ld_s(asm, 24, S_CG_Q)  # x24 = q
    asm.movz(25, 0)         # x25 = sweeps

    # q = copy(v); md = sym_map_sweep(q)
    asm.mov(0, 24)
    asm.mov(1, 19)
    asm.mov(2, 20)
    asm.bl("_memcpy_f64_neon")
    asm.mov(0, 24)
    asm.bl("_sym_map_sweep")
    asm.add_imm(25, 25, 1)
    asm.fmov_x_d(9, 0)
    asm.ubfx(9, 9, 52, 11)
    asm.cmp_imm(9, 0x7FF)
    asm.b_cond("eq", "_cg_fail")
    asm.fcmp_d(0, 8)
    asm.b_cond("ge", "_cg_init_rp")

    # Already converged in 1 sweep: copy q -> v and return
    asm.mov(0, 19)
    asm.mov(1, 24)
    asm.mov(2, 20)
    asm.bl("_memcpy_f64_neon")
    asm.b("_cg_done")

    # r[i] = p[i] = q[i] - v[i]; rs_old = <r, r>_W (d9); v_norm2 = <v, v>_W (d10) (4-wide NEON)
    asm.label("_cg_init_rp")
    asm.mov(0, 19)  # v
    asm.mov(1, 24)  # q
    asm.mov(2, 21)  # w
    asm.mov(3, 22)  # r
    asm.mov(4, 23)  # p
    asm.mov(5, 20)  # N
    asm.bl("_cg_init_rp_neon")
    asm.fmov_d(9, 0)
    asm.fmov_d(10, 1)

    asm.label("_cg_tol2")
    asm.fmov_x_d(9, 9)
    asm.ubfx(9, 9, 52, 11)
    asm.cmp_imm(9, 0x7FF)
    asm.b_cond("eq", "_cg_fail")
    asm.fmov_x_d(9, 10)
    asm.ubfx(9, 9, 52, 11)
    asm.cmp_imm(9, 0x7FF)
    asm.b_cond("eq", "_cg_fail")
    asm.ldr_d_lit(0, "c_one")
    asm.fadd_d(10, 10, 0)     # v_norm2 + 1.0
    asm.fmul_d(0, 8, 8)       # tol^2
    asm.fmul_d(10, 10, 0)     # d10 = tol2 = tol^2 * (v_norm2 + 1.0)
    asm.fcmp_d(9, 10)
    asm.b_cond("gt", "_cg_loop_init")
    asm.mov(0, 19)
    asm.mov(1, 24)
    asm.mov(2, 20)
    asm.bl("_memcpy_f64_neon")
    asm.b("_cg_done")

    # Main CG loop: it (x26) = 0..499
    asm.label("_cg_loop_init")
    asm.ldr_d_lit(11, "c_1e_30")
    asm.movz(26, 0)
    asm.label("_cg_loop")
    asm.cmp_imm(26, 500)
    asm.b_cond("hs", "_cg_fail")

    # q = sym_map_sweep(copy(p))
    asm.mov(0, 24)
    asm.mov(1, 23)
    asm.mov(2, 20)
    asm.bl("_memcpy_f64_neon")
    asm.mov(0, 24)
    asm.bl("_sym_map_sweep")
    asm.add_imm(25, 25, 1)

    # q[i] = p[i] - q[i] and pq = <p, q>_W (NEON 2-wide)
    asm.mov(0, 23)  # p
    asm.mov(1, 24)  # q
    asm.mov(2, 21)  # w
    asm.mov(3, 20)  # N
    asm.bl("_cg_sub_wdot_neon")  # returns d0 = pq

    # If pq non-finite or pq <= 1e-30 * rs_old: flag CG failure
    asm.fmov_x_d(9, 0)
    asm.ubfx(9, 9, 52, 11)
    asm.cmp_imm(9, 0x7FF)
    asm.b_cond("eq", "_cg_fail")
    asm.fmul_d(1, 11, 9)
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_cg_fail")

    # alpha = rs_old / pq
    asm.fdiv_d(0, 9, 0)
    # Fused NEON: v += alpha*p; r -= alpha*q; returns d0 = rs_new = <r, r>_W
    asm.mov(0, 19)  # v
    asm.mov(1, 22)  # r
    asm.mov(2, 23)  # p
    asm.mov(3, 24)  # q
    asm.mov(4, 21)  # w
    asm.mov(5, 20)  # N
    asm.bl("_cg_axpy_wdot_neon")
    asm.fmov_d(12, 0)  # d12 = rs_new
    asm.fmov_x_d(9, 12)
    asm.ubfx(9, 9, 52, 11)
    asm.cmp_imm(9, 0x7FF)
    asm.b_cond("eq", "_cg_fail")

    # Check convergence: rs_new <= tol2
    asm.fcmp_d(12, 10)
    asm.b_cond("gt", "_cg_beta")
    # Final polishing sweep on v
    asm.mov(0, 19)
    asm.bl("_sym_map_sweep")
    asm.add_imm(25, 25, 1)
    asm.b("_cg_done")

    # beta = rs_new / rs_old; p = r + beta * p (NEON)
    asm.label("_cg_beta")
    asm.fdiv_d(0, 12, 9)
    asm.fmov_d(9, 12)  # rs_old = rs_new
    asm.mov(0, 23)     # p
    asm.mov(1, 22)     # r
    asm.mov(2, 20)     # N
    asm.bl("_cg_p_update_neon")

    asm.add_imm(26, 26, 1)
    asm.b("_cg_loop")

    asm.label("_cg_fail")
    asm.movz(0, 1)
    _st_s(asm, 0, S_CG_FAILED)

    asm.label("_cg_done")
    asm.mov(0, 25)  # return sweeps
    asm.ldp_d(8, 9, SP, 0)
    asm.ldp_d(10, 11, SP, 16)
    asm.ldp_d(12, 13, SP, 32)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # ------------------------------------------------------------------
    # _memcpy_f64_neon(x0=dst, x1=src, x2=n): 8-double (64 B)/iter NEON copy + tail
    # ------------------------------------------------------------------
    asm.label("_memcpy_f64_neon")
    asm.lsr_imm(9, 2, 3)
    asm.cbz(9, "_mc_rem4")
    asm.label("_mc_l8")
    asm.ldp_q_post(0, 1, 1, 32)
    asm.ldp_q_post(2, 3, 1, 32)
    asm.stp_q_post(0, 1, 0, 32)
    asm.stp_q_post(2, 3, 0, 32)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_mc_l8")
    asm.label("_mc_rem4")
    asm.movz(10, 4)
    asm.and_reg(9, 2, 10)
    asm.cbz(9, "_mc_rem2")
    asm.ldp_q_post(0, 1, 1, 32)
    asm.stp_q_post(0, 1, 0, 32)
    asm.label("_mc_rem2")
    asm.movz(10, 2)
    asm.and_reg(9, 2, 10)
    asm.cbz(9, "_mc_rem1")
    asm.ldr_q_post(0, 1, 16)
    asm.str_q_post(0, 0, 16)
    asm.label("_mc_rem1")
    asm.movz(10, 1)
    asm.and_reg(9, 2, 10)
    asm.cbz(9, "_mc_ret")
    asm.ldr_d(0, 1, 0)
    asm.str_d(0, 0, 0)
    asm.label("_mc_ret")
    asm.ret()

    # ------------------------------------------------------------------
    # _cg_init_rp_neon(x0=v, x1=q, x2=w, x3=r, x4=p, x5=n) -> (d0=rs_old, d1=v_norm2)
    # 4-wide dual-accumulator bottom-tested NEON: r=p=q-v; rs_old=<r,r>_W; v_norm2=<v,v>_W
    # ------------------------------------------------------------------
    asm.label("_cg_init_rp_neon")
    asm.movi_2d_zero(0)     # rs0
    asm.movi_2d_zero(1)     # rs1
    asm.movi_2d_zero(2)     # vn0
    asm.movi_2d_zero(3)     # vn1
    asm.lsr_imm(9, 5, 2)    # n // 4
    asm.cbz(9, "_cir_rem2")
    asm.label("_cir_l4")
    asm.ldp_q_post(4, 5, 1, 32)    # q0, q1
    asm.ldp_q_post(6, 7, 0, 32)    # v0, v1
    asm.fsub_2d(4, 4, 6)           # r0 = q0 - v0
    asm.fsub_2d(5, 5, 7)           # r1 = q1 - v1
    asm.stp_q_post(4, 5, 3, 32)    # r[0..3]
    asm.stp_q_post(4, 5, 4, 32)    # p[0..3]
    asm.ldp_q_post(16, 17, 2, 32)  # w0, w1
    asm.fmul_2d(18, 16, 4)         # w0 * r0
    asm.fmul_2d(19, 17, 5)         # w1 * r1
    asm.fmla_2d(0, 18, 4)          # rs0 += w0 * r0^2
    asm.fmla_2d(1, 19, 5)          # rs1 += w1 * r1^2
    asm.fmul_2d(16, 16, 6)         # w0 * v0
    asm.fmul_2d(17, 17, 7)         # w1 * v1
    asm.fmla_2d(2, 16, 6)          # vn0 += w0 * v0^2
    asm.fmla_2d(3, 17, 7)          # vn1 += w1 * v1^2
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_cir_l4")
    asm.fadd_2d(0, 0, 1)
    asm.fadd_2d(2, 2, 3)

    asm.label("_cir_rem2")
    asm.movz(10, 2)
    asm.and_reg(9, 5, 10)
    asm.cbz(9, "_cir_hsum")
    asm.ldr_q_post(4, 1, 16)
    asm.ldr_q_post(6, 0, 16)
    asm.fsub_2d(4, 4, 6)
    asm.str_q_post(4, 3, 16)
    asm.str_q_post(4, 4, 16)
    asm.ldr_q_post(16, 2, 16)
    asm.fmul_2d(18, 16, 4)
    asm.fmla_2d(0, 18, 4)
    asm.fmul_2d(16, 16, 6)
    asm.fmla_2d(2, 16, 6)

    asm.label("_cir_hsum")
    asm.faddp_d(0, 0)
    asm.faddp_d(1, 2)

    asm.movz(10, 1)
    asm.and_reg(9, 5, 10)
    asm.cbz(9, "_cir_ret")
    asm.ldr_d(4, 1, 0)
    asm.ldr_d(6, 0, 0)
    asm.ldr_d(16, 2, 0)
    asm.fsub_d(4, 4, 6)
    asm.str_d(4, 3, 0)
    asm.str_d(4, 4, 0)
    asm.fmul_d(18, 16, 4)
    asm.fmadd_d(0, 18, 4, 0)
    asm.fmul_d(16, 16, 6)
    asm.fmadd_d(1, 16, 6, 1)
    asm.label("_cir_ret")
    asm.ret()

    # ------------------------------------------------------------------
    # _cg_sub_wdot_neon(x0=p, x1=q, x2=w, x3=n) -> d0
    # Computes q[i] = p[i] - q[i] and returns sum_i w[i] * p[i] * q[i] (4-wide NEON)
    # ------------------------------------------------------------------
    asm.label("_cg_sub_wdot_neon")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.lsr_imm(9, 3, 2)
    asm.cbz(9, "_csw_rem2")
    asm.label("_csw_l4")
    asm.ldp_q_post(2, 5, 0, 32)   # p0, p1
    asm.ldp_q(3, 6, 1, 0)         # q0, q1
    asm.ldp_q_post(4, 7, 2, 32)   # w0, w1
    asm.fsub_2d(3, 2, 3)          # q0 = p0 - q0
    asm.fsub_2d(6, 5, 6)          # q1 = p1 - q1
    asm.stp_q_post(3, 6, 1, 32)
    asm.fmul_2d(2, 2, 4)          # w0 * p0
    asm.fmul_2d(5, 5, 7)          # w1 * p1
    asm.fmla_2d(0, 2, 3)          # acc0 += w0*p0*q0
    asm.fmla_2d(1, 5, 6)          # acc1 += w1*p1*q1

    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_csw_l4")
    asm.fadd_2d(0, 0, 1)

    asm.label("_csw_rem2")
    asm.movz(10, 2)
    asm.and_reg(9, 3, 10)
    asm.cbz(9, "_csw_hsum")
    asm.ldr_q_post(2, 0, 16)
    asm.ldr_q(3, 1, 0)
    asm.ldr_q_post(4, 2, 16)
    asm.fsub_2d(3, 2, 3)
    asm.str_q_post(3, 1, 16)
    asm.fmul_2d(2, 2, 4)
    asm.fmla_2d(0, 2, 3)

    asm.label("_csw_hsum")
    asm.faddp_d(0, 0)

    asm.movz(10, 1)
    asm.and_reg(9, 3, 10)
    asm.cbz(9, "_csw_ret")
    asm.ldr_d(2, 0, 0)
    asm.ldr_d(3, 1, 0)
    asm.ldr_d(4, 2, 0)
    asm.fsub_d(3, 2, 3)
    asm.str_d(3, 1, 0)
    asm.fmul_d(2, 2, 4)
    asm.fmadd_d(0, 2, 3, 0)
    asm.label("_csw_ret")
    asm.ret()

    # ------------------------------------------------------------------
    # _cg_axpy_wdot_neon(x0=v, x1=r, x2=p, x3=q, x4=w, x5=n, d0=alpha) -> d0 (rs_new)
    # Fused 4-wide dual-accumulator NEON: v += alpha*p; r -= alpha*q; rs_new += w * r^2
    # ------------------------------------------------------------------
    asm.label("_cg_axpy_wdot_neon")
    asm.dup_2d_elem0(7, 0)     # v7 = [alpha, alpha]
    asm.movi_2d_zero(0)        # v0 = acc0
    asm.movi_2d_zero(1)        # v1 = acc1
    asm.lsr_imm(9, 5, 2)       # n // 4
    asm.cbz(9, "_caw_rem2")
    asm.label("_caw_l4")
    asm.ldp_q(2, 3, 0, 0)          # v0, v1
    asm.ldp_q_post(4, 5, 2, 32)    # p0, p1
    asm.fmla_2d(2, 4, 7)           # v0 += alpha * p0
    asm.fmla_2d(3, 5, 7)           # v1 += alpha * p1
    asm.stp_q_post(2, 3, 0, 32)

    asm.ldp_q(16, 17, 1, 0)        # r0, r1
    asm.ldp_q_post(18, 19, 3, 32)  # q0, q1
    asm.fmls_2d(16, 18, 7)         # r0 -= alpha * q0
    asm.fmls_2d(17, 19, 7)         # r1 -= alpha * q1
    asm.stp_q_post(16, 17, 1, 32)

    asm.ldp_q_post(20, 21, 4, 32)  # w0, w1
    asm.fmul_2d(20, 20, 16)        # w0 * r0
    asm.fmul_2d(21, 21, 17)        # w1 * r1
    asm.fmla_2d(0, 20, 16)         # acc0 += w0 * r0^2
    asm.fmla_2d(1, 21, 17)         # acc1 += w1 * r1^2

    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_caw_l4")
    asm.fadd_2d(0, 0, 1)

    asm.label("_caw_rem2")
    asm.movz(10, 2)
    asm.and_reg(9, 5, 10)
    asm.cbz(9, "_caw_hsum")
    asm.ldr_q(2, 0, 0)
    asm.ldr_q_post(4, 2, 16)
    asm.fmla_2d(2, 4, 7)
    asm.str_q_post(2, 0, 16)
    asm.ldr_q(3, 1, 0)
    asm.ldr_q_post(5, 3, 16)
    asm.fmls_2d(3, 5, 7)
    asm.str_q_post(3, 1, 16)
    asm.ldr_q_post(6, 4, 16)
    asm.fmul_2d(6, 6, 3)
    asm.fmla_2d(0, 6, 3)

    asm.label("_caw_hsum")
    asm.faddp_d(0, 0)

    asm.movz(10, 1)
    asm.and_reg(9, 5, 10)
    asm.cbz(9, "_caw_ret")
    asm.ldr_d(1, 0, 0)
    asm.ldr_d(2, 2, 0)
    asm.fmadd_d(1, 2, 7, 1)
    asm.str_d(1, 0, 0)
    asm.ldr_d(3, 1, 0)
    asm.ldr_d(4, 3, 0)
    asm.fmsub_d(3, 4, 7, 3)
    asm.str_d(3, 1, 0)
    asm.ldr_d(5, 4, 0)
    asm.fmul_d(6, 5, 3)
    asm.fmadd_d(0, 6, 3, 0)
    asm.label("_caw_ret")
    asm.ret()

    # ------------------------------------------------------------------
    # _cg_p_update_neon(x0=p, x1=r, x2=n, d0=beta): p[i] = r[i] + beta * p[i]
    # ------------------------------------------------------------------
    asm.label("_cg_p_update_neon")
    asm.dup_2d_elem0(7, 0)
    asm.lsr_imm(9, 2, 2)
    asm.cbz(9, "_cpu_rem2")
    asm.label("_cpu_l4")
    asm.ldp_q(1, 2, 0, 0)
    asm.ldp_q_post(3, 4, 1, 32)
    asm.fmla_2d(3, 1, 7)
    asm.fmla_2d(4, 2, 7)
    asm.stp_q_post(3, 4, 0, 32)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_cpu_l4")

    asm.label("_cpu_rem2")
    asm.movz(10, 2)
    asm.and_reg(9, 2, 10)
    asm.cbz(9, "_cpu_rem1")
    asm.ldr_q(1, 0, 0)
    asm.ldr_q_post(3, 1, 16)
    asm.fmla_2d(3, 1, 7)
    asm.str_q_post(3, 0, 16)

    asm.label("_cpu_rem1")
    asm.movz(10, 1)
    asm.and_reg(9, 2, 10)
    asm.cbz(9, "_cpu_ret")
    asm.ldr_d(1, 0, 0)
    asm.ldr_d(3, 1, 0)
    asm.fmadd_d(3, 1, 7, 3)
    asm.str_d(3, 0, 0)
    asm.label("_cpu_ret")
    asm.ret()

    # ------------------------------------------------------------------
    # _wdot_neon(x0=w, x1=a, x2=b, x3=n) -> d0
    # Dual-accumulator 4-wide NEON weighted dot product sum_i w[i]*a[i]*b[i]
    # ------------------------------------------------------------------
    asm.label("_wdot_neon")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.lsr_imm(9, 3, 2)
    asm.cbz(9, "_wd_rem2")
    asm.label("_wd_l4")
    asm.ldp_q_post(2, 5, 0, 32)
    asm.ldp_q_post(3, 6, 1, 32)
    asm.ldp_q_post(4, 7, 2, 32)
    asm.fmul_2d(2, 2, 3)
    asm.fmul_2d(5, 5, 6)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 5, 7)

    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_wd_l4")
    asm.fadd_2d(0, 0, 1)

    asm.label("_wd_rem2")
    asm.movz(10, 2)
    asm.and_reg(9, 3, 10)
    asm.cbz(9, "_wd_hsum")
    asm.ldr_q_post(2, 0, 16)
    asm.ldr_q_post(3, 1, 16)
    asm.ldr_q_post(4, 2, 16)
    asm.fmul_2d(2, 2, 3)
    asm.fmla_2d(0, 2, 4)

    asm.label("_wd_hsum")
    asm.faddp_d(0, 0)

    asm.movz(10, 1)
    asm.and_reg(9, 3, 10)
    asm.cbz(9, "_wd_ret")
    asm.ldr_d(2, 0, 0)
    asm.ldr_d(3, 1, 0)
    asm.ldr_d(4, 2, 0)
    asm.fmul_d(2, 2, 3)
    asm.fmadd_d(0, 2, 4, 0)
    asm.label("_wd_ret")
    asm.ret()

    # ------------------------------------------------------------------
    # _compute_xtwx_and_inv(): XtWX = X' W X, Gauss-Jordan -> XtWX_inv
    # Preserves x19-x28
    # ------------------------------------------------------------------
    asm.label("_compute_xtwx_and_inv")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)

    _ld_s(asm, 19, S_N_EFF)
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 21, S_Z)
    _ld_s(asm, 22, S_N_STRIDE)
    asm.lsl_imm(22, 22, 3)
    _ld_s(asm, 23, S_XTX)
    _ld_s(asm, 24, S_MU)

    asm.movz(25, 0)  # a
    asm.label("_cx_a")
    asm.cmp(25, 20)
    asm.b_cond("hs", "_cx_gj")
    asm.add_imm(9, 25, 1)
    asm.mul(9, 9, 22)
    asm.add(9, 21, 9)  # xa
    asm.stp_pre(9, 25, SP, -16)  # save xa

    asm.mov(26, 25)  # b = a
    asm.label("_cx_b")
    asm.cmp(26, 20)
    asm.b_cond("hs", "_cx_an")
    asm.add_imm(10, 26, 1)
    asm.mul(2, 10, 22)
    asm.add(2, 21, 2)  # xb
    asm.ldr(1, SP, 0)  # xa
    asm.mov(0, 24)     # mu
    asm.mov(3, 19)     # N_eff
    asm.bl("_wdot_neon")
    asm.mul(10, 25, 20)
    asm.add(10, 10, 26)
    asm.str_d_reg_lsl3(0, 23, 10)
    asm.mul(10, 26, 20)
    asm.add(10, 10, 25)
    asm.str_d_reg_lsl3(0, 23, 10)
    asm.add_imm(26, 26, 1)
    asm.b("_cx_b")

    asm.label("_cx_an")
    asm.ldp_post(9, 25, SP, 16)
    asm.add_imm(25, 25, 1)
    asm.b("_cx_a")

    # Gauss-Jordan [XtWX | I_K] -> XtWX_inv with scale-aware pivot singularity check
    asm.label("_cx_gj")
    _ld_s(asm, 21, S_AUG)
    asm.lsl_imm(22, 20, 1)  # W = 2*K
    asm.ldr_d_lit(6, "c_one")
    asm.fmov_d_x(7, XZR)
    asm.fmov_d_x(5, XZR)  # d5 = mat_scale = max |A[r, c]|

    asm.movz(0, 0)
    asm.label("_gj_fr")
    asm.cmp(0, 20)
    asm.b_cond("hs", "_gj_scale_chk")
    asm.movz(1, 0)
    asm.label("_gj_fc")
    asm.cmp(1, 20)
    asm.b_cond("hs", "_gj_frn")
    asm.mul(2, 0, 20)
    asm.add(2, 2, 1)
    asm.ldr_d_reg_lsl3(0, 23, 2)
    asm.fmov_x_d(9, 0)
    asm.ubfx(9, 9, 52, 11)
    asm.cmp_imm(9, 0x7FF)
    asm.b_cond("eq", "_exit7")
    asm.fabs_d(1, 0)
    asm.fcmp_d(1, 5)
    asm.b_cond("le", "_gj_ms_ok")
    asm.fmov_d(5, 1)
    asm.label("_gj_ms_ok")
    asm.mul(3, 0, 22)
    asm.add(3, 3, 1)
    asm.str_d_reg_lsl3(0, 21, 3)
    asm.add(4, 3, 20)
    asm.cmp(0, 1)
    asm.b_cond("eq", "_gj_id1")
    asm.str_d_reg_lsl3(7, 21, 4)
    asm.b("_gj_fcn")
    asm.label("_gj_id1")
    asm.str_d_reg_lsl3(6, 21, 4)
    asm.label("_gj_fcn")
    asm.add_imm(1, 1, 1)
    asm.b("_gj_fc")
    asm.label("_gj_frn")
    asm.add_imm(0, 0, 1)
    asm.b("_gj_fr")

    # Compute piv_tol in d5 = max(1e-30, 1e-12 * mat_scale); reject zero matrix
    asm.label("_gj_scale_chk")
    asm.fcmp_d_zero(5)
    asm.b_cond("le", "_exit7")
    asm.ldr_d_lit(0, "c_1e_12")
    asm.fmul_d(5, 5, 0)
    asm.ldr_d_lit(0, "c_1e_30")
    asm.fcmp_d(5, 0)
    asm.b_cond("ge", "_gj_col_init")
    asm.fmov_d(5, 0)

    asm.label("_gj_col_init")
    asm.movz(25, 0)
    asm.label("_gj_col")
    asm.cmp(25, 20)
    asm.b_cond("hs", "_gj_ext")

    asm.mov(26, 25)
    asm.mul(2, 25, 22)
    asm.add(2, 2, 25)
    asm.ldr_d_reg_lsl3(0, 21, 2)
    asm.fabs_d(0, 0)
    asm.add_imm(0, 25, 1)
    asm.label("_gj_piv")
    asm.cmp(0, 20)
    asm.b_cond("hs", "_gj_piv_d")
    asm.mul(2, 0, 22)
    asm.add(2, 2, 25)
    asm.ldr_d_reg_lsl3(1, 21, 2)
    asm.fabs_d(1, 1)
    asm.fcmp_d(1, 0)
    asm.b_cond("le", "_gj_piv_n")
    asm.fmov_d(0, 1)
    asm.mov(26, 0)
    asm.label("_gj_piv_n")
    asm.add_imm(0, 0, 1)
    asm.b("_gj_piv")

    asm.label("_gj_piv_d")
    # Reject non-finite or near-singular pivot (< piv_tol)
    asm.fmov_x_d(9, 0)
    asm.ubfx(9, 9, 52, 11)
    asm.cmp_imm(9, 0x7FF)
    asm.b_cond("eq", "_exit7")
    asm.fcmp_d(0, 5)
    asm.b_cond("lt", "_exit7")

    asm.cmp(26, 25)
    asm.b_cond("eq", "_gj_scale")
    asm.mul(3, 25, 22)
    asm.mul(4, 26, 22)
    asm.movz(0, 0)
    asm.label("_gj_swap")
    asm.cmp(0, 22)
    asm.b_cond("hs", "_gj_scale")
    asm.add(5, 3, 0)
    asm.add(6, 4, 0)
    asm.ldr_d_reg_lsl3(0, 21, 5)
    asm.ldr_d_reg_lsl3(1, 21, 6)
    asm.str_d_reg_lsl3(1, 21, 5)
    asm.str_d_reg_lsl3(0, 21, 6)
    asm.add_imm(0, 0, 1)
    asm.b("_gj_swap")

    asm.label("_gj_scale")
    asm.mul(3, 25, 22)
    asm.add(2, 3, 25)
    asm.ldr_d_reg_lsl3(0, 21, 2)
    asm.fdiv_d(0, 6, 0)
    asm.movz(1, 0)
    asm.label("_gj_scl_l")
    asm.cmp(1, 22)
    asm.b_cond("hs", "_gj_elim_i")
    asm.add(5, 3, 1)
    asm.ldr_d_reg_lsl3(1, 21, 5)
    asm.fmul_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 21, 5)
    asm.add_imm(1, 1, 1)
    asm.b("_gj_scl_l")

    asm.label("_gj_elim_i")
    asm.movz(0, 0)
    asm.label("_gj_er")
    asm.cmp(0, 20)
    asm.b_cond("hs", "_gj_cn")
    asm.cmp(0, 25)
    asm.b_cond("eq", "_gj_ern")
    asm.mul(4, 0, 22)
    asm.add(2, 4, 25)
    asm.ldr_d_reg_lsl3(2, 21, 2)
    asm.movz(1, 0)
    asm.label("_gj_ej")
    asm.cmp(1, 22)
    asm.b_cond("hs", "_gj_ern")
    asm.add(5, 3, 1)
    asm.add(7, 4, 1)
    asm.ldr_d_reg_lsl3(3, 21, 5)
    asm.ldr_d_reg_lsl3(4, 21, 7)
    asm.fmsub_d(4, 2, 3, 4)
    asm.str_d_reg_lsl3(4, 21, 7)
    asm.add_imm(1, 1, 1)
    asm.b("_gj_ej")
    asm.label("_gj_ern")
    asm.add_imm(0, 0, 1)
    asm.b("_gj_er")

    asm.label("_gj_cn")
    asm.add_imm(25, 25, 1)
    asm.b("_gj_col")

    asm.label("_gj_ext")
    _ld_s(asm, 23, S_XTX_INV)
    asm.movz(0, 0)
    asm.label("_gj_xr")
    asm.cmp(0, 20)
    asm.b_cond("hs", "_cx_ret")
    asm.movz(1, 0)
    asm.label("_gj_xc")
    asm.cmp(1, 20)
    asm.b_cond("hs", "_gj_xrn")
    asm.mul(2, 0, 22)
    asm.add(2, 2, 20)
    asm.add(2, 2, 1)
    asm.ldr_d_reg_lsl3(0, 21, 2)
    asm.fmov_x_d(9, 0)
    asm.ubfx(9, 9, 52, 11)
    asm.cmp_imm(9, 0x7FF)
    asm.b_cond("eq", "_exit7")
    asm.mul(3, 0, 20)
    asm.add(3, 3, 1)
    asm.str_d_reg_lsl3(0, 23, 3)
    asm.add_imm(1, 1, 1)
    asm.b("_gj_xc")
    asm.label("_gj_xrn")
    asm.add_imm(0, 0, 1)
    asm.b("_gj_xr")

    asm.label("_cx_ret")
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # ------------------------------------------------------------------
    # _solve_weighted_ols(): XtWz, XtWX_inv, and beta = XtWX_inv * XtWz
    # Preserves x19-x28
    # ------------------------------------------------------------------
    asm.label("_solve_weighted_ols")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)

    asm.bl("_compute_xtwx_and_inv")

    _ld_s(asm, 19, S_N_EFF)
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 21, S_Z)
    _ld_s(asm, 22, S_N_STRIDE)
    asm.lsl_imm(22, 22, 3)
    _ld_s(asm, 23, S_XTY)
    _ld_s(asm, 24, S_MU)

    # XtWz[a] = wdot(mu, Z[a+1], Z[0])
    asm.movz(12, 0)
    asm.label("_swo_xty")
    asm.cmp(12, 20)
    asm.b_cond("hs", "_swo_beta")
    asm.add_imm(1, 12, 1)
    asm.mul(1, 1, 22)
    asm.add(1, 21, 1)  # Z[a+1]
    asm.mov(0, 24)     # mu
    asm.mov(2, 21)     # Z[0]
    asm.mov(3, 19)     # N_eff
    asm.stp_pre(12, 13, SP, -16)
    asm.bl("_wdot_neon")
    asm.ldp_post(12, 13, SP, 16)
    asm.str_d_reg_lsl3(0, 23, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_swo_xty")

    # beta[a] = sum_b XtWX_inv[a*K + b] * XtWz[b]
    asm.label("_swo_beta")
    _ld_s(asm, 21, S_XTX_INV)
    _ld_s(asm, 22, S_BETA)
    asm.movz(0, 0)
    asm.label("_swo_ba")
    asm.cmp(0, 20)
    asm.b_cond("hs", "_swo_ret")
    asm.fmov_d_x(0, XZR)
    asm.mul(3, 0, 20)
    asm.movz(1, 0)
    asm.label("_swo_bb")
    asm.cmp(1, 20)
    asm.b_cond("hs", "_swo_bs")
    asm.add(4, 3, 1)
    asm.ldr_d_reg_lsl3(1, 21, 4)
    asm.ldr_d_reg_lsl3(2, 23, 1)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(1, 1, 1)
    asm.b("_swo_bb")
    asm.label("_swo_bs")
    asm.fmov_x_d(9, 0)
    asm.ubfx(9, 9, 52, 11)
    asm.cmp_imm(9, 0x7FF)
    asm.b_cond("eq", "_exit9")
    asm.str_d_reg_lsl3(0, 22, 0)
    asm.add_imm(0, 0, 1)
    asm.b("_swo_ba")

    asm.label("_swo_ret")
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # ------------------------------------------------------------------
    # _symmetrize_mat(x0=mat, x1=K)
    # ------------------------------------------------------------------
    asm.label("_symmetrize_mat")
    asm.movz(2, 0)
    asm.label("_sym_a")
    asm.cmp(2, 1)
    asm.b_cond("hs", "_sym_ret")
    asm.add_imm(3, 2, 1)
    asm.label("_sym_b")
    asm.cmp(3, 1)
    asm.b_cond("hs", "_sym_an")
    asm.mul(4, 2, 1)
    asm.add(4, 4, 3)
    asm.ldr_d_reg_lsl3(0, 0, 4)
    asm.mul(5, 3, 1)
    asm.add(5, 5, 2)
    asm.str_d_reg_lsl3(0, 0, 5)
    asm.add_imm(3, 3, 1)
    asm.b("_sym_b")
    asm.label("_sym_an")
    asm.add_imm(2, 2, 1)
    asm.b("_sym_a")
    asm.label("_sym_ret")
    asm.ret()

    # ------------------------------------------------------------------
    # _sandwich_diag(x0=bread, x1=meat, x2=tmp, x3=out_se, x4=K, d0=scale)
    # ------------------------------------------------------------------
    asm.label("_sandwich_diag")
    asm.movz(5, 0)
    asm.label("_sw_i")
    asm.cmp(5, 4)
    asm.b_cond("hs", "_sw_di")
    asm.movz(6, 0)
    asm.label("_sw_j")
    asm.cmp(6, 4)
    asm.b_cond("hs", "_sw_in")
    asm.fmov_d_x(1, XZR)
    asm.movz(7, 0)
    asm.label("_sw_l")
    asm.cmp(7, 4)
    asm.b_cond("hs", "_sw_st")
    asm.mul(8, 5, 4)
    asm.add(8, 8, 7)
    asm.ldr_d_reg_lsl3(2, 0, 8)
    asm.mul(9, 7, 4)
    asm.add(9, 9, 6)
    asm.ldr_d_reg_lsl3(3, 1, 9)
    asm.fmadd_d(1, 2, 3, 1)
    asm.add_imm(7, 7, 1)
    asm.b("_sw_l")
    asm.label("_sw_st")
    asm.mul(8, 5, 4)
    asm.add(8, 8, 6)
    asm.str_d_reg_lsl3(1, 2, 8)
    asm.add_imm(6, 6, 1)
    asm.b("_sw_j")
    asm.label("_sw_in")
    asm.add_imm(5, 5, 1)
    asm.b("_sw_i")

    asm.label("_sw_di")
    asm.movz(5, 0)
    asm.label("_sw_dk")
    asm.cmp(5, 4)
    asm.b_cond("hs", "_sw_ret")
    asm.fmov_d_x(1, XZR)
    asm.movz(7, 0)
    asm.label("_sw_dl")
    asm.cmp(7, 4)
    asm.b_cond("hs", "_sw_dks")
    asm.mul(8, 5, 4)
    asm.add(8, 8, 7)
    asm.ldr_d_reg_lsl3(2, 2, 8)
    asm.mul(9, 7, 4)
    asm.add(9, 9, 5)
    asm.ldr_d_reg_lsl3(3, 0, 9)
    asm.fmadd_d(1, 2, 3, 1)
    asm.add_imm(7, 7, 1)
    asm.b("_sw_dl")
    asm.label("_sw_dks")
    asm.fmul_d(1, 1, 0)
    # Reject non-finite sandwich variance before zero-flooring (NaN must never become 0.0)
    asm.fmov_x_d(10, 1)
    asm.ubfx(10, 10, 52, 11)
    asm.cmp_imm(10, 0x7FF)
    asm.b_cond("eq", "_exit9")
    asm.fcmp_d_zero(1)
    asm.b_cond("ge", "_sw_sqrt")
    asm.fmov_d_x(1, XZR)
    asm.label("_sw_sqrt")
    asm.fsqrt_d(1, 1)
    asm.str_d_reg_lsl3(1, 3, 5)
    asm.add_imm(5, 5, 1)
    asm.b("_sw_dk")
    asm.label("_sw_ret")
    asm.ret()

    # ------------------------------------------------------------------
    # _exp_f64(d0) -> d0 (zero-libm Cody-Waite + degree-13 Taylor Horner, <= 1.5 ULP)
    # Leaf: preserves x19-x28, d8-d15; clobbers x9-x11, d1-d6
    # ------------------------------------------------------------------
    asm.label("_exp_f64")
    asm.ldr_d_lit(1, "c_inv_ln2")
    asm.fmul_d(1, 0, 1)
    asm.fcvtns_x_d(9, 1)         # x9 = k = round(x / ln2)
    asm.scvtf_d_x(2, 9)          # d2 = (double)k
    asm.ldr_d_lit(3, "c_ln2_hi")
    asm.fmsub_d(3, 2, 3, 0)      # d3 = x - k * ln2_hi
    asm.ldr_d_lit(4, "c_ln2_lo")
    asm.fmsub_d(3, 2, 4, 3)      # d3 = r = (x - k*ln2_hi) - k*ln2_lo

    # Degree-13 Taylor Horner polynomial for exp(r)
    asm.adr(10, "t_exp_poly")
    asm.ldr_d(4, 10, 0)  # c13
    for off in range(8, 14 * 8, 8):
        asm.ldr_d(5, 10, off)
        asm.fmadd_d(4, 4, 3, 5)

    # Scale by 2^k via IEEE-754 exponent field
    asm.add_imm(9, 9, 1023)
    asm.lsl_imm(9, 9, 52)
    asm.fmov_d_x(5, 9)
    asm.fmul_d(0, 4, 5)
    asm.ret()

    # ------------------------------------------------------------------
    # _ln_f64(d0) -> d0 (zero-libm IEEE-754 bit split + degree-19 odd Taylor, <= 3 ULP)
    # Leaf: preserves x19-x28, d8-d15; clobbers x9-x12, d1-d6
    # ------------------------------------------------------------------
    asm.label("_ln_f64")
    asm.fmov_x_d(9, 0)
    asm.lsr_imm(10, 9, 52)
    asm.mov_imm64(11, 0x7FF)
    asm.and_reg(10, 10, 11)
    asm.sub_imm(10, 10, 1023)    # x10 = signed exponent k

    asm.mov_imm64(11, 0x000FFFFFFFFFFFFF)
    asm.and_reg(11, 9, 11)
    asm.mov_imm64(12, 0x3FF0000000000000)
    asm.orr_reg(11, 11, 12)
    asm.fmov_d_x(1, 11)          # d1 = m in [1.0, 2.0)

    asm.ldr_d_lit(2, "c_sqrt2")
    asm.fcmp_d(1, 2)
    asm.b_cond("lt", "_ln_norm_ok")
    asm.ldr_d_lit(3, "c_half")
    asm.fmul_d(1, 1, 3)          # m *= 0.5 -> [sqrt(0.5), 1.0)
    asm.add_imm(10, 10, 1)       # k += 1

    asm.label("_ln_norm_ok")
    asm.ldr_d_lit(2, "c_one")
    asm.fsub_d(3, 1, 2)          # m - 1
    asm.fadd_d(4, 1, 2)          # m + 1
    asm.fdiv_d(3, 3, 4)          # d3 = s = (m-1)/(m+1)
    asm.fmul_d(4, 3, 3)          # d4 = s2 = s*s

    # Odd polynomial p(s2) = 1 + s2*(1/3 + s2*(1/5 + ... + s2/19))
    asm.adr(11, "t_ln_poly")
    asm.ldr_d(5, 11, 0)  # 1/19
    for off in range(8, 10 * 8, 8):
        asm.ldr_d(6, 11, off)
        asm.fmadd_d(5, 5, 4, 6)

    asm.fadd_d(3, 3, 3)          # 2*s
    asm.fmul_d(5, 5, 3)          # d5 = ln(m)

    asm.scvtf_d_x(2, 10)         # (double)k
    asm.ldr_d_lit(3, "c_ln2_lo")
    asm.fmadd_d(5, 2, 3, 5)
    asm.ldr_d_lit(4, "c_ln2_hi")
    asm.fmadd_d(0, 2, 4, 5)
    asm.ret()

    # ------------------------------------------------------------------
    # _lgamma_f64(d0=z) -> d0 (Lanczos g=7 n=9 for z >= 1.0, < 2e-15 rel err)
    # Preserves x19-x28, d8-d15
    # ------------------------------------------------------------------
    asm.label("_lgamma_f64")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 48)
    asm.stp_d(8, 9, SP, 0)
    asm.stp_d(10, 11, SP, 16)

    asm.ldr_d_lit(1, "c_one")
    asm.fsub_d(8, 0, 1)          # d8 = z_m1 = z - 1.0
    asm.adr(12, "t_lanczos")
    asm.ldr_d(9, 12, 0)          # d9 = x = c0

    asm.movz(13, 1)              # j = 1..8
    asm.label("_lg_loop")
    asm.cmp_imm(13, 8)
    asm.b_cond("hi", "_lg_combine")
    asm.ldr_d_reg_lsl3(2, 12, 13)  # c_j
    asm.ucvtf_d_x(3, 13)           # (double)j
    asm.fadd_d(3, 8, 3)            # z - 1 + j
    asm.fdiv_d(2, 2, 3)
    asm.fadd_d(9, 9, 2)
    asm.add_imm(13, 13, 1)
    asm.b("_lg_loop")

    asm.label("_lg_combine")
    # t = z_m1 + 7.5 = z + 6.5
    asm.ldr_d_lit(1, "c_7p5")
    asm.fadd_d(10, 8, 1)         # d10 = t
    asm.fmov_d(0, 10)
    asm.bl("_ln_f64")
    asm.fmov_d(11, 0)            # d11 = ln(t)

    asm.fmov_d(0, 9)
    asm.bl("_ln_f64")            # d0 = ln(x)

    # result = half_ln_2pi + (z_m1 + 0.5) * ln(t) - t + ln(x)
    asm.ldr_d_lit(1, "c_half")
    asm.fadd_d(1, 8, 1)          # z - 0.5
    asm.ldr_d_lit(2, "c_half_ln_2pi")
    asm.fmadd_d(2, 1, 11, 2)     # half_ln_2pi + (z-0.5)*ln(t)
    asm.fsub_d(2, 2, 10)         # - t
    asm.fadd_d(0, 2, 0)          # + ln(x)

    asm.ldp_d(8, 9, SP, 0)
    asm.ldp_d(10, 11, SP, 16)
    asm.add_imm(SP, SP, 48)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # ------------------------------------------------------------------
    # _print_f64_17(d0): 17-significant-digit scientific notation (%.16e, <= 3 ULP).
    # Zero libc; explicitly handles NaN, +Inf, -Inf, and any finite FP64.
    # Preserves x19-x28, d8-d15.
    # ------------------------------------------------------------------
    asm.label("_print_f64_17")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)

    # Guard against NaN / +Inf / -Inf (exponent == 0x7FF)
    asm.fmov_x_d(9, 0)
    asm.ubfx(10, 9, 52, 11)
    asm.cmp_imm(10, 0x7FF)
    asm.b_cond("ne", "_pf17_finite")
    asm.ubfx(11, 9, 0, 52)
    asm.cbnz(11, "_pf17_nan")
    asm.tbnz(9, 63, "_pf17_ninf")
    asm.adr(1, "s_inf")
    asm.movz(2, 3)
    asm.b("_pf17_write_lit")
    asm.label("_pf17_ninf")
    asm.adr(1, "s_ninf")
    asm.movz(2, 4)
    asm.b("_pf17_write_lit")
    asm.label("_pf17_nan")
    asm.adr(1, "s_nan")
    asm.movz(2, 3)
    asm.label("_pf17_write_lit")
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_pf17_finite")
    # Check exact zero
    asm.fcmp_d_zero(0)
    asm.b_cond("ne", "_pf17_nz")
    asm.movz(0, 1)
    asm.adr(1, "s_zero_sci")
    asm.movz(2, 22)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_pf17_nz")
    asm.movz(9, 0)  # x9 = is_neg
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", "_pf17_pos")
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label("_pf17_pos")

    # Normalize d0 into [1.0, 10.0) using binary-search power-of-10 tables
    asm.movz(10, 0)  # x10 = signed exp10
    asm.ldr_d_lit(1, "c_10")
    asm.ldr_d_lit(2, "c_one")

    # Scale down if d0 >= 10.0
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", "_pf17_chk_lo")
    asm.adr(11, "t_pow10_pos")
    asm.adr(12, "t_pow10_neg")
    asm.movz(13, 0)  # idx 0..8 -> shifts 256, 128, 64, 32, 16, 8, 4, 2, 1
    asm.movz(14, 256)
    asm.label("_pf17_dn")
    asm.ldr_d_reg_lsl3(3, 11, 13)  # 10^step
    asm.fcmp_d(0, 3)
    asm.b_cond("lt", "_pf17_dn_n")
    asm.ldr_d_reg_lsl3(4, 12, 13)  # 10^-step
    asm.fmul_d(0, 0, 4)
    asm.add(10, 10, 14)
    asm.label("_pf17_dn_n")
    asm.add_imm(13, 13, 1)
    asm.lsr_imm(14, 14, 1)
    asm.cbnz(14, "_pf17_dn")

    # Scale up if d0 < 1.0
    asm.label("_pf17_chk_lo")
    asm.fcmp_d(0, 2)
    asm.b_cond("ge", "_pf17_round")
    asm.adr(11, "t_pow10_neg")
    asm.adr(12, "t_pow10_pos")
    asm.movz(13, 0)
    asm.movz(14, 256)
    asm.label("_pf17_up")
    asm.ldr_d_reg_lsl3(3, 11, 13)  # 10^-step
    asm.fcmp_d(0, 3)
    asm.b_cond("ge", "_pf17_up_n")
    asm.ldr_d_reg_lsl3(4, 12, 13)  # 10^+step
    asm.fmul_d(0, 0, 4)
    asm.sub(10, 10, 14)
    asm.label("_pf17_up_n")
    asm.add_imm(13, 13, 1)
    asm.lsr_imm(14, 14, 1)
    asm.cbnz(14, "_pf17_up")
    # One final check if still < 1.0
    asm.fcmp_d(0, 2)
    asm.b_cond("ge", "_pf17_round")
    asm.fmul_d(0, 0, 1)
    asm.sub_imm(10, 10, 1)

    # Round mantissa * 1e16 to uint64 (17 digits: 10^16 .. 10^17 - 1)
    asm.label("_pf17_round")
    asm.ldr_d_lit(3, "c_1e16")
    asm.fmul_d(0, 0, 3)
    asm.fcvtns_x_d(11, 0)  # x11 = 17-digit rounded integer
    asm.mov_imm64(12, 100_000_000_000_000_000)  # 10^17
    asm.cmp(11, 12)
    asm.b_cond("lo", "_pf17_fmt")
    asm.movz(15, 10)
    asm.udiv(11, 11, 15)
    asm.add_imm(10, 10, 1)

    # Format forward into stack buffer [SP+16..SP+48] (SP+16 avoids `mov x*, sp`)
    asm.label("_pf17_fmt")
    asm.add_imm(14, SP, 16)  # cursor
    asm.cbz(9, "_pf17_digs")
    asm.movz(7, 45)  # '-'
    asm.strb_post(7, 14, 1)

    # Extract 17 decimal digits right-to-left into [SP+47..SP+63]
    asm.label("_pf17_digs")
    asm.add_imm(12, SP, 64)  # end of temp digit buffer
    asm.movz(15, 10)
    asm.movz(8, 17)
    asm.label("_pf17_dloop")
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(12, 12, 1)
    asm.strb(7, 12, 0)
    asm.mov(11, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", "_pf17_dloop")

    # Write lead digit, '.', and 16 fractional digits
    asm.ldrb(7, 12, 0)
    asm.strb_post(7, 14, 1)
    asm.movz(7, 46)  # '.'
    asm.strb_post(7, 14, 1)
    asm.movz(8, 1)
    asm.label("_pf17_copyf")
    asm.cmp_imm(8, 17)
    asm.b_cond("hs", "_pf17_exp")
    asm.ldrb_reg(7, 12, 8)
    asm.strb_post(7, 14, 1)
    asm.add_imm(8, 8, 1)
    asm.b("_pf17_copyf")

    # Write 'e', '+'/'-', and 2-or-3-digit exponent
    asm.label("_pf17_exp")
    asm.movz(7, 101)  # 'e'
    asm.strb_post(7, 14, 1)
    asm.cmp_imm(10, 0)
    asm.b_cond("ge", "_pf17_epos")
    asm.movz(7, 45)  # '-'
    asm.neg(10, 10)
    asm.b("_pf17_esign")
    asm.label("_pf17_epos")
    asm.movz(7, 43)  # '+'
    asm.label("_pf17_esign")
    asm.strb_post(7, 14, 1)

    asm.cmp_imm(10, 100)
    asm.b_cond("lo", "_pf17_e2")
    asm.movz(15, 100)
    asm.udiv(6, 10, 15)
    asm.msub(10, 6, 15, 10)
    asm.add_imm(6, 6, 48)
    asm.strb_post(6, 14, 1)
    asm.label("_pf17_e2")
    asm.movz(15, 10)
    asm.udiv(6, 10, 15)
    asm.msub(7, 6, 15, 10)
    asm.add_imm(6, 6, 48)
    asm.add_imm(7, 7, 48)
    asm.strb_post(6, 14, 1)
    asm.strb_post(7, 14, 1)

    # SYS_write(1, SP+16, cursor - (SP+16))
    asm.add_imm(1, SP, 16)
    asm.sub(2, 14, 1)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # ------------------------------------------------------------------
    # _print_kv_u64 / _print_kv_f64_17 / _print_vec_f64_17
    # ------------------------------------------------------------------
    asm.label("_print_kv_u64")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.mov(19, 2)
    asm.mov(2, 1)
    asm.mov(1, 0)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.mov(0, 19)
    asm.bl("_print_u64")
    asm.movz(0, 1)
    asm.adr(1, "s_nl")
    asm.movz(2, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_print_kv_f64_17")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 16)
    asm.str_d(0, SP, 0)
    asm.mov(2, 1)
    asm.mov(1, 0)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.ldr_d(0, SP, 0)
    asm.bl("_print_f64_17")
    asm.movz(0, 1)
    asm.adr(1, "s_nl")
    asm.movz(2, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_print_vec_f64_17")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.mov(19, 0)  # prefix_ptr
    asm.mov(20, 1)  # prefix_len
    asm.mov(21, 2)  # vec_ptr
    asm.mov(22, 3)  # K
    asm.movz(23, 0)  # k = 0
    asm.label("_pv17_l")
    asm.cmp(23, 22)
    asm.b_cond("hs", "_pv17_d")
    asm.movz(0, 1)
    asm.mov(1, 19)
    asm.mov(2, 20)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.mov(0, 23)
    asm.bl("_print_u64")
    asm.movz(0, 1)
    asm.adr(1, "s_eq")
    asm.movz(2, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.ldr_d_reg_lsl3(0, 21, 23)
    asm.bl("_print_f64_17")
    asm.movz(0, 1)
    asm.adr(1, "s_nl")
    asm.movz(2, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(23, 23, 1)
    asm.b("_pv17_l")
    asm.label("_pv17_d")
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    emit_print_u64_subroutine(asm, "_print_u64")


def _add_rodata_constants(asm: Arm64Asm) -> None:
    """Append all IEEE-754 FP64 math, polynomial, and formatting constants to rodata."""
    asm.add_f64_const("c_one", 1.0)
    asm.add_f64_const("c_half", 0.5)
    asm.add_f64_const("c_0p1", 0.1)
    asm.add_f64_const("c_10", 10.0)
    asm.add_f64_const("c_1000", 1000.0)
    asm.add_f64_const("c_500", 500.0)
    asm.add_f64_const("c_neg500", -500.0)
    asm.add_f64_const("c_7p5", 7.5)
    asm.add_f64_const("c_1e16", 1e16)
    asm.add_f64_const("c_1e_12", 1e-12)
    asm.add_f64_const("c_1e_30", 1e-30)
    asm.add_f64_const("c_eps_mu", 2.220446049250313e-14)
    asm.add_f64_const("c_big", 1e300)
    asm.add_f64_const("c_start_tol", 1e-4)
    asm.add_f64_const("c_outer_tol", 1e-11)
    asm.add_f64_const("c_target_tol", 1e-12)
    asm.add_f64_const("c_inv_ln2", 1.44269504088896340736)
    asm.add_f64_const("c_ln2_hi", 0.693147180369123816490)
    asm.add_f64_const("c_ln2_lo", 1.90821492927058770002e-10)
    asm.add_f64_const("c_sqrt2", math.sqrt(2.0))
    asm.add_f64_const("c_half_ln_2pi", 0.5 * math.log(2.0 * math.pi))

    # Degree-13 exp(r) Taylor coefficients: c13, c12, ..., c1, c0
    exp_poly = [1.0 / math.factorial(k) for k in range(13, -1, -1)]
    asm.add_rodata("t_exp_poly", struct.pack(f"<{len(exp_poly)}d", *exp_poly), align=8)

    # Odd Taylor ln((1+s)/(1-s)) coefficients: 1/19, 1/17, ..., 1/3, 1
    ln_poly = [1.0 / k for k in range(19, 0, -2)]
    asm.add_rodata("t_ln_poly", struct.pack(f"<{len(ln_poly)}d", *ln_poly), align=8)

    # Lanczos g=7 n=9 coefficients for lgamma(z)
    asm.add_rodata("t_lanczos", struct.pack(f"<{len(LANCZOS_COEFFS)}d", *LANCZOS_COEFFS), align=8)

    # Binary-search decimal exponent tables for 17-digit scientific printer
    steps = [256, 128, 64, 32, 16, 8, 4, 2, 1]
    pow10_pos = [10.0**s for s in steps]
    pow10_neg = [10.0 ** (-s) for s in steps]
    asm.add_rodata("t_pow10_pos", struct.pack("<9d", *pow10_pos), align=8)
    asm.add_rodata("t_pow10_neg", struct.pack("<9d", *pow10_neg), align=8)

    asm.add_rodata("s_zero_sci", b"0.0000000000000000e+00", align=4)
    asm.add_rodata("s_nan", b"nan", align=4)
    asm.add_rodata("s_inf", b"inf", align=4)
    asm.add_rodata("s_ninf", b"-inf", align=4)


def build_ppmlhdfe_kernel(out_path: pathlib.Path) -> dict:
    """Assemble and emit the standalone signed macOS ARM64 `silicon_ppmlhdfe` binary."""
    asm = Arm64Asm()
    _add_rodata_constants(asm)
    _emit_stage0_open_and_alloc(asm)
    _emit_stage1_sep_singletons_compact(asm)
    _emit_stage2_irls(asm)
    _emit_stage3_vce_and_ll(asm)
    _emit_stage4_output_and_exit(asm)
    _emit_subroutines(asm)

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(
        machine_bytes,
        code_len,
        out_path,
        identifier="silicon_ppmlhdfe",
    )


if __name__ == "__main__":
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    out = repo_root / "build" / "silicon_ppmlhdfe"
    info = build_ppmlhdfe_kernel(out)
    print(
        f"Emitted {info['binary']} | {info['total_bytes']:,} bytes "
        f"({info['instruction_count']:,} raw ARM64+NEON instrs, "
        f"{info['rodata_bytes']:,} B rodata) | sha256={info['sha256'][:16]}..."
    )
