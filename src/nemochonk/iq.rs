// Rows of an expert in i-quants times a vector, with AVX2 on every processor, FP32 sums. The numbers of the file lie as muse/mixed.rs sorts
// them, row after row: A with the indices into a codebook (IQ2_*: 4 bytes of them, then 4 of signs), B with the signs of IQ3_* or the upper
// bits of IQ1's indices, C with scales, S with the f16 of 256 weights. Nothing is rounded: a weight is its entry's number times a scale, which
// comes in after the sum over the 16 or 32 weights that share it.
//
// An expert is its two matrices, one after the other, wherever it lies: at most 4% more than in the file. No column of the second can be
// skipped as in MXFP4, because an index stands for 4 or 8 of them. More than half of all fours of columns meet nothing but zeros, but to leave
// those out was no faster as long as the numbers lie row after row. The kernels are in kernels/iqn.h.
//
// Many files have a few matrices of experts in other formats beside them: Q2_K to Q6_K, Q8_0 and IQ4_XS lie the same way here, MXFP4 as in
// files with nothing else.
use super::experts::{self, I, L, PIECES, W_NIB, W_SCL};
use super::{avx2, avx512};
use crate::cpu::{sum16, wide};
use crate::gguf::{IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_XS, MXFP4, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0};
use crate::muse::mixed;
use crate::qwen4::kq;
use crate::qwen4::grids::{M_AT, S_AT, X3_AT, XS_AT};
use crate::qwen4::iq;
use std::arch::x86_64::*;
use std::sync::OnceLock;

/// Weights per matrix of an expert.
pub const N: usize = I * L;
pub const FORMS: [u32; 7] = [IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S];
/// Those with a number per weight, and not one for 4 or 8 of them.
pub const PLAIN: [u32; 7] = [Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS];
const fn plain(ty: u32) -> bool { matches!(ty, Q2_K | Q3_K | Q4_K | Q5_K | Q6_K | Q8_0 | IQ4_XS) }
/// A format's number in a kind is this much more than in GGUF files: any.rs has some of them too, and they lie in another way there. MXFP4 lies the
/// same way here and there, and has the same number.
const HERE: usize = 32;
/// The number of an expert whose matrices have these formats, 6 bits each, as in any.rs. IQ1_S is turned into IQ1_M. Of two in MXFP4 it is any.rs' own.
pub fn kind(t: [u32; 2]) -> Option<usize> {
    let of = |t| if t == MXFP4 { t as usize } else { mixed::kernel_format(t) as usize + HERE };
    t.iter().all(|t| *t == MXFP4 || FORMS.contains(t) || PLAIN.contains(t)).then(|| of(t[0]) | of(t[1]) << 6)
}
/// Whether a kind is one of these. All numbers of any.rs are below.
pub const fn is(kind: usize) -> bool { kind & 63 >= HERE + Q8_0 as usize || kind >> 6 >= HERE + Q8_0 as usize }
/// How the second matrices of a kind lie in memory: each has a kernel (`ffn2` in kernels/nemochonk.cpp) and a size of the pieces for the processor.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Layout {
    /// MXFP4, column after column: those that meet a zero are skipped.
    Columns,
    /// Row after row: read whole.
    Rows,
    /// IQ3_XXS and IQ3_S, four columns together as their indices are: fours that meet nothing but zeros are skipped.
    Col4,
}
pub const fn layout(kind: usize) -> Layout {
    if !is(kind) || types(kind)[1] == MXFP4 { Layout::Columns } else if is_col4(types(kind)[1]) { Layout::Col4 } else { Layout::Rows }
}
/// In how many pieces the processor calculates the second matrix while writing.
pub const fn pieces(kind: usize) -> usize { if matches!(layout(kind), Layout::Rows) { WHOLE_PIECES } else { PIECES } }
/// Whether prompts need the kernels that know more than i-quants (nemochonkm).
pub fn more(kind: usize) -> bool { !is(kind) || types(kind).iter().any(|t| !FORMS.contains(t)) }
pub const fn types(kind: usize) -> [u32; 2] { [of_file(kind & 63), of_file(kind >> 6)] }
const fn of_file(n: usize) -> u32 { if n == MXFP4 as usize { MXFP4 } else { (n - HERE) as u32 } }
fn bytes(ty: u32) -> usize { if ty == MXFP4 { W_NIB + W_SCL } else { mixed::size(ty, N) } }
/// Column-major 4-column W2 layout for IQ3_XXS and IQ3_S (128 rows per piece, 6 pieces): skips 52% zero groups at 15% activation density.
pub const fn is_col4(ty: u32) -> bool { ty == IQ3_XXS || ty == IQ3_S }
const C4_ROWS: usize = 128;
const C4_PIECES: usize = L / C4_ROWS; // 6
const C4_G4: usize = I / 4;           // 1024
const C4_B32: usize = I / 32;         // 128
const C4_B256: usize = I / 256;       // 16
const C4_OFF_A: usize = 0;
const C4_OFF_B: usize = C4_PIECES * C4_G4 * C4_ROWS;               // 786,432
const C4_OFF_C_XXS: usize = C4_OFF_B + C4_PIECES * C4_G4 * 64;     // 1,179,648
const C4_OFF_S_XXS: usize = C4_OFF_C_XXS + C4_PIECES * C4_B32 * 64; // 1,228,800
const C4_SIZE_XXS: usize = C4_OFF_S_XXS + C4_PIECES * C4_B256 * 256; // 1,253,376
const C4_OFF_N_S: usize = C4_OFF_B + C4_PIECES * C4_G4 * 64;       // 1,179,648
const C4_OFF_C_S: usize = C4_OFF_N_S + C4_PIECES * C4_G4 * 16;     // 1,277,952
const C4_OFF_S_S: usize = C4_OFF_C_S + C4_PIECES * C4_B32 * 64;    // 1,327,104
const C4_SIZE_S: usize = C4_OFF_S_S + C4_PIECES * C4_B256 * 256;   // 1,351,680
const fn col4_size(ty: u32) -> usize { if ty == IQ3_S { C4_SIZE_S } else { C4_SIZE_XXS } }

#[inline]
fn all_signs_scalar(mut s: u32) -> u32 {
    s &= 0xEEEEFFFF;
    let mut x = s ^ (s >> 16);
    x ^= x >> 2;
    x ^= x >> 1;
    s | ((x & 0x1111) << 16)
}

unsafe fn pack_col4(ty: u32, file: &[u8], to: *mut u8, t: std::ops::Range<usize>) {
    let rows = (t.end - t.start) * (L / 3);
    let mut tmp = vec![0u8; mixed::size(ty, rows * I)];
    mixed::words(ty, file, 0, rows, I, tmp.as_mut_ptr());
    let m = Matrix::new(ty, tmp.as_ptr(), rows * I);
    let is_s = ty == IQ3_S;
    let off_c = if is_s { C4_OFF_C_S } else { C4_OFF_C_XXS };
    let off_s = if is_s { C4_OFF_S_S } else { C4_OFF_S_XXS };
    let a_dst = to.add(C4_OFF_A);
    let b_dst = to.add(C4_OFF_B);
    let n_dst = to.add(C4_OFF_N_S);
    let c_dst = to.add(off_c);
    let s_dst = to.add(off_s) as *mut u16;
    for q in (t.start * 2)..(t.end * 2) {
        let base_row = (q - t.start * 2) * C4_ROWS;
        // Zero packed nibble/bit targets for this piece
        std::ptr::write_bytes(b_dst.add(q * C4_G4 * 64), 0, C4_G4 * 64);
        std::ptr::write_bytes(c_dst.add(q * C4_B32 * 64), 0, C4_B32 * 64);
        if is_s { std::ptr::write_bytes(n_dst.add(q * C4_G4 * 16), 0, C4_G4 * 16); }
        for r in 0..C4_ROWS {
            let rl = base_row + r;
            for sb in 0..C4_B256 {
                let d_f16 = (m.s.add((rl * C4_B256 + sb) * 2) as *const u16).read_unaligned();
                *s_dst.add(q * C4_B256 * C4_ROWS + sb * C4_ROWS + r) = d_f16;
                for bi in 0..8 {
                    let b32 = sb * 8 + bi;
                    let raw_b = (m.b.add((rl * C4_B32 + b32) * 4) as *const u32).read_unaligned();
                    let sg = if is_s { raw_b } else { all_signs_scalar(raw_b) };
                    let sc = if is_s {
                        *m.c.add((rl * C4_B256 + sb) * 16 + bi * 2 + 1) & 15
                    } else {
                        (((raw_b >> 16) & 0x1111).wrapping_mul(0x1248) >> 12) as u8 & 15
                    };
                    let cp = c_dst.add(q * C4_B32 * 64 + b32 * 64 + (r >> 1));
                    *cp |= sc << ((r & 1) * 4);
                    let ninth_byte = if is_s { *m.c.add((rl * C4_B256 + sb) * 16 + bi * 2) } else { 0 };
                    for gi in 0..8 {
                        let g = b32 * 8 + gi;
                        *a_dst.add(q * C4_G4 * C4_ROWS + g * C4_ROWS + r) = *m.a.add(rl * C4_G4 + g);
                        let k0 = (sg >> (15 - 2 * gi)) & 1;
                        let k1 = (sg >> (31 - 2 * gi)) & 1;
                        let k2 = (sg >> (15 - (2 * gi + 1))) & 1;
                        let k3 = (sg >> (31 - (2 * gi + 1))) & 1;
                        let nib = (k0 | (k1 << 1) | (k2 << 2) | (k3 << 3)) as u8;
                        let bp = b_dst.add(q * C4_G4 * 64 + g * 64 + (r >> 1));
                        *bp |= nib << ((r & 1) * 4);
                        if is_s {
                            let nb = (ninth_byte >> gi) & 1;
                            let np = n_dst.add(q * C4_G4 * 16 + g * 16 + (r >> 3));
                            *np |= nb << (r & 7);
                        }
                    }
                }
            }
        }
    }
}

/// Where the second matrix begins, and the bytes of an expert.
pub fn second_at(kind: usize) -> usize { bytes(types(kind)[0]) }
pub fn used(kind: usize) -> usize { second_at(kind) + if is_col4(types(kind)[1]) { col4_size(types(kind)[1]) } else { bytes(types(kind)[1]) } }
/// The thirds `t` of matrix `which` of an expert as the file has it, to their place; `file` begins with the first of them, `to` is the whole matrix.
pub unsafe fn pack(which: usize, ty: u32, file: &[u8], to: *mut u8, t: std::ops::Range<usize>) {
    if which == 1 && is_col4(ty) { pack_col4(ty, file, to, t); }
    else if ty != MXFP4 { mixed::words(ty, file, t.start * L / 3, L, I, to) } // block after block, however long the rows are
    else if which == 0 { super::model::pack1(file, to, t.start * W_SCL / 3..t.end * W_SCL / 3) } else { experts::pack2(file.as_ptr(), to, t.start * PIECES / 3..t.end * PIECES / 3) }
}
/// The format of one of the two, where it begins, and what `few` and `many` need.
unsafe fn part(e: *const u8, kind: usize, which: usize) -> (u32, *const u8) { (types(kind)[which], if which == 0 { e } else { e.add(second_at(kind)) }) }
unsafe fn activate(y: *mut f32, n: usize) { if wide() { avx512::act(y, n) } else { avx2::act(y, n) } }
/// Rows r0..r1 of the first matrix times each x, activation included.
pub unsafe fn first(e: *const u8, kind: usize, x: &[*const f32], r0: usize, r1: usize, mid: &[*mut f32]) {
    let to: Vec<*mut f32> = mid.iter().map(|m| m.add(r0)).collect();
    let (ty, m) = part(e, kind, 0);
    if ty == MXFP4 { for (x, m) in x.iter().zip(mid) { experts::layer1(e, *x, r0, r1, *m); } return; }
    few(ty, Matrix::new(ty, m, N), L, r0, r1, x, &to);
    for m in to { activate(m, r1 - r0); }
}
/// Pieces of a second matrix that is read whole, 32 rows each. It takes as long as the first, and often a layer misses one or two experts alone: with
/// as few pieces as in MXFP4 most threads had nothing to do at the end.
pub const WHOLE_PIECES: usize = L / 32;
/// Piece `q` of the second one, of `pieces`.
pub unsafe fn second(e: *const u8, kind: usize, mid: &[*const f32], q: usize, out: &[*mut f32]) {
    let (ty, m) = part(e, kind, 1);
    if ty == MXFP4 { for (x, o) in mid.iter().zip(out) { experts::layer2(m.wrapping_sub(W_NIB + W_SCL), *x, q, *o); } return; }
    if is_col4(ty) {
        debug_assert!(q < C4_PIECES);
        for (x, o) in mid.iter().zip(out) {
            if ty == IQ3_S { col4_piece::<IQ3_S>(m, *x, q, *o); } else { col4_piece::<IQ3_XXS>(m, *x, q, *o); }
        }
        return;
    }
    debug_assert!(q < WHOLE_PIECES);
    let to: Vec<*mut f32> = out.iter().map(|o| o.add(q * L / WHOLE_PIECES)).collect();
    few(ty, Matrix::new(ty, m, N), I, q * L / WHOLE_PIECES, (q + 1) * L / WHOLE_PIECES, mid, &to);
}
/// One whole expert for many tokens.
pub unsafe fn expert(e: *const u8, kind: usize, lat: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    tmp.resize(lat.len() * I, 0.0);
    let base = tmp.as_mut_ptr();
    let mid: Vec<*mut f32> = (0..lat.len()).map(|t| base.add(t * I)).collect();
    let [(t1, w1), (t2, w2)] = [part(e, kind, 0), part(e, kind, 1)];
    if t1 != MXFP4 {
        if lat.len() <= 4 { few(t1, Matrix::new(t1, w1, N), L, 0, I, lat, &mid); }
        else { many(t1, Matrix::new(t1, w1, N), L, 0, I, lat, &mid); }
    }
    else if wide() { avx512::gemm::<24>(w1, w1.add(W_NIB), lat, I, &mid) } else { avx2::gemm::<24>(w1, w1.add(W_NIB), lat, I, &mid) }
    for m in &mid { activate(*m, I); }
    let mids: Vec<*const f32> = mid.iter().map(|&m| m as _).collect();
    if t2 == MXFP4 { for q in 0..PIECES { for (m, o) in mid.iter().zip(out) { experts::layer2(w2.wrapping_sub(W_NIB + W_SCL), *m, q, *o); } } return; }
    if is_col4(t2) {
        if wide() && lat.len() > 4 {
            if t2 == IQ3_S { col4_gemm512::<IQ3_S>(w2, &mids, out); } else { col4_gemm512::<IQ3_XXS>(w2, &mids, out); }
        } else {
            for q in 0..C4_PIECES {
                for (x, o) in mids.iter().zip(out) {
                    if t2 == IQ3_S { col4_piece::<IQ3_S>(w2, *x, q, *o); } else { col4_piece::<IQ3_XXS>(w2, *x, q, *o); }
                }
            }
        }
        return;
    }
    many(t2, Matrix::new(t2, w2, N), I, 0, L, &mids, out);
}

/// `four`: entries for 4 weights, IQ3_S's 512, then IQ3_XXS's 256. `eight`: for 8 weights, IQ2_XXS's 256, then IQ2_XS's 512. As bytes, so that
/// they fit into the first-level cache: `small`, IQ2_S's 1024, and `one`, IQ1's 4096, which have their signs.
#[repr(C, align(64))]
struct Tables {
    four: [[f32; 4]; 768], eight: [[f32; 8]; 768], small: [u64; 1024], one: [u64; 4096],
    four_col_s: [[f32; 512]; 4], four_col_x: [[f32; 256]; 4],
}
fn tables() -> &'static Tables {
    static T: OnceLock<Box<Tables>> = OnceLock::new();
    T.get_or_init(|| {
        let g = iq::tables();
        Box::new(Tables {
            four: std::array::from_fn(|e| std::array::from_fn(|i| (g.four[e] >> (8 * i)) as u8 as f32)),
            eight: std::array::from_fn(|e| std::array::from_fn(|i| (g.eight[e] >> (8 * i)) as u8 as f32)),
            small: std::array::from_fn(|e| g.eight[S_AT + e]),
            one: std::array::from_fn(|e| g.eight[M_AT + e]),
            four_col_s: std::array::from_fn(|k| std::array::from_fn(|e| (g.four[e] >> (8 * k)) as u8 as f32)),
            four_col_x: std::array::from_fn(|k| std::array::from_fn(|e| (g.four[X3_AT + e] >> (8 * k)) as u8 as f32)),
        })
    })
}

/// A matrix of `n` weights in RAM.
#[derive(Clone, Copy)]
pub struct Matrix { a: *const u8, b: *const u8, c: *const u8, s: *const u8 }
impl Matrix { pub unsafe fn new(ty: u32, p: *const u8, n: usize) -> Matrix { let at = mixed::places(ty, n); Matrix { a: p, b: p.add(at[1]), c: p.add(at[2]), s: p.add(at[3]) } } }

/// 256 weights: entries (one per 4 weights with IQ3_*, else per 8), the signs of every 32 as formats.h has them, a scale per 16.
#[repr(C, align(64))]
struct Open { idx: [u16; 64], signs: [u32; 8], sc: [f32; 16] }
const EMPTY: Open = Open { idx: [0; 64], signs: [0; 8], sc: [0.0; 16] };
const fn fours(ty: u32) -> bool { ty == IQ3_S || ty == IQ3_XXS }
/// Do the two halves of 32 weights have scales of their own?
const fn two(ty: u32) -> bool { ty == IQ2_S || ty == IQ2_XS || ty == IQ1_M }
/// The signs of block `b` of 256 weights, 32 bits for every 32: weight 2k at bit 15 - k, 2k + 1 at bit 31 - k. See `even` for the eighths.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sign_words<const TY: u32>(m: Matrix, b: usize) -> __m256i {
    if const { fours(TY) } { _mm256_loadu_si256(m.b.add(b * 32) as _) } else {
        let p = m.a.add(b * 64);
        _mm256_permute4x64_epi64::<0b11011000>(_mm256_castps_si256(_mm256_shuffle_ps::<0b11011101>(_mm256_loadu_ps(p as _), _mm256_loadu_ps(p.add(32) as _))))
    }
}
/// In most formats something else lies in the place of every eighth sign, which makes the number of them even.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn even<const TY: u32>(s: __m256i) -> __m256i {
    if TY == IQ3_S || TY == IQ2_S { return s; }
    let s = _mm256_and_si256(s, _mm256_set1_epi32(0xEEEEFFFFu32 as i32));
    let v = _mm256_xor_si256(s, _mm256_srli_epi32::<16>(s));
    let v = _mm256_xor_si256(v, _mm256_srli_epi32::<2>(v));
    let v = _mm256_xor_si256(v, _mm256_srli_epi32::<1>(v));
    _mm256_or_si256(s, _mm256_slli_epi32::<16>(_mm256_and_si256(v, _mm256_set1_epi32(0x1111))))
}
/// Block `b` of 256 weights.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn open<const TY: u32>(m: Matrix, b: usize, o: &mut Open) {
    let d = _mm256_broadcastss_ps(_mm_mul_ss(_mm_cvtph_ps(_mm_cvtsi32_si128((m.s.add(b * 2) as *const u16).read_unaligned() as i32)), _mm_set_ss(if TY == IQ3_S { 1.0 } else if TY == IQ3_XXS { 0.25 } else { 0.125 })));
    let scales = |s: __m256i| _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_or_si256(_mm256_slli_epi32::<1>(s), _mm256_set1_epi32(1))), d);
    let (ip, sp, low) = (o.idx.as_mut_ptr(), o.sc.as_mut_ptr(), _mm_set1_epi8(15));
    // eight scales, one per 32 weights, or sixteen
    let each = |s: __m256i| {
        let s = scales(s);
        _mm256_store_ps(sp, _mm256_permutevar8x32_ps(s, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3)));
        _mm256_store_ps(sp.add(8), _mm256_permutevar8x32_ps(s, _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7)));
    };
    let halves = |s: __m128i| { _mm256_store_ps(sp, scales(_mm256_cvtepu8_epi32(s))); _mm256_store_ps(sp.add(8), scales(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(s)))); };
    let nibbles = |v: __m128i| _mm_unpacklo_epi8(_mm_and_si128(v, low), _mm_and_si128(_mm_srli_epi16::<4>(v), low));
    if TY == IQ1_M {
        let v = _mm_loadu_si128(m.b.add(b * 16) as _);
        let (l, h) = (_mm_and_si128(v, low), _mm_and_si128(_mm_srli_epi16::<4>(v), low));
        let entry = |at: usize, more: __m128i| _mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128(m.a.add(b * 32 + at) as _)), _mm256_slli_epi16::<8>(_mm256_cvtepu8_epi16(more)));
        _mm256_store_si256(ip as _, entry(0, _mm_unpacklo_epi8(l, h)));
        _mm256_store_si256(ip.add(16) as _, entry(16, _mm_unpackhi_epi8(l, h)));
        let (c, three) = (_mm_loadl_epi64(m.c.add(b * 8) as _), _mm_set1_epi8(7));
        halves(_mm_unpacklo_epi8(_mm_and_si128(c, three), _mm_and_si128(_mm_srli_epi16::<3>(c), three)));
        return;
    }
    let (idx, s) = if const { fours(TY) } { (_mm256_setzero_si256(), _mm256_loadu_si256(m.b.add(b * 32) as _)) } else {
        let (u, v) = (_mm256_loadu_ps(m.a.add(b * 64) as _), _mm256_loadu_ps(m.a.add(b * 64 + 32) as _));
        let sort = |x: __m256| _mm256_permute4x64_epi64::<0b11011000>(_mm256_castps_si256(x));
        (sort(_mm256_shuffle_ps::<0b10001000>(u, v)), sort(_mm256_shuffle_ps::<0b11011101>(u, v)))
    };
    _mm256_store_si256(o.signs.as_mut_ptr() as _, even::<TY>(sign_words::<TY>(m, b)));
    // what lies in the place of every eighth sign: bits 16, 20, 24, 28
    let spare = |s: __m256i| _mm256_and_si256(_mm256_srli_epi32::<12>(_mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32::<16>(s), _mm256_set1_epi32(0x1111)), _mm256_set1_epi32(0x1248))), _mm256_set1_epi32(15));
    match TY {
        IQ3_S => {
            let c = _mm_loadu_si128(m.c.add(b * 16) as _);
            let ninth = _mm256_broadcastsi128_si256(_mm_shuffle_epi8(c, _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15)));
            let bit = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, -32768);
            let put = |i: usize, h: __m256i| {
                let on = _mm256_and_si256(_mm256_cmpeq_epi16(_mm256_and_si256(h, bit), bit), _mm256_set1_epi16(256));
                _mm256_store_si256(ip.add(i * 16) as _, _mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128(m.a.add(b * 64 + i * 16) as _)), on));
            };
            let of = |at: i8| _mm256_shuffle_epi8(ninth, _mm256_setr_epi8(at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1));
            put(0, of(0)); put(1, of(2)); put(2, of(4)); put(3, of(6));
            each(_mm256_cvtepu8_epi32(_mm256_castsi256_si128(_mm256_permute4x64_epi64::<1>(ninth))));
        }
        IQ3_XXS => {
            for i in 0..4 { _mm256_store_si256(ip.add(i * 16) as _, _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(m.a.add(b * 64 + i * 16) as _)), _mm256_set1_epi16(X3_AT as i16))); }
            each(spare(s));
        }
        IQ2_XXS => {
            _mm256_store_si256(ip as _, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(idx)));
            _mm256_store_si256(ip.add(16) as _, _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(idx)));
            each(spare(s));
        }
        IQ2_XS => {
            // half a byte of each half of a word to every byte, the first weights' first
            let spread = |v: __m256i| { let v = _mm256_and_si256(_mm256_or_si256(v, _mm256_slli_epi32::<8>(v)), _mm256_set1_epi32(0x00FF00FF)); _mm256_and_si256(_mm256_or_si256(v, _mm256_slli_epi32::<4>(v)), _mm256_set1_epi8(15)) };
            let y = _mm256_or_si256(spread(_mm256_and_si256(s, _mm256_set1_epi32(0xFFFF))), _mm256_slli_epi32::<4>(spread(_mm256_srli_epi32::<16>(s))));
            let y = _mm256_shuffle_epi8(y, _mm256_broadcastsi128_si256(_mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12)));
            // the ninth bits lie in the spare places, which are now bit 4 of each byte
            let ninth = |h: __m128i| _mm256_and_si256(_mm256_slli_epi16::<4>(_mm256_cvtepu8_epi16(h)), _mm256_set1_epi16(256));
            let put = |i: usize, q: __m128i, h: __m128i| _mm256_store_si256(ip.add(i * 16) as _, _mm256_add_epi16(_mm256_or_si256(_mm256_cvtepu8_epi16(q), ninth(h)), _mm256_set1_epi16(XS_AT as i16)));
            put(0, _mm256_castsi256_si128(idx), _mm256_castsi256_si128(y));
            put(1, _mm256_extracti128_si256::<1>(idx), _mm256_extracti128_si256::<1>(y));
            halves(nibbles(_mm_loadl_epi64(m.c.add(b * 8) as _)));
        }
        _ => {
            let c = _mm_loadu_si128(m.c.add(b * 16) as _);
            // byte c of the upper bits goes to the four indices of its 32 weights, shifted there by a product
            let high = |v: __m128i| _mm256_and_si256(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(v), _mm256_setr_epi16(256, 64, 16, 4, 256, 64, 16, 4, 256, 64, 16, 4, 256, 64, 16, 4)), _mm256_set1_epi16(0x300));
            let four = |at: i8| _mm_shuffle_epi8(c, _mm_add_epi8(_mm_setr_epi8(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6), _mm_set1_epi8(at)));
            _mm256_store_si256(ip as _, _mm256_or_si256(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(idx)), high(four(0))));
            _mm256_store_si256(ip.add(16) as _, _mm256_or_si256(_mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(idx)), high(four(8))));
            halves(nibbles(_mm_shuffle_epi8(c, _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1))));
        }
    }
}
/// For the compiler: what was stored is read from memory. Left alone, it replaces the cheap loads of single indices by twice as many shuffles.
#[inline(always)]
unsafe fn keep(o: &mut Open) { std::arch::asm!("/* {0} */", in(reg) o as *mut Open, options(nostack, preserves_flags)); }
/// Weights 32c .. 32c + 31 of an opened block, without their scale.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn block<const TY: u32>(o: &Open, t: &Tables, c: usize) -> [__m256; 4] {
    let bytes = |e: &u64| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(e as *const u64 as _)));
    let one = |l: usize| *o.idx.get_unchecked(c * 4 + l) as usize;
    if TY == IQ1_M { return [bytes(t.one.get_unchecked(one(0))), bytes(t.one.get_unchecked(one(1))), bytes(t.one.get_unchecked(one(2))), bytes(t.one.get_unchecked(one(3)))]; }
    let size: [__m256; 4] = if const { fours(TY) } {
        let four = |i: u64, j: u32| t.four.as_ptr().byte_add((i >> (16 * j) & 0xFFFF) as usize) as *const f32;
        let ip = o.idx.as_ptr().add(c * 8) as *const u64;
        let pair = |i: u64, j: u32| _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(_mm_load_ps(four(i, j))), _mm_load_ps(four(i, j + 1)));
        // four indices at a time, times the 16 bytes of an entry
        let (a, b) = (*ip << 4, *ip.add(1) << 4);
        [pair(a, 0), pair(a, 2), pair(b, 0), pair(b, 2)]
    } else if TY == IQ2_S { [bytes(t.small.get_unchecked(one(0))), bytes(t.small.get_unchecked(one(1))), bytes(t.small.get_unchecked(one(2))), bytes(t.small.get_unchecked(one(3)))] }
    else { let e = |l: usize| _mm256_load_ps(t.eight.get_unchecked(one(l)).as_ptr()); [e(0), e(1), e(2), e(3)] };
    let (s, minus) = (_mm256_set1_epi32(*o.signs.get_unchecked(c) as i32), _mm256_set1_epi32(i32::MIN));
    let left = |l: i32| _mm256_setr_epi32(16 + l, l, 17 + l, 1 + l, 18 + l, 2 + l, 19 + l, 3 + l);
    let with = |v: __m256, l: i32| _mm256_xor_ps(v, _mm256_castsi256_ps(_mm256_and_si256(_mm256_sllv_epi32(s, left(l)), minus)));
    [with(size[0], 0), with(size[1], 4), with(size[2], 8), with(size[3], 12)]
}
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn total(a: [__m256; 2]) -> f32 { sum16(a) }

/// 32 weights of a format of PLAIN, with their scale and what is taken off. `at` counts blocks of 32.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn weights<const TY: u32>(m: Matrix, at: usize) -> [__m256; 4] {
    let [a, b, c, s] = const { mixed::sizes(TY) };
    let half = |p: *const u8| _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((p as *const u16).read_unaligned() as i32)));
    let word = |p: *const u8| (p as *const u32).read_unaligned() as i32;
    let (c, s) = (m.c.add(at * c), m.s.add(at / 8 * s));
    let d = half(if TY == Q8_0 { c } else { s });
    let (scale, less) = match TY {
        Q8_0 => ([d; 2], [0.0; 2]),
        IQ4_XS => ([d * *(c as *const i8) as f32; 2], [0.0; 2]),
        Q3_K | Q6_K => ([d * *(c as *const i8) as f32, d * *(c as *const i8).add(1) as f32], [0.0; 2]),
        Q2_K => { let low = half(s.add(2)); ([d * (*c & 15) as f32, d * (*c.add(1) & 15) as f32], [low * (*c >> 4) as f32, low * (*c.add(1) >> 4) as f32]) }
        _ => ([d * *c as f32; 2], [half(s.add(2)) * *c.add(1) as f32; 2]),
    };
    // bit o of byte b belongs to weight 4o + b, and pair o of byte b of a word to weight 4o + b of its 16
    let bits = |p: *const u8| _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(word(p)), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)), _mm256_set1_epi32(0x01010101));
    let q = match TY {
        Q8_0 => _mm256_loadu_si256(m.a.add(at * 32) as _),
        Q2_K | Q3_K => { let v = (m.a.add(at * a) as *const i64).read_unaligned(); _mm256_and_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(_mm256_castsi128_si256(_mm_cvtsi64_si128(v)), _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1)), _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6)), _mm256_set1_epi8(3)) }
        _ => { let v = _mm_loadu_si128(m.a.add(at * a) as _); _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16::<4>(v), v), _mm256_set1_epi8(15)) }
    };
    let up = m.b.add(at * b);
    let q = match TY {
        Q3_K => _mm256_sub_epi8(_mm256_or_si256(q, _mm256_slli_epi16::<2>(bits(up))), _mm256_set1_epi8(4)),
        Q5_K => _mm256_or_si256(q, _mm256_slli_epi16::<4>(bits(up))),
        Q6_K => _mm256_sub_epi8(_mm256_or_si256(q, _mm256_or_si256(_mm256_slli_epi16::<4>(bits(up)), _mm256_slli_epi16::<5>(bits(up.add(4))))), _mm256_set1_epi8(32)),
        IQ4_XS => _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(kq::STEPS.as_ptr() as _)), q),
        _ => q,
    };
    let (l, h) = (_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q));
    let eight = |v: __m128i, h: usize| _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)), _mm256_set1_ps(scale[h]), _mm256_set1_ps(less[h]));
    [eight(l, 0), eight(_mm_srli_si128::<8>(l), 0), eight(h, 1), eight(_mm_srli_si128::<8>(h), 1)]
}
/// `rows` for a format of PLAIN.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn plain_rows<const TY: u32, const T: usize>(m: Matrix, kb: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    let sizes = const { mixed::sizes(TY) };
    for r in 0..r1 - r0 {
        let mut a = [[_mm256_setzero_ps(); 2]; T];
        for c in 0..kb * 8 {
            let at = (r0 + r) * kb * 8 + c;
            _mm_prefetch::<_MM_HINT_T0>(m.a.wrapping_add(at * sizes[0] + 512) as _);
            let w = weights::<TY>(m, at);
            for i in 0..T {
                let xp = x.get_unchecked(i).add(c * 32);
                let v = |l: usize| _mm256_loadu_ps(xp.add(l * 8));
                a[i] = [_mm256_fmadd_ps(w[1], v(1), _mm256_fmadd_ps(w[0], v(0), a[i][0])), _mm256_fmadd_ps(w[3], v(3), _mm256_fmadd_ps(w[2], v(2), a[i][1]))];
            }
        }
        for i in 0..T { *y.get_unchecked(i).add(r) = total(a[i]); }
    }
}

/// Rows `r0..r1` of a matrix with `kb` times 256 columns, times T vectors; the results begin with row r0. With any T the bits are the same.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn rows<const TY: u32, const T: usize>(m: Matrix, kb: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    if const { plain(TY) } { return plain_rows::<TY, T>(m, kb, r0, r1, x, y); }
    let (t, mut o) = (tables(), EMPTY);
    let mut at = r0 * kb;
    for r in 0..r1 - r0 {
        let mut a = [[_mm256_setzero_ps(); 2]; T];
        for b in 0..kb {
            let ab = if TY == IQ1_M { 32 } else { 64 };
            _mm_prefetch::<_MM_HINT_T1>(m.a.wrapping_add(at * ab + 1024) as _);
            _mm_prefetch::<_MM_HINT_T1>(m.a.wrapping_add(at * ab + 1088) as _);
            if const { fours(TY) } { _mm_prefetch::<_MM_HINT_T1>(m.b.wrapping_add(at * 32 + 512) as _); }
            if TY == IQ3_S { _mm_prefetch::<_MM_HINT_T1>(m.c.wrapping_add(at * 16 + 256) as _); }
            _mm_prefetch::<_MM_HINT_T1>(m.s.wrapping_add(at * 2 + 32) as _);
            open::<TY>(m, at, &mut o);
            keep(&mut o);
            at += 1;
            for c in 0..8 {
                let mut d = [[_mm256_setzero_ps(); 2]; T];
                let w = block::<TY>(&o, t, c);
                for i in 0..T {
                    let xp = x.get_unchecked(i).add(b * 256 + c * 32);
                    let v = |l: usize| _mm256_loadu_ps(xp.add(l * 8));
                    d[i] = [_mm256_fmadd_ps(w[1], v(1), _mm256_mul_ps(w[0], v(0))), _mm256_fmadd_ps(w[3], v(3), _mm256_mul_ps(w[2], v(2)))];
                }
                let s0 = _mm256_broadcast_ss(o.sc.get_unchecked(c * 2));
                let s1 = if const { two(TY) } { _mm256_broadcast_ss(o.sc.get_unchecked(c * 2 + 1)) } else { s0 };
                for i in 0..T { a[i] = [_mm256_fmadd_ps(d[i][0], s0, a[i][0]), _mm256_fmadd_ps(d[i][1], s1, a[i][1])]; }
            }
        }
        for i in 0..T { *y.get_unchecked(i).add(r) = total(a[i]); }
    }
}
/// R rows of 256 unpacked weights at `w` times T vectors at x + `col`, added to sums[token][row].
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn meet<const R: usize, const T: usize>(w: *const f32, x: *const *const f32, col: usize, sums: *mut __m256, stride: usize) {
    let mut a: [[__m256; R]; T] = std::array::from_fn(|t| std::array::from_fn(|r| _mm256_load_ps(sums.add(t * stride + r) as _)));
    let xs: [*const f32; T] = std::array::from_fn(|t| (*x.add(t)).add(col));
    for k in (0..256).step_by(8) {
        let v: [__m256; R] = std::array::from_fn(|r| _mm256_load_ps(w.add(r * 256 + k)));
        for t in 0..T { let q = _mm256_loadu_ps(xs[t].add(k)); for r in 0..R { a[t][r] = _mm256_fmadd_ps(v[r], q, a[t][r]); } }
    }
    for t in 0..T { for r in 0..R { _mm256_store_ps(sums.add(t * stride + r) as _, a[t][r]); } }
}
/// The same as `rows` for many vectors, for prompts: other last bits, because it adds in another order.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm<const TY: u32>(m: Matrix, kb: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    const Q: usize = 6;
    #[repr(align(64))]
    struct Piece([f32; Q * 256]);
    let (t, mut o, mut piece) = (tables(), EMPTY, Piece([0.0; Q * 256]));
    let (w, n) = (piece.0.as_mut_ptr(), x.len());
    let mut sums = vec![_mm256_setzero_ps(); n * Q];
    for q in (r0..r1).step_by(Q) {
        let have = Q.min(r1 - q); // rows past the last are whatever was there and go nowhere
        sums.fill(_mm256_setzero_ps());
        for b in 0..kb {
            if const { plain(TY) } {
                for r in 0..have { for l in 0..8 { for (i, v) in weights::<TY>(m, ((q + r) * kb + b) * 8 + l).into_iter().enumerate() { _mm256_store_ps(w.add(r * 256 + l * 32 + i * 8), v); } } }
            } else { for r in 0..have {
                open::<TY>(m, (q + r) * kb + b, &mut o);
                keep(&mut o);
                for c in 0..8 { for (l, v) in block::<TY>(&o, t, c).into_iter().enumerate() { _mm256_store_ps(w.add(r * 256 + c * 32 + l * 8), _mm256_mul_ps(v, _mm256_broadcast_ss(o.sc.get_unchecked(c * 2 + l / 2)))); } }
            } }
            for part in 0..have.div_ceil(3) {
                let (w, s) = (w.add(part * 3 * 256), sums.as_mut_ptr().add(part * 3));
                for i in (0..n / 4 * 4).step_by(4) { meet::<3, 4>(w, x.as_ptr().add(i), b * 256, s.add(i * Q), Q); }
                for i in n / 4 * 4..n { meet::<3, 1>(w, x.as_ptr().add(i), b * 256, s.add(i * Q), Q); }
            }
        }
        for (i, y) in y.iter().enumerate() { for r in 0..have { *y.add(q - r0 + r) = total([sums[i * Q + r], _mm256_setzero_ps()]); } }
    }
}

macro_rules! by_type { ($ty:expr, $f:ident $(, $t:literal)? ( $($a:expr),* )) => { match $ty { IQ1_M => $f::<IQ1_M $(, $t)?>($($a),*), IQ2_XXS => $f::<IQ2_XXS $(, $t)?>($($a),*), IQ2_XS => $f::<IQ2_XS $(, $t)?>($($a),*), IQ2_S => $f::<IQ2_S $(, $t)?>($($a),*),
    IQ3_XXS => $f::<IQ3_XXS $(, $t)?>($($a),*), IQ3_S => $f::<IQ3_S $(, $t)?>($($a),*),
    Q2_K => $f::<Q2_K $(, $t)?>($($a),*), Q3_K => $f::<Q3_K $(, $t)?>($($a),*), Q4_K => $f::<Q4_K $(, $t)?>($($a),*), Q5_K => $f::<Q5_K $(, $t)?>($($a),*), Q6_K => $f::<Q6_K $(, $t)?>($($a),*),
    Q8_0 => $f::<Q8_0 $(, $t)?>($($a),*), IQ4_XS => $f::<IQ4_XS $(, $t)?>($($a),*), _ => unreachable!("type {} is not read here", $ty) } } }
/// R rows of 256 unpacked weights at `w` times T vectors at x + `col`, added to sums[token][row], AVX-512.
#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn meet512<const R: usize, const T: usize>(w: *const f32, x: *const *const f32, col: usize, sums: *mut __m512, stride: usize) {
    let mut a: [[__m512; R]; T] = std::array::from_fn(|t| std::array::from_fn(|r| _mm512_load_ps(sums.add(t * stride + r) as _)));
    let xs: [*const f32; T] = std::array::from_fn(|t| (*x.add(t)).add(col));
    for k in (0..256).step_by(16) {
        let v: [__m512; R] = std::array::from_fn(|r| _mm512_load_ps(w.add(r * 256 + k)));
        for t in 0..T { let q = _mm512_loadu_ps(xs[t].add(k)); for r in 0..R { a[t][r] = _mm512_fmadd_ps(v[r], q, a[t][r]); } }
    }
    for t in 0..T { for r in 0..R { _mm512_store_ps(sums.add(t * stride + r) as _, a[t][r]); } }
}
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c")]
unsafe fn gemm512<const TY: u32>(m: Matrix, kb: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    const Q: usize = 6;
    #[repr(align(64))]
    struct Piece([f32; Q * 256]);
    let (t, mut o, mut piece) = (tables(), EMPTY, Piece([0.0; Q * 256]));
    let (w, n) = (piece.0.as_mut_ptr(), x.len());
    thread_local! { static SUMS512: std::cell::RefCell<Vec<__m512>> = const { std::cell::RefCell::new(Vec::new()) }; }
    SUMS512.with(|cell| {
        let mut sums = cell.borrow_mut();
        sums.resize(n * Q, _mm512_setzero_ps());
        for q in (r0..r1).step_by(Q) {
            let have = Q.min(r1 - q);
            sums[..n * Q].fill(_mm512_setzero_ps());
            for b in 0..kb {
                if const { plain(TY) } {
                    for r in 0..have { for l in 0..8 { for (i, v) in weights::<TY>(m, ((q + r) * kb + b) * 8 + l).into_iter().enumerate() { _mm256_store_ps(w.add(r * 256 + l * 32 + i * 8), v); } } }
                } else {
                    for r in 0..have {
                        open::<TY>(m, (q + r) * kb + b, &mut o);
                        keep(&mut o);
                        for c in 0..8 {
                            let s0 = _mm256_broadcast_ss(o.sc.get_unchecked(c * 2));
                            let s1 = if const { two(TY) } { _mm256_broadcast_ss(o.sc.get_unchecked(c * 2 + 1)) } else { s0 };
                            for (l, v) in block::<TY>(&o, t, c).into_iter().enumerate() {
                                _mm256_store_ps(w.add(r * 256 + c * 32 + l * 8), _mm256_mul_ps(v, if l < 2 { s0 } else { s1 }));
                            }
                        }
                    }
                }
                let s = sums.as_mut_ptr();
                if have == Q {
                    for i in (0..n / 4 * 4).step_by(4) { meet512::<6, 4>(w, x.as_ptr().add(i), b * 256, s.add(i * Q), Q); }
                    for i in n / 4 * 4..n { meet512::<6, 1>(w, x.as_ptr().add(i), b * 256, s.add(i * Q), Q); }
                } else {
                    for part in 0..have.div_ceil(3) {
                        let (w, s) = (w.add(part * 3 * 256), s.add(part * 3));
                        for i in (0..n / 4 * 4).step_by(4) { meet512::<3, 4>(w, x.as_ptr().add(i), b * 256, s.add(i * Q), Q); }
                        for i in n / 4 * 4..n { meet512::<3, 1>(w, x.as_ptr().add(i), b * 256, s.add(i * Q), Q); }
                    }
                }
            }
            for (i, y) in y.iter().enumerate() { for r in 0..have { *y.add(q - r0 + r) = _mm512_reduce_add_ps(sums[i * Q + r]); } }
        }
    });
}
/// Piece `q` (128 rows) of a col4-packed IQ3_XXS or IQ3_S second matrix, skipping all-zero 4-column groups.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn col4_piece<const TY: u32>(w: *const u8, x: *const f32, q: usize, out: *mut f32) {
    let is_s = TY == IQ3_S;
    let t = tables();
    let mut nz_g = [0u16; C4_G4];
    let mut n = 0usize;
    let zero = _mm_setzero_ps();
    for g in 0..C4_G4 {
        let v = _mm_loadu_ps(x.add(g * 4));
        let m = _mm_movemask_ps(_mm_cmp_ps::<_CMP_NEQ_OQ>(v, zero));
        if m != 0 { nz_g[n] = ((g as u16) << 4) | (m as u16); n += 1; }
    }
    let a_base = w.add(C4_OFF_A + q * C4_G4 * C4_ROWS);
    let b_base = w.add(C4_OFF_B + q * C4_G4 * 64);
    let n_base = w.add(C4_OFF_N_S + q * C4_G4 * 16);
    let c_base = w.add((if is_s { C4_OFF_C_S } else { C4_OFF_C_XXS }) + q * C4_B32 * 64);
    let s_base = w.add((if is_s { C4_OFF_S_S } else { C4_OFF_S_XXS }) + q * C4_B256 * 256) as *const u16;
    let mut acc = [_mm256_setzero_ps(); 16];
    let sh = _mm256_setr_epi32(31, 27, 23, 19, 15, 11, 7, 3);
    let ms = _mm256_set1_epi32(i32::MIN);
    let mul = _mm256_set1_ps(if is_s { 1.0 } else { 0.25 });
    let mut i = 0usize;
    while i < n {
        let sb = ((nz_g[i] >> 4) as usize) >> 6;
        let mut sb_acc = [_mm256_setzero_ps(); 16];
        while i < n && (((nz_g[i] >> 4) as usize) >> 6) == sb {
            let b32 = ((nz_g[i] >> 4) as usize) >> 3;
            let mut b_acc = [_mm256_setzero_ps(); 16];
            while i < n && (((nz_g[i] >> 4) as usize) >> 3) == b32 {
                let entry = nz_g[i];
                let g = (entry >> 4) as usize;
                let mask = entry & 15;
                i += 1;
                if i + 4 < n {
                    let gn = (nz_g[i + 4] >> 4) as usize;
                    _mm_prefetch::<_MM_HINT_T0>(a_base.add(gn * C4_ROWS) as _);
                    _mm_prefetch::<_MM_HINT_T0>(a_base.add(gn * C4_ROWS + 64) as _);
                    _mm_prefetch::<_MM_HINT_T0>(b_base.add(gn * 64) as _);
                    if is_s { _mm_prefetch::<_MM_HINT_T0>(n_base.add(gn * 16) as _); }
                }
                let ap = a_base.add(g * C4_ROWS);
                let bp = b_base.add(g * 64);
                let np = n_base.add(g * 16);
                let mut mleft = mask;
                while mleft != 0 {
                    let kk = mleft.trailing_zeros() as usize;
                    mleft &= mleft - 1;
                    let lut = if is_s { t.four_col_s[kk].as_ptr() } else { t.four_col_x[kk].as_ptr() };
                    let xvec = _mm256_set1_ps(*x.add(g * 4 + kk));
                    for r8 in 0..16 {
                        let r0 = r8 * 8;
                        let nb = if is_s { *np.add(r8) as usize } else { 0 };
                        let wv = _mm256_setr_ps(
                            *lut.add(*ap.add(r0) as usize | ((nb & 1) << 8)),
                            *lut.add(*ap.add(r0 + 1) as usize | (((nb >> 1) & 1) << 8)),
                            *lut.add(*ap.add(r0 + 2) as usize | (((nb >> 2) & 1) << 8)),
                            *lut.add(*ap.add(r0 + 3) as usize | (((nb >> 3) & 1) << 8)),
                            *lut.add(*ap.add(r0 + 4) as usize | (((nb >> 4) & 1) << 8)),
                            *lut.add(*ap.add(r0 + 5) as usize | (((nb >> 5) & 1) << 8)),
                            *lut.add(*ap.add(r0 + 6) as usize | (((nb >> 6) & 1) << 8)),
                            *lut.add(*ap.add(r0 + 7) as usize | (((nb >> 7) & 1) << 8)),
                        );
                        let s4 = (bp.add(r8 * 4) as *const u32).read_unaligned() >> kk;
                        let sm = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(s4 as i32), sh), ms);
                        let xs = _mm256_xor_ps(xvec, _mm256_castsi256_ps(sm));
                        b_acc[r8] = _mm256_fmadd_ps(wv, xs, b_acc[r8]);
                    }
                }
            }
            let cp = c_base.add(b32 * 64);
            for r8 in 0..16 {
                let b4 = (cp.add(r8 * 4) as *const u32).read_unaligned();
                let wv = _mm256_setr_epi32((b4 & 15) as i32, ((b4 >> 4) & 15) as i32, ((b4 >> 8) & 15) as i32, ((b4 >> 12) & 15) as i32,
                    ((b4 >> 16) & 15) as i32, ((b4 >> 20) & 15) as i32, ((b4 >> 24) & 15) as i32, ((b4 >> 28) & 15) as i32);
                let sc = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_slli_epi32::<1>(wv), _mm256_set1_epi32(1)));
                sb_acc[r8] = _mm256_fmadd_ps(b_acc[r8], sc, sb_acc[r8]);
            }
        }
        let sp = s_base.add(sb * C4_ROWS);
        for r8 in 0..16 {
            let d = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(sp.add(r8 * 8) as _)), mul);
            acc[r8] = _mm256_fmadd_ps(sb_acc[r8], d, acc[r8]);
        }
    }
    for r8 in 0..16 { _mm256_storeu_ps(out.add(q * C4_ROWS + r8 * 8), acc[r8]); }
}

/// Many tokens (prefill) over a col4-packed IQ3_XXS or IQ3_S second matrix.
/// Transposes x once into [I][npad] and unpacks each 32-column x 16-row col4 tile
/// once per block using 4-wide codebook loads + SSE 4x4 transpose, then runs
/// branchless AVX-512 FMAs in 16-token batches.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c")]
unsafe fn col4_gemm512<const TY: u32>(w_base: *const u8, x: &[*const f32], y: &[*mut f32]) {
    let is_s = TY == IQ3_S;
    let (t, n) = (tables(), x.len());
    let npad = n.div_ceil(16) * 16;
    let off_c = if is_s { C4_OFF_C_S } else { C4_OFF_C_XXS };
    let off_s = if is_s { C4_OFF_S_S } else { C4_OFF_S_XXS };
    let mul = _mm512_set1_ps(if is_s { 1.0 } else { 0.25 });
    let one_i = _mm512_set1_epi32(1);
    let sc_sh = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28);
    let mask_f = _mm512_set1_epi32(15);
    let zero = _mm512_setzero_ps();
    let slut: [__m128i; 16] = std::array::from_fn(|sg| _mm_setr_epi32(
        ((sg & 1) as i32) << 31, (((sg >> 1) & 1) as i32) << 31,
        (((sg >> 2) & 1) as i32) << 31, (((sg >> 3) & 1) as i32) << 31,
    ));
    let four_base = if is_s { t.four.as_ptr() } else { t.four.as_ptr().add(X3_AT) };

    thread_local! {
        static XT: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
        static SBA: std::cell::RefCell<Vec<__m512>> = const { std::cell::RefCell::new(Vec::new()) };
        static OUT: std::cell::RefCell<Vec<__m512>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    XT.with(|xtc| SBA.with(|sbac| OUT.with(|outc| {
        let mut xt = xtc.borrow_mut();
        xt.clear();
        xt.resize(I * npad, 0.0);
        for (i, &xp) in x.iter().enumerate() {
            for k in 0..I { *xt.get_unchecked_mut(k * npad + i) = *xp.add(k); }
        }
        let mut sba = sbac.borrow_mut();
        sba.resize(npad * 8, zero);
        let mut out = outc.borrow_mut();
        out.resize(npad * 8, zero);

        for q in 0..C4_PIECES {
            let a_p = w_base.add(C4_OFF_A + q * C4_G4 * C4_ROWS);
            let b_p = w_base.add(C4_OFF_B + q * C4_G4 * 64);
            let n_p = w_base.add(C4_OFF_N_S + q * C4_G4 * 16);
            let c_p = w_base.add(off_c + q * C4_B32 * 64);
            let s_p = w_base.add(off_s + q * C4_B256 * 256) as *const u16;
            out[..npad * 8].fill(zero);
            for sb in 0..C4_B256 {
                sba[..npad * 8].fill(zero);
                for bi in 0..8 {
                    let b32 = sb * 8 + bi;
                    let cp = c_p.add(b32 * 64);
                    for r16 in 0..8 {
                        let ro = r16 * 16;
                        let mut w4 = [zero; 32];
                        for gi in 0..8 {
                            let g = b32 * 8 + gi;
                            let ap = a_p.add(g * C4_ROWS + ro);
                            let bp = b_p.add(g * 64 + r16 * 8);
                            let nb = if is_s { (n_p.add(g * 16 + r16 * 2) as *const u16).read_unaligned() as usize } else { 0 };
                            let mut ccols = [[_mm_setzero_ps(); 4]; 4];
                            for j in 0..4 {
                                let sb2 = (bp.add(j * 2) as *const u16).read_unaligned() as usize;
                                let nj = if is_s { (nb >> (j * 4)) & 15 } else { 0 };
                                let i0 = *ap.add(j * 4) as usize | ((nj & 1) << 8);
                                let i1 = *ap.add(j * 4 + 1) as usize | (((nj >> 1) & 1) << 8);
                                let i2 = *ap.add(j * 4 + 2) as usize | (((nj >> 2) & 1) << 8);
                                let i3 = *ap.add(j * 4 + 3) as usize | (((nj >> 3) & 1) << 8);
                                let mut r0 = _mm_xor_ps(_mm_load_ps((*four_base.add(i0)).as_ptr()), _mm_castsi128_ps(slut[sb2 & 15]));
                                let mut r1 = _mm_xor_ps(_mm_load_ps((*four_base.add(i1)).as_ptr()), _mm_castsi128_ps(slut[(sb2 >> 4) & 15]));
                                let mut r2 = _mm_xor_ps(_mm_load_ps((*four_base.add(i2)).as_ptr()), _mm_castsi128_ps(slut[(sb2 >> 8) & 15]));
                                let mut r3 = _mm_xor_ps(_mm_load_ps((*four_base.add(i3)).as_ptr()), _mm_castsi128_ps(slut[(sb2 >> 12) & 15]));
                                let t0 = _mm_unpacklo_ps(r0, r1); let t2 = _mm_unpacklo_ps(r2, r3);
                                let t1 = _mm_unpackhi_ps(r0, r1); let t3 = _mm_unpackhi_ps(r2, r3);
                                r0 = _mm_movelh_ps(t0, t2); r1 = _mm_movehl_ps(t2, t0);
                                r2 = _mm_movelh_ps(t1, t3); r3 = _mm_movehl_ps(t3, t1);
                                ccols[0][j] = r0; ccols[1][j] = r1; ccols[2][j] = r2; ccols[3][j] = r3;
                            }
                            for kk in 0..4 {
                                let lo = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(ccols[kk][0]), ccols[kk][1]);
                                let hi = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(ccols[kk][2]), ccols[kk][3]);
                                w4[gi * 4 + kk] = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(lo), hi);
                            }
                        }
                        let cpr = cp.add(r16 * 8);
                        let c_lo = (cpr as *const u32).read_unaligned();
                        let c_hi = (cpr.add(4) as *const u32).read_unaligned();
                        let cv = _mm512_inserti32x8::<1>(
                            _mm512_castsi256_si512(_mm256_set1_epi32(c_lo as i32)),
                            _mm256_set1_epi32(c_hi as i32),
                        );
                        let sc = _mm512_cvtepi32_ps(_mm512_or_si512(_mm512_slli_epi32::<1>(_mm512_and_si512(_mm512_srlv_epi32(cv, sc_sh), mask_f)), one_i));
                        for tb in (0..npad).step_by(16) {
                            let mut ba = [zero; 16];
                            for k in 0..32 {
                                let wk = w4[k];
                                let xp = xt.as_ptr().add((b32 * 32 + k) * npad + tb);
                                for tt in 0..16 {
                                    ba[tt] = _mm512_fmadd_ps(wk, _mm512_set1_ps(*xp.add(tt)), ba[tt]);
                                }
                            }
                            for tt in 0..16 {
                                let slot = sba.get_unchecked_mut((tb + tt) * 8 + r16);
                                *slot = _mm512_fmadd_ps(ba[tt], sc, *slot);
                            }
                        }
                    }
                }
                let s0 = s_p.add(sb * C4_ROWS);
                for r16 in 0..8 {
                    let d = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256(s0.add(r16 * 16) as _)), mul);
                    for ti in 0..n {
                        let slot = out.get_unchecked_mut(ti * 8 + r16);
                        *slot = _mm512_fmadd_ps(*sba.get_unchecked(ti * 8 + r16), d, *slot);
                    }
                }
            }
            for ti in 0..n {
                for r16 in 0..8 {
                    _mm512_storeu_ps(y.get_unchecked(ti).add(q * C4_ROWS + r16 * 16), *out.get_unchecked(ti * 8 + r16));
                }
            }
        }
    })));
}

/// Rows of a matrix of type `ty` (IQ1_S counts as IQ1_M) with `k` columns times each x, a few tokens at a time. A token's bits do not depend on the others.
pub unsafe fn few(ty: u32, m: Matrix, k: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    for (x, y) in x.chunks(4).zip(y.chunks(4)) {
        match x.len() { 1 => by_type!(ty, rows, 1(m, k / 256, r0, r1, x, y)), 2 => by_type!(ty, rows, 2(m, k / 256, r0, r1, x, y)), 3 => by_type!(ty, rows, 3(m, k / 256, r0, r1, x, y)), _ => by_type!(ty, rows, 4(m, k / 256, r0, r1, x, y)) }
    }
}
pub unsafe fn many(ty: u32, m: Matrix, k: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    if wide() { by_type!(ty, gemm512(m, k / 256, r0, r1, x, y)) } else { by_type!(ty, gemm(m, k / 256, r0, r1, x, y)) }
}

/// A random matrix as a file has it, and its weights: for tests.
pub fn made_up(ty: u32, next: &mut impl FnMut() -> u32) -> (Vec<u8>, Vec<f64>) {
    if ty == MXFP4 { let (b, v) = super::any::random(ty, N, &mut || next() as u64); return (b, v.into_iter().map(|v| v as f64).collect()); }
    let file: Vec<u8> = (0..N / 256).flat_map(|_| mixed::made_up(ty, next)).collect();
    let w = file.chunks_exact(mixed::bytes(ty)).flat_map(|b| mixed::weights(ty, b)).collect();
    (file, w)
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::deepseek::raw::tests::dice;
    /// An expert of random weights in i-quants, and its two matrices, row after row.
    pub fn made_up_expert(k: usize, next: &mut impl FnMut() -> u32) -> (Vec<u8>, [Vec<f64>; 2]) {
        let (mut e, mut w) = (vec![0u8; used(k) + 4096], [vec![], vec![]]);
        for (i, (ty, at)) in [(types(k)[0], 0), (types(k)[1], second_at(k))].into_iter().enumerate() {
            let file;
            (file, w[i]) = made_up(ty, next);
            // third by third: the same bytes
            let mut thirds = vec![0u8; used(k) + 4096];
            unsafe { pack(i, ty, &file, e.as_mut_ptr().add(at), 0..3); for j in 0..3 { pack(i, ty, &file[file.len() / 3 * j..][..file.len() / 3], thirds.as_mut_ptr().add(at), j..j + 1); } }
            let end = if i == 0 { second_at(k) } else { used(k) };
            assert!(e[at..end] == thirds[at..end], "type {ty} in thirds");
        }
        (e, w)
    }
    #[test] fn i_quants_against_the_formula() {
        let mut next = dice(4);
        for (up, down) in [(IQ3_S, IQ3_XXS), (IQ3_XXS, IQ2_S), (IQ2_XXS, IQ3_S), (IQ2_S, IQ2_XS), (IQ2_XS, IQ1_M), (IQ1_M, IQ2_XXS), (IQ1_S, IQ3_S),
            (IQ1_S, Q2_K), (Q2_K, IQ2_XXS), (Q3_K, Q3_K), (Q3_K, Q4_K), (Q4_K, Q5_K), (Q5_K, Q6_K), (Q6_K, IQ4_XS), (IQ4_XS, Q8_0), (Q8_0, MXFP4), (MXFP4, IQ3_S), (IQ3_XXS, MXFP4), (MXFP4, Q2_K)] {
            let k = kind([up, down]).unwrap();
            let (b, [w1, w2]) = made_up_expert(k, &mut next);
            let e = b.as_ptr();
            assert!(is(k) && k < 4096);
            let xs: Vec<Vec<f32>> = (0..9).map(|_| (0..L).map(|_| ((next() % 2001) as f32 / 1000.0 - 1.0) * 20.0).collect()).collect();
            let from: Vec<_> = xs.iter().map(|x| x.as_ptr()).collect();
            let mut out = vec![vec![0f32; L]; 9];
            unsafe { expert(e, k, &from, &out.iter_mut().map(|o| o.as_mut_ptr()).collect::<Vec<_>>(), &mut vec![]) };
            for t in [0, 8] {
                let mid: Vec<f64> = (0..I).map(|r| { let v: f64 = w1[r * L..(r + 1) * L].iter().zip(&xs[t]).map(|(w, x)| w * *x as f64).sum(); if v > 0.0 { (16.0 * (v / 16.0).tanh()).powi(2) } else { 0.0 } }).collect();
                let want: Vec<f64> = (0..L).map(|r| w2[r * I..(r + 1) * I].iter().zip(&mid).map(|(w, m)| w * m).sum()).collect();
                let top = want.iter().fold(0f64, |a, b| a.max(b.abs()));
                for r in 0..L { assert!(top > 1e-3 && (want[r] - out[t][r] as f64).abs() < top * 4e-6, "{k:?}, {r}: {} instead of {}", out[t][r], want[r]); }
            }
            // in pieces, as while writing: alone or with others the bits are the same
            let run = |ts: std::ops::Range<usize>| unsafe {
                let (mut m, mut o) = (vec![vec![0f32; I]; ts.len()], vec![vec![0f32; L]; ts.len()]);
                let (mp, op): (Vec<_>, Vec<_>) = (m.iter_mut().map(|m| m.as_mut_ptr()).collect(), o.iter_mut().map(|o| o.as_mut_ptr()).collect());
                for q in 0..16 { first(e, k, &from[ts.clone()], q * I / 16, (q + 1) * I / 16, &mp); }
                let mp: Vec<_> = mp.iter().map(|&m| m as *const f32).collect();
                for q in 0..pieces(k) { second(e, k, &mp, q, &op); }
                o
            };
            let (all, one) = (run(0..8), run(2..3));
            assert!(all[2].iter().zip(&one[0]).all(|(a, b)| a.to_bits() == b.to_bits()), "{k:?}: a token alone comes out differently");
            let top = out[2].iter().fold(0f32, |a, b| a.max(b.abs()));
            assert!(one[0].iter().zip(&out[2]).all(|(a, b)| (a - b).abs() < top * 4e-6));
        }
    }

    /// The AVX-512 second layer must not fault when the expert does not
    /// start on a 16/64-byte boundary: the weights lie in a byte buffer
    /// whose address carries no alignment guarantee, and the aligned
    /// loads in `avx512::layer2` fault on a misaligned base.
    #[test] fn expert_at_an_unaligned_address() {
        if !wide() { return; }
        let mut next = dice(6);
        let k = kind([IQ3_S, MXFP4]).unwrap();
        let mut e = vec![0u8; used(k) + 4096 + 1];
        let base = unsafe { e.as_mut_ptr().add(1) };
        let mut w = [vec![], vec![]];
        for (i, (ty, at)) in [(types(k)[0], 0), (types(k)[1], second_at(k))].into_iter().enumerate() {
            let (file, weights) = made_up(ty, &mut next);
            unsafe { pack(i, ty, &file, base.add(at), 0..3) };
            w[i] = weights;
        }
        let e = base as *const u8;
        assert_ne!(e as usize % 16, 0, "test needs a misaligned base");
        let xs: Vec<Vec<f32>> = (0..2).map(|_| (0..L).map(|_| ((next() % 2001) as f32 / 1000.0 - 1.0) * 20.0).collect()).collect();
        let from: Vec<_> = xs.iter().map(|x| x.as_ptr()).collect();
        let mut out = vec![vec![0f32; L]; 2];
        unsafe { expert(e, k, &from, &out.iter_mut().map(|o| o.as_mut_ptr()).collect::<Vec<_>>(), &mut vec![]) };
        for t in 0..2 {
            let mid: Vec<f64> = (0..I).map(|r| { let v: f64 = w[0][r * L..(r + 1) * L].iter().zip(&xs[t]).map(|(w, x)| w * *x as f64).sum(); if v > 0.0 { (16.0 * (v / 16.0).tanh()).powi(2) } else { 0.0 } }).collect();
            let want: Vec<f64> = (0..L).map(|r| w[1][r * I..(r + 1) * I].iter().zip(&mid).map(|(w, m)| w * m).sum()).collect();
            let top = want.iter().fold(0f64, |a, b| a.max(b.abs()));
            for r in 0..L { assert!(top > 1e-3 && (want[r] - out[t][r] as f64).abs() < top * 4e-6, "t {t}, r {r}: {} instead of {}", out[t][r], want[r]); }
        }
    }
    /// Second matrices with as many zeros at the input as the model has, or none, or nothing else: the sums, and that a token's bits are its own.
    #[test] fn second_matrices() {
        let mut next = dice(6);
        for ty in [IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M] {
            let k = kind([MXFP4, ty]).unwrap();
            let (b, [_, w]) = made_up_expert(k, &mut next);
            // of 100 numbers so many are not zero
            let xs: Vec<Vec<f32>> = [15, 15, 100, 0, 3, 15, 50, 15].iter().map(|&n| (0..I).map(|_| { let v = next(); if v % 100 < n { (v / 100 % 1000) as f32 / 37.0 } else { 0.0 } }).collect()).collect();
            let run = |ts: std::ops::Range<usize>| {
                let mut o = vec![vec![7f32; L]; ts.len()];
                let (x, y): (Vec<_>, Vec<_>) = (xs[ts].iter().map(|x| x.as_ptr()).collect(), o.iter_mut().map(|o| o.as_mut_ptr()).collect());
                for q in 0..pieces(k) { unsafe { second(b.as_ptr(), k, &x, q, &y) }; }
                o
            };
            let all = run(0..8);
            for t in 0..8 {
                assert!(run(t..t + 1)[0].iter().zip(&all[t]).all(|(a, b)| a.to_bits() == b.to_bits()), "type {ty}: token {t} alone comes out differently");
                let want: Vec<f64> = (0..L).map(|r| w[r * I..(r + 1) * I].iter().zip(&xs[t]).map(|(w, x)| w * *x as f64).sum()).collect();
                let top = want.iter().fold(0f64, |a, b| a.max(b.abs()));
                for r in 0..L { assert!((want[r] - all[t][r] as f64).abs() <= top * 2e-6, "type {ty}, token {t}, row {r}: {} instead of {}", all[t][r], want[r]); }
            }
        }
    }
    /// The whole pool with experts from RAM, 15% of the inputs of the second matrix not zero; every way in turns. `at once`: experts that a
    /// layer misses, `rows`: how many of the second matrix make a job. `cargo test --release ram_speed -- --ignored --nocapture`.
    #[test] #[ignore] fn ram_speed() {
        use std::sync::atomic::{AtomicU32, Ordering::*};
        let pool = crate::cpu::Pool::new(crate::cpu::cores().len().clamp(1, 16));
        pool.hot(true);
        let mut next = dice(8);
        let x: Vec<f32> = (0..L).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
        let mid: Vec<f32> = (0..I).map(|_| { let v = next(); if v % 100 < 15 { (v / 100 % 1000) as f32 / 37.0 } else { 0.0 } }).collect();
        for ty in [[MXFP4, MXFP4], [IQ3_S, IQ3_XXS], [IQ3_S, IQ3_S], [IQ3_S, IQ2_S]] {
            let k = kind(ty).unwrap();
            let (one, _) = made_up_expert(k, &mut next);
            let (slot, own) = (used(k).next_multiple_of(4096), ty == [MXFP4; 2]);
            let all = (1usize << 30) / slot;
            let l = std::alloc::Layout::from_size_align(all * slot, 4096).unwrap();
            let mem = unsafe { std::alloc::alloc(l) } as usize;
            pool.run(all, &|j| unsafe { std::ptr::copy_nonoverlapping(one.as_ptr(), (mem + j * slot) as *mut u8, used(k)) });
            let mut at = 0;
            let mut run = |what: usize, n: usize, rows: usize| { // what: 1 first matrix, 2 second
                const E: usize = 4;
                let (mut m, mut o) = (vec![0f32; E * I], vec![0f32; E * L]);
                let (mp, op) = (m.as_mut_ptr() as usize, o.as_mut_ptr() as usize);
                let did: [AtomicU32; E] = std::array::from_fn(|_| AtomicU32::new(0));
                let e: [usize; E] = std::array::from_fn(|i| mem + (at + i * 7) * 97 % all * slot);
                at += E * 7 + 1;
                let (parts, pieces) = (if what & 1 != 0 { 16 } else { 0 }, if what & 2 != 0 { L / rows } else { 0 });
                let t = std::time::Instant::now();
                pool.run(n * (parts + pieces), &|j| unsafe {
                    if j < n * parts {
                        let (i, q) = (j / parts, j % parts);
                        let to = (mp as *mut f32).add(i * I);
                        if own { experts::layer1(e[i] as _, x.as_ptr(), q * I / parts, (q + 1) * I / parts, to) } else { first(e[i] as _, k, &[x.as_ptr()], q * I / parts, (q + 1) * I / parts, &[to]) }
                        did[i].fetch_add(1, Release);
                    } else {
                        let (i, q) = ((j - n * parts) / pieces, (j - n * parts) % pieces);
                        while did[i].load(Acquire) < parts as u32 { std::hint::spin_loop(); }
                        let (x, to) = ([mid.as_ptr()], (op as *mut f32).add(i * L));
                        if own { return experts::layer2(e[i] as _, x[0], q, to); }
                        if layout(k) == Layout::Col4 { return second(e[i] as _, k, &x, q, &[to]); }
                        let (ty, m) = part(e[i] as _, k, 1);
                        few(ty, Matrix::new(ty, m, N), I, q * rows, (q + 1) * rows, &x, &[to.add(q * rows)]);
                    }
                });
                t.elapsed().as_secs_f64() * 1e6 / n as f64
            };
            for n in 1..4 { for rows in [128, 64, 32] {
                if (own || layout(k) == Layout::Col4) && rows != experts::ROWS { continue; }
                let ways = [1, 2, 3];
                let mut us = ways.map(|_| vec![]);
                for _ in 0..300 { for (w, us) in ways.iter().zip(&mut us) { us.push(run(*w, n, rows)); } }
                let m = us.map(|mut v| { v.sort_by(f64::total_cmp); v[v.len() / 2] });
                println!("types {ty:?}, {n} at once, {rows:3} rows: us per expert: first {:.0}, second {:.0}, both {:.0}", m[0], m[1], m[2]);
            } }
            unsafe { std::alloc::dealloc(mem as *mut u8, l) };
        }
        pool.hot(false);
    }
    /// What one core can do with weights from its own cache: `cargo test --release nemochonk::iq::tests::speed -- --ignored --nocapture`.
    #[test] #[ignore] fn speed() {
        crate::cpu::pin(2);
        let mut next = dice(5);
        for ty in [IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M].into_iter().chain(PLAIN) { for kb in [3usize, 16] {
            let n = 768 / kb;
            let file: Vec<u8> = (0..n * kb).flat_map(|_| mixed::made_up(ty, &mut next)).collect();
            let mut m = vec![0u8; mixed::size(ty, n * kb * 256) + 4096];
            let at = mixed::places(ty, n * kb * 256);
            for (i, b) in file.chunks_exact(mixed::bytes(ty)).enumerate() { unsafe { mixed::store(ty, &mixed::read(ty, b), std::array::from_fn(|j| m.as_mut_ptr().add(at[j])), i, |c| i * 8 + c) }; }
            let m = unsafe { Matrix::new(ty, m.as_ptr(), n * kb * 256) };
            let xs: Vec<Vec<f32>> = (0..32).map(|_| (0..kb * 256).map(|_| (next() % 20001) as f32 / 1000.0 - 10.0).collect()).collect();
            let mut y = vec![vec![0f32; n]; 32];
            let mut time = |t: usize| {
                let (x, y): (Vec<_>, Vec<_>) = (0..t).map(|i| (xs[i].as_ptr(), y[i].as_mut_ptr())).unzip();
                (0..300).map(|_| { let s = std::time::Instant::now(); unsafe { if t > 4 { many(ty, m, kb * 256, 0, n, &x, &y) } else { few(ty, m, kb * 256, 0, n, &x, &y) } }; s.elapsed().as_secs_f64() }).fold(1.0, f64::min) * 1e9 / (n * kb) as f64
            };
            println!("type {ty}, {kb:2} blocks per row: ns per 256 weights: 1 token {:.1}, 2 {:.1}, 4 {:.1}, 32 {:.1}", time(1), time(2), time(4), time(32));
        } }
    }
}
