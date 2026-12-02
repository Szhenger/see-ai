#ifndef SEEML_RUNTIME_EXECUTOR_KERNEL_POLICY_H_
#define SEEML_RUNTIME_EXECUTOR_KERNEL_POLICY_H_

#include <cmath>
#include <cstddef>

#include "source/plan/schema.h"  // kDefaultGemmPanelFloats

// =============================================================================
// Shared execution policy for the kernel family units (gemm / elementwise /
// activation / normalization / loss / optimizer).
//
// Parallel decomposition: every kernel splits its output across ParallelFor
// chunks whose boundaries are a pure function of the problem shape — never
// of the thread count — and each chunk writes only its own slice (or its own
// partial-reduction slot). Consequences, by construction:
//   - no data races: every output element has exactly one writer;
//   - bitwise determinism: per-element arithmetic order is that of the
//     serial loop within a chunk, and reductions combine per-chunk partials
//     in chunk order, so any thread count computes identical bits.
//
// Aliasing: no kernel is ever invoked with overlapping source/destination
// buffers (the compiler's arena allocator guarantees it), so
// SEEML_RESTRICT-qualified pointers let the inner loops vectorize without
// runtime alias checks.
// =============================================================================

#if defined(_MSC_VER)
#define SEEML_RESTRICT __restrict
#else
#define SEEML_RESTRICT __restrict__
#endif

namespace seeml::update_rt::kernels {

// Minimum inner-loop iterations per chunk for cheap (add/mul-class) bodies
// and for transcendental (exp/tanh/sqrt-class) bodies, so small tensors
// (LoRA adapters, loss scalars) never leave the calling thread.
inline constexpr size_t kGrainCheap = 32768;
inline constexpr size_t kGrainMath = 4096;

// Rows per chunk for a kernel whose per-row cost is `per_row` operations.
inline size_t RowGrain(size_t per_row, size_t budget) {
  return per_row == 0 ? budget : (budget / per_row > 0 ? budget / per_row : 1);
}

inline size_t MinZ(size_t a, size_t b) { return a < b ? a : b; }

// --- GEMM cache tiles --------------------------------------------------------
// The blocked CPU GEMM cores walk K in tiles of `k` and N in tiles of `n`
// (gemm.cc). The geometry is a throughput knob only, never a bit: the N
// tile picks traversal order, not reduction grouping, and the K tile keeps
// the 4-wide unroll groups aligned as long as it stays a multiple of the
// unroll width — which the validator proves on the plan header before any
// kernel runs, and the compiled-in default asserts below. The compiler
// decides the geometry (a measured, host-keyed kernel-policy table via
// tool/autotune.py, or the defaults here) and writes it into the plan
// header (schema.h, v11); zero there selects these defaults, which a
// package's build.sh may still override with -DSEEML_GEMM_TILE_K/N.
#ifndef SEEML_GEMM_TILE_K
#define SEEML_GEMM_TILE_K 64
#endif
#ifndef SEEML_GEMM_TILE_N
#define SEEML_GEMM_TILE_N 256
#endif
static_assert(SEEML_GEMM_TILE_K > 0 && SEEML_GEMM_TILE_K % 4 == 0,
              "the K tile must be a positive multiple of the 4-wide unroll "
              "so reduction grouping — and therefore every bit of every "
              "result — is independent of the tiling");
static_assert(SEEML_GEMM_TILE_N > 0, "the N tile must be positive");

struct GemmTiles {
  size_t k = SEEML_GEMM_TILE_K;
  size_t n = SEEML_GEMM_TILE_N;
  bool operator==(const GemmTiles&) const = default;
};
inline constexpr GemmTiles kDefaultGemmTiles{};

// The transposed product's K tiling (gemm.cc, BlockedNTKTiled). GemmNT is a
// dot-product form: without tiling over K, every output streams one whole
// A row against one whole B row, and at a vocabulary-wide inner dimension
// (Qwen2.5-0.5B's head input gradient, K = 151,936: 600 KB a row) the
// product ran at 75 GFLOP/s where the other forms ran at 230-290, and
// gained 1.9x from ten threads where they gained 5-6x (measured
// 2026-12-02). With `k` columns of K handled at a time for a block of rows
// and `cols` outputs, a B slab is read once per row block, not once per
// row pair.
//
// A traversal, never a bit: each output's eight lane accumulators persist
// across the tiles, so lane l still takes every k = l (mod 8) in
// increasing k, the K % 8 tail still follows the last full block, and the
// lanes still combine once, in lane order. `k` must be a multiple of the
// lane count for that to hold (NtKTilesValid). Products with K below
// `min_k` keep the untiled core, which is the same arithmetic.
//
// The defaults are a sweep on one Apple M5 (512 x 896 outputs, ten threads,
// 2026-12-02, on battery, ratios against the untiled core). f32 B: 0.8-0.97x
// at K = 4,864, 0.9-1.02x at 8,192, 1.4x at 16,384, 1.9x at 32,768, 2.0x at
// 49,152 and 2.8-2.9x at 151,936 (73 -> 211 GFLOP/s), with tiles of 256 to
// 2,048 within a few percent of each other and 4,096 clearly worse. int8 B
// (rows a quarter the size, so less to gain): 1.03x at 16,384, 1.07x at
// 49,152, 1.3-1.5x at 151,936. The threshold is where no form loses.
//
// A process-wide policy, not a plan field: the result cannot depend on it.
struct NtKTiles {
  size_t k = 1024;       // K columns per tile; a multiple of 8
  size_t cols = 64;      // output columns per accumulator block
  size_t rows = 64;      // output rows per accumulator block
  size_t min_k = 16384;  // tile only at or above this inner dimension
  bool operator==(const NtKTiles&) const = default;
};
inline constexpr NtKTiles kDefaultNtKTiles{};
// The NT cores' lane count, the unit a K tile is a whole number of (gemm.cc
// asserts its kNtLanes is this).
inline constexpr size_t kNtKTileUnit = 8;
constexpr bool NtKTilesValid(const NtKTiles& t) {
  return t.k > 0 && t.k % kNtKTileUnit == 0 && t.cols > 0 && t.rows > 0;
}
static_assert(NtKTilesValid(kDefaultNtKTiles),
              "the default K tile must be a positive multiple of the NT lane "
              "count: an invalid default silently keeps the untiled core");
/// Whether an NT product of inner dimension K takes the K-tiled core: the
/// one rule of every storage form.
constexpr bool TilesNtOverK(size_t K, const NtKTiles& t) {
  return K >= t.min_k && NtKTilesValid(t);
}

/// Whether a tile pair is one the kernels accept (the header contract).
inline bool GemmTilesValid(const GemmTiles& t) {
  return t.k > 0 && t.k % 4 == 0 && t.n > 0;
}

// The packed B panel of the blocked NN core (gemm.cc): a fixed local
// buffer the active tile is copied — and, for int8 / bf16 weights, widened
// — into, once per tile. 32 KiB by default: within any thread stack the
// runtime targets, and measured flat in throughput against 64 KiB. A
// smaller-stack target may shrink it (-DSEEML_GEMM_PANEL_FLOATS=...); like
// the tiles, it is traversal only, never bits.
#ifndef SEEML_GEMM_PANEL_FLOATS
#define SEEML_GEMM_PANEL_FLOATS seeml::update::kDefaultGemmPanelFloats
#endif
inline constexpr size_t kGemmPanelFloats = SEEML_GEMM_PANEL_FLOATS;
static_assert(kGemmPanelFloats >= 4,
              "the packed B panel must hold at least one k-quad column");

/// The tile geometry the NN core actually walks for a header's tiles: K
/// shrunk to a multiple of the quad that fits the panel (quads stay
/// aligned to k = 0), then N to what is left. A pure function of the
/// tiles — what seeml-bench records as the effective geometry and what the
/// compiler's analytic model (SuggestGemmTiling) is derived against.
inline GemmTiles FitToPanel(const GemmTiles& tiles) {
  GemmTiles fit;
  fit.k = MinZ(tiles.k, kGemmPanelFloats / 4 * 4) / 4 * 4;
  fit.n = MinZ(tiles.n, kGemmPanelFloats / fit.k);
  return fit;
}

/// Everything a backend may be told about how to run a plan's kernels
/// beyond the instruction stream itself. Set by the engine from the plan
/// header after Bind (ExecutorBackend::Configure).
struct KernelPolicy {
  GemmTiles gemm_tiles = kDefaultGemmTiles;
};

// --- Activation expressions --------------------------------------------------
// One definition each, shared by the standalone activation kernels and the
// fused GEMM epilogues. Sharing the expression (not just the formula) is
// what makes fusion bitwise-neutral: a fused chain evaluates exactly the
// floats the unfused instruction sequence would.

inline float SigmoidExpr(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// gelu(x) = 0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³))) — the tanh
// approximation.
inline constexpr float kGeluC = 0.7978845608028654f;  // √(2/π)
inline constexpr float kGeluA = 0.044715f;

// `x <= 0 ? 0 : x`, not `x > 0 ? x : 0`: the same bits for every number
// (-0 included: +0), and a NaN — which fails either comparison — stays a
// NaN instead of becoming a dead zero the finite-loss guard never sees
// (review 2026-11-25). ReluBwd keys on the same comparison.
inline float ReluExpr(float x) { return x <= 0.0f ? 0.0f : x; }

inline float GeluExpr(float x) {
  const float t = std::tanh(kGeluC * (x + kGeluA * x * x * x));
  return 0.5f * x * (1.0f + t);
}

inline float SiluExpr(float x) { return x * SigmoidExpr(x); }

}  // namespace seeml::update_rt::kernels

#endif  // SEEML_RUNTIME_EXECUTOR_KERNEL_POLICY_H_
