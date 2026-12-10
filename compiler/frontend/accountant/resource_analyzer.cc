#include "compiler/frontend/accountant/resource_analyzer.h"

#include "source/contract/bounds.h"
#include "source/platform/memory.h"
#include "source/plan/instruction.h"

#include <algorithm>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#else
#include <unistd.h>
#endif

#include "compiler/diagnostics/tokenizing/error.h"
#include "compiler/frontend/topology/sema.h"

namespace seeml::update {

namespace {

// SatAdd / SatMul: the shared saturating helpers (source/contract/bounds.h).

std::string FormatMiB(uint64_t bytes) {
  // Round up without the additive form: bytes near UINT64_MAX (exactly what
  // SatAdd/SatMul saturate to) would wrap and print "0 MiB".
  const uint64_t whole = bytes >> 20;
  const uint64_t frac = bytes & ((uint64_t{1} << 20) - 1);
  return std::to_string(whole + (frac != 0 ? 1 : 0)) + " MiB";
}

}  // namespace

uint64_t TrainingFootprint::total_bytes() const {
  return SatAdd(SatAdd(SatAdd(weight_bytes, activation_bytes), delta_bytes),
                probs_cache_bytes);
}

TrainingFootprint& TrainingFootprint::operator+=(const TrainingFootprint& o) {
  weight_bytes = SatAdd(weight_bytes, o.weight_bytes);
  activation_bytes = SatAdd(activation_bytes, o.activation_bytes);
  delta_bytes = SatAdd(delta_bytes, o.delta_bytes);
  probs_cache_bytes = SatAdd(probs_cache_bytes, o.probs_cache_bytes);
  attention_stats_bytes =
      SatAdd(attention_stats_bytes, o.attention_stats_bytes);
  unread_cache_bytes = SatAdd(unread_cache_bytes, o.unread_cache_bytes);
  return *this;
}

namespace {

// The LoRA grafter's eligibility rule is topology's one reading of it
// (sema::AdaptedWeights); the delta estimate and the activation bound
// below both turn on which products the grafter will adapt.
using sema::AdaptedWeights;

/// The state of the estimators' walk (EstimateFootprintImpl): the model, the
/// footprint so far, and what the shape rules and the backward's reads have
/// established about each value.
struct FootprintWalk {
  const SmfModel& model;
  const bool sum_activations;
  const bool tiled;  // the attention family the peak walk charges
  const uint64_t rows;
  TrainingFootprint fp{};
  uint64_t peak_activation = 0;
  std::unordered_map<std::string_view, const SmfTensor*> tensors{};
  std::unordered_map<std::string_view, uint64_t> width{};
  std::unordered_map<std::string_view, uint64_t> row_count{};
  std::unordered_set<std::string_view> needs_grad{}, read{}, recomputable{};

  void Charge(uint64_t term) {
    if (sum_activations)
      fp.activation_bytes = SatAdd(fp.activation_bytes, term);
    else
      peak_activation = std::max(peak_activation, term);
  }
  bool IsConst(std::string_view name) const {
    auto it = tensors.find(name);
    return it != tensors.end() && it->second->is_const;
  }
  bool Grad(std::string_view name) const { return needs_grad.contains(name); }
  bool KeptAnyway(std::string_view name) const {
    return read.contains(name) || recomputable.contains(name) ||
           IsConst(name) || name == model.input_name;
  }

  void SeedTensors();
  void MarkBackwardReads(const std::unordered_set<std::string_view>& adapted);
  void ChargeSideCaches(const SmfOp& op, uint64_t r, bool backward_runs);
  void WalkForward();
};

void FootprintWalk::SeedTensors() {
  // Frozen weights: one resident copy of each constant some op names.
  // Rodata packs those and no others, so a constant nothing reads is in
  // neither the plan nor the bound.
  // Track each tensor's last dimension as its "width" to seed propagation;
  // the reader has already validated dims, so widths are positive (or the
  // dynamic batch dim, which never appears last).
  std::unordered_set<std::string_view> named;
  for (const SmfOp& op : model.ops)
    named.insert(op.inputs.begin(), op.inputs.end());
  tensors.reserve(model.tensors.size());
  for (const SmfTensor& t : model.tensors) {
    tensors[t.name] = &t;
    if (t.is_const && named.contains(t.name))
      fp.weight_bytes = SatAdd(fp.weight_bytes, t.byte_size);
    if (!t.dims.empty() && t.dims.back() > 0)
      width[t.name] = static_cast<uint64_t>(t.dims.back());
    // Row seed: a constant tensor keeps its declared row count (the parser
    // sizes a MatMul from its actual LHS, which may be a const with rows !=
    // batch); anything else is served at the compiled batch. Over-counting
    // rows would break the lower-bound guarantee rejections rely on.
    row_count[t.name] = t.is_const
                            ? (t.dims.size() >= 2 && t.dims.front() > 0
                                   ? static_cast<uint64_t>(t.dims.front())
                                   : 1)
                            : rows;
  }
}

/// The training walk charges a forward value only where the backward
/// reads it, and the VJP rules (analysis/calculus/autodiff.cc) say where:
/// an adapted MatMul's activation input (dA = Xᵀ·dt, emitted for every
/// trainable adapter), each operand of an activation-by-activation
/// product for the other's adjoint, attention's V where Q or K is
/// differentiated and its Q or K for the other's adjoint, the input of a
/// norm or activation function and each factor of an elementwise product
/// where the other side is differentiated — and the model output the loss
/// differentiates. A residual add, a bias add and a rotation read nothing
/// of their forward (their adjoint is the incoming one, reduced or
/// rotated), so their inputs die in the forward. Whether a rule is
/// emitted at all follows needs_grad forward from the adapted products,
/// as autodiff propagates it. Every value charged is alive when the
/// backward begins, which is what makes the sum a lower bound on the
/// arena. `recomputable` marks the charged values rematerialization
/// rebuilds there instead of keeping — a norm's, an activation function's,
/// a product's or the embedding gather's output whose operands the
/// backward holds anyway (read, pinned IO, rodata, or recomputable
/// themselves: the pass's own rule, that a recompute may keep nothing new).
void FootprintWalk::MarkBackwardReads(
    const std::unordered_set<std::string_view>& adapted) {
  for (const SmfOp& op : model.ops) {
    bool out_grad = false;
    for (const std::string& in : op.inputs) out_grad = out_grad || Grad(in);
    const bool matmul = op.kind == SmfOpKind::kMatMul && op.inputs.size() == 2;
    const bool adapted_weight = matmul && adapted.contains(op.inputs[1]);
    out_grad = out_grad || adapted_weight;
    switch (op.kind) {
      case SmfOpKind::kMatMul:
        if (!matmul) break;
        if (adapted_weight || (!IsConst(op.inputs[1]) && Grad(op.inputs[1])))
          read.insert(op.inputs[0]);
        if (!IsConst(op.inputs[1]) && Grad(op.inputs[0]))
          read.insert(op.inputs[1]);
        break;
      case SmfOpKind::kAttention:
        if (op.inputs.size() != 3) break;
        if (Grad(op.inputs[0]) || Grad(op.inputs[1])) read.insert(op.inputs[2]);
        if (Grad(op.inputs[0])) read.insert(op.inputs[1]);
        if (Grad(op.inputs[1])) read.insert(op.inputs[0]);
        break;
      case SmfOpKind::kLayerNorm:
      case SmfOpKind::kRmsNorm:
      case SmfOpKind::kRelu:
      case SmfOpKind::kGelu:
      case SmfOpKind::kSilu:
        if (!op.inputs.empty() && Grad(op.inputs[0])) read.insert(op.inputs[0]);
        break;
      case SmfOpKind::kMul:
        if (op.inputs.size() != 2) break;
        if (Grad(op.inputs[1])) read.insert(op.inputs[0]);
        if (Grad(op.inputs[0])) read.insert(op.inputs[1]);
        break;
      default:  // kAdd, kAddBias, kRope, kEmbedding: nothing of the forward
        break;
    }
    if (out_grad) needs_grad.insert(op.output);
  }
  read.insert(model.output_name);
}

/// What an op keeps beside its output: the norms' row statistics, and
/// attention's probability cache.
void FootprintWalk::ChargeSideCaches(const SmfOp& op, uint64_t r,
                                     bool backward_runs) {
  // LayerNorm additionally caches per-row mean/rstd for the backward
  // kernel (two f32 per row); RMSNorm caches rstd (one).
  if (op.kind == SmfOpKind::kLayerNorm && backward_runs)
    Charge(SatMul(2 * sizeof(float), r));
  if (op.kind == SmfOpKind::kRmsNorm && backward_runs)
    Charge(SatMul(sizeof(float), r));
  // Attention caches the probability matrix P[B,H,S,S] — flattened
  // [rows * heads, seq_len] — for the backward primitives; usually
  // the dominant transformer activation. heads/seq_len of zero mean
  // an invalid model the parser will reject; contribute nothing here
  // so the estimate stays a lower bound.
  // The tiled family holds kAttnStatsWidth floats per query row in its
  // place. Where the backward reads the cache, the training footprint
  // counts each on its own, for the compiler to decide between. Where
  // none does — a frozen forward, or an attention no gradient reaches —
  // it dies at the op: the peak walk charges the one its family holds as
  // an activation, and the caches are summed apart, for that decision.
  if (op.kind == SmfOpKind::kAttention && op.attr0 > 0 && model.seq_len > 0) {
    const uint64_t rows_heads = SatMul(r, op.attr0);
    const uint64_t cache =
        SatMul(SatMul(rows_heads, model.seq_len), sizeof(float));
    const uint64_t stats =
        SatMul(SatMul(rows_heads, kAttnStatsWidth), sizeof(float));
    if (sum_activations && backward_runs) {
      fp.probs_cache_bytes = SatAdd(fp.probs_cache_bytes, cache);
      fp.attention_stats_bytes = SatAdd(fp.attention_stats_bytes, stats);
    } else {
      fp.unread_cache_bytes = SatAdd(fp.unread_cache_bytes, cache);
      if (!sum_activations) Charge(tiled ? stats : cache);
    }
  }
}

/// Forward activations: propagate output widths and row counts with the
/// parser's shape rules. Every activation is [rows, width] f32. An
/// unresolvable width contributes zero — the estimate must stay a lower
/// bound.
void FootprintWalk::WalkForward() {
  for (const SmfOp& op : model.ops) {
    uint64_t w = 0;
    uint64_t r = rows;
    if (!op.inputs.empty())
      if (auto it = row_count.find(op.inputs[0]); it != row_count.end())
        r = it->second;
    // The training walk: whether this op's backward rule runs at all (its
    // output needs a gradient), which decides whether its side caches —
    // the norms' row statistics, attention's probabilities — live past
    // the forward.
    const bool backward_runs = !sum_activations || Grad(op.output);
    switch (op.kind) {
      case SmfOpKind::kMatMul:
      case SmfOpKind::kEmbedding: {
        // Both produce [rows, dims[1] of the second operand]: the matmul's
        // B width, or the embedding table's dim.
        if (op.inputs.size() != 2) break;
        auto it = tensors.find(op.inputs[1]);
        if (it != tensors.end() && it->second->dims.size() == 2 &&
            it->second->dims[1] > 0)
          w = static_cast<uint64_t>(it->second->dims[1]);
        break;
      }
      case SmfOpKind::kAddBias:
      case SmfOpKind::kRelu:
      case SmfOpKind::kGelu:
      case SmfOpKind::kSilu:
      case SmfOpKind::kMul:
      case SmfOpKind::kLayerNorm:
      case SmfOpKind::kAdd:
      case SmfOpKind::kRmsNorm:
      case SmfOpKind::kRope:
      case SmfOpKind::kAttention: {
        if (op.inputs.empty()) break;
        if (auto it = width.find(op.inputs[0]); it != width.end())
          w = it->second;
        ChargeSideCaches(op, r, backward_runs);
        break;
      }
    }
    if (w == 0) continue;
    width[op.output] = w;
    row_count[op.output] = r;
    if (sum_activations && !read.contains(op.output)) continue;
    const uint64_t bytes = SatMul(SatMul(r, w), sizeof(float));
    Charge(bytes);
    if (!sum_activations) continue;
    bool cheap = false;
    switch (op.kind) {
      case SmfOpKind::kLayerNorm:
      case SmfOpKind::kRmsNorm:
      case SmfOpKind::kRelu:
      case SmfOpKind::kGelu:
      case SmfOpKind::kSilu:
      case SmfOpKind::kMul:
      case SmfOpKind::kEmbedding:
        cheap = true;
        break;
      default:  // a GEMM, attention, a rotation, an add: never recomputed
        break;
    }
    if (!cheap) continue;
    bool free_to_recompute = true;
    for (const std::string& in : op.inputs)
      free_to_recompute = free_to_recompute && KeptAnyway(in);
    if (!free_to_recompute) continue;
    recomputable.insert(op.output);
    fp.recomputable_bytes = SatAdd(fp.recomputable_bytes, bytes);
  }
}

/// Shared walk behind both estimators. `sum_activations` selects the
/// training model (the forward values the backward reads are all alive
/// when it begins — sum them) or the frozen-forward model (no backward
/// consumes anything, so transients die at their single reader and the
/// arena binder reuses their slots — the honest lower bound is the single
/// widest live term, under the attention family `tiled` names). `adapted`
/// names the weights LoRA adapts (the training walk alone reads it).
TrainingFootprint EstimateFootprintImpl(
    const SmfModel& model, int64_t batch, bool sum_activations, bool tiled,
    const std::unordered_set<std::string_view>& adapted) {
  FootprintWalk walk{.model = model,
                     .sum_activations = sum_activations,
                     .tiled = tiled,
                     .rows = batch > 0 ? static_cast<uint64_t>(batch) : 0};
  walk.SeedTensors();
  if (sum_activations) walk.MarkBackwardReads(adapted);
  walk.WalkForward();
  if (!sum_activations) walk.fp.activation_bytes = walk.peak_activation;
  return walk.fp;
}

}  // namespace

TrainingFootprint EstimateTrainingFootprint(
    const SmfModel& model, int64_t batch,
    std::span<const std::string> target_filters) {
  return EstimateFootprintImpl(model, batch, /*sum_activations=*/true,
                               /*tiled=*/false,
                               AdaptedWeights(model, target_filters));
}

TrainingFootprint EstimateFrozenForwardFootprint(const SmfModel& model,
                                                 int64_t batch,
                                                 AttentionKind attention) {
  return EstimateFootprintImpl(model, batch, /*sum_activations=*/false,
                               attention == AttentionKind::kTiled, {});
}

uint64_t EstimateLoraDeltaBytes(const SmfModel& model,
                                std::span<const std::string> target_filters) {
  const std::unordered_set<std::string_view> adapted =
      AdaptedWeights(model, target_filters);
  uint64_t bytes = 0;
  for (const SmfTensor& t : model.tensors)
    if (adapted.contains(t.name))
      bytes = SatAdd(bytes, t.byte_size);  // the delta is f32, like the file
  return bytes;
}

uint64_t EstimateMomentBytes(const SmfModel& model,
                             std::span<const std::string> target_filters,
                             int64_t rank, MomentsKind moments) {
  if (rank <= 0) return 0;
  const std::unordered_set<std::string_view> adapted =
      AdaptedWeights(model, target_filters);
  const uint64_t r = static_cast<uint64_t>(rank);
  auto state = [&](uint64_t count) -> uint64_t {
    uint64_t bytes = 0;
    if (moments == MomentsKind::kF32) {
      if (!MulOk(count, 2 * sizeof(float), &bytes)) return ~uint64_t{0};
      return bytes;
    }
    if (!MulOk(count, 2, &bytes)) return ~uint64_t{0};
    return SatAdd(bytes, MomentBlocks(count) * 2 * sizeof(float));
  };
  uint64_t bytes = 0;
  for (const SmfTensor& t : model.tensors) {
    if (!adapted.contains(t.name) || t.dims.size() != 2 || t.dims[0] <= 0 ||
        t.dims[1] <= 0)
      continue;
    uint64_t a = 0, b = 0;
    if (!MulOk(static_cast<uint64_t>(t.dims[0]), r, &a) ||
        !MulOk(r, static_cast<uint64_t>(t.dims[1]), &b))
      return ~uint64_t{0};
    bytes = SatAdd(SatAdd(bytes, state(a)), state(b));
  }
  return bytes;
}

uint64_t DetectLocalMemoryBytes() {
  // One query, shared with the runtime's load (source/platform/memory.h).
  return DetectHostMemoryBytes();
}

std::expected<void, std::string> CheckTrainableLocally(
    const TrainingFootprint& footprint, uint64_t budget_bytes) {
  const uint64_t budget =
      budget_bytes != 0 ? budget_bytes : DetectLocalMemoryBytes();
  if (budget == 0) return {};  // cannot prove infeasibility — do not reject
  const uint64_t need = footprint.total_bytes();
  if (need <= budget) return {};
  return seeml::diag::tokenizing::IngressError(
      "model is too big to train locally: weights " +
      FormatMiB(footprint.weight_bytes) + " + activations " +
      FormatMiB(footprint.activation_bytes) + " + merged LoRA deltas " +
      FormatMiB(footprint.delta_bytes) + " + attention caches " +
      FormatMiB(footprint.probs_cache_bytes) + " need at least " +
      FormatMiB(need) + ", but the local memory budget is " +
      FormatMiB(budget));
}

std::expected<void, std::string> CheckPlanFitsLocally(uint64_t arena_bytes,
                                                      uint64_t plan_bytes,
                                                      uint64_t budget_bytes) {
  const uint64_t budget =
      budget_bytes != 0 ? budget_bytes : DetectLocalMemoryBytes();
  if (budget == 0) return {};  // cannot prove infeasibility — do not reject
  const uint64_t need = SatAdd(arena_bytes, plan_bytes);
  if (need <= budget) return {};
  return seeml::diag::tokenizing::IngressError(
      "compiled update cannot run locally: arena " + FormatMiB(arena_bytes) +
      " + plan " + FormatMiB(plan_bytes) + " need " + FormatMiB(need) +
      ", but the local memory budget is " + FormatMiB(budget));
}

}  // namespace seeml::update
