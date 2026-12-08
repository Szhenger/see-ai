#ifndef SEEML_COMPILER_DRIVER_UPDATE_COMPILER_H_
#define SEEML_COMPILER_DRIVER_UPDATE_COMPILER_H_

#include <cstdint>
#include <expected>
#include <string>
#include <vector>

#include "compiler/analysis/pass_manager.h"  // PassTiming
#include "source/language/model_format.h"
#include "source/plan/metadata.h"
#include "source/plan/update_types.h"
#include "source/statistics/screens.h"

// =============================================================================
// UpdateCompiler — the AOT driver that turns
//     (source model, [teacher model], loss, LoRA spec, optimizer spec)
// into a self-contained .seeu Update Plan:
//
//   SMF ingest ──▶ forward SIR (+ frozen teacher subgraph)
//              ──▶ loss grafting
//              ──▶ LoRA grafting                  (update_passes)
//              ──▶ trainable-set reverse autodiff (update_passes)
//              ──▶ optimizer synthesis            (update_passes)
//              ──▶ merge program                  (update_passes)
//              ──▶ segmented arena binding: RODATA | PERSISTENT | IO | TRANSIENT
//              ──▶ instruction lowering + plan assembly
//
// Every byte the runtime will touch is bound here, at compile time.
//
// The driver owns the compilation *process*, nothing else: it sequences the
// subsystems and verifies at every boundary that each was used correctly
// (contract.h):
//   frontend/     ingest (ingressor), feasibility (accountant), semantic
//                 checks (topology) and SMF graph -> forward SIR
//                 (computation) — gated by VerifyFrontendContract
//   analysis/     the pass-managed phases (algebra / calculus / topology /
//                 optimization) plus the statistics decisions — gated by
//                 VerifyAnalysisContract
//   backend/      arena binding (allocation), instruction lowering
//                 (selection), plan assembly (still here, in this driver),
//                 and native packaging (packaging; the kernel policy that
//                 architecture resolved rides in the config) — gated by
//                 VerifyGeneratedPlan
//   diagnostics/  every error crossing the driver's boundary must be
//                 attributable to a registered unit (WellFormedDiagnostic)
// =============================================================================

namespace seeml::update {

/// Debug/verification hooks exposed alongside the plan (used by the test
/// suite for finite-difference gradient checks and merge validation).
struct ParamDebugInfo {
  std::string id;
  uint64_t param_ref = kNullRef;  // arena ref of the parameter
  uint64_t grad_ref = kNullRef;   // arena ref of its gradient
  uint64_t acc_ref = kNullRef;    // its accumulator (grad_accum_steps > 1)
  uint64_t count = 0;             // element count
};

struct AdapterDebugInfo {
  std::string weight_name;
  uint64_t weight_rodata_ref = kNullRef;
  uint64_t a_ref = kNullRef;
  uint64_t b_ref = kNullRef;
  uint64_t delta_ref = kNullRef;  // Δ = (α/r)·A@B after RunMerge()
  int64_t k = 0, m = 0, r = 0;
  float scale = 1.0f;
  // Per-tensor int8 scale when the frozen weight was quantized into rodata;
  // 0 when the weight is stored as f32 or bf16.
  float quant_scale = 0.0f;
  // The frozen weight is stored as bfloat16 rodata (roadmap 2c).
  bool bf16 = false;
};

/// The four statistics screens of a compile (S0 #146): frontend, analysis
/// and backend in full, and the runtime screen's planned rows, which the
/// device's runner completes with what it measures.
struct CompileScreens {
  Screen frontend{kFrontendScreen};
  Screen analysis{kAnalysisScreen};
  Screen backend{kBackendScreen};
  Screen runtime{kRuntimeScreen};
};

struct CompiledUpdate {
  std::vector<uint8_t> plan;  // the .seeu blob
  std::string sir_dump;       // human-readable training program; empty
                              // unless UpdateConfig::dump_sir
  // Wall time of every pass and driver phase, in order (E5, #84).
  std::vector<PassTiming> pass_timings;
  std::vector<ParamDebugInfo> params;
  std::vector<AdapterDebugInfo> adapters;
  uint64_t arena_size = 0;
  uint64_t persistent_size = 0;
  // The arena's other two segments (F5, #133): the IO slots, and the
  // transient segment — the liveness-scanned workspace of activations,
  // adjoints and optimizer temporaries, plus the merged deltas pinned above
  // its high-water mark. persistent + io + transient = arena.
  uint64_t io_size = 0;
  uint64_t transient_size = 0;
  // The step-0 estimate the early gate proved feasibility from (the
  // accountant's lower bound with the base's storage, the attention
  // decision and rematerialization's share applied; F5 #133), beside the
  // exact footprint: estimate_bytes <= arena_size + plan.size() is the
  // bound's contract, and the report states their ratio.
  uint64_t estimate_weight_bytes = 0;
  uint64_t estimate_activation_bytes = 0;
  uint64_t estimate_delta_bytes = 0;
  uint64_t estimate_cache_bytes = 0;
  uint64_t estimate_bytes = 0;
  // Rematerialization (roadmap 2b, F5 #133): the policy asked for, whether
  // the pass ran, how many forward values the backward now recomputes, and
  // the arena bytes that freed — the plain binding's high-water mark less
  // this plan's, both over the training stream and the merged deltas.
  RematKind remat_policy = RematKind::kAuto;
  bool remat_applied = false;
  uint64_t remat_recomputed_values = 0;
  uint64_t remat_bytes_saved = 0;
  uint64_t train_instruction_count = 0;
  uint64_t merge_instruction_count = 0;
  uint64_t eval_instruction_count = 0;
  uint64_t step_instruction_count = 0;  // 0 unless grad_accum_steps > 1
  uint32_t grad_accum_steps = 1;
  uint64_t rodata_size = 0;
  uint32_t gemm_tile_k = 0;  // the header's CPU GEMM tiles (0 = default)
  uint32_t gemm_tile_n = 0;
  // The attention decision (E11): whether the plan runs the tiled family,
  // and the probability-cache bytes the cached family would have held.
  bool attention_tiled = false;
  uint64_t probs_cache_bytes = 0;
  // E12: the eval program reads the student's frozen weights from the
  // source model file (the shipped f32), not the plan's narrow copies.
  bool scores_shipped = false;
  // F6 #134 (plan v21): every program reads every frozen weight from the
  // source model file; the plan carries no rodata.
  bool adapter_only = false;
  // Instructions of the train and step programs carrying kFlagRelaxed: the
  // frozen-weight GEMMs (plan v18) and the tiled attention instructions
  // (plan v20). 0 under Precision::kF32.
  uint64_t relaxed_gemms = 0;
  uint64_t relaxed_attention = 0;
  // The identity manifest's recipe word and the reduction-order ledger, as
  // the plan's metadata section carries them (v23).
  uint64_t recipe_hash = 0;
  std::vector<LedgerEntry> ledger;
  // The corpus the compile took (S2 #148, UpdateConfig::data_path): the
  // canonical SDS the plan is pinned to (empty without --data), whether it
  // was given as an SDS (nothing to write) or tokenized here from raw text
  // (the CLI writes corpus.sds and its manifest beside the plan).
  std::vector<uint8_t> corpus_sds;
  std::string corpus_manifest;
  bool corpus_from_sds = false;
  // Under a compiled split, the held-out records byte-identical to a
  // training record (#222): 0 for raw text, whose duplicate windows are
  // dropped before the split; what a given SDS holds otherwise.
  uint64_t corpus_held_out_twins = 0;
  // What the compile did, as numbers with units and derivations: the
  // console screens and the report's "screens" are renderings of these.
  CompileScreens screens;
};

struct TrainingFootprint;

/// The `--attention auto` rule (E11, plan v15; F3 #131 design item 3) as
/// the driver applies it to the step-0 footprint. A forced kind is returned
/// as given. `auto` keeps the probability caches while they — the
/// student's and a teacher's together, as the attention pass sums them — fit
/// `config.attention_cache_budget_bytes` and — only when
/// `config.memory_budget_bytes` is configured — the whole footprint fits
/// that budget with them; it tiles otherwise. It never reads the compiling
/// host's memory: the two families compute identical bits, so this is a
/// memory decision alone, and a decision that changes the plan's bytes must
/// depend on the plan's inputs alone (the rule `--remat auto` follows). The
/// memory gate that runs next still refuses, on the host's memory, a
/// compile this host cannot run — and says when the tiled family would fit.
AttentionKind DecideAttention(const TrainingFootprint& footprint,
                              const UpdateConfig& config);

class UpdateCompiler {
 public:
  // The config as compiled: an unwritten warmup resolved against the budget
  // (#151), so every rule, the header and the recipe hash see one number.
  explicit UpdateCompiler(UpdateConfig config) : config_(std::move(config)) {
    config_.optimizer.warmup_steps =
        ResolvedWarmup(config_.optimizer, config_.default_steps);
  }

  /// `teacher` may be null; it is required for kKLDistill / kXEntPlusKL.
  /// The teacher must share the source model's input dimensionality.
  /// Any error returned is a well-formed diagnostic ("<unit>: <message>"
  /// for a unit registered in diagnostics/) — the driver enforces this at
  /// its boundary.
  [[nodiscard]] std::expected<CompiledUpdate, std::string> Compile(
      const SmfModel& source, const SmfModel* teacher = nullptr);

  /// The consuming form, for callers done with the models (the CLI): the
  /// same plan, byte for byte, but each frozen weight's payload — in
  /// `source` and, when given, `*teacher` — is released as soon as plan
  /// assembly has written it, so the weights are resident about once
  /// rather than twice while the blob is built (E2, #81). On return the
  /// models keep their metadata and content hashes and no payload that was
  /// packed; on error they are unspecified-but-valid.
  [[nodiscard]] std::expected<CompiledUpdate, std::string> Compile(
      SmfModel&& source, SmfModel* teacher = nullptr);

 private:
  /// The pipeline itself; Compile wraps it with the diagnostics contract.
  [[nodiscard]] std::expected<CompiledUpdate, std::string> CompileImpl(
      const SmfModel& source, const SmfModel* teacher, bool consume);

  UpdateConfig config_;
};

}  // namespace seeml::update

#endif  // SEEML_COMPILER_BACKEND_UPDATE_COMPILER_H_
