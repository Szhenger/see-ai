# runtime/loader — the security boundary

From the plan's bytes to a proven, decoded plan and its arena; everything
after trusts the plan ([runtime.md](../../docs/runtime.md) teaches the
sequence).

- `plan_loader.{h,cc}` — `DecodePlan`: the seal, the version window, the
  plan contract, the metadata section (the identity manifest's words and the
  reduction-order ledger), the four programs and the emit table, the
  executor contract, the relaxed permit, and the scans the feeder enforces
  (the narrowest softmax width and embedding table, the source-model extent,
  and the eval program's loss tail — named only when the engine can read its
  operands). `AllocateArena`: the plan's one arena, 16 KiB-aligned, refused
  past the address space or the host's memory, seeded with the persistent
  image.
- `contract.{h,cc}` — every operand bounds-proven (via the verifier); the
  staged slots no program writes; the label, token and segment-start
  bindings; the masked-loss flag; optimizer steps — 8-bit moment steps
  included, their codes and scales persistent — in the train and step
  programs alone; finite, positive quantized column scales; the emit table.
  The relaxed permit (`RelaxedPlanPermit`, `VerifyRelaxedPermit`): a plan
  with a `kFlagRelaxed` instruction loads only when the caller names its
  seal — the generated runner passes the hash its build compiled in — or is
  a measuring instrument (`UncertifiedForMeasurement`: the probe under
  `--relaxed-for-measurement`, the fuzzer, the relaxed-kernel suites); by
  default, none. Pinned in
  `test/runtime/dispatcher/engine_test.cc` (`EngineContract.*`,
  `CoverageTable.*`, `RelaxedPermit.*`).

`UpdateEngine::Initialize` calls both, binds the backend, and commits the
result only after every rule has passed: a refused re-load leaves the
previous plan usable. `VerifySourceModel` / `BindSourceModel` (the source
model's hash against the header) stay on the engine, which owns the
mapping.
