# The SeeML Source Language & Substrate

## Why isn't this under `compiler/`?

Because it isn't a stage of compilation. `source/` holds the *source
language itself* — the model container, the plan ABI — and the substrate
both halves share. The [compiler](../compiler/README.md) and the
[runtime](../runtime/README.md) consume these; neither *owns* them, which is
what lets the two agree on every byte without depending on each other. A
rule the build host checks and the device re-runs lives here once, and the
package vendors it.

```
source/
  language/               the containers a model and a corpus travel in
    model_format          SMF: the parsed structs + on-disk layout constants
    smf_preamble.h        the SMF header every reader checks first
    dataset_format.h      SDS: the corpus container
  plan/                   the compiler <-> runtime ABI (façade: update_types.h)
    config.h              the compilation request (UpdateConfig)
    instruction.h         the 64-byte instruction word + opcode vocabulary
    schema.h              the .seeu container header + emit table
    metadata.h            the metadata section (v23): manifest words, ledger
    opcode_names.h bf16.h the opcodes' printed names; the bf16 conversions
  contract/               the load rules both halves run, as pure functions
    plan_contract.h       what a plan header must satisfy
    split.h               the seeded held-out partition
    bounds.h              MulOk / RangeOk, the one way bounds math is written
  recipe/                 the declarative recipe (recipe.h), its file parser
                          (recipe_file.h), the runner's flags (run_flags.h)
  tokenizer/              byte-level BPE, the text ingest (sanitize,
                          deduplicate, encode, pack), the SMTK section layout,
                          the Unicode tables
  statistics/             the screens' structs (screen.h, screens.h) and the
                          work a plan does (plan_work.h)
  platform/               the OS seam: file mapping, memory, durable replace (README)
  parallel/               deterministic chunked data-parallelism
    parallel_for          the leaked worker pool, chunk geometry by shape
  identity/               content hashing and the release version
    hash.h                ContentHash64 + the in-blob PlanSelfHash seal
    version.h             kSeemlVersion
```

## What everyone shares

**`plan/`** is the crucial seam: the instruction set the compiler *writes*
and the runtime *reads*, plus the header addressing every section. It is an
*ABI*, so its structs are size-asserted, and `PlanHeader`,
`UpdateInstruction` and `EmitEntry` are `#pragma pack(1)` (`PlanMetadata`
and `LedgerEntry` are laid out with no padding): a layout change is a
versioned event, never an accident.

**`parallel/`** and **`identity/`** make the headline promises possible.
`parallel_for` chunks work by problem shape, never by thread count — why the
CPU's results are **bitwise-identical** on one core or eight. `hash` is an
FNV-1a variant, computed in parallel, that fingerprints a model (so commit
refuses the wrong file) and seals a plan (so a flipped bit is caught at
load); it catches accident, not an adversary.

## Where to go next

Every field, offset and magic, and *why*, is in
**[docs/formats.md](../docs/formats.md)**; the parallelism and hashing are
taught in [docs/runtime.md](../docs/runtime.md). The suites live under
[test/source/](../test/README.md); the `language/` and `plan/` structs are
exercised throughout the compiler and runtime suites.
