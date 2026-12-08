# The SeeAI Tools

## The human-facing edge of the pipeline

Everything else in the repository is a library. `tool/` is where a person
actually stands: it's how a model *gets into* SeeAI, how the update plan is
*produced*, and how you *look inside* one when something seems wrong. Three
programs, each a thin, strict shell around the libraries the rest of the
tree provides.

```
tool/
  export_model.py         PyTorch model + data  ->  SMF / SDS files
  seeml_update_compile.cc the compiler CLI       ->  a .seeu update package
  pack_update.py          the package assembler  ->  .incbin-embedded package
  seeml_seeu_dump.cc      the plan disassembler   (inspect any .seeu; --json for tools)
  seeml_abi.cc            the ABI manifest        ->  tool/seeml/abi.json (every format, from the headers)
  seeml/formats.py        the Python plane's one statement of those formats, held to abi.json
  seeml_bench.cc          the benchmark harness  ->  one JSON per run (--attention-sweep: the two attention families)
  bench_compare.py        the nightly Tier A regression gate over two runs
  autotune.py             the offline tuner      ->  host-keyed kernel-policy table
  frontier_exec.py        the frontier executor  ->  runs a .seeu through NumPy / PyTorch / MLX
  seeml_plan_probe.cc     its C++ oracle half     (one plan section, every write traced)
  certify_numerics.py     the numerics certifier ->  numerics_certificate.json, or a refusal
```

## What each one is for

**`export_model.py`** is the on-ramp: with `--hf` it imports a Llama-class Hugging Face checkpoint directory (NumPy only — the safetensors container is parsed by hand; `--hf-parity` and `--text-corpus` are optional tier-2 extras on torch + transformers / tokenizers), and it converts a PyTorch `nn.Sequential`
(or a decoder stack — pre-embedded via `export_decoder_smf`, or token-native
SMF v4 via `export_token_decoder_smf` + `export_token_sds`) into the SMF
model container and turns arrays into an SDS corpus — the only place
PyTorch and NumPy are needed (`pip install -r tool/requirements-pinned.txt`
for the stack it is gated on, CPython 3.14.7 with torch 2.14 and NumPy 2.5;
`tool/requirements.txt` states the floors it still runs on, down to Python
3.9; the token-native path and `--demo-decoder` need NumPy only). It
streams: the container is written header-first with each tensor produced
straight from the framework's array as it goes out, and corpora go out as
chunked packed records, so export memory is about the model's own size and
corpus size does not matter. Its demo generators are fully
parameterizable from the command line (`--width`, `--depth`, `--vocab`,
`--seq-len`, `--blocks`, `--seed`, `--samples`, `--corpus-kind`), and
`--corpus` converts saved NumPy arrays into an SDS corpus without writing
Python; a flag that cannot apply to the requested mode is a hard error,
matching the compiler CLI's discipline. The doctrine in one sentence, now that the Python plane exists: **the
emitted package and the runtime are dependency-free C++ under the full
doctrine; the build host carries a Python frontier plane** — export,
packaging (`pack_update.py`), measurement (`bench_compare.py`), autotuning
(`autotune.py`), certification (`certify_numerics.py`) and reference
execution (`frontier_exec.py`). Nothing Python ships on a device: CI greps
the emitted package and its binary for an interpreter reference and fails
on one.

**`seeml_update_compile.cc`** is the compiler itself as a command: source
model in, `.seeu` plan (and optional self-contained native package) out. Its
argument parsing is deliberately *strict* — an unknown flag, a flag missing
its value, or a numeric with trailing garbage is a hard error, never a
silent default — because a fine-tune you didn't mean to configure is worse
than one that refuses to start.

**`pack_update.py`** is the package assembler, the first Python-plane
subsystem of the Two-Plane Overhaul (`docs/next-project/`): given a
directory the compiler emitted with `--no-embed`, it embeds the plan as an
`.incbin` assembly stub (`update_plan_embedded.S`, page-aligned) in place
of the decimal C-array TU, and with `--build` runs the package's own
`build.sh`. The host compiler never parses weight bytes, so a 135M-parameter
package builds in seconds instead of minutes and the plan lands on disk
once. From 1 GiB (`EMBED_LIMIT`, #158) it embeds nothing: an embedded
image that large cannot be linked or loaded on macOS arm64, so the plan
stays beside the binary and the generated driver maps it at start-up —
page-aligned and validated exactly as an embedded plan; `--embed` /
`--no-embed` force either mode. Standard library only (it sits on the
compile path), strict CLI (exit 2 on any unknown flag), atomic writes.
`build.sh` prefers the stub when present, so it also upgrades unmodified
packages from older compilers.

**`seeml_seeu_dump.cc`** is the disassembler: point it at any plan and it
verifies the integrity seal and prints the header and instruction streams in
human-readable form — the tool you reach for when a plan misbehaves and you
need to see what the compiler actually emitted.

**`seeml_bench.cc`** is the metric program of
[docs/benchmarks.md](../docs/benchmarks.md) as a command: it compiles the
standard seeded fixture set in-process, measures per-step latency by
steps-regression at every requested thread width (with the engine's
fwd/bwd/optimizer split when built with `-DSEEML_BENCH=ON` or
`SEEML_BENCH=1 sh build/build.sh`), and emits one JSON per run.
`bench_compare.py` diffs two such runs and fails on a >10% Tier A
regression — the nightly `bench` job's gate. It is runner-normalized (each
report carries the rate of a frozen calibration kernel, and the comparer
divides the two runners' ratio out of every delta) and, with `--state`,
two-consecutive-red: a key's first regression warns, its second fails
(P5, #79). Standard library only.

**`frontier_exec.py`** is the off-ramp to the frontier frameworks, the
fourth Python-plane subsystem (P4): a build-host interpreter for the whole
plan instruction set, written a second time from the documented mathematics
rather than ported from the kernels. `diff` replays a plan against
`seeml-plan-probe --trace` (the probe also times a section, `--time`, and attributes it per opcode and GEMM shape, `--profile`; the trace, v2, says per instruction whether a relaxed kernel ran it, and the timing JSON carries the count) one instruction at a time — each opcode executes
on exactly the bytes the C++ runtime had and is judged on its own writes —
so it catches the kernel bug a bit-exact self-comparison would reproduce
faithfully, and names the instruction that owns it; it runs against the CPU
and the Metal backend alike. `price` answers "what would Accelerate/AMX or
the GPU buy on THIS plan" in `seeml-bench`'s own fields (`step_ms`,
`tokens_per_s`, `it_per_s`, `gemm_gflops`, `mfu`) beside the C++ numbers
from `seeml-plan-probe --time`; `run` trains a plan with the feeder's exact
split and shuffle. NumPy is the only requirement; `torch`, `torch-mps`,
`mlx` and `mlx-tf32` are reported unavailable, not failed, where absent.
The priced number is a floor on the frontier, not the frontier: the
interpreter dispatches op by op, with no graph compile or fusion. Never
shipped, never imported by the compiler or the runtime.

**`frontier_run.py`** is the frontier harness (SeeAI F1, #129): real
`torch.compile` (eager or compiled, CPU or MPS, f32 or bf16) and MLX-LM
LoRA (mlx_lm's own trainer, bf16 or true f32) runs on the same host, model,
records, split, adapted set and tokens per step as an emitted SeeAI package,
each row a JSON in `seeml-bench`'s units (`step_ms`, `tokens_per_s`,
`it_per_s`, validation loss and accuracy before and after, peak memory,
warm-up, and since 2026-11-03 an `energy` object — joules per step and
per token from the SoC's counters, `tool/seeml/energy.py`, whole-SoC and
GPU-scoped on an unprivileged macOS 26, `unavailable` with the reason
elsewhere; F6 #134), and `matrix` runs a plan of rows strictly serially and then
applies the parity checks — the same records by hash, the same tokens per
step, the adapter parameter count every row must show (a wrong rank is
refused by name), and the step-0 validation loss the f32 / bf16 rows must
share (a NaN there is a refusal naming the row; a `--skip-eval` row is a
throughput row, excluded with a NOTE). A SeeAI row's `step_ms` is the
median of the runner's own step clocks, with the steps-regression slope
beside it as `step_ms_slope`; the torch and SeeAI rows take `--threads`,
else `$SEEML_THREADS`, else every core. Its module docstring is the list of parity rules, each one a
comparison that was silently wrong until 2026-09-22 (the tied head SeeAI
adapts, mlx's uncorrected AdamW, an F32-stored checkpoint loaded as
"bf16", MLX's TF32-class default matmul, `evaluate`'s dropped tail).
`synth --shape dec_wide --corpus TEXT --out DIR` writes the checkpoint a
shape that exists only as a SeeAI fixture needs (F1's `dec_wide` column):
a seeded random-init Llama at the shape, the head tied, and a byte-level
BPE tokenizer of exactly its vocabulary trained on TEXT, so SeeAI
(`export_model.py --hf`) and the frameworks load the same files.
The `torch` row has three options for holding it to a SeeAI row more
closely than the parity rules require (2026-12-01, all off by default):
`--expand-kv-heads` repeats grouped key/value heads to full multi-head
before the adapters attach, as the `--hf` importer does, so the k/v adapters
and the adapter parameter count are SeeAI's (the function computed is
unchanged); `--order seeml` serves the batches in the order SeeAI's feeder
serves them under the same `--seed` (the shuffle is `frontier_exec.py`'s
port, not a second copy — the first training loss then matches the
runner's `step 1` line); and `--eval-at 100,200` evaluates at those steps
inside the one run (`val_curve` in the report), where three runs of
different lengths were needed before. A fourth, `--lora-init seeml`,
gives each adapter the start values `seeml-update-compile --lora-seed`
gives it (a port of the compiler's counter-based draw, checked bit for bit
against two compiled plans' images). The three together are a **twin** of
a SeeAI run — same batches, same adapter shapes, same start — whose
per-step training loss can be laid beside the runner's `--loss-log`: the
two agree until arithmetic, not setup, separates them.
Where the twins part, `--seeml-checkpoint FILE --seeml-package DIR` starts
the row from the adapters a SeeAI checkpoint holds (the layout is checked
against the plan's own start image and refused on any mismatch; q and k
adapters change column order between the stacks, `seeml_b_columns`), so
with `--order seeml` its first loss is SeeAI's next step's from SeeAI's own
parameters; `--dtype f64 --device cpu --skip-eval --steps 1` scores that
batch in reference arithmetic, and `--dump-adapters-at` writes this row's
own adapters at chosen steps in SeeAI's layout, to compare the two states
directly.
Tier 2 for the framework rows and `synth`; `seeml` and `check` are
standard library.

**`certify_numerics.py`** is the gate in front of any relaxed-reduction
plan (P3): *no certificate, no relaxed plan*. It trains the plan twice
through the frontier executor on the plan's own operands (its frozen
weights, the real corpus, the adapters as they move) — once with every
reduction exact, once with every reduction inside a float64-reducing opcode
(norms, losses, softmaxes, attention scores, the clip norms — every opcode
is classified as such a site or named as not one) recomputed in
float32 over W strided lanes — and records the worst per-site output error
on identical inputs (a non-finite error is recorded as it is, and
refuses), the rounding bound that holds for *any* summation
order of those operands (so the certificate survives whatever schedule a
kernel author picks), and the free-run loss and validation deviation with
the update gate's verdict under both contracts. It grants or refuses
against `--max-site-error` / `--max-loss-deviation` (each refused at
zero, since a tolerance of zero certifies nothing), binds the result
to the plan and corpus by SHA-256 — and to the source model, given
`--source` — and `verify` holds a measured run (a `frontier_exec.py
diff` report, which must name the same plan bytes, agree with its
reference outside the certified sites, have compared an output at every
certified site and carry its relative error itself — and, for a
certificate that covers `gemm.relaxed`, must have run at least one
relaxed GEMM on a relaxed kernel in its C++ arm with the reference arm
exact: `cpp_relaxed_executed`, from the probe's trace; an exact-vs-exact
diff vouches for nothing, F42) to the certified
tolerances; `verify --source` refuses another model file. The certificate carries the worst relative error
per site and per opcode within a site.
`verify` and `pack_update.py` re-derive the verdict from the evidence the
certificate records, by the rule `certify` grants under, so a document
that says granted over measurements that refuse, or over none, is refused
(the certificate is unkeyed: a check against accident, not forgery).
`pack_update.py` refuses to package a plan beside a certificate that does
not vouch for it, so a recompile voids a certificate loudly. Since plan
v18 the certifier also prices the `gemm.relaxed` site — the frozen-weight
GEMMs a `--precision certified-bf16` plan marks, modelled as the Metal
kernels compute them (the activation rounded to bfloat16 once, the weight
exact) against its own tolerance (`--max-relaxed-gemm-error`, 2⁻⁷) — and
`pack_update.py` refuses a relaxed plan that has no certificate, or one
that never saw that site; the compiler refuses `--build` for a relaxed
plan, and the package's own `build.sh` refuses, before its first
compile line, without a granted certificate over its exact plan bytes —
held as the attestation `certify` writes beside a grant
(`numerics_certificate.attest`: one line over the plan's SHA-256, the
plan's seal and the certificate file's SHA-256, compared whole; a refusal
has none) — and then compiles the plan's seal into the runner, which
refuses every other relaxed plan at load (F2 #206; `seeml-plan-probe`
holds the same rule unless run with `--relaxed-for-measurement`, which
`frontier_exec.py` passes). A tolerance above its ceiling (site 1e-4,
relaxed GEMM 2⁻⁷, loss 1e-2) or a free run under 2 steps is refused by
`certify`, `verify` and `pack_update.py` alike;
`--source model.smf` binds the model file to the programs that read it
(a v17 plan's eval program; every program of a v21 adapter-only plan).
The relaxed GEMMs are the first member of the relaxed opcode
family and the tiled attention instructions (plan v20, F3 #131) the
second, keyed under their own `attn.*.tiled` sites. Which sites a
certificate enforces is its plan's (F2 #130, 2026-10-30): a plan that
marks instructions relaxed states the `relaxed-flagged-instructions`
contract — exactly those sites enforced, the free run relaxing them alone,
a loss default of 1e-3 — while an exact plan keeps P3's
`relaxed-reductions-f32` contract over every reduction site (loss 1e-4);
the sites a contract does not enforce are measured and printed as
evidence only, the measured answer to "what would relaxing them cost this
plan". `verify` refuses a certificate that leaves any relaxed site of its
plan uncovered.

**`autotune.py`** is the offline autotuner, the second Python-plane
subsystem of the overhaul (P2): it sweeps CPU GEMM tile arms through
`seeml-bench --gemm-tiles` — round-robin over rounds, medians of medians,
each arm scored by the geometric mean of its rows/s relative to the
kernel defaults, which are always in the sweep alongside the compiler's
analytic tiling — and writes the winner (or "the defaults are best", when
nothing clears `--min-gain`) into a JSON table keyed on the host key the
bench printed. `seeml-update-compile --kernel-policy table.json` then
looks the compile host up and writes the tiles into the plan header (v11),
where the runtime proves and runs them; every geometry computes the same
bits, so the table only ever chooses among equivalent schedules. Standard
library only, strict CLI, atomic table writes, `show` to read a table
back. The measurement never happens inside the compiler: no table means
the defaults and an unchanged compile time.

## The seam between the planes

The Python tools read and write files the C++ core owns, so every byte
layout exists twice. It exists *exactly* twice: `tool/seeml/formats.py` is
the only Python statement of the SMF, SDS, SEEU, SEKP and probe-trace
layouts (the scripts import it; none restates a magic, a version or a
fixed header layout),
and it is held to the headers by machine rather than by review.

- **`seeml-abi`** takes no arguments and prints, from the headers
  themselves, every magic and version, the SMF op kinds, the 47 opcode
  names (`source/plan/opcode_names.h` — the names `seeml-seeu-dump` prints),
  the instruction flag and fused-stage encodings, and `sizeof`/`offsetof`
  for `PlanHeader`, `UpdateInstruction`, `EmitEntry` and the checkpoint
  headers. Its output is committed as `tool/seeml/abi.json`. CI regenerates
  it and fails on a diff; `test/tool/formats_test.py` compares
  `formats.py` with it field by field. A format change is three edits —
  the header, `formats.py`, `build/seeml-abi > tool/seeml/abi.json` — and
  leaving one out fails a named check.
- **`seeml-seeu-dump --json`** is the C++ decode of a plan as data: every
  header field by name (floats also as `<name>_bits`), the four programs as
  `{opcode, name, flags, in[4], out[3]}`, and the emit table. A plan whose
  seal does not verify yields no JSON and exit 1. The seam test compiles
  plans and requires this decode and `frontier_exec.Plan` to agree on
  every field.
- **Golden files** in `test/fixtures/golden/` (`make_golden.py` writes
  them through the exporter): a C++ suite reads them value for value, the
  Python suite byte-compares them against a fresh export.
- **`--report`** is `"schema": 1`: besides the pass timings it carries
  `seeml_version`, `plan_version`, `plan_hash`, `source_model_hash`,
  `plan_bytes`, `kernel_policy` (the GEMM tiles), `host_arch`, and
  `vendored_sources` — what
  a packer needs without re-deriving it.
- **Dependency tiers** are declared in `pyproject.toml` and enforced in CI:
  tier 0 (standard library — `seeml/formats.py`, `pack_update.py`,
  `bench_compare.py`, `autotune.py`) imports under a bare interpreter with
  an assertion that no NumPy/torch/MLX module was pulled in; tier 1 adds
  NumPy; tier 2 torch or MLX. `ruff` runs over the whole tree and
  `mypy --strict` over `tool/seeml`; the scripts move under strict typing
  as they move into the package.
- **`bench_compare.py`** refuses a rolling baseline measured on a different
  `seeml_version` (re-seed, or pass `--across-releases`); against the
  pinned epoch baseline, which spans releases by design, it prints a NOTE.

## Where to go next

The full workflow — export, compile, run on-device — with **every flag
explained and every exit code**, is in
**[docs/usage.md](../docs/usage.md)**; start there. What the compile step
does internally is in [docs/compiler.md](../docs/compiler.md); the formats
these tools read and write are in [docs/formats.md](../docs/formats.md). The
compile CLI's argument discipline is verified alongside the driver suites
under [test/compiler/driver/](../test/README.md); the packer's suite is
[test/tool/pack_update_test.py](../test/tool/pack_update_test.py)
(`python3 -m unittest discover -s test/tool -p '*_test.py'`).
