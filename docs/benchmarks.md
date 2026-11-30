# Benchmarks — The Metrics That Gate Frontier Development

As the frontier program lands (token-native training now; QLoRA-class
quantization, GPU dispatch, chunked cross-entropy, and scale passes next),
"is it faster / does it still fit" stops being something you can eyeball.
This document defines the metric program: what to measure, why each metric
gates a specific frontier decision, and the measurement discipline that
keeps numbers comparable across commits.

## Measurement discipline (non-negotiable)

- **Fixed seeds, fixed inputs, pinned `SEEML_THREADS`.** Every benchmark
  is a compiled plan + seeded corpus; determinism makes medians of 5 runs
  tight enough that a >3% delta is signal, not noise.
- **Medians, not means; report the machine.** Apple M-series vs x86 AVX2
  are different regimes — a number without its host string is not a
  benchmark.
- **Per-commit trend, not absolutes.** The gate is regression against the
  previous commit's number on the same host (CI can carry the baseline as
  an artifact the way the fuzz corpus is cached).
- **Measure what ships, and say what ran.** The CPU GEMM tile geometry
  travels in the plan (v11), so the harness compiles every fixture with the
  policy a package would carry — the runtime defaults, or `--gemm-tiles` /
  `--kernel-policy` exactly as `seeml-update-compile` takes them — and the
  report (schema 3) records the policy, the host key a table is keyed on,
  and the host description. `bench_compare.py` refuses to compare two runs
  whose policies differ: that delta is a tuning result, not a regression.
- **External definitions, not house units.** Every headline number is
  reported under the definition an outside harness already prints for it
  (next section). A metric only this repository defines cannot be set
  beside an MLX-LM or llama.cpp log, so it cannot answer "how far behind
  the frontier are we" — the question the whole program exists to answer.
- **Same CPU model, or no comparison.** The nightly gate's calibration
  (P5, #79) divides a runner's speed out of every delta, and that
  transfers within one CPU model only: between an AMD EPYC 7763 and an
  Intel Xeon 8573C the frozen kernel reads 0.99–1.15× while the decoder
  fixtures read 0.62–0.73×, so a normalized delta across models is the
  microarchitecture, not the commit (P8, #165, below). `bench_compare.py`
  refuses a baseline from another model, and the nightly caches one
  rolling baseline and one gate state per host and measuring setup, and
  one epoch per host committed to git. A red is cleared by a green on the
  same host; the gate names both commits, so a clear at the same commit
  is variance on record and a clear at a later one is a fix.
- **The ledger beside the document.** A dated section's run writes to an
  `out/` directory, which is ignored by git and lives on one machine, so
  the summaries a section's numbers are read from — the harness JSON, the
  compile reports, one profile and one span table per state, the identity
  hashes — are committed under [`docs/ledger/`](ledger/README.md)
  (2026-10-22, for every section from the 2026-09-22 row on). The
  ledger's table maps each section to its directory; not every section
  names its `out/` directory in the text, and one ledger directory can
  hold several sections' runs (`f7-2026-10-19/` holds six). A number in
  this document that cannot be found in the ledger is a claim, not a
  measurement.

## External standards the harness reports in

`seeml-bench` emits each Tier A/C cell twice: once under the internal key
the regression gate has always compared (`rows_per_s`), and once under the
key and definition the external tool uses. The numbers are identical by
construction where the definitions coincide; the point is that a reader
of an `mlx_lm.lora` log or a `llama-bench` table needs no unit translation.

| field | external standard | definition here | note |
|---|---|---|---|
| `tokens_per_s` (token/decoder fixtures), `samples_per_s` (feature fixtures) | MLX-LM `lora` **Tokens/sec** | loss-target rows per wall second of training | MLX counts loss-masked target tokens only; every row of a SeeAI batch is a target (next-token label per position), so this is exactly `rows_per_s` — the gate key is unchanged, the unit is now named |
| `it_per_s` | MLX-LM **It/sec** | optimizer steps per second = `1000 / step_ms` | per-step, from the steps-regression slope, so lifecycle cost is excluded as MLX's warm iterations exclude it |
| `step_ms_min` / `step_ms_max` | `llama-bench` **t/s ± σ** | spread of the per-step slope across `--repeats` | medians stay the headline; the spread says whether a delta is signal |
| `train_loss_first` / `train_loss_last`, `trained_tokens` | MLX-LM **Train loss**, **Trained Tokens** | first/last windowed mean training loss over the whole sweep; rows trained | a sanity anchor that the timed work was real training, not a stalled loop |
| `peak_rss_bytes`, `rss_over_planned` | MLX-LM **Peak mem**; Tier C "peak RSS vs arena" | OS-observed peak resident set (`getrusage`); ratio to `arena + plan` | process-cumulative, so it rises monotonically across fixtures; on the MB-scale fixtures the ~20 MB process floor dominates the ratio, so read it at model scale (where the field audits found 1.00–1.13×) |
| `mfu` (only with `--peak-gflops F`) | PaLM / Megatron **model-FLOPs utilization** | achieved GEMM FLOP/s ÷ the host peak you pass | the harness never guesses a peak — a guessed denominator is not a standard. Published anchors (arXiv 2502.05317): Apple M4 GPU ≈ 2.9 TFLOP/s measured, M-series CPU AMX ≈ 1.49, NEON-only ≈ 0.84 |
| `attention_flops_per_step` | (internal) | the attention instructions' model FLOPs per step: 4·B·H·S²·d forward, 8·B·H·S²·d backward | beside `gemm_flops_per_step`, never folded into it: the stored baselines and `mfu` keep their GEMM-only unit (S0 #146) |
| `predicted_step_ms` (only with `--peak-gflops F`) | (internal) | (GEMM + attention work per step) ÷ the peak you pass | the step the plan's own work predicts, the device's runtime screen's number, beside the measured `step_ms` (S0 #146) |
| `runtime` (every thread row) | (internal) | the runtime screen `model_update` prints, filled by the same function (`runtime/profiler/runtime_screen.cc`) from that width's last timed run | its `measured_step_ms` is that one run's step clock over its steps, not the regression slope of `step_ms`; its `peak_rss_bytes` is process-cumulative, as above; its `verdict` is `measured`, since the bench gates nothing (S7 #153) |
| `gemm_gflops` | (internal) | `gemm_flops_per_step / step_ms`, FLOPs summed as 2·M·N·K over the plan's own GEMM instructions | the numerator of `mfu`; kept because it needs no external input |
| `energy_j_per_step`, `energy_j_per_token` (macOS; F6 #134) | `powermetrics` **Power** × time | the SoC energy counters (IOReport's "Energy Model" group, read without root) over the hi run less the lo run, divided by the extra steps — the step time's own regression, so the lifecycle's energy is excluded — and per loss-target row from there | **whole-SoC**: every process on the machine is in the counters, so the number means something on a quiet machine; and what an unprivileged reader sees is the OS's choice — on macOS 26 the GPU counter advances with every sample while the CPU, DRAM and ANE counters arrive in bursts (a backlog of hundreds of joules landing at once, nothing between), so an interval reading of them is not a measurement: a Metal row carries a GPU-scoped number, and a row that computes on the CPU says `unavailable` rather than borrow the GPU's idle draw. `energy.scope` names the domains counted, `energy.burst` the ones seen but not counted. The frontier rows (`frontier_run.py`) carry the same fields under `energy`. |
| `host` | every standard's "report the machine" rule | `uname` sysname + machine | the JSON is self-describing; a number without its host string is not a benchmark |

What is deliberately *not* reported: a validation perplexity. The fixtures
train on seeded synthetic corpora, so a val loss here would be an internal
number dressed as lm-eval output. Quality metrics against a real model
(SmolLM-135M val loss/accuracy vs the torch reference) live in the
validation field reports, where the corpus is real text.

Reference frontier numbers, measured on this host class (Apple M5, 16 GB,
2026-09-22, same model, corpus, split and 512 tokens per step as SeeAI —
"The frontier row, measured" below): on SmolLM-135M, `mlx_lm`'s LoRA
trainer reaches 4,605 tok/s in bf16 (9.0 it/s; 1.34 GB Metal-allocator
peak, 1.01 GB resident) and 2,240 in
true f32; `torch.compile` reaches 3,761 tok/s on MPS in bf16, 2,099 in f32,
and 847 on the CPU in f32 (Accelerate/AMX). SeeAI's Metal backend trains
the same model at 2,085 tok/s as of 2026-10-19 (f32 math, int8 base; it
was 1,802 on 2026-09-22) — 0.93–0.99× the f32 frontier and 0.45–0.55× the
bf16 one (MLX-LM's bf16 is all bf16; `torch.compile`'s is a bf16 base
under f32 adapters) — and its CPU package at 322 exact, 659–673 under
the certified int8-on-Accelerate path (F4), 0.38× / 0.77–0.79× of
`torch.compile`. Half precision (F2, 2,519 tok/s relaxed on 2026-10-15)
and the CPU matrix units (F4) are the gaps those ratios price. (The v1.2.4 report's M4 anchors — MLX ~1,600
tok/s "bf16", torch.compile ~40% MFU — were carried from another machine;
the MLX run was f32, since SmolLM-135M's safetensors store F32.)

## Tier A — Training throughput (the headline numbers)

| metric | definition | what it gates |
|---|---|---|
| **tokens/sec** (token plans) | `batch × steps / wall` on the token tiny-GPT and a mid decoder (e.g. D=512, 8 heads, S=256) | every kernel/GPU/fusion decision rolls up here; THE frontier comparison number against MLX / llama.cpp-finetune |
| **step latency breakdown** | wall time of one `ExecuteTrainOnce`, split fwd / bwd / optimizer (instrument at the instruction-stream level: the three programs' boundaries are known offsets) | where the next kernel dollar goes — if bwd ≫ 2×fwd, attention backward or GEMM-TN is the target |
| **samples/sec** (feature plans) | the same for MLP-class plans | regression canary for the classic path while transformer work churns shared kernels |
| **scaling efficiency** | tokens/sec at `SEEML_THREADS=1,2,4,8` vs ideal | the parallel_for chunking + feeder overlap health; a flat curve says grain constants (`kGrainCheap/kGrainMath`, `RowGrain`) need retuning |

## Tier B — Kernel-level (why Tier A moved)

| metric | definition | what it gates |
|---|---|---|
| **GEMM GFLOP/s vs peak** | blocked cores at the shapes the decoders actually emit (projections, SwiGLU, lm-head) | the explicit-SIMD kernel project (frontier pillar C2): if autovectorized cores sit at <30% of peak, hand SIMD is worth it; if 60%+, it is not |
| **attention μs and bytes** | `AttnFwd` + backward chain per (B,H,S,d) sweep of S ∈ {64, 256, 1024, 2048} — `seeml-bench --attention-sweep` | the flash-attention decision — run and recorded below (E11, #94): the tiled family is a memory decision, not a speed one |
| **EmbedFwd GB/s** | gather bandwidth vs `memcpy` bandwidth | it should be memory-bound; if not, the row-grain is wrong |
| **softmax-xent μs at vocab ∈ {1k, 32k, 128k}** | fwd+bwd per row | the chunked-CE project (pillar A3): this curve IS the justification |
| **q8 dequant overhead** | q8 GEMM / f32 GEMM time ratio | NF4/int4 design: if int8 dequant already costs >15%, block-wise 4-bit needs a fused design, not a naive port |
| **Metal vs CPU GEMM** | the G1a harness at real shapes | the G1b engine-integration go/no-go: dispatch overhead amortization point (at which M×N×K does GPU win?) |
| **backend split** | `seeml-bench --backend metal` vs `cpu` on the same fixtures; `bench.json` carries `"backend"` and the gate keys rows by it | where the GPU pays: on this suite's tiny fixtures Metal runs at the dispatch floor (0.64–3.50× the CPU, Apple M5); on the SmolLM-135M-shaped `tok_smollm135m_q8` fixture 7.7× (1,786 vs 233 tok/s; 27.5× before #104 fixed the CPU's q8 NT kernel) — see "The first GPU baseline row" below |

### The GEMM row after the redesign (E1, #80 — Apple M5, 2026-09-17)

The Tier B question above, answered for the cores as redesigned — still
portable C++ with no intrinsics, and bit-identical to the cores they
replace on every shape, tiling and thread count (so no baseline, plan or
checkpoint moved):

| GEMM (M × K × N) | 1 thread before → after | 8 threads before → after |
|---|---:|---:|
| NN projection 512 × 512 × 512 | 29.5 → 48.9 GFLOP/s | 175 → 332 |
| NN FFN-up 512 × 512 × 2048 | 22.5 → 50.9 | 142 → 357 |
| NN lm-head 512 × 512 × 4096 | 19.7 → 49.5 | 127 → 351 |
| NN SmolLM head 512 × 576 × 49152 | 13.8 → 48.8 | 67 → 260 |
| NT dX 512 × 512 × 512 | 28.0 → 45.8 | 183 → 288 |
| NT dX FFN 512 × 2048 × 512 | 26.9 → 46.6 | 177 → 300 |
| TN adapter dB 16 × 512 × 512 (small M) | 27.6 → 39.2 | 101 → 134 |
| int8 weights, NN 512 × 512 × 512 | 21.6 → 50.9 | 164 → 348 |

Against the ~840 GFLOP/s NEON envelope the field report derived, the
large-shape cores moved from 15–22% to **31–43% of peak** at eight threads —
inside the 30–60% band where this document says hand-written SIMD is no
longer clearly worth it. End to end: `dec_wide` 1,808 → 2,637 tok/s (8T)
and 390 → 622 (1T); the SmolLM-135M-shaped `tok_smollm135m_q8` fixture
196 → 269 tok/s on the CPU backend, losses identical to the last printed
digit. `seeml-plan-probe --profile N` attributes a plan's step per opcode
and GEMM shape (and, since 2026-11-13, states the section's work —
`gemm_flops`, `attention_flops`, per execution, the unit of the compiler's
analysis screen, which `frontier_exec_test` holds equal to it): on `dec_wide` the GEMM family is now ~65% of the step and
the attention family ~24% — the f64 score reductions of #77 and the S²
cache of E11 (#94) are where the next CPU kernel dollar goes, not GEMM.

### The flash-attention decision, measured (E11, #94, 2026-09-18)

`seeml-bench --attention-sweep` times the attention kernels alone —
forward, then the whole backward chain — for both families at B = 1,
H = 8, d = 64 on an Apple M5 (median of 3):

| S | threads | cached fwd / bwd (ms) | tiled fwd / bwd (ms) | kept fwd→bwd, cached → tiled |
|---|---|---|---|---|
| 64 | 1 | 1.07 / 1.45 | 0.97 / 3.24 | 128 KiB → 8 KiB |
| 256 | 1 | 10.7 / 16.0 | 10.7 / 47.6 | 2 MiB → 32 KiB |
| 1024 | 1 | 172 / 252 | 171 / 777 | 32 MiB → 128 KiB |
| 2048 | 1 | 684 / 1,036 | 684 / 3,107 | 128 MiB → 256 KiB |
| 64 | 8 | 0.15 / 0.41 | 0.16 / 0.59 | |
| 256 | 8 | 1.63 / 2.53 | 1.62 / 7.07 | |
| 1024 | 8 | 25.3 / 39.4 | 26.4 / 116 | |
| 2048 | 8 | 103 / 185 | 109 / 476 | |

The forward costs the same; the tiled backward recomputes the scores in
each of its three passes and dP in two, and runs at about 3× the cached
backward at every length and both widths. **There is no crossover on this
CPU**: no S where tiling is faster, because the cached family's S² traffic
is served from a large unified memory without becoming the bottleneck.
What tiling buys is memory. End to end, on a 4-block, D = 512, H = 8
decoder at batch = one sequence, trained by the emitted `model_update`
(`--eval-every 0`, second of two runs each):

| S | step time, cached → tiled | peak footprint, cached → tiled | committed model |
|---|---|---|---|
| 256 | 1.55 → 1.84 s / 20 steps (1.19×) | 88 → 80 MiB | byte-identical |
| 2048 | 8.99 → 14.91 s / 6 steps (1.66×) | 1,039 → 324 MiB | byte-identical |

The probability caches are 8 MiB of the 86 MiB arena at S = 256 and
512 MiB of 1,036 MiB at S = 2048 — the S² term that makes long sequences
a memory-gate refusal on a device. So the compiler's rule is a memory
rule: `--attention auto` keeps the cache while all layers' caches fit
`--attention-cache-budget-mib` (256 by default) and the whole footprint
fits local memory with them, and tiles otherwise. A GPU, where the
cached family's S² traffic does cost bandwidth, may move the crossover;
that is #63's measurement to make on the tiled family.

### The first GPU baseline row (v1.3.0 gate, 2026-09-15)

`tok_smollm135m_q8` on an idle Apple M5 (10 GPU cores), `--threads 10`,
per-step medians by steps-regression; the Metal row at the harness
defaults (20→80 steps, 3 repeats), the CPU row at `--steps-lo 5
--steps-hi 15 --repeats 1` because a default sweep of it takes the better
part of an hour. The step trains 512 tokens; `gemm_gflops` sums 2·M·N·K
over the plan's own GEMM instructions.

| backend | step ms | tok/s | it/s | GEMM GFLOP/s | fwd / bwd / opt ms |
|---|---|---|---|---|---|
| metal | 286.6 | 1,786 | 3.49 | 1,084 | 127 / 158 / 1.9 |
| cpu | 2,194 | 233 | 0.456 | 141.7 | 1071 / 1134 / 13 |
| cpu, before #104 | 7,841 | 65 | 0.128 | 39.6 | 1253 / 6591 / 14 |

The same binary on the real SmolLM-135M package (the T2 import, the docs
corpus, `model_update --backend metal`) measured 1,749 tok/s by the
same regression on 2026-09-15 (1,802 on 2026-09-22, "The frontier row,
measured" below); on Metal the fixture's seeded weights and corpus
reproduce the model's per-step cost, not its loss. On the CPU the fixture
under-reads: the real package measured 332 tok/s on 2026-09-22 ("The
frontier row, measured" below) against the fixture's 233 here and 269
after E1, so the CPU baselines of F4 (#132) are set from the real-model
row, not from this table. The CPU row was re-measured on
2026-09-15 after #104: `GemmNTQ8` — the dX backward through every frozen
projection, 208 of them per step at this geometry — had run scalar since
#66 because the int8 cast sat inside the vectorized lane loop; widening
each block first (bit-identical, see `gemm.cc`) took the backward from
6.6 s to 1.1 s and the row from 65 to 233 tok/s.

### The frontier row, measured (2026-09-22)

The first same-host frontier measurement: the emitted `model_update`
package against `torch.compile` and `mlx_lm`'s LoRA trainer on four
Hugging Face checkpoints imported with `export_model.py --hf`, all at one
configuration — this repository's documentation as the corpus (129-id
records, the tail 10 % held out, identical ids in every stack), LoRA r8 /
α16 on the seven projections and the head, AdamW 1e-4 with weight decay
0.01, constant LR, no clipping, 4 records × 128 targets = 512 loss tokens
per step, 300 steps, 10 threads. Apple M5 (10-core GPU, 16 GB), main at
1d6b8ed (the code that ran), driven by the F1 harness `tool/frontier_run.py`
(#129, merged in #135), torch 2.14.0, mlx 0.32.2 / mlx-lm 0.31.3, warm chip, strictly
serial. SeeAI's step is the steps-regression slope on the package binary
(the 15→300-step slope where a 300-step run exists); PyTorch's is the
median step after warm-up; MLX's is the trainer's own `It/sec` × 512.
The two cells marked † are a single 5→15-step slope with `--repeats 1`
and no 300-step run; on the same models the Metal 15→300 slope came out
23–38 % slower than the 5→15 one, so read those two cells as optimistic.
Tokens per second, higher is better:

| model | SeeAI `metal` (int8 base) | SeeAI `cpu` (int8 base) | torch.compile MPS f32 / bf16 base with f32 adapters | torch.compile CPU f32 | MLX-LM true f32 / all-bf16 |
|---|---:|---:|---:|---:|---:|
| SmolLM-135M | 1,802 | 332 | 2,099 / 3,761 | 847 | 2,240 / 4,605 |
| SmolLM2-135M | 1,754 | 335 | 2,184 / 3,833 | 842 | 2,234 / 4,690 |
| SmolLM2-360M | 830 | 133 † | 1,041 / 2,121 | 445 | 1,009 / 2,324 |
| Qwen2.5-0.5B | 636 | 102 † | 767 / 1,668 | 345 | 734 / 1,768 |

Read across a row: SeeAI's f32-math Metal package runs at 0.79–0.87× the
f32 frontier and 0.36–0.48× the bf16 one (0.36–0.39× of MLX-LM's all-bf16
trainer, 0.38–0.48× of `torch.compile`'s bf16 base); its CPU package at
0.39–0.40× of `torch.compile` on the two 135M models and 0.30× on the two
† cells (PyTorch eager is 2.2–3.2× SeeAI there, so the matrix units are
the whole CPU gap; `torch.compile` adds 1.06–1.16× over eager). Half
precision is worth 1.75–2.17× to `torch.compile` end to end on this GPU
(bf16 base, f32 adapters) and 2.06–2.41× to MLX-LM (all bf16) — the F2
budget, two experiments, not one. SeeAI's base storage barely moves its Metal step
(int8 1,802, bf16 1,756, f32 1,776 on SmolLM-135M) but the per-tensor int8
base costs +0.10–0.14 nats of validation loss at step 0 on every model and
+0.05 at step 300 on SmolLM-135M (E12, #128, is the fix). Where the
arithmetic matches, the answers match: SeeAI f32 and PyTorch start from the
same validation loss (4.5743 vs 4.5744) and end within 0.005; two Metal
runs of each 135M model are bitwise identical; the CPU and Metal backends
agree to 1e-5. Memory on SmolLM-135M, like against like: peak resident
set (`peak_rss_bytes`, the definition above) SeeAI 1.89 GB — its arena,
plan and Metal buffers are all shared host memory and all resident —
against MLX-LM 1.01 GB (bf16) / 1.06 GB (f32) and PyTorch MPS 0.6–1.4 GB;
the frameworks keep their weights and activations in the Metal
allocator, which the resident set does not see: MLX-LM's allocator peak
is 1.34 GB (bf16) / 2.11 GB (f32) and PyTorch's device peak 2.4–2.6 GB.
Neither number alone ranks the three. `torch.compile`
pays 40–54 s of warm-up whenever a graph is new to Inductor's cache (6–9 s
when it is not); SeeAI's package has none.

Parity rules a frontier row must pin, learned the hard way: cast the base
dtype explicitly (SmolLM-135M's safetensors are stored F32 although its
config says bfloat16, so `mlx_lm` runs it in f32 unasked); pass
`bias_correction=True` to `mlx.optimizers.AdamW` (its default is off, which
roughly triples the first update and changes the loss trajectory);
`MLX_ENABLE_TF32=0` for a true-f32 MLX row (the default matmul is 1.3–1.5×
faster and not f32); adapt the head in the frameworks too (the importer
writes the tied head as its own weight and SeeAI adapts it); and note that
`mlx_lm`'s `evaluate` drops the ragged validation tail (48 of 50 records).
The harness, raw JSON and loss curves are in `out/frontier-2026-09-22/`
(its `summary.json` in `docs/ledger/frontier-2026-09-22/`); the full report is the SeeAI Frontier Harness page of
2026-09-22.

### The relaxed GEMM family on Metal, measured (F2 #130, 2026-10-15)

The first Metal number for the certified half-precision family (plan v18,
`--precision certified-bf16`, #136): the SmolLM-135M int8-base package of
the frontier row above, compiled exact and relaxed from the same source
and flags (the two plans are byte-identical to the ones certified on
2026-09-23 — exact `c9181488851bad75`, relaxed `12a25add58faee3f`, 419
frozen-weight GEMMs carrying `kFlagRelaxed`; certificate `gemm.relaxed`
observed 6.2e-3 against 2⁻⁷), run by `tool/frontier_run.py matrix` on the
same Apple M5 (macOS 26.6.2, 10 threads): two 40→160-step slopes and a
300-step run per package, the relaxed package twice, an exact run again
at the end as the thermal-drift control, and `mlx_lm`'s all-bf16 trainer
re-run in the same session. SeeAI's step is the 160→300 slope, MLX's the
trainer's `It/sec` × 512.

| run | step (ms) | tokens/s | validation 0 → 300 | gate | committed model |
|---|---:|---:|---:|---|---|
| SeeAI `metal`, exact (f32 math, int8 base) | 287.2 | 1,783 | 4.5743 → 4.0137 | accepted | `a82b22e0…` |
| SeeAI `metal`, relaxed (certified-bf16), run 1 | 203.3 | 2,519 | 4.5743 → 4.0136 | accepted | `93fb4a37…` |
| SeeAI `metal`, relaxed, run 2 | 206.8 | 2,476 | 4.5743 → 4.0136 | accepted | `93fb4a37…` |
| SeeAI `metal`, exact, drift control (40→160 only) | 288.4 | 1,775 | — | — | — |
| MLX-LM all-bf16 | 114.7 | 4,465 | 4.5759 → 4.0427 | — | — |

Read against F2's acceptance: the relaxed package runs **1.41× the exact
one** and **0.56× MLX-LM's all-bf16 trainer** on the same chip in the same
hour — the ≥ 0.9× target is not met, and the number says why, not the
kernels: the frozen GEMMs are 47.6 % of the exact step's kernel time
(the profile below) and the relaxed kernels run them 2.8× faster, which
predicts 1.38× on the measured step; a relaxed family that cost *nothing*
would top out at 1.76× on the measured step (1.91× on kernel time), and
0.9× of MLX-LM's 4,465 needs 2.25×, so the line is out of this family's
reach by construction.
What remains of the step is the rank-8 LoRA family (F7 #138) and the
dispatch model with its CPU-resident loss (F8 #139), which F2 does not
touch. The numerical acceptance holds: the 300-step validation loss
differs by 2.4e-5 relative (bound 1e-3), the gate decides identically,
the two relaxed runs commit byte-identical models, and the exact package
is where the 2026-09-22 row left it (1,783 vs 1,802 tok/s; the MLX
reference itself read 4,465 today against 4,605 then). Peak resident set
is 2.59 GB on every SeeAI row against 1.89 GB on 2026-09-22: E12 (#128,
merged after that row) made the eval program read the shipped f32 weights
from the 704 MB source model, which is resident while the gate scores it;
the arena is unchanged at 1.56 GB.

The train-only Metal profile (`SEEML_METAL_PROFILE=1`, `--val-frac 0
--eval-every 0`, 20 steps and the commit, so every pass is a training
pass — the mode F9 #140 asks for) puts the gain where the family says it
is. Kernel time per step, summed from the per-kernel spans:

| family | exact (ms) | relaxed (ms) | relaxed share |
|---|---:|---:|---:|
| frozen-weight GEMMs (q8; tensor-op `k_to_bf16+k_gemm_rx_*` when relaxed) | 124.0 | 44.5 | 25.8 % |
| rank-8 LoRA GEMMs with their scale and add | 96.7 | 89.5 | 51.9 % |
| elementwise, norms, fills | 14.4 | 15.2 | 8.8 % |
| attention's batched GEMMs | 11.2 | 9.8 | 5.7 % |
| CPU-resident opcodes (softmax cross-entropy 11/12, embedding, RoPE table) | 9.3 | 9.4 | 5.5 % |
| attention softmax, optimizer | 4.6 | 4.2 | 2.4 % |
| **kernel time summed** | **260.2** | **172.4** | |
| measured step | 287.2 | 203.3 | |

The relaxed kernels run the frozen GEMMs 2.8× faster; nothing else
moved; the LM head's `512×49152×576` product alone is 10.3 ms of the
relaxed step. After F2 the rank-8 family is half the kernel time and the
time outside kernels (the measured step less the sum, 27–31 ms, including
the 9 ms the CPU-resident loss costs plus its drain) is the next
sixth — F7 and F8 by name. Raw JSON, profiles and logs in
`out/f2-2026-10-15/` (the harness JSON, the two compile reports and the
certificate in `docs/ledger/f2-2026-10-15/`).

### The nightly frontier row's recipe, run by hand (F1 #129, 2026-10-15)

The opt-in frontier job in `nightly.yml` needs a self-hosted Apple-silicon
runner and had never been dispatched, so its recipe was run on the M5
verbatim: `export_model.py --hf` on the SmolLM-135M checkpoint over the
docs/ tree (531 records of 129 ids), the compile and `pack_update.py
--build`, then the five-row matrix. It is the same configuration as the
2026-09-22 row on today's docs, main at 0832bdd plus this branch, torch
2.14.0, mlx 0.32.2 / mlx-lm 0.31.3; the CPU row is the job's 5→15-step
slope with no 300-step run.

| row | tokens/s | step (ms) | validation 0 → 300 |
|---|---:|---:|---:|
| SeeAI `metal` (int8 base) | 1,782 | 287.3 | 4.5436 → 4.1534, accepted |
| SeeAI `cpu` (int8 base) | 338 | 1,514.0 | — |
| torch.compile MPS, bf16 base, f32 adapters | 4,033 | 126.9 | 4.5439 → 4.1446 |
| torch.compile CPU f32 | 852 | 601.1 | 4.5437 → 4.1430 |
| MLX-LM all-bf16 | 4,590 | 111.5 | 4.5442 → 4.1588 |

Every stack starts from the same validation loss and ends within 0.016
of the others; the ratios are the 2026-09-22 row's (SeeAI Metal 0.39× of
MLX-LM bf16 and 0.44× of torch.compile's bf16 base; SeeAI CPU 0.40× of
torch.compile CPU). Two things the run found in the job itself, both
fixed in the workflow: its corpus was `docs/usage.md` alone — 58
records, so 300 steps of 4 are 23 epochs, every stack's validation loss
*rose* (SeeAI 4.19 → 5.72, torch 4.19 → 5.30, MLX 4.19 → 5.23) and the
gate declined — and its CPU row ran no 300-step pass, so the parity check
refused it as "not a measurement" and the matrix exited 3 on every run.
Raw JSON in `out/frontier-2026-10-15b/` (`docs/ledger/frontier-2026-10-15b/`). The job then
still waited on a runner labelled `self-hosted, macOS, ARM64`; since
2026-10-30 it runs on GitHub's hosted Apple silicon instead (next section).

### The dec_wide row, and the frontier rows on GitHub's hosted Apple silicon (F1 #129, 2026-10-30)

**The checkpoint.** `dec_wide` existed only as a SeeAI shape
(`export_model.py --demo-decoder`: V 4,096, D 512, H 8, S 256, 4 blocks,
FFN 1,024), and the framework rows load a Hugging Face directory.
`frontier_run.py synth --shape dec_wide` writes one: a seeded random-init
Llama at the shape (full multi-head attention, the head tied, f32
safetensors, 12,587,520 parameters) and a byte-level BPE tokenizer of
exactly 4,096 entries trained on the docs tree with no special tokens.
Two runs on today's corpus (sha256 `edfe026a…`) wrote the same tokenizer
(`d61d37b5…`) and weights (`a7d7dc76…`); `export_model.py --hf
--hf-parity` reads 2.6e-6 max |Δ logits| against Transformers (max
|logits| 2.25); the compiled package is F8's `dec_wide` plan to the byte
count (29 adapters, 381 train instructions, a 163,287,104-byte arena).
The weights are random, so this is a throughput row: every stack starts
at the same validation loss, ln 4096 ≈ 8.32 plus the init's spread.

**On the M5, through the harness** (`docs/ledger/f1-2026-10-30/`; 348
records of 257 ids, 2 × 256 tokens per step, LoRA r16 / α32, 300 steps,
10 threads, nothing else running — the 2026-10-30 SmolLM-135M
certification of F2 #130 paused with `SIGSTOP`, its 2.5 GB left resident;
every parity check passes, the records digest `07c6337e…`):

| row | tokens/s | step (ms) | validation 0 → 300 |
|---|---:|---:|---|
| SeeAI `metal` (f32 base) | 17,853 | 28.7 | 8.4129 → 6.9120 |
| SeeAI `cpu` (f32 base) | 2,917 | 175.5 | 8.4130 → 6.9120 |
| torch.compile MPS, bf16 base, f32 adapters | 21,390 | 23.9 | 8.4129 → 6.9190 |
| torch.compile CPU f32 | 7,461 | 68.6 | 8.4130 → 6.9190 |
| MLX-LM all-bf16 | 27,444 | 18.7 | 8.4129 → 6.9166 |
| MLX-LM true f32 (`MLX_ENABLE_TF32=0`) | 17,128 | 29.9 | 8.4129 → 6.9126 |

On this shape SeeAI's f32 Metal package runs at **1.04× MLX-LM's
true-f32 throughput** and 0.65× its all-bf16 one (0.83× of torch.compile's
bf16 base); the CPU package is 0.39× of torch.compile CPU, where it was
0.40× on SmolLM-135M on 2026-10-15. The two SeeAI backends end within
5e-7 of each other.

**On GitHub's hosted runner, nightly.** The frontier job of `nightly.yml`
now runs on `macos-latest`: a self-hosted runner on this public
repository would run whatever workflow a fork's pull request brings.
Dispatch 41093112857 of the branch: a 3-core Apple M1 (Virtual), 7.5 GB,
MLX 0.32.2 on its paravirtual GPU, both matrices with every parity check
passing (`docs/ledger/f1-2026-10-30/hosted/`), tokens per second:

| row | SmolLM-135M (r8, int8 base) | dec_wide (r16, f32 base) |
|---|---:|---:|
| SeeAI `metal` | 878 | 6,656 |
| SeeAI `cpu` | 184 | 1,917 |
| torch.compile CPU f32 | 634 | 5,205 |
| MLX-LM all-bf16 | 1,181 | 6,249 |
| MLX-LM true f32 | — | 4,919 |

The VM's absolute numbers are not the M5's; the ratios inside one run are
the nightly trend. PyTorch MPS is not among them: on the paravirtual GPU
torch 2.14's MPS evaluation fails to build a Metal pipeline over
cooperative tensors (the Metal 4 tensor-op family, which SeeAI's relaxed
GEMM library cannot build there either), so the MPS rows stay on real
hardware, above. The first two dispatches found two bugs in the job, both
fixed: its compile steps wrote no `report.json` for the seeml rows to
read, and an MPS row aborted each matrix at its first framework row. The
schedule runs the job once the repository variable
`SEEML_FRONTIER_NIGHTLY` is `true`.

### The loss on the GPU, and the dispatch model measured (F8 #139, 2026-10-15)

Softmax cross-entropy (opcodes 11 / 12) runs on Metal: one simdgroup per
row over the 49,152 logits with the fixed shuffle trees, the row losses
folded in order by a compensated single-thread kernel into the loss slot
(the CPU folds in f64; two Metal runs are byte-identical and the loss
agrees with the CPU inside 1e-5, the probabilities inside 1e-4 — the
CPU's serial f32 row sum over 49,152 terms is the less accurate of the
pair). The train-only profile of the SmolLM-135M package now shows **no
`cpu opcode 11` or `12` row**. Two CPU-resident rows remain, and one of
them still drains: the embedding gather (41) is instruction 0 of the
step, with nothing pending; the RoPE angle table (45) is instruction 14,
written into a transient slot the thirteen GPU instructions before it
just used, so the backend flushes and waits there every step — the span
table below shows it as a 16-dispatch command buffer per step, 0.8 ms of
GPU inside 4.8 ms of wall, about 4 ms (1.4 %) per step. The acceptance
line "no CPU-resident opcode in the train program" is therefore not met
yet; porting the angle table (a kernel over B·S·H·d/2 angles) is the
follow-up, and the gather can go with it. The loss kernels cost 4.0 +
1.5 ms where the CPU took 7.4 + 1.8 — and the measured step did not move
(exact 287.2 → 288.4 ms, relaxed 203.3 → 201.2), so the mid-step drain the
review priced at "≈5 % plus the drain itself" was worth about 1 %. The
gradient now descends from GPU-computed probabilities: the 300-step
Metal endpoint moved from 4.013721 to 4.014309 against the CPU's
4.013742, so the run-level CPU–Metal agreement is 1.4e-4 relative where
it had been 5e-6 with the loss on the CPU (the twin test's 1e-5 is on
identical inputs; this is the number the two runs reach by themselves).

The dispatch model, measured without serializing (`SEEML_METAL_SPANS=1`:
per command buffer, the GPU's busy span against the CPU wall from first
encode to completion). One command buffer per training step, 3,862
dispatches (exact) / 3,355 (relaxed):

| package | dispatches / step | GPU busy (ms) | CPU wall (ms) | outside the GPU | Σ per-kernel spans (serialized profile) | gaps inside the busy span |
|---|---:|---:|---:|---:|---:|---:|
| exact | 3,862 | 276.2 | 277.9 | 1.7 ms (0.6 %) | 221.5 | 54.7 ms (19.8 %), 14 µs per dispatch |
| relaxed | 3,355 | 192.4 | 194.2 | 1.7 ms (0.9 %) | 157.6 | 34.8 ms (18.1 %), 10 µs per dispatch |

(The 2,462 + 1,400 pair is the first step, split where the loss forward
grew the row scratch and reopened the encoder.) One finding is firm:
**encoding is not the cost**. The CPU hands the GPU a step's worth of
dispatches 1.7 ms before the GPU finishes them, so the "≈27 % outside any
kernel" the review inferred from the step-timing split is not CPU time,
and a scheduling phase that reorders instructions would recover none of
it. The other needs a denominator the serialized profile does not give.
The GPU is busy 276 ms per step; the kernels' own spans, summed from the
profile taken after this port, are 220.8–221.5 ms over four runs (relaxed
156.6–157.9), which would make the serial encoder's gap between kernels
~55 ms, 14 µs per dispatch, 20 % of the step. But the profile taken
before the port — the same GEMM, LoRA and norm kernels, the loss on the
CPU — summed to 260.2 ms (relaxed 172.4), a 15 % swing with no change to
those kernels: one command buffer per instruction lets the GPU clock
down in the gaps, and how far depends on what sat in them (here a 9 ms
CPU loss per step). Against that profile the gap is ~20 ms, 7 %. So the
honest statement is a range, **7–20 % of the step between kernels**,
straddling the issue's 10 % line, and the serialized profile cannot
resolve it. The direct experiment can: F7's step 1 removes the 7,174
`k_scale` dispatches a profile counts (one per adapter per pass) with no
other change to the step, so the real step's movement per dispatch
removed is the per-dispatch cost; F7 opens with that measurement. What
is already decided: a concurrent dispatch type is not the answer (the
serial encoder is what keeps two runs byte-identical without barriers),
and for SeeAI S6 (#152) the time outside kernels, whatever its size, is
per-dispatch latency rather than ordering, so scheduling stays a
function inside selection and fusion owns the lever.

### Measurement rules, and the rows they were missing (F9 #140, 2026-10-15)

Three rules, each learned from a decision taken on the wrong object
(the 2026-09-24 systems review):

1. **Kernel decisions are taken on the train-only Metal profile**
   (`SEEML_METAL_PROFILE=1 --val-frac 0 --eval-every 0`): with validation
   on, the evaluations' forward passes outnumber the backward ones many to
   one (30 : 4 in the profile F7 and F8 were first priced from), and every
   per-family share reads too forward-heavy. The profile's header now counts
   the passes it saw, so a reader can tell which kind of profile it is.
2. **CPU decisions are gated on the real-package row** (the SmolLM-135M
   package from the HF import, `model_update --backend cpu`, the frontier
   table above); the `tok_smollm135m_q8` bench fixture is a regression
   canary — it moves when the kernels move — not a baseline. Its under-read
   is explained below.
3. **The gate's share of the update is a reported number**: every package's
   `--report` carries a `lifecycle` object (plan load and validation with
   the source-model bind, the dataset, training, the seconds inside every
   evaluation, merge, commit, the whole wall), and `frontier_run.py` copies
   the 300-step run's split into its SeeAI rows.

**The per-column int8 row, rerun.** Per-tensor int8 cost +0.10–0.14 nats
of validation loss at step 0 on every model (the 2026-09-22 row); E12
(#128) landed per-column scales and the row was never rerun. The Real
Analysis Delta study of 2026-09-28 (`out/realanalysis-2026-09-25/`; its
`results.json` and manifest in `docs/ledger/realanalysis-2026-09-25/`) ran it on SmolLM-135M, the runtime gate's own validation loss,
300 steps, the docs corpus:

| base storage | step 0 | step 300 | vs f32 at 300 |
|---|---:|---:|---:|
| f32 | 1.7156 | 1.0800 | — |
| int8, per-column scales (E12) | 1.7156 | 1.0846 | +0.0046 |
| int8, per-tensor scales (pre-E12) | 1.8335 | 1.0961 | +0.0161 |

Per-column scales close the step-0 gap entirely (the gate scores the
shipped f32 model plus the update, so the base rounding no longer enters
the "before") and leave 0.005 nats at step 300, a quarter of the
per-tensor residual; no follow-up issue is needed.

**Tier D, the gate's share of the update wall.** The real SmolLM-135M
package, 300 steps, the 10 % held-out split evaluated before and after
(`--eval-every 0`), from the runner's `lifecycle` object:

| backend | wall (s) | plan load + validate + source bind | dataset | training (incl. evaluations) | the two evaluations | merge | commit | gate's share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `metal`, exact | 91.0 | 0.29 | 0.00 | 88.9 | 3.51 (1.75 each) | 0.13 | 1.65 | 3.9 % |
| `metal`, relaxed | 66.2 | 0.45 | 0.01 | 63.9 | 3.56 | 0.13 | 1.69 | 5.4 % |
| `cpu`, exact | 514.5 | 0.44 | 0.00 | 512.4 | 18.3 (9.15 each) | 0.14 | 1.55 | 3.6 % |

Two evaluations are 3.6–5.4 % of a 300-step update; the plan loads in
under half a second (the 39.5 s "lifecycle intercept" of the F2 CPU run
was its two evaluations and the 5-step regression's own fixed costs, not
the plan). The default `--eval-every auto` evaluates every `steps / 10`
steps, 30 periodic evaluations plus the two: on this package that is 56 s
of a 147 s Metal run (38 %) and 293 s of an 807 s CPU run (36 %) — the
best-state tracking E9 bought is paid for in evaluations, and a product
run should size `--eval-every` against the 1.75 s (Metal) / 9.2 s (CPU)
an evaluation of a 53-record split costs. `torch.compile`'s 40–54 s
Inductor warm-up (6–9 s when its cache is warm) is the counterweight on
the other side of the table.

**The fixture's under-read, explained.** `tok_smollm135m_q8` compiles
to a plan of exactly the real package's size (298,663,936 bytes, 3,309
training instructions, the same arena), so its per-step cost is the
model's. Run on 2026-10-16 on the same host, the same code and the same
`--threads 10` as the real-package row above, with the row's own `5→15
--repeats 1` geometry, the fixture reads 1,603 ms (319 tok/s; forward
647 ms, backward 934, optimizer 12) against the package's 1,514 ms (338):
a 6 % gap, inside what a single 5→15-step slope resolves (the fixture's
own lifecycle intercept came out negative on that run). The 233 and 269
against 332 of the earlier table were readings of different code states
— fixture rows from 2026-09-15 and the days after E1 against a package
row taken on 2026-09-22 — not a property of the fixture. The rule stands
regardless: the fixture is the canary that moves when the kernels move;
the real package sets the baseline.

### The LoRA lowering, steps 1 and 3, and the per-dispatch cost (F7 #138, 2026-10-19)

The rank-r scale is the GEMM's own alpha (plan v19): the grafter sets
`alpha` on the `t@B` matmul, autodiff carries it onto `dt = dC@Bᵀ` and
`dB = tᵀ@dC`, and the lowering writes it into the instruction's `imm`
word — no `kScale` instruction remains in the train program (3,309 →
2,887 instructions on SmolLM-135M, one per adapter per pass). The CPU
applies it where the scale instruction it replaces sat (folded into A on
the NN and TN cores, on the finished product on the NT core), so the CPU
plan is byte-identical for every alpha; Metal applies it in the write-back,
identical for the default power-of-two 16/8. Step 3 then folds the GEMM
addend into the exact Metal kernels' write-back (flag 2048; `d + s` over
the finished dot product, the bits of the GEMM + `k_add_ew` pair it
replaces), so a LoRA site's forward and the dX backward are one dispatch
each instead of two. Every stage below commits the same bytes as main's
package after 20 steps on both backends (CPU
`beb98417…`, Metal `0fef91ef…`; `out/f7-2026-10-19/*/id_sha.txt`), and
the "every alpha" claim was demonstrated, not argued: the demo MLP
compiled with `--lora-alpha 3 --lora-rank 4` (0.75, no power of two)
under main's compiler and this one commits the same bytes after 20 CPU
steps, while the two Metal runs differ at rounding level with the same
loss to six decimals (`out/f7-2026-10-19/alpha3/sha.txt`).

Train-only (`--val-frac 0 --eval-every 0`), the SmolLM-135M int8-base exact
package, Apple M5, every number from this session; GPU busy per step is
the training step's command buffer under `SEEML_METAL_SPANS=1` over three
runs, the step time the 40→160 slope with two repeats (`frontier_run.py`):

| state | train instr. | dispatches / step | GPU busy / step (ms) | outside the GPU (ms) | step (ms) | tok/s | LoRA family, share of kernel time | head LoRA / head GEMM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| main (`ee979e7`), the 2026-10-15 package | 3,309 | 3,862 | 275.4–277.7 | 1.72 | 288.4 (10-15) / 285.5 (today) | 1,775 / 1,793 | 37.3 % | 61 % |
| step 1: alpha in the GEMM | 2,887 | 3,443 | 273.6–275.5 | 1.50 | 285.8 | 1,791 | 37.0 % | 61 % |
| step 3: the addend in the write-back | 2,887 | 3,027 | 271.0–271.6 | 1.38 | 280.4 | 1,826 | 33.6 % | 34 % |

**The per-dispatch cost, measured** (the experiment F8's dispatch model
waited on). Step 1 removes 422 dispatches per step and nothing else: the
`k_scale` rows of the profile (8,440 over the 40-pass profile, 1.7 µs
each) were 0.72 ms of kernel span per step, and the GPU's busy span fell
2.0 ms (276.3 → 274.3 ms, means of three runs), so the serial encoder's
gap costs **about 3 µs per dispatch at the means**; the CPU's side of it
is 0.5 µs (outside-the-GPU time 1.72 → 1.50 ms per buffer). The
run-to-run spread is ~2 ms, so this experiment alone allows 0–8 µs; step
3 below bounds it independently — 416 dispatches *and* their traffic
bought 2.9 ms, so a dispatch costs at most 7 µs even if the traffic were
free — and the two together put it at **0–7 µs**. Over the 3,443
dispatches of the step-1 step that is ≈10 ms at the means, **≈4 % of
the step**, and ≤8 % at the ceiling — the "7–20 %" the serialized
profile could not resolve lands at its low end, below the 10 % line
across the whole range. The
train-only profile prices the family at 37 % of kernel time with every
rank-8 shape counted (the A-projections' `512x8x576` and dB's `576x8x512`
rows included) — the ≈36 % the forward-weighted profile read (F9) holds.

**Step 3's rows** (`SEEML_METAL_PROFILE=1`, µs per dispatch, before →
after the fold): `512x1536x8` nn 155 → 92, `512x576x8` nt 51 → 42, nn
46 → 37, `512x1536x8` nt 154 → 107, the head's `512x49152x8` 5,105 →
2,847; 416 dispatches and one activation-sized pass per site gone, GPU
busy −2.9 ms, the measured step −5.4 ms. The rows are still
occupancy-bound — `512x1536x8` moves its 6 MB of C and D in 92 µs, 65
GB/s against the issue's ≥100 GB/s target — so the small-N kernel
rewrite proper (step 3's second half), step 2 (batched A-projections,
which needs strided operands in the ISA) and step 4 (the K-extension,
certified) remain. Against F1's rows the exact Metal package now stands
at 1,826 tok/s: 0.82× MLX-LM's true-f32 2,240 and 0.40× its all-bf16
4,590; the relaxed package was not re-measured this round.

### No CPU-resident opcode in the train step, and the fusion verdict (F8 #139, 2026-10-19)

The two CPU-resident instructions the 2026-10-15 port left — the RoPE
angle table (45), instruction 14 of the step, whose write into a
transient the GPU had just used flushed and drained the queue every
step, and the embedding gather (41), instruction 0 — run on the GPU:
`k_rope_table` is one thread per position running the rotation kernels'
own recurrence through the same `cos` / `sin`, so a rotation through the
table computes the bits of one that recomputes (the twin test asserts
it bitwise), the rotation kernels read it, and `k_embed_fwd` is the
gather. The train-only profile of SmolLM-135M shows no `cpu opcode` row,
and the step is one command buffer:

| state (train-only, M5, this session) | command buffers / step | dispatches / step | GPU busy (ms) | wall per step's buffers (ms) | step (ms) | tok/s |
|---|---:|---:|---:|---:|---:|---:|
| F7 steps 1 + 3 | 2 (the table's drain: 13 dispatches, 0.8 ms GPU inside 4.9–5.0 ms wall) | 3,027 + 13 | 271.0–271.6 + 0.8 | 277.2–278.0 | 280.4 | 1,826 |
| F8: table and gather on the GPU | 1 | 3,039 | 272.6–274.1 | 274.0–275.5 | 278.8 | 1,837 |

The drain was worth the 4 ms its wall said (the 13-dispatch buffer's
82 % outside the GPU) and the step moved 1.6 ms; the table kernel is 9
µs, the gather 13 µs — the busy column's rise against step 3 is the ~2
ms run-to-run spread, not those 22 µs. Committed models are byte-identical to main's
package on both backends. What stays on the CPU: the MSE and KL losses
(not on the SmolLM step) and the tiled attention family (F3).

**The fusion verdict for the GPU, from F7's experiment.** Step 2's
"7–20 % of the step between kernels" could not be resolved by the
serialized profile; F7 step 1 resolved it directly — 422 dispatches
removed per step with no other change, 0.72 ms of kernel span, 2.0 ms
of GPU busy, so **about 3 µs per dispatch at the means**, and 0–7 µs
once the run-to-run spread and step 3's independent ceiling (416
dispatches plus their traffic bought 2.9 ms) are taken together — ≈10 ms
across the 3,443 that remained, **≈4 % of the step**, ≤8 % at the
ceiling, below the issue's 10 % line across the range. `kFusedMap` is
therefore not extended to
Metal for the dispatch count's sake. The lever on the GPU is bytes per
kernel: the addend fold (416 dispatches and one activation-sized pass
per LoRA site gone) moved the step 5.4 ms where the scale removal moved
it 0.3–2.6 ms, because it removed traffic — and that is the E4 case
(2–6 % on the CPU) on both backends, keyed on memory, not dispatches.
For SeeAI S6 (#152): scheduling stays a function inside selection,
decided. Not measured this round: the per-program (train / eval / merge)
table and the `dec_wide` row.

### The int8 base on the CPU matrix units (F4 #132, 2026-10-19)

The shipped package is the int8-base one, and until today only an
f32-weight relaxed GEMM took the Accelerate exception (#136). Now a
relaxed `kGemmNNQ8` / `kGemmNTQ8` widens its weight panel by panel —
K × nc columns of W for the forward, nc rows of W read as [N, K] for dX,
at most 4 MiB of f32 at a time, the per-column scale applied as each
element widens — into one backend-owned buffer and hands each panel to
SGEMM (the AMX / SME units). The products are f32 over the exact int8
levels, so they sit inside the bound the certificate priced for the
relaxed site (Metal rounds the activation to bf16 first; SGEMM rounds
nothing); a bf16 base stays on the portable kernels. The emitted
`build.sh` of a relaxed plan already sets `SEEML_ACCELERATE` on Apple
hosts, so the int8 package takes the path with no new switch.

Measured with `frontier_run.py` (the 40→160 slope, one repeat, then the
300-step quality run), the SmolLM-135M int8-base package compiled exact
and relaxed from this tree, certified (`gemm.relaxed` observed 6.2e-3
against 2⁻⁷, site tolerance 1e-4 as on 2026-10-15), same M5, 10 threads:

| package | step (ms) | tok/s | validation 0 → 300 | committed model |
|---|---:|---:|---|---|
| exact int8 (the shipped path until today) | 1,591.6 | 322 | 4.5743 → 4.01374 | `bac5fa02…` |
| relaxed int8 on Accelerate, run 1 | 776.8 | 659 | 4.5743 → 4.01378 | `d459b541…` |
| relaxed int8 on Accelerate, run 2 | 761.3 | 673 | 4.5743 → 4.01378 | `d459b541…` |

**2.05–2.09× the exact package**, the two relaxed runs commit
byte-identical models, and the 300-step endpoint is 1.0e-5 relative
from the exact one. Against F1's `torch.compile` CPU row (852 tok/s,
601 ms) that is **0.77–0.79×** — the f32-base package's 0.85–0.89×
(#136) less the cost of widening 262 MB of int8 twice a step — just
under the issue's ≥ 0.8× line. What would cross it is widening the head
once per step instead of once per GEMM (the forward and the dX product
widen the same 113 MB), or SME kernels that consume int8 directly
(option A); both stay open in the issue.

### The LoRA family's Metal kernels, off the issue floor (F7 #138 step 3, second half, 2026-10-19)

The rank-8 family's kernels were load-issue-bound and, at two sites,
reading one cache line per lane: the K ≤ 16 form moved C and the addend
one float per thread; the N ≤ 16 form issued 16 clamped loads of B per
k per lane for 8 columns; the transposed-A rows form (`dB = tᵀ@dC`,
`A[k, m]` with the lanes striding k) and the untransposed-B columns
form (`dA = Xᵀ@dt`, `B[k, n]` likewise) touched a line per lane per
step. Now: the K ≤ 16 form computes four consecutive outputs per thread
and moves B's row, D and C as 16-byte vectors where aligned; the rows
and columns forms keep 8 accumulators at a rank-8 site and read an
8-wide B row as two vectors; and two staged forms (`_rows_tg`,
`_colsg_tg`: 8 simdgroups own 8 rows or columns and load the [32 k × 8]
block through threadgroup memory) replace the strided reads. Every form
keeps its per-output reduction order — serial k, or lane l over k ≡ l
(mod 32) and the same shuffle tree — so the 20-step committed model is
**byte-identical** on Metal (`0fef91ef…`, the same bytes as main's
package) and on the CPU.

| row (`SEEML_METAL_PROFILE=1`, µs per dispatch) | before | after |
|---|---:|---:|
| `k_gemm_nn_small 512x1536x8` (forward u, with the addend) | 92.1 | 43.7 |
| `k_gemm_nn_small 512x576x8` | 36.7 | 19.9 |
| `k_gemm_nt_small 512x576x8` (dX's adapter term) | 42.1 | 23.6 |
| `k_gemm_nn_rows 512x8x576` (the A-projection) | 35.7 | 16.4 |
| `k_gemm_tn_rows 576x8x512` → `_rows_tg` (dB) | 38.1 | 26.5 |
| `k_gemm_tn_colsg 8x576x512` → `_colsg_tg` (dA) | 38.6 | 25.7 |
| `k_gemm_nn_small 512x49152x8` (the head's forward) | 2,855 | 1,882 |
| `k_gemm_nt_rows 512x8x576` (dt = dC@Bᵀ, scalar B loads) | 42.3 | 37.7 |

Train-only, M5, this session: GPU busy per step 272.6–274.1 → **238.1–242.8
ms**, the measured step 278.8 → **245.5 ms**, **1,837 → 2,085 tok/s**; the
LoRA family 33.6 → 24.1 % of kernel time (every rank-8 shape counted);
3,039 dispatches as before. Against F1's rows the exact Metal package
now stands at 0.93× MLX-LM's true-f32 2,240 and 0.45× its all-bf16
4,590. The `nt_rows` sites (`dt`, B transposed: 8 scalar loads per k
per lane, 512 simdgroups in flight) moved least and are the next floor,
with step 2 (one A-projection per block) and step 4.

### The scale ladder's first two rungs (F5 #133, 2026-10-20)

SmolLM2-360M and Qwen2.5-0.5B through `export_model.py --hf` over today's
docs tree (603 records of 129 ids), compiled int8-base with the SmolLM-135M
recipe (LoRA r8, 512 tokens per step), packaged with `.incbin`, and run
by `frontier_run.py` on the M5 beside `torch.compile` on MPS in f32 over
the same records — the first time either rung has a parity row. The
compile report now states the arena's three segments (`persistent_bytes`,
`io_bytes`, `transient_bytes`; F5's first executable item), so the part
rematerialization would shrink is a number, not an inference:

| rung | adapters | plan | int8 rodata | arena | persistent / io / transient | peak RSS | compile |
|---|---:|---:|---:|---:|---|---:|---:|
| SmolLM-135M (S=128) | 211 | 299 MB | 262 MB | 1.58 GB | 36.3 MB / 4 KB / 1.54 GB (97.7 %) | 1.9 GB | 0.6 s |
| SmolLM2-360M | 225 | 653 MB | 592 MB | 3.19 GB | 60.8 MB / 4 KB / 3.13 GB (98.1 %) | 5.75 GB | 1.45 s |
| Qwen2.5-0.5B | 169 | 1.15 GB | 1.07 GB | 4.23 GB | 71.0 MB / 4 KB / 4.16 GB (98.3 %) | 8.34 GB | 2.59 s |

The arena column is the binder after one fix the split exposed: the
F7 step-1 package had grown SmolLM-135M's arena from 1.565 to 1.665 GB,
and the plan's layout showed why — the 64-byte loss slot, a pinned value
placed first-fit at its birth, landed in the hole the dead 100 MB
base-logits buffer had just left, so the probabilities buffer the next
instruction writes could not take it. Pinned values (the loss slot, the
parameter gradients, the merge deltas) are now bound first, below the
transient scan, which changes no bit (the 20-step committed model is the
baseline's on both backends) and gives 1.58 GB at 135M, 3.19 at 360M
(−80 MB), 4.23 at 0.5B (−288 MB) and 4.12 at 135M/S=2048 (−390 MB); the
peak RSS column was measured before the fix. Peak RSS is arena + plan +
the mapped f32 source file the eval program scores (1.8 GB at 360M, 2.65
GB at 0.5B), so it runs 1.8× the arena at these rungs — the same bytes
MLX-LM and PyTorch hold as their f32 weights. The transient segment is
the ladder's problem: it is 98 % of the arena at every rung and grows
with width × depth × tokens, so a linear read puts 1.5B past 12 GB and a
16 GB device needs rematerialization (step 2) or a smaller batch to hold
it.

| rung | SeeAI `metal` (ms / tok/s) | SeeAI `cpu` | `torch.compile` MPS f32 | validation 0 → 300: SeeAI metal / torch |
|---|---:|---:|---:|---|
| SmolLM2-360M | 527.3 / 971 (09-22: 830) | 3,971 / 129 (100-step quality run) | 455.5 / 1,124 | 4.09896 → 3.6443 / 4.09896 → 3.6310 |
| Qwen2.5-0.5B | 705.4 / 726 (09-22: 636) | 5,396 / 95 (slope marked suspect) | 649.3 / 789 | 4.35057 → 3.9566 / 4.35058 → 3.9510 |

Every rung starts from the same validation loss as the torch row to five
decimals and ends within 0.013 nats of it after 300 steps, the same band
as the 135M row (F1). The Metal rows are 0.86× and 0.92× of
`torch.compile`'s f32 MPS rows — closer than at 135M (0.99×... see the
intro) because the frozen GEMMs grow faster than the LoRA family that F7
has been working on. The CPU rows carry the exact kernels; the relaxed
int8 path (F4) would halve them. Not done: the 1.5B rung (needs step 2
and 3 of the issue, and #158's plan loading above the 1.8 GB link limit),
and the step-0 estimate-vs-exact ratio (the accountant's N29, S1).

### Tiled attention on Metal at S = 2048: the port, and why it is slow (F3 #131, 2026-10-20)

SmolLM-135M exported at S = 2048 over the docs tree (37 records), 2,048
tokens per step, compiled tiled and cached; MLX-LM and torch.compile at
the same tokens per step on the same M5 (`out/f7-2026-10-19/f3`):

| run | step (ms) | tok/s | arena / peak | validation 0 → 300 |
|---|---:|---:|---|---|
| SeeAI `metal`, tiled, per-row kernels (step 1, 20-step run) | 9,763 | 210 | 4.12 GB / 5.5 GB RSS | 3.7054 → 3.4855 (300-step row, first port) |
| SeeAI `metal`, tiled, blocked kernels (step 2, first form, 20-step run) | 3,473 | 590 | 4.12 GB | same bytes as the per-row form |
| SeeAI `metal`, cached | 1,531 (row) / 1,659 (20-step, same session as the blocked row) | 1,338 | 9.03 GB / 10.1 GB RSS | 3.7054 → 3.4855 |
| MLX-LM all-bf16 | 789 | 2,596 | 6.2 GB device peak | 3.7069 → 3.4748 |
| MLX-LM true f32 | 1,823 | 1,123 | 10.6 GB device peak | 3.7055 → 3.4801 |
| `torch.compile` MPS, bf16 base | 998 | 2,053 | 10.3 GB device peak | 3.7070 → 3.4741 |

The tiled family holds the memory line (less than half the cached arena,
below both frameworks' f32 peaks) and the step runs with no CPU-resident
opcode. The per-row kernels (step 1) were traffic-bound — every lane
streamed whole rows from L2, ~14 GB per kernel at this length, 75–90 ms
per layer per kernel. The blocked kernels (step 2, first form: a
threadgroup of 128 query or key rows, the other operand staged through
threadgroup memory 32 rows at a time, one thread per row in the CPU's
own summation order) cut that to 17.4 ms (forward), 36.2 (dQ), 25.4
(dK) and 10.9 (dV) per layer on the serialized profile — 2.7 s of the
3.45 s step, 2.8× faster than the per-row form and still 2.1× the cached
family, whose attention is batched simdgroup-matrix GEMMs. What binds
now is the scalar dot: one threadgroup-memory read per multiply-add, at
5–10 % of the GPU's rate. The next form is the same blocking with the
QKᵀ and PV products on `simdgroup_matrix` tiles — the fused flash-style
kernel the issue's step 2 names — which changes the reduction order and
so needs the certificate the issue provides for it.

### The relaxed tiled attention family: certified, then measured at S = 2048 (F3 #131 design item 2, 2026-10-30)

Plan v20 lets certified precision mark a tiled plan's training attention
relaxed (`kFlagRelaxed` on opcodes 47–50), and the Metal backend then
runs the blocked kernels' passes with every block's products on
`simdgroup_matrix` tiles: `k_attn_{fwd,dq,dk,dv}_tiled_mma`, head widths
up to 64 (`docs/runtime.md`). Two questions, two measurements
(`docs/ledger/f3-2026-10-30/`).

**Inside the certified bound.** `dec_wide` (V 4,096, D 512, H 8, S 256,
4 blocks, f32 base, LoRA r16 — the `frontier_run.py synth` checkpoint of
F1's row above) compiled `--attention tiled --precision certified-bf16`:
55 relaxed GEMMs and 16 relaxed attention instructions.
`certify_numerics.py certify` at its defaults grants it under the flagged
contract over five sites:

| site | observed relative error | any-order bound | tolerance |
|---|---:|---:|---:|
| attn.fwd.tiled | 2.5e-7 | 1.5e-5 | 1e-5 |
| attn.dq.tiled | 5.6e-7 | 3.9e-5 | 1e-5 |
| attn.dk.tiled | 3.6e-7 | 9.6e-5 | 1e-5 |
| attn.dv.tiled | 2.6e-7 | 3.6e-5 | 1e-5 |
| gemm.relaxed | 2.5e-3 | 1.2e-2 | 2⁻⁷ |

The 20-step free run's loss deviates by 2.5e-5 and its validation loss by
4.8e-6 relative, and the improvement gate passes on both arms. A
one-step `frontier_exec.py diff --cpp-backend metal` of the same plan ran
all 71 relaxed instructions on relaxed kernels, the attention sites'
worst relative error against the float64 reference 3.9e-7 to 9.0e-7 —
inside the diff's own 1e-5, as is every unrelaxed opcode's — and
`certify_numerics.py verify --observed` accepts it.

**What it buys at S = 2048.** SmolLM-135M at S = 2048 (the 10-20 export,
2,048 tokens per step, int8 base), compiled from this tree three ways; the
train program on `seeml-plan-probe --backend metal` with the shipped
kernels, in one window (a zero arena, three timed runs after a warm-up,
nothing else running, the certification paused as for F1's row;
`--profile 2`, serialized, for the split):

| plan | arena | train program (ms, median) | tok/s | attention, serialized (ms) | GEMMs, serialized (ms) |
|---|---:|---:|---:|---:|---:|
| cached, exact | 8.64 GB | 1,548 | 1,323 | — | — |
| tiled, exact (the blocked kernels) | 4.12 GB | 3,341 | 613 | 2,493 (fwd 404, dQ 1,060, dK 711, dV 317) | 984 |
| tiled, certified precision (matrix-tile attention, relaxed GEMMs) | 4.12 GB | 1,102 | 1,858 | 469 (107, 176, 107, 79) | 753 |

The attention kernels run 5.3× faster on the serialized profile, which is
most of the train program's 3.0×; the relaxed GEMMs account for the rest.
The certified tiled plan now runs **1.40× faster than the cached family,
at less than half its arena** — the long-context form is no longer the
slow one. Windows on this host differ by a few per cent: an earlier one
the same day read cached 1,629, blocked 3,417 and certified 1,098 ms
(1.48×; `window2/`). The exact rows sit 4–7 % under the 10-20 twenty-step
package runs (cached 1,659 ms, blocked 3,473 ms), whose steps also hold
the feeder and the loss read-back the probe leaves out; both arenas sit
390,555,520 bytes under that day's compiles (9.03 and 4.51 GB). MLX-LM in
the same session at the same 2,048 tokens per step (`frontier_run.py
mlx`, 300 steps, its trainer's own step): 823 ms all-bf16 (2,487 tok/s)
and 1,732 ms true f32 (1,183 tok/s), so the certified tiled plan runs at
**0.75× MLX-LM's bf16 throughput and 1.57× its true-f32 throughput**. The
5 → 15 step package slopes of the first window read the exact plans
faster (cached 959 ms, blocked 2,961) — the optimism the 2026-09-22
section measured in short slopes — and are quoted nowhere else.

**Barriers, and the hosted M1.** The first form of these kernels handed a
simdgroup's scratch between its matrix and lane views with
`simdgroup_barrier`s. On GitHub's hosted Apple M1 (Virtual) GPU that form
failed the twin test at every head width up to 64 (PR #173's first CI
run, 41104700907): forward and dQ rows wrong and different run to run,
the stats, dK and dV right — and the two failing kernels are the two
whose lanes do the least threadgroup-memory work between rewriting a
block and the next `simdgroup_load`. The shipped kernels use threadgroup
barriers at those points (all in uniform control flow), and the hosted
runner's twin test passes with them. On the M5 they change no bit — the
one-step Metal diff of `dec_wide` repeats the report above exactly
(`diff_metal_shipped.json`) — and no time: serialized attention 469 ms
against the first form's 468 in the earlier window.

The probe now reads its arena image straight into the aligned allocation,
one resident copy as the engine holds. It used to stage the image in a
vector beside that allocation, twice the arena (17 GB for the cached
plan on this 16 GB host). The first window's tiled rows, taken with the
staging copy and the first-form kernels, read 3,426 and 1,212 ms.

### Rematerialization at three rungs (F5 #133 step 2, 2026-10-20)

The compile report now states the arena's three segments, and on every
rung the transient segment — the forward activations the backward reads,
held across the whole forward, plus adjoints and the merged deltas — is
98 % of the arena. `--remat on` (roadmap 2b) re-emits the cheap forward
ops whose results the backward reads — the RMSNorm outputs, `silu(gate)`,
the SwiGLU product, the embedding gather under the first norm; never a
GEMM or attention output — right before their first backward reader,
with the same opcode over the same operands, and rescans the transient
segment. The RoPE outputs and the residual adds are declined by the
pass's own rule (recomputing them would keep as many bytes alive as it
frees: pre-rotation Q and K, the o- and down-projection outputs, have no
backward reader). Compiled with `--data-batch 512 --loss xent
--lora-rank 8 --lora-alpha 16 --optimizer adamw --lr 1e-4 --lr-schedule
const --quantize-base --steps 300 --no-embed`, the shipped recipe, on
this host (`out/f5-2026-10-20/`, the six `report.json`s):

| model | remat | arena | persistent | IO | transient | train instrs | eval instrs | recomputed values / ops | declined |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM-135M (30 layers) | off | 1,665,464,320 | 36,292,608 | 4,096 | 1,629,167,616 | 2,887 | 907 | — | — |
| SmolLM-135M | on | **1,327,667,200** (−337.8 MB, −20.3 %) | 36,292,608 | 4,096 | 1,291,370,496 | 3,009 (+122) | 907 | 182 / 122 | 120 |
| SmolLM2-360M (32 layers) | off | 3,273,209,856 | 60,844,032 | 4,096 | 3,212,361,728 | 3,079 | 967 | — | — |
| SmolLM2-360M | on | **2,753,247,232** (−520.0 MB, −15.9 %) | 60,844,032 | 4,096 | 2,692,399,104 | 3,209 (+130) | 967 | 194 / 130 | 128 |
| Qwen2.5-0.5B (24 layers) | off | 4,513,902,592 | 71,000,064 | 4,096 | 4,442,898,432 | 2,383 | 799 | — | — |
| Qwen2.5-0.5B | on | **3,661,705,216** (−852.2 MB, −18.9 %) | 71,000,064 | 4,096 | 3,590,701,056 | 2,481 (+98) | 799 | 146 / 98 | 120 |

The recomputed ops are exactly four per block plus two (the first norm's
embedding gather and the final norm): 30 × 4 + 2 = 122, 32 × 4 + 2 =
130, 24 × 4 + 2 = 98. The eval program is the untouched primal snapshot
(same count, same opcodes); the persistent segment and the plan bytes
(rodata) do not move — the plan grows by the recomputes' instructions,
0–16 KB after page padding (unchanged at 135M). `--remat auto` left all three plans alone on this 16 GB host
(every plain arena plus its plan fits), which is why the rows are
`on`. Compile time is unchanged (0.8–3.2 s wall across the six).

Both SmolLM-135M plans packaged (`tool/pack_update.py --build`) and
trained 20 steps on the CPU (`SEEML_THREADS=10`, `--val-frac 0
--eval-every 0`): the committed models are **the same file**, SHA-256
`beb984171359a0a54fcffd892d6b8a710a5b81280c1ece86f3d2144e42b59e3a` for
both, and the runtime's `--report` lifecycle prices the trade:

| SmolLM-135M, int8 base, CPU, 20 steps | remat off | remat on |
|---|---:|---:|
| `train_s` (20 steps) | 32.81 | 35.60 |
| ms / step | 1,641 | 1,780 (+8.5 %) |
| peak RSS (`/usr/bin/time -l`) | 2,688 MB | 2,350 MB (−338 MB) |
| committed model SHA-256 | `beb98417…` | `beb98417…` |

The RSS falls by the arena saving to the megabyte (337.8 MB), the
one-allocation doctrine holding; the step costs the 122 recomputes — a
norm, a silu, a product and a gather per block, each one pass over an
activation — about 140 ms on this run, a single sample, so a bound, not a row.
Metal, run afterwards on the combined tree: the remat SmolLM-135M package
commits the baseline's bytes after 20 steps on Metal (`0fef91ef…`) and on
the CPU (`beb98417…`), the same SHA-256 as main's package. The table above
was measured before the binder fix of the previous section landed on the
same branch; with both, the arenas are 1.58 → 1.34 GB at SmolLM-135M
(−15.0 %), 3.19 → 2.77 GB at SmolLM2-360M (−13.1 %) and 4.23 → 3.69 GB at
Qwen2.5-0.5B (−12.8 %) — the two savings overlap by the part of the dead
buffers' holes the binder now reuses — with 182 / 194 / 146 recomputed
values as before (`out/f7-2026-10-19/gpu_checks`).

### The nightly gate's reds were the runner's CPU model, not the commit (P8 #165, 2026-10-22)

The Tier A gate went WARN on 2026-10-20 (`32c8ac6`), FAIL on 10-21
(`4b7ce89`) and green on 10-22 at the same `4b7ce89`, promoting the
baseline. Two measurements decide it. First, the 40 nightly `bench`
jobs from 2026-09-13 to 10-22 by the runner's CPU model (`host_key`,
`docs/ledger/p8-2026-10-22/nightly/runs-by-host.csv`). The commit was
`0832bdd` for the 21 nights from 09-25 to 10-15; the incident's commits
after it did change the CPU path (`ee979e7` → `32c8ac6` touches
`runtime/executor/gemm.cc` and `cpu_backend.cc`), which is why the
second measurement below holds the three commits on one host:

| runner CPU model (`ubuntu-latest`) | nights | `dec_v256_d128_s128` @1t rows/s | calibration rows/s | gate |
|---|---:|---:|---:|---|
| AMD EPYC 7763 | 19 (+1 before calibration) | 2,457 – 2,526 | 732k – 750k | 19 green |
| AMD EPYC 9V74 | 7 | 2,381 – 2,997 | 703k – 892k | 4 green, 3 WARN |
| AMD EPYC 9V45 | 2 | 3,688 – 4,034 | 1,186k – 1,215k | 2 WARN |
| Intel Xeon 8573C | 5 (+1 before calibration) | 1,551 – 1,820 | 740k – 853k | 4 FAIL, 1 WARN |
| Intel Xeon 8370C | 1 | 1,532 | 720k | WARN |
| Intel Xeon 6973P-C | 1 | 2,033 | 1,038k | WARN |

Every FAIL and every Intel WARN is an Intel host measured against an
AMD EPYC baseline — a 7763 night's (10-08 → 10-10, 10-16) or a 9V74
night's (10-20 and 10-21 against 10-19's: the 2,400 of
`dec_v256_d128_s128` @1t in those two gate logs is that reading; 10-12,
whose log is not in the ledger, against 10-11's by the promotion order).
The one other red, 10-14, is an AMD EPYC 9V45 against a 7763 night. Per
model, against the 7763's medians (`dec_v256_d128_s128` @1t / calibration
kernel): the 8573C reads 0.62 – 0.73× / 0.99 – 1.15×, the 8370C 0.62× /
0.97×, the 6973P-C 0.82× / 1.39×, the 9V45 1.48 – 1.62× / 1.59 – 1.63×
— the calibration ratio is not the fixture ratio between models, so the
normalization *adds* to the red. Within a model the calibration
holds — the 9V74 at 712k and at 889k reads `dec_v256_d128_s128` @1t at
2,395 and 2,997, the same 1.25× — and the 19 calibrated 7763 nights sit
within ±1.4 % of each other across six commits. The 10-20 → 10-22 sequence was Xeon 8370C,
Xeon 8573C, EPYC 7763; the two "consecutive" reds were two different
Intel hosts.

Second, the three commits on one host: `seeml-bench --threads 1,2,4` on
the Apple M5 (10 cores, macOS 26.6.2, `build/build.sh` with
`SEEML_BENCH=1`), the rows the gate named, calibration 854.0k / 853.6k /
853.8k rows/s (`docs/ledger/p8-2026-10-22/m5/`):

| fixture @ threads, rows/s | `ee979e7` (10-19 green) | `32c8ac6` (10-20 WARN) | `4b7ce89` (10-21 FAIL) |
|---|---:|---:|---:|
| `dec_v256_d128_s128` @1 / 2 / 4 | 4,709 / 7,597 / 10,546 | 4,685 / 7,646 / 10,545 | 4,718 / 7,694 / 10,576 |
| `dec_v512_d192_s32` @1 / 2 / 4 | 3,415 / 5,613 / 8,045 | 3,421 / 5,732 / 8,062 | 3,447 / 5,690 / 8,025 |
| `mlp_128x1024x2` @1 / 2 / 4 | 7,488 / 12,246 / 17,824 | 7,597 / 12,391 / 18,031 | 7,620 / 12,377 / 15,506 † |
| `dec_v256_d128_s32` @1 / 2 / 4 | 6,651 / 10,118 / 11,090 | 6,598 / 10,084 / 12,789 ‡ | 6,688 / 10,219 / 12,670 ‡ |

Of the 18 rows the harness writes, 16 spread by at most 2.2 % across the
three commits (`dec_v512_d192_s32` @2 is the widest at 2.12 %); two do
not. † read with four artifact downloads running beside it; re-measured
quiet, twice, the fixture alone (`m5/mlp4-*.json`): `ee979e7` 17,900 /
17,910, `4b7ce89` 18,024 / 17,997 — +0.6 %. ‡ is 15.3 % and 14.3 %
*faster* than `ee979e7` at the two red commits and was not re-measured;
the 10-20 gate named the row red at −15.3 %, so it runs opposite to the
red and does not support a regression, but it is unexplained. The reds
were variance of the host class, not a regression; nothing is filed
under a root cause.

What changed: `bench_compare.py` names the host a report measured on
(`host_arch`: the CPU model and its core count) and refuses a baseline
from another (`--across-hosts` to compare anyway); `nightly.yml` runs the
harness first, then restores the rolling baseline and the gate state
under `bench-rolling-<generation>--<host>--<release>--<policy>--<calibration
kernel>--` (`--cache-key`), so each of the six models in rotation meets
its own baseline and a release, policy or calibration change re-seeds
every host at once; the state is saved after every gate, failed ones
included, and a cleared red names both commits. The epoch is not cached:
each host's is a report committed at `docs/ledger/bench-epochs/` (the
7763's 10-22 night and the 9V74's 10-19 night, both green), so eviction
cannot roll it forward; a host without one runs the rolling gate only,
with a notice, and so does a host whose epoch was measured under another
kernel policy or calibration kernel, until it is re-pinned. One limit, stated: an Actions cache unused for seven days
is evicted, so the rolling baseline of a model that appears rarely (the
9V74 up to eight days apart, the 8573C nine, the 9V45 three weeks, the
8370C and 6973P-C once each so far) re-seeds after a gap, and that night
is a seed, not a verdict; replayed with per-host caches, 10 of the 35
calibrated nights would only seed. The committed epoch still compares
on the 7763 and the 9V74 on every visit. The P5 assumption
is restated in "Measurement discipline": the calibration normalizes a
runner's speed within a CPU model, not the ratio between models. Raw
artifacts of the four runs in `docs/ledger/p8-2026-10-22/nightly/`.

### The relaxed int8 CPU step past 0.8× of `torch.compile`, with the same bits (F4 #132, 2026-10-23)

Three of F4's four open lines, on the 2026-10-19 relaxed int8 SmolLM-135M
plan (`c3952907c9e76a72`, 419 relaxed GEMMs, certified then), Apple M5,
macOS 26.6.2 (`docs/ledger/f4-2026-10-23/`).

**Determinism.** The 10-19 package committed after 20 steps (`--val-frac
0.1 --eval-every 0 --force`) at four settings of the two thread pools —
SeeAI's (`SEEML_THREADS`) and Accelerate's (`VECLIB_MAXIMUM_THREADS`):
fully serial (1 / 1), serial pool with Accelerate's default, 8 threads
and 10 threads. All four commit `025f3f3c…` (`sha_threads.txt`). A new
system test, `UpdateSystem.RelaxedCpuBitsAreThreadCountInvariant`,
trains the relaxed f32- and int8-base plans of a small decoder at one and
eight pool threads and compares the loss curve and the persistent
segment byte for byte.

**Where the step went.** A `sample` of the package mid-training
(`cpu_samples.txt`, `main_thread.txt`) did not support the issue's
hypothesis that widening the int8 base twice a step was the cost: the
widening was 2.7 % of the busy samples. The calling thread spent 58 % of
the step inside `cblas_sgemm` while the nine pool workers waited 75 % of
the time, and an SGEMM microbenchmark at the model's shapes
(`sgemm_panels.txt`) found the reason. The int8 path hands SGEMM
column panels bounded at 4 MiB of f32, and each panel spans the full
reduction, so on the LM head's dX product (512 × 576 × 49,152, the
vocabulary as K) the budget left 21 columns per call: 28 skinny SGEMMs at
160–210 GFLOP/s, 138–181 ms, where 341-column panels (a 64 MiB budget)
run at 765–840 GFLOP/s in 34–38 ms — and the package's own profile with
the 256-column floor below reads 817 GFLOP/s, 35.5 ms. Every other shape
already ran at 780–1,050 GFLOP/s.

**The change.** `AccelerateGemmQ8` now gives every call at least 256
output columns (a 50 MB panel at the head; each output element is still
one call's full-K dot), and the cached attention's double-precision score
and dP dot products run eight keys at a time, each accumulated in its own
c order — a float × float product is exact in double, so a fused and an
unfused add round the same sum, and the bits are the one-key loop's. Both
are bitwise-neutral by test: the 10-19 plan on the new runtime commits
`025f3f3c…` after 20 steps and `d459b541…` after the 300-step quality
run, the 10-19 binaries' bytes (`row_new_*.json`).

| run (same plan, `frontier_run.py seeml`, 40 → 160 slope, 10 threads) | step (ms) | tok/s | validation 0 → 300 | committed model | peak RSS |
|---|---:|---:|---|---|---:|
| 10-19 runtime, run 1 | 776.8 | 659 | 4.5743 → 4.01378 | `d459b541…` | 2.69 GB |
| 10-19 runtime, run 2 | 761.3 | 673 | 4.5743 → 4.01378 | `d459b541…` | 2.69 GB |
| today's runtime, run 1 | 662.7 | 773 | 4.5743 → 4.01378 | `d459b541…` | 2.74 GB |
| today's runtime, run 2 | 678.4 | 755 | 4.5743 → 4.01378 | `d459b541…` | 2.74 GB |

Against F1's `torch.compile` CPU row (852 tok/s, 601 ms; measured
2026-09-22 on this host, not re-run today — torch is not installed in
this session's environment) that is **0.89–0.91×**, past the issue's ≥ 0.8×
line, at the cost of 50 MB of resident panel.

**GEMM GFLOP/s at SmolLM shapes**, timed against the committed object:
`seeml-plan-probe --profile 5` on the train section of four plans
compiled from this tree (int8 and f32 base, exact and certified-bf16),
the arena staged by `frontier_exec.py`, CPU backend, 10 threads, the
backend flushed after every instruction (`gemm_profile.json`,
`gemm_table.md`). The frozen-weight shapes, per call family:

| plan | NN fwd (512×1536×576 / 512×576×576 / head 512×49152×576) | NT dX (512×576×1536 / 512×576×576 / head 512×576×49152) | profiled step |
|---|---|---|---:|
| int8 base, exact (portable q8 kernels) | 315 / 281 / 268 GFLOP/s | 229 / 218 / 174 | 1,558 ms |
| int8 base, relaxed (SGEMM over widened panels) | 781 / 804 / 884 | 763 / 779 / 817 | 661 ms |
| f32 base, exact (portable kernels) | 257 / 236 / 215 | 239 / 217 / **74** | 1,939 ms |
| f32 base, relaxed (SGEMM) | 767 / 864 / 972 | 699 / 623 / 969 | 682 ms |

The relaxed family runs the frozen products at 2.5–11× the portable
kernels, and with the panel floor the int8 package is now level with the
f32 one. The exact f32 head dX product at 74 GFLOP/s is the portable NT
kernel's weakest shape (K = 49,152), and the next exact-path lever;
the rank-8 adapter products (TN 8 × 576 × 512, 38–46 GFLOP/s) are
skinny by construction. Option A (native SME kernels) stays open.

### Dispatch overhead of the eval and merge programs, and `dec_wide` (F8 #139, 2026-10-23)

`SEEML_METAL_SPANS=1` on two packages compiled from this tree, Metal,
Apple M5, 20 (SmolLM-135M, int8 base, exact) and 50 (`dec_wide`: V 4,096,
D 512, H 8, S 256, 4 blocks, f32 base, LoRA r16, from `export_model.py
--demo-decoder`) training steps with `--val-frac 0.1 --eval-every 0`, so
each run has a train, an eval and a merge program; the command-buffer
rows are told apart by dispatch count (`docs/ledger/f8-2026-10-23/`):

| plan | program | dispatches per buffer | buffers | GPU per buffer | outside the GPU | share |
|---|---|---:|---:|---:|---:|---:|
| SmolLM-135M | train step | 3,039 | 20 | 233.6 ms | 1.51 ms | 0.6 % |
| SmolLM-135M | eval batch (steady) | 998 | 25 | 95.8 ms | 0.97 ms | 1.0 % |
| SmolLM-135M | eval, first batch | 996 | 1 | 78.9 ms | 144.5 ms | 64.7 % |
| SmolLM-135M | merge | 422 | 1 | 17.4 ms | 0.79 ms | 4.3 % |
| `dec_wide` | train step | 403 | 50 | 27.7 ms | 0.39 ms | 1.4 % |
| `dec_wide` | eval batch (steady) | 140 | 51 | 10.1 ms | 0.30 ms | 2.8 % |
| `dec_wide` | eval, first batch | 138 | 1 | 18.2 ms | 17.8 ms | 49.4 % |
| `dec_wide` | merge | 58 | 1 | 2.0 ms | 0.76 ms | 28.0 % |

Across all buffers the time outside the GPU is 2.30 µs per dispatch on
SmolLM and 1.93 µs on `dec_wide` (2.7 % of the wall on both). The steady
programs agree with the train-program verdict of 2026-10-19 — ordering
or batching dispatches has little to recover. Two exceptions: the merge
of a small plan is a fixed ~0.8 ms of encoding and synchronization
against 2 ms of GPU work, which matters only for adapter-only packages
(F6), and the *first* eval batch of each run pays 18–145 ms outside the
GPU before the steady state. A plausible cause, not yet measured: that
batch is the first to read the shipped f32 weights through the
zero-copy source-model mapping (E12), so it takes the page faults on
704 MB at SmolLM. Once per run, it is part of the gate's cost (F9's
lifecycle row), not of the step.

### The relaxed package on the F7-era kernels, beside MLX-LM in the same session (F2 #130 / F7 #138, 2026-10-24)

F2's and F7's shared open line: the certified-bf16 SmolLM-135M int8
package re-measured on today's Metal kernels (F7 steps 1 and 3, F8's GPU
loss), next to the exact package from the same tree and flags
(`--data-batch 512 --loss xent --quantize-base`, 419 frozen GEMMs
relaxed, plans `ba53a7bf…` exact and `a0d2d967…` relaxed), and — the
point of this row — next to MLX-LM run on the same chip in the same
session (`docs/ledger/f2-2026-10-23/`). `frontier_run.py`, the 10-15
recipe: 40 → 160 slope, 300-step quality run, 10 threads, Apple M5, macOS
26.6.2, `caffeinate` holding the machine awake; MLX-LM 0.31.3 on MLX
0.32.2, the same records (`records_digest 9a2f2c13…`).

| run | step (ms) | tokens/s | validation 0 → 300 | committed model |
|---|---:|---:|---|---|
| SeeAI `metal`, exact (f32 math, int8 base) | 180.8 | 2,832 | 4.5744 → 4.00454 | `ab2504dc…` |
| SeeAI `metal`, relaxed, run 1 | 116.6 | 4,392 | 4.5744 → 4.00458 | `a1c822e1…` |
| SeeAI `metal`, relaxed, run 2 | 116.5 | 4,395 | 4.5744 → 4.00458 | `a1c822e1…` |
| SeeAI `metal`, exact, drift control | 181.4 | 2,823 | 4.5744 → 4.00454 | `ab2504dc…` |
| the 10-19 F7 package (control) | 181.1 | 2,828 | — | `8d04da39…` |
| MLX-LM all-bf16 | 86.4 | 5,929 | 4.5759 → 4.0134 | — |
| MLX-LM true-f32 (`MLX_ENABLE_TF32=0`) | 175.5 | 2,917 | 4.5744 → 4.0065 | — |

Read against the same session's MLX-LM: the relaxed package is **0.74×**
of the all-bf16 trainer (0.56× on 2026-10-15) and the exact package
**0.97×** of the true-f32 one (0.93× on 10-19); the relaxed package runs
1.55× the exact one (1.41× on 10-15). The two relaxed runs commit the
same model, and the gate decides identically to the exact package.

**The host moved, not only the code.** Every row here is about 1.3×
faster than its 10-15 / 10-19 counterpart: the 10-19 F7 package, run
unchanged in this session, reads 2,828 tok/s against the 2,085 it read
on 10-19, and MLX-LM reads 5,929 / 2,917 against 4,465 / 2,240, on the
same macOS build. The ratios above are within one session; the absolute
numbers are not comparable with earlier sections. Two practical rules
follow, for the measurement discipline: a frontier ratio is quoted only
against a frontier row from the same session, and a run whose machine
may sleep is held awake. The first attempt at these rows, taken while
the session was locked, read a relaxed 40-step run at 261 s and the
following 160-step one at 22 s; those rows are kept in `disturbed/`
and quoted nowhere.

**The certificate.** `certify_numerics.py certify` with its defaults (a
20-step free run, site tolerance 1e-5, loss deviation 1e-4) **refuses**
this plan: the softmax cross-entropy site at 4.5e-5 and the free run's
loss deviation at 3.8e-4. The 10-15 and 10-19 certificates were issued
with `--steps 2 --max-site-error 1e-4 --max-loss-deviation 1e-2`, and
under those settings this plan is granted (`gemm.relaxed` 5.8e-3 against
2⁻⁷, loss deviation 2.35e-4), which is the certificate the measured
package carries. Both certificates are in the ledger. The defaults are
the stricter contract and none of this milestone's relaxed packages has
met them; which of the two a shipped relaxed package must carry is a
decision to record in F2, not a tolerance to pick per run.

### The certificate contract, decided (F2 #130, 2026-10-30)

The 10-24 section left one decision open: which contract a shipped
relaxed package is certified under. Decided: **a certificate certifies
the relaxations its plan takes.** A plan that marks instructions
`kFlagRelaxed` carries the `relaxed-flagged-instructions` contract: it
enforces exactly the sites those instructions run (`gemm.relaxed`, and
each `attn.*.tiled` since plan v20), the free run's relaxed arm relaxes
those instructions and nothing else, and the loss tolerance defaults to
1e-3, F2's own acceptance line. Every other site is measured and printed
as evidence only. An exact plan keeps P3's `relaxed-reductions-f32`
contract unchanged (every reduction site, loss 1e-4). Both 10-24
refusals measured something the package does not do: no instruction runs
the softmax cross-entropy relaxed (every backend runs it on its exact
kernel), and the old free run's relaxed arm relaxed every reduction on
top of the bf16 GEMMs. `check_certificate` refuses a certificate that
leaves any relaxed site of its plan uncovered, and `pack_update.py`'s
tolerance NOTE compares against the certificate's own family.

**The measured package under it.** The 10-24 relaxed SmolLM-135M plan,
recompiled from this branch to the same plan hash (`a0d2d967…`, the hash
both 10-23 certificates bind), is **granted** at the certifier's defaults
(`docs/ledger/f2-2026-10-30/`). One site is enforced: `gemm.relaxed`,
observed at 6.75e-3 over 8,380 instances against 2⁻⁷ (7.8e-3; any-order
bound 3.27e-2). The softmax cross-entropy's 4.49e-5 — the first 10-24
refusal — and the other reduction sites (attention, the RMS norms and
the softmax backward, all under 1e-6) are printed as evidence. The
20-step free run, its relaxed arm relaxing the 419 flagged GEMMs and
nothing else, deviates by 2.57e-4 in loss (against 1e-3; 10-24's
relax-everything arm read 3.82e-4) and by 3.6e-6 in validation loss, and
the improvement gate passes on both arms. The certifier that wrote it ran
the F2 change as the working tree held it at 15:21 UTC, before the
review fixes of d9c7bec; the branch tip's `certify_numerics.py verify`
accepts the certificate, and `pack_update.py --build` builds the package
with no tolerance NOTE. The run took about 3.5 h of one core (4 h 27 min
of wall time, paused for the day's timing windows).

### The scale ladder's 1.5B rung, the accountant's bound, and where the arena goes (F5 #133, 2026-11-03)

Three of the ladder's lines closed in one day, and the measurements say
where the memory is at every rung (`docs/ledger/f5-2026-11-03/`).

**The checkpoint.** Qwen2.5-1.5B through `export_model.py --hf` — 28
blocks, D 1,536, FFN 8,960, 12 query heads over 2 KV heads, V 151,936,
the head tied, rope θ 10⁶ — over today's docs tree (709 records of 129
ids). The importer repeats the 2 KV heads to 12 (the format carries no KV
heads yet), so the stored model is 1.65 B effective parameters against the
checkpoint's 1.54 B, a 7.55 GB f32 SMF; the import now builds each
converted weight only as the writer reaches it (the safetensors mapped,
not read), so the export took 16 s at a 4.4 GB peak.

**The accountant's bound, made honest (N29).** The step-0 memory gate's
"lower bound" summed every forward value, but the backward never reads
the inputs of a residual add, a bias add or a rotation (their adjoint is
the incoming one, reduced or rotated), so the sum over-counted the arena
and a budget between the exact footprint and the over-count was refused
up front — the 2026-09-24 review's N29, filed for S1. The bound now
follows the VJP rules (an adapted product's input, attention's operands,
a norm's or activation function's input, both factors of a product, the
output the loss differentiates — each where its rule is emitted, the
adapted targets deciding which products), counts the base at its stored
width (F03) and, where `--remat` may run, drops the activations it
recomputes; the compile report states it beside the exact footprint. At
the ladder's int8 recipe, estimate ÷ (arena + plan):

| rung | plain plan | with rematerialization |
|---|---:|---:|
| SmolLM-135M | 0.853 | 0.818 |
| SmolLM2-360M | 0.899 | 0.874 |
| Qwen2.5-0.5B | 0.834 | 0.810 |
| Qwen2.5-1.5B | 0.859 | 0.882 |

A lower bound within 10–19 % of the exact at every rung, never above it
(`TheEstimateNeverExceedsTheExactFootprint` pins ≤ 1 under plain, remat,
int8 and tiled attention, and a budget at the exact footprint compiles
under either remat policy).

**The 1.5B rung against a 16 GiB budget.** Int8 base, LoRA r8, the
ladder's 512 tokens per step as four micro-batches of 128
(`--grad-accum 4`), `--memory-budget-mib 16384`; each arm one compile of
the same SMF (24–26 s, a 5.5–8.2 GB compile peak), 197 adapters:

| arm | policy | budget (MiB) | arena | plan | arena + plan | outcome |
|---|---|---:|---:|---:|---:|---|
| fit | `--remat auto` | 16,384 | 7,704,605,824 | 2,768,388,096 | 9,987.8 MiB | the plain plan fits; packaged and trained below |
| forced | `--remat on` | 16,384 | 7,425,057,856 | 2,768,388,096 | 9,721.2 MiB | rematerialization saves 279.5 MB (3.6 %) |
| squeeze | `--remat auto` | 9,986 | 7,425,057,856 | 2,768,388,096 | 9,721.2 MiB | one MiB under the plain footprint: auto recomputes, the plan is the forced one byte for byte (hash `85213ffd…`) |
| refuse | `--remat on` | 9,720 | — | — | — | refused at compile time: "arena 7082 MiB + plan 2641 MiB need 9722 MiB, but the local memory budget is 9720 MiB" |

The compile is the gate: it fits or it refuses with the exact shortfall,
and nothing is left for the run to discover. At 512-token micro-batches
(`--data-batch 512 --grad-accum 4`, 2,048 tokens per step) the same plan
compiles to a 10.31 GB arena — above this GPU's 9.53 GB largest buffer
(`maxBufferLength`), so it would train on the CPU alone; gradient
accumulation is what puts the 1.5B rung on the GPU.

**Where the arena goes.** Of the fit arm's 7.70 GB, 176.5 MB is the
persistent segment (adapters, moments, accumulators), 4 KB the IO slots,
and 7.53 GB the transient segment — of which the merged LoRA deltas, one
full-size f32 image per adapted weight pinned for the commit, are about
6.6 GB (the 1.65 B effective parameters times four bytes), and the
activations and adjoints of a 128-token micro-batch under 1 GB. That is
why rematerialization buys 3.6 % here against 13–20 % at the smaller
rungs, and why the moments are not the lever either:

| rung | adapters | adapter params | AdamW moments | arena | moments / arena |
|---|---:|---:|---:|---:|---:|
| SmolLM-135M | 211 | 3.02 M | 23.1 MiB | 1.47 GiB | 1.53 % |
| SmolLM2-360M | 225 | 5.07 M | 38.7 MiB | 3.05 GiB | 1.24 % |
| Qwen2.5-0.5B | 169 | 5.92 M | 45.1 MiB | 4.20 GiB | 1.05 % |
| Qwen2.5-1.5B | 197 | 11.03 M | 84.2 MiB | 7.18 GiB | 1.15 % |

Design item 3, 8-bit optimizer states, would save 17–63 MiB — under 1 %
of the arena at every rung — for a new opcode, an SEKP change and a
loss-curve study; it is superseded by this table (the F5 body records the
decision). The ladder's next lever is the merged deltas: a merge that
materializes one delta at a time into a scratch the commit drains would
take the 1.5B arena from 7.7 GB to about 2 GB (the activations plus the
largest delta, the head's 0.93 GB) and is the design item the next
milestone should carry.

**Training it on 16 GB.** The fit arm, packaged in disk mode (the 2.6 GB
plan beside the binary) and run through the harness with a 14-record
validation split, every parity-style check the harness makes passing
(`docs/ledger/f5-2026-11-03/row_15b_*.json`):

| run | step (ms) | tok/s | validation 0 → end | peak RSS | what the evaluation read |
|---|---:|---:|---|---:|---|
| CPU, 5 quality steps | 13,210 | 39 | 4.3435 → 4.2467 (accuracy 28.6 → 29.8 %) | 11.8 GB | the shipped f32 file (the CPU's own mapping) |
| Metal, 20 quality steps, `--validation-scores shipped` | 8,762 | 58 | 4.3438 → 4.0025 (28.6 → 31.3 %) | 11.3 GB | the shipped f32 file, through the CPU sub-backend |
| Metal, 20 quality steps, `--validation-scores plan` | 1,946 | 263 | 4.3487 → 4.0050 (28.7 → 31.1 %) | 10.5 GB | the plan's own int8 weights, on the GPU |

The gate accepted and committed on every run, and the two Metal runs commit
the same model, `eecfde4b…`: `--validation-scores plan` changes what the
evaluation reads, not what trains (the CPU's `c08a3b3b…` is its own kernels' bits, as every row of the ladder). The first two rows are
honest about what they measure and it is not the arithmetic: the shipped
evaluation at this size pages the arena. A 16 GB host cannot hold the 7.7
GB arena, the 2.6 GB of int8 rodata and the 7.55 GB f32 source at once,
so each evaluation pass — 14 records, their GEMMs on the CPU — streams the
source through memory and evicts the arena, and the training steps that
follow fault it back: the Metal run's three training phases took 445, 459
and 500 s for 5, 15 and 20 steps, about 430 s of page-ins per run and the
rest per step, against 2.3 s per step for the same train program on the
probe (GPU work alone, nothing else resident) — the 8.8 s above is the
harness's regression over that noise, and the CPU's 13.2 s the same story
on the CPU's own kernels. The third row is the device recipe:
`--validation-scores plan` keeps the evaluation on the plan's int8 copies
and on the GPU, the working set is the arena and rodata (10.3 GB), and the
step is the probe's. The three-step diagnosis runs in the ledger (`diag_step_*.json`, the Metal spans on) say the same from the other side: without a validation split the three steps take 7.7 s — 2.56 s per step, the GPU busy 73 % of the wall — and with the 14-record split the same three steps take 65 s, of which the command buffers' wall is 7.3 s (GPU busy 77 %, the arithmetic unchanged): the 58 s between them is a per-run constant, not a per-step cost — the two-step run of `eval_speed.json` pays the same 58 s — the arena faulting back after the evaluation pass streamed the 7.55 GB source through memory; the pass itself takes 29 s. Every row here was measured on battery with Low Power Mode on (`docs/ledger/f7-2026-11-03/host_state.txt`, read at the end of the session; the 10-24 SmolLM package's own binary runs 35 % slower in this state than it did on 10-24), so the absolute times are this host's in that state and the comparisons between the rows are the measurement.

**What the GPU can hold, and what it silently cannot.** The first Metal
run of the fit arm reported every loss as 0.000000, 20 steps in 4.3 s and
a rejected gate, with every command buffer "completed". The arena (7.7
GB) and the int8 rodata (2.6 GB) train fine on the GPU — the probe runs
the train program in 578 ms per micro-batch — but the engine also binds
the 7.55 GB f32 source model as a GPU buffer for the eval program (E12:
validation scores the shipped model), and the backend bound it on every
encoder: 17.8 GB of buffers on a 12.7 GB working set
(`recommendedMaxWorkingSetSize`), which this GPU answers by completing
command buffers without executing them, no error attached. The backend
now (a) refuses at Bind an arena above the device's largest buffer or an
arena plus rodata above its working set, with the numbers and the remedy;
(b) keeps the source model a CPU mapping when it would not fit beside
them — the device line says `source model on the CPU`, and the eval
program's instructions that read it run on the CPU sub-backend, the rest
on the GPU (`TheSourceModelStaysOnTheCpuBeyondTheWorkingSet`); and (c)
runs a one-dispatch self-test at Bind and, on a GPU that reports
execution times (this one does), refuses any later command buffer that
completes with none. The Metal row above is the second run of that arm, after the fix; the first is `diag_metal_zero.json` in the ledger. The evaluation that reads the source now runs on the CPU sub-backend as a whole program (`BeginRange`): the first form diverted one instruction at a time and drained the GPU around each source-weight GEMM, at 217–229 s per 14-record pass in the rows above; as a whole program the pass takes 29 s (`eval_speed.json`: two passes in 58 s, the two training steps between them 64 s for the same page-ins), beside the CPU backend's 27.6 s for the same split on its own kernels.

### The adapter-only package, and energy per token (F6 #134, 2026-11-03)

Two of F6's lines need no device, and both landed; the third — the
iPhone and iPad run — waits on a device and an Xcode this host does not
have (`xcrun` finds no iOS SDK), and nothing in the tree pretends
otherwise.

**The adapter-only package** (`--adapter-only`, plan v21). The frozen
weights stay where the device already has them: in the source model file
the plan is bound to by hash. Every frozen weight — the embedding table
included — becomes a source ref in every program (the address space the
eval program has read since v17), the plan lays out no rodata, and what
ships is the instructions, the adapters' initial image and the emit
table. The commit path is unchanged: the device commits onto its own copy
of the model. SmolLM-135M r8 on the f32 base, the same SMF compiled both
ways and today's int8 package beside them:

| package | plan bytes | rodata | binary (`.incbin`, what ships) |
|---|---:|---:|---:|
| today's int8 package (10-24 `pkg_exact`) | 298,631,168 | 262 MB int8 | 301,495,056 |
| f32 base, rodata plan | 740,982,784 | 704,390,400 (f32) | 747,391,920 |
| f32 base, adapter-only | 36,585,472 | 0 | 37,404,848 |

The adapter-only binary is **8.1× smaller than today's int8 package and
20× smaller than the f32 rodata one**: adapter scale. Of its 36.6 MB
plan, 36.3 MB is the persistent image (the adapters' random init and
their zeroed moments) and 212 KB the instructions; a seed-described init
would take it lower still, and is not this change.
The same f32 bits read from another address compute the same bits: the
rodata and adapter-only plans commit the same model after 20 steps on
Metal (`eb4f7b75…`) and on the CPU (`acedf11a…`) — 4.5744 → 4.4790
validation loss on Metal, 4.5743 → 4.4789 on the CPU, in every run — at 2,207 tok/s on Metal against the rodata plan's
2,286 (0.97×: the weights come through the source buffer instead of the
plan's rodata) and 288 against 293 on the CPU. On Metal the
540 MB source file is bound to the GPU beside the arena (it fits the
working set; where it would not, its readers run on the CPU, see the F5
section). The limits, each a named refusal: a model loaded from a file
(the offsets and the hash), the f32 base the file holds (`--quantize-base`
/ `--bf16-base` would store narrow copies in the plan) and exact
arithmetic (the relaxed kernels read rodata weights). An int8 adapter-only
package — the device quantizing the file's weights at load into a second
allocation — is the follow-up the one-arena doctrine has to rule on first.

**Energy per token.** `tool/seeml/energy.py` and `runtime/profiler/energy_meter.h` (in `tool/` until #202)
read the SoC's energy counters through IOReport — the library behind
`powermetrics`, opened at run time, no root — and the frontier rows and
`seeml-bench` take the step time's own regression for them: the hi run's
joules less the lo run's over the extra steps, so the lifecycle's energy
(the load, the hash, the evaluations) cancels, and per token from there.
Two limits, stated in every row. The counters are whole-SoC — every
process on the machine is in them, so the number means something on a
quiet machine, and `energy.attribution` says so. And what an unprivileged
reader sees is the OS's choice: on this macOS 26 the `GPU Energy` counter
advances with every sample, while the CPU, DRAM and ANE counters are
published in bursts — nothing for seconds, then the backlog at once: 747
J of CPU energy landed in one 8-second window and none in the next, 1,894
J in a 56-second one (the one-second probe saw them as zero:
`docs/ledger/f6-2026-11-03/ioreport_probe.txt`; `sudo powermetrics` reads
them continuously). An interval reading of a burst domain is not a
measurement, so the meter keeps the raw deltas, counts the GPU alone as
`energy.scope`, lists the rest under `burst`, and attributes by the row's
compute: a Metal row carries a GPU-scoped number, a row that computes on
the CPU says `unavailable` rather than borrow the GPU's idle draw (the
first two CPU rows of the day did exactly that, at 0.05 J per step, and
were corrected). Measured on 2026-11-04 on the M5, SmolLM-135M r8, f32 base, 20
quality steps, the lo/hi regression:

| row | tok/s | energy (GPU domain, whole-SoC) |
|---|---:|---:|
| rodata plan, Metal | 2,286 | 1.52 J per step, **2.98 mJ per token** (6.8 W over the step) |
| adapter-only plan, Metal | 2,207 | 1.55 J per step, 3.04 mJ per token (6.7 W) |
| either plan, CPU | 293 / 288 | unavailable: the CPU domain arrives in bursts, the GPU is not this row's compute |

The numbers are the SoC's, with everything else on an idle machine in
them, and the host's power state's — this session on battery with Low
Power Mode on (`docs/ledger/f7-2026-11-03/host_state.txt`), a lower clock
and another energy point than mains power, so the absolute joules are that
state's and the comparison across rows under one state the measurement; their use is the trend (a kernel that saves time at the same
power saves energy) and the comparison across stacks under the same
rule — the frontier rows carry the same fields for `torch.compile` on
MPS and MLX-LM, and their CPU rows say `unavailable` for the same reason.
A Joule-per-token row for the device itself waits with the device.

### The `nt_rows` sites off their floor: the staged-B rows kernel (F7 #138, 2026-11-03)

The adapter backward's `dt = dC @ Bᵀ` — B stored `[r × K]`, N = r = 8 —
ran on `k_gemm_nt_rows`: one simdgroup per output row, the lanes striding
K, and for every k each lane loading its eight b values as eight scalar
loads from eight rows of B. Nine loads per eight multiply-adds, which is
what left the family at 31–34 GB/s and "latency-bound at 512 simdgroups"
on 2026-10-19 (`512x8x576` 37.7 µs, `512x8x1536` 91.9 µs, the head's
`512x8x49152` 3,164 µs: 14.3 ms of a 245 ms step, 150 + 60 + 1 sites).
`k_gemm_nt_rows_tgb` keeps everything that decides the bits — the
lane-to-k assignment, the order of the products, the shuffle tree, the
per-column scale applied to b before the same multiply-add — and changes
only where b comes from: a threadgroup of 8 simdgroups owns 8 rows and,
32 k at a time, loads the `[N × 32 k]` block of B cooperatively
(simdgroup s loads row s, lane l column k₀ + l: one coalesced line per
row) into threadgroup memory transposed, so each lane then reads its
eight b values as two float4s. Four loads per eight multiply-adds instead
of nine, and two barriers per 32 k, as the staged-A form of 10-19 pays.

**Measured in one session, both kernels** (`SEEML_METAL_UNSTAGED_ROWS=1`
keeps the unstaged one; the 2026-10-24 exact SmolLM-135M plan recompiled
with its own header — lr 1e-3, 1,000 default steps — whose instruction
streams are the 10-24 package's line for line; the 10-24 recipe: the
40 → 160 and 160 → 300 slopes, 300 quality steps, 10 threads; the host on
battery with Low Power Mode on, see below; `docs/ledger/f7-2026-11-03/`):

| | unstaged `k_gemm_nt_rows` | staged `k_gemm_nt_rows_tgb` |
|---|---:|---:|
| `512x8x576` (q, k, v, o, down: 150 sites per step) | 36.0 µs | 18.5 µs |
| `512x8x1536` (gate, up: 60 sites) | 89.1 µs | 44.5 µs |
| `512x8x49152` (the head) | 2,831.6 µs | 1,286.6 µs |
| the step, the 160 → 300 slope (ms) / tok/s | 248 / 2,065 | 233 / 2,193 |
| the 40 → 160 slope (ms) | 240 | 180 |
| energy, GPU domain (mJ per token) | 3.33 | 3.11 |
| committed model after 300 steps | `ab2504dc…` | `ab2504dc…` |

Both kernels commit the 10-24 package's model, `ab2504dc…`, after 300 steps: the staged form's bits are the unstaged form's, which are 10-24's. Per site, 36.0 → 18.5 µs (1.95×) on the 576-wide sites, 89.1 → 44.5 µs (2.00×) on the 1536-wide and 2,831.6 → 1,286.6 µs (2.20×) at the head; over the 211 sites of a step that is 6.8 ms, and the step reads 248 → 233 ms (2,065 → 2,193 tok/s), 3.33 → 3.11 mJ per token.

The per-site times are GPU-timed per dispatch and are the measurement:
1.95–2.2× at every site, 6.8 ms of the family's 13.6 ms in a step. The
step's absolute level is this host's, not the kernel's, and the ledger
shows it three ways. The staged arm's own two slopes disagree — 180 ms
over steps 40 → 160, 10-24's 181 to the millisecond, and 233 over
160 → 300 — the SoC slowing within one 300-step run. The 10-24 package's
own binary, its runtime and its unstaged kernel, bracketing today's
staged kernel back to back (`row_bin1024_a.json`, `row_staged2.json`,
`row_bin1024_b.json`, `drift.log`) ran 300 steps in 78.5 and 77.4 s
against 57.5 s on 10-24, the staged kernel's 75.3 s between them: 2.7–4.1 %
less wall for the same work — what halving a family worth 5–6 % of the
step buys — and a host 35 % slower than on 10-24 for an identical
executable. The host was on battery with Low Power Mode on throughout
(`host_state.txt`, read at the session's end; yesterday's rows read the
same figures, so then too): every time and joule of this session is that
state's, the per-site times, the ratios and the committed bytes are not.
And an earlier run, at the nightly's lr 1e-4 header, read 19.1 / 46.2 /
1,302 µs per site and committed `8d04da39…`, the 10-19 F7 package's model
as the 10-24 table's control row has it: each header reproduces its own
package's bits under the staged kernel.

### The low-rank epilogue folded at dispatch (F7 #138 step 4, 2026-11-04)

Every LoRA site's forward is two instructions on the plan: the base
product `C = X @ W` (the q8 tile kernel on the int8-base plans, the f32
one on the adapter-only plan and in the eval program) and `C' = α·T@B + C`
— the rank-r product with C as its addend, K = r. The issue's item 4 priced
folding the second into the first as a new plan form under the
certificate; it is neither. A GEMM instruction's four input slots and its
`imm` are all taken at these sites, and the fold needs no field: the
Metal backend pairs the two instructions at dispatch (`PlanLowRank`, read
once per program from the extents the validator proved), and where nothing
between them touches C or writes a base operand, the base is not
dispatched at its own place — at the second instruction's, the tile
kernel with the low-rank epilogue (`k_gemm_nn_q8_lr`, `k_gemm_nn_lr`; B's
[r × 64] block and T's [32 × r] block staged through threadgroup memory
once per half tile, the rank-r term a vectorized pass of four columns per
thread as the small kernel takes them) writes C' as `k_gemm_nn_small`
would — serial k from zero, alpha on the finished sum, the addend first,
per component, under the library's precise math — and C
as the base kernel would only where the program reads C again, which at a
LoRA site nothing does (the rank-r instruction is C's only reader). That
is the backend's own proof, not the compiler's: the addend fuser proves one
reader for the rank-r product it folds, not for the addend, so
`PlanLowRank` scans the whole program the engine hands it with each range
(the bench build runs a step as three ranges) for the first instruction to
touch C's bytes after the pair — a store is dropped only when that
instruction overwrites all of C and reads none of it, or there is none; a
read, a partial write, or a read-modify-write (an accumulate, an optimizer
step) keeps it. The arena holds
the bits of the two dispatches everywhere they are read (the Metal suite
proves it at one full tile and at ragged tiles with N = 70, on an f32 and
a q8 site with C's store dropped, on sites that read, half-overwrite or
accumulate into C after the pair with the store kept, on a site that reads
C in the next range of the step split, with a read of C and a write to X
between and a pair cut by the range boundary as the negatives, and over a
trained MLP: curve, evaluation loss
and persistent bytes equal to the unfused run's), with two passes over the
activation fewer — the base's store and the small kernel's read of it; the
certificate is not needed, so the exact package, the eval program and the
adapter-only plans all take it.
Not fused, by rule: a base on the split-K path (the down projection's
`512x576x1536`), the tensor-op relaxed path, bf16 bases — the two
instructions run as before. `SEEML_METAL_UNFUSED_LOWRANK=1` keeps every
pair apart: the same-session control.

**Measured in one session** (the 10-24 exact SmolLM-135M plan with its own
header, the 10-24 recipe; the host on battery with Low Power Mode on, as
every row of this branch; `docs/ledger/f7-2026-11-04/`):

| | unfused | fused |
|---|---:|---:|
| `k_gemm_nn_q8 512x576x576` → `_lr` (q, k, v, o: 120 sites per step) | 124.5 µs | 133.5 µs |
| `k_gemm_nn_q8 512x1536x576` → `_lr` (gate, up: 60 sites) | 302.1 µs | 300.7 µs |
| `k_gemm_nn_q8 512x49152x576` → `_lr` (the head) | 8,488.0 µs | 8,860.2 µs |
| `k_gemm_nn_small` `512x576x8` / `512x1536x8` / `512x49152x8`, the dispatches folded away | 17.9 / 43.8 / 1,797.5 µs | — |
| fused pairs per forward pass | 0 | 181 |
| the step, the 160 → 300 slope (ms) / tok/s; the 40 → 160 slope (ms) | 237 / 2,157; 189 | 237 / 2,159; 226 |
| 300 steps, wall (s) | 74.8 | 74.4 |
| energy, GPU domain (mJ per token) | 3.17 | 3.10 |
| committed model after 300 steps | `ab2504dc…` | `ab2504dc…` |

Per site the fused kernel costs 124.5 → 133.5 µs (`512x576x576`), 302.1 → 300.7 µs (`512x1536x576`) and 8,488.0 → 8,860.2 µs at the head — the epilogue's eight multiply-adds per output and the store of C' — where the small dispatches it folds away cost 17.9, 43.8 and 1,797.5 µs: 6.6 ms of small dispatches leave each forward pass and 1.4 ms of epilogue arrive, 181 pairs per pass (five earlier forms were a wash, each within 2 ms of neutral: with C stored as well, 4.2 ms of epilogue per pass against the 6.8 ms removed; hoisting B's column into registers, 7.9 and 6.6 ms; C's store dropped with the device loads per element kept, 5.0 ms; the operands staged through threadgroup memory but the pass still scalar per element, 4.8 ms — the `*_v1`..`*_v5` files. Neither the store nor the loads' source was the cost: the tile kernel's epilogue is scalar, sixteen guarded elements per thread, where the small kernel it replaces takes four outputs per thread as float4s — so the rank-r term is now its own vectorized pass over the staged tile, four columns per thread). The step reads 237 → 237 ms (2,157 → 2,159 tok/s), the 300-step wall 74.8 → 74.4 s (0.6 %), 3.17 → 3.10 mJ per token (unchanged within the meter's noise: the pass the fold saves and the epilogue's traffic cost about the same energy); both arms commit 10-24's `ab2504dc…`, and the adapter-only f32 plan (the `k_gemm_nn_lr` path, 20 steps by the driver) commits `1a736ae3…` under both.

### The best-practice defaults, measured (S5 #151, 2026-11-12)

The design's audit of `source/plan/config.h` against frontier LoRA practice names three candidate defaults — gradient clipping at norm 1.0, a learning rate of 1e-4–2e-4 with cosine decay and warmup, and the rank-stabilized scale α/√r — under the rule that *every default is a measured claim*. This is the measurement: SmolLM-135M at the nightly row's shapes with the compiler's default optimizer (`--data docs_corpus.txt --val-frac 0.1 --data-batch 512 --lora-rank 8 --lora-alpha 16 --quantize-base --steps 300`, AdamW at lr 1e-3 constant, Metal backend; the nightly itself passes `--lr 1e-4 --lr-schedule const`, which is not a default and is not what these rows test). One package per row. Every row starts from the same held-out loss, 4.627349; the baseline package run twice ends on the same bits. The runner scores the split every 30 steps and **commits the best state it evaluated**, so each row has two figures: the committed state (its step in brackets) and the last state, step 300.

| row | flags added to the setting | step 150 | committed | step 300 |
|---|---|---|---|---|
| baseline | — (lr 1e-3 constant, no clip, α/r) | 3.7363 | **3.6396** [210] | 3.7123 |
| clip | `--clip-norm 1.0` | 3.7361 | 3.6396 [210] | 3.7123 |
| cosine | `--lr-schedule cosine --warmup 15` | 3.7424 | 3.6655 [210] | 3.6972 |
| lr 2e-4 | `--lr 2e-4 --lr-schedule cosine --warmup 15` | 3.9200 | 3.8508 [300] | 3.8508 |
| lr 1e-4 | `--lr 1e-4 --lr-schedule cosine --warmup 15` | 4.0981 | 4.0027 [300] | 4.0027 |
| α/√r | `--lora-scaling alpha_over_sqrt_r` | 3.7094 | 3.6265 [210] | 3.8256 |
| all three, lr 1e-4 | clip + lr 1e-4 cosine + α/√r | 3.9444 | 3.8693 [300] | 3.8693 |
| all three, lr 2e-4 | clip + lr 2e-4 cosine + α/√r | 3.8350 | 3.7656 [300] | 3.7656 |

α/r against α/√r on three adapter seeds and three ranks (alpha = 2r throughout, so α/r is always 2; α/√r is 2√r):

| rank, seed | α/√r scale | α/r committed | α/√r committed | difference | α/r step 300 | α/√r step 300 |
|---|---|---|---|---|---|---|
| r 8, seed 42 | 5.66 | 3.6396 | 3.6265 | −0.013 | 3.7123 | 3.8256 |
| r 8, seed 7 | 5.66 | 3.6369 | 3.6142 | −0.023 | 3.6959 | 3.7567 |
| r 8, seed 123 | 5.66 | 3.6439 | 3.6108 | −0.033 | 3.7248 | 3.7659 |
| r 4, seed 42 | 4 | 3.6802 | 3.6491 | −0.031 | 3.7113 | 3.7150 |
| r 16, seed 42 | 8 | 3.6040 | 3.6889 | **+0.085** | 3.7472 | 3.9911 |

**No default flipped.**

- **α/√r stays opt-in** (`lora_scaling`, a new recipe field; `alpha_over_r` remains the default, and its programs are unchanged — the resolved recipe gains a `lora_scaling=alpha_over_r` line, so every plan's recipe hash and plan hash move all the same, and a recompiled package does not resume an older one's checkpoint). At rank 8 its committed state is better on all three seeds, which on its own would have been a flip — and was, for an afternoon, until the rank rows came in. At rank 16 it is 0.085 nats *worse*, and at every rank and seed its step-300 state is worse than α/r's. What the rows show is a larger scale learning faster and then overfitting a 451-record corpus by step 210: a bigger effective learning rate, which the best-state gate hides at rank 8 and cannot hide at rank 16. That is not the claim rsLoRA makes (that the update should not shrink as the rank grows), and nothing here measures that claim; a row that would is one at matched effective learning rate across ranks on data that does not overfit in 300 steps.
- **Clipping stays off.** Its row is within 0.0003 nats of the baseline's at every evaluation (`clip.run.txt` against `baseline.run.txt`: 3.7361 against 3.7363 at step 150, 3.639575 against 3.639602 committed) — on this run the clip almost never binds — so there is no measured claim to flip on. SeeAI's clip is *per tensor*, not the global-norm clip the practice cites (the frontier harness's parity rule 3 already says so), so `--clip-norm 1.0` here is not that practice. The three rows that clip ran at 309–314 ms a step where the 300-step rows without a clip ran at 224–229 ms (lr 1e-4's 508 ms and rank 16's 277–279 ms aside; `summary.json`); the host was on battery, so that is not a figure, but it is the same on all three and is the next thing to measure on AC power.
- **The learning rate stays 1e-3 constant.** At 300 steps (about three passes over 451 training records) 1e-4 with cosine ends 0.36 nats above the baseline and 2e-4 0.21 above; cosine alone at 1e-3 costs 0.026 at the committed state (and gains 0.015 at step 300, where it has decayed). The lower-rate curves were still falling at step 300, so the same setting was run to **1,200 steps** (warmup scaled to 60, the split scored every 30 steps):

| row (1,200 steps) | committed [step] | step 1,200 |
|---|---|---|
| lr 1e-3 constant (the default) | **3.6396** [210] | 6.4557 |
| lr 2e-4 cosine, warmup 60 | 3.7320 [450] | 4.0262 |
| lr 1e-4 constant (the nightly's own F1 setting) | 3.7723 [780] | 3.9596 |
| lr 1e-4 cosine, warmup 60 | 3.7872 [570] | 3.8134 |

  The default's best state is still the best any row reaches, by 0.09–0.15 nats; the lower rates never get there, they plateau above it. What the lower rates buy is the other end: the default overfits from step 210 and is at 6.46 by step 1,200, where lr 1e-4 cosine has barely moved off its floor. SeeAI commits the best state it evaluated, so with a held-out split the default's collapse costs nothing; **without a split** (no `--val-frac`, the gate has nothing to weigh) a long run at the default commits its last state. That is a claim about the gate, not about the default: the fix it points at is refusing, or warning on, a long horizon with no split — not a lower rate that is worse wherever the split is there.

**The search, continued (2026-11-13), and the flip.** None of the three practice defaults beat lr 1e-3 constant, so the search went on around it, at the same setting (300 steps, the split scored every 30). The committed state, then step 300:

| row (rank 8, seed 42 unless stated) | committed [step] | step 300 |
|---|---|---|
| lr 1e-3 constant (the old default) | 3.6396 [210] | 3.7123 |
| lr 5e-4 constant | 3.7046 [210] | 3.7227 |
| lr 2e-3 constant | 3.6266 [210] | 4.0285 |
| **lr 2e-3 cosine, warmup 15** | **3.6201** [210] | 3.7361 |
| weight decay 0.1 | 3.6406 [210] | 3.7116 |
| α/√r at lr 5e-4 | 3.6476 [210] | 3.7236 |
| global-norm clip 1.0 (#190) | 3.6403 [210] | 3.7085 |

lr 2e-3 constant reaches a lower minimum than the default but overfits past it (4.03 at step 300); with cosine decay it keeps the lower minimum and loses most of the overfit. Held to more seeds and ranks, each against its own baseline:

| row | old default (lr 1e-3 constant) | lr 2e-3 cosine, warmup 5 % | difference |
|---|---|---|---|
| rank 8, seed 42 | 3.6396 | 3.6201 | −0.020 |
| rank 8, seed 7 | 3.6369 | 3.6072 | −0.030 |
| rank 8, seed 123 | 3.6439 | 3.6074 | −0.037 |
| rank 4, seed 42 | 3.6802 | 3.6505 | −0.030 |
| rank 16, seed 42 | 3.6040 | 3.5741 | −0.030 |

Five for five, by 0.020–0.037 nats, so **the defaults are now lr 2e-3, cosine, warmup 5 % of the step budget** (`kWarmupAuto`, resolved at compile time; an explicit `--warmup`, 0 included, is kept). Two costs, stated: at step 300 the new schedule sits 0.02–0.06 nats above the old one's step 300 (its minimum is earlier and lower; the best-state gate commits the minimum), and a run shorter than its warmup is refused where it used to train (`model_update --steps 10` on a default 1,000-step plan, whose warmup is 50). Clipping stays off — per tensor or global (#190), the clip is neutral under AdamW at this setting — and α/r stays the scale. The torch and MLX-LM rows of the frontier harness still run constant schedules; they are not part of this claim.

**What these rows are not.** One model, one corpus, two horizons. They are SeeAI rows only: the torch and MLX-LM rows of the frontier harness were not run at these settings (`tool/frontier_run.py` now takes `--scaling`, with the compiler's default, so a reference row can scale as an α/√r plan does). **The host was on battery with Low Power Mode on**; the losses do not depend on that (the baseline reproduces bit for bit), the step times do, and none is quoted as a result.

**The segment mask, measured (2026-11-18, #191).** `--segment-mask auto` grafts the attention segment mask when the corpus given holds windows with more than one document. Before it could become the default it needed a row (the rule above: a default is a measured claim), so: SmolLM-135M at the #151 setting — rank 8, 512 tokens a step, int8 base, 300 steps, the default schedule, a compiled split of 49 of 492 records scored every 30 steps, Metal — over this repository's docs with every paragraph its own document (490 documents; 309 of the 492 windows hold more than one, 312 by the pack stage's own count). Each run is scored under its own attention: the masked plan's validation masks too.

| row | before training | committed [step] | step 300 |
|---|---|---|---|
| unmasked (`off`, the default) | 4.7659 | 3.6580 [210] | 3.7734 |
| masked (`auto`, which decides on) | 4.8038 | 3.7276 [210] | 3.8468 |

The mask costs 0.038 nats before a step is taken and 0.070 at the committed state. On this corpus that is the expected sign: neighbouring paragraphs of one document set are related text, and a position that may not read the paragraph before it predicts worse. It is the unfavourable case for the mask, and the only one measured. So **the default stays `off`**; `auto` and `on` are there to be asked for, and the analysis screen says what `auto` decided. What would change the default is the row this one is not: a corpus of unrelated documents, scored on documents alone — the model as it is used, one document in its context. That row has not been run (`docs/ledger/segment-mask-2026-11-18/`: the script, both compile screens, both runs; losses only — the host was on battery, and no time here is a measurement).

**The segment mask, measured again, and the flip (2026-11-19).** The row above compared two runs under two scorings — each under its own attention — and so could not say which training is better. The fair table scores every committed model the same way, twice: a plan compiled from the committed model (f32 base, constant schedule) reports the held-out loss before its first step, under either attention, over the same held-out records. Its diagonal reproduces each run's own committed loss to the last digit. Two corpora, the #151 setting as above: the related one (this repository's docs, a paragraph a document) and an unrelated one (517 Python standard-library docstrings in a seeded shuffle, so a window's neighbours have nothing to do with each other; 377 of 460 windows hold more than one).

| corpus | trained | scored packed (unmasked) | scored one document in context (masked) |
|---|---|---|---|
| related | unmasked | **3.6580** | 3.7617 |
| related | masked | 3.7156 | **3.7276** |
| unrelated | unmasked | **2.7943** | 2.8833 |
| unrelated | masked | 2.8319 | **2.8434** |

Each training wins under its own scoring: train as you test. Packed scoring rewards reading the previous document — even an unrelated one of the same genre — and a model trained to do that is the worse one when the previous document is not there. "One document in its context" is the model as it is used: a fine-tuned model answers about one document, not about whatever was packed before it. Under that scoring, at three adapter seeds:

| corpus | seed | trained masked | trained unmasked | Δ |
|---|---|---|---|---|
| related | 42 | 3.7276 | 3.7617 | −0.034 |
| related | 7 | 3.7202 | 3.7639 | −0.044 |
| related | 123 | 3.7262 | 3.7649 | −0.039 |
| unrelated | 42 | 2.8434 | 2.8833 | −0.040 |
| unrelated | 7 | 2.8463 | 2.8731 | −0.027 |
| unrelated | 123 | 2.8336 | 2.8747 | −0.041 |

Six for six, by 0.027–0.044 nats, so **`--segment-mask auto` is now the default**: a compile given a corpus whose windows hold more than one document masks, and says so on the analysis screen; a compile given no corpus, or a model with no EOS, is the unmasked plan it always was. Three costs, stated. The number a masked run reports is the masked loss, which reads higher than an unmasked run's packed loss on the same corpus (by 0.05–0.07 here) and is not comparable to it — the first row of this section is exactly that confusion. A model that will be used on packed, multi-document context is better trained with `--segment-mask off`. And the unrelated row's seed-123 masked run committed at step 90 where every other run committed at 210; its number stands as measured, and nothing here explains it. **What these rows are not:** one model, two corpora of one size, one rank, SeeAI rows only — the torch and MLX-LM rows of the frontier harness were not run with a segment mask, which they do not have (`docs/ledger/segment-mask-2026-11-19/`: the three scripts and their logs; losses only — the host was on battery, and no time there is a measurement).

**8-bit moments, measured (2026-11-23, S5 #192; the rounding replaced and the row re-measured the same day).** `--moments int8` stores AdamW's moments block-wise in 8 bits (plan v27, opcode 58; the codes and the rounding rule in [formats.md](formats.md)). It changes the arithmetic, so it is opt-in and never a default; this is its loss row. SmolLM-135M at the #151 setting — rank 8 (alpha 16), 512 tokens a step, int8 base, 300 steps, the default schedule and segment mask, a compiled split of a tenth scored every 30 steps — over the related corpus of the segment-mask rows (this repository's docs, a paragraph a document), Metal, two adapter seeds; one plan pair per seed that differs in `--moments` alone. The committed state is the best evaluated one, its step in brackets. The host was on battery in Low Power Mode: losses only, no time recorded.

| seed | f32 moments | int8 moments | Δ (int8 − f32) | step 300, f32 / int8 |
|---|---|---|---|---|
| 7 | 3.720211 [210] | 3.719993 [210] | −0.0002 | 3.8378 / 3.8391 |
| 123 | 3.726177 [210] | 3.726239 [210] | +0.0001 | 3.8451 / 3.8491 |

Through the committed step every evaluation of an int8 curve is within 0.0014 nats of its f32 twin, either side; after it (steps 240–300, where both curves have turned up) int8 reads 0.0002–0.0073 higher. The f32 runs reproduce the first measurement's to the last digit, loss curve included. The oracle (`tool/frontier_exec.py diff`, numpy float64) agrees with both backends on the decoder fixture's step program under accumulation and the global clip — 21,120 codes compared per backend, every one the device's, the parameters and scales at 2.4e-6 relative — and the CPU and Metal steps code a 4000-value tensor alike for 300 steps (no code apart; `seeml_metal_backend_test`).

**What this row does not show, and what was wrong with the first rule.** The row was first measured with a different requantization — every new moment rounded to its nearest level, m on a linear code of 127 steps a side — and read *better* than this one (−0.0034 and −0.0041 committed). That rule was broken, and 300 LoRA steps could not tell. A moment moves by less than a level a step: β2 moves v by 0.1 % where a level is 9 %, and an m code below 5 moves by less than half a step under β1 = 0.9. Rounded to nearest, such a code returns to where it was, every step, for ever: v could not decay at all, and an m whose gradient fell far below its block's largest froze at the code it held. The probe (`docs/ledger/moments-int8-2026-11-23/dead_band_probe.py`; one block of 256, element 0 holding the block's scales with gradient 1, the numbers for the other 255, lr 1e-3, 3000 steps against f32 AdamW on the same gradients):

| scenario (the 255) | rule | mean \|p\|, f32 → 8-bit | update RMS error ÷ f32 update RMS | mean \|m\|, f32 → 8-bit | mean v, f32 → 8-bit |
|---|---|---|---|---|---|
| 0.3 for 10 steps, then N(0, 1e-3) | first (linear m, nearest) | 0.0192 → 0.5085 | 3.96 | 1.7e-4 → 3.2e-2 | 4.6e-5 → 2.7e-2 |
| | linear m, unbiased | 0.0192 → 0.0383 | 4.89 | 1.7e-4 → 6.5e-4 | 4.6e-5 → 4.9e-5 |
| | shipped levels, nearest | 0.0192 → 0.0197 | 0.40 | 1.7e-4 → 1.8e-4 | 4.6e-5 → 2.7e-2 |
| | shipped | 0.0192 → 0.0194 | 0.22 | 1.7e-4 → 1.7e-4 | 4.6e-5 → 4.9e-5 |
| 0.3 for 200 steps, then 0 | first | 0.2033 → 0.4648 | 0.36 | 0 → 3.2e-2 | 9.9e-4 → 8.4e-2 |
| | shipped levels, nearest | 0.2033 → 0.2052 | 0.02 | 0 → 1.8e-5 | 9.9e-4 → 8.4e-2 |
| | shipped | 0.2033 → 0.2032 | 0.03 | 0 → 0 | 9.9e-4 → 1.03e-3 |
| 0.01 for 1500 steps, then 0.06 (no decay) | first | 3.776 → 5.156 | 0.67 | 0.060 → 0.024 | 2.8e-3 → 9.8e-5 |
| | shipped levels, nearest | 3.776 → 8.134 | 1.56 | 0.060 → 0.044 | 2.8e-3 → 9.8e-5 |
| | shipped | 3.776 → 3.797 | 0.08 | 0.060 → 0.060 | 2.8e-3 → 2.8e-3 |
| 0.010 for 1500 steps, then 0.013 (no decay) | first | 3.174 → 2.439 | 0.24 | 0.0130 → 0.0079 | 1.5e-4 → 9.8e-5 |
| | shipped levels, nearest | 3.174 → 3.040 | 0.07 | 0.0130 → 0.0101 | 1.5e-4 → 9.8e-5 |
| | shipped | 3.174 → 3.177 | 0.05 | 0.0130 → 0.0130 | 1.5e-4 → 1.5e-4 |

Under the first rule the starved parameters walked to 26 times their f32 size on a momentum that was 180 times the true one; v sat 85 times too high after its gradient had gone, and 29 times too low after its gradient had risen. None of that is a 300-step, 512-token LoRA row's regime — every adapter gradient there is live and comparable to its block-mates' — which is why the first row looked clean. **The row above is a necessary check, not the evidence; the probe is**, and it is held as tests at the kernel and in the oracle (`Moments8.StarvedMomentsFollowTheTrueAverageBesideALargeNeighbour`, `Moments8.AGradientChangeUnderHalfALevelStillMovesTheFirstMoment`, `Moments8.TheSecondMomentFallsAndRisesWithItsGradient` and their `frontier_exec_test.py` twins), each seen failing on the first rule.

**The rule now.** Between the two decodable values lo ≤ x ≤ hi around a new moment the code is hi's with probability (x − lo) / (hi − lo), computed in the decoded domain — so the dequantized moment's expectation is the moment, a value on a level never moves, and a slow drift is carried by a matching rate of single-level moves. The draw is a stateless integer hash of the optimizer step, the element and the instruction's operand, so nothing about it is random between runs: a run is bit-identical across thread counts, across a checkpoint and run to run, as before. A finer code would not have fixed the first rule: any round-to-nearest keeps a dead band, and the table's "shipped levels, nearest" rows are that experiment — v frozen exactly as before (levels 9 % apart, 0.1 % a step), and m held 22 % low by a gradient change of under half a level (the fourth scenario), where it was 39 % low on the linear code. And the unbiased rule alone did not fix the linear m code — the table's second row: an element a thousandth of its block's largest lives between code 0 and code 1, and the dither is then noise of five times its update — so m moved to v's logarithmic code (eight levels an octave, 15.75 octaves under the block's absmax, reaching 0 below that). Three costs, stated. (1) An unbiased v scatters: falling 16× against a block max that does not fall is 32 single-level moves made by chance, and their count scatters like a Poisson count — each element's v ends within a factor 1.9 (RMS) of f32's while the mean over the 255 is within 4 %; the scatter decays with v's own memory once the gradient returns (a factor 1.06 after the rise that follows in the kernel test). The probe's `kronecker` coding is the alternative that was weighed: a dither regular in the step (the element's hashed phase advanced by the golden ratio each step) makes those moves on schedule, cuts the scatter to a factor 1.25 and lowers the update error in every scenario (0.22 → 0.09 in the first) — and leaves the mean v 17 % low after the fall (23 % in the first scenario), because a coded value that always takes the median path through geometric levels decays faster than the average one. It is still a stateless hash of the step and the element; it was not taken because the bias is what this change exists to remove, and a v that is systematically low is a step that is systematically long. (2) On a block with no large neighbour the logarithmic m is coarser than the linear one was (levels 9 % apart against 0.8 % of the absmax): after 50 steps the parameters sit 4.1 % of their movement from f32's where the first rule sat 2.1 %; by 500 steps the first rule's own dead band has overtaken it (5.4 % against 7.4 %; 6.1 % against 11.5 % at 3000 — the probe's `even` rows; the CPU kernel on `Moments8.ManyStepsTrackF32AdamW`'s 50 steps: 4.0 %). (3) A nonzero v below v's lowest level (31.75 octaves under its block's max) still takes the lowest level rather than 0 — the one deliberate bias, as before.

What it saves is small, and the F5 measurement said so in advance: only the adapters carry moments. The accountant's estimate for this plan is 24,195,072 B of f32 moments (23.1 MiB — F5's figure) against 6,143,280 B in 8 bits, 3.94× fewer; the persistent segment falls from 36,292,608 B to 18,256,704 B, which is 18.0 MB of a 1.56 GB arena (1.16 %). The case for it is full fine-tuning, where the moments are twice the weights, not LoRA.

The v code was chosen on the toy fixtures before the row, under the first rule (m linear, both codes rounded to nearest — `vcode_toy.txt` and `proto_vcode.txt` are that measurement and were not re-run; what they compare is where a v code puts its zero, which the rounding does not change). A linear v code (the m code's, unsigned) rounds every v below 1/510 of its block's max to 0 while the element's m survives, and that element then steps by `m / eps`: in a NumPy prototype of a LoRA-shaped regression it did so 107–150 thousand times in 600 steps and the loss diverged; through the oracle on the decoder fixture (300 steps) it ended at 3.997 against f32's 1.066, with 70,157 such elements. A sqrt-domain linear code fixes most of it (1.060 on the decoder; 45 elements in one prototype seed). The logarithmic code — eight levels an octave, a nonzero v never coded 0 — had none in any run and ended at 1.027 on the decoder (prototype: within either side of f32). Scripts, every log and the oracle reports: `docs/ledger/moments-int8-2026-11-23/` (`run.sh` the row, `dead_band_probe.py` and `dead_band_probe.txt` the probe, `vcode_toy.py` the oracle comparison, `proto_vcode.py` the prototype).

### The v1.0.0.B close: three checks that are not throughput rows (2026-11-24)

Evidence for #154, #207, #208 and #218, kept with the measurements because
each is a number someone will want to re-take. Files:
`docs/ledger/close-2026-11-24/`. The host was on battery with Low Power
Mode on throughout: the step times below are ratios, not rows.

**The dispatch functions split by kernel family (S8 #154).**
`CpuBackend::Execute`, `MetalBackend::Encode` and `UpdateEngine::TrainImpl`
were the last functions over 200 lines; each is now one switch over
functions under the limit, case bodies moved verbatim. SmolLM-135M r8,
512 tokens a step, compiled before and after: the same plan bytes
(`0ece2c0b…`), and the same committed model on the CPU after 6 steps
(`e3936349…`) and on Metal after 20 (`ac4a0639…`) — `dispatch/sha.txt`.
Step time, the two packages interleaved in one session
(`dispatch/step_ms.txt`):

| backend | before, ms | after, ms | runs a side |
|---|---|---|---|
| CPU, 10 threads | 1,719.8 (1,713.0 – 1,722.8) | 1,720.4 (1,717.6 – 1,721.8) | 3 × 8 steps |
| Metal | 243.7 (226.9 – 246.7) | 246.2 (225.3 – 246.6) | 5 × 60 steps |

Medians, with the range. The Metal step sat at one of two levels (≈ 226
and ≈ 246 ms) on both sides, so the medians differ by which level the
middle run landed on; the CPU pair differs by 0.04 %. No difference is
measured; re-take on AC power before quoting an absolute number.

**The nightly's hang, reproduced (CR3 #207).** Main `043112d`'s fuzz
harness over the nightly's cached corpus (3,589 units, restored from
`fuzz-corpus-44918953982`) with a 120 s unit limit and the upload on
`always()`: libFuzzer wrote out a 326-byte unit at 164 s, two mutations
from a unit of that corpus (`nightly/timeout-f4679c5a…`, the report in
`nightly/timeout_report.txt`). Whether the cancelled nights held these
very bytes cannot be known — they uploaded nothing — but it is the same
harness, the same corpus and the same symptom. It is a v24 plan asking
for `grad_accum_steps` = 0x41000000 —
1,090,519,040 passes of the train program for one optimizer step. The
load contract has bounded the count at 65,536 since #223 and refuses this
plan by name; the input is `test/fuzz/seeds/regressions/timeout-nightly-grad-accum`.

**The segment mask on a genuine instruct checkpoint (#218).**
SmolLM2-135M-Instruct (EOS `<|im_end|>`, id 2; `<|endoftext|>`, id 0),
600 prompt/response records (`instruct/gen_corpus.py`), `--segment-mask
on`, S = 128: 221 records, every one holding more than one document,
14,132 response positions. Starts computed as `kSegmentStarts` computes
them (`instruct/violations.py`, `instruct/result.txt`): from the id the
plan carries (0), **0** response positions start after the first position
of their own prompt; from the EOS — the scan before #227, modelled on
this corpus, not a pre-fix build — **12,343** do.
Main `c7f1e50` (the stopgap) refuses `on` for this model by name and
decides `off` under `auto` (`instruct/screen_main_c7f1e50.txt`).

### A cross-stack matrix on a Kimi-K3-shaped stand-in, with a pretrained control (2026-11-30)

**What this is not.** It is not a Kimi-K3 row. `moonshotai/Kimi-K3` is
1.56 TB of weights (2.78 trillion stored tensor elements) and a 93-layer
mixture-of-experts decoder with latent and linear attention, 4-bit packed
weights and a vision tower: it fits neither this host (16 GB) nor the
importer (Llama-class decoders). The rows below are a seeded, random-init
Llama through `frontier_run.py synth` that keeps what the importer can
express of K3's text configuration — head width 128, a 4.71× feed-forward
ratio, RMSNorm ε 1e-5 — at 8 layers, hidden 512, vocabulary 8,192: 42.3 M
parameters. Every row is LoRA on a frozen base (r16, α 32, 57 adapters,
1,787,904 parameters in every stack), AdamW 1e-4 constant, 300 steps of
512 tokens, the docs corpus (763 records of 257 ids, 76 held out).

**The host's state.** Apple M5, **on battery with Low Power Mode on**
for every number (96 % → 59 % over the session), main at `ef20a0c`,
torch 2.14.0, mlx 0.32.2 / mlx-lm 0.31.3. Read ratios between rows, not
absolutes; nothing here compares with an AC section.

**The stand-in, f32, three adapter seeds** (`frontier_run.py matrix`, one
directory per seed — the tool caches `row_NN.json` beside `--out`, and a
second plan in the same directory silently reuses the first plan's rows;
`check` passes on all three):

| row | validation 0 → 300 | tokens/s (range) | step (ms) | peak RSS | device memory |
|---|---:|---:|---:|---:|---:|
| SeeAI `metal` | 9.1182 → 6.8751 | 6,463 (6,137–6,794) | 79.4 | 0.71 GB | arena, shared |
| SeeAI `cpu` (exact) | 9.1182 → 6.8751 | 1,037 (1,019–1,073) | 493.9 | 0.70 GB | — |
| torch.compile CPU f32 | 9.1182 → 6.8648 | 2,854 (2,850–2,857) | 179.4 | 1.09 GB | — |
| torch.compile MPS f32 | 9.1182 → 6.8648 | 6,509 (6,437–6,576) | 78.7 | 0.81 GB | 1.26 GB |
| MLX-LM true-f32 | 9.1182 → 6.8662 | 6,163 (5,729–6,503) | 83.3 | 0.70 GB | 0.90 GB |

**The 0.010 nats between SeeAI and torch in that table is batch order.**
The matrix varies the adapter seed and holds each stack's shuffle seed
fixed, and the stacks shuffle differently; the adapter-seed spread
(0.004) made the gap look systematic. Over five batch orders each at one
adapter seed (`order/batch_order_stats.json`): SeeAI `metal` 6.8671 ±
0.0047, torch.compile MPS 6.8667 ± 0.0061 — a difference of +0.0004 nats,
95 % interval −0.008 to +0.009 — and MLX-LM 6.8633 ± 0.0068 (one seed for
everything it randomizes, and a uniform adapter init). The adapter inits
of SeeAI and the torch row have the same spread (σ 0.043–0.045 against
0.044). A cross-stack loss gap of this size needs the shuffle seed varied
before it is called real.

**The control, a pretrained model** (SmolLM-135M, f32 base, r8, three
batch orders per GPU row; `smollm/control_results.json`): every stack
starts at 4.7074; at step 300 SeeAI `metal` 3.9750 (3.9639–3.9917),
torch.compile MPS 3.9728 (3.9632–3.9807), MLX-LM true-f32 3.9917
(3.9862–3.9946). SeeAI `metal` 2,179 tok/s (one timing run),
torch.compile MPS 1,903–1,946, MLX-LM 2,132–2,146, torch.compile CPU 832,
SeeAI `cpu` 256 (one 10 → 30-step slope).

**Half precision, and a result that needs a clean rerun.** bf16 rows
through the harness: on the stand-in MLX-LM all-bf16 13,471 tok/s and
torch.compile MPS (bf16 base) 9,915; on SmolLM-135M 4,415 and 2,793. The
SeeAI rows are `seeml-plan-probe --time` on an **uncertified** relaxed
plan (`--relaxed-for-measurement`; the executor alone, no feeder, no
evaluation, no loss claim): relaxed against exact is 76.3 against 79.1 ms
on the stand-in (ranges 71–86 and 75–91) and **236 against 228 ms on
SmolLM-135M** (220–287 and 225–237; 419 relaxed GEMMs executed per step,
the device reporting tensor ops) — no measurable gain on either shape,
about 0.49× of MLX-LM all-bf16 on SmolLM-135M. The 10-15 and 10-24
sections record 1.41–1.55× for the relaxed package; this is an f32-base
plan through the probe in Low Power Mode against a packaged int8-base
plan in a full run, so the two are not like for like, and the cause was
not investigated. On the CPU the relaxed plan (Accelerate) is 195.1
against 481.9 ms exact, 2.47×, 0.92× of torch.compile CPU's step.

**Where the exact CPU step goes** (`half/profile_summary.json`): frozen-
weight GEMMs 72 %, the rank-16 LoRA GEMMs 12 %, attention 11 %; 91.2
GFLOP of GEMM work a step, 189 GFLOP/s over the whole step against 468 on
the relaxed path. The serialized Metal profile (attribution only): the
LoRA family 42 % of kernel time, frozen GEMMs 25 %, the optimizer 11 %.

**Two measurement notes.** The harness's 40- and 160-step runs read SeeAI
`metal`'s step at 60–68 ms on this model where 300- and 600-step runs
give 77–82 and the probe 79.1: the quality-run slope is the number. And
the default `seeml-bench` fixtures run twice back to back differ by 0.2 %
at the median and 2.0 % at most (`fixtures/`), this session's noise floor.

Not run: a numerics certificate, the int8 base, the attention sweep, the
scale ladder, long sequences. Raw summaries in
`docs/ledger/k3-standin-2026-11-30/`.

## Tier C — Memory (the gate that refuses compiles)

| metric | definition | what it gates |
|---|---|---|
| **arena bytes / model bytes** | header `arena_size` vs source `.smf` size across model scales | the honest cost of training; grad-accumulation (2a) and remat (2b) success = this ratio falling |
| **arena breakdown** | persistent / IO / transient split (compile report already knows it) | which memory project fires first: transients ⇒ remat; persistent ⇒ 8-bit optimizer states |
| **probs-cache share** | attention P cache bytes / arena bytes as S grows | same flash-attention decision from the memory side |
| **estimator honesty ratio** | step-0 estimate / exact final gate value | must stay ≥ 1 and near 1 — the review found it 16× off for teachers once; this metric keeps the lower-bound claim measured, not asserted |
| **peak RSS vs arena** | OS-observed peak / (arena + plan) | the "one allocation" doctrine, verified: a drifting ratio means hidden allocation crept in |

## Tier D — Lifecycle latencies (the product feel)

| metric | definition | what it gates |
|---|---|---|
| **compile wall time** | `seeml-update-compile` end to end, per model scale | developer loop; autodiff/fusion passes are O(ops²) risks as models deepen |
| **load+validate ms** | `LoadFromMemory` (hash + contracts + validator over every instruction) | on-device startup; the validator is O(instructions) and must stay trivial vs training |
| **plan size / delta size** | `.seeu` bytes; later: adapter-only package bytes | the delta-only update-package project (pillar D2) — the headline there is this number collapsing from model-scale to adapter-scale |
| **gate (eval) time share** | 2×eval-pass wall / total update wall | if the gate costs >20% of the update, eval batching or fused-eval work is justified |
| **merge+commit ms/MB** | `RunMerge`+`CommitToModel` per model MB | the streamed COW commit's O(chunk) claim under load; the new delta-finiteness scan rides this path and must stay invisible |
| **checkpoint save/load ms** | per persistent-segment MB | resume UX; 8-bit optimizer states will change this |

## Tier E — Development-velocity metrics (speeding up the project itself)

| metric | definition | what it gates |
|---|---|---|
| **CI wall time per job** | each ci.yml job's duration trend | the per-diff feedback loop; when build-and-test crosses ~10 min, precompiled-header or unity-build work pays |
| **full local build time** | `build/build.sh` clean | same loop locally; the single biggest dev-speed lever in a -O2 -Werror tree |
| **suite runtime top-10** | slowest tests trend | keeps the 367-test suite honest — one 60 s test taxes every diff forever |
| **fuzz corpus coverage** | edges covered nightly (libFuzzer `-print_final_stats`) | whether the fourth arm (compile-of-SMF) is still finding new ground or needs structure-aware mutators |

## Reference points from this branch (not benchmarks — sanity anchors)

Measured once on the dev host (Apple Silicon, default threads) during
validation, to seed expectations until the harness lands: the demo MLP
e2e package compiles + builds in seconds; 300 training steps of the
16-wide MLP run in ~1 s; the token tiny-GPT (V=16, D=8, S=4) trains 300
steps to 0.7× loss in ~2 s; serial vs 8-thread committed models are
bitwise identical (the determinism overhead is therefore *measurable as
pure speedup*, no correctness tax).

## Pricing the frontier on a plan (`tool/frontier_exec.py`)

The frontier row above was measured with a matched PyTorch program and
`mlx_lm`'s own trainer on four real models. `frontier_exec.py price` regenerates that kind of
comparison for **any compiled plan**, by interpreting the plan's own
instruction stream through the frontier frameworks:

```sh
python3 tool/frontier_exec.py price out/pkg/update_plan.seeu \
    --backends torch,torch-mps --probe build/seeml-plan-probe \
    --cpp-backends cpu,metal --peak-gflops 1490 --report frontier.json
```

Each backend's cell carries `seeml-bench`'s fields under the same
definitions (`step_ms` by steps-regression, `rows_per_s`, `tokens_per_s` /
`samples_per_s`, `it_per_s`, `gemm_gflops` over the plan's own GEMM
instructions, `mfu` against `--peak-gflops`, `step_ms_min/max`), plus
`peak_rss_bytes` and the device string; the C++ numbers come from
`seeml-plan-probe --time` (the instruction stream alone — no feeder, no
evaluation — which is also all the Python side times). Read it with two
rules. **It is a floor on the frontier, not the frontier:** the interpreter
dispatches one opcode at a time, with no `torch.compile`, no `mx.compile`
and no fusion, so a hand-written program on the same framework is faster.
**MLX's default is not f32:** on recent Apple GPUs MLX's matmul runs a
reduced-precision mode (~1e-3 relative error against f64 — the tool
measures and prints it); `mlx` prices true f32 (`MLX_ENABLE_TF32=0`) and
`mlx-tf32` the shipped default, one per process because MLX latches the
switch. Any MLX throughput quoted without naming the mode is quoting the
reduced-precision one.

First row (Apple M5, the Tier A `dec_wide` shape V4096 D512 H8 S256 L4,
LoRA r16, 512 tokens/step, f32 base, 2026-09-17):

| executor | ms/step | tok/s | GEMM GFLOP/s | vs C++ CPU |
|---|---:|---:|---:|---:|
| SeeAI C++ `cpu` | 248.6 | 2,060 | 108 | 1.00× |
| PyTorch CPU (Accelerate/AMX), interpreted | 99.6 | 5,142 | 270 | 2.50× |
| PyTorch MPS, interpreted | 82.1 | 6,239 | 328 | 3.03× |
| MLX f32, interpreted | 58.6 | 8,734 | 459 | 4.24× |
| MLX TF32 default, interpreted | 52.2 | 9,802 | 515 | 4.76× |
| SeeAI C++ `metal` | 29.7 | 17,237 | 905 | 8.37× |

So on this plan the Accelerate exception is worth **at least 2.5×** on the
CPU (on the real models above `torch.compile` is 2.5–3.4× SeeAI's CPU
package and PyTorch eager 2.2–3.2×), and the C++ Metal backend runs
above what op-by-op MLX reaches — the real `mlx_lm` trainer, which
compiles its step, is the 0.80× (f32) / 0.39× (bf16) of the frontier row.

The same tool is the runtime's differential oracle — `frontier_exec.py
diff` — described in [tool/README.md](../tool/README.md).

## Tuning the kernel policy (`tool/autotune.py`)

The one knob the CPU kernels expose — the blocked GEMM's K and N tiles —
is measured offline, per host, by the Python plane, never inside the
compiler (Two-Plane Overhaul P2, #76; the design is in
[compiler.md](compiler.md)). One command tunes a host:

```bash
python3 tool/autotune.py tune --bench build/seeml-bench --out kernel_policy.json \
    --fixtures mlp_128x1024x2,dec_v256_d128_s128,dec_v512_d192_s32 --threads 10
python3 tool/autotune.py show kernel_policy.json
seeml-update-compile ... --kernel-policy kernel_policy.json   # consumes it
```

Every arm is one `seeml-bench --gemm-tiles K,N` run under this document's
discipline; arms are visited round-robin for `--rounds` (3) rounds and
each arm's per-key result is the median over rounds — medians of medians.
The score is the geometric mean over (fixture, threads) keys of rows/s
relative to the kernel-default arm, which is always swept, as is the
compiler's analytic tiling (`analytic_gemm_tiles` in the report — the
hypothesis #90 found 1.3–3.3× slow, now measured instead of emitted). The
winner is recorded only if it beats the defaults by `--min-gain` (3 %);
otherwise the table records that the defaults are best. Either way every
arm's numbers are kept beside the decision (`tuned.arms`), so the table is
an audit trail, not just an answer. The table is keyed on the host key the
bench printed; the compiler recomputes the same key and writes the tiles
into the plan header.

**Measured on the development host (2026-09-15, Apple M5, 10 threads,
fixtures `mlp_128x1024x2`, `dec_v256_d128_s128`, `dec_v512_d192_s32`, 3
rounds x 3 repeats, 18 arms, 10 minutes):** the kernel defaults are the
policy. Scores are geometric-mean rows/s relative to the default arm.

| arm | label | score |
|---|---|---|
| 256x512 | grid (best) | 1.005 |
| 32x256 | grid | 1.004 |
| 64x512 | grid | 1.004 |
| **64x256** | **default (recorded)** | **1.000** |
| 128x128 | grid | 0.989 |
| 64x64 | grid | 0.976 |
| 256x64 | grid | 0.960 |
| 512x16 | analytic (`SuggestGemmTiling`) | 0.903 |

Decision: `default-within-margin` — the best arm's 0.5 % is inside the
3 % noise line, so the table records 64x256 for this host key
(`arm64;Apple M5;cores=10;l1d=65536;l2=6291456;simd=4`). The analytic
tiling that packages used to ship with is 9.7 % slower here, in line with
#90's finding at larger shapes. A tuned entry is therefore not what this
host gets from P2; what it gets is the measurement that says so, and a
gate that cannot be fooled by the tiling again.

## The harness

All three pieces of this program exist:

1. **`tool/seeml_bench.cc`** compiles the standard fixture set in-process
   (the seeded builders the test suites share — two MLP stacks, three
   4-block decoders, one token-native decoder, plus an opt-in
   SmolLM-135M-shaped token decoder, `tok_smollm135m_q8`, that runs only
   when `--fixtures` names it: 30 blocks of D=576 / 9 heads / ffn 1536
   over a 49,152 vocabulary, q8 base, 512 tokens per step — the frontier
   row below, kept out of the default set and the nightly keys because a
   CPU sweep of it takes the better part of an hour) and emits one JSON
   per run:

   ```bash
   cmake -B build -DSEEML_BENCH=ON && cmake --build build --target seeml-bench
   # or: SEEML_BENCH=1 sh build/build.sh
   ./build/seeml-bench --out bench.json --threads 1,2,4,8
   # the geometry a package ships with: --gemm-tiles K,N or
   # --kernel-policy table.json [--target-host KEY], as the compiler takes them
   ```

   Per fixture, per thread width: per-step latency and fixed lifecycle
   cost by **steps-regression** (train `--steps-lo` then `--steps-hi`;
   slope = per-step, intercept = lifecycle — startup never pollutes the
   step number), Tier A `rows_per_s`, effective GEMM GFLOP/s (the FLOPs
   are summed from the plan's own instruction stream, 2·M·N·K over every
   GEMM), the fwd/bwd/optimizer split, and the Tier D lifecycle numbers
   (compile, load+validate, merge, checkpoint save), plus the
   external-standard fields of the table above (`tokens_per_s`,
   `it_per_s`, spread, train loss, peak RSS, and `mfu` when
   `--peak-gflops` names the host peak). Medians of `--repeats`
   (default 3); seeds and thread widths pinned. The CLI is strict, like
   the other tools: an unknown flag or a flag that cannot parse is exit 2,
   never a default. Report schema is 4 (2 added the external-standard
   fields, 3 the kernel policy, 4 the calibration block); every earlier
   key is unchanged, so stored baselines stay comparable.

2. **The nightly `bench` CI job** runs the harness, then restores the
   last green night of the same host and measuring setup from the
   actions cache (the fuzz-corpus trust model; the key is
   `bench-rolling-<BENCH_GENERATION>--` + `bench_compare.py --cache-key`)
   and gates via `tool/bench_compare.py`: a key's first >10% regression
   in Tier A `rows_per_s` warns, its second consecutive one **fails**.
   The comparer seeds the baseline on a host's first night and skips
   (never fails) fixtures that exist on only one side, so adding a
   fixture can't fail the night it lands. Two fail-closed rules keep the
   gate honest: a comparison with **zero overlapping keys is an error**
   (a renamed metric must re-seed deliberately, not pass silently), and a
   **pinned epoch baseline** (`--epoch-baseline`, the host's report
   committed at `docs/ledger/bench-epochs/<host slug>.json`, never rolled
   forward and never evicted) is diffed at a 15% threshold so a
   sub-10%/night drift cannot compound unnoticed. The cache is saved
   after every gate, failed ones included. A reseed dispatch
   (`reseed_baseline`) re-seeds the host it lands on; bumping
   `BENCH_GENERATION` in the job re-seeds every host.

   Cloud runners of one class differ by 15–35% on identical work, and a
   rolling baseline that only a green night replaces turns that into a
   high-water trap: one fast runner sets it and every ordinary runner
   fails until an equally fast one lands (Nightly #20–#23; 09-13/09-14 on
   the commit that was green on 09-12). Two mechanisms (P5, #79) keep the
   10% threshold meaningful across machines:

   - **Calibration.** `seeml-bench` (report schema 4) times a frozen,
     single-threaded reference kernel — a naive f32 i-k-j product over
     64 KiB matrices that shares no code with `runtime/executor`, so a
     SeeAI kernel regression cannot slow its own yardstick — before and
     after the fixtures, and records `calibration.calib_rows_per_s` (the
     median of both brackets), the two sides, and their `spread`.
     `bench_compare.py` divides the current run's rows/s by the ratio of
     the two calibration rates before applying the thresholds. A reference
     that predates schema 4 compares un-normalized with a note; a schema-4
     report without the block, two different calibration kernels, or a
     ratio outside [⅓, 3] are errors. The kernel's name
     (`sgemm_ikj_128_f32_v1`) is its identity: changing the loop bumps it.
   - **Two consecutive reds.** With `--state` a key's first regression is
     a warning (a `::warning::` annotation and the uploaded
     `bench-gate.log`); the job fails when the same key regresses against
     the same reference on the next run too. `--promote` makes the comparer
     the one that rolls the baseline: only a fully green gate does, so a
     warned run is never the next reference, and not while a red key
     goes unmeasured. The nightly never writes an epoch (`--seed-epoch`
     is for hand runs); pinning one is a commit. An epoch measured
     under another kernel policy or calibration kernel than the night's
     report is set aside with a notice, as if missing, until it is
     re-pinned — the change has already re-seeded the rolling baseline,
     and refusing the epoch would leave every pinned host red. An epoch
     from another host still fails closed.

   The epochs are the files in `docs/ledger/bench-epochs/`, each a
   calibrated (schema 4) green night. `test/tool/bench_compare_test.py` replays both
   incidents (all green) and an injected regression (warned, then failed),
   and shows the un-calibrated replay reproducing the four red nights.

3. **The step-latency instrumentation** lives in the engine behind
   `-DSEEML_STEP_TIMING` (set by `-DSEEML_BENCH=ON` / `SEEML_BENCH=1`):
   the training stream's phase boundaries — after the last loss-forward
   instruction, and at the first clip/optimizer instruction — are scanned
   once at load, and each step's wall clock is split across them into
   `UpdateEngine::step_timings()`. Default builds, and every emitted
   package, compile the exact untouched dispatch loop; the split answers
   Tier A's "where does the next kernel dollar go" (if bwd ≫ 2×fwd,
   attention backward or GEMM-TN is the target).
