# SeeAI v1.0.0.A next to torch.compile and MLX-LM on a Kimi-K3-shaped stand-in

Run 2026-11-30, main `ef20a0c`, Apple M5 (10 cores, 16 GB), macOS 26, **on battery with Low Power Mode on** (waived by the requester; battery 96 % to 62 % over the two sessions). torch 2.14.0, mlx 0.32.2, mlx-lm 0.31.3, transformers 5.17.0.

## This is not Kimi-K3

`moonshotai/Kimi-K3` cannot be run on this machine or by this compiler:

- **Size:** 2.78 trillion stored tensor elements (most of them 4-bit-packed bytes) in 1.56 TB of weights, against 16 GB of RAM and 650 GB of free disk.
- **Architecture:** a 93-layer mixture-of-experts decoder (896 experts, 16 per token) with low-rank multi-head latent attention, 69 linear-attention layers, a `situ` activation, MXFP4-packed weights, custom modelling code and a vision tower. SeeAI imports Llama-class decoders only.
- **Pretraining:** SeeAI trains LoRA adapters on a frozen base. Every row below is LoRA; none is pretraining.

What ran instead is a seeded, random-initialized Llama-style decoder that keeps the parts of K3's text configuration SeeAI can express: 128-wide attention heads, a 4.71× feed-forward ratio, RMSNorm ε 1e-5. Only `config.json`, the licence head and the tokenizer config were read from the K3 repository; no weights and no custom code.

| | Kimi-K3 (text tower) | Stand-in |
|---|---|---|
| Size | 2.78 T stored elements, 1.56 TB | 42.3 M parameters, 169 MB |
| Layers | 93 | 8 |
| Hidden size | 7,168 | 512 |
| Head width | 128 | 128 (4 heads) |
| Feed-forward | 33,792 dense; MoE 896 × 3,072 | 2,416 dense (4.71×) |
| Vocabulary | 163,840 | 8,192 (BPE trained on the corpus) |
| Attention | MLA + linear attention | full causal attention, RoPE |
| LM head | untied | tied (the harness's path) |


## Setup

- Corpus: the repository's `docs/` tree (728 kB), 763 records of 257 tokens; the last 76 held out. Every stack trained on the same records (digest `f63797a5dda82f00`).
- LoRA rank 16, α 32, on the seven projections of every layer and the head: 57 adapters, 1,787,904 trainable parameters in every stack.
- AdamW, lr 1e-4 constant, weight decay 0.01, no clip, 300 steps of 512 tokens, f32 throughout.
- Three adapter seeds (42, 43, 44) per stack; rows strictly serial; `frontier_run.py check` passed on all three matrices.
- "Apple MPS" is read as PyTorch's MPS backend under `torch.compile`. MLX-LM (true f32) is an extra row.


## Results (mean of three seeds; range in brackets)

| Stack | Val loss, step 0 | Val loss, step 300 | Val accuracy | Tokens/s | Step (ms) | Peak RSS | GPU memory | GPU energy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SeeAI metal | 9.1182 | 6.8751 [6.8743–6.8767] | 4.1 % | 6,463 [6,137–6,794] | 79.4 | 0.71 GB | — | 1.06 mJ/token |
| SeeAI cpu | 9.1182 | 6.8751 [6.8743–6.8767] | 4.1 % | 1,037 [1,019–1,073] | 493.9 | 0.70 GB | — | — |
| torch.compile cpu | 9.1182 | 6.8648 [6.8642–6.8652] | 5.4 % | 2,854 [2,850–2,857] | 179.4 | 1.09 GB | — | — |
| torch.compile mps | 9.1182 | 6.8648 [6.8642–6.8652] | 5.4 % | 6,509 [6,437–6,576] | 78.7 | 0.81 GB | 1.26 GB | 0.96 mJ/token |
| MLX-LM gpu | 9.1182 | 6.8662 [6.8636–6.8676] | 5.3 % | 6,163 [5,729–6,503] | 83.3 | 0.70 GB | 0.90 GB | 0.95 mJ/token |

## Findings

1. **Forward parity holds.** All five stacks start from the same validation loss, 9.11824 nats, to the fifth decimal.
2. **No detectable difference in the loss reached.** In the three-seed matrix SeeAI ended 0.0104 nats above PyTorch, which was batch order: the matrix fixes it inside each stack and it differs between stacks. Over five batch orders each (adapter seed fixed), SeeAI Metal ends at 6.8671 ± 0.0047 and torch.compile MPS at 6.8667 ± 0.0061; the difference is +0.0004 nats with a 95 % interval of -0.0077 to +0.0085. Against MLX-LM (6.8633 ± 0.0068, whose one seed sets both adapter init and batch order) it is +0.0038 (-0.0050 to +0.0125). The two adapter initializations have the same spread (standard deviation 0.043–0.045 in SeeAI against 0.044 in the PyTorch row).
3. **Each stack's CPU and GPU backends agree.** SeeAI CPU and Metal reach the same validation loss to within 1e-6 at every seed, as PyTorch's CPU and MPS rows do.
4. **On the GPU the three stacks are indistinguishable in speed.** SeeAI Metal 6,463 tok/s, torch.compile MPS 6,509, MLX-LM 6,163. SeeAI's step is 75–83 ms in the matrix, 77–82 ms from separate 300- and 600-step runs and 79 ms in the executor probe; the harness's short 40- and 160-step runs read 61–68 ms and are not representative.
5. **On the CPU SeeAI's exact path is 0.36× of torch.compile** (1,037 against 2,854 tok/s). The certified Accelerate path was not run.
6. **Memory:** SeeAI holds 0.71 GB resident with the arena shared with the GPU; torch.compile MPS holds 0.81 GB resident plus 1.26 GB on the device; MLX-LM 0.70 plus 0.90.
7. **GPU energy per token** is within 12 % across the three GPU stacks (1.06, 0.96, 0.95 mJ), GPU counter only, in Low Power Mode.
8. **Lifecycle:** a SeeAI Metal update of 300 steps takes 26 s, of which the two gate evaluations are 2.5 s and the durable commit 0.28 s; all six SeeAI matrix runs were accepted by the gate. torch.compile's first step took 17 s (CPU) and 13 s (MPS) cold and 2–3 s once its cache was warm; SeeAI's compile happens on the build host and was not timed here.


## Pretrained control: SmolLM-135M (f32 base, rank 8, 300 steps, three batch orders)

| Stack | Val loss, step 0 | Val loss, step 300 (three batch orders) | Mean | Tokens/s | Peak RSS | GPU memory |
|---|---:|---|---:|---:|---:|---:|
| SeeAI Metal | 4.7074 | 3.9639, 3.9917, 3.9694 | 3.9750 | 2,179 | 2.35 GB | shared arena |
| torch.compile MPS | 4.7074 | 3.9632, 3.9744, 3.9807 | 3.9728 | 1,903 | 1.31 GB | 2.57 GB |
| MLX-LM (f32) | 4.7074 | 3.9946, 3.9862, 3.9943 | 3.9917 | 2,132 | 1.15 GB | 2.10 GB |
| torch.compile CPU | 4.7074 | 3.9632 (one order) | — | 832 | 2.49 GB | — |
| SeeAI CPU | — | not run (timing only) | — | 256 | 2.33 GB | — |

On a real pretrained model the picture is the same: identical starting loss, SeeAI within +0.0022 nats of PyTorch (inside the batch-order spread of either), SeeAI Metal at 1.15× of torch.compile MPS and 1.02× of MLX-LM, and SeeAI's exact CPU path at 0.31× of torch.compile CPU. SeeAI adapts 3,024,384 parameters here against the frameworks' 2,840,064, the k/v head expansion the harness expects.

## Half precision on the stand-in (uncertified, SeeAI rows probe-timed)

| Row | Step (ms) | Tokens/s | Note |
|---|---:|---:|---|
| MLX-LM all-bf16 | 38.0 | 13,471 | val loss 300: 6.8648 |
| torch.compile MPS, bf16 base | 51.6 | 9,915 | val loss 300: 6.8653 |
| SeeAI Metal, relaxed plan | 76.3 | 6,712 | executor only; exact plan the same way: 79.1 ms |
| SeeAI CPU, relaxed plan (Accelerate) | 195.1 | 2,624 | executor only; exact plan the same way: 481.9 ms |

- **No measurable gain from the relaxed kernels on Metal in this session.** On the stand-in the relaxed step is 76.3 ms (71–86) against 79.1 ms exact (75–91); frozen GEMMs are only a quarter of its Metal kernel time. On SmolLM-135M, the model the milestone's line is defined on, it is 236 ms (220–287) against 228 ms exact (225–237), with 419 relaxed GEMMs executed per step. The docs record 1.41–1.55× for that plan; this session does not reproduce it. The two are not like for like (the docs' rows are the packaged int8-base plan in a full run; these are an f32-base plan timed through the executor probe, on battery in Low Power Mode), and the cause was not investigated.
- So against half-precision frameworks SeeAI sits at about 0.50× of MLX-LM all-bf16 and 0.68× of torch.compile's bf16 base on the stand-in, and on SmolLM-135M at 0.49× of MLX-LM all-bf16 (4,415 tok/s) and 0.78× of torch.compile's bf16 base (2,793). The docs' last reading of the milestone's line was 0.74× of MLX-LM.
- On the CPU the relaxed plan is 2.47× the exact one and 0.92× of torch.compile CPU.
- These SeeAI rows were timed with `seeml-plan-probe --relaxed-for-measurement` on a plan with no numerics certificate (111 relaxed GEMMs per step executed). They carry no loss claim, and such a plan cannot be packaged or run on a device.

## Where the CPU time goes (stand-in, exact plan)

Frozen-weight GEMMs are 72 % of the exact CPU step, the rank-16 LoRA GEMMs 12 % and attention 11 %. One step is 91.2 GFLOP of GEMM work in SeeAI's plan, so the whole step runs at 189 GFLOP/s on SeeAI's portable kernels and 468 on the relaxed Accelerate path; the same work divided by torch.compile's step time would be 509 (an equivalent, not a measured torch rate). The 0.36× is consistent with portable GEMM kernels against Accelerate, which PyTorch uses on this host; no per-kernel torch profile was taken. On Metal (a serialized profile, for attribution only) the LoRA family is 42 % of kernel time, frozen GEMMs 25 % and the optimizer 11 %.

## Standard fixtures (`seeml-bench`, CPU run twice, Metal once)

- Noise floor: the two CPU runs differ by 0.2 % at the median and 2.0 % at most.
- Metal is 1.4× to 4.6× the 10-thread CPU on these small fixtures.
- Going from 1 to 10 threads gives 0.72× to 2.57×; the smallest fixture (`tok_v64_d64_s16`) is slower at 10 threads than at 1.


## Limits

- A 42 M-parameter dense stand-in says nothing about K3's MoE routing, linear attention, 4-bit weights or scale.
- Battery and Low Power Mode: absolute numbers are not comparable with any AC run; read ratios between rows on the same device.
- One corpus, 300 steps. The MLX-LM row has one seed for everything it randomizes, and its adapters start from a uniform draw where SeeAI's and the PyTorch row's start from a normal one, so its five rows are five seeds, not five batch orders at one init.
- The control's SeeAI CPU figure is one 10-to-30-step slope; the control's Metal ratios rest on one SeeAI timing run. Batch-order and control rows ran outside the harness's `matrix`/`check`, with the same record digests confirmed by hand.
- Fixture thread scaling crosses performance and efficiency cores, and every ratio here was taken in Low Power Mode.
- Not run: a numerics certificate for the relaxed plan (hours), the int8 base, long sequences, the scale ladder.
- Of the procedure written earlier (`out/bench-2026-11-30/PROCEDURE.md`) this run covers the frontier matrix with seeds and batch orders, a pretrained control, half-precision rows, the lifecycle split, GPU energy, a per-family profile and the default `seeml-bench` fixtures with an A/A pair. It does not cover the attention sweep, the scale ladder, long sequences or certified relaxed rows, and the test suites were not re-run today (CI is green at this commit).


Files (this directory): `frontier_s42.json`, `frontier_s43.json`, `frontier_s44.json` and `plan_s*.json` (the three matrices), `results.json` and `analyze.py` (their summary), `order/` (the batch-order runs and `batch_order_stats.json`), `smollm/` (the pretrained control, its bf16 rows and probe timings), `half/` (the stand-in's bf16 rows, probe timings and profiles), `fixtures/` (`seeml-bench`, CPU twice and Metal once), `timing/` (the 150/300/600-step runs), `report_standin_s42.json`, `export.log`, `power_*.txt`.
