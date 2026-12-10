# runtime/host — the package entry

`update_main.cc` is the `main` every package carries; the emitter
(`compiler/backend/packaging/native_emitter.cc`) copies it in, filling two
markers with the compile's stated peaks:
`0.0 /*seeml:peak_gflops*/` and `0.0 /*seeml:gpu_peak_gflops*/`.
No library compiles it; packages, the emitter tests, the end-to-end CI jobs
and the tree's `build/seeml-model-update` do, the last with
`no_embedded_plan.cc`, the empty plan symbols of a package that reads its
plan from beside the binary.

- **Flags:** strict, refused by name, held to the plan
  (`recipe::RunFlagsViolation`). `--threads N` sizes the pool before the
  plan loads, over `$SEEML_THREADS` and the hardware's count; every width
  computes the same bits.
- **Run:** backend, plan, corpus and split; training; the verdict; merge and
  the durable commit, with the committed model's exporter report; the
  runtime screen (`FillRuntimeScreen`) and the staged `--report`.
- **Exit codes:** 0 committed; 1 failed (model untouched); 2 usage; 3
  rejected by the gate (model untouched); 4 committed, but `--report` or
  `--loss-log` could not be written; 5 stopped by SIGINT or SIGTERM.

**Cancellation.** A signal sets an atomic flag the engine polls once per
step (`TrainOptions::should_stop`); the handlers are installed just before
training, and a second signal kills (`SA_RESETHAND`). The run stops at the
step boundary and, with `--checkpoint`, checkpoints there; it skips the
closing evaluation, so `--force` cannot commit a partial update, and
`--resume` commits the bits the uninterrupted run commits
(`test/tool/runner_stop_test.py`).

**Raw text.** `--data` also takes a `.txt` (one document) or a `.jsonl` (one
`{"text"}` or `{"prompt", "response"}` per line). The host reads the
model's tokenizer section through `source/language/smf_preamble.h`; its hash
must be the plan's. The vendored ingest then builds exactly the dataset the
compiler's SDS of that text holds, so the run is the SDS run, byte for byte
(`test/tool/runner_text_test.py`). A feature plan, or one naming no
tokenizer, refuses raw text by name.

Not here: a QoS or affinity policy for the workers.
