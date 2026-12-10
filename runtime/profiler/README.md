# runtime/profiler — measured beside predicted

Every instrumentation site goes through here; only the always-on step and
evaluation clocks are read in the engine's train loop
(`TrainReport::step_seconds`, `eval_seconds`).

- `runtime_screen.{h,cc}` — `FillRuntimeScreen` sets the plan's own numbers
  (the identity manifest's hashes, the memory the device holds, the work of
  a step, the step time the stated peak predicts) beside what the run
  measured (step time, achieved rate and utilization, peak RSS against the
  plan, checkpoint cost, the losses, the input-blind loss, the accuracy, the
  gate's verdict and the thread count). `model_update` prints it and writes
  it to `--report`; `seeml-bench` carries it in every thread row under
  `"runtime"` (`test/tool/bench_runtime_test.py`).
- `FillEnergyRows` adds `energy_meter`, `energy_joules` and
  `energy_per_token` (joules ÷ `TokensTrained`: steps × rows per optimizer
  step). Only a GPU run gets a number, from the GPU domain: the counters are
  whole-SoC, and an unprivileged reader sees the CPU's in bursts. Otherwise
  `energy_meter` says why — no meter on this host, then a cpu run, then a
  GPU domain that read nothing.
- `energy_meter.h` — `EnergyMeter` reads the SoC's counters through IOReport,
  opened at run time. It is real under Apple clang (packages built there
  link CoreFoundation) and a stub that reports itself unavailable elsewhere.
- `step_timings.h` — `StepProfiler` owns the forward / backward / optimizer
  split (`StepTimings`, the phases found by `ScanPhases`) in
  `SEEML_STEP_TIMING` builds; in every other build each hook is the bare call
  it wraps.
- `kernel_profile.h` — `KernelProfile` and `SpanLog` hold and print the Metal
  backend's `SEEML_METAL_PROFILE` per-kernel table and `SEEML_METAL_SPANS`
  command-buffer rows; the backend only serializes the stream and reads the
  GPU timestamps.
