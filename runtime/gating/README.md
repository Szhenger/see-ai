# runtime/gating — what the gate weighs and keeps

`gate.{h,cc}`: the engine runs the evaluations; this decides what each one
means ([runtime.md](../../docs/runtime.md#the-gate-no-improvement-no-change)
teaches the gate). `GateState` holds the source model's held-out score
(measured once, by the first run), the best evaluated state (the persistent
segment, its step, loss and accuracy) and patience (evaluations since the
best improved). `Snapshot` makes the current state the best, `Observe`
weighs one periodic evaluation, and `RestoreBest` copies the best back into
the arena before merge and commit. Without a validation set, `LossWindows`
holds the train-loss gate's first and last windows instead.

Both ride every checkpoint (SEKP) field for field, and a resume re-measures
the stored losses rather than trusting the file. The verdict itself — did
the loss improve, by the margin, did accuracy hold — is
`TrainReport::improved`, `ImprovedBy` and `AccuracyHeld`; the runner maps it
to exit 0 or 3.
