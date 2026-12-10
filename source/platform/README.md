# source/platform — the OS seam

The OS calls the runtime makes, header-only so the package vendors them as
they are.

- **`file_map.h`:** `FileMapping`, a move-only mapped region, and `MapFile`:
  the source model read-only, the plan beside the binary copy-on-write.
- **`memory.h`:** `DetectHostMemoryBytes` (the compiler's resource contract,
  the loader's arena refusal) and `PeakRssBytes` (the runtime screen,
  `seeml-bench`).
- **`durable.h`:** every OS call the storage role makes.
  - The sidecar: `CreateExclusive` (only creates: an existing name, a
    symlink included, refuses), `StreamOver`, `WriteSome`, `SyncFile`,
    `CloseFile`, `RemoveFile`; plain writes: `CreateForWrite`,
    `OpenStreamForWrite`.
  - The replace: `AtomicReplace`, `ParentDirectory`, `SyncParentDirectory`.
  - The in-place edit: `SyncStream`, `SeekStream` (64-bit).
  - The commit lock: `TryLockExclusive`, `ReleaseLock`.
  - Dead writers: `ProcessId`, `ListDirectory`, `ProcessMayBeAlive` (true on
    any doubt). `DurableTrace` records the steps' order for tests.

`runtime/storage/durable_io.cc` keeps the discipline and makes no POSIX or
Win32 call of its own. Each staged write goes to an exclusively created
sidecar `<path>.tmp.<pid>.<n>`, is synced and renamed over its destination,
and the directory is synced; the next commit to a path removes only the
sidecars whose process is gone
([runtime.md](../../docs/runtime.md#why-just-write-the-file-is-a-bug)).

CI runs the POSIX bodies. The Win32 branches in `durable.h` are untested:
Windows is unsupported, and the tree does not build there as written
(`SPECIFICATION.md` §12).
