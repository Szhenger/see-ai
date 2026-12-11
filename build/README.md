# Building SeeML

## What does it even mean to "build" a program?

You've written source code — text files ending in `.cc` and `.h`. A computer
can't run text; it runs machine code. **Building** turns one into the other,
in two steps worth keeping separate in your head:

1. **Compile.** The compiler (`clang++` or `g++`) translates *one* `.cc` file
   at a time into an **object file** (`.o`): machine code with holes where it
   calls functions defined in other files.
2. **Link.** The linker stitches the object files together, filling every
   hole with the address it needs, into one runnable **executable**.

*Many `.cc` → many `.o` → one program.* For one file,
`clang++ hello.cc -o hello` is the whole build; every build system, however
fancy, automates those two steps for many, so `build` is one word instead of
a hundred commands.

## What's actually in this folder

The `.o` files and executables land here, git-ignored: regenerated, never
edited. **The one file you'd ever open is `build.sh`.** (CMake is driven by
`CMakeLists.txt` in the repository root.)

```
build/
  build.sh              the CMake-free build (tracked, with this README)
  *.o                   object files                       ── generated
  seeml-update-compile  the compiler                       ── generated
  seeml-seeu-dump       the plan disassembler              ── generated
  seeml-abi             the ABI manifest generator         ── generated
  seeml-tokenize        the core's tokenizer over an SMF   ── generated
  seeml-plan-probe      one plan section, every write traced ── generated
  seeml-model-update    the device's runner, disk mode     ── generated
  seeml-bench           the benchmark harness (SEEML_BENCH=1 only)
  seeml_*_test          one executable per suite           ── generated
```

## The two ways to build

**Option A — `build.sh` (no tools required).** A plain shell script that needs
nothing but a C++ compiler. Read it top to bottom and you see *every* command:
each `.cc` compiled into a `.o`, then the tools and every suite linked. When a
build breaks on an unfamiliar machine, the whole build is one file you can
read.

```bash
sh build/build.sh
```

**Option B — CMake (the industry standard).** CMake reads `CMakeLists.txt`,
works out the commands for *your* platform, and hands them to `make` or
`ninja`. It rebuilds only what changed, integrates with IDEs, runs the suites
through `ctest`, and carries the sanitizer and fuzzing builds CI uses.

```bash
cmake -S . -B build-cmake      # -S = source dir, -B = where to put the build
cmake --build build-cmake -j   # -j = compile files in parallel
ctest --test-dir build-cmake   # run every test suite
```

The *separate* `build-cmake/` directory is an "out-of-source build": delete
it to start clean, and never commit an artifact.

## Switches

`build.sh` reads its switches from the environment, where empty, `0`,
`off`, `false`, `no` and `n` (any case) are off and anything else is on.
CMake takes the same names as `-D<name>=ON`, plus two of its own.

| switch | what it does |
|---|---|
| `CXX` (`build.sh`; default `c++`) | the compiler to use |
| `SEEML_BENCH` | compiles the runtime with the per-phase step clock and links `seeml-bench` |
| `SEEML_ACCELERATE` | Apple hosts: the CPU backend runs a relaxed plan's f32- and int8-weight GEMMs on Accelerate |
| `SEEML_NO_METAL` | Apple hosts: build the Metal backend's stub instead of the backend |
| `-DSEEML_SANITIZE="address;undefined"` or `thread` | CMake only: the sanitizer builds |
| `-DSEEML_FUZZ=ON` | CMake only, clang: builds the libFuzzer harness `seeml_fuzz_formats` and instruments every target |

## Reading a compile command

Every compile in `build.sh` uses the same flags:

| flag | what it does |
|---|---|
| `-std=c++23` | the 2023 C++ standard (the code relies on `std::expected`) |
| `-I.` | look for `#include "..."` files from the repository root |
| `-O2` | optimize (a good speed/compile-time balance) |
| `-Wall -Wextra -Wold-style-cast` | warnings: the compiler pointing at likely mistakes |
| `-Werror` | every warning is a hard error, so none can be ignored |
| `-pthread` | threads (the runtime parallelizes its kernels) |
| `-DSEEML_SOURCE_DIR=...` | the repository's path, for tests that read checked-in files |
| `-c` / `-o NAME` | compile only, don't link yet / name the output |

## After it builds

Every suite is its own executable: `./build/seeml_pass_manager_test`.

## Where to go next

This is *building the compiler*. The update package it emits carries *its
own* generated `build.sh`, which compiles the vendored runtime on the device —
that flow, and every command-line flag, is in
**[docs/usage.md](../docs/usage.md)**. The test tree these drivers compile is
mapped in [test/README.md](../test/README.md).
