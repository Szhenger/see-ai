// =============================================================================
// NativeEmitter tests: the packaged update program's files exist, the raw
// plan round-trips through the runtime loader, and the generated TUs carry
// the embedded plan symbols the driver links against.
// =============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#endif

#include "compiler/backend/packaging/native_emitter.h"
#include "compiler/driver/update_compiler.h"
#include "runtime/dispatcher/update_engine.h"
#include "source/language/model_format.h"
#include "test/framework/seetest.h"
#include "test/support/builders.h"
#include "test/support/scoped_temp_dir.h"

namespace {

using namespace seeml::update;
using seeml::testing::BaseConfig;
using seeml::testing::MakeMlp;
using seeml::testing::RepoRoot;
using seeml::testing::ScopedTempDir;

std::string ReadText(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
}

TEST(NativeEmitter, ATreeWithoutTheRuntimeWritesNothing) {
  // Review 2026-11-25: run through PATH from another directory, the
  // compiler looked for the runtime in the current directory, wrote the
  // plan and its embedded TU, and then failed on the runner — into an
  // existing package, a new plan beside the old runtime. The sources are
  // checked first, and the refusal names the tree.
  ScopedTempDir dir;
  SmfModel model = MakeMlp(6, 10, 3, 1);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(BaseConfig(4)).Compile(model));
  const std::string elsewhere = (dir.path() / "not-a-checkout").string();
  std::filesystem::create_directories(elsewhere);
  const std::string fresh = (dir.path() / "fresh").string();
  EXPECT_ERROR_CONTAINS(EmitNativePackage(compiled.plan, fresh, elsewhere),
                        "nothing was written");
  EXPECT_FALSE(std::filesystem::exists(fresh));
  // An existing package is left byte for byte as it was.
  const std::string out_dir = (dir.path() / "pkg").string();
  ASSERT_OK(EmitNativePackage(compiled.plan, out_dir, RepoRoot()));
  const std::string before = ReadText(out_dir + "/update_plan.seeu");
  UpdateConfig other = BaseConfig(4);
  other.lora.rank = 2;
  ASSERT_OK_AND_ASSIGN(CompiledUpdate recompiled,
                       UpdateCompiler(other).Compile(model));
  EXPECT_ERROR_CONTAINS(EmitNativePackage(recompiled.plan, out_dir, elsewhere),
                        "is not a checkout");
  EXPECT_EQ(ReadText(out_dir + "/update_plan.seeu"), before);
}

TEST(NativeEmitter, EmitsCompletePackage) {
  ScopedTempDir dir;
  SmfModel model = MakeMlp(6, 10, 3, 1);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(BaseConfig(4)).Compile(model));

  const std::string out_dir = (dir.path() / "pkg").string();
  std::filesystem::create_directories(out_dir);
  // A stub the packer left from an earlier pack of this directory must not
  // outlive a fresh decimal emission: build.sh would prefer it.
  std::ofstream(out_dir + "/update_plan_embedded.S") << "stale";
  ASSERT_OK_AND_ASSIGN(EmitPaths paths,
                       EmitNativePackage(compiled.plan, out_dir, RepoRoot()));
  EXPECT_FALSE(std::filesystem::exists(out_dir + "/update_plan_embedded.S"));

  for (const std::string& p : {paths.plan_file, paths.embedded_tu,
                               paths.main_tu, paths.build_script}) {
    EXPECT_TRUE(std::filesystem::exists(p));
    EXPECT_GT(std::filesystem::file_size(p), 0u);
  }

  // The raw .seeu artifact is directly loadable by the update runtime.
  seeml::update_rt::UpdateEngine engine;
  EXPECT_OK(engine.LoadFromFile(paths.plan_file));

  // The embedded TU defines the aligned byte-array symbols the generated
  // driver expects to link against.
  const std::string embedded = ReadText(paths.embedded_tu);
  EXPECT_STR_CONTAINS(embedded, "kSeemlUpdatePlan");
  EXPECT_STR_CONTAINS(embedded, "kSeemlUpdatePlanSize");
  EXPECT_STR_CONTAINS(embedded, "aligned(64)");

  const std::string main_tu = ReadText(paths.main_tu);
  EXPECT_STR_CONTAINS(main_tu, "UpdateEngine");
  // The two package modes (#158) meet in the driver: an embedded plan
  // (a nonzero kSeemlUpdatePlanSize) loads from memory; otherwise the
  // plan file beside the executable — or --plan FILE — is mapped, through
  // the same validation, and a missing file fails closed with the mode
  // spelled out.
  EXPECT_STR_CONTAINS(main_tu, "kSeemlUpdatePlanSize > 0");
  EXPECT_STR_CONTAINS(main_tu, "\"--plan\"");
  EXPECT_STR_CONTAINS(main_tu,
                      "ExecutableDir(argv[0]) + \"/\" + kPlanFileName");
  EXPECT_STR_CONTAINS(main_tu, "kPlanFileName = \"update_plan.seeu\"");
  // Both routes load under the one relaxed permit the binary has: the seal
  // its build compiled in, zero unless build.sh's certificate gate passed
  // (F2 #206). The runner has no flag that widens it.
  EXPECT_STR_CONTAINS(main_tu,
                      "engine.LoadFromFileMapped(plan_path, kRelaxedPermit)");
  EXPECT_STR_CONTAINS(
      main_tu, "engine.LoadFromMemory(kSeemlUpdatePlan, kSeemlUpdatePlanSize,");
  // The seal, and the scope its certificate states (2026-12-11: the CPU
  // alone, or every backend).
  EXPECT_STR_CONTAINS(main_tu,
                      "using Permit = seeml::update_rt::RelaxedPlanPermit;");
  EXPECT_STR_CONTAINS(
      main_tu,
      "Permit::CertifiedPlan(\n"
      "      SEEML_CERTIFIED_PLAN_HASH, SEEML_CERTIFIED_SCOPE_CPU");
  EXPECT_STR_CONTAINS(main_tu, "#define SEEML_CERTIFIED_PLAN_HASH 0ull");
  EXPECT_STR_CONTAINS(main_tu, "#define SEEML_CERTIFIED_SCOPE_CPU 0");
  EXPECT_EQ(main_tu.find("UncertifiedForMeasurement"), std::string::npos);
  EXPECT_STR_CONTAINS(main_tu, "this package carries no embedded plan");
  EXPECT_STR_CONTAINS(main_tu, "[--plan update_plan.seeu]");

  // The package is self-contained: the runtime sources are vendored in and
  // the build script compiles them from the package directory, never from
  // the repository checkout.
  for (const char* rel : {"runtime/dispatcher/update_engine.cc",
                          "runtime/loader/contract.cc",
                          "runtime/executor/update_kernels.h",
                          "runtime/executor/gemm.cc",
                          "runtime/executor/elementwise.cc",
                          "runtime/executor/activation.cc",
                          "runtime/executor/normalization.cc",
                          "runtime/executor/loss.cc",
                          "runtime/executor/optimizer.cc",
                          "runtime/executor/attention.cc",
                          "runtime/pipeline/dataset.cc",
                          "runtime/pipeline/batch_pipeline.cc",
                          "runtime/storage/durable_io.cc",
                          "runtime/verifier/plan_validator.cc",
                          "runtime/storage/checkpoint.cc",
                          "runtime/diagnostics/diagnostic.h",
                          "runtime/diagnostics/executing/error.h",
                          "source/plan/update_types.h",
                          "source/plan/config.h",
                          "source/plan/instruction.h",
                          "source/plan/schema.h",
                          "source/identity/hash.h",
                          "source/parallel/parallel_for.h",
                          "source/parallel/parallel_for.cc"}) {
    EXPECT_TRUE(std::filesystem::exists(std::filesystem::path(out_dir) / rel));
  }
  const std::string script = ReadText(paths.build_script);
  EXPECT_STR_CONTAINS(script, "dispatcher/update_engine");
  // Review 2026-11-25: what the package is built for is the compiler's
  // answer (its macros), never the build host's — `uname` gave a Linux
  // host cross-compiling for Apple no Metal — and $CXX is never quoted
  // into one word ("xcrun clang++" silently took the Metal stub).
  EXPECT_STR_CONTAINS(script, "CXX_MACROS=$($CXX $FLAGS -dM -E");
  EXPECT_STR_CONTAINS(script, "TARGET_APPLE");
  EXPECT_TRUE(script.find("uname") == std::string::npos);
  EXPECT_TRUE(script.find("\"$CXX\" --version") == std::string::npos);
  // The vendored runtime is threaded: the script must compile the parallel
  // substrate and link with -pthread.
  EXPECT_STR_CONTAINS(script, "source/parallel/parallel_for.cc");
  EXPECT_STR_CONTAINS(script, "pipeline/batch_pipeline");
  EXPECT_STR_CONTAINS(script, "-pthread");

  // The GEMM tile geometry travels in the plan header (v11), decided by
  // the driver from the kernel-policy table or the defaults — the script
  // bakes no host-derived tiling (#90: the analytic one it used to emit
  // ran 1.3–3.3x slower than the kernel defaults). The SEEML_TILE_FLAGS
  // hook stays, empty by default, to change the compiled-in default.
  EXPECT_STR_CONTAINS(script, "TILE_FLAGS=\"${SEEML_TILE_FLAGS-}\"");
  EXPECT_TRUE(script.find("${SEEML_TILE_FLAGS--D") == std::string::npos);
  EXPECT_STR_CONTAINS(script, "$TILE_FLAGS");

  // The script consumes whichever embedded-plan TU the package carries:
  // the packer's .incbin stub when present (assembled without the C++
  // flags — it is preprocessed assembly), else the decimal TU emitted here.
  EXPECT_STR_CONTAINS(script, "if [ -f update_plan_embedded.S ]; then");
  EXPECT_STR_CONTAINS(
      script, "$CXX -c update_plan_embedded.S -o update_plan_embedded.o");
  EXPECT_STR_CONTAINS(
      script,
      "$CXX $FLAGS -c update_plan_embedded.cc -o update_plan_embedded.o");
  EXPECT_STR_CONTAINS(script, "update_main.o update_plan_embedded.o");
  // ... and with neither TU present, the disk mode (#158): the script
  // writes the two-line TU that defines an empty plan, compiles it under
  // the same name, and never stops the build for a missing embed TU.
  EXPECT_STR_CONTAINS(script, "elif [ -f update_plan_embedded.cc ]; then");
  EXPECT_STR_CONTAINS(
      script, "$CXX $FLAGS -c update_plan_none.cc -o update_plan_embedded.o");
  EXPECT_STR_CONTAINS(script,
                      "const unsigned char kSeemlUpdatePlan[1] = {0}; "
                      "const size_t kSeemlUpdatePlanSize = 0;");
  EXPECT_STR_CONTAINS(script, "ship update_plan.seeu beside it");
  EXPECT_EQ(script.find("run tool/pack_update.py on this directory first"),
            std::string::npos);
  EXPECT_EQ(script.find("exit 1"), std::string::npos);

  // The build script is marked executable.
  const auto perms = std::filesystem::status(paths.build_script).permissions();
  EXPECT_TRUE((perms & std::filesystem::perms::owner_exec) !=
              std::filesystem::perms::none);
}

TEST(NativeEmitter, ThePackageCompilesTheTokenizerAndTheTextIngest) {
  // S6 #152: the tokenizer and the text ingest (sanitize, deduplicate,
  // encode, pack) the device re-runs on its own text are vendored into the
  // package AND compiled and linked by its build script — a vendored file
  // that nothing compiles proves nothing.
  ScopedTempDir dir;
  SmfModel model = MakeMlp(6, 10, 3, 1);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(BaseConfig(4)).Compile(model));
  const std::string out_dir = (dir.path() / "pkg").string();
  std::filesystem::create_directories(out_dir);
  ASSERT_OK_AND_ASSIGN(EmitPaths paths,
                       EmitNativePackage(compiled.plan, out_dir, RepoRoot()));
  for (const char* f :
       {"source/tokenizer/byte_level_bpe.cc",
        "source/tokenizer/byte_level_bpe.h", "source/tokenizer/text_ingest.cc",
        "source/tokenizer/text_ingest.h", "source/tokenizer/unicode_tables.h",
        "source/language/dataset_format.h"})
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/" + f));
  const std::string script = ReadText(paths.build_script);
  EXPECT_STR_CONTAINS(
      script, "-c source/tokenizer/byte_level_bpe.cc -o byte_level_bpe.o");
  EXPECT_STR_CONTAINS(script,
                      "-c source/tokenizer/text_ingest.cc -o text_ingest.o");
  EXPECT_STR_CONTAINS(script, "byte_level_bpe.o text_ingest.o");
}

TEST(NativeEmitter, SkipsTheDecimalTUOnRequest) {
  ScopedTempDir dir;
  SmfModel model = MakeMlp(6, 10, 3, 4);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(BaseConfig(4)).Compile(model));
  const std::string out_dir = (dir.path() / "pkg").string();

  // A previous emission into the same directory left a decimal TU behind;
  // the stub-bound package must not ship it.
  std::filesystem::create_directories(out_dir);
  std::ofstream(out_dir + "/update_plan_embedded.cc") << "stale";

  EmitOptions options;
  options.embed_plan_tu = false;
  ASSERT_OK_AND_ASSIGN(
      EmitPaths paths,
      EmitNativePackage(compiled.plan, out_dir, RepoRoot(), options));
  EXPECT_TRUE(paths.embedded_tu.empty());
  EXPECT_FALSE(std::filesystem::exists(out_dir + "/update_plan_embedded.cc"));

  // Everything the packer needs is still there: the plan exactly as the
  // default emission writes it, the driver, the vendored runtime, and a
  // build.sh that will assemble the stub the packer adds.
  EXPECT_TRUE(std::filesystem::exists(paths.plan_file));
  EXPECT_TRUE(std::filesystem::exists(paths.main_tu));
  EXPECT_TRUE(std::filesystem::exists(std::filesystem::path(out_dir) /
                                      "runtime/dispatcher/update_engine.cc"));
  const std::string plan_bytes = ReadText(paths.plan_file);
  EXPECT_EQ(plan_bytes.size(), compiled.plan.size());
  EXPECT_TRUE(std::equal(
      compiled.plan.begin(), compiled.plan.end(), plan_bytes.begin(),
      plan_bytes.end(),
      [](uint8_t a, char b) { return a == static_cast<uint8_t>(b); }));
  const std::string script = ReadText(paths.build_script);
  EXPECT_STR_CONTAINS(script, "update_plan_embedded.S");
  // ... or that builds the disk mode as it stands, with no TU at all
  // (#158): the packer leaves a plan above its embed limit beside the
  // binary, and this script must then build without complaint.
  EXPECT_STR_CONTAINS(script, "update_plan_none.cc");
  EXPECT_STR_CONTAINS(script, "tool/pack_update.py chooses");
}

TEST(NativeEmitter, TheDiskModeBranchOfBuildScriptCompilesAnEmptyPlan) {
  // The else-branch of the emitted script, run for real: with neither
  // plan TU in the directory it must write and compile the two-line TU,
  // leave no trace of it, and produce an object that defines both symbols
  // the driver links against — the part of the disk mode that a text
  // assertion cannot prove. Everything after that branch is the ordinary
  // runtime build, which the end-to-end suites exercise.
  ScopedTempDir dir;
  SmfModel model = MakeMlp(6, 10, 3, 4);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(BaseConfig(4)).Compile(model));
  EmitOptions options;
  options.embed_plan_tu = false;
  ASSERT_OK_AND_ASSIGN(EmitPaths paths,
                       EmitNativePackage(compiled.plan, dir.path().string(),
                                         RepoRoot(), options));
  std::string script = ReadText(paths.build_script);
  // Cut the script after the plan-TU branch: "fi" closes it, and the first
  // compile of the driver follows.
  const size_t cut = script.find("$CXX $FLAGS -c update_main.cc");
  ASSERT_TRUE(cut != std::string::npos);
  script.resize(cut);
  script += "echo \"note:$PLAN_NOTE\"\n";
  const std::string probe = dir.File("branch.sh");
  {
    std::ofstream f(probe, std::ios::binary);
    f << script;
  }
  const std::string log = dir.File("branch.log");
  const int rc =
      std::system(("sh \"" + probe + "\" > \"" + log + "\" 2>&1").c_str());
  EXPECT_EQ(rc, 0);
  EXPECT_STR_CONTAINS(
      ReadText(log),
      "note: (no embedded plan: ship update_plan.seeu beside it)");
  EXPECT_TRUE(std::filesystem::exists(dir.File("update_plan_embedded.o")));
  EXPECT_FALSE(std::filesystem::exists(dir.File("update_plan_none.cc")));
  // The object defines both symbols (nm's spelling is per platform; the
  // names are what matter).
  const std::string syms = dir.File("syms.txt");
  if (std::system(("nm \"" + dir.File("update_plan_embedded.o") + "\" > \"" +
                   syms + "\" 2>/dev/null")
                      .c_str()) == 0) {
    const std::string names = ReadText(syms);
    EXPECT_STR_CONTAINS(names, "kSeemlUpdatePlan");
    EXPECT_STR_CONTAINS(names, "kSeemlUpdatePlanSize");
  }
}

/// The SHA-256 of `path` as the host's own tool prints it; empty when the
/// host has neither tool.
std::string Sha256Of(const std::string& path, const std::string& scratch) {
  const std::string cmd =
      "{ if command -v shasum >/dev/null 2>&1; then shasum -a 256 \"" + path +
      "\"; else sha256sum \"" + path + "\"; fi; } > \"" + scratch +
      "\" 2>/dev/null";
  if (std::system(cmd.c_str()) != 0) return "";
  const std::string line = ReadText(scratch);
  return line.size() >= 64 ? line.substr(0, 64) : "";
}

TEST(NativeEmitter, RelaxedPlanBuildScriptDemandsTheCertificate) {
  // N17: a relaxed plan's build.sh refuses, before its first compile
  // line, unless a granted numerics certificate for exactly these plan
  // bytes sits beside the plan; an exact plan's script never mentions
  // one. F2 #206: the gate is the attestation line, checked whole against
  // the three files' bytes, and a gate that passes compiles the plan's
  // seal into the runner — on that one unit. Every case below runs the
  // real emitted script; CXX is a logger, so nothing is compiled.
  ScopedTempDir dir;
  SmfModel model = MakeMlp(6, 10, 3, 4);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(BaseConfig(4)).Compile(model));
  EmitOptions options;
  options.embed_plan_tu = false;
  options.relaxed_plan = true;
  const std::string pkg = (dir.path() / "relaxed").string();
  ASSERT_OK_AND_ASSIGN(
      EmitPaths relaxed,
      EmitNativePackage(compiled.plan, pkg, RepoRoot(), options));
  const std::string script = ReadText(relaxed.build_script);
  EXPECT_STR_CONTAINS(script, "numerics_certificate.json");
  EXPECT_STR_CONTAINS(script, "numerics_certificate.attest");
  EXPECT_STR_CONTAINS(script, "shasum -a 256 update_plan.seeu");
  EXPECT_STR_CONTAINS(script, "shasum -a 256 numerics_certificate.json");
  EXPECT_STR_CONTAINS(script, "SEEML_ACCELERATE");
  EXPECT_LT(script.find("numerics_certificate.json"), script.find("$CXX "));
  // The two greps a nested or refused document satisfied are gone.
  EXPECT_EQ(script.find("grep -q '\"verdict\""), std::string::npos);
  EXPECT_EQ(script.find("\\\"sha256\\\""), std::string::npos);
  // The seal is read at the header's own offset.
  EXPECT_STR_CONTAINS(
      script,
      "skip=" + std::to_string(offsetof(PlanHeader, plan_hash)) + " count=8");
  EXPECT_STR_CONTAINS(
      script, "$CXX $FLAGS $CERT_FLAGS -c update_main.cc -o update_main.o\n");

  options.relaxed_plan = false;
  ASSERT_OK_AND_ASSIGN(
      EmitPaths exact,
      EmitNativePackage(compiled.plan, (dir.path() / "exact").string(),
                        RepoRoot(), options));
  const std::string plain = ReadText(exact.build_script);
  EXPECT_EQ(plain.find("numerics_certificate"), std::string::npos);
  EXPECT_EQ(plain.find("SEEML_ACCELERATE"), std::string::npos);
  // An exact package's runner is built with no relaxed permit at all.
  EXPECT_EQ(plain.find("SEEML_CERTIFIED_PLAN_HASH"), std::string::npos);
  EXPECT_EQ(plain.find("CERT_FLAGS"), std::string::npos);
  EXPECT_STR_CONTAINS(plain,
                      "$CXX $FLAGS -c update_main.cc -o update_main.o\n");

#ifndef _WIN32
  // The logger: every compiler invocation, one line each.
  const std::string cxx = dir.File("cxx.sh");
  const std::string cxx_log = dir.File("cxx.log");
  std::ofstream(cxx) << "#!/bin/sh\necho \"$*\" >> \"" << cxx_log << "\"\n";
  std::filesystem::permissions(cxx, std::filesystem::perms::owner_all);
  const std::string out = dir.File("build.log");
  auto build = [&] {
    std::filesystem::remove(cxx_log);
    const int status = std::system(("CXX=\"" + cxx + "\" sh \"" + pkg +
                                    "/build.sh\" > \"" + out + "\" 2>&1")
                                       .c_str());
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  };
  auto refused = [&](const char* says) {
    EXPECT_EQ(build(), 1);
    EXPECT_STR_CONTAINS(ReadText(out), says);
    // Refused before the first compile line.
    EXPECT_FALSE(std::filesystem::exists(cxx_log));
  };
  auto write = [&](const char* name, const std::string& text) {
    std::ofstream(pkg + "/" + name, std::ios::binary) << text;
  };
  const std::string plan_sha = Sha256Of(relaxed.plan_file, dir.File("sha"));
  if (plan_sha.empty()) SKIP("no shasum or sha256sum on this host");
  PlanHeader header;
  std::memcpy(&header, compiled.plan.data(), sizeof(header));
  char seal[17];
  std::snprintf(seal, sizeof(seal), "%016llx",
                static_cast<unsigned long long>(header.plan_hash));
  auto attestation = [&](const std::string& plan, const std::string& hash,
                         const std::string& cert) {
    return "seeml-numerics-certificate v1 granted plan-sha256=" + plan +
           " plan-seal=" + hash + " certificate-sha256=" + cert + "\n";
  };

  // No certificate at all.
  refused("no numerics_certificate.json");

  // The document the two greps let through: refused at the top level, a
  // nested "granted", this plan's SHA-256 under a "sha256" key.
  const std::string nested =
      "{\n  \"verdict\": \"refused\",\n  \"plan\": {\"sha256\": \"" + plan_sha +
      "\"},\n  \"evidence\": {\"earlier\": {\"verdict\": \"granted\"}}\n}\n";
  write("numerics_certificate.json", nested);
  refused("no numerics_certificate.attest");

  // A granted certificate and its attestation: the gate passes, and the
  // plan's seal — read by the script with dd and od, by this test from the
  // header struct — is defined on the runner's compile line and no other.
  const std::string granted = "{\n  \"verdict\": \"granted\"\n}\n";
  write("numerics_certificate.json", granted);
  const std::string granted_sha =
      Sha256Of(pkg + "/numerics_certificate.json", dir.File("sha"));
  const std::string attested = attestation(plan_sha, seal, granted_sha);
  write("numerics_certificate.attest", attested);
  ASSERT_EQ(build(), 0);
  const std::string define =
      std::string("-DSEEML_CERTIFIED_PLAN_HASH=0x") + seal + "ull";
  size_t defined = 0, main_lines = 0;
  {
    std::ifstream log(cxx_log);
    for (std::string line; std::getline(log, line);) {
      const bool has = line.find(define) != std::string::npos;
      const bool main_tu =
          line.find("-c update_main.cc -o update_main.o") != std::string::npos;
      defined += has;
      main_lines += main_tu;
      EXPECT_EQ(has, main_tu);
      EXPECT_EQ(line.find("SEEML_CERTIFIED_PLAN_HASH") != std::string::npos,
                has);
    }
  }
  EXPECT_EQ(defined, 1u);
  EXPECT_EQ(main_lines, 1u);

  // The attestation beside ANOTHER certificate file — the refused, nested
  // document, or the granted one with its verdict flipped: its SHA-256 is
  // not the attested one, whatever it says inside.
  write("numerics_certificate.json", nested);
  refused("does not attest");
  write("numerics_certificate.json", "{\n  \"verdict\": \"refused\"\n}\n");
  refused("does not attest");
  write("numerics_certificate.json", granted);
  ASSERT_EQ(build(), 0);

  // An attestation for another plan: by SHA-256, and by seal alone.
  write("numerics_certificate.attest",
        attestation(std::string(64, '0'), seal, granted_sha));
  refused("does not attest");
  write("numerics_certificate.attest",
        attestation(plan_sha, "0000000000000000", granted_sha));
  refused("does not attest");
  // The plan recompiled under the same certificate and attestation.
  {
    std::vector<uint8_t> other = compiled.plan;
    other.back() ^= 1;
    std::ofstream(relaxed.plan_file, std::ios::binary)
        .write(reinterpret_cast<const char*>(other.data()),
               static_cast<std::streamsize>(other.size()));
  }
  write("numerics_certificate.attest", attested);
  refused("does not attest");
  std::ofstream(relaxed.plan_file, std::ios::binary)
      .write(reinterpret_cast<const char*>(compiled.plan.data()),
             static_cast<std::streamsize>(compiled.plan.size()));
  ASSERT_EQ(build(), 0);

  // The line must be the whole file: a second line, a "refused" in the
  // line's place with the granted line nested after it, an empty file.
  write("numerics_certificate.attest", attested + attested);
  refused("does not attest");
  write("numerics_certificate.attest",
        "seeml-numerics-certificate v1 refused\n" + attested);
  refused("does not attest");
  write("numerics_certificate.attest", "");
  refused("does not attest");
  // A plan too short to carry a seal.
  write("numerics_certificate.attest", attested);
  write("update_plan.seeu", "SEEU");
  refused("too short to carry a plan seal");
#endif
}

TEST(NativeEmitter, CreatesMissingOutputDir) {
  ScopedTempDir dir;
  SmfModel model = MakeMlp(6, 10, 3, 2);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(BaseConfig(4)).Compile(model));
  // The emitter creates nested output directories on demand.
  const std::string nested = (dir.path() / "a" / "b").string();
  EXPECT_OK(EmitNativePackage(compiled.plan, nested, RepoRoot()));
}

TEST(NativeEmitter, RejectsOutputDirBlockedByFile) {
  ScopedTempDir dir;
  SmfModel model = MakeMlp(6, 10, 3, 3);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(BaseConfig(4)).Compile(model));
  // A regular file where a directory component must go.
  std::ofstream(dir.File("blocker")) << "not a directory";
  const std::string bogus = (dir.path() / "blocker" / "pkg").string();
  EXPECT_ERROR(EmitNativePackage(compiled.plan, bogus, RepoRoot()));
}

TEST(NativeEmitter, TheStreamedDecimalTUIsCharacterIdenticalAcrossWindows) {
  // The TU is rendered in 16 MiB windows of 256 KiB chunks and written as
  // it goes (E2, #81). The line breaks are keyed off the GLOBAL byte index,
  // so a blob that is not a multiple of anything — chunk, window, or the
  // 24-byte line — must come out exactly as a serial renderer writes it.
  // (The emitter embeds bytes; it does not interpret them.)
  const size_t n = (16u << 20) + (256u << 10) + 12345;
  std::vector<uint8_t> blob(n);
  uint64_t state = 0x9E3779B97F4A7C15ull;
  for (uint8_t& b : blob) {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    b = static_cast<uint8_t>(state >> 56);
  }
  ScopedTempDir dir;
  ASSERT_OK_AND_ASSIGN(EmitPaths paths,
                       EmitNativePackage(blob, dir.path(), RepoRoot()));
  std::ifstream f(paths.embedded_tu, std::ios::binary);
  const std::string got((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
  const size_t body = got.find("= {\n");
  ASSERT_TRUE(body != std::string::npos);
  std::string want;
  want.reserve(n * 4);
  for (size_t i = 0; i < n; ++i) {
    want += std::to_string(static_cast<unsigned>(blob[i]));
    want += ',';
    if ((i + 1) % 24 == 0) want += '\n';
  }
  want +=
      "\n};\nconst size_t kSeemlUpdatePlanSize = sizeof(kSeemlUpdatePlan);\n";
  EXPECT_TRUE(got.compare(body + 4, std::string::npos, want) == 0);
}

TEST(NativeEmitter, TheRunnerStagesItsReportAndExitsFourOnAFailedOutput) {
  // CR4 #145 F66: the generated runner wrote --report in place and dropped
  // write errors (a full disk left truncated JSON and exit 0), and ignored
  // a --loss-log it could not open. The report is staged and renamed, every
  // output's write and close is checked, and a failed output after a
  // commit is exit 4 — the usage text says so. (The e2e job runs the built
  // runner against an unwritable report and expects the 4.)
  ScopedTempDir dir;
  SmfModel model = MakeMlp(6, 10, 3, 4);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(BaseConfig(4)).Compile(model));
  const std::string out_dir = (dir.path() / "pkg").string();
  std::filesystem::create_directories(out_dir);
  ASSERT_OK_AND_ASSIGN(EmitPaths paths,
                       EmitNativePackage(compiled.plan, out_dir, RepoRoot()));
  const std::string main_tu = ReadText(paths.main_tu);
  EXPECT_STR_CONTAINS(
      main_tu, "seeml::update_rt::OpenSidecarStream(report_path, &staged);");
  EXPECT_STR_CONTAINS(main_tu,
                      "seeml::platform::AtomicReplace(staged, report_path)");
  EXPECT_STR_CONTAINS(main_tu, "cannot write --loss-log");
  EXPECT_STR_CONTAINS(main_tu, "failed writing --loss-log");
  EXPECT_STR_CONTAINS(main_tu, "4 committed, but");
  EXPECT_STR_CONTAINS(main_tu, "return 4;");
}

TEST(NativeEmitter, TheRunnerCarriesTheRuntimeScreenAndTheCompilesPeak) {
  // S0 #146: the runner fills the runtime screen from the plan itself and
  // what it measures, so the screen's headers are vendored with it; the
  // compile's --peak-gflops is written into it (0 when unstated), and a
  // run's --peak-gflops overrides it.
  ScopedTempDir dir;
  SmfModel model = MakeMlp(6, 10, 3, 4);
  ASSERT_OK_AND_ASSIGN(CompiledUpdate compiled,
                       UpdateCompiler(BaseConfig(4)).Compile(model));
  for (const double peak : {0.0, 3500.0}) {
    const std::string out_dir =
        (dir.path() / (peak > 0.0 ? "peak" : "nopeak")).string();
    std::filesystem::create_directories(out_dir);
    EmitOptions options;
    options.peak_gflops = peak;
    ASSERT_OK_AND_ASSIGN(
        EmitPaths paths,
        EmitNativePackage(compiled.plan, out_dir, RepoRoot(), options));
    const std::string main_tu = ReadText(paths.main_tu);
    EXPECT_STR_CONTAINS(
        main_tu, peak > 0.0 ? "kSeemlPeakGflops = 3500 /*seeml:peak_gflops*/;"
                            : "kSeemlPeakGflops = 0 /*seeml:peak_gflops*/;");
    EXPECT_STR_CONTAINS(
        main_tu,
        "seeml::update::Screen runtime_screen(seeml::update::kRuntimeScreen);");
    EXPECT_STR_CONTAINS(main_tu, "\"--peak-gflops\"");
    EXPECT_STR_CONTAINS(main_tu, "runtime_screen.Json(2)");
    // S3 #149: the runner takes a compiled split from the plan header,
    // recomputes it with the vendored function and refuses --val-frac.
    EXPECT_STR_CONTAINS(main_tu, "seeml::update::kDataFlagSplit");
    EXPECT_STR_CONTAINS(main_tu, "seeml::update::HeldOutIndices(");
    EXPECT_STR_CONTAINS(main_tu, "--val-frac is not a runner ");
    EXPECT_STR_CONTAINS(main_tu, "dataset->SplitHeldOut(held, split_hash)");
    // S4 #150: the runner's integers are digits alone and its flags are
    // held to the plan by the recipe's rules, from the vendored headers.
    EXPECT_STR_CONTAINS(main_tu,
                        "seeml::update::recipe::ParseU64Strict(s, out)");
    EXPECT_STR_CONTAINS(main_tu, "seeml::update::recipe::RunFlagsViolation(");
    // The rules run on the header read for the usage errors, before the
    // plan loads; a resume is a checkpoint that is there (a bare --resume
    // starts a fresh run), and the floats are as strict as the integers.
    EXPECT_STR_CONTAINS(main_tu, "RunFlagsViolation(hdr, flags)");
    // ... and strict (CR4 #221): a checkpoint that is there and cannot be
    // resumed — a header that does not verify, another plan's — is refused
    // before the rules, exit 1, never a fresh run over the file
    // (test/tool/recipe_test.py runs both through a built runner).
    EXPECT_STR_CONTAINS(main_tu,
                        "if (args.resume && !args.resume_refusal.empty()) {");
    EXPECT_STR_CONTAINS(
        main_tu,
        "if (resumed_from && resumed_from->plan_hash != hdr.plan_hash) {");
    EXPECT_STR_CONTAINS(main_tu, "flags.resume = resumed_from.has_value();");
    // A stop claims a checkpoint only when one was written (CR4 #221).
    EXPECT_STR_CONTAINS(
        main_tu, "if (!checkpoint_path.empty() && report->stop_checkpointed)");
    EXPECT_STR_CONTAINS(main_tu,
                        "seeml::update::recipe::ParseF64Strict(s, out)");
    // S7 #153: the rows are the profiler's, filled by the vendored
    // FillRuntimeScreen that seeml-bench shares.
    EXPECT_STR_CONTAINS(
        main_tu,
        "seeml::update_rt::FillRuntimeScreen(runtime_screen, engine, *report,");
    // CR4 #145, the storage role's rows: only for a run that saved a
    // checkpoint, the bytes and the fsyncs as means over its checkpoints.
    const std::string screen_cc =
        ReadText(out_dir + "/runtime/profiler/runtime_screen.cc");
    EXPECT_STR_CONTAINS(screen_cc, "if (report.checkpoints > 0) {");
    EXPECT_STR_CONTAINS(
        screen_cc, "runtime_screen.Set(\"checkpoints\", report.checkpoints);");
    EXPECT_STR_CONTAINS(screen_cc,
                        "report.checkpoint_bytes / report.checkpoints");
    EXPECT_STR_CONTAINS(screen_cc,
                        "static_cast<double>(report.checkpoint_fsyncs) /");
    for (const char* header :
         {"source/statistics/screen.h", "source/statistics/screens.h",
          "source/statistics/plan_work.h", "source/platform/memory.h",
          "runtime/profiler/step_timings.h",
          "runtime/profiler/runtime_screen.h",
          "runtime/profiler/energy_meter.h",
          "runtime/profiler/kernel_profile.h", "source/language/model_format.h",
          "source/language/smf_preamble.h",
          "runtime/profiler/runtime_screen.cc", "source/contract/split.h",
          "source/language/dataset_format.h", "source/recipe/recipe.h",
          "source/recipe/run_flags.h"}) {
      bool vendored = false;
      for (const std::string& v : paths.vendored_sources)
        vendored |= v == header;
      if (!vendored) ADD_FAILURE(std::string(header) + " is not vendored");
      EXPECT_TRUE(std::filesystem::exists(out_dir + "/" + header));
    }
  }
}

}  // namespace
