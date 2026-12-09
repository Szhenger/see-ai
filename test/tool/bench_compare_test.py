"""Tests for tool/bench_compare.py, the Tier A regression gate (P5, #79).

Standard library only, like the tool. The reports are synthetic but shaped
like seeml-bench's (schema 3 without, schema 4 with the calibration block),
and the two incident replays use the recorded runner timings: Nightly
#20-#24 (bench jobs of 264-315 s against 230-235 s green ones, all on
commit 9768709) and 09-12 -> 09-14 (a uniform -12.6..-22% across all 18
keys on cbdc5b2).

    python3 -m unittest discover -s test/tool -p '*_test.py'
"""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool"))

import bench_compare  # noqa: E402

FIXTURES = {"mlp_64x512x3": 14000.0, "mlp_128x1024x2": 8800.0,
            "dec_v256_d128_s32": 6900.0, "dec_v256_d128_s128": 6400.0,
            "dec_v512_d192_s32": 4100.0, "tok_v64_d64_s16": 52000.0}
THREADS = ("1", "2", "4")  # 6 fixtures x 3 widths = the nightly's 18 keys
CALIB = 61000.0


def wobble(i, amplitude):
    """A deterministic per-key noise term in [-amplitude, +amplitude]."""
    return amplitude * (((i * 37) % 11) / 5.0 - 1.0)


AMD = "AMD EPYC 7763 64-Core Processor"
INTEL = "INTEL(R) XEON(R) PLATINUM 8573C"


def report(runner=1.0, schema=4, noise=0.03, night=0, regress=None,
           per_key=None, calibration=True, kernel="sgemm_ikj_128_f32_v1",
           policy=None, version="test", host=AMD):
    """One night's report on a runner `runner` times the reference speed.
    `regress` {fixture: factor} is a REAL regression (the calibration
    kernel does not see it); `per_key` overrides the runner factor per key
    index (a non-uniform slowdown the calibration sees only on average);
    `host` is the CPU model the host_key names (None: a report from before
    the key)."""
    fixtures, i = {}, 0
    for name, base in FIXTURES.items():
        cells = {}
        for t in THREADS:
            speed = per_key[i] if per_key else runner
            real = (regress or {}).get(name, 1.0)
            rows = (base * int(t) ** 0.8 * speed * real
                    * (1.0 + wobble(i + night, noise)))
            cells[t] = {"rows_per_s": rows}
            i += 1
        fixtures[name] = {"threads": cells}
    out = {"seeml_version": version, "schema": schema, "backend": "cpu",
           "fixtures": fixtures}
    if host is not None:
        out["host_key"] = f"x86_64;{host};cores=2;l1d=32768;l2=524288;simd=4"
    if policy:
        out["kernel_policy"] = {"source": "table", "gemm_tile_k": policy[0],
                                "gemm_tile_n": policy[1]}
    if schema >= 4 and calibration:
        out["calibration"] = {
            "kernel": kernel,
            "calib_rows_per_s": CALIB * runner * (1.0 + wobble(night, 0.02))}
    return out


class Gate:
    """The nightly job's gate step, run night after night in one cache
    directory: bench_compare.py with --epoch-baseline, --state, --promote.
    The state is kept after every night, failed ones included — the
    workflow saves the cache with if: always(). seed_epoch stands in for
    the commit that pins an epoch (the nightly itself never seeds one)."""

    def __init__(self, tmp, state=True, epoch=True, seed_epoch=True):
        self.dir = tmp
        self.baseline = os.path.join(tmp, "baseline", "bench.json")
        self.epoch = os.path.join(tmp, "epoch.json") if epoch else None
        self.state = os.path.join(tmp, "baseline", "gate_state.json")
        self.use_state = state
        self.seed_epoch = seed_epoch
        self.log = ""

    def night(self, rep, extra=()):
        cur = os.path.join(self.dir, "current.json")
        with open(cur, "w") as f:
            json.dump(rep, f)
        argv = ["bench_compare.py", self.baseline, cur, "--promote"]
        if self.epoch:
            argv += ["--epoch-baseline", self.epoch]
            if self.seed_epoch:
                argv += ["--seed-epoch"]
        if self.use_state:
            argv += ["--state", self.state]
        argv += list(extra)
        buf, old = io.StringIO(), sys.argv
        sys.argv = argv
        try:
            with redirect_stdout(buf):
                status = bench_compare.main()
        finally:
            sys.argv = old
        self.log = buf.getvalue()
        return status

    def baseline_report(self):
        with open(self.baseline) as f:
            return json.load(f)


class GateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = self._tmp.name

    # --- The incident replays (the issue's acceptance test) ----------------

    # Job wall time on identical work, #15 (the fast seed) then #20-#24.
    NIGHTLY_20_24 = [232.0, 264.0, 315.0, 290.0, 271.0, 233.0]

    def runner_speeds(self):
        return [self.NIGHTLY_20_24[0] / s for s in self.NIGHTLY_20_24]

    def test_a_baseline_from_another_release_does_not_compare_silently(self):
        gate = Gate(self.tmp)
        self.assertEqual(gate.night(report(1.0, version="1.3.0")), 0)  # seeds
        # The rolling baseline fails closed; the refusal names both releases.
        self.assertEqual(gate.night(report(1.0, night=1, version="1.4.0")), 1)
        self.assertIn("seeml 1.3.0", gate.log)
        self.assertIn("seeml 1.4.0", gate.log)
        self.assertEqual(gate.baseline_report()["seeml_version"], "1.3.0")
        # Asked for, the comparison runs — announced against both baselines
        # (the pinned epoch spans releases by design) — and promotes.
        self.assertEqual(gate.night(report(1.0, night=1, version="1.4.0"),
                                    extra=["--across-releases"]), 0, gate.log)
        self.assertEqual(gate.log.count("NOTE the"), 2, gate.log)
        self.assertEqual(gate.baseline_report()["seeml_version"], "1.4.0")
        # From then on only the epoch baseline is from another release.
        self.assertEqual(gate.night(report(1.0, night=2, version="1.4.0")), 0)
        self.assertIn("NOTE the epoch baseline", gate.log)

    def test_replay_nightly_20_to_24_is_five_green_gates(self):
        gate = Gate(self.tmp)
        speeds = self.runner_speeds()
        self.assertEqual(gate.night(report(speeds[0])), 0)  # #15 seeds
        for n, speed in enumerate(speeds[1:], start=1):
            self.assertEqual(gate.night(report(speed, night=n)), 0, gate.log)
            self.assertNotIn("WARN", gate.log)
            self.assertIn("no Tier A regression", gate.log)

    def test_the_same_replay_without_calibration_is_the_incident(self):
        # Teeth: schema-3 reports (no calibration) reproduce the four red
        # nights, so the green replay above is the normalization's doing.
        gate = Gate(self.tmp, state=False)
        speeds = self.runner_speeds()
        statuses = [gate.night(report(s, schema=3, night=n))
                    for n, s in enumerate(speeds)]
        self.assertEqual(statuses, [0, 1, 1, 1, 1, 0])

    def test_replay_0912_to_0914_uniform_slowdown_is_green(self):
        # 09-13 and 09-14: every one of the 18 keys between -12.6% and -22%
        # on the commit that was green on 09-12, losses bit-identical.
        gate = Gate(self.tmp)
        self.assertEqual(gate.night(report(1.0, noise=0.0)), 0)
        for night, (lo, hi) in enumerate([(0.126, 0.22), (0.13, 0.215)], 1):
            per_key = [1.0 - (lo + (hi - lo) * (((i * 7) % 18) / 17.0))
                       for i in range(18)]
            mean = sum(per_key) / len(per_key)
            rep = report(mean, noise=0.0, night=night, per_key=per_key)
            self.assertEqual(gate.night(rep), 0, gate.log)
            self.assertNotIn("WARN", gate.log)

    # --- No missed true regression -----------------------------------------

    def test_injected_regression_warns_once_then_fails(self):
        gate = Gate(self.tmp)
        self.assertEqual(gate.night(report(1.0)), 0)
        seeded = gate.baseline_report()
        bad = {"dec_v512_d192_s32": 0.75}
        # Night 1, on a slow runner: a first red is a warning, exit 0, and
        # the warned run must NOT become the baseline.
        self.assertEqual(gate.night(report(0.8, night=1, regress=bad)), 0)
        self.assertIn("WARN dec_v512_d192_s32@1t/cpu", gate.log)
        self.assertNotIn("WARN mlp_64x512x3", gate.log)
        self.assertNotIn("promoted", gate.log)
        self.assertEqual(gate.baseline_report(), seeded)
        # Night 2, another runner, same regression: the gate fails.
        self.assertEqual(gate.night(report(0.95, night=2, regress=bad)), 1)
        self.assertIn("second consecutive red", gate.log)
        # ... and keeps failing until fixed (state and baseline unmoved).
        self.assertEqual(gate.night(report(1.1, night=3, regress=bad)), 1)
        self.assertEqual(gate.night(report(0.9, night=4)), 0)
        self.assertIn("promoted", gate.log)

    def test_uniform_real_regression_is_not_normalized_away(self):
        # Every fixture 20% slower while the calibration kernel is not:
        # exactly what a median-of-keys normalization would have hidden.
        gate = Gate(self.tmp)
        self.assertEqual(gate.night(report(1.0)), 0)
        bad = {name: 0.8 for name in FIXTURES}
        self.assertEqual(gate.night(report(1.0, night=1, regress=bad)), 0)
        self.assertEqual(gate.log.count("WARN "), 2 * 18)  # both references
        self.assertEqual(gate.night(report(0.85, night=2, regress=bad)), 1)

    def test_a_red_that_recovers_is_forgotten(self):
        gate = Gate(self.tmp)
        self.assertEqual(gate.night(report(1.0)), 0)
        bad = {"tok_v64_d64_s16": 0.7}
        for night, regress in enumerate([bad, None, bad, None], start=1):
            self.assertEqual(
                gate.night(report(1.0, night=night, regress=regress)), 0,
                gate.log)

    def test_the_epoch_is_seeded_once_and_only_by_a_green_gate(self):
        gate = Gate(self.tmp)
        self.assertEqual(gate.night(report(1.0)), 0)
        self.assertIn("seeded the epoch", gate.log)
        with open(gate.epoch) as f:
            seeded = f.read()
        self.assertEqual(gate.night(report(1.05, night=1)), 0)
        self.assertNotIn("seeded the epoch", gate.log)
        with open(gate.epoch) as f:
            self.assertEqual(f.read(), seeded)

    def test_without_state_every_red_fails_at_once(self):
        gate = Gate(self.tmp, state=False)
        self.assertEqual(gate.night(report(1.0)), 0)
        self.assertEqual(
            gate.night(report(1.0, regress={"mlp_64x512x3": 0.7})), 1)
        self.assertIn("FAIL mlp_64x512x3@1t/cpu", gate.log)

    def test_compounding_drift_trips_the_epoch(self):
        gate = Gate(self.tmp)
        self.assertEqual(gate.night(report(1.0, noise=0.0)), 0)
        drift, statuses = 1.0, []
        for night in range(1, 6):
            drift *= 0.94  # under the 10% rolling gate every night
            rep = report(1.0, noise=0.0, night=night,
                         regress={n: drift for n in FIXTURES})
            statuses.append(gate.night(rep))
        self.assertEqual(statuses, [0, 0, 0, 1, 1])  # -17% warns, -22% fails
        self.assertIn("vs epoch", gate.log)

    # --- The runner's CPU model (P8, #165) ----------------------------------

    # The nightly from 2026-10-08 to 10-22: the Intel Xeon runners read the
    # decoder fixtures at ~0.65x of the AMD EPYC 7763's rows/s and the MLP
    # fixtures at ~0.85x while the calibration kernel read 1.0-1.15x, so
    # the normalized deltas were the microarchitecture. The 7763 nights
    # were within +-2% of each other at a fixed commit.
    INTEL_SHAPE = {"dec_v256_d128_s32": 0.64, "dec_v256_d128_s128": 0.63,
                   "dec_v512_d192_s32": 0.73, "mlp_64x512x3": 0.85,
                   "mlp_128x1024x2": 0.83, "tok_v64_d64_s16": 0.9}

    def test_replay_1008_to_1022_one_baseline_reads_the_runner_as_a_regression(self):
        # Teeth: against one shared baseline the Intel night is red on the
        # decoder rows although the commit is the same (the recorded gate).
        gate = Gate(self.tmp, epoch=False)
        self.assertEqual(gate.night(report(1.0, night=0, host=AMD)), 0)
        intel = report(1.1, night=1, regress=self.INTEL_SHAPE, host=AMD)
        self.assertEqual(gate.night(intel), 0)
        self.assertIn("WARN dec_v256_d128_s128@1t/cpu", gate.log)

    def test_a_baseline_from_another_cpu_model_is_refused(self):
        gate = Gate(self.tmp)
        self.assertEqual(gate.night(report(1.0, host=AMD)), 0)  # seeds
        intel = report(1.1, night=1, regress=self.INTEL_SHAPE, host=INTEL)
        self.assertEqual(gate.night(intel), 1)
        self.assertIn(AMD, gate.log)
        self.assertIn(INTEL, gate.log)
        self.assertIn("P8 #165", gate.log)
        self.assertNotIn("WARN", gate.log)  # refused, not measured
        self.assertEqual(gate.baseline_report()["host_key"].split(";")[1], AMD)
        # Asked for, the comparison runs, announced, and reads as before.
        self.assertEqual(gate.night(intel, extra=["--across-hosts"]), 0)
        self.assertIn("comparing across hosts as asked", gate.log)
        self.assertIn("WARN dec_v256_d128_s128@1t/cpu", gate.log)

    def test_keyed_by_cpu_model_every_night_is_green(self):
        # The workflow's fix: one cache directory per model, so each runner
        # meets its own baseline and the calibration transfers within it.
        gates = {}
        for name, host in (("amd", AMD), ("intel", INTEL)):
            os.makedirs(os.path.join(self.tmp, name))
            gates[host] = Gate(os.path.join(self.tmp, name))
        nights = [(AMD, 1.0), (INTEL, 1.1), (INTEL, 1.0), (AMD, 0.95),
                  (INTEL, 1.15), (AMD, 1.2), (AMD, 1.0)]
        for n, (host, speed) in enumerate(nights):
            regress = self.INTEL_SHAPE if host == INTEL else None
            rep = report(speed, night=n, regress=regress, host=host)
            self.assertEqual(gates[host].night(rep), 0, gates[host].log)
            self.assertNotIn("WARN", gates[host].log)

    def test_a_report_without_a_host_key_compares_with_a_note(self):
        gate = Gate(self.tmp, epoch=False)
        self.assertEqual(gate.night(report(1.0, host=None)), 0)
        self.assertEqual(gate.night(report(1.0, night=1, host=AMD)), 0)
        self.assertIn("predates host_key", gate.log)

    def test_the_host_slug(self):
        self.assertEqual(bench_compare.host_slug(AMD),
                         "amd-epyc-7763-64-core-processor")
        self.assertEqual(bench_compare.host_slug(INTEL),
                         "intel-r-xeon-r-platinum-8573c")
        self.assertEqual(bench_compare.host_slug(None), "unknown-host")
        self.assertEqual(bench_compare.host_model(
            {"host_key": "arm64;Apple M5;cores=10;l1d=65536"}),
            "Apple M5, 10 cores")
        path = os.path.join(self.tmp, "r.json")
        with open(path, "w") as f:
            json.dump(report(1.0, host=INTEL), f)
        buf, old = io.StringIO(), sys.argv
        sys.argv = ["bench_compare.py", "--host-slug", path]
        try:
            with redirect_stdout(buf):
                self.assertEqual(bench_compare.main(), 0)
        finally:
            sys.argv = old
        self.assertEqual(buf.getvalue().strip(),
                         "intel-r-xeon-r-platinum-8573c-2-cores")

    def test_a_cleared_red_names_both_commits(self):
        gate = Gate(self.tmp, epoch=False)
        self.assertEqual(gate.night(report(1.0), extra=["--sha", "aaa1111"]), 0)
        bad = {"dec_v512_d192_s32": 0.75}
        self.assertEqual(gate.night(report(1.0, night=1, regress=bad),
                                    extra=["--sha", "bbb2222"]), 0)
        self.assertIn("WARN", gate.log)
        with open(gate.state) as f:
            state = json.load(f)
        self.assertEqual(state["sha"], "bbb2222")
        self.assertEqual(state["host"], AMD + ", 2 cores")
        # Green at the same commit: variance, on record with both commits.
        self.assertEqual(gate.night(report(1.0, night=2),
                                    extra=["--sha", "bbb2222"]), 0)
        self.assertIn("CLEARED dec_v512_d192_s32@1t/cpu vs baseline (red at "
                      "bbb2222 on the previous run, green at bbb2222)", gate.log)
        self.assertIn("promoted", gate.log)

    def test_a_schema1_state_still_reads(self):
        gate = Gate(self.tmp, epoch=False)
        self.assertEqual(gate.night(report(1.0)), 0)
        with open(gate.state, "w") as f:
            json.dump({"schema": 1, "red": {"baseline": ["mlp_64x512x3@1t/cpu"]}}, f)
        self.assertEqual(gate.night(report(1.0, night=1)), 0)
        self.assertIn("CLEARED mlp_64x512x3@1t/cpu vs baseline (red at an "
                      "unrecorded commit", gate.log)

    # --- The 2026-10-23 review of the P8 change ------------------------------

    def test_a_cleared_red_after_a_fail_names_the_fail_night(self):
        # WARN at aaa, FAIL at bbb, green at bbb: the state of the FAIL
        # night is the previous run, so the line reads as variance at bbb,
        # never as a fix landing at bbb.
        gate = Gate(self.tmp, epoch=False)
        self.assertEqual(gate.night(report(1.0), extra=["--sha", "s0"]), 0)
        bad = {"dec_v512_d192_s32": 0.75}
        self.assertEqual(gate.night(report(1.0, night=1, regress=bad),
                                    extra=["--sha", "aaa1111"]), 0)
        self.assertEqual(gate.night(report(1.0, night=2, regress=bad),
                                    extra=["--sha", "bbb2222"]), 1)
        self.assertEqual(gate.night(report(1.0, night=3),
                                    extra=["--sha", "bbb2222"]), 0)
        self.assertIn("CLEARED dec_v512_d192_s32@1t/cpu vs baseline (red at "
                      "bbb2222 on the previous run, green at bbb2222)", gate.log)

    def test_an_unmeasured_red_is_not_cleared_and_stays_red(self):
        gate = Gate(self.tmp, epoch=False)
        self.assertEqual(gate.night(report(1.0)), 0)
        bad = {"dec_v512_d192_s32": 0.75}
        self.assertEqual(gate.night(report(1.0, night=1, regress=bad)), 0)
        self.assertIn("WARN dec_v512_d192_s32@1t/cpu", gate.log)
        missing = report(1.0, night=2)
        del missing["fixtures"]["dec_v512_d192_s32"]
        # Unmeasured is itself a failure now; said to be on purpose, the
        # red it leaves behind is still neither cleared nor promoted over.
        self.assertEqual(gate.night(missing), 1)
        self.assertEqual(gate.night(missing, extra=["--allow-removed"]), 0)
        self.assertNotIn("CLEARED dec_v512_d192_s32", gate.log)
        self.assertIn("not measured now; it stays red", gate.log)
        # Measured again and still slow: the second red fails.
        self.assertEqual(gate.night(report(1.0, night=3, regress=bad)), 1)
        self.assertIn("FAIL dec_v512_d192_s32@1t/cpu", gate.log)

    def test_the_nightly_never_seeds_an_epoch(self):
        gate = Gate(self.tmp, seed_epoch=False)
        self.assertEqual(gate.night(report(1.0)), 0)
        self.assertIn("no epoch comparison", gate.log)
        self.assertNotIn("seeded the epoch", gate.log)
        self.assertFalse(os.path.exists(gate.epoch))
        self.assertEqual(gate.night(report(1.0, night=1)), 0)
        self.assertFalse(os.path.exists(gate.epoch))

    def test_the_host_is_the_measuring_cpu_not_the_policy_key(self):
        # --target-host names another machine's key in host_key; host_arch
        # is the CPU that ran, and it decides.
        rep = report(1.0, host=AMD)
        rep["host_arch"] = {"isa": "arm64", "cpu_model": "Apple M5",
                            "physical_cores": 10, "l1d_bytes": 131072,
                            "l2_bytes": 16777216}
        self.assertEqual(bench_compare.host_model(rep), "Apple M5, 10 cores")
        gate = Gate(self.tmp, epoch=False)
        self.assertEqual(gate.night(report(1.0, host=AMD)), 0)
        self.assertEqual(gate.night(rep), 1)
        self.assertIn("'Apple M5, 10 cores'", gate.log)

    def test_hosts_without_a_model_name_differ_by_cores_and_caches(self):
        def arm(cores, l2):
            return {"host_arch": {"isa": "arm64", "cpu_model": "unknown",
                                  "physical_cores": cores, "l1d_bytes": 65536,
                                  "l2_bytes": l2}}
        a, b = (bench_compare.host_model(arm(4, 1 << 20)),
                bench_compare.host_model(arm(64, 1 << 20)))
        self.assertIn("model unknown", a)
        self.assertNotEqual(bench_compare.host_slug(a),
                            bench_compare.host_slug(b))

    def test_two_spellings_of_one_model_are_one_host(self):
        gate = Gate(self.tmp, epoch=False)
        self.assertEqual(gate.night(report(1.0, host=INTEL)), 0)
        spelled = report(1.0, night=1, host="Intel(R) Xeon(R) Platinum 8573C")
        self.assertEqual(gate.night(spelled), 0, gate.log)
        self.assertNotIn("ERROR", gate.log)

    def test_the_cache_key_segments_never_prefix_each_other(self):
        def key(model, **kw):
            rep = report(1.0, **kw)
            rep["host_arch"] = {"isa": "arm64", "cpu_model": model,
                                "physical_cores": 8}
            return bench_compare.cache_key(rep)
        m1, pro = key("Apple M1"), key("Apple M1 Pro")
        self.assertEqual(m1, "apple-m1-8-cores--test--default-tiles--"
                             "sgemm-ikj-128-f32-v1")
        self.assertFalse(pro.startswith(m1.split("--")[0] + "--"))
        # A release, a policy or a calibration kernel is a new segment.
        self.assertNotEqual(key("Apple M1", version="1.3.0"), m1)
        self.assertNotEqual(key("Apple M1", policy=(128, 256)), m1)
        self.assertNotEqual(key("Apple M1", kernel="sgemm_v2"), m1)
        for k in (m1, pro):
            self.assertNotIn("---", k)

    def pinned_epoch_gate(self, **epoch_kw):
        gate = Gate(self.tmp, seed_epoch=False)
        with open(gate.epoch, "w") as f:
            json.dump(report(1.0, **epoch_kw), f)
        return gate

    def test_an_epoch_from_another_calibration_kernel_is_set_aside(self):
        # The rolling cache re-seeds on a kernel change; the committed
        # epoch must not turn that into a red night on every pinned host.
        gate = self.pinned_epoch_gate(kernel="sgemm_v0")
        self.assertEqual(gate.night(report(1.0)), 0, gate.log)
        self.assertIn("calibration kernel 'sgemm_v0'", gate.log)
        self.assertIn("no epoch comparison", gate.log)
        self.assertNotIn("vs epoch", gate.log)
        with open(gate.epoch) as f:  # never rewritten by the nightly
            self.assertEqual(json.load(f)["calibration"]["kernel"], "sgemm_v0")

    def test_an_epoch_from_another_kernel_policy_is_set_aside(self):
        gate = self.pinned_epoch_gate(policy=(128, 256))
        os.environ["GITHUB_ACTIONS"] = "true"
        self.addCleanup(os.environ.pop, "GITHUB_ACTIONS", None)
        self.assertEqual(gate.night(report(1.0)), 0, gate.log)
        self.assertIn("GEMM tiles (128, 256)", gate.log)
        self.assertIn("::notice title=bench gate, epoch set aside::", gate.log)

    def test_an_epoch_from_another_host_still_fails_closed(self):
        gate = self.pinned_epoch_gate(host=INTEL)
        self.assertEqual(gate.night(report(1.0, host=AMD)), 1)
        self.assertIn("P8 #165", gate.log)

    def test_a_matching_epoch_still_compares(self):
        gate = self.pinned_epoch_gate()
        self.assertEqual(gate.night(report(1.0)), 0, gate.log)
        self.assertIn("vs epoch", gate.log)
        self.assertNotIn("set aside", gate.log)

    def test_an_option_between_the_two_paths_parses(self):
        # "BASELINE --option CURRENT" is how a hand run reads; Python 3.9
        # refused it while both positionals were optional.
        gate = Gate(self.tmp, epoch=False)
        self.assertEqual(gate.night(report(1.0)), 0)
        cur = os.path.join(self.tmp, "cur.json")
        with open(cur, "w") as f:
            json.dump(report(1.0, night=1), f)
        buf, old = io.StringIO(), sys.argv
        sys.argv = ["bench_compare.py", gate.baseline, "--state", gate.state,
                    cur]
        try:
            with redirect_stdout(buf):
                self.assertEqual(bench_compare.main(), 0)
        finally:
            sys.argv = old
        self.assertIn("no Tier A regression", buf.getvalue())

    # --- Fail closed ---------------------------------------------------------

    def test_schema3_baseline_compares_unnormalized_with_a_note(self):
        gate = Gate(self.tmp, epoch=False)
        self.assertEqual(gate.night(report(1.0, schema=3)), 0)
        self.assertEqual(gate.night(report(1.0, night=1)), 0)
        self.assertIn("predates schema 4", gate.log)
        self.assertIn("un-normalized", gate.log)

    def test_schema4_without_calibration_is_an_error(self):
        gate = Gate(self.tmp, epoch=False)
        self.assertEqual(gate.night(report(1.0)), 0)
        self.assertEqual(gate.night(report(1.0, calibration=False)), 1)
        self.assertIn("without a usable calibration block", gate.log)
        rep = report(1.0)
        rep["calibration"]["calib_rows_per_s"] = 0.0
        self.assertEqual(gate.night(rep), 1)
        self.assertIn("non-positive", gate.log)

    def test_different_calibration_kernels_are_an_error(self):
        gate = Gate(self.tmp, epoch=False)
        self.assertEqual(gate.night(report(1.0)), 0)
        self.assertEqual(gate.night(report(1.0, kernel="sgemm_v2")), 1)
        self.assertIn("not comparable", gate.log)

    def test_a_different_host_class_is_an_error(self):
        gate = Gate(self.tmp, epoch=False)
        self.assertEqual(gate.night(report(1.0)), 0)
        self.assertEqual(gate.night(report(0.25)), 1)
        self.assertIn("not the same host class", gate.log)

    def test_zero_key_overlap_is_an_error(self):
        gate = Gate(self.tmp, epoch=False)
        self.assertEqual(gate.night(report(1.0)), 0)
        rep = report(1.0)
        rep["fixtures"] = {"renamed_" + k: v
                           for k, v in rep["fixtures"].items()}
        self.assertEqual(gate.night(rep), 1)
        self.assertIn("would be blind", gate.log)

    def test_a_fixture_the_bench_did_not_run_fails_and_is_not_promoted(self):
        # Review 2026-11-25: a key in the baseline and not in tonight's
        # report was a SKIP, the gate was green, and --promote replaced the
        # baseline with the smaller report — the fixture gone for good.
        gate = Gate(self.tmp, epoch=False)
        self.assertEqual(gate.night(report(1.0)), 0)
        before = gate.baseline_report()
        rep = report(1.0, night=1)
        dropped = sorted(rep["fixtures"])[0]
        del rep["fixtures"][dropped]
        self.assertEqual(gate.night(rep), 1)
        self.assertIn("the bench did not measure it", gate.log)
        self.assertIn(dropped, gate.log)
        self.assertEqual(gate.baseline_report(), before)
        # Said on purpose, it is a note, and the smaller report promotes.
        self.assertEqual(gate.night(rep, extra=["--allow-removed"]), 0)
        self.assertNotIn(dropped, gate.baseline_report()["fixtures"])

    def test_a_rate_that_is_not_a_number_is_red(self):
        # NaN fails every comparison, so `delta < -max` printed OK for it.
        for bad in (float("nan"), 0.0, -5.0, float("inf")):
            tmp = tempfile.mkdtemp(dir=self.tmp)
            gate = Gate(tmp, epoch=False, state=False)
            self.assertEqual(gate.night(report(1.0)), 0)
            rep = report(1.0, night=1)
            name = sorted(rep["fixtures"])[0]
            cells = rep["fixtures"][name]["threads"]
            first = sorted(cells)[0]
            cells[first] = {"rows_per_s": bad}
            self.assertEqual(gate.night(rep), 1, (bad, gate.log))
            self.assertIn("is not a rate", gate.log)

    def with_rate(self, rep, bad):
        """`rep` with its first key's rate replaced; the key's name."""
        name = sorted(rep["fixtures"])[0]
        cells = rep["fixtures"][name]["threads"]
        first = sorted(cells)[0]
        cells[first] = {"rows_per_s": bad}
        return f"{name}@{first}t/cpu"

    def test_a_report_with_a_non_rate_never_seeds_a_baseline(self):
        for bad in (0.0, float("nan")):
            gate = Gate(tempfile.mkdtemp(dir=self.tmp))
            rep = report(1.0)
            key = self.with_rate(rep, bad)
            self.assertEqual(gate.night(rep), 1, (bad, gate.log))
            self.assertIn(f"{key}: {bad!r} rows/s is not a rate", gate.log)
            self.assertFalse(os.path.exists(gate.baseline))
            self.assertFalse(os.path.exists(gate.epoch))

    def test_a_cell_without_a_rate_is_refused_by_name(self):
        # No rows_per_s at all is no rate either: the same refusal, naming
        # the file and the key, where a lookup's traceback named neither.
        for cell in ({}, {"rows_per_s": None}, None):
            gate = Gate(tempfile.mkdtemp(dir=self.tmp))
            rep = report(1.0)
            key = self.with_rate(rep, 1.0)
            name = sorted(rep["fixtures"])[0]
            cells = rep["fixtures"][name]["threads"]
            cells[sorted(cells)[0]] = cell
            self.assertEqual(gate.night(rep), 1, (cell, gate.log))
            self.assertIn(f"{key}: None rows/s is not a rate", gate.log)
            self.assertFalse(os.path.exists(gate.baseline))

    def test_a_new_key_with_a_non_rate_is_not_promoted(self):
        # A key only tonight's report holds is skipped by the comparison,
        # and the report is then the next baseline: its rate is held too.
        gate = Gate(self.tmp, epoch=False)
        seed = report(1.0)
        added = sorted(seed["fixtures"])[0]
        del seed["fixtures"][added]
        self.assertEqual(gate.night(seed), 0)
        before = gate.baseline_report()
        rep = report(1.0, night=1)
        key = self.with_rate(rep, 0.0)
        self.assertTrue(key.startswith(added))
        self.assertEqual(gate.night(rep), 1, gate.log)
        self.assertIn(f"{key}: 0.0 rows/s is not a rate", gate.log)
        self.assertEqual(gate.baseline_report(), before)

    def test_a_non_rate_in_a_baseline_is_an_error_naming_the_key(self):
        for which in ("baseline", "epoch"):
            for bad in (0.0, float("nan")):
                gate = Gate(tempfile.mkdtemp(dir=self.tmp))
                self.assertEqual(gate.night(report(1.0)), 0)
                path = getattr(gate, which)
                with open(path) as f:
                    poisoned = json.load(f)
                key = self.with_rate(poisoned, bad)
                with open(path, "w") as f:
                    json.dump(poisoned, f)
                self.assertEqual(gate.night(report(1.0, night=1)), 1,
                                 (which, bad, gate.log))
                self.assertIn(f"{path}: {key}: {bad!r} rows/s is not a rate",
                              gate.log)
                if which == "baseline":  # the epoch is read second
                    self.assertNotIn("OK   ", gate.log)

    def test_a_threshold_that_is_not_a_fraction_is_a_usage_error(self):
        gate = Gate(self.tmp)
        self.assertEqual(gate.night(report(1.0)), 0)
        slow = report(1.0, night=1, regress={"mlp_64x512x3": 0.1})
        for flag in ("--max-regression", "--max-epoch-regression"):
            for bad in ("nan", "inf", "-0.1", "1", "1.5"):
                with self.subTest(flag=flag, value=bad):
                    with self.assertRaises(SystemExit) as usage, \
                            redirect_stderr(io.StringIO()) as said:
                        gate.night(slow, extra=[f"{flag}={bad}"])
                    self.assertEqual(usage.exception.code, 2)
                    self.assertIn(flag, said.getvalue())

    def test_different_kernel_policies_are_an_error(self):
        gate = Gate(self.tmp, epoch=False)
        self.assertEqual(gate.night(report(1.0)), 0)
        self.assertEqual(gate.night(report(1.0, policy=(128, 256))), 1)
        self.assertIn("compares like with like", gate.log)

    def test_an_unreadable_state_is_an_error(self):
        gate = Gate(self.tmp, epoch=False)
        self.assertEqual(gate.night(report(1.0)), 0)
        with open(gate.state, "w") as f:
            f.write("{\"schema\": 9}")
        self.assertEqual(gate.night(report(1.0)), 1)
        self.assertIn("cannot read the gate state", gate.log)

    def test_github_warning_annotation(self):
        gate = Gate(self.tmp, epoch=False)
        self.assertEqual(gate.night(report(1.0)), 0)
        os.environ["GITHUB_ACTIONS"] = "true"
        self.addCleanup(os.environ.pop, "GITHUB_ACTIONS", None)
        self.assertEqual(
            gate.night(report(1.0, regress={"mlp_64x512x3": 0.7})), 0)
        self.assertIn("::warning title=bench gate, first red::", gate.log)


if __name__ == "__main__":
    unittest.main()
