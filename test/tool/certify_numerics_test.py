"""Tests for tool/certify_numerics.py, the relaxed-reduction certifier
(P3, #77).

  stdlib   what a certificate binds to and how verification fails closed,
           and how many threads the relaxed arm's products take;
  numpy    the relaxed model itself: the lane reduction is the schedule it
           claims to be, and the any-order bound really bounds it — on
           benign operands and on catastrophic cancellation alike;
  C++      certificates over compiled plans: granted, refused, voided by a
           recompile, enforced by tool/pack_update.py, and checked against
           a measured run (a frontier_exec.py diff report).

    python3 -m unittest discover -s test/tool -p '*_test.py'
"""

import contextlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import certify_numerics as cn  # noqa: E402
import frontier_exec as fx  # noqa: E402
import frontier_exec_test as fixtures  # noqa: E402
import pack_update  # noqa: E402

np = fixtures.np
N = fx.NULL_REF


def run(module, argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        status = module.main(argv)
    return status, buf.getvalue()


def measured(observed_rel=1e-7):
    """One site's lockstep evidence."""
    return {"instances": 3, "observed_rel": observed_rel, "bound_rel": 1e-6,
            "by_opcode": {}}


def certificate(plan_path, **over):
    """A certificate over stated evidence, concluded as `certify` concludes
    one: its verdict is its evidence's, never typed here. Fields of
    `evidence` are merged into the default; an enforced site given no
    evidence gets a measurement inside every tolerance."""
    cert = {"schema": 1, "kind": cn.CERT_KIND, "seeml_tool": "test",
            "plan": {"file": "p", "sha256": cn.sha256_file(plan_path),
                     "plan_hash": "0", "version": 11},
            "corpus": {"file": "c", "sha256": "0" * 64},
            "contract": {"family": cn.FAMILY, "model_lanes": 8,
                         "unit_roundoff": cn.UNIT_ROUNDOFF,
                         "sites": ["attn.fwd"]},
            "evidence": {"steps": 20,
                         "free_run": {"loss_max_rel_dev": 1e-6,
                                      "val_rel_dev": 1e-6,
                                      "gate_improved_reference": True,
                                      "gate_improved_relaxed": True}},
            "tolerances": {"site_rel": 1e-5, "loss_rel": 1e-4}}
    evidence = dict(cert["evidence"], **over.pop("evidence", {}))
    cert.update(over, evidence=evidence)
    evidence.setdefault("sites", {name: measured()
                                  for name in cert["contract"]["sites"]})
    return cn.conclude(cert, plan_path)


def granted(plan_path, **over):
    cert = certificate(plan_path, **over)
    assert cert["verdict"] == "granted", cert["reasons"]
    return cert


def edited(cert, **over):
    """`cert` rewritten by hand after the certifier wrote it, its digest
    recomputed: what the unkeyed digest cannot tell from the original."""
    out = dict(cert, **over)
    out["digest"] = cn.self_digest(out)
    return out


class CertificateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.plan = os.path.join(self._tmp.name, "update_plan.seeu")
        with open(self.plan, "wb") as f:
            f.write(fixtures.assemble(64))

    def test_a_granted_certificate_verifies(self):
        self.assertEqual(cn.check_certificate(granted(self.plan), self.plan),
                         [])

    def test_verification_fails_closed(self):
        cert = granted(self.plan)
        edited = dict(cert, tolerances={"site_rel": 1.0, "loss_rel": 1.0})
        self.assertIn("edited", cn.check_certificate(edited, self.plan)[0])
        refusal = certificate(self.plan, evidence={
            "sites": {"attn.fwd": measured(1e-3)}})
        self.assertEqual(refusal["verdict"], "refused")
        self.assertIn("refusal: attn.fwd: observed relative error 1.000e-03 "
                      "exceeds 1.0e-05",
                      cn.check_certificate(refusal, self.plan)[0])
        with open(self.plan, "ab") as f:
            f.write(b"\0")  # "recompiled"
        self.assertIn("different plan",
                      cn.check_certificate(cert, self.plan)[0])
        for junk in ({}, [], {"kind": cn.CERT_KIND, "schema": 99}):
            self.assertIn("not a schema-1",
                          cn.check_certificate(junk, self.plan)[0])
        hollow = {"schema": 1, "kind": cn.CERT_KIND}
        hollow["digest"] = cn.self_digest(hollow)
        self.assertIn("malformed", cn.check_certificate(hollow, self.plan)[0])

    def test_a_granted_verdict_is_held_to_its_evidence(self):
        # The verdict is re-derived from the recorded measurements by the
        # rule `certify` grants under: the digest is unkeyed, so a refusal
        # with "granted" written over it, or a document with no
        # measurements at all, is otherwise a certificate.
        refusal = certificate(self.plan, evidence={
            "sites": {"attn.fwd": measured(1e-3)}})
        flipped = edited(refusal, verdict="granted", reasons=[])
        self.assertEqual(cn.check_certificate(flipped, self.plan), [
            "the certificate says granted and its own evidence does not: "
            "attn.fwd: observed relative error 1.000e-03 exceeds 1.0e-05"])
        # ... nor with the failing site struck from the contract's list as
        # well: P3's family enforces every site it measured, so the list
        # cannot narrow what the evidence is held to.
        two = certificate(self.plan, contract={
            "family": cn.FAMILY, "model_lanes": 8,
            "unit_roundoff": cn.UNIT_ROUNDOFF,
            "sites": ["attn.fwd", "layer_norm.fwd"]},
            evidence={"sites": {"attn.fwd": measured(),
                                "layer_norm.fwd": measured(1e-3)}})
        self.assertEqual(two["verdict"], "refused")
        struck = edited(two, verdict="granted", reasons=[],
                        contract=dict(two["contract"], sites=["attn.fwd"]))
        self.assertEqual(cn.check_certificate(struck, self.plan), [
            "the certificate says granted and its own evidence does not: "
            "layer_norm.fwd: observed relative error 1.000e-03 exceeds "
            "1.0e-05"])
        # The flagged family measures sites it does not enforce (evidence
        # only: no instruction runs them relaxed); those stay out.
        flagged = granted(self.plan, contract={
            "family": cn.FLAGGED_FAMILY, "model_lanes": 8,
            "unit_roundoff": cn.UNIT_ROUNDOFF,
            "sites": [cn.RELAXED_GEMM_SITE]},
            tolerances=dict(cn.FAMILY_DEFAULTS[cn.FLAGGED_FAMILY]),
            evidence={"sites": {cn.RELAXED_GEMM_SITE: measured(1e-3),
                                "layer_norm.fwd": measured(1e-3)}})
        self.assertEqual(cn.check_certificate(flagged, self.plan), [])
        # A site is held to its own tolerance: the relaxed GEMM site with
        # no relaxed_gemm_rel stated is refused by that name, inside the
        # site tolerance or not (never as "exceeds nan").
        unstated = edited(flagged, tolerances={
            k: v for k, v in flagged["tolerances"].items()
            if k != "relaxed_gemm_rel"}, evidence=dict(
                flagged["evidence"],
                sites={cn.RELAXED_GEMM_SITE: measured(1e-9)}))
        problems = cn.check_certificate(unstated, self.plan)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn(f"{cn.RELAXED_GEMM_SITE}: the certificate states no "
                      "usable relaxed_gemm_rel tolerance", problems[0])
        good = granted(self.plan)
        free_run = good["evidence"]["free_run"]

        def without(key):
            return {k: v for k, v in free_run.items() if k != key}

        nan = float("nan")
        for evidence, says in (
                ({"sites": {}}, "no reduction site"),
                ({"sites": {"attn.dp": measured()}},
                 "attn.fwd: an enforced site that was never measured"),
                ({"sites": {"attn.fwd": dict(measured(), instances=0)}},
                 "attn.fwd: an enforced site that was never measured"),
                ({"sites": {"attn.fwd": measured(nan)}},
                 "attn.fwd: observed relative error nan exceeds"),
                ({"sites": {"attn.fwd": {"instances": 3}}},
                 "attn.fwd: observed relative error nan exceeds"),
                ({"free_run": dict(free_run, loss_max_rel_dev=2e-4)},
                 "loss_max_rel_dev 2.000e-04 exceeds 1.0e-04"),
                ({"free_run": dict(free_run, loss_max_rel_dev=nan)},
                 "loss_max_rel_dev nan exceeds"),
                ({"free_run": without("loss_max_rel_dev")},
                 "loss_max_rel_dev nan exceeds"),
                ({"free_run": dict(free_run, val_rel_dev=2e-4)},
                 "val_rel_dev 2.000e-04 exceeds 1.0e-04"),
                ({"free_run": dict(free_run, gate_improved_relaxed=False)},
                 "the update gate decides differently"),
                ({"free_run": without("gate_improved_relaxed")},
                 "records no update-gate verdict"),
                ({"free_run": None}, "no evidence for a verdict"),
                ({"sites": None}, "no evidence for a verdict")):
            with self.subTest(says=says):
                cert = edited(good, evidence=dict(good["evidence"],
                                                  **evidence))
                problems = cn.check_certificate(cert, self.plan)
                self.assertEqual(len(problems), 1, problems)
                self.assertIn("says granted and its own evidence does not",
                              problems[0])
                self.assertIn(says, problems[0])
        # A run with no validation split records no validation deviation.
        self.assertEqual(cn.check_certificate(edited(good, evidence=dict(
            good["evidence"], free_run=without("val_rel_dev"))), self.plan),
            [])
        # A document that states a verdict and no measurement.
        bare = edited({
            "schema": 1, "kind": cn.CERT_KIND,
            "plan": {"sha256": cn.sha256_file(self.plan)},
            "contract": {"family": cn.FLAGGED_FAMILY,
                         "sites": [cn.RELAXED_GEMM_SITE]},
            "evidence": {"steps": 2}, "tolerances": {"site_rel": 1e-5},
            "verdict": "granted"})
        problems = cn.check_certificate(bare, self.plan)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("no evidence for a verdict", problems[0])
        # The packer holds the same rule, and leaves no attestation.
        path = os.path.join(self._tmp.name, pack_update.CERTIFICATE_FILE)
        attest = os.path.join(self._tmp.name, cn.ATTESTATION_FILE)
        for document in (flipped, bare):
            with open(path, "w") as f:
                json.dump(document, f)
            with open(attest, "w") as f:
                f.write("stale\n")
            with self.assertRaisesRegex(pack_update.PackError,
                                        "its own evidence does not"):
                pack_update.check_certificate(self._tmp.name, self.plan)
            self.assertFalse(os.path.exists(attest))

    def test_observed_runs_are_held_to_the_tolerances(self):
        cert = granted(self.plan)
        sha = cn.sha256_file(self.plan)

        def report(**over):
            r = {"rtol": 1e-5, "agrees": True, "failures": [],
                 "mismatches": [], "plan_sha256": sha, "plan_hash": "0",
                 "opcodes": {"attn.fwd": {"extents": 4, "worst_ratio": 0.4,
                                          "worst_rel": 4e-6},
                             "gemm.nn": {"extents": 4, "worst_ratio": 0.2,
                                         "worst_rel": 2e-6}}}
            r.update(over)
            return r

        self.assertEqual(cn.check_observed(cert, report()), [])
        loose = report(opcodes={"attn.fwd": {"extents": 4, "worst_ratio": 3.0,
                                             "worst_rel": 3e-5}})
        self.assertIn("attn.fwd: measured", cn.check_observed(cert, loose)[0])
        stray = report(opcodes=dict(report()["opcodes"], **{
            "gemm.nn": {"extents": 4, "worst_ratio": 1.5,
                        "worst_rel": 1.5e-5}}))
        self.assertIn("not a certified site",
                      cn.check_observed(cert, stray)[0])
        # A certified site the run compared nothing at is unmeasured, not
        # inside its tolerance: absent from the report, or listed with no
        # extent (frontier_exec.py lists every site of the plan).
        for opcodes in ({}, {"gemm.nn": report()["opcodes"]["gemm.nn"]},
                        {"attn.fwd": {"extents": 0, "worst_ratio": 0.0,
                                      "worst_rel": 0.0}},
                        {"attn.fwd": {"worst_ratio": 0.0, "worst_rel": 0.0}}):
            unmeasured = cn.check_observed(cert, report(opcodes=opcodes))
            self.assertEqual(unmeasured, [
                "attn.fwd: the observed run compared no output at this "
                "certified site, so it measures nothing about it"])
        # A count with no integer value (JSON's Infinity, which Python's
        # reader accepts) is a malformed report, not a traceback.
        endless = cn.check_observed(cert, report(opcodes={
            "attn.fwd": {"extents": float("inf"), "worst_ratio": 0.4,
                         "worst_rel": 4e-6}}))
        self.assertEqual(len(endless), 1, endless)
        self.assertIn("malformed observed report", endless[0])
        # F41: the relative error is read from the report, not rebuilt from
        # rtol (a lower bound); a NaN cannot pass, nor can a run compared at
        # a tolerance of zero.
        nan = report(opcodes={"attn.fwd": {"extents": 4, "worst_ratio": 0.0,
                                           "worst_rel": float("nan")}})
        self.assertIn("attn.fwd: measured", cn.check_observed(cert, nan)[0])
        for rtol in (0.0, -1e-5, float("inf"), float("nan")):
            self.assertIn("rtol", cn.check_observed(cert, report(rtol=rtol))[0])
        old = report(opcodes={"attn.fwd": {"extents": 4,
                                           "worst_ratio": 0.0}})
        self.assertIn("no relative error", cn.check_observed(cert, old)[0])
        # F42: the report binds to the plan, and its own verdict counts.
        self.assertIn("different plan", cn.check_observed(
            cert, report(plan_sha256="0" * 64))[0])
        self.assertIn("different plan",
                      cn.check_observed(cert, report(plan_hash="1"))[0])
        unnamed = report()
        del unnamed["plan_sha256"], unnamed["plan_hash"]
        self.assertIn("does not name its plan",
                      cn.check_observed(cert, unnamed)[0])
        # A structural mismatch refuses; a certified site past the diff
        # tolerance (agrees=False, no mismatch) is judged by worst_rel
        # alone, since the diff's rtol is not the certified tolerance.
        shape = "step 1 train #3 attn.fwd @0: 8 floats vs 16"
        self.assertIn("structural mismatch", cn.check_observed(cert, report(
            agrees=False, failures=[shape], mismatches=[shape]))[0])
        self.assertEqual(cn.check_observed(cert, report(
            agrees=False, failures=["step 1 train #3 attn.fwd @0: ..."],
            opcodes={"attn.fwd": {"extents": 4, "worst_ratio": 3.0,
                                  "worst_rel": 4e-6}})), [])
        old_report = report(agrees=False,
                            failures=["step 1 train #3 gemm.nn @0: ..."])
        del old_report["mismatches"]
        self.assertIn("disagrees", cn.check_observed(cert, old_report)[0])
        # F72: the relaxed GEMM site is judged at its own tolerance.
        relaxed = granted(self.plan, contract={
            "family": cn.FAMILY, "model_lanes": 8,
            "unit_roundoff": cn.UNIT_ROUNDOFF,
            "sites": ["attn.fwd", cn.RELAXED_GEMM_SITE]},
            tolerances={"site_rel": 1e-5, "relaxed_gemm_rel": 2.0 ** -7,
                        "loss_rel": 1e-4})
        def gemms(worst_rel):
            return dict(report()["opcodes"], **{cn.RELAXED_GEMM_SITE: {
                "extents": 6, "worst_ratio": worst_rel / 1e-5,
                "worst_rel": worst_rel, "cpp_relaxed_executed": 3}})

        inside = report(opcodes=gemms(4e-3),
                        relaxed_instructions=3, cpp_relaxed_executed=3)
        self.assertEqual(cn.check_observed(relaxed, inside), [])
        outside = report(opcodes=gemms(1e-2),
                         relaxed_instructions=3, cpp_relaxed_executed=3)
        self.assertIn("gemm.relaxed: measured",
                      cn.check_observed(relaxed, outside)[0])

    def test_an_observed_run_must_have_measured_the_relaxed_kernels(self):
        # F42's residual: a diff whose C++ arm ran the relaxed GEMMs on the
        # exact kernels, or whose reference arm modelled the bf16 rounding
        # too, agrees with itself and vouches for the certified site
        # vacuously. Both are refused; a certificate over no relaxed site
        # asks nothing of the field.
        relaxed = granted(self.plan, contract={
            "family": cn.FAMILY, "model_lanes": 8,
            "unit_roundoff": cn.UNIT_ROUNDOFF,
            "sites": ["attn.fwd", cn.RELAXED_GEMM_SITE]},
            tolerances={"site_rel": 1e-5, "relaxed_gemm_rel": 2.0 ** -7,
                        "loss_rel": 1e-4})
        sha = cn.sha256_file(self.plan)

        def report(**over):
            r = {"rtol": 1e-5, "agrees": False, "failures": ["x"],
                 "mismatches": [], "plan_sha256": sha, "plan_hash": "0",
                 "cpp_backend": "cpu", "relaxed_modelled": False,
                 "relaxed_instructions": 4, "cpp_relaxed_executed": 4,
                 "opcodes": {
                     "attn.fwd": {"extents": 4, "worst_ratio": 0.4,
                                  "worst_rel": 4e-6},
                     cn.RELAXED_GEMM_SITE: {
                         "extents": 8, "worst_ratio": 300.0,
                         "worst_rel": 3e-3, "cpp_relaxed_executed": 4}}}
            r.update(over)
            return r

        self.assertEqual(cn.check_observed(relaxed, report()), [])
        # A Metal backend keeps skinny shapes exact by design: one is enough.
        self.assertEqual(cn.check_observed(relaxed,
                                           report(cpp_relaxed_executed=1)), [])
        exact = cn.check_observed(relaxed, report(cpp_relaxed_executed=0))
        self.assertEqual(len(exact), 1)
        self.assertIn("4 relaxed instruction(s) on the exact kernels",
                      exact[0])
        self.assertIn("--cpp-backend metal", exact[0])
        old = report()
        del old["cpp_relaxed_executed"]
        self.assertIn("regenerate", cn.check_observed(relaxed, old)[0])
        modelled = cn.check_observed(relaxed, report(relaxed_modelled=True))
        self.assertIn("modelled the relaxed rounding", modelled[0])
        plain = granted(self.plan)
        unrelaxed = report(
            opcodes={"attn.fwd": report()["opcodes"]["attn.fwd"]},
            agrees=True, failures=[], relaxed_modelled=True)
        del unrelaxed["cpp_relaxed_executed"]
        self.assertEqual(cn.check_observed(plain, unrelaxed), [])
        # The flag is a permission: which relaxed sites a backend runs
        # relaxed is its own choice (the CPU keeps the tiled attention
        # exact, Metal a skinny GEMM), so a certified site that ran exact
        # is a valid observation — the count is held report-wide only.
        tiled = granted(self.plan, contract={
            "family": cn.FLAGGED_FAMILY, "model_lanes": 8,
            "unit_roundoff": cn.UNIT_ROUNDOFF,
            "sites": ["attn.fwd.tiled", cn.RELAXED_GEMM_SITE]},
            tolerances=dict(cn.FAMILY_DEFAULTS[cn.FLAGGED_FAMILY]))

        def attention(executed):
            return report(opcodes={
                "attn.fwd.tiled": {"extents": 6, "worst_ratio": 0.4,
                                   "worst_rel": 4e-6,
                                   "cpp_relaxed_executed": executed},
                cn.RELAXED_GEMM_SITE:
                    report()["opcodes"][cn.RELAXED_GEMM_SITE]})

        self.assertEqual(cn.check_observed(tiled, attention(2)), [])
        self.assertEqual(cn.check_observed(tiled, attention(0)), [])
        unmeasured = attention(2)
        unmeasured["opcodes"]["attn.fwd.tiled"]["extents"] = 0
        self.assertEqual(cn.check_observed(tiled, unmeasured), [
            "attn.fwd.tiled: the observed run compared no output at this "
            "certified site, so it measures nothing about it"])

    def test_tolerances_looser_than_the_defaults_are_named(self):
        # F2's decision made visible: each contract family has one table of
        # defaults, the CLI leaves a tolerance unset until the plan's family
        # is known, and a certificate granted under looser settings than
        # its family's is named for it (the packer repeats this).
        args = cn.build_parser().parse_args(["certify", "p", "--corpus", "c"])
        self.assertIsNone(args.max_site_error)
        self.assertIsNone(args.max_relaxed_gemm_error)
        self.assertIsNone(args.max_loss_deviation)
        self.assertEqual(cn.FAMILY_DEFAULTS[cn.FAMILY]["loss_rel"], 1e-4)
        self.assertEqual(cn.FAMILY_DEFAULTS[cn.FLAGGED_FAMILY]["loss_rel"], 1e-3)
        for family in cn.FAMILIES:
            self.assertEqual(cn.FAMILY_DEFAULTS[family]["site_rel"], 1e-5)
            self.assertEqual(cn.FAMILY_DEFAULTS[family]["relaxed_gemm_rel"],
                             2.0 ** -7)
        self.assertEqual(cn.tolerance_notes(granted(self.plan)), [])
        loose = granted(self.plan, tolerances={"site_rel": 1e-4,
                                               "relaxed_gemm_rel": 2.0 ** -7,
                                               "loss_rel": 1e-2})
        notes = cn.tolerance_notes(loose)
        self.assertEqual(notes, [
            "site_rel 1.0e-04 is looser than the certify default 1.0e-05",
            "loss_rel 1.0e-02 is looser than the certify default 1.0e-04"])
        # The same tolerances under the flagged contract, against its own
        # defaults: the loss line is 1e-3 there.
        flagged = granted(self.plan, contract={
            "family": cn.FLAGGED_FAMILY, "model_lanes": 8,
            "unit_roundoff": cn.UNIT_ROUNDOFF,
            "sites": [cn.RELAXED_GEMM_SITE]},
            tolerances={"site_rel": 1e-5, "relaxed_gemm_rel": 2.0 ** -7,
                        "loss_rel": 1e-2})
        self.assertEqual(cn.tolerance_notes(flagged), [
            "loss_rel 1.0e-02 is looser than the certify default 1.0e-03"])
        at_default = granted(self.plan, contract=dict(
            flagged["contract"]), tolerances=dict(
                cn.FAMILY_DEFAULTS[cn.FLAGGED_FAMILY]))
        self.assertEqual(cn.tolerance_notes(at_default), [])
        self.assertEqual(cn.check_certificate(at_default, self.plan), [])
        self.assertEqual(cn.tolerance_notes({}), [])
        # Legal: looser than the defaults and at the ceilings, not above
        # them (F2 #206) — a NOTE where the binary is built, not a refusal.
        self.assertEqual(cn.check_certificate(loose, self.plan), [])
        self.assertEqual(cn.check_certificate(flagged, self.plan), [])
        odd = granted(self.plan, contract=dict(flagged["contract"],
                                               family="relaxed-something"),
                      tolerances=at_default["tolerances"])
        self.assertIn("unknown contract family",
                      cn.check_certificate(odd, self.plan)[0])

    def test_a_tolerance_above_its_ceiling_is_a_refusal(self):
        # F2 #206: `--max-*-error 1e30` was "granted" and packed with three
        # NOTE lines — a tolerance had only to be finite and positive. Each
        # now has a ceiling per contract family, the loosest value the
        # project ever shipped a certificate under; above it the document
        # is not a certificate, for check_certificate and so for certify,
        # verify and pack_update alike.
        self.assertEqual(cn.TOLERANCE_CEILINGS, {
            family: {"site_rel": 1e-4, "relaxed_gemm_rel": 2.0 ** -7,
                     "loss_rel": 1e-2} for family in cn.FAMILIES})
        for family in cn.FAMILIES:
            contract = {"family": family, "model_lanes": 8,
                        "unit_roundoff": cn.UNIT_ROUNDOFF,
                        "sites": ["attn.fwd"]}
            ceilings = cn.TOLERANCE_CEILINGS[family]
            for key, default in cn.FAMILY_DEFAULTS[family].items():
                self.assertLessEqual(default, ceilings[key])
            at = granted(self.plan, contract=contract,
                         tolerances=dict(ceilings))
            self.assertEqual(cn.check_certificate(at, self.plan), [])
            for key, ceiling in ceilings.items():
                for value in (ceiling * 1.001, ceiling * 10, 1.0, 1e30):
                    with self.subTest(family=family, key=key, value=value):
                        loose = granted(self.plan, contract=contract,
                                        tolerances=dict(ceilings,
                                                        **{key: value}))
                        problems = cn.check_certificate(loose, self.plan)
                        self.assertEqual(len(problems), 1, problems)
                        self.assertIn(f"tolerance {key} {value:.1e} is "
                                      f"looser than its ceiling "
                                      f"{ceiling:.1e}", problems[0])
                        self.assertEqual(cn.strength_problems(loose),
                                         problems)
        # The issue's certificate: all three at 1e30, one step.
        absurd = granted(self.plan,
                         tolerances={"site_rel": 1e30,
                                     "relaxed_gemm_rel": 1e30,
                                     "loss_rel": 1e30},
                         evidence={"steps": 1})
        problems = cn.check_certificate(absurd, self.plan)
        self.assertEqual(len(problems), 4, problems)
        self.assertEqual(sum("looser than its ceiling" in p
                             for p in problems), 3)
        self.assertIn("below the floor of 2", problems[3])
        # ... refused by verify,
        path = os.path.join(self._tmp.name, pack_update.CERTIFICATE_FILE)
        with open(path, "w") as f:
            json.dump(absurd, f)
        status, log = run(cn, ["verify", path, "--plan", self.plan])
        self.assertEqual(status, 3, log)
        self.assertEqual(log.count("NOT VERIFIED tolerance"), 3)
        self.assertIn("NOT VERIFIED the free run is 1 step(s)", log)
        # ... and by the packer, which used to print three NOTE lines; an
        # attestation an earlier pack left does not survive the refusal.
        attest = os.path.join(self._tmp.name, cn.ATTESTATION_FILE)
        with open(attest, "w") as f:
            f.write("stale\n")
        with self.assertRaisesRegex(pack_update.PackError,
                                    "looser than its ceiling"):
            pack_update.check_certificate(self._tmp.name, self.plan)
        self.assertFalse(os.path.exists(attest))

    def test_one_step_is_not_evidence(self):
        self.assertEqual(cn.MIN_EVIDENCE_STEPS, 2)
        ok = granted(self.plan, evidence={"steps": cn.MIN_EVIDENCE_STEPS})
        self.assertEqual(cn.check_certificate(ok, self.plan), [])
        for steps, says in ((1, "below the floor of 2"),
                            (0, "below the floor of 2"),
                            (-5, "below the floor of 2"),
                            (None, "records no evidence steps"),
                            (20.0, "records no evidence steps"),
                            ("20", "records no evidence steps"),
                            (True, "records no evidence steps")):
            with self.subTest(steps=steps):
                cert = granted(self.plan, evidence={"steps": steps})
                problems = cn.check_certificate(cert, self.plan)
                self.assertEqual(len(problems), 1, problems)
                self.assertIn(says, problems[0])
        bare = edited(granted(self.plan), evidence={})
        self.assertIn("records no evidence steps",
                      cn.check_certificate(bare, self.plan)[0])
        # The command line holds the floor before any plan is read.
        for steps in ("1", "0", "-3"):
            status, log = run(cn, ["certify", self.plan, "--corpus", "c",
                                   f"--steps={steps}"])
            self.assertEqual(status, 2, log)
            self.assertIn("--steps must be at least 2", log)
            self.assertIn("one step is not evidence", log)

    def test_the_ledgers_certificates_are_inside_the_ceilings(self):
        # The ceilings and the floor were chosen to admit every certificate
        # the project has shipped (docs/ledger). The plans are not in the
        # ledger, so this holds the documents to the plan-independent half
        # of the check — and names the two issued at the ceilings.
        ledger = os.path.join(REPO, "docs", "ledger")
        found = {}
        for root, _, files in os.walk(ledger):
            for name in files:
                if not name.endswith(".json"):
                    continue
                with open(os.path.join(root, name)) as f:
                    try:
                        doc = json.load(f)
                    except ValueError:
                        continue
                if isinstance(doc, dict) and doc.get("kind") == cn.CERT_KIND:
                    found[os.path.relpath(os.path.join(root, name),
                                          ledger)] = doc
        self.assertEqual(sorted(found), [
            "f2-2026-10-15/pkg_relaxed/numerics_certificate.json",
            "f2-2026-10-23/numerics_certificate.json",
            "f2-2026-10-23/numerics_certificate_defaults_refused.json",
            "f2-2026-10-30/numerics_certificate.json",
            "f3-2026-10-30/numerics_certificate.json"])
        at_ceiling = []
        for name, cert in sorted(found.items()):
            with self.subTest(certificate=name):
                self.assertEqual(cn.strength_problems(cert), [])
                self.assertEqual(cert["digest"], cn.self_digest(cert))
                # Each recorded verdict is the one its evidence gives.
                self.assertEqual(cn.refusal_reasons(cert), cert["reasons"])
                self.assertEqual(cert["verdict"], "refused"
                                 if cert["reasons"] else "granted")
                ceilings = cn.TOLERANCE_CEILINGS[cert["contract"]["family"]]
                if (cert["tolerances"]["site_rel"] == ceilings["site_rel"]
                        and cert["tolerances"]["loss_rel"]
                        == ceilings["loss_rel"]
                        and cert["evidence"]["steps"]
                        == cn.MIN_EVIDENCE_STEPS):
                    at_ceiling.append(name)
        # SmolLM-135M, 2026-10-15 and 2026-10-23: site 1e-4, loss 1e-2,
        # two steps — the evidence the ceilings and the floor are read off.
        self.assertEqual(at_ceiling, [
            "f2-2026-10-15/pkg_relaxed/numerics_certificate.json",
            "f2-2026-10-23/numerics_certificate.json"])

    def test_the_attestation_is_one_exact_line(self):
        # F2 #206: what the package's build.sh checks in place of the JSON.
        cert_path = os.path.join(self._tmp.name, cn.CERT_FILE)
        self.assertEqual(cn.attestation_path(cert_path),
                         os.path.join(self._tmp.name, cn.ATTESTATION_FILE))
        self.assertEqual(cn.attestation_path("/x/other.cert"),
                         "/x/other.cert.attest")
        with open(cert_path, "w") as f:
            json.dump(granted(self.plan), f)
        with open(self.plan, "rb") as f:
            raw = f.read()
        at = fx.formats.PLAN_HEADER.offsets["plan_hash"]
        seal = f"{int.from_bytes(raw[at:at + 8], 'little'):016x}"
        self.assertEqual(cn.plan_seal(self.plan), seal)
        line = cn.attestation_line(cert_path, self.plan)
        self.assertEqual(
            line, "seeml-numerics-certificate v1 granted "
                  f"plan-sha256={cn.sha256_file(self.plan)} "
                  f"plan-seal={seal} "
                  f"certificate-sha256={cn.sha256_file(cert_path)}")
        self.assertRegex(line, r"\Aseeml-numerics-certificate v1 granted "
                               r"plan-sha256=[0-9a-f]{64} "
                               r"plan-seal=[0-9a-f]{16} "
                               r"certificate-sha256=[0-9a-f]{64}\Z")
        path = cn.write_attestation(cert_path, self.plan)
        with open(path, "rb") as f:
            self.assertEqual(f.read(), line.encode("ascii") + b"\n")
        # The line names the certificate FILE: any other bytes there —
        # a verdict flipped, a key added — are another line.
        with open(cert_path, "a") as f:
            f.write(" ")
        self.assertNotEqual(cn.attestation_line(cert_path, self.plan), line)
        cn.remove_attestation(cert_path)
        self.assertFalse(os.path.exists(path))
        cn.remove_attestation(cert_path)  # absent is fine
        short = os.path.join(self._tmp.name, "short.seeu")
        with open(short, "wb") as f:
            f.write(raw[:at + 4])
        with self.assertRaisesRegex(fx.PlanError, "too short to carry"):
            cn.plan_seal(short)

    def test_a_vacuous_tolerance_certifies_nothing(self):
        for value in (0.0, -1e-5, float("inf"), float("nan")):
            cert = edited(granted(self.plan), tolerances={
                "site_rel": value, "loss_rel": 1e-4})
            problems = cn.check_certificate(cert, self.plan)
            self.assertTrue(any("tolerance site_rel" in p for p in problems),
                            problems)
            # --flag=value: Python 3.9's argparse reads a bare "-1e-05" as an
            # option and refuses it before the tool sees it.
            status, log = run(cn, ["certify", self.plan, "--corpus", "c",
                                   f"--max-site-error={value!r}"])
            self.assertEqual(status, 2, log)
            self.assertIn("certifies nothing", log)

    def test_a_boolean_or_missing_tolerance_certifies_nothing(self):
        # Review 2026-11-25: `true` passed the positivity check (a bool is
        # an int) and escaped the ceiling; a document with no site_rel was
        # attested and then failed on the packer's lookup.
        cert = edited(granted(self.plan), tolerances={"site_rel": True,
                                                      "loss_rel": 1e-4})
        problems = cn.check_certificate(cert, self.plan)
        self.assertTrue(any("tolerance site_rel is not a positive" in p
                            for p in problems), problems)
        for tolerances in ({}, {"loss_rel": 1e-4}):
            cert = edited(granted(self.plan), tolerances=tolerances)
            problems = cn.check_certificate(cert, self.plan)
            self.assertTrue(any("no site_rel tolerance" in p
                                for p in problems), problems)
        # A section of the wrong type is a malformed certificate, named,
        # not an AttributeError out of the checker.
        for tolerances in ([1e-5], "1e-5", None):
            cert = edited(granted(self.plan), tolerances=tolerances)
            problems = cn.check_certificate(cert, self.plan)
            self.assertTrue(any("malformed certificate" in p
                                for p in problems), problems)

    def test_the_certificate_binds_to_the_source_model(self):
        other = os.path.join(self._tmp.name, "other.smf")
        with open(other, "wb") as f:
            f.write(b"not the model")
        bound = granted(self.plan, source={"file": "m.smf",
                                           "sha256": cn.sha256_file(self.plan)})
        self.assertEqual(cn.check_certificate(bound, self.plan,
                                              source_path=self.plan), [])
        self.assertIn("different source model", cn.check_certificate(
            bound, self.plan, source_path=other)[0])
        unbound = granted(self.plan)
        self.assertEqual(cn.check_certificate(unbound, self.plan), [])
        self.assertIn("without a source model", cn.check_certificate(
            unbound, self.plan, source_path=self.plan)[0])

    def test_gamma(self):
        self.assertAlmostEqual(cn.gamma(64), 64 * 2.0 ** -24, delta=1e-10)
        self.assertEqual(cn.gamma(2 ** 24), float("inf"))

    def test_pack_update_enforces_a_certificate_that_is_present(self):
        pkg = self._tmp.name
        self.assertIsNone(pack_update.check_certificate(pkg, self.plan))
        path = os.path.join(pkg, pack_update.CERTIFICATE_FILE)
        with open(path, "w") as f:
            json.dump(granted(self.plan), f)
        summary = pack_update.check_certificate(pkg, self.plan)
        self.assertEqual(summary["family"], cn.FAMILY)
        # The full check passed, so the packer settles the attestation the
        # package's build.sh trusts in its place (F2 #206) ...
        attest = os.path.join(pkg, cn.ATTESTATION_FILE)
        self.assertEqual(summary["attestation"], attest)
        self.assertEqual(summary["certified_plan_seal"],
                         cn.plan_seal(self.plan))
        with open(attest) as f:
            self.assertEqual(f.read(),
                             cn.attestation_line(path, self.plan) + "\n")
        with open(self.plan, "ab") as f:
            f.write(b"\0")
        with self.assertRaisesRegex(pack_update.PackError,
                                    "does not vouch for this plan"):
            pack_update.check_certificate(pkg, self.plan)
        # ... and takes it away again when the check fails.
        self.assertFalse(os.path.exists(attest))


class WorkerCountTest(unittest.TestCase):
    # Apart from RelaxedModelTest, whose NumPy guard would skip it: the
    # count is standard library alone, so the bare-interpreter jobs (the
    # 3.9 floor among them) hold it too.
    def test_the_worker_count_is_the_override_then_the_host(self):
        # SEEML_CERTIFY_THREADS wins; without it an Apple-silicon host's
        # performance cores (2026-12-04), and where the host does not say
        # — another OS, no sysctl, a reply that is not two counts, one
        # kind of core — its cores, as before. Eight at most either way,
        # never more cores than the interpreter counts, and the host is
        # asked once a process, not once a product.
        saved = os.environ.get("SEEML_CERTIFY_THREADS")
        probe, spawn = cn.performance_cores, cn.subprocess.run
        cpu_count, host = os.cpu_count, sys.platform
        asked = []

        def a_host(cores, performance):
            def stub():
                asked.append(performance)
                return performance

            os.cpu_count = lambda: cores
            cn.performance_cores = stub
            cn.host_workers.cache_clear()

        try:
            a_host(10, 4)
            os.environ["SEEML_CERTIFY_THREADS"] = "3"
            self.assertEqual(cn.matmul_workers(), 3)
            self.assertEqual(asked, [])
            for junk in ("0", "-2", "many"):
                os.environ["SEEML_CERTIFY_THREADS"] = junk
                self.assertEqual(cn.matmul_workers(), 4)
            os.environ.pop("SEEML_CERTIFY_THREADS")
            self.assertEqual(cn.matmul_workers(), 4)
            self.assertEqual(asked, [4])  # four readings, one question
            for cores, performance, want in (
                    (10, None, 8), (4, None, 4), (None, None, 1),
                    (24, 16, 8), (2, 4, 2)):
                a_host(cores, performance)
                self.assertEqual(cn.matmul_workers(), want,
                                 str((cores, performance)))
            cn.performance_cores = probe
            spawned = []

            class Reply:
                def __init__(self, stdout):
                    self.stdout = stdout

            def says(stdout):
                def run(argv, **kwargs):
                    spawned.append((argv, kwargs.get("timeout")))
                    return Reply(stdout)

                return run

            def missing(*args, **kwargs):
                raise FileNotFoundError("sysctl")

            def hung(*args, **kwargs):
                raise subprocess.TimeoutExpired("sysctl", 5)

            sys.platform = "linux"
            cn.subprocess.run = says("2\n4\n")
            self.assertIsNone(cn.performance_cores())
            self.assertEqual(spawned, [])  # another OS is not asked
            sys.platform = "darwin"
            self.assertEqual(cn.performance_cores(), 4)
            # The question itself, which every reply above and below is
            # stubbed past: both counts by name, values only, and a bound
            # on the wait. A misspelt name is an empty reply — "the host
            # does not say", the old rule, with no test the wiser.
            (argv, timeout), = spawned
            self.assertEqual(argv, ["/usr/sbin/sysctl", "-n",
                                    "hw.nperflevels",
                                    "hw.perflevel0.physicalcpu"])
            self.assertTrue(timeout and timeout > 0, "no bound on the wait")
            for reply in ("", "4\n", "1\n8\n", "2\n0\n", "2\n4\n6\n",
                          "unknown oid\n"):
                cn.subprocess.run = says(reply)
                self.assertIsNone(cn.performance_cores(), repr(reply))
            for failure in (missing, hung):
                cn.subprocess.run = failure
                self.assertIsNone(cn.performance_cores())
        finally:
            cn.performance_cores, cn.subprocess.run = probe, spawn
            os.cpu_count, sys.platform = cpu_count, host
            cn.host_workers.cache_clear()
            if saved is None:
                os.environ.pop("SEEML_CERTIFY_THREADS", None)
            else:
                os.environ["SEEML_CERTIFY_THREADS"] = saved


@unittest.skipIf(np is None, "NumPy not installed")
class RelaxedModelTest(unittest.TestCase):
    def test_the_lane_sum_is_the_schedule_it_claims(self):
        x = cn.LaneBackend(4)
        v = np.random.default_rng(1).standard_normal((3, 11)).astype(
            np.float32)
        want = []
        for row in v:
            lanes = [np.float32(0)] * 4
            for i, value in enumerate(row):  # strided sequential f32 adds
                lanes[i % 4] = np.float32(lanes[i % 4] + value)
            want.append(np.float32(np.float32(lanes[0] + lanes[1]) +
                                   np.float32(lanes[2] + lanes[3])))
        got = x._lane_sum(v, -1)
        self.assertEqual(got.dtype, np.float32)
        np.testing.assert_array_equal(got, np.array(want, np.float32))

    def test_the_gemm_is_the_lane_schedule_whatever_the_traversal(self):
        # LaneBackend.matmul walks a 2-D product by row blocks on threads
        # (2026-12-03: walked whole it was 96 % of a certification run and
        # put a 0.5 B-parameter plan out of reach). The schedule it models
        # must not move: lane k mod W takes f32(a[m, k] * b[k, n]) in
        # increasing k, then the pairwise tree — here against that schedule
        # written out one k at a time, bit for bit, for a K that is not a
        # multiple of the lanes, a K below the lane count, one row, an N
        # wide enough for one-row blocks, an M that is not a multiple of the
        # block, and with one worker or eight.
        def schedule(a, b, lanes):
            a32, b32 = a.astype(np.float32), b.astype(np.float32)
            acc = np.zeros((a32.shape[0], b32.shape[1], lanes), np.float32)
            for i in range(a32.shape[1]):
                acc[..., i % lanes] += a32[:, i, None] * b32[i, None, :]
            while acc.shape[-1] > 1:
                acc = acc[..., 0::2] + acc[..., 1::2]
            return acc[..., 0].astype(np.float64)

        rng = np.random.default_rng(3)
        shapes = [(3, 11, 5), (1, 5, 7), (4, 3, 9), (1, 64, 70000),
                  (7, 13, 70001), (130, 203, 33), (2, 1, 3), (64, 1031, 16)]
        saved = os.environ.get("SEEML_CERTIFY_THREADS")
        try:
            for lanes in (4, 8):
                for m, k, n in shapes:
                    a = rng.standard_normal((m, k))
                    b = rng.standard_normal((k, n))
                    want = schedule(a, b, lanes)
                    bounds = set()
                    for workers in ("1", "8"):
                        os.environ["SEEML_CERTIFY_THREADS"] = workers
                        x = cn.LaneBackend(lanes)
                        got = x.matmul(a, b)
                        np.testing.assert_array_equal(got, want, str((m, k, n)))
                        bounds.add(x.bound_rel)
                    self.assertEqual(len(bounds), 1)
            # the block size is a traversal too
            a, b = rng.standard_normal((9, 37)), rng.standard_normal((37, 21))
            want = schedule(a, b, 8)
            for floats in (1, 21, 50, 1 << 16):
                x = cn.LaneBackend(8)
                x.BLOCK_FLOATS = floats
                np.testing.assert_array_equal(x.matmul(a, b), want)
        finally:
            if saved is None:
                os.environ.pop("SEEML_CERTIFY_THREADS", None)
            else:
                os.environ["SEEML_CERTIFY_THREADS"] = saved

    def test_the_any_order_bound_bounds_every_schedule(self):
        rng = np.random.default_rng(2)
        benign = rng.standard_normal((64, 777))
        hostile = np.concatenate([benign * 1e6, -benign * 1e6 + 1e-3], -1)
        for data in (benign, hostile):
            exact = data.astype(np.float32).astype(np.float64).sum(-1)
            for lanes in (1, 2, 8, 32):
                x = cn.LaneBackend(lanes)
                got = x.sum(data, -1)
                err = np.abs(got - exact).max() / np.abs(got).max()
                self.assertLessEqual(err, x.bound_rel * (1 + 1e-12))
        self.assertGreater(x.bound_rel, 1e-2)  # cancellation is visible
        a, b = rng.standard_normal((5, 9, 64)), rng.standard_normal((5, 64, 7))
        x = cn.LaneBackend(8)
        got = x.matmul(a, b)
        exact = (a.astype(np.float32).astype(np.float64) @
                 b.astype(np.float32).astype(np.float64))
        self.assertLessEqual(np.abs(got - exact).max() / np.abs(got).max(),
                             x.bound_rel)
        self.assertGreater(np.abs(got - exact).max(), 0.0)  # it IS relaxed

    def test_the_relaxed_gemm_bound_covers_a_worst_case_bf16_rounding(self):
        # 1 + 2^-8 + a little rounds to bfloat16's 1 + 2^-7: a relative
        # error just under 2^-8, twice the 2^-9 the bound priced until
        # 2026-12-11 (SmolLM-135M then measured 78 instances above their
        # own bound).
        a = np.full((4, 64), 1.0 + 2.0 ** -8 + 2.0 ** -20)
        b = np.ones((64, 3))
        x = cn.LaneBackend(8)
        got = x.matmul(x.relax_input(a), b)
        exact = a.astype(np.float32).astype(np.float64) @ b
        err = np.abs(got - exact).max() / np.abs(exact).max()
        self.assertGreater(err, 2.0 ** -9)
        self.assertLessEqual(err, x.bound_rel)
        self.assertEqual(cn.BF16_UNIT_ROUNDOFF, 2.0 ** -8)

    def test_where_worst_names_the_deciding_instance(self):
        self.assertEqual(cn.where_worst(None), "")
        self.assertEqual(
            cn.where_worst((6, "train", 41, "gemm.nt.bf16", (512, 576, 576))),
            "  (worst: train program instruction 41 at step 6, gemm.nt.bf16 "
            "512x576x576)")
        # A site other than the relaxed GEMM's has no extents to print: its
        # out words are packed geometry, references or threshold bits.
        self.assertEqual(
            cn.where_worst((0, "eval", 3, "attn.fwd.tiled", None)),
            "  (worst: eval program instruction 3, attn.fwd.tiled)")

    def test_the_worst_instance_is_the_first_of_the_worst_errors(self):
        # reduce.rows over three inputs: one the float32 lanes sum exactly
        # (ones), one they round (normals), and one holding a NaN. The
        # first instance stands until a worse one; an equal or smaller
        # error does not move it, and nothing moves it past a NaN.
        rows, cols = 4096, 2
        span = 4 * rows * cols
        exact = np.ones((rows, cols))
        rounds = np.random.default_rng(4).standard_normal((rows, cols))
        nan = np.ones((rows, cols))
        nan[5, 1] = np.nan
        sums = 3 * span

        def reduce(src, slot):
            return (10, 0, (src * span, sums + 16 * slot, N, N),
                    (rows, cols, 0))

        def worst_index(order):
            plan = fx.Plan(fixtures.assemble(
                sums + 16 * len(order),
                train=[reduce(src, slot) for slot, src in enumerate(order)]))
            ex = cn.LockstepExecutor(plan, 8)
            ex.mem.stage(0, np.concatenate([exact, rounds, nan]).astype(
                "<f4").tobytes())
            ex.execute("train")
            stat = ex.sites["reduce.rows"]
            self.assertEqual(stat["instances"], len(order))
            # every input but the ones errs (a NaN is not zero)
            self.assertEqual(stat["observed_rel"] != 0.0, any(order))
            return ex.worst_at["reduce.rows"][2]

        self.assertEqual(worst_index([0, 0]), 0)        # zero everywhere
        self.assertEqual(worst_index([0, 1, 1, 0]), 1)  # worse, then equal
        self.assertEqual(worst_index([1, 2, 1]), 1)     # a NaN is worse
        self.assertEqual(worst_index([2, 1]), 0)        # and stays

    def test_lockstep_sees_cancellation_at_the_site_that_owns_it(self):
        rows, cols = 4096, 2
        big = np.tile([[3e7, 1.0], [-3e7, 1.0]], (rows // 2, 1))
        plan = fx.Plan(fixtures.assemble(
            4 * (rows * cols + 8),
            train=[(10, 0, (0, 4 * rows * cols, N, N), (rows, cols, 0)),
                   (19, 0, (4 * rows * cols + 16, fx.f32_bits(1.0), N, N),
                    (2, 0, 0))]))
        ex = cn.LockstepExecutor(plan, 8)
        ex.mem.stage(0, big.astype("<f4").tobytes())
        ex.execute("train")
        self.assertEqual(sorted(ex.sites), ["reduce.rows"])  # fill: no site
        # The instance that set the site's worst error, for the report line
        # (no optimizer step has run: the executor's step is 0), without
        # extents: only a relaxed GEMM's out words are M, N and K.
        self.assertEqual(ex.worst_at["reduce.rows"],
                         (0, "train", 0, fx.OPCODES[10], None))
        stat = ex.sites["reduce.rows"]
        self.assertLessEqual(stat["observed_rel"], stat["bound_rel"])
        self.assertGreater(stat["bound_rel"], 1.0)  # vacuous: refuse-worthy

    def test_every_opcode_is_a_site_or_named_as_not_one(self):
        # A new opcode of the plan ABI (source/plan/instruction.h, restated
        # by tool/seeml/abi.json and formats.OPCODES, each held to the
        # header by its own test) fails here until the certifier says
        # whether its kernel reduces in float64: an opcode in neither table
        # would be neither relaxed, measured nor enforced.
        with open(os.path.join(REPO, "tool", "seeml", "abi.json")) as f:
            abi = json.load(f)["seeu"]["opcodes"]
        self.assertEqual(abi, {name: code
                               for code, name in fx.formats.OPCODES.items()})
        self.assertEqual(sorted(set(cn.SITES) | cn.NOT_SITES),
                         sorted(abi.values()))
        self.assertEqual(set(cn.SITES) & cn.NOT_SITES, set())
        self.assertEqual({abi[name] for name in ("attn.fwd.seg",
                                                 "sqnorm.accum")}
                         - set(cn.SITES), set())

    def test_a_non_finite_site_error_stays_in_the_evidence(self):
        # max(0.0, nan) is 0.0, which would record a site whose relaxed or
        # exact result is NaN as measured with no error at all.
        nan = float("nan")
        self.assertTrue(math.isnan(cn.worse(0.0, nan)))
        self.assertTrue(math.isnan(cn.worse(nan, 1.0)))
        self.assertEqual(cn.worse(1.0, 2.0), 2.0)
        self.assertEqual(cn.worse(2.0, 1.0), 2.0)
        self.assertEqual(cn.worse(1.0, math.inf), math.inf)
        rows, cols = 8, 2
        size = 4 * rows * cols
        plan = fx.Plan(fixtures.assemble(
            4 * (2 * rows * cols + 16),
            train=[(10, 0, (0, 2 * size, N, N), (rows, cols, 0)),
                   (10, 0, (size, 2 * size + 16, N, N), (rows, cols, 0))]))
        ex = cn.LockstepExecutor(plan, 8)
        poisoned = np.ones((rows, cols), "<f4")
        poisoned[3, 1] = nan
        ex.mem.stage(0, poisoned.tobytes())
        ex.mem.stage(size, np.ones((rows, cols), "<f4").tobytes())
        with np.errstate(all="ignore"):
            ex.execute("train")
        # The first instruction's NaN outlives the second's clean sums.
        stat = ex.sites["reduce.rows"]
        self.assertEqual(stat["instances"], 2)
        self.assertTrue(math.isnan(stat["observed_rel"]), stat)
        self.assertTrue(math.isnan(stat["by_opcode"]["reduce.rows"]), stat)
        # ... and refuses, by name, where the verdict is taken.
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "p.seeu")
            with open(path, "wb") as f:
                f.write(fixtures.assemble(64))
            cert = certificate(path, contract={
                "family": cn.FAMILY, "sites": ["reduce.rows"]},
                evidence={"sites": ex.sites})
        self.assertEqual(cert["reasons"], [
            "reduce.rows: observed relative error nan exceeds 1.0e-05"])

    def test_the_flagged_contract_relaxes_only_what_the_plan_marks(self):
        # F2 (#130): under P3's contract the relaxed arm recomputes every
        # reduction site in lane-accumulated float32; under the flagged
        # contract it relaxes the kFlagRelaxed instructions alone, so an
        # unflagged reduction runs exactly as the reference does — the
        # shipped arithmetic, since every backend runs reductions exact.
        # One 1e8 among 4,095 ones: a float32 lane holding the 1e8 drops
        # every 1 added to it (half its spacing is 4), so the lane sum is
        # 1e8 + 7 * 512 where the exact sum rounds to 1e8 + 4,096.
        rows, cols = 4096, 2
        big = np.ones((rows, cols))
        big[0, 0] = 1e8
        plan = fx.Plan(fixtures.assemble(
            4 * (rows * cols + 8),
            train=[(10, 0, (0, 4 * rows * cols, N, N), (rows, cols, 0))]))
        self.assertEqual(cn.family_of(plan), cn.FAMILY)
        self.assertEqual(cn.flagged_sites(plan), [])

        def reduce_with(relax):
            ex = cn.RelaxedExecutor(plan, 8, relax=relax)
            ex.mem.stage(0, big.astype("<f4").tobytes())
            ex.execute("train")
            return np.frombuffer(ex.mem.export(), "<f4")[
                rows * cols:rows * cols + cols].copy()

        reference = fx.Executor(plan, fx.NumpyBackend("float64"))
        reference.mem.stage(0, big.astype("<f4").tobytes())
        reference.execute("train")
        exact = np.frombuffer(reference.mem.export(), "<f4")[
            rows * cols:rows * cols + cols]
        np.testing.assert_array_equal(reduce_with(cn.is_flagged), exact)
        self.assertFalse(np.array_equal(reduce_with(cn.is_site), exact))
        # A plan that marks a GEMM states the flagged contract over it.
        w = np.array([[1.0, -2.0], [0.5, 4.0]], np.float32)
        gemm = fx.Plan(fixtures.assemble(
            64, train=[(1, fx.FLAG_RELAXED, (0, fx.RODATA_BIT, 16, N),
                        (1, 2, 2))], rodata=w.tobytes()))
        self.assertEqual(cn.family_of(gemm), cn.FLAGGED_FAMILY)
        self.assertEqual(cn.flagged_sites(gemm), [cn.RELAXED_GEMM_SITE])

    def test_both_arms_hold_the_staged_slot_rule(self):
        # CR2 #143 N03: the two executors run loops of their own, and each
        # names the program and opcode of a write into the staged input
        # slot as the oracle's executor does (assemble(64) stages [64, 68);
        # this reduction writes [60, 68)).
        plan = fx.Plan(fixtures.assemble(
            64, train=[(10, 0, (0, 60, N, N), (1, 2, 0))]))
        for ex in (cn.LockstepExecutor(plan, 8), cn.RelaxedExecutor(plan, 8)):
            with self.subTest(executor=type(ex).__name__):
                with self.assertRaisesRegex(
                        fx.PlanError, r"an instruction of the train program "
                        r"writes the staged input slot \(opcode 10\)"):
                    ex.execute("train")


@unittest.skipIf(np is None, "NumPy not installed")
@unittest.skipUnless(fixtures.HAVE_CPP,
                     f"no built seeml tools under {fixtures.BUILD}")
class CertifyPlansTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="seeml-certify-test-")
        cls.dir = cls._tmp.name
        fixtures._write_models(cls.dir)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def compile(self, name, model, batch, *flags):
        out = os.path.join(self.dir, name)
        shutil.rmtree(out, ignore_errors=True)
        done = subprocess.run(
            [fixtures.COMPILER, "--source", os.path.join(self.dir, model),
             "--out", out, "--data-batch", str(batch), "--no-embed", *flags],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(done.returncode, 0, done.stdout)
        return out

    def test_certify_verify_pack_and_void(self):
        corpus = os.path.join(self.dir, "decoder_corpus.sds")
        pkg = self.compile("dec", "decoder.smf", 12, "--lr", "2e-3")
        status, log = run(cn, ["certify", pkg, "--corpus", corpus,
                               "--steps", "6", "--val-fraction", "0.25"])
        self.assertEqual(status, 0, log)
        cert_path = os.path.join(pkg, cn.CERT_FILE)
        with open(cert_path) as f:
            cert = json.load(f)
        self.assertEqual(cert["verdict"], "granted")
        self.assertEqual(cert["contract"]["sites"], [
            "attn.dp", "attn.fwd", "rms_norm.bwd", "rms_norm.fwd",
            "softmax_rows.bwd", "softmax_xent.fwd"])
        for stat in cert["evidence"]["sites"].values():
            self.assertGreater(stat["instances"], 0)
            self.assertLessEqual(stat["observed_rel"], stat["bound_rel"])
            self.assertLess(stat["observed_rel"], 1e-5)
        free = cert["evidence"]["free_run"]
        self.assertLess(free["loss_max_rel_dev"], 1e-4)
        self.assertTrue(free["gate_improved_reference"])
        self.assertTrue(free["gate_improved_relaxed"])

        self.assertEqual(run(cn, ["verify", cert_path, "--plan", pkg,
                                  "--corpus", corpus])[0], 0)
        # A measured run (here: the exact C++ runtime itself) is inside the
        # certified tolerances.
        diff = os.path.join(self.dir, "diff.json")
        self.assertEqual(run(fx, ["diff", os.path.join(pkg, cn.PLAN_FILE),
                                  "--corpus", corpus, "--probe",
                                  fixtures.PROBE, "--steps", "2", "--report",
                                  diff])[0], 0)
        self.assertEqual(run(cn, ["verify", cert_path, "--plan", pkg,
                                  "--observed", diff])[0], 0)
        wrong = os.path.join(self.dir, "class.sds")
        status, log = run(cn, ["verify", cert_path, "--plan", pkg,
                               "--corpus", wrong])
        self.assertEqual(status, 3)
        self.assertIn("different corpus", log)

        # Packaging beside a valid certificate records it ...
        report = os.path.join(self.dir, "pack.json")
        self.assertEqual(run(pack_update, [pkg, "--report", report])[0], 0)
        with open(report) as f:
            self.assertEqual(json.load(f)["numerics_certificate"]["family"],
                             cn.FAMILY)
        # ... and a recompile voids it, loudly, at verify and at pack time.
        kept = os.path.join(self.dir, "kept.json")
        shutil.copy(cert_path, kept)
        pkg = self.compile("dec", "decoder.smf", 12, "--lr", "3e-3")
        shutil.copy(kept, os.path.join(pkg, cn.CERT_FILE))
        status, log = run(cn, ["verify", kept, "--plan", pkg])
        self.assertEqual(status, 3)
        self.assertIn("different plan", log)
        status, log = run(pack_update, [pkg])
        self.assertEqual(status, 1)
        self.assertIn("does not vouch for this plan", log)

    def test_a_cpu_scoped_certificate_models_the_cpu_and_builds_its_scope(self):
        # --scope cpu (2026-12-11): the CPU's relaxed GEMMs (Accelerate's
        # f32 SGEMM) round no input, so the relaxed arm reorders the f32
        # sums and no more; the contract and the attestation say "cpu",
        # build.sh reads the scope from the certificate and compiles it
        # beside the seal, and a line that drops it builds nothing.
        corpus = os.path.join(self.dir, "class.sds")
        pkg = self.compile("mlp_relaxed_cpu", "mlp.smf", 8,
                           "--precision", "certified-bf16")
        plan_path = os.path.join(pkg, cn.PLAN_FILE)
        status, log = run(cn, ["certify", pkg, "--corpus", corpus,
                               "--steps", "4", "--scope", "cpu"])
        self.assertEqual(status, 0, log)  # the default loss line, 1e-3
        self.assertIn("scope cpu", log)
        cert_path = os.path.join(pkg, cn.CERT_FILE)
        with open(cert_path) as f:
            cert = json.load(f)
        self.assertEqual(cert["contract"]["scope"], cn.CPU_SCOPE)
        self.assertEqual(cert["tolerances"]["relaxed_gemm_rel"], 2.0 ** -7)
        site = cert["evidence"]["sites"][cn.RELAXED_GEMM_SITE]
        self.assertLess(site["observed_rel"], 1e-5)  # f32 reordering only
        self.assertLessEqual(site["observed_rel"], site["bound_rel"])
        with open(cert_path) as f:
            self.assertIn(cn.CPU_SCOPE_TOKEN, f.read())  # what build.sh reads
        attest_path = os.path.join(pkg, cn.ATTESTATION_FILE)
        with open(attest_path) as f:
            attested = f.read()
        self.assertTrue(attested.endswith(cn.ATTESTATION_SCOPE_SUFFIX + "\n"))
        self.assertEqual(attested,
                         cn.attestation_line(cert_path, plan_path) + "\n")
        status, log = run(cn, ["verify", cert_path, "--plan", pkg])
        self.assertEqual(status, 0, log)

        # build.sh, its compiler a logger: the scope reaches the runner's
        # compile line beside the seal.
        cxx_log = os.path.join(self.dir, "cxx_cpu_scope.log")
        logger = os.path.join(self.dir, "cxx_logger.sh")
        with open(logger, "w") as f:
            f.write(f'#!/bin/sh\necho "$*" >> "{cxx_log}"\n')
        os.chmod(logger, 0o755)

        def build_sh():
            if os.path.exists(cxx_log):
                os.unlink(cxx_log)
            return subprocess.run(["sh", "build.sh"], cwd=pkg,
                                  env=dict(os.environ, CXX=logger),
                                  capture_output=True, text=True)
        done = build_sh()
        self.assertEqual(done.returncode, 0, done.stderr)
        with open(cxx_log) as f:
            main_line = [ln for ln in f if "update_main.cc" in ln][0]
        self.assertIn(f"-DSEEML_CERTIFIED_PLAN_HASH=0x"
                      f"{fx.Plan.load(plan_path).plan_hash:016x}ull", main_line)
        self.assertIn("-DSEEML_CERTIFIED_SCOPE_CPU=1", main_line)
        # The line without its scope is another line: no build, never a
        # runner that would run the plan relaxed on every backend.
        with open(attest_path, "w") as f:
            f.write(attested.replace(cn.ATTESTATION_SCOPE_SUFFIX, ""))
        done = build_sh()
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn("does not attest", done.stderr)
        with open(attest_path, "w") as f:
            f.write(attested)
        self.assertEqual(build_sh().returncode, 0)
        # A build.sh from before the scope cannot carry it: the packer
        # refuses it rather than build a runner of every backend.
        script_path = os.path.join(pkg, "build.sh")
        with open(script_path) as f:
            script = f.read()
        with open(script_path, "w") as f:
            f.write(script.replace("-DSEEML_CERTIFIED_SCOPE_CPU=1", ""))
        status, log = run(pack_update, [pkg])
        self.assertEqual(status, 1, log)
        self.assertIn("does not compile a scope", log)
        with open(script_path, "w") as f:
            f.write(script)
        status, log = run(pack_update, [pkg])
        self.assertEqual(status, 0, log)

        # Scope is checked like the family: an unknown one is no contract.
        other = json.loads(json.dumps(cert))
        other["contract"]["scope"] = "gpu"
        self.assertTrue(any("unknown contract scope" in p for p in
                            cn.check_certificate(edited(other), plan_path)))
        # ... and an observed run is of the CPU's kernels or of nothing.
        problems = cn.check_observed(cert, {
            "rtol": 1e-3, "plan_sha256": cert["plan"]["sha256"],
            "cpp_backend": "metal", "cpp_relaxed_executed": 1})
        self.assertTrue(any("covers the cpu backend only" in p
                            for p in problems), problems)
        problems = cn.check_observed(cert, {
            "rtol": 1e-3, "plan_sha256": cert["plan"]["sha256"],
            "cpp_backend": "cpu", "cpp_relaxed_executed": 1})
        self.assertFalse(any("covers the cpu backend only" in p
                             for p in problems), problems)

    def test_a_relaxed_plan_is_packaged_only_beside_its_certificate(self):
        # --precision certified-bf16 (v18): the packer refuses the plan bare,
        # the certifier prices the gemm.relaxed site (bf16 input rounding,
        # observed inside 2^-7 and its own bound), and the packer then
        # accepts it — but not an older certificate that never saw the site.
        corpus = os.path.join(self.dir, "class.sds")
        pkg = self.compile("mlp_relaxed", "mlp.smf", 8,
                           "--precision", "certified-bf16")
        plan = fx.Plan.load(os.path.join(pkg, cn.PLAN_FILE))
        self.assertGreater(plan.relaxed_gemms, 0)
        status, log = run(pack_update, [pkg])
        self.assertEqual(status, 1)
        self.assertIn("relaxed instruction", log)
        self.assertIn("no numerics certificate", log)
        # N17: neither the compiler's --build nor the package's own
        # build.sh links an uncertified relaxed plan — the script refuses
        # before compiling anything, so CXX=true drives it in milliseconds.
        done = subprocess.run(
            [fixtures.COMPILER, "--source", os.path.join(self.dir, "mlp.smf"),
             "--out", os.path.join(self.dir, "mlp_relaxed_build"),
             "--data-batch", "8", "--precision", "certified-bf16",
             "--build"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("--build cannot certify", done.stdout)

        def build_sh():
            return subprocess.run(["sh", "build.sh"], cwd=pkg,
                                  env=dict(os.environ, CXX="true"),
                                  capture_output=True, text=True)

        done = build_sh()
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn("no numerics_certificate.json", done.stderr)
        # A relaxed plan states the flagged contract (F2 #130): its loss
        # default is 1e-3, F2's acceptance line. On this toy MLP, four
        # steps of bf16 input rounding move the training loss further than
        # that, so the default refuses and the run states its own.
        status, log = run(cn, ["certify", pkg, "--corpus", corpus,
                               "--steps", "4"])
        self.assertEqual(status, 3)
        self.assertIn("loss_max_rel_dev", log)
        self.assertIn("exceeds 1.0e-03", log)
        self.assertIn(f"contract {cn.FLAGGED_FAMILY} over 1 enforced site",
                      log)
        # A refusal is written, and has no attestation (F2 #206): the
        # package's build.sh, which trusts that one line, cannot build
        # beside it — whatever the document says inside.
        cert_path = os.path.join(pkg, cn.CERT_FILE)
        attest_path = os.path.join(pkg, cn.ATTESTATION_FILE)
        self.assertTrue(os.path.exists(cert_path))
        self.assertFalse(os.path.exists(attest_path))
        done = build_sh()
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn("no numerics_certificate.attest", done.stderr)
        # That refusal with "granted" written over it and the digest
        # recomputed is still a refusal — its evidence is: verify and the
        # packer refuse it, and no attestation is written to build on.
        with open(cert_path, "rb") as f:
            refusal = f.read()
        flipped = edited(json.loads(refusal), verdict="granted", reasons=[])
        fx.write_report(cert_path, flipped)
        status, log = run(cn, ["verify", cert_path, "--plan", pkg])
        self.assertEqual(status, 3, log)
        self.assertIn("says granted and its own evidence does not: "
                      "loss_max_rel_dev", log)
        status, log = run(pack_update, [pkg])
        self.assertEqual(status, 1, log)
        self.assertIn("says granted and its own evidence does not", log)
        self.assertFalse(os.path.exists(attest_path))
        self.assertEqual(build_sh().returncode, 1)
        with open(cert_path, "wb") as f:
            f.write(refusal)
        # The issue's second hole: tolerances of 1e30 over one step were
        # "granted". One step is a bad command line; a tolerance above its
        # ceiling is refused before anything is measured, no certificate
        # is written, and the refusal already there is left as it was.
        with open(cert_path, "rb") as f:
            refusal = f.read()
        loose = ["--max-site-error", "1e30", "--max-relaxed-gemm-error",
                 "1e30", "--max-loss-deviation", "1e30"]
        status, log = run(cn, ["certify", pkg, "--corpus", corpus,
                               "--steps", "1", *loose])
        self.assertEqual(status, 2, log)
        self.assertIn("--steps must be at least 2", log)
        status, log = run(cn, ["certify", pkg, "--corpus", corpus,
                               "--steps", "4", *loose])
        self.assertEqual(status, 3, log)
        for key, ceiling in (("site_rel", "1.0e-04"),
                             ("relaxed_gemm_rel", "7.8e-03"),
                             ("loss_rel", "1.0e-02")):
            self.assertIn(f"REFUSED tolerance {key} 1.0e+30 is looser than "
                          f"its ceiling {ceiling}", log)
        self.assertIn("refused — no certificate written", log)
        self.assertNotIn("granted", log)
        with open(cert_path, "rb") as f:
            self.assertEqual(f.read(), refusal)
        self.assertFalse(os.path.exists(attest_path))
        # One above its ceiling is enough, whichever it is.
        for flag in ("--max-site-error=2e-4", "--max-loss-deviation=2e-2",
                     "--max-relaxed-gemm-error=1e-2"):
            status, log = run(cn, ["certify", pkg, "--corpus", corpus,
                                   "--steps", "4", flag])
            self.assertEqual(status, 3, log)
            self.assertIn("is looser than its ceiling", log)
        # Only the flagged instructions are enforced: an absurd tolerance on
        # the reduction sites, which every backend runs exact, refuses
        # nothing under this contract.
        status, log = run(cn, ["certify", pkg, "--corpus", corpus,
                               "--steps", "4", "--max-loss-deviation", "1e-2",
                               "--max-site-error", "1e-12"])
        self.assertEqual(status, 0, log)
        self.assertIn("evidence only", log)
        status, log = run(cn, ["certify", pkg, "--corpus", corpus,
                               "--steps", "4", "--max-loss-deviation", "1e-2"])
        self.assertEqual(status, 0, log)
        with open(os.path.join(pkg, cn.CERT_FILE)) as f:
            cert = json.load(f)
        self.assertEqual(cert["verdict"], "granted")
        # Granted — at the loss ceiling, 1e-2 — and attested: the one line
        # for exactly this plan and exactly this certificate file.
        self.assertIn(f"attested — wrote {attest_path}", log)
        with open(attest_path) as f:
            attested = f.read()
        self.assertEqual(attested, cn.attestation_line(
            cert_path, os.path.join(pkg, cn.PLAN_FILE)) + "\n")
        self.assertIn(f"plan-seal={plan.plan_hash:016x} ", attested)
        self.assertIn(f"plan-sha256={cert['plan']['sha256']} ", attested)
        self.assertEqual(cert["contract"]["family"], cn.FLAGGED_FAMILY)
        self.assertEqual(cert["contract"]["sites"], [cn.RELAXED_GEMM_SITE])
        self.assertGreater(len(cert["evidence"]["sites"]), 1)  # all measured
        self.assertEqual(cert["plan"]["relaxed_gemms"], plan.relaxed_gemms)
        site = cert["evidence"]["sites"][cn.RELAXED_GEMM_SITE]
        self.assertEqual(site["instances"], plan.relaxed_gemms * 4)
        self.assertGreater(site["observed_rel"], 1e-5)   # a real rounding
        self.assertLessEqual(site["observed_rel"], site["bound_rel"])
        self.assertLess(site["observed_rel"], 2.0 ** -7)
        self.assertEqual(cert["tolerances"]["relaxed_gemm_rel"], 2.0 ** -7)
        # ... broken down per opcode: the forward (NN) and the dX backward
        # (NT) products through the frozen weight.
        self.assertEqual(set(site["by_opcode"]), {"gemm.nn", "gemm.nt"})
        self.assertEqual(max(site["by_opcode"].values()), site["observed_rel"])
        report = os.path.join(self.dir, "pack_relaxed.json")
        status, log = run(pack_update, [pkg, "--report", report])
        self.assertEqual(status, 0, log)
        # The certificate was granted at a loss tolerance looser than its
        # contract's default (1e-2 against the flagged family's 1e-3): the
        # packer says so where the binary is built, and its report carries
        # the whole contract.
        self.assertIn("NOTE numerics certificate: loss_rel 1.0e-02 is looser "
                      "than the certify default 1.0e-03", log)
        with open(report) as f:
            packed = json.load(f)
        self.assertEqual(packed["relaxed_gemms"], plan.relaxed_gemms)
        self.assertEqual(packed["numerics_certificate"]["tolerances"],
                         cert["tolerances"])
        self.assertEqual(packed["numerics_certificate"]["evidence_steps"], 4)
        self.assertEqual(
            [n.split()[0] for n in
             packed["numerics_certificate"]["looser_than_defaults"]],
            ["loss_rel"])
        self.assertEqual(packed["numerics_certificate"]["attestation"],
                         attest_path)
        self.assertEqual(
            packed["numerics_certificate"]["certified_plan_seal"],
            f"{plan.plan_hash:016x}")
        with open(attest_path) as f:
            self.assertEqual(f.read(), attested)  # the packer's is the same
        # Packed beside its certificate, the script gets past the gate —
        # and compiles the plan's seal into the runner, on the one unit
        # that loads the plan (F2 #206). CXX is a logger here.
        cxx = os.path.join(self.dir, "cxx.sh")
        cxx_log = os.path.join(self.dir, "cxx.log")
        with open(cxx, "w") as f:
            f.write(f'#!/bin/sh\necho "$*" >> "{cxx_log}"\n')
        os.chmod(cxx, 0o755)
        done = subprocess.run(["sh", "build.sh"], cwd=pkg,
                              env=dict(os.environ, CXX=cxx),
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        with open(cxx_log) as f:
            compiles = f.read().splitlines()
        define = f"-DSEEML_CERTIFIED_PLAN_HASH=0x{plan.plan_hash:016x}ull"
        self.assertEqual([define in line for line in compiles],
                         ["-c update_main.cc " in line for line in compiles])
        self.assertEqual(sum(define in line for line in compiles), 1)
        # A refused certificate, a document that nests a granted one, or
        # one for other plan bytes stops it again — the JSON is another
        # file than the one attested, whatever it says. (Before F2 #206
        # the gate was two greps: the nested document below built.)
        self.assertEqual(build_sh().returncode, 0)
        with open(cert_path) as f:
            text = f.read()
        nested = json.dumps({
            "verdict": "refused", "plan": {"sha256": cert["plan"]["sha256"]},
            "evidence": {"earlier": json.loads(text)}}, indent=2)
        self.assertIn('"verdict": "granted"', nested)
        self.assertIn(f'"sha256": "{cert["plan"]["sha256"]}"', nested)
        for other in (text.replace('"verdict": "granted"',
                                   '"verdict": "refused"'),
                      nested,
                      text.replace(cert["plan"]["sha256"], "0" * 64)):
            with open(cert_path, "w") as f:
                f.write(other)
            done = build_sh()
            self.assertEqual(done.returncode, 1, done.stderr)
            self.assertIn("does not attest", done.stderr)
        with open(cert_path, "w") as f:
            f.write(text)
        self.assertEqual(build_sh().returncode, 0)
        # The attestation for another plan, or a line that is not the
        # whole file.
        for other in (attested.replace(f"{plan.plan_hash:016x}", "0" * 16),
                      attested.replace(cert["plan"]["sha256"], "0" * 64),
                      "seeml-numerics-certificate v1 refused\n" + attested,
                      attested + attested, ""):
            with open(attest_path, "w") as f:
                f.write(other)
            done = build_sh()
            self.assertEqual(done.returncode, 1, done.stderr)
            self.assertIn("does not attest", done.stderr)
        with open(attest_path, "w") as f:
            f.write(attested)
        self.assertEqual(build_sh().returncode, 0)
        # The issue's certificate, forged as the old certifier wrote it
        # (1e30 tolerances, a fresh digest): verify refuses it, the packer
        # refuses it — it printed NOTE lines before — and takes the
        # attestation away, so build.sh refuses it too.
        forged = json.loads(text)
        forged["tolerances"] = {key: 1e30 for key in forged["tolerances"]}
        forged["evidence"]["steps"] = 1
        forged["digest"] = cn.self_digest(forged)
        fx.write_report(cert_path, forged)
        status, log = run(cn, ["verify", cert_path, "--plan", pkg])
        self.assertEqual(status, 3, log)
        self.assertEqual(log.count("is looser than its ceiling"), 3)
        self.assertIn("below the floor of 2", log)
        status, log = run(pack_update, [pkg])
        self.assertEqual(status, 1, log)
        self.assertIn("does not vouch for this plan", log)
        self.assertIn("tolerance loss_rel 1.0e+30 is looser than its "
                      "ceiling 1.0e-02", log)
        self.assertNotIn("NOTE", log)
        self.assertFalse(os.path.exists(attest_path))
        done = build_sh()
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn("no numerics_certificate.attest", done.stderr)
        # The real certificate again: the packer re-attests it.
        with open(cert_path, "w") as f:
            f.write(text)
        self.assertEqual(run(pack_update, [pkg])[0], 0)
        with open(attest_path) as f:
            self.assertEqual(f.read(), attested)
        self.assertEqual(build_sh().returncode, 0)
        # A relaxed plan beside a build.sh without the device-side gate —
        # an exact plan's script, or one from an emitter before F2 #206 —
        # is not packed: its runner would carry no certified seal.
        script_path = os.path.join(pkg, "build.sh")
        with open(script_path) as f:
            script = f.read()
        self.assertIn(pack_update.CERTIFIED_HASH_DEFINE, script)
        with open(script_path, "w") as f:
            f.write(script.replace(" $CERT_FLAGS", "").replace(
                'CERT_FLAGS="' + pack_update.CERTIFIED_HASH_DEFINE + '"\n',
                ""))
        status, log = run(pack_update, [pkg])
        self.assertEqual(status, 1, log)
        self.assertIn("does not build the device-side certificate gate", log)
        with open(script_path, "w") as f:
            f.write(script)
        self.assertEqual(run(pack_update, [pkg])[0], 0)
        # F72 / F42: a measured run keys its relaxed GEMMs under the
        # certificate's site name, names the plan it measured, and says how
        # many of those GEMMs the C++ backend ran on a relaxed kernel. On a
        # SEEML_ACCELERATE build of the probe every one of them runs on
        # SGEMM — the site measures SGEMM's f32 round-off against the exact
        # reference, far inside 2^-7 — and the certificate verifies; on the
        # reference build none does, the diff is exact against exact, and
        # verify refuses it: exact-vs-exact vouches for nothing.
        diff = os.path.join(self.dir, "diff_relaxed.json")
        self.assertEqual(run(fx, ["diff", os.path.join(pkg, cn.PLAN_FILE),
                                  "--corpus", corpus, "--probe",
                                  fixtures.PROBE, "--steps", "1",
                                  "--report", diff])[0], 0)
        with open(diff) as f:
            observed = json.load(f)
        self.assertIn(cn.RELAXED_GEMM_SITE, observed["opcodes"])
        site_stat = observed["opcodes"][cn.RELAXED_GEMM_SITE]
        self.assertLess(site_stat["worst_rel"], 1e-5)
        self.assertEqual(observed["plan_sha256"], cert["plan"]["sha256"])
        self.assertEqual(observed["plan_hash"], cert["plan"]["plan_hash"])
        self.assertEqual(observed["relaxed_instructions"], plan.relaxed_gemms)
        executed = observed["cpp_relaxed_executed"]
        self.assertIn(executed, (0, plan.relaxed_gemms))
        self.assertEqual(site_stat["cpp_relaxed_executed"], executed)
        status, log = run(cn, ["verify", cert_path, "--plan", pkg,
                               "--observed", diff])
        if executed:
            self.assertEqual(status, 0, log)
        else:
            self.assertEqual(status, 3, log)
            self.assertIn("on the exact kernels", log)
        # Both refusals, whatever this build ran: a report whose C++ arm
        # took the permission nowhere, and one whose reference arm modelled
        # the rounding too.

        def rewrite(**over):
            with open(diff) as f:
                r = json.load(f)
            r.update(over)
            with open(diff, "w") as f:
                json.dump(r, f)

        rewrite(cpp_relaxed_executed=0)
        status, log = run(cn, ["verify", cert_path, "--plan", pkg,
                               "--observed", diff])
        self.assertEqual(status, 3)
        self.assertIn(f"{plan.relaxed_gemms} relaxed instruction(s) on the exact "
                      "kernels", log)
        rewrite(cpp_relaxed_executed=max(executed, 1), relaxed_modelled=True)
        status, log = run(cn, ["verify", cert_path, "--plan", pkg,
                               "--observed", diff])
        self.assertEqual(status, 3)
        self.assertIn("modelled the relaxed rounding", log)
        rewrite(cpp_relaxed_executed=max(executed, 1), relaxed_modelled=False)
        self.assertEqual(run(cn, ["verify", cert_path, "--plan", pkg,
                                  "--observed", diff])[0], 0)
        # A certificate over the exact plan does not cover the relaxed one.
        exact = self.compile("mlp_exact", "mlp.smf", 8)
        self.assertEqual(run(cn, ["certify", exact, "--corpus", corpus,
                                  "--steps", "4"])[0], 0)
        with open(os.path.join(exact, cn.CERT_FILE)) as f:
            other = json.load(f)
        other["plan"]["sha256"] = cert["plan"]["sha256"]
        other["digest"] = cn.self_digest(other)
        problems = cn.check_certificate(other, os.path.join(pkg, cn.PLAN_FILE))
        self.assertTrue(any("does not cover" in p for p in problems), problems)
        # And the exact plan's train program is the relaxed one's, minus
        # the bit: the format change is inert on the reference backend.
        a = fx.Plan.load(os.path.join(exact, cn.PLAN_FILE))
        for x, y in zip(a.sections["train"], plan.sections["train"]):
            self.assertEqual(x.opcode, y.opcode)
            self.assertEqual(x.flags, y.flags & ~fx.FLAG_RELAXED)
            self.assertEqual(x.src, y.src)

    def test_a_relaxed_masked_tiled_plan_certifies_the_masked_forward(self):
        # Plan v26 (#191 step 2): with the segment mask the tiled forward is
        # kAttnFwdTiledSeg, relaxed as the plain one is — and its own site,
        # attn.fwd.tiled.seg: the certifier prices it, the contract names it,
        # and a certificate that priced the unmasked forward instead does
        # not vouch for the plan.
        corpus = os.path.join(self.dir, "segdec", "corpus.sds")
        pkg = self.compile("dec_relaxed_tiled_seg",
                           os.path.join("segdec", "decoder.smf"), 12,
                           "--precision", "certified-bf16",
                           "--attention", "tiled", "--segment-mask", "on",
                           "--lora-rank", "4")
        plan = fx.Plan.load(os.path.join(pkg, cn.PLAN_FILE))
        self.assertGreater(plan.relaxed_instructions, plan.relaxed_gemms)
        attention = ["attn.dk.tiled", "attn.dq.tiled", "attn.dv.tiled",
                     "attn.fwd.tiled.seg"]
        self.assertEqual(cn.flagged_sites(plan),
                         attention + [cn.RELAXED_GEMM_SITE])
        status, log = run(cn, ["certify", pkg, "--corpus", corpus,
                               "--steps", "4", "--val-fraction", "0.25",
                               "--max-loss-deviation", "1e-2"])
        self.assertEqual(status, 0, log)
        with open(os.path.join(pkg, cn.CERT_FILE)) as f:
            cert = json.load(f)
        self.assertEqual(cert["contract"]["sites"],
                         attention + [cn.RELAXED_GEMM_SITE])
        site = cert["evidence"]["sites"]["attn.fwd.tiled.seg"]
        self.assertGreater(site["instances"], 0)
        self.assertLessEqual(site["observed_rel"], site["bound_rel"])
        self.assertEqual(cn.check_certificate(
            cert, os.path.join(pkg, cn.PLAN_FILE)), [])
        # A certificate naming the unmasked forward's site in its place.
        swapped = json.loads(json.dumps(cert))
        swapped["contract"]["sites"] = [
            "attn.fwd.tiled" if s == "attn.fwd.tiled.seg" else s
            for s in cert["contract"]["sites"]]
        self.assertTrue(any("attn.fwd.tiled.seg" in problem
                            for problem in cn.check_certificate(
                                swapped, os.path.join(pkg, cn.PLAN_FILE))))

    def test_a_relaxed_tiled_attention_plan_certifies_its_attention_sites(self):
        # Plan v20 (F3 #131): certified precision with tiled attention marks
        # the four tiled opcodes of training kFlagRelaxed beside the frozen
        # GEMMs. The flagged contract then enforces exactly those sites —
        # gemm.relaxed and each attn.*.tiled, which the certifier prices
        # for any summation order — and a certificate that left one of them
        # out does not vouch for the plan.
        corpus = os.path.join(self.dir, "decoder_corpus.sds")
        pkg = self.compile("dec_relaxed_tiled", "decoder.smf", 12,
                           "--precision", "certified-bf16",
                           "--attention", "tiled")
        plan = fx.Plan.load(os.path.join(pkg, cn.PLAN_FILE))
        # A plan without 8-bit moments is written at v26 (#192).
        self.assertEqual(plan.version,
                         fx.formats.SEEU_INT8_MOMENTS_VERSION - 1)
        self.assertGreater(plan.relaxed_instructions, plan.relaxed_gemms)
        attention = ["attn.dk.tiled", "attn.dq.tiled", "attn.dv.tiled",
                     "attn.fwd.tiled"]
        self.assertEqual(cn.flagged_sites(plan),
                         attention + [cn.RELAXED_GEMM_SITE])
        status, log = run(cn, ["certify", pkg, "--corpus", corpus,
                               "--steps", "4", "--val-fraction", "0.25",
                               "--max-loss-deviation", "1e-2"])
        self.assertEqual(status, 0, log)
        # Each site line names its worst instruction; only the relaxed
        # GEMM's carries extents (an attention instruction's out words are
        # packed geometry and references, not M, N and K).
        self.assertRegex(log, r"gemm\.relaxed .*\(worst: train program "
                              r"instruction \d+ at step [1-4], gemm\.\S+ "
                              r"\d+x\d+x\d+\)\n")
        self.assertRegex(log, r"attn\.dk\.tiled .*\(worst: train program "
                              r"instruction \d+ at step [1-4], "
                              r"attn\.dk\.tiled\)\n")
        with open(os.path.join(pkg, cn.CERT_FILE)) as f:
            cert = json.load(f)
        self.assertEqual(cert["contract"]["family"], cn.FLAGGED_FAMILY)
        self.assertEqual(cert["contract"]["sites"],
                         attention + [cn.RELAXED_GEMM_SITE])
        for name in attention:
            site = cert["evidence"]["sites"][name]
            self.assertGreater(site["instances"], 0)
            self.assertLessEqual(site["observed_rel"], site["bound_rel"])
        self.assertEqual(cn.check_certificate(
            cert, os.path.join(pkg, cn.PLAN_FILE)), [])
        short = dict(cert, contract=dict(cert["contract"], sites=[
            s for s in cert["contract"]["sites"] if s != "attn.fwd.tiled"]))
        short["digest"] = cn.self_digest(short)
        problems = cn.check_certificate(short, os.path.join(pkg, cn.PLAN_FILE))
        self.assertTrue(any("attn.fwd.tiled site the certificate does not "
                            "cover" in p for p in problems), problems)
        # The packer accepts the plan beside its certificate.
        self.assertEqual(run(pack_update, [pkg])[0], 0)
        # A measured run verifies the certificate on either backend, each
        # taking the permission where it chooses to: every certified site
        # was compared, and at least one relaxed instruction ran relaxed.
        # The CPU keeps the tiled attention on its exact kernels (and, on
        # a build without Accelerate, the GEMMs too: exact against exact,
        # which vouches for nothing).
        for backend in ("cpu", "metal"):
            with self.subTest(backend=backend):
                diff = os.path.join(self.dir, f"diff_tiled_{backend}.json")
                status, log = run(fx, [
                    "diff", os.path.join(pkg, cn.PLAN_FILE), "--corpus",
                    corpus, "--probe", fixtures.PROBE, "--steps", "1",
                    "--cpp-backend", backend, "--report", diff])
                if backend == "metal" and status != 0 and (
                        sys.platform != "darwin" or
                        "no Metal device" in log or
                        "Metal backend is not built" in log):
                    self.skipTest("no Metal device: " + log.strip()[-200:])
                self.assertEqual(status, 0, log)
                with open(diff) as f:
                    observed = json.load(f)
                for name in cert["contract"]["sites"]:
                    self.assertGreater(observed["opcodes"][name]["extents"],
                                       0)
                if backend == "cpu":
                    for name in attention:
                        self.assertEqual(observed["opcodes"][name][
                            "cpp_relaxed_executed"], 0)
                status, log = run(cn, [
                    "verify", os.path.join(pkg, cn.CERT_FILE), "--plan",
                    pkg, "--observed", diff])
                if observed["cpp_relaxed_executed"]:
                    self.assertEqual(status, 0, log)
                else:
                    self.assertEqual(status, 3, log)
                    self.assertIn("on the exact kernels", log)

    def test_a_tolerance_the_plan_cannot_meet_is_a_refusal(self):
        pkg = self.compile("mlp", "mlp.smf", 8, "--clip-norm", "0.5")
        status, log = run(cn, ["certify", pkg, "--corpus",
                               os.path.join(self.dir, "class.sds"),
                               "--steps", "4", "--max-site-error", "1e-12"])
        self.assertEqual(status, 3, log)
        with open(os.path.join(pkg, cn.CERT_FILE)) as f:
            cert = json.load(f)
        self.assertEqual(cert["verdict"], "refused")
        self.assertTrue(any("exceeds 1.0e-12" in r for r in cert["reasons"]))
        self.assertEqual(run(cn, ["verify", os.path.join(pkg, cn.CERT_FILE),
                                  "--plan", pkg])[0], 3)
        status, log = run(pack_update, [pkg])  # a refusal packs nothing
        self.assertEqual(status, 1)
        self.assertIn("refusal", log)

    def test_every_loss_and_norm_family_certifies(self):
        for name, model, corpus, batch, flags in fixtures.MATRIX:
            if name not in ("mlp_mse_sgd", "mlp_xent_kl", "mlp_accum"):
                continue
            flags = [os.path.join(self.dir, f) if f.endswith(".smf") else f
                     for f in flags]
            pkg = self.compile(name, model, batch, *flags)
            with self.subTest(plan=name):
                status, log = run(cn, ["certify", pkg, "--corpus",
                                       os.path.join(self.dir, corpus),
                                       "--steps", "5"])
                self.assertEqual(status, 0, log)


    def test_the_masked_forward_and_the_global_clip_are_certified_sites(self):
        # Opcodes 56 and 53 reduce in float64 as attn.fwd and clip.norm do:
        # the certificate of a segment-mask or global-clip plan prices them.
        for name, model, corpus, batch, flags, site, extra in (
                ("dec_segment", os.path.join("segdec", "decoder.smf"),
                 os.path.join("segdec", "corpus.sds"), 12,
                 ("--segment-mask", "on", "--attention", "cached",
                  "--lora-rank", "4"), "attn.fwd.seg",
                 ("--val-fraction", "0.25")),
                ("mlp_clip_global", "mlp.smf", "class.sds", 8,
                 ("--clip-mode", "global", "--clip-norm", "0.05"),
                 "sqnorm.accum", ())):
            with self.subTest(site=site):
                pkg = self.compile(name, model, batch, *flags)
                plan = fx.Plan.load(os.path.join(pkg, cn.PLAN_FILE))
                self.assertIn(site, plan.histogram())
                status, log = run(cn, ["certify", pkg, "--corpus",
                                       os.path.join(self.dir, corpus),
                                       "--steps", "3", *extra])
                self.assertEqual(status, 0, log)
                with open(os.path.join(pkg, cn.CERT_FILE)) as f:
                    cert = json.load(f)
                self.assertEqual(cert["verdict"], "granted")
                self.assertIn(site, cert["contract"]["sites"])
                stat = cert["evidence"]["sites"][site]
                self.assertGreater(stat["instances"], 0)
                self.assertGreater(stat["observed_rel"], 0.0)  # relaxed
                self.assertLessEqual(stat["observed_rel"], stat["bound_rel"])

    def test_the_8bit_moment_steps_fused_clip_is_a_certified_site(self):
        # #192 review: opcode 58 carries the fused clip as 18 does, so its
        # gradient norm is a site the certificate measures. It was missing
        # from FUSED_CLIP_SITES, and a clipped --moments int8 plan was
        # granted a certificate that never priced that reduction.
        for flags, site in (((), "adamw.step"),
                            (("--moments", "int8"), "adamw8.step")):
            with self.subTest(site=site):
                pkg = self.compile("clip8", "mlp.smf", 8, "--clip-norm",
                                   "0.5", *flags)
                status, log = run(cn, ["certify", pkg, "--corpus",
                                       os.path.join(self.dir, "class.sds"),
                                       "--steps", "4"])
                self.assertEqual(status, 0, log)
                with open(os.path.join(pkg, cn.CERT_FILE)) as f:
                    cert = json.load(f)
                self.assertIn(site, cert["contract"]["sites"])
                self.assertGreater(
                    cert["evidence"]["sites"][site]["instances"], 0)

if __name__ == "__main__":
    unittest.main()
