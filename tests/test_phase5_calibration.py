import json
from pathlib import Path
import tempfile
import unittest

from qwen_ratio_sim.calibration import holdout_checks, load_calibration
from qwen_ratio_sim.model import ResourceKind


class CalibrationTests(unittest.TestCase):
    def test_equally_allocated_physical_units_and_dense_clock_domains(self):
        p = load_calibration("h100", "bf16")
        hw = p.resources()
        self.assertEqual(hw.capacity(ResourceKind.TC), 710000)
        self.assertAlmostEqual(p.peak_rates["tc"], 4096 * 132 * 1.83)
        self.assertAlmostEqual(hw.capacity(ResourceKind.SFU), 16 * 132 * 1.98)
        self.assertEqual(p.bandwidth_bytes_per_ns, 3042)
        self.assertEqual(p.resident_limit, 3)
        self.assertAlmostEqual(p.resources([.5,.25,.25]).capacity(ResourceKind.TC), 1065000)
        a = load_calibration("a100")
        self.assertEqual(a.resident_limit, 2)
        self.assertEqual(a.peak_rates["cuda"], 108 * 1.41 * 64)
        json.dumps(p.to_dict(), allow_nan=False)
        with self.assertRaises(ValueError):
            load_calibration("a100", "fp8")

    def test_nonuniform_cost_anchor_preserves_measured_and_peak_rates(self):
        from qwen_ratio_sim.physical import profile_row
        baseline = load_calibration("h100", "bf16")
        prior = (.60, .36, .04)
        for profile in (load_calibration(anchor_shares=prior),
                        load_calibration(overrides=dict(device="h100", dtype="bf16", source="cost scenario",
                                                        anchor_shares=prior))):
            self.assertEqual(profile.peak_rates, baseline.peak_rates)
            hw = profile.resources()
            actual = profile_row(profile, hw)
            for k, fraction in zip(ResourceKind, prior):
                self.assertAlmostEqual(hw.budget_shares[k], fraction)
                self.assertAlmostEqual(hw.capacity(k), baseline.reference_rates[k])
                self.assertAlmostEqual(actual["peak_ratio_"+k.value], baseline.peak_rates[k]/baseline.peak_rates["sfu"])
                self.assertAlmostEqual(hw.kappa[k], baseline.reference_rates[k]/fraction)
            self.assertAlmostEqual(profile.resources([.5,.4,.1]).capacity(ResourceKind.SFU),
                                   baseline.reference_rates["sfu"] * 2.5)
        with self.assertRaises(ValueError):
            load_calibration(overrides=dict(device="h100", dtype="bf16",source="incomplete",anchor_shares={"sfu":.04}))

    def test_holdout_disjoint_from_inputs(self):
        p = load_calibration("h100", "fp16")
        checks = holdout_checks(p)
        self.assertEqual({r["observed"] for r in checks}, {3089, 719.8})
        self.assertTrue(all(abs(r["relative_error"]) < .05 for r in checks))
        self.assertEqual(holdout_checks(load_calibration("a100"))[0]["observed"], 1758.82)

    def test_override_validated_and_attributed(self):
        base = dict(device="h100", dtype="bf16", source="test measurement", sync_ns=41)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "measured.json"
            path.write_text(json.dumps(dict(base, reference_rates={"sfu":987}, slots={"sfu":2})))
            p = load_calibration(overrides=path)
            self.assertEqual(p.sync_ns, 41)
            self.assertEqual(p.slots["sfu"], 2)
            self.assertEqual(p.resources().capacity(ResourceKind.SFU), 987)
            self.assertEqual(p.provenance["override"]["source"], "test measurement")
            self.assertEqual(p.provenance["profile"]["slots"]["sfu"], 4)
        for invalid in (dict(base, device="a100"), dict(base, source=" "), dict(base, foo=1),
                        dict(base, launch_ns=float("nan")), dict(base, resident_limit=1.5),
                        dict(base, reference_rates={"alu":12})):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                load_calibration(overrides=invalid)
