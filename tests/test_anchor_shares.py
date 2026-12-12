import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from qwen_ratio_sim.budget import anchor_shares, normalized_densities
from qwen_ratio_sim.cli import _parser, catalog, run
from qwen_ratio_sim.design import DEFAULT, build_cases, main as design_main


class AnchorBudgetTests(unittest.TestCase):
    def test_calibration_preserves_device_capacity_per_tick_at_reference_allocation(self):
        for name, hw in catalog("hardware").items():
            for dtype in hw["tc"]:
                with self.subTest(hardware=name, dtype=dtype):
                    expected = normalized_densities(hw, dtype)
                    for shares in ([.6, .35, .05], {"sfu":.1, "cuda":.2, "tc":.7}):
                        prior = anchor_shares(shares)
                        new = normalized_densities(hw, dtype, prior)
                        for k in prior:
                            self.assertAlmostEqual(new[k] * prior[k], expected[k] / 3)
        for invalid in ([], {"tc":.5, "cuda":.5}, [0,.5,.5], [.3,.3,.3],
                        [float("nan"),.2,.4], [True,.25,.5]):
            with self.assertRaises(ValueError):
                anchor_shares(invalid)

    def test_cli_keeps_anchor_and_experimental_allocation_distinct(self):
        def check(*args):
            out = StringIO()
            with redirect_stdout(out):
                run(_parser().parse_args(["--scope","qkv","--query-tokens","1",*args]))
            return json.loads(out.getvalue())

        prior = check("--anchor-shares",".6",".35",".05",
                      "--tc-share",".6","--cuda-share",".35","--sfu-share",".05")
        historical = check("--tc-share",str(1/3),"--cuda-share",str(1/3),"--sfu-share",str(1/3))
        self.assertEqual(prior["settings"]["anchor_shares"], {"tc":.6,"cuda":.35,"sfu":.05})
        for k in ("tc","cuda","sfu"):
            self.assertAlmostEqual(prior["minimum_makespan_point"]["capacity_"+k],
                                   historical["minimum_makespan_point"]["capacity_"+k])
        self.assertAlmostEqual(prior["minimum_makespan_point"]["makespan"],
                               historical["minimum_makespan_point"]["makespan"])
        trial = check("--anchor-shares",".6",".35",".05",
                      "--tc-share",".4","--cuda-share",".3","--sfu-share",".3")
        self.assertAlmostEqual(trial["minimum_makespan_point"]["ratio_tc"], 256*(.4/.6)/(.3/.05))
        self.assertAlmostEqual(trial["minimum_makespan_point"]["ratio_cuda"], 8*(.3/.35)/(.3/.05))

    def test_design_cli_override_persists_and_reference_can_be_set_independently(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = json.loads(DEFAULT.read_text())
            cfg.update(divisions=5,shortlist=1,refinements=0,dtypes=["bf16"],include_mlp=[True],
                       robust_names=["tiny"],seed_shares=[],slos={},
                       workloads={"tiny":{"mode":"prefill","query_tokens":2,"layers":1}},
                       reference=[.4,.3,.3], anchor_shares=[.7,.25,.05])
            inp, out = root / "spec.json", root / "results"
            inp.write_text(json.dumps(cfg))
            with redirect_stdout(StringIO()):
                design_main(["--config", str(inp), "--output-dir", str(out),
                             "--anchor-shares", ".6", ".35", ".05"])
            manifest = json.loads((out/"manifest.json").read_text())
            self.assertEqual(manifest["config"]["anchor_shares"],[.6,.35,.05])
            self.assertEqual(manifest["config"]["reference"],[.4,.3,.3])
            hw = catalog("hardware")["h100"]
            for k, value in normalized_densities(hw,"bf16",[.6,.35,.05]).items():
                self.assertAlmostEqual(manifest["scenarios"]["tiny"]["kappa_"+k],value)


class DesignConfigurationTests(unittest.TestCase):
    def test_compiled_workload_obeys_global_and_scenario_settings(self):
        cfg = json.loads(DEFAULT.read_text())
        cfg.update(dtypes=["bf16","fp16"],include_mlp=[True],
                   attention_impl="flash",special_function_units={"exp":"cuda"},issue_interval=.25,
                   resident_limit=2,workloads={"prefix":{"mode":"prefill","query_tokens":8,"past_tokens":32,
                                                        "layers":4,"attention_impl":"online",
                                                        "issue_interval":.5,"resident_limit":1},
                                              "stock":{"mode":"prefill","query_tokens":8,"layers":4}})
        cases = build_cases(cfg)
        hw, work, _ = cases["prefix"]
        self.assertEqual(hw.special_function_units["exp"],"cuda")
        self.assertEqual((hw.issue_interval,hw.resident_limit),(.5,1))
        self.assertIs(work,cases["prefix_fp16"][1])
        stock_hw, stock, _ = cases["stock"]
        self.assertIsNot(work,stock)
        self.assertEqual((stock_hw.issue_interval,stock_hw.resident_limit),(.25,2))
        def nodes(w):
            return [s for t in w.templates for s in t.graph]
        key = lambda s: s.gemm_metadata and s.gemm_metadata.attention_product=="qk"
        self.assertEqual(sum(n.gemm_metadata.useful_pairs for n in nodes(work) if key(n)),
                         24 * (32*8 + 8*9//2))
        self.assertEqual(sum(n.gemm_metadata.useful_pairs for n in nodes(stock) if key(n)),
                         24 * (8*9//2))
        final_exp=[s for s in nodes(work) if s.name.endswith("/final_exp")]
        self.assertTrue(final_exp)
        self.assertTrue(all(s.resource.value=="cuda" for s in final_exp))
        self.assertFalse(any(s.name.endswith("/final_exp") for s in nodes(stock)))
