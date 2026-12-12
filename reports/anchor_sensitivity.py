"""Matched peak-ratio sweep with explicitly hypothetical budget allocations on a fixed device."""
import argparse
import csv
import json
import math
from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qwen_ratio_sim.budget import normalized_densities
from qwen_ratio_sim.cli import catalog
from qwen_ratio_sim.design import DEFAULT, build_cases
from qwen_ratio_sim.experiments import budget_for_rates
from qwen_ratio_sim.model import ResourceKind


PRIORS = {"equal": (1/3,1/3,1/3), "sfu_10pct": (.45,.45,.10), "sfu_5pct": (.475,.475,.05)}
WORKLOADS = ("service_prefill", "service_decode")
OUTPUT = ROOT/"results/qwen3.8-27b/anchor_sensitivity.csv"


def workloads():
    cfg = json.loads(DEFAULT.read_text())
    cfg.update(workloads={k: cfg["workloads"][k] for k in WORKLOADS}, include_mlp=[True], dtypes=["bf16"])
    return build_cases(cfg), catalog("hardware")[cfg["hardware"]]


def evaluate():
    cases,hardware = workloads()
    points = {(2**i,2**j) for i in range(5,18,2) for j in range(-1,12,2)} | {(5632,40),(256,8)}
    sampled = {p: {} for p in PRIORS}
    for step in (1., .5, .25, None):
        centers = set()
        for prior_name, prior in PRIORS.items():
            previous = sampled[prior_name]
            for rates in sorted(points - previous.keys()):
                result = {}
                for name,(base,work,_) in cases.items():
                    hw = replace(base,kappa=normalized_densities(hardware,"bf16",prior))
                    design = budget_for_rates(hw, (*rates,1))
                    result[name+"_ticks"] = work.evaluate(design)["makespan"]
                result.update({"share_"+k.value: design.budget_shares[k] for k in ResourceKind})
                previous[rates] = result
            for name in WORKLOADS:
                winner = min(previous,key=lambda r:previous[r][name+"_ticks"])
                centers.add(winner)
                for v in previous.values():
                    v[name+"_relative"] = v[name+"_ticks"] / previous[winner][name+"_ticks"]
            for v in previous.values():
                v["max_relative"] = max(v[n+"_relative"] for n in WORKLOADS)
            centers.add(min(previous,key=lambda r:previous[r]["max_relative"]))
        if step:
            points = {(round(t*2**(dt*step),8),round(c*2**(dc*step),8)) for t,c in centers
                      for dt in (-1,0,1) for dc in (-1,0,1)}
    rows = []
    for name,data in sampled.items():
        best = min(data,key=lambda r:data[r]["max_relative"])
        for rates,v in sorted(data.items()):
            rows.append(dict(prior=name,**{"anchor_"+k:share for k,share in zip(("tc","cuda","sfu"),PRIORS[name])},
                             ratio_tc=rates[0], ratio_cuda=rates[1],ratio_sfu=1, minimax=rates==best, **v))
    return rows


def verify(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    designs = set()
    cases, hardware = workloads()
    baseline = None
    for prior_name,prior in PRIORS.items():
        group = [r for r in rows if r["prior"]==prior_name]
        rates = {(float(r["ratio_tc"]),float(r["ratio_cuda"])) for r in group}
        assert len(rates)==len(group) and (5632,40) in rates and (256,8) in rates
        if designs:
            assert designs==rates
        designs = rates
        winner, = [r for r in group if r["minimax"]=="True"]
        assert float(winner["max_relative"])==min(float(r["max_relative"]) for r in group)
        anchor = next(r for r in group if (float(r["ratio_tc"]),float(r["ratio_cuda"]))==(256,8))
        anchored = [float(anchor[n+"_ticks"]) for n in WORKLOADS]
        if baseline:
            assert all(math.isclose(v,w,rel_tol=1e-9) for v,w in zip(anchored,baseline))
        baseline = anchored
        minima = [min(float(r[n+"_ticks"]) for r in group) for n in WORKLOADS]
        for row in (winner, anchor):
            for name, (base, workload, _) in cases.items():
                hw = replace(base, kappa=normalized_densities(hardware,"bf16",prior))
                point = budget_for_rates(hw,[float(row["ratio_"+k]) for k in ("tc","cuda","sfu")])
                assert math.isclose(workload.evaluate(point)["makespan"],float(row[name+"_ticks"]),rel_tol=1e-9)
        for r in group:
            assert [float(r["anchor_"+k]) for k in ("tc","cuda","sfu")] == list(prior)
            assert float(r["ratio_sfu"]) == 1.
            for i,n in enumerate(WORKLOADS):
                assert math.isclose(float(r[n+"_relative"]),float(r[n+"_ticks"])/minima[i])
            assert math.isclose(float(r["max_relative"]),max(float(r[n+"_relative"]) for n in WORKLOADS))
            shares = [float(r["share_"+k]) for k in ("tc","cuda","sfu")]
            assert math.isclose(sum(shares),1.)
            for i,k,peak in ((0,"tc",256),(1,"cuda",8)):
                assert math.isclose(float(r["ratio_"+k]),peak*(shares[i]/prior[i])/(shares[2]/prior[2]))
        print(prior_name, len(rates), *(winner[k] for k in ("ratio_tc","ratio_cuda","service_prefill_relative","service_decode_relative")))
    assert len(rows)==len(designs)*len(PRIORS)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    if not args.check:
        rows=evaluate()
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as d:
            target=Path(d)/"anchors.csv"
            with target.open("w",newline="") as f:
                writer=csv.DictWriter(f,rows[0].keys());writer.writeheader();writer.writerows(rows)
            verify(target)
            target.replace(args.output)
    else:
        verify(args.output)
