"""Controlled BF16 Phase 4 sensitivities at common physical hardware shares."""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qwen_ratio_sim.budget import normalized_densities
from qwen_ratio_sim.cli import catalog
from qwen_ratio_sim.design import DEFAULT, model_from_config
from qwen_ratio_sim.design_workload import compile_workload
from qwen_ratio_sim.experiments import throughput_ratio
from qwen_ratio_sim.model import AttentionShape, ResourceKind, ResourceModel, TileConfig
from qwen_ratio_sim.scheduler import simulate


OUTPUT = ROOT / "results/qwen3.8-27b/phase4"
POOLS = tuple(ResourceKind)
# The independently measured Phase 3 minimax is near 77/19/4%. Include the
# equal-budget reference and bracket the compromise on all three coordinates.
DESIGNS = [(1/3,1/3,1/3)] + [
    (tc/100, (100-tc-sfu)/100, sfu/100) for tc in (55,65,72,77,82,88,93) for sfu in (2,4,6)]
WORKLOADS = ("service_prefill", "decode_long")
VARIANTS = {"reference": (None,None,1)}
for pool in POOLS:
    for factor, label in ((.5,"half"),(2,"double")):
        VARIANTS[f"{pool.value}_kappa_{label}"] = ("kappa",pool,factor)
    VARIANTS[f"{pool.value}_slots_double"] = ("slots",pool,2)
for size in (8,32):
    VARIANTS[f"tc_m_{size}"] = ("tiles","tc_m",size)
for size in (8,32):
    VARIANTS[f"query_block_{size}"] = ("tiles","attention_q",size)
for size in (16,32,128):
    VARIANTS[f"kv_block_{size}"] = ("tiles","attention_kv",size)
for implementation in ("unfused", "online"):
    VARIANTS[implementation] = ("kernel",None,implementation)
for n in (2,4):
    VARIANTS[f"split_k_{n}"] = ("partitions",None,n)


def changed(hw, variant):
    field, key, value = VARIANTS[variant]
    if field in ("slots","kappa"):
        mapping = dict(getattr(hw,field))
        mapping[key] *= value
        return replace(hw,**{field:mapping})
    if field == "tiles":
        return replace(hw,tiles=replace(hw.tiles,**{key:value}))
    return hw


def applicable(workload, variant):
    if variant.startswith("query_block"):
        return workload == "service_prefill"
    if variant.startswith("split_k"):
        return workload == "decode_long"
    return True


def run():
    cfg = json.loads(DEFAULT.read_text())
    model, vocab = model_from_config(cfg["model"])
    anchor = catalog("hardware")[cfg["hardware"]]
    kappa = normalized_densities(anchor, "bf16", cfg.get("anchor_shares"))
    base = ResourceModel(total_budget=cfg["budget"], slots=cfg["slots"],kappa=kappa,tiles=TileConfig(**cfg["tiles"]),
                         max_waves_per_dispatch=cfg["max_waves_per_dispatch"])
    rows, expansion = [], {}
    for name in WORKLOADS:
        opts = cfg["workloads"][name]
        cache = {}
        for label in VARIANTS:
            if not applicable(name,label):
                continue
            hw = changed(base,label)
            split = VARIANTS[label][2] if label.startswith("split_k") else 1
            implementation = label if VARIANTS[label][0] == "kernel" else "flash"
            key = (hw.tiles,split,implementation)
            if key not in cache:
                shape = AttentionShape(1,1,1,include_mlp=True,attention_impl=implementation,partitions=split,
                                       linear_block=hw.tiles.tc_m if label.startswith("tc_m_") else cfg["linear_block"])
                cache[key] = compile_workload(model,hw,shape,vocab=vocab,**opts)
            workload = cache[key]
            for index, shares in enumerate(DESIGNS):
                point = replace(hw,budget_shares=dict(zip(POOLS,shares)))
                measured = workload.evaluate(point)
                row = dict(workload=name,variant=label,design=index,**measured,**throughput_ratio(point))
                row.update({f"share_{p.value}":s for p,s in zip(POOLS,shares)})
                row.update({f"kappa_{p.value}":point.kappa[p] for p in POOLS})
                row.update({f"slots_{p.value}":point.slots[p] for p in POOLS})
                row.update(tc_m=hw.tiles.tc_m, query_block=hw.tiles.attention_q,kv_block=hw.tiles.attention_kv,split_k=split,
                           attention_impl=implementation)
                rows.append(row)
                if label == "reference" and shares == (.77,.19,.04):
                    # Actually schedule every layer in sequence, including readout
                    # and cross-graph issue cooldown, checking the folded replay.
                    end = issue = 0.
                    for iteration in workload.iterations:
                        for template in iteration.layers:
                            local = workload.templates[template]
                            result = simulate(local.graph,point,issue_available_at=max(0.,issue-end))
                            issue = end + result.issue_available_at
                            end += result.makespan
                    expansion[name] = end
    return rows, expansion


def objective(r):
    return tuple(float(r[k]) for k in ("makespan","prefill_ttft","decode_mean_itl") if r[k] not in ("",None))


def summary(rows, expansion):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row["workload"],row["variant"]][int(row["design"])] = row

    def ranks(group):
        return sorted(group,key=lambda i: float(group[i]["makespan"]))
    def front(group):
        metrics = {i:objective(row) for i,row in group.items()}
        return {i for i,v in metrics.items() if not any(other != v and all(x<=y for x,y in zip(other,v))
                                                        for other in metrics.values())}
    result = []
    for (workload,variant), group in grouped.items():
        base = grouped[workload,"reference"]
        ranking, reference = ranks(group), ranks(base)
        winner, incumbent = ranking[0], reference[0]
        f, b = front(group), front(base)
        fixed = DESIGNS.index((.77,.19,.04))
        duration = lambda data,i: float(data[i]["makespan"])
        result.append(dict(workload=workload,variant=variant,designs=len(group),
                           reference_winner=incumbent,winner=winner,
                           winner_tc=group[winner]["ratio_tc"],winner_cuda=group[winner]["ratio_cuda"],
                           fixed_design=fixed,fixed_share_tc=.77,fixed_share_cuda=.19,fixed_share_sfu=.04,
                           fixed_relative_to_reference=duration(group,fixed)/duration(base,fixed),
                           fixed_over_retuned=duration(group,fixed)/duration(group,winner),
                           incumbent_over_retuned=duration(group,incumbent)/duration(group,winner),
                           fastest_ticks=duration(group,winner),fixed_ticks=duration(group,fixed),
                           pareto_count=len(f),pareto_jaccard=len(f & b)/len(f | b),
                           top3_overlap=len(set(ranking[:3]) & set(reference[:3])),
                           expanded_ticks=expansion[workload] if variant=="reference" else None,
                           compiled_stages=group[fixed]["compiled_stages"],expanded_stages=group[fixed]["expanded_stages"]))
    return result


def write(path, rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify(out):
    with (out/"sensitivity.csv").open() as f:
        rows=list(csv.DictReader(f))
    with (out/"convergence.csv").open() as f:
        stored=list(csv.DictReader(f))
    expected_pairs={(w,v) for w in WORKLOADS for v in VARIANTS if applicable(w,v)}
    assert len(rows) == len(expected_pairs)*len(DESIGNS)
    assert {(r["workload"],r["variant"],int(r["design"])) for r in rows} == {
        (w,v,i) for w,v in expected_pairs for i in range(len(DESIGNS))}
    expansion={r["workload"]:float(r["expanded_ticks"]) for r in stored if r["variant"]=="reference"}
    def close(a,b):
        return math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-9)
    for row in rows:
        shares = DESIGNS[int(row["design"])]
        for pool,share in zip(POOLS,shares):
            k=pool.value
            assert close(row["share_"+k],share)
            assert close(float(row["kappa_"+k])*share,row["capacity_"+k])
            assert close(float(row[k+"_busy"])*float(row["makespan"])*float(row["capacity_"+k]),row[k+"_allocated_work"])
        assert close(float(row["output_tokens_per_tick"])*float(row["makespan"]),row["output_tokens"])
    recomputed=summary(rows,expansion)
    assert len(recomputed)==len(stored)==len(expected_pairs)
    for r,t in zip(recomputed,stored):
        assert r.keys()==t.keys()
        for k,v in r.items():
            if k in ("workload","variant"):
                assert v==t[k]
            elif v is None:
                assert t[k]==""
            else:
                assert close(v,t[k]),(k,v,t[k])
        if t["expanded_ticks"]:
            assert close(t["expanded_ticks"],t["fixed_ticks"])
    print(f"Verified {len(rows)} common-budget DES runs, {len(stored)} ranked variants, {len(expansion)} expanded controls.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=OUTPUT)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    if not args.check:
        rows, expansion = run()
        args.output_dir.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir) as temp:
            temp=Path(temp)
            write(temp/"sensitivity.csv",rows)
            write(temp/"convergence.csv",summary(rows,expansion))
            verify(temp)
            for path in temp.iterdir():
                path.replace(args.output_dir/path.name)
    verify(args.output_dir)
