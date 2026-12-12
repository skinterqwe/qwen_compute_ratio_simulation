"""Metrics for the independent, simultaneously ready Prefill and cached Decode cohorts."""
from collections import defaultdict

from .diagnostics import slot_intervals
from .model import ResourceKind


def mixed_request_metrics(result, graph, prefill, decode_batch, context, *, details=None):
    first = result.stage("prefill/0/argmax").end
    decoded = sorted(s.end for s in result.stages if s.name.startswith("decode/") and s.name.endswith("/argmax"))
    duration = result.makespan
    n_prefill = prefill.batch
    prompt = n_prefill * prefill.query_tokens
    new_decode = decode_batch * len(decoded)
    intervals = [b - a for a, b in zip(decoded, decoded[1:])]
    row = dict(request_count=n_prefill + decode_batch, prompt_tokens=prompt, decode_tokens=new_decode,
               output_tokens=n_prefill + new_decode, prefill_latency=first, mean_queue_ticks=0.,
               requests_per_tick=(n_prefill + decode_batch) / duration,
               prefill_tokens_per_tick=prompt / duration, decode_tokens_per_tick=new_decode / duration,
               output_tokens_per_tick=(n_prefill + new_decode) / duration,
               decode_tpot=sum(intervals) / len(intervals) if intervals else None)
    totals = defaultdict(lambda: [0., 0.])
    for s in graph:
        totals[s.resource][0] += s.useful_work
        totals[s.resource][1] += s.allocated_work
    for kind in ResourceKind:
        useful, allocated = totals[kind]
        row[kind.value + "_useful_work"] = useful
        row[kind.value + "_allocated_work"] = allocated
        row[kind.value + "_tile_efficiency"] = useful / allocated if allocated else None
    if details is not None:
        requests = []
        for i in range(n_prefill + decode_batch):
            prefilling = i < n_prefill
            completions = [first] if prefilling else list(decoded)
            requests.append(dict(request_id=i, entry_phase="prefill" if prefilling else "decode",
                                 arrival=0., admitted=0., queue_ticks=0.,
                                 initial_context=prefill.past_tokens if prefilling else context,
                                 prompt_tokens=prefill.query_tokens if prefilling else 0,
                                 prefill_latency=first if prefilling else None, ttft=first if prefilling else None,
                                 first_decode_step=None if prefilling else completions[0],
                                 output_times=completions, finished=completions[-1],
                                 itls=[] if prefilling else intervals, tpot=None if prefilling else row["decode_tpot"]))
        details.update(requests=requests, makespan=duration,
                       slot_intervals=slot_intervals(result.dispatches, duration))
    return row
