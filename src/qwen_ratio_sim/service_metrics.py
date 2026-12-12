"""Resource totals and optional folded slot timelines for iteration-based serving."""
from .diagnostics import slot_intervals
from .model import ResourceKind


class ServiceResources:
    def __init__(self):
        self.useful = dict.fromkeys(ResourceKind, 0.)
        self.allocated = dict.fromkeys(ResourceKind, 0.)
        self.peak = dict.fromkeys(ResourceKind, 0)

    def record(self, graph, schedule, repetitions, capture):
        for stage in graph:
            self.useful[stage.resource] += repetitions * stage.useful_work
            self.allocated[stage.resource] += repetitions * stage.allocated_work
        intervals = slot_intervals(schedule.dispatches, schedule.makespan)
        for span in intervals:
            for kind in ResourceKind:
                self.peak[kind] = max(self.peak[kind], span["active_slots"][kind.value])
        if capture:
            return dict(span=schedule.makespan,
                        issue_cooldown=max(0., schedule.issue_available_at - schedule.makespan),
                        slot_intervals=intervals)

    def columns(self, hw, makespan):
        row = {}
        for kind in ResourceKind:
            prefix = kind.value + "_"
            useful, allocated = self.useful[kind], self.allocated[kind]
            row[prefix + "useful_work"] = useful
            row[prefix + "allocated_work"] = allocated
            row[prefix + "tile_efficiency"] = useful / allocated if allocated else None
            capacity = hw.capacity(kind)
            row[prefix + "effective"] = useful / (makespan * capacity) if capacity else 0.
            row[prefix + "peak_slots"] = self.peak[kind]
        return row


def phase_row_counts(metadata, phases):
    counts = {}
    for name, node in metadata.nodes.items():
        prefill = decode = 0
        for request, start, end in node["token_ranges"]:
            if phases[request] == "prefill":
                prefill += end - start
            else:
                decode += end - start
        counts[name] = (prefill, decode)
    return counts


def template_instances(templates, model, layers, start, delay):
    """Offsets reconstruct absolute time. Gaps carry zero occupied slots."""
    cursor = start + delay
    instances = []
    for layer in range(layers):
        name = model.layer_type(layer)
        template = templates[name]
        end = cursor + template["span"]
        instances.append(dict(template=name, layer=layer, start=cursor, end=end))
        cursor = end + template["issue_cooldown"]
    if "readout" in templates:
        instances.append(dict(template="readout", layer=None, start=cursor, end=cursor+templates["readout"]["span"]))
    return instances


def request_metrics(req):
    times = req.tokens
    itls = [b - a for a, b in zip(times, times[1:])]
    return dict(request_id=req.index, arrival=req.arrival, admitted=req.admitted,
                prompt_tokens=req.prompt, output_times=times, finished=times[-1],
                queue_ticks=req.admitted - req.arrival, prefill_latency=times[0] - req.admitted,
                ttft=times[0] - req.arrival, itls=itls, tpot=sum(itls)/len(itls) if itls else None)
