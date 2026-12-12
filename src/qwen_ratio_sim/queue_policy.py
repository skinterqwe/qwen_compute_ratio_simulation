"""Per-pool arbitration between Prefill, Decode and shared batch work."""
from collections import defaultdict
import heapq


ROTATING_POLICIES = ("weighted", "fair", "timeslice", "preemptive")
POLICIES = ("fifo", "prefill", "decode", *ROTATING_POLICIES)


def token_owners(stages, supplied):
    owners = {}
    for name in stages:
        if supplied is not None and name in supplied:
            rows = supplied[name]
            if not isinstance(rows, (tuple, list)) or len(rows) != 2 or any(type(n) is not int or n < 0 for n in rows):
                raise ValueError("phase_tokens values must be pairs of nonnegative integer row counts")
            owners[name] = tuple(rows)
        else:
            owners[name] = (int(name.startswith("prefill/")), int(name.startswith("decode/")))
    return owners


class PhaseQueues:
    """FIFO within each class. Reconsider classes when a competitor becomes runnable."""

    def __init__(self, policy, owners, kinds, phase_population=None):
        self.policy = policy
        self.owners = owners
        # A raw DAG without batch metadata uses the sum of its declared stage
        # rows as weights. Repartitioning those rows preserves the denominator.
        # Serving/mixed use the distinct cohort totals supplied by the builder.
        if phase_population is None:
            phase_population = tuple(sum(rows[i] for rows in owners.values()) for i in (0,1))
        if (not isinstance(phase_population, (tuple, list)) or len(phase_population) != 2
                or any(type(n) is not int or n < 0 for n in phase_population)
                or any(any(rows[i] > phase_population[i] for i in (0,1)) for rows in owners.values())):
            raise ValueError("phase_population must cover every stage's Prefill and Decode rows")
        self.phase_population = phase_population
        self.labels = {name: (p > 0, d > 0) for name, (p, d) in owners.items()}
        self.queues = {k: defaultdict(list) for k in kinds}
        self.service = {k: [0., 0.] for k in kinds}
        self.last_turn = {k: {} for k in kinds}
        self.turn = 0

    def push(self, kind, name, sequence):
        heapq.heappush(self.queues[kind][self.labels[name]], (sequence, name))

    def head(self, kind):
        candidates = []
        for label, heap in self.queues[kind].items():
            if not heap:
                continue
            sequence, name = heap[0]
            if self.policy in ("timeslice", "preemptive"):
                rank = self.last_turn[kind].get(label, -1)
            else:
                p, d = self.owners[name]
                if p + d == 0:
                    p, d = 1, 1
                prefill, decode = self.service[kind]
                rank = (p * prefill + d * decode) / (p + d)
            candidates.append((rank, sequence, name))
        return min(candidates, default=None)

    def pop(self, kind, name):
        label = self.labels[name]
        heapq.heappop(self.queues[kind][label])
        self.last_turn[kind][label] = self.turn
        self.turn += 1

    def charge(self, kind, name, slot_ticks):
        if self.policy not in ("weighted", "fair"):
            return
        rows = self.owners[name]
        total = sum(rows)
        if not total:
            rows, total = (1, 1), 2
        for i, count in enumerate(rows):
            if count:
                increment = slot_ticks * (count / total)
                if self.policy == "weighted":
                    increment /= max(1, self.phase_population[i])
                self.service[kind][i] += increment

    def competitors(self, kind, name):
        own = self.labels[name]
        return any(heap and label != own for label, heap in self.queues[kind].items())
