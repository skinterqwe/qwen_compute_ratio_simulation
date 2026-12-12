"""Physical hardware anchors. SI rates use one simulator tick per nanosecond."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

from .budget import anchor_shares as validate_anchor_shares
from .model import ResourceKind, ResourceModel


@dataclass(frozen=True)
class Calibration:
    device: str
    name: str
    dtype: str
    peak_rates: dict
    reference_rates: dict
    bandwidth_bytes_per_ns: float
    launch_ns: float
    sync_ns: float
    issue_interval_ns: float
    resident_limit: int
    slots: dict
    max_waves_per_dispatch: int
    provenance: dict
    anchor_shares: dict

    def resources(self, shares=None):
        """The anchor budget reproduces each measured or inferred reference rate in work/ns."""
        if shares is None:
            shares = self.anchor_shares
        elif not isinstance(shares, dict):
            if len(shares) != 3:
                raise ValueError("provide three budget shares in TC, CUDA, SFU order")
            shares = dict(zip(ResourceKind, shares))
        return ResourceModel(budget_shares=shares, kappa={k: rate / self.anchor_shares[k] for k, rate in self.reference_rates.items()},
                             slots=self.slots, issue_interval=self.issue_interval_ns,
                             resident_limit=self.resident_limit, max_waves_per_dispatch=self.max_waves_per_dispatch)

    def to_dict(self):
        return asdict(self)


def _positive_number(value, key, allow_zero=False):
    if (type(value) not in (int, float) or not isfinite(value) or value < 0
            or (not allow_zero and value == 0)):
        raise ValueError(f"invalid calibration value for {key}")


def load_calibration(device="h100", dtype="bf16", overrides=None, *, anchor_shares=None):
    """Load a profile and optionally a measurement record (dict or JSON path).

    A record contains device, dtype, source and any updated physical parameter.
    Operation rates are work/ns at the anchor shares. Bandwidth counts read +
    write bytes/ns, and durations are ns. Logical slot overrides use integer counts.
    """
    catalog = json.loads(Path(__file__).with_name("configs").joinpath("calibration.json").read_text(encoding="utf8"))
    if device not in catalog["devices"]:
        raise ValueError(f"unknown calibrated device {device}")
    entry = catalog["devices"][device]
    tc_dtype = "bf16" if dtype == "w4a16" else dtype
    if tc_dtype not in entry["tc_dense_flop_per_sm_cycle"]:
        raise ValueError(f"no dense {dtype} anchor for {device}")
    sm = entry["sm_count"]
    clock = entry["scalar_clock_ghz"]
    peak = {
        ResourceKind.TC: sm * entry["tensor_clock_ghz"] * entry["tc_dense_flop_per_sm_cycle"][tc_dtype],
        ResourceKind.CUDA: sm * clock * entry["cuda_results_per_sm_cycle"],
        ResourceKind.SFU: sm * clock * entry["sfu_results_per_sm_cycle"],
    }
    reference = dict(peak)
    reference[ResourceKind.TC] = entry["sustained_tc_tflops"][tc_dtype] * 1000
    threads = entry["cta_threads"]
    occupancy_limits = {
        "blocks": entry["max_blocks_per_sm"],
        "warps": entry["max_warps_per_sm"] // ((threads + 31) // 32),
        "shared_memory": entry["shared_kib_per_sm"] // entry["cta_shared_kib"],
        "registers": entry["registers_per_sm"] // (threads * entry["registers_per_thread"]),
    }
    values = dict(anchor_shares=entry.get("anchor_shares"), reference_rates=reference, bandwidth_bytes_per_ns=entry["sustained_bandwidth_gb_s"],
                  launch_ns=entry["launch_ns"], sync_ns=entry["sync_ns"], issue_interval_ns=1/clock,
                  resident_limit=min(occupancy_limits.values()), slots=dict(entry["slots"]),
                  max_waves_per_dispatch=entry["max_waves_per_dispatch"])
    provenance = dict(sources=catalog["sources"], assumptions=catalog["assumptions"], profile=entry,
                      per_sm_residency_limits=occupancy_limits, override=None)
    if overrides is not None:
        record = overrides if isinstance(overrides, dict) else json.loads(Path(overrides).read_text(encoding="utf8"))
        if not isinstance(record, dict) or (record.get("device"), record.get("dtype")) != (device, dtype):
            raise ValueError("calibration overrides must match the requested device and dtype")
        source = record.get("source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("calibration overrides require a measurement source or sensitivity label")
        updates = {k:v for k,v in record.items() if k not in ("source", "device", "dtype")}
        unknown = set(updates) - values.keys()
        if unknown or not updates:
            raise ValueError(f"invalid calibration override fields {sorted(unknown)}")
        for key, value in updates.items():
            if key == "anchor_shares":
                values[key] = validate_anchor_shares(value)
            elif key in ("reference_rates", "slots"):
                if not isinstance(value, dict) or not value or set(value) - set(ResourceKind):
                    raise ValueError(f"{key} requires named TC, CUDA or SFU entries")
                for kind, n in value.items():
                    if key == "slots" and type(n) is not int:
                        raise ValueError("slot counts must be integers")
                    _positive_number(n, key)
                    values[key][ResourceKind(kind)] = n
            else:
                if key in ("resident_limit", "max_waves_per_dispatch") and type(value) is not int:
                    raise ValueError(f"{key} must be an integer")
                _positive_number(value, key, key in ("sync_ns", "launch_ns", "issue_interval_ns"))
                values[key] = value
        provenance["override"] = record
    values["anchor_shares"] = validate_anchor_shares(values["anchor_shares"] if anchor_shares is None else anchor_shares)
    return Calibration(device, entry["name"], dtype, peak, provenance=provenance, **values)


def holdout_checks(profile):
    """Compare selected/stated ceilings to measurements independent of the fitted dataset."""
    rows = []
    for obs in profile.provenance["profile"]["holdout"]:
        if obs["metric"] == "bandwidth_bytes_per_ns":
            calibrated = profile.bandwidth_bytes_per_ns
        elif obs["metric"] == f"tc_{profile.dtype}_tflops":
            calibrated = profile.reference_rates[ResourceKind.TC] / 1000
        else:
            continue
        rows.append(dict(obs, device=profile.device, calibrated=calibrated,
                         relative_error=(calibrated / obs["observed"] - 1),
                         url=profile.provenance["sources"][obs["source"]]))
    return rows
