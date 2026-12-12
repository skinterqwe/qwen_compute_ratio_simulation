"""Derive a performance density from a specified reference budget allocation."""
from collections.abc import Mapping
from math import isclose, isfinite

POOLS = ("tc", "cuda", "sfu")


def anchor_shares(values=None):
    """Return strictly positive TC/CUDA/SFU prior shares for a populated reference device."""
    if values is None:
        return dict.fromkeys(POOLS, 1/3)
    if isinstance(values, Mapping):
        if set(values) != set(POOLS):
            raise ValueError("anchor_shares requires tc, cuda and sfu")
        values = [values[k] for k in POOLS]
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError("provide three anchor_shares in TC, CUDA, SFU order")
    if any(type(x) not in (int, float) or not isfinite(x) or x <= 0 for x in values):
        raise ValueError("anchor_shares must be finite positive numbers")
    if not isclose(sum(values), 1, rel_tol=0, abs_tol=1e-9):
        raise ValueError("anchor_shares must sum to one")
    return dict(zip(POOLS, values))


def normalized_densities(device, dtype, prior=None):
    """At unit total budget, reference capacities equal P_i / (3 * P_SFU).

    This fixes the tick length when changing the assumed reference allocation.
    A TC rate is returned only for a precision supported by the device.
    """
    shares = anchor_shares(device.get("anchor_shares") if prior is None else prior)
    peaks = {"cuda": device["cuda"], "sfu": device["sfu"]}
    if dtype in device["tc"]:
        peaks["tc"] = device["tc"][dtype]
    return {k: (peak / device["sfu"]) / (3 * shares[k]) for k, peak in peaks.items()}
