"""Counting-engine interface and registry.

An engine receives one spot's :class:`~bacounter.segment.SpotSignal` (crop,
ΔE map from the plate background model, droplet mask, thresholds) and returns a
:class:`~bacounter.model.Detection` with points in image coordinates.  It must
store the raw count, any estimate and the status separately; cutoffs come
from the experiment's :class:`~bacounter.config.CountConfig`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from bacounter.config import CountConfig
from bacounter.model import Detection
from bacounter.segment import SpotSignal


class CountingMethod(ABC):
    name: str = ""
    version: str = ""

    @abstractmethod
    def count(self, signal: SpotSignal, px_per_mm: float, cfg: CountConfig) -> Detection:
        raise NotImplementedError


_REGISTRY: dict = {}


def register_method(cls):
    inst = cls()
    if not inst.name or not inst.version:
        raise ValueError(f"{cls.__name__} must define name and version")
    if inst.name in _REGISTRY:
        raise ValueError(f"Duplicate counting method {inst.name!r}")
    _REGISTRY[inst.name] = inst
    return cls


def get_method(name: str) -> CountingMethod:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"Unknown counting method {name!r}. Available: {available_methods()}") from None


def available_methods() -> list:
    return sorted(_REGISTRY)
