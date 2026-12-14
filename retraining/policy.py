"""Standalone Stage 90/91 natural-policy reference implementation."""
from collections import deque
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Decision:
    update: bool
    score: float | None
    reference: float | None
    value: float | None
    reason: str

class ActionPolicy:
    """F-Temporal by default; Instant and other raw signals are ablations.

    Supply one observation per chronological period. model_id must identify
    the actual active model version, not a pending candidate.
    Caller controls legal membership, releases, training and next-period activation.
    """
    def __init__(self, temporal=True, multiplier=2., floor=.01):
        if not math.isfinite(multiplier) or multiplier <= 0 or not 0 < floor <= 1:
            raise ValueError("Invalid multiplier/floor")
        self.temporal = temporal
        self.multiplier = multiplier
        self.floor = floor
        self.initial = None
        self.first_model = None
        self.model = None
        self.local = None
        self.previous = None
        self.history = deque(maxlen=3)

    def observe(self, model_id, period, raw, eligible=True):
        if model_id is None or not isinstance(period, int):
            raise ValueError("Model identity and integer period required")
        if self.previous is not None and period <= self.previous:
            raise ValueError("Periods must strictly increase")
        changed = model_id != self.model
        if changed:
            self.model = model_id
            self.local = None
            self.history.clear()
        if self.first_model is None:
            self.first_model = model_id
        if self.previous is None or period != self.previous+1:
            self.history.clear()
        self.previous = period
        valid = eligible and raw is not None and math.isfinite(raw) and raw >= 0
        if not valid:
            self.history.clear()
            return Decision(False,None,None,None,"ineligible or invalid")
        self.history.append(float(raw))
        if self.initial is None:
            if model_id != self.first_model or raw <= 0:
                return Decision(False,None,None,raw,"initial reference unavailable")
            self.initial = float(raw)
            return Decision(False,None,self.initial,raw,"initial reference established KEEP")
        if model_id == self.first_model:
            r, v, k = self.initial, raw, 1.
        else:
            if self.local is None:
                if raw <= 0:
                    return Decision(False,None,None,raw,"model reference unavailable")
                self.local = float(raw)
                r = max(self.local,self.floor*self.initial)
                return Decision(False,None,r,raw,"model reference established KEEP")
            r = max(self.local,self.floor*self.initial)
            v = sum(self.history)/len(self.history) if self.temporal else raw
            k = self.multiplier
        return Decision(bool(v>=k*r),v/(v+r),r,v,"comparison")
