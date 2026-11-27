"""The seven controllers compared in the experiments, each = decision rule + perception + fallback policy.

=================  ===============  ==========  =========  ===================================================
name               decision rule    weights     perception fallback ladder
=================  ===============  ==========  =========  ===================================================
fixed_time         Webster plan     -           none       none (uses no cameras)
actuated           gap-out, cyclic  -           raw        none
ua_actuated        gap-out, cyclic  PCU         filter     1 failure -> dead reckoning; 2+ -> fixed-time
mp_count           max-pressure     vehicles    raw        none
mp_pcu             max-pressure     PCU         raw        none
mp_pcu_fallback    max-pressure     PCU         raw        any camera failure -> fixed-time
ua_mp_pcu          max-pressure     PCU         filter     1 failure -> dead reckoning; 2+ -> fixed-time
=================  ===============  ==========  =========  ===================================================

SIGNAL-SENSE is the *uncertainty-aware perception + safety stack* (``filter`` + ladder + shield). It is
independent of the decision rule, so it is evaluated with two rules: ``ua_actuated`` and ``ua_mp_pcu``. Every
other row removes exactly one ingredient, which makes the comparison a clean factorial design.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from signalsense.config import ControllerConfig, ControllerName

CONTROLLERS: tuple[ControllerName, ...] = (
    "fixed_time",
    "actuated",
    "ua_actuated",
    "mp_count",
    "mp_pcu",
    "mp_pcu_fallback",
    "ua_mp_pcu",
)

LABELS: dict[str, str] = {
    "fixed_time": "Webster fixed-time",
    "actuated": "Actuated (gap-out)",
    "ua_actuated": "SIGNAL-SENSE + actuated rule",
    "mp_count": "Max-pressure, vehicle counts",
    "mp_pcu": "Max-pressure, PCU",
    "mp_pcu_fallback": "PCU max-pressure + fallback",
    "ua_mp_pcu": "SIGNAL-SENSE + max-pressure rule",
}

SHORT: dict[str, str] = {
    "fixed_time": "Webster",
    "actuated": "Actuated",
    "ua_actuated": "SS-Actuated",
    "mp_count": "MP-count",
    "mp_pcu": "MP-PCU",
    "mp_pcu_fallback": "MP-PCU+FB",
    "ua_mp_pcu": "SS-MP",
}


@dataclass(frozen=True, slots=True)
class Spec:
    rule: Literal["fixed_time", "actuated", "max_pressure"]
    weight: Literal["pcu", "count"]
    perception: Literal["raw", "filter"]
    ladder: int | None  # max cameras failed before FIXED_TIME; None = no watchdog, no ladder
    uses_cameras: bool = True


SPECS: dict[str, Spec] = {
    "fixed_time": Spec("fixed_time", "pcu", "raw", None, uses_cameras=False),
    "actuated": Spec("actuated", "count", "raw", None),
    "ua_actuated": Spec("actuated", "pcu", "filter", 1),
    "mp_count": Spec("max_pressure", "count", "raw", None),
    "mp_pcu": Spec("max_pressure", "pcu", "raw", None),
    "mp_pcu_fallback": Spec("max_pressure", "pcu", "raw", 0),
    "ua_mp_pcu": Spec("max_pressure", "pcu", "filter", 1),
}


def spec_for(cfg: ControllerConfig) -> Spec:
    return SPECS[cfg.name]
