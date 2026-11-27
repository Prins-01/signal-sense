"""Vehicle classes and Passenger Car Unit (PCU) tables.

Two published value sets are provided so that results can be checked for sensitivity to the choice:

* ``INDO_HCM_2017``: Indo-HCM (CSIR-CRRI, 2017), signalised-intersection PCU table (Table 6.3 as reproduced in
  secondary sources). This is the default because it is the table meant for signals.
* ``IRC_106_1990``: IRC:106-1990, an urban *mid-block* table whose values depend on each class's share of traffic.
  We take the column that matches our default mix: two-wheelers at a share of 10% or more, every other class at 5%.

PCU values are a modelling parameter, not a physical constant: field studies report wide ranges. Verify both tables
against the original publications before quoting them in a report (see docs/research/RESEARCH_FOUNDATION.md).
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType


class VehicleClass(StrEnum):
    """Vehicle classes used throughout the project (simulation, sensing and vision)."""

    TWO_WHEELER = "two_wheeler"
    AUTO = "auto"  # three-wheeler auto-rickshaw
    CAR = "car"
    LCV = "lcv"  # light commercial vehicle / tempo
    BUS = "bus"
    TRUCK = "truck"
    BICYCLE = "bicycle"


ALL_CLASSES: tuple[VehicleClass, ...] = tuple(VehicleClass)

PcuTable = Mapping[VehicleClass, float]

INDO_HCM_2017: PcuTable = MappingProxyType(
    {
        VehicleClass.TWO_WHEELER: 0.4,
        VehicleClass.AUTO: 0.5,
        VehicleClass.CAR: 1.0,
        VehicleClass.LCV: 1.1,
        VehicleClass.BUS: 1.6,
        VehicleClass.TRUCK: 1.6,
        VehicleClass.BICYCLE: 0.3,
    }
)

IRC_106_1990: PcuTable = MappingProxyType(
    {
        VehicleClass.TWO_WHEELER: 0.75,  # share >= 10%
        VehicleClass.AUTO: 1.2,  # share ~5%
        VehicleClass.CAR: 1.0,
        VehicleClass.LCV: 1.4,
        VehicleClass.BUS: 2.2,
        VehicleClass.TRUCK: 2.2,
        VehicleClass.BICYCLE: 0.4,
    }
)

# Plain vehicle counting: every vehicle weighs 1. Used by the "MP (count)" controller and for ablations.
UNIT_WEIGHTS: PcuTable = MappingProxyType(dict.fromkeys(VehicleClass, 1.0))

PCU_TABLES: Mapping[str, PcuTable] = MappingProxyType(
    {"indo_hcm_2017": INDO_HCM_2017, "irc_106_1990": IRC_106_1990, "unit": UNIT_WEIGHTS}
)


def pcu_table(name: str) -> PcuTable:
    """Return a PCU table by name, raising a clear error for unknown names."""
    try:
        return PCU_TABLES[name]
    except KeyError as exc:
        raise ValueError(f"unknown PCU table {name!r}; choose one of {sorted(PCU_TABLES)}") from exc


def to_pcu(counts: Mapping[VehicleClass, float], table: PcuTable) -> float:
    """Convert per-class vehicle counts to PCU."""
    return float(sum(table[cls] * n for cls, n in counts.items()))


# Default traffic composition (share of vehicles). 64.0% two-wheelers, 25.7% cars, 6.3% autos and 3.9% heavy
# vehicles, the laneless heterogeneous mix used in arXiv:2509.21745; heavy split here into 2.0% bus + 1.9% truck.
DEFAULT_MIX: Mapping[VehicleClass, float] = MappingProxyType(
    {
        VehicleClass.TWO_WHEELER: 0.640,
        VehicleClass.CAR: 0.257,
        VehicleClass.AUTO: 0.063,
        VehicleClass.BUS: 0.020,
        VehicleClass.TRUCK: 0.019,
    }
)


def mean_pcu_per_vehicle(mix: Mapping[VehicleClass, float], table: PcuTable) -> float:
    """Average PCU of one vehicle drawn from ``mix`` (shares are normalised)."""
    total = sum(mix.values())
    if total <= 0:
        raise ValueError("traffic mix must have a positive total share")
    return float(sum(table[cls] * share for cls, share in mix.items()) / total)
