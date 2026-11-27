"""Map detector class names (COCO, UVH-26) onto the project's vehicle classes."""

from __future__ import annotations

import re

from signalsense.pcu import VehicleClass

# COCO (what a stock YOLO26/YOLO11 model predicts). COCO has no auto-rickshaw class: autos are usually labelled
# "car" or "motorcycle", which is exactly the class confusion the sensor model represents.
COCO_TO_CLASS: dict[str, VehicleClass] = {
    "car": VehicleClass.CAR,
    "motorcycle": VehicleClass.TWO_WHEELER,
    "bus": VehicleClass.BUS,
    "truck": VehicleClass.TRUCK,
    "bicycle": VehicleClass.BICYCLE,
}

# UVH-26 (IISc AIM, 14 India-specific classes, CC BY 4.0). Boxes include the rider, so one box = one vehicle.
UVH26_TO_CLASS: dict[str, VehicleClass | None] = {
    "hatchback": VehicleClass.CAR,
    "sedan": VehicleClass.CAR,
    "suv": VehicleClass.CAR,
    "muv": VehicleClass.CAR,
    "van": VehicleClass.CAR,
    "bus": VehicleClass.BUS,
    "minibus": VehicleClass.BUS,
    "truck": VehicleClass.TRUCK,
    "lcv": VehicleClass.LCV,
    "tempotraveller": VehicleClass.LCV,
    "threewheeler": VehicleClass.AUTO,
    "3wheeler": VehicleClass.AUTO,
    "twowheeler": VehicleClass.TWO_WHEELER,
    "2wheeler": VehicleClass.TWO_WHEELER,
    "cycle": VehicleClass.BICYCLE,
    "bicycle": VehicleClass.BICYCLE,
    "other": None,  # ignored for PCU
}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def to_vehicle_class(name: str) -> VehicleClass | None:
    """Return the project class for a detector/dataset label, or None for non-vehicles (person, dog, ...)."""
    key = _norm(name)
    if key in COCO_TO_CLASS:
        return COCO_TO_CLASS[key]
    if key in UVH26_TO_CLASS:
        return UVH26_TO_CLASS[key]
    if key in {c.value.replace("_", "") for c in VehicleClass}:
        return next(c for c in VehicleClass if c.value.replace("_", "") == key)
    return None
