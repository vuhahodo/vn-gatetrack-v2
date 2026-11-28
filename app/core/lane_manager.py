from __future__ import annotations

import math
from typing import Any

from app.core.homography import point_in_polygon
from app.core.traffic_types import compute_footpoint_px


class Lane:
    """One named lane polygon with coordinate space, allowed classes, and direction rule."""

    def __init__(
        self,
        name: str,
        polygon: list[list[float]],
        allowed_classes: list[str] | None = None,
        allowed_direction_deg: float | None = None,
        direction_tolerance_deg: float = 45.0,
        coord_space: str = "pixel",
    ):
        if coord_space not in ("pixel", "world_m"):
            raise ValueError(f"Unsupported lane coord_space: {coord_space}")
        self.name = name
        self.polygon = [[float(p[0]), float(p[1])] for p in polygon]
        self.coord_space = coord_space
        self.allowed_classes = allowed_classes  # None = any class allowed
        self.allowed_direction_deg = allowed_direction_deg  # None = direction not checked
        self.direction_tolerance_deg = float(direction_tolerance_deg)

    def contains_point(self, x: float, y: float) -> bool:
        if not self.polygon or len(self.polygon) < 3:
            return False
        return point_in_polygon(float(x), float(y), self.polygon)

    def is_class_allowed(self, class_name: str) -> bool:
        if not self.allowed_classes:
            return True
        return class_name in self.allowed_classes

    def is_direction_allowed(self, heading_deg: float | None) -> bool:
        if self.allowed_direction_deg is None or heading_deg is None:
            return True
        diff = abs((heading_deg - self.allowed_direction_deg + 180.0) % 360.0 - 180.0)
        return diff <= self.direction_tolerance_deg


class LaneManager:
    """Multi-polygon lane rules evaluated in the matching coordinate space (pixel or world_m)."""

    def __init__(self, lane_defs: list[dict[str, Any]]):
        self.lanes: list[Lane] = [
            Lane(
                name=d["name"],
                polygon=d["polygon"],
                allowed_classes=d.get("allowed_classes"),
                allowed_direction_deg=d.get("allowed_direction_deg"),
                direction_tolerance_deg=float(d.get("direction_tolerance_deg", 45.0)),
                coord_space=d.get("coord_space", "pixel"),
            )
            for d in lane_defs
        ]

    @staticmethod
    def heading_from_track(point_history: list[tuple[float, float]]) -> float | None:
        """Heading in degrees [0, 360) from earliest to latest point in history."""
        if len(point_history) < 2:
            return None
        (x0, y0), (x1, y1) = point_history[0], point_history[-1]
        dx, dy = x1 - x0, y1 - y0
        if math.hypot(dx, dy) < 1e-6:
            return None
        return math.degrees(math.atan2(dy, dx)) % 360.0

    def find_violations(
        self,
        bbox: list[float] | None = None,
        class_name: str = "",
        centroid_history: list[tuple[float, float]] | None = None,
        *,
        footpoint_px: tuple[float, float] | None = None,
        world_xy_m: tuple[float, float] | None = None,
        heading_px_deg: float | None = None,
        heading_world_deg: float | None = None,
    ) -> list[dict[str, Any]]:
        """Check lane violations using footpoint in each lane's declared coordinate space."""
        if footpoint_px is None and bbox is not None:
            footpoint_px = compute_footpoint_px(bbox)
        if heading_px_deg is None and centroid_history:
            heading_px_deg = self.heading_from_track(centroid_history)

        violations: list[dict[str, Any]] = []
        for lane in self.lanes:
            if lane.coord_space == "world_m":
                if world_xy_m is None:
                    continue
                pt = world_xy_m
                heading = heading_world_deg
            else:
                if footpoint_px is None:
                    continue
                pt = footpoint_px
                heading = heading_px_deg

            if not lane.contains_point(pt[0], pt[1]):
                continue
            class_ok = lane.is_class_allowed(class_name)
            direction_ok = lane.is_direction_allowed(heading)
            if not class_ok or not direction_ok:
                violations.append(
                    {
                        "lane_name": lane.name,
                        "coord_space": lane.coord_space,
                        "wrong_class": not class_ok,
                        "wrong_direction": not direction_ok,
                        "heading_deg": heading,
                    }
                )
        return violations
