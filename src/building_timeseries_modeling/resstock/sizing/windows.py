"""Batched native window allocation across stories, garage segments and gables."""

import numpy as np
import pandas as pd

from .geometry import GeometryBatch, source


def prepare_windows(g: GeometryBatch, rows: pd.DataFrame, options: dict):
    # Fixed surface axis; no iteration over buildings. Apartment floors == 1.
    n = int(g.regular_floors.max())
    has_attic = (g.attic == 4).any()
    has_garage = (g.garage_width > 0).any()
    levels = np.broadcast_to(np.arange(n)[None, :, None], (len(rows), n, 1)).copy()
    widths = np.broadcast_to(g.lengths[:, None, :], (len(rows), n, 4)).copy()
    if has_garage:
        widths[:, :, 0] -= g.garage_width[:, None]
        widths[:, 0, 3] -= g.garage_inside_depth
        widths[:, 1:, 3] += g.garage_outside_depth[:, None]
        bonus = np.zeros_like(widths)
        bonus[:, 1:, 0] = g.garage_width[:, None]
        bonus[:, 1:, 2] = g.garage_outside_depth[:, None]
        widths = np.concatenate([widths, bonus], 1)
        levels = np.concatenate([levels, levels], 1)
    if has_attic:
        levels = np.concatenate([levels, g.regular_floors[:, None, None]], 1)
        widths = np.concatenate([widths, g.lengths[:, None, :]], 1)
    active = levels < g.regular_floors[:, None, None]
    gross = np.where(active, widths * 8, 0)
    door_area = np.where(g.door_area < widths[:, 0, 0] * 8, g.door_area, 0)
    door_offset = np.where((0.5 + door_area / 7) * 7 > widths[:, 0, 0] * 8, 0, 0.5)
    widths[:, 0, 0] -= np.where(door_area > 0, door_area / 7 + door_offset + 1 / 12, 0)
    available = np.where(active & ~g.shared[:, None, :], widths * 8, 0.0)
    gables = np.where((g.attic == 4)[:, None], g.gable_area, 0)
    attic_height = np.broadcast_to(g.attic_height[:, None], (len(rows), 4)).copy()
    if has_attic:
        attic_height[:, 0] = np.where(
            g.garage_width > 0, g.garage_attic_height - g.garage_ridge_offset, attic_height[:, 0]
        )
        widths[:, -1, 0] = np.where(g.garage_width > 0, g.garage_width, widths[:, -1, 0])
        eligible_gable = attic_height / 1.5 >= np.sqrt(12 * 1.333) + 1.05
        available[:, -1] = np.where(eligible_gable & ~g.shared, gables, 0)
    available = np.where(widths >= np.sqrt(5.333 / 1.333) * 1.05, available, 0)
    gross_wall = gross.sum(1) + gables
    target = gross_wall * g.wwr * ~g.shared
    areas = available / available.sum(1)[:, None, :].clip(1e-12) * target[:, None, :]
    count = np.maximum(np.ceil(areas / 12), 1)
    width = np.sqrt(areas / count / 1.333)
    height = width * 1.333
    gaps = np.ceil(count / 2) - np.remainder(count, 2)
    fallback = count * width + gaps * 0.2 > widths
    surface_area = widths * 8
    if has_attic:
        surface_area[:, -1] = gables
    fraction = np.minimum(areas / surface_area.clip(1e-12), 0.9)
    height = np.where(fallback, 8 * np.sqrt(fraction), height)
    top = np.where(fallback, 4 + height / 2, 7.0)
    if has_attic:
        height[:, -1] = np.where(
            fallback[:, -1], attic_height * np.sqrt(fraction[:, -1]), height[:, -1]
        )
        top[:, -1] = np.where(
            fallback[:, -1], attic_height / 3 + 2 * height[:, -1] / 3, height[:, -1] + 1
        )
    areas = np.where(fallback, surface_area * fraction, areas)
    eaves = (
        source(rows, "in.eaves")
        .map({"None": 0.0, "1 ft": 1.0, "2 ft": 2.0, "3 ft": 3.0})
        .to_numpy(float)
    )
    depth = np.broadcast_to(eaves[:, None, None], areas.shape).copy()
    z = np.where(
        np.isin(g.dwelling_type, [1, 2]),
        g.rim_height + np.where(g.foundation == 1, g.foundation_height, 0),
        0,
    )
    top_z = np.round(top + z[:, None, None], 5)
    bottom_z = np.round(top - height + z[:, None, None], 5)
    shade_top = (
        8 * (g.floors[:, None, None] - levels)
        + np.where(g.attic == 4, g.attic_height, 0)[:, None, None]
        + z[:, None, None]
        - top_z
    )
    shade_bottom = np.floor((shade_top + top_z - bottom_z) * 10 + 0.5) / 10

    def field(column, key):
        return (
            source(rows, column)
            .map({k: float(v[key]) for k, v in options[column].items()})
            .to_numpy(float)
        )

    for f, facade in enumerate(("front", "back", "left", "right")):
        explicit = field("in.overhangs", f"overhangs_{facade}_depth")[:, None]
        use = explicit > 0
        depth[:, :, f] = np.where(use, explicit, depth[:, :, f])
        shade_top[:, :, f] = np.where(
            use,
            field("in.overhangs", f"overhangs_{facade}_distance_to_top_of_window")[:, None],
            shade_top[:, :, f],
        )
        shade_bottom[:, :, f] = np.where(
            use,
            field("in.overhangs", f"overhangs_{facade}_distance_to_bottom_of_window")[:, None],
            shade_bottom[:, :, f],
        )
    corridor = source(rows, "in.corridor")
    exterior = corridor.isin(["Double Exterior", "Single Exterior Front"]).to_numpy()
    exterior |= corridor.eq("Double-Loaded Interior").to_numpy() & ~g.shared[:, 0]
    exterior &= g.dwelling_type == 2
    depth[exterior, :, 0] = 10
    shade_top[exterior, :, 0] = 1
    shade_bottom[exterior, :, 0] = field(
        "in.overhangs", "overhangs_front_distance_to_bottom_of_window"
    )[exterior, None]
    # Consolidate matching window properties before the source's 0.1 ft² round.
    for i in range(levels.shape[1]):
        matches = (depth[:, i : i + 1] == depth[:, i + 1 :]) & (
            (depth[:, i : i + 1] == 0)
            | (
                (shade_top[:, i : i + 1] == shade_top[:, i + 1 :])
                & (shade_bottom[:, i : i + 1] == shade_bottom[:, i + 1 :])
            )
        )
        areas[:, i] += np.where(matches, areas[:, i + 1 :], 0).sum(1)
        areas[:, i + 1 :] = np.where(matches, 0, areas[:, i + 1 :])
    areas = np.floor(areas * 10 + 0.5) / 10
    facade = np.broadcast_to(np.arange(4)[None, None, :], areas.shape)
    surfaces = np.stack([areas, depth, shade_top, shade_bottom, facade], -1).reshape(
        len(rows), -1, 5
    )
    wall = np.floor(gross_wall * 10 + 0.5) / 10
    wall[:, 1] = np.floor((gross_wall[:, 1] + g.garage_north_wall_area) * 10 + 0.5) / 10
    door = np.zeros_like(wall)
    door[:, 0] = door_area
    facade_geometry = np.stack([wall * ~g.shared, areas.sum(1), door * ~g.shared], -1)
    return facade_geometry, surfaces, wall
