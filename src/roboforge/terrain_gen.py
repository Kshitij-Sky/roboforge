"""Isaac Lab terrain generator with checkerboard alternation of two tile types.

Isaac Lab's curriculum generator gives every column ONE tile type (by proportion), so stairs-up
tiles end up in one block of columns and stairs-down in another. This subclass treats a named
pair of sub-terrains (e.g. stairs_up / stairs_down) as one column group and alternates the two
tile by tile, by the parity of (row + col): a checkerboard in both directions. Everything else
(difficulty per row, other tile types, origins, border) is Isaac Lab's own code path.

It also draws each stairs tile's tread depth from ``step_width_range`` (Isaac Lab's stairs take
one fixed ``step_width``), so treads differ tile to tile as risers already do.

``scatter``: one sub-terrain on every k-th tile, staggered so no two of them touch (flat tiles among
rough ones), the other types laid out by columns as usual.

``RoughGradedTerrainCfg``: Isaac Lab's random-uniform rough field with its top height set by the tile's
difficulty (Isaac Lab's own ignores difficulty) and its bump spacing drawn per tile; the numbers are in
``roboforge.terrains``.

Imported by Isaac Lab through ``class_type`` (a string), so ``roboforge.terrains`` itself stays
free of Isaac Lab imports until a terrain is actually built.
"""

from __future__ import annotations

import copy

import numpy as np
from isaaclab.terrains import HfRandomUniformTerrainCfg, TerrainGenerator, TerrainGeneratorCfg
from isaaclab.terrains.height_field.hf_terrains import _terrain_origin
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.utils import configclass
from scipy import interpolate

from roboforge.terrains import rough_top_m, tile_layout


@height_field_to_mesh
def rough_graded_terrain(difficulty: float, cfg: RoughGradedTerrainCfg):
    """Isaac Lab's random-uniform rough field (hf_terrains.random_uniform_terrain: a height drawn every
    ``downsampled_scale`` from ``noise_range[0]`` up in ``noise_step`` steps, spline-interpolated to the grid)
    with two changes: the top height comes from the difficulty (``rough_top_m``), and the field is clipped to
    [floor, top], because the spline overshoots between samples once they are further apart than the grid."""
    spacing = cfg.downsampled_scale or cfg.horizontal_scale
    if spacing < cfg.horizontal_scale:
        raise ValueError(f"bump spacing {spacing} m is finer than the grid ({cfg.horizontal_scale} m)")
    floor = cfg.noise_range[0]
    top = rough_top_m(cfg.top_range, floor, cfg.noise_step, difficulty)
    lo, hi = round(floor / cfg.vertical_scale), round(top / cfg.vertical_scale)
    levels = np.arange(lo, hi + 1, round(cfg.noise_step / cfg.vertical_scale))
    nx, ny = int(cfg.size[0] / cfg.horizontal_scale), int(cfg.size[1] / cfg.horizontal_scale)
    wd, ld = int(cfg.size[0] / spacing), int(cfg.size[1] / spacing)
    coarse = np.random.choice(levels, size=(wd, ld))  # Isaac Lab's random_uniform_terrain draws the same way
    spline = interpolate.RectBivariateSpline(np.linspace(0, cfg.size[0], wd), np.linspace(0, cfg.size[1], ld), coarse)
    fine = spline(np.linspace(0, cfg.size[0], nx), np.linspace(0, cfg.size[1], ny))
    field = np.clip(np.rint(fine), lo, hi).astype(np.int16)
    return field, _terrain_origin(field, cfg)


@configclass
class RoughGradedTerrainCfg(HfRandomUniformTerrainCfg):
    function = rough_graded_terrain
    top_range: tuple[float, float] = (0.04, 0.24)
    """Top height of the field at difficulty 0 and 1, in m (``noise_range[1]`` is not used)."""
    spacing_range: tuple[float, float] | None = None
    """Bump spacing (``downsampled_scale``) drawn uniformly per tile, in m (None: ``downsampled_scale``)."""


class AlternatingTerrainGenerator(TerrainGenerator):
    cfg: AlternatingTerrainGeneratorCfg

    def _add_terrain_border(self):
        """Isaac Lab always adds the flat border; at border_width 0 it would be zero-thickness boxes. None:
        the grid is the whole map (terrains.no_outer_border, Sky 2026-12-07)."""
        if self.cfg.border_width > 0:
            super()._add_terrain_border()

    def _tile_cfg(self, cfg):
        """This tile's sub-terrain cfg: a stairs tile gets its own tread depth, a graded rough tile its own
        bump spacing."""
        lo_hi = self.cfg.step_width_range
        if lo_hi is not None and hasattr(cfg, "step_width"):
            tile = copy.deepcopy(cfg)
            tile.step_width = float(self.np_rng.uniform(*lo_hi))
            return tile
        spacing = getattr(cfg, "spacing_range", None)
        if spacing is not None:
            tile = copy.deepcopy(cfg)
            tile.downsampled_scale = float(self.np_rng.uniform(*spacing))
            return tile
        return cfg

    def _generate_curriculum_terrains(self):
        layout = tile_layout(self.cfg)  # [row][col] -> sub-terrain name (roboforge.terrains)
        cfgs = self.cfg.sub_terrains

        lower, upper = self.cfg.difficulty_range
        for col in range(self.cfg.num_cols):
            for row in range(self.cfg.num_rows):
                name = layout[row][col]
                if self.cfg.row_difficulties is not None:  # exact, one per row (rf climb)
                    difficulty = self.cfg.row_difficulties[row]
                else:
                    difficulty = lower + (upper - lower) * (row + self.np_rng.uniform()) / self.cfg.num_rows
                tile = self._tile_cfg(cfgs[name])
                mesh, origin = self._get_terrain_mesh(difficulty, tile)
                self._add_sub_terrain(mesh, origin, row, col, tile)


@configclass
class AlternatingTerrainGeneratorCfg(TerrainGeneratorCfg):
    class_type: type | str = f"{__name__}:AlternatingTerrainGenerator"
    alternate: tuple[str, str] | None = None
    """Two sub-terrain names laid out as a checkerboard within their shared columns (curriculum mode)."""
    step_width_range: tuple[float, float] | None = None
    """Tread depth drawn uniformly per stairs tile, in m (None: each sub-terrain's own ``step_width``)."""
    row_difficulties: tuple[float, ...] | None = None
    """One exact difficulty per row instead of a random draw within the row's band (measurement grids)."""
    scatter: tuple[str, int] | None = None
    """(name, k): that sub-terrain on every k-th tile, where (col + 2 row) % k == 0, the rest by columns
    (curriculum mode). Its proportion must be 1/k. For k >= 4 no two of its tiles touch, corners included."""
