"""Isaac Lab terrain generator with checkerboard alternation of two tile types.

Isaac Lab's curriculum generator gives every column ONE tile type (by proportion), so stairs-up
tiles end up in one block of columns and stairs-down in another. This subclass treats a named
pair of sub-terrains (e.g. stairs_up / stairs_down) as one column group and alternates the two
tile by tile, by the parity of (row + col): a checkerboard in both directions. Everything else
(difficulty per row, other tile types, origins, border) is Isaac Lab's own code path.

It also draws each stairs tile's tread depth from ``step_width_range`` (Isaac Lab's stairs take
one fixed ``step_width``), so treads differ tile to tile as risers already do.

Imported by Isaac Lab through ``class_type`` (a string), so ``roboforge.terrains`` itself stays
free of Isaac Lab imports until a terrain is actually built.
"""

from __future__ import annotations

import copy

from isaaclab.terrains import TerrainGenerator, TerrainGeneratorCfg
from isaaclab.utils import configclass

from roboforge.terrains import tile_layout


class AlternatingTerrainGenerator(TerrainGenerator):
    cfg: AlternatingTerrainGeneratorCfg

    def _tile_cfg(self, cfg):
        """This tile's sub-terrain cfg: a stairs tile gets its own tread depth."""
        lo_hi = self.cfg.step_width_range
        if lo_hi is None or not hasattr(cfg, "step_width"):
            return cfg
        tile = copy.deepcopy(cfg)
        tile.step_width = float(self.np_rng.uniform(*lo_hi))
        return tile

    def _generate_curriculum_terrains(self):
        layout = tile_layout(self.cfg)  # [row][col] -> sub-terrain name (roboforge.terrains)
        cfgs = self.cfg.sub_terrains

        lower, upper = self.cfg.difficulty_range
        for col in range(self.cfg.num_cols):
            for row in range(self.cfg.num_rows):
                name = layout[row][col]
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
