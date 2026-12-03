"""Isaac Lab terrain generator with checkerboard alternation of two tile types.

Isaac Lab's curriculum generator gives every column ONE tile type (by proportion), so stairs-up
tiles end up in one block of columns and stairs-down in another. This subclass treats a named
pair of sub-terrains (e.g. stairs_up / stairs_down) as one column group and alternates the two
tile by tile, by the parity of (row + col): a checkerboard in both directions. Everything else
(difficulty per row, other tile types, origins, border) is Isaac Lab's own code path.

Imported by Isaac Lab through ``class_type`` (a string), so ``roboforge.terrains`` itself stays
free of Isaac Lab imports until a terrain is actually built.
"""

from __future__ import annotations

import numpy as np

from isaaclab.terrains import TerrainGenerator, TerrainGeneratorCfg
from isaaclab.utils import configclass


class AlternatingTerrainGenerator(TerrainGenerator):
    cfg: AlternatingTerrainGeneratorCfg

    def _generate_curriculum_terrains(self):
        pair = self.cfg.alternate
        if not pair:
            return super()._generate_curriculum_terrains()
        names = list(self.cfg.sub_terrains)
        if not set(pair) <= set(names):
            raise ValueError(f"alternate {pair} not among sub_terrains {names}")
        cfgs = self.cfg.sub_terrains

        # column groups: the pair counts as one group (sum of both proportions), at the first pair key
        groups: list[tuple[str, ...]] = []
        for n in names:
            if n in pair:
                if pair not in groups:
                    groups.append(tuple(pair))
            else:
                groups.append((n,))
        props = np.array([sum(cfgs[n].proportion for n in g) for g in groups], dtype=float)
        props /= props.sum()
        col_group = [int(np.min(np.where(i / self.cfg.num_cols + 0.001 < np.cumsum(props))[0]))
                     for i in range(self.cfg.num_cols)]

        lower, upper = self.cfg.difficulty_range
        for col in range(self.cfg.num_cols):
            group = groups[col_group[col]]
            for row in range(self.cfg.num_rows):
                name = group[(row + col) % 2] if len(group) == 2 else group[0]
                difficulty = lower + (upper - lower) * (row + self.np_rng.uniform()) / self.cfg.num_rows
                mesh, origin = self._get_terrain_mesh(difficulty, cfgs[name])
                self._add_sub_terrain(mesh, origin, row, col, cfgs[name])


@configclass
class AlternatingTerrainGeneratorCfg(TerrainGeneratorCfg):
    class_type: type | str = f"{__name__}:AlternatingTerrainGenerator"
    alternate: tuple[str, str] | None = None
    """Two sub-terrain names laid out as a checkerboard within their shared columns (curriculum mode)."""
