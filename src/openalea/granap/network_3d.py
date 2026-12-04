"""
3D hydraulic network of an extruded segment (see doc/NETWORK_3D_PLAN.md).

The 3D segment (:func:`generate_cell_3d.generate_cells_3d`) stacks rows of each
2D cell along Z, every row reusing the SAME 2D section.  So every 3D wall is a
2D wall times a height interval, and the 3D network is *lifted* from the 2D
walls and junctions (:func:`anatomy_writer.build_wall_registry`) by interval
arithmetic on the rows -- exact, no 3D geometry matching.

Node indexing follows the MECHA convention of the 2D network
(:mod:`network_base`): walls, then junctions, then cells.

Walls (``kind``):
  - ``side``  -- a 2D wall over the height where the rows of its two cells (or
    its one cell, on the organ surface) overlap; ``orientation="lateral"``,
    area = 2D length x height.
  - ``end``   -- between two consecutive rows of one 2D cell (or two vessel
    elements); ``orientation="axial"``, area = the cell's area.
  - ``face``  -- the bottom of the first row / the top of the last row, where
    the segment meets the next one; ``boundary=True``.

Junctions (``kind``):
  - ``vertical`` -- a 2D junction over the height between two consecutive row
    boundaries of any cell around it (where side walls meet);
  - ``rim``      -- a 2D wall at a row boundary of one of its cells (where an end
    wall or a face meets the side walls).

Edges use the 2D ``path`` names -- ``membrane`` (cell - wall), ``wall`` (wall -
junction), ``plasmodesmata`` (cell - cell) -- plus ``orientation`` and
``area``, so ``fill_matrix(K, label, "cortex-endodermis")`` keeps its meaning.

Wall thickness, as in 2D: a side wall is the sum of ``cell_wall_thickness`` of
the cells on each side, plus ``"outerwall"`` on the surface; an end wall the
sum of ``end_wall_thickness`` of the rows below and above; a face the
``end_wall_thickness`` of its one row (the other half belongs to the next
segment).  Types missing from a dict take its ``"default"`` (logged).

Intercellular space (``rounding``, off by default; see
doc/INTERCELLULAR_3D_PLAN.md and :mod:`intercellular_3d`): the cells of the
listed tissues are rounded by a fraction of their diameter, so the walls
between two of them shrink. A side wall's area becomes the contact the two
rounded cells keep over its height; an end wall's, the overlap of the two
rounded ends.  A wall with no contact left is not built: the two cells are no
longer connected there.  Walls against another tissue are not reduced
(space opens only between rounded cells, as in 2D).  ``intercellular_report``
counts what was changed.  ``space_pieces`` lists the space (not network
nodes yet): one ``channel`` per vertical junction piece where rounded cells
meet, over the height where they are away from their rounded ends; one
``ring`` per cell end, the space within ``r`` of it (rings of neighbouring
files that overlap in height are one piece).

Plasmodesmata need a contact surface: any wall between two cells (rounded or
not) with less area than ``min_plasmodesmata_area`` (1 µm^2 by default) keeps
its apoplastic path but gets no plasmodesmata.  0 = every wall gets them.
"""

import logging
from bisect import bisect_right
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import unary_union
from shapely.prepared import prep

from openalea.granap.network_base import AbstractNetwork
from openalea.granap.intercellular_3d import (RoundedCell, border_region, contact_area,
                                              end_wall_area, integrate_over_z, junction_pocket,
                                              rounding_radius)

log = logging.getLogger(__name__)

Thickness = Union[float, Dict[str, float]]

#: Smallest wall area (mm^2) that carries plasmodesmata: 1 µm^2, about one
#: small pit field.
DEFAULT_MIN_PLASMODESMATA_AREA = 1e-6

# 2D junctions are keyed by their coordinates rounded to 1e-6 mm
# (anatomy_writer): a pocket "reaches" a junction within twice that.
JUNCTION_KEY_TOL = 2e-6


def _merge_breaks(values, tol: float) -> List[float]:
    """Sorted ``values`` with any value within ``tol`` of the previous kept one dropped."""
    out: List[float] = []
    for v in sorted(values):
        if not out or v - out[-1] > tol:
            out.append(v)
    return out


class Network3D(AbstractNetwork):
    """The hydraulic network of a :class:`Cells3DResult`.

    Args:
        result: a 3D segment from ``organ.generate_cells_3d(...)`` (needs its
            ``section`` and the per-cell ``cell_2d``/``row``/``z0``/``z1``).
        cell_wall_thickness: per-type thickness of the side walls (the 2D
            ``DEFAULT_CELL_WALL_THICKNESS`` by default), or one value for all.
        end_wall_thickness: per-type thickness of the end walls and faces;
            ``None`` = the same as ``cell_wall_thickness``.
        rounding: ``{tissue: fraction}``; the cells of each tissue are rounded
            by ``fraction`` x their diameter (intercellular space). ``None``
            or ``{}``: no rounding, the walls of the prisms.
        min_plasmodesmata_area: a wall between two cells with less area than
            this (mm^2) gets no plasmodesmata (its membranes stay). 0 = no limit.
    """

    # Read by consumers (MECHA) to switch to their 3D path; a 2D network has none.
    dimension = 3

    def __init__(self, result, cell_wall_thickness: Optional[Thickness] = None,
                 end_wall_thickness: Optional[Thickness] = None,
                 rounding: Optional[Dict[str, float]] = None,
                 min_plasmodesmata_area: float = DEFAULT_MIN_PLASMODESMATA_AREA):
        super().__init__()
        self._cells_table = None
        from openalea.granap.anatomy_writer import DEFAULT_CELL_WALL_THICKNESS
        if result.section is None:
            raise ValueError("Network3D needs a Cells3DResult built with its 2D section "
                             "(organ.generate_cells_3d).")
        self.result = result
        self.cell_wall_thickness = (DEFAULT_CELL_WALL_THICKNESS if cell_wall_thickness is None
                                    else cell_wall_thickness)
        self.end_wall_thickness = (self.cell_wall_thickness if end_wall_thickness is None
                                   else end_wall_thickness)
        bad = {t: f for t, f in (rounding or {}).items() if f < 0}
        if bad:
            raise ValueError(f"rounding fractions must be >= 0, got {bad}")
        self.rounding = {t: float(f) for t, f in (rounding or {}).items() if f > 0}
        if min_plasmodesmata_area < 0:
            raise ValueError(f"min_plasmodesmata_area must be >= 0, got {min_plasmodesmata_area}")
        self.min_plasmodesmata_area = float(min_plasmodesmata_area)
        #: walls between two cells that got no plasmodesmata (too small)
        self.walls_without_plasmodesmata = 0
        #: intercellular space pieces (step 3; not network nodes yet)
        self.space_pieces: List[dict] = []
        self.intercellular_report = dict(rounded_cells=0, side_walls_reduced=0,
                                         side_walls_lost=0, end_walls_reduced=0,
                                         cell_pairs_rounded=0, cell_pairs_disconnected=0,
                                         cell_pairs_without_plasmodesmata=0, channels=0,
                                         rings=0, rings_merged=0)
        self._build_anatnetwork()

    # ------------------------------------------------------------------
    def _build_anatnetwork(self, air_link_radius: Optional[float] = None) -> None:
        """Populate ``self.graph`` (``air_link_radius`` is unused: no air links in 3D)."""
        from openalea.granap.anatomy_writer import build_wall_registry

        res = self.result
        cells3d = res.cells
        reg = build_wall_registry(res.section, self.cell_wall_thickness)
        if reg is None or not cells3d:
            return
        gdf = reg.cells_gdf
        tol = 1e-9 * max(res.z_max - res.z_min, 1e-12)
        missing = set()

        def thick(table: Thickness, c_type: str) -> float:
            if isinstance(table, dict):
                if c_type not in table:
                    missing.add(c_type)
                return float(table.get(c_type, table.get("default", 1)))
            return float(table)

        # ---- the rows of each 2D cell, bottom to top -------------------
        rows: Dict[int, List[int]] = {}
        for k, c in enumerate(cells3d):
            rows.setdefault(c["cell_2d"], []).append(k)
        for c2d in rows:
            rows[c2d].sort(key=lambda k: cells3d[k]["z0"])
        row_starts = {c2d: [cells3d[k]["z0"] for k in ks] for c2d, ks in rows.items()}
        breaks = {c2d: _merge_breaks([cells3d[k]["z0"] for k in ks] + [cells3d[ks[-1]]["z1"]], tol)
                  for c2d, ks in rows.items()}

        def row_at(c2d: int, z: float) -> int:
            """The 3D cell of 2D cell ``c2d`` whose row holds height ``z``."""
            ks = rows[c2d]
            return ks[max(0, bisect_right(row_starts[c2d], z) - 1)]

        walls2d = [w for w in reg.walls.values() if all(c in rows for c in w["cells"])]
        walls_of_cell: Dict[int, List[int]] = {}
        walls_at_junction: Dict[tuple, List[int]] = {}
        for wi, w in enumerate(walls2d):
            for c in w["cells"]:
                walls_of_cell.setdefault(c, []).append(wi)
            for j in {w["junc_start"], w["junc_end"]}:
                walls_at_junction.setdefault(j, []).append(wi)

        centroid = {c2d: gdf.loc[c2d, "geometry"].centroid for c2d in rows}
        area2d = {c2d: cells3d[ks[0]]["volume"] / (cells3d[ks[0]]["z1"] - cells3d[ks[0]]["z0"])
                  for c2d, ks in rows.items()}
        perimeter2d = {c2d: gdf.loc[c2d, "geometry"].length for c2d in rows}

        # ---- rounded cells (intercellular space) ------------------------
        rounded = self._rounded_cells(rows, cells3d, gdf, walls2d, walls_of_cell, tol)
        report = self.intercellular_report
        pair_walls: Dict[tuple, List[float]] = {}   # rounded cell pair -> wall areas
        wall_line = {}

        def line_of(wi):
            if wi not in wall_line:
                wall_line[wi] = LineString(walls2d[wi]["coords"])
            return wall_line[wi]

        # ---- walls ------------------------------------------------------
        wall_nodes: List[dict] = []      # attributes, in id order
        wall_cells: List[List[int]] = []  # 3D cell indices on each side
        wall_breaks: List[List[float]] = []  # per 2D wall: its breakpoints

        # side pieces
        side_of: Dict[int, List[Tuple[float, float, int]]] = {}  # 2D wall -> [(z0, z1, wall id)]
        for wi, w in enumerate(walls2d):
            zs = _merge_breaks([z for c in w["cells"] for z in breaks[c]], tol)
            wall_breaks.append(zs)
            mx, my = w["midpoint"]
            for z0, z1 in zip(zs, zs[1:]):
                zm = 0.5 * (z0 + z1)
                ks = [row_at(c, zm) for c in w["cells"]]
                t = sum(thick(self.cell_wall_thickness, cells3d[k]["type"]) for k in ks)
                if len(ks) == 1:
                    t += thick(self.cell_wall_thickness, "outerwall")
                area = w["length"] * (z1 - z0)
                reduced = len(ks) == 2 and all(k in rounded for k in ks)
                if reduced:
                    area = contact_area(rounded[ks[0]], rounded[ks[1]], z0, z1, line_of(wi))
                    report["side_walls_reduced"] += 1
                    pair_walls.setdefault(tuple(sorted(ks)), []).append(area)
                    if area <= 0:
                        report["side_walls_lost"] += 1
                        continue
                wid = len(wall_nodes)
                wall_nodes.append(dict(kind="side", orientation="lateral",
                                       position=(mx, my, zm), length=w["length"],
                                       height=z1 - z0, area=area,
                                       wall_thickness=t, z0=z0, z1=z1, wall_2d=w["id"],
                                       rounded=reduced))
                wall_cells.append(ks)
                side_of.setdefault(wi, []).append((z0, z1, wid))

        # end walls and faces: (2D cell, z) -> wall id
        axial_at: Dict[Tuple[int, float], int] = {}
        for c2d, zs in breaks.items():
            cx, cy = centroid[c2d].x, centroid[c2d].y
            for i, z in enumerate(zs):
                below = row_at(c2d, z - tol) if i > 0 else None
                above = row_at(c2d, z + tol) if i < len(zs) - 1 else None
                ks = [k for k in (below, above) if k is not None]
                t = sum(thick(self.end_wall_thickness, cells3d[k]["type"]) for k in ks)
                face = len(ks) == 1
                area = area2d[c2d]
                reduced = not face and all(k in rounded for k in ks)
                if reduced:
                    area = end_wall_area(rounded[below], rounded[above])
                    report["end_walls_reduced"] += 1
                    pair_walls.setdefault(tuple(sorted(ks)), []).append(area)
                wid = len(wall_nodes)
                wall_nodes.append(dict(kind="face" if face else "end", orientation="axial",
                                       position=(cx, cy, z), length=perimeter2d[c2d],
                                       area=area, wall_thickness=t, z=z,
                                       cell_2d=c2d, boundary=face, rounded=reduced))
                wall_cells.append(ks)
                axial_at[(c2d, z)] = wid

        # ---- junctions --------------------------------------------------
        junc_nodes: List[dict] = []
        vertical_of: Dict[tuple, List[Tuple[float, float, int]]] = {}  # 2D junction -> pieces
        for j, wis in walls_at_junction.items():
            cells_here = {c for wi in wis for c in walls2d[wi]["cells"]}
            zs = _merge_breaks([z for c in cells_here for z in breaks[c]], tol)
            for z0, z1 in zip(zs, zs[1:]):
                jid = len(junc_nodes)
                junc_nodes.append(dict(kind="vertical", position=(j[0], j[1], 0.5 * (z0 + z1)),
                                       length=z1 - z0, z0=z0, z1=z1,
                                       junction_2d=reg.junction_ids[j]))
                vertical_of.setdefault(j, []).append((z0, z1, jid))
        if rounded:
            self._junction_channels(vertical_of, walls_at_junction, walls2d, rows, row_at,
                                    rounded, gdf, reg.junction_ids)
            self._end_rings(rows, row_at, rounded, gdf, walls_of_cell, walls_at_junction,
                            walls2d, cells3d)
        rim_at: Dict[Tuple[int, float], int] = {}  # (2D wall index, z) -> junction id
        for wi, zs in enumerate(wall_breaks):
            w = walls2d[wi]
            mx, my = w["midpoint"]
            for z in zs:
                rim_at[(wi, z)] = len(junc_nodes)
                junc_nodes.append(dict(kind="rim", position=(mx, my, z), length=w["length"],
                                       z=z, wall_2d=w["id"]))

        # ---- node ids ---------------------------------------------------
        n_w, n_j = len(wall_nodes), len(junc_nodes)
        self.n_walls, self.n_junctions, self.n_cells = n_w, n_j, len(cells3d)
        jnode = lambda jid: n_w + jid
        cnode = lambda k: n_w + n_j + k

        g = self.graph
        for wid, a in enumerate(wall_nodes):
            g.add_node(wid, indice=wid, type="apo", **a)
        for jid, a in enumerate(junc_nodes):
            g.add_node(jnode(jid), indice=jnode(jid), type="apo", **a)
        for k, c in enumerate(cells3d):
            c2d = c["cell_2d"]
            row = gdf.loc[c2d]
            g.add_node(cnode(k), indice=cnode(k), type="cell",
                       cgroup=row.get("cgroup", ""), cell_type=c["type"],
                       position=(centroid[c2d].x, centroid[c2d].y, 0.5 * (c["z0"] + c["z1"])),
                       area=area2d[c2d], volume=c["volume"], height=c["z1"] - c["z0"],
                       z0=c["z0"], z1=c["z1"], cell_2d=c2d, row=c["row"])

        self._wall_to_cells = {wid: [cnode(k) for k in ks] for wid, ks in enumerate(wall_cells)}

        # rounded cells: their own volume; pairs of rounded cells that lost
        # every wall, or every wall large enough for plasmodesmata
        for k, rc in rounded.items():
            g.nodes[cnode(k)]["volume"] = rc.volume()
        report["cell_pairs_rounded"] = len(pair_walls)
        report["cell_pairs_disconnected"] = sum(1 for a in pair_walls.values() if max(a) <= 0)
        report["cell_pairs_without_plasmodesmata"] = sum(
            1 for a in pair_walls.values() if max(a) < self.min_plasmodesmata_area)

        def vec(a, b):
            d = np.asarray(g.nodes[b]["position"], float) - np.asarray(g.nodes[a]["position"], float)
            return d, float(np.linalg.norm(d))

        def link_wall(wid: int, jid: int, contact: float) -> None:
            d, dist = vec(wid, jnode(jid))
            g.add_edge(jnode(jid), wid, path="wall", length=contact, dist=dist, d_vec=d,
                       wall_thickness=wall_nodes[wid]["wall_thickness"],
                       orientation=wall_nodes[wid]["orientation"])

        # ---- edges: apoplast (wall - junction) --------------------------
        for wi, pieces in side_of.items():
            w = walls2d[wi]
            for z0, z1, wid in pieces:
                for j in {w["junc_start"], w["junc_end"]}:
                    for jz0, jz1, jid in vertical_of[j]:
                        if jz0 >= z0 - tol and jz1 <= z1 + tol:
                            link_wall(wid, jid, jz1 - jz0)
                for z in (z0, z1):
                    link_wall(wid, rim_at[(wi, z)], w["length"])
        def rim_near(wi: int, z: float) -> Optional[int]:
            """The rim of 2D wall ``wi`` at height ``z`` -- the wall's breakpoint
            within ``tol`` of it (merging may have kept a neighbour's value)."""
            zs = wall_breaks[wi]
            i = bisect_right(zs, z + tol) - 1
            return rim_at[(wi, zs[i])] if i >= 0 and abs(zs[i] - z) <= tol else None

        for (c2d, z), wid in axial_at.items():
            for wi in walls_of_cell.get(c2d, []):
                rim = rim_near(wi, z)
                if rim is not None:
                    link_wall(wid, rim, walls2d[wi]["length"])

        # ---- edges: membrane (cell - wall) and plasmodesmata (cell - cell)
        for wid, ks in enumerate(wall_cells):
            a = wall_nodes[wid]
            for k in ks:
                d, dist = vec(cnode(k), wid)
                g.add_edge(cnode(k), wid, path="membrane", length=a["length"], area=a["area"],
                           dist=dist, d_vec=d, wall_thickness=a["wall_thickness"],
                           orientation=a["orientation"])
            if len(ks) == 2 and a["area"] < self.min_plasmodesmata_area:
                self.walls_without_plasmodesmata += 1
            elif len(ks) == 2:
                u, v = cnode(ks[0]), cnode(ks[1])
                d, dist = vec(u, v)
                if g.has_edge(u, v):        # two 2D walls between the same pair of rows
                    e = g.edges[u, v]
                    e["area"] += a["area"]
                    e["length"] += a["length"]
                else:
                    g.add_edge(u, v, path="plasmodesmata", length=a["length"], area=a["area"],
                               dist=dist, d_vec=d, orientation=a["orientation"])

        if missing:
            log.info("Network3D: no wall thickness for %s; using the 'default' entry.",
                     ", ".join(sorted(missing)))
        if self.rounding:
            log.info("Network3D: intercellular space in %s: %s",
                     ", ".join(sorted(self.rounding)), report)
        if self.walls_without_plasmodesmata:
            log.info("Network3D: %d wall(s) under %g mm^2 get no plasmodesmata.",
                     self.walls_without_plasmodesmata, self.min_plasmodesmata_area)

    def _rounded_cells(self, rows, cells3d, gdf, walls2d, walls_of_cell, tol):
        """``{3D cell index: RoundedCell}`` for the cells of the rounded tissues."""
        if not self.rounding:
            return {}
        res = self.result
        diameter = res.section["cell_diameter"]
        types2d = res.section["type"]
        out = {}
        for c2d, ks in rows.items():
            # by the 2D tissue; rows retyped in 3D (aerenchyma "after") are
            # skipped below, their interaction with the space is step 6
            f = self.rounding.get(types2d.loc[c2d])
            if not f:
                continue
            poly = gdf.loc[c2d, "geometry"]
            if poly.geom_type != "Polygon":
                poly = max(poly.geoms, key=lambda g: g.area)
            r = rounding_radius(poly, float(diameter.loc[c2d]), f)
            # border: the walls of this cell that do not face another rounded cell
            border = []
            for wi in walls_of_cell.get(c2d, []):
                others = [c for c in walls2d[wi]["cells"] if c != c2d]
                if not others or any(types2d.loc[o] not in self.rounding for o in others):
                    border.append(LineString(walls2d[wi]["coords"]))
            fixed = border_region(poly, border, r)
            for k in ks:
                c = cells3d[k]
                if c["type"] != types2d.loc[c2d]:
                    continue
                lo, hi = c["z0"] > res.z_min + tol, c["z1"] < res.z_max - tol
                n_ends = int(lo) + int(hi)
                rk = min(r, (c["z1"] - c["z0"]) / n_ends) if n_ends else r
                out[k] = RoundedCell(poly, c["z0"], c["z1"], rk, round_bottom=lo,
                                     round_top=hi, fixed=fixed)
        self.intercellular_report["rounded_cells"] = len(out)
        return out

    def _junction_channels(self, vertical_of, walls_at_junction, walls2d, rows, row_at,
                           rounded, gdf, junction_ids):
        """Fill ``self.space_pieces`` with the channels along the 2D junctions.

        One channel per vertical junction piece (option A: a channel is cut at
        every end of a cell around its junction), over the part of the piece
        where every cell around it is away from its rounded ends: there the
        sections are constant, so the channel is a prism of the pocket.  The
        end zones belong to the horizontal channels at the cell ends (step 3b).
        """
        polygon = self._polygon_getter(gdf)
        pockets = {}   # (junction, (3D cell, r) ...) -> pocket; rows of one file share it
        for j, pieces in vertical_of.items():
            wis = walls_at_junction[j]
            cells_here = sorted({c for wi in wis for c in walls2d[wi]["cells"]})
            others = {walls2d[wi][end] for wi in wis for end in ("junc_start", "junc_end")} - {j}
            for z0, z1, jid in pieces:
                ks = [row_at(c, 0.5 * (z0 + z1)) for c in cells_here]
                if sum(k in rounded for k in ks) < 2:
                    continue
                # where every rounded cell around is in its constant middle part
                lo, hi = z0, z1
                for k in ks:
                    rc = rounded.get(k)
                    if rc is None or rc.r == 0:
                        continue
                    if rc.round_bottom:
                        lo = max(lo, rc.z0 + rc.r)
                    if rc.round_top:
                        hi = min(hi, rc.z1 - rc.r)
                if hi <= lo:
                    continue
                key = (j, tuple((c, rounded[k].r if k in rounded else 0.0)
                                for c, k in zip(cells_here, ks)))
                if key not in pockets:
                    secs = [rounded[k].middle() if k in rounded else polygon(c)
                            for c, k in zip(cells_here, ks)]
                    pockets[key] = (junction_pocket(j, [polygon(c) for c in cells_here], secs,
                                                    reach=JUNCTION_KEY_TOL), secs)
                pocket, secs = pockets[key]
                if pocket is None:
                    continue
                tol = 1e-6 * np.sqrt(pocket.area)
                # the cells whose rounded surface lines the pocket, and how much
                lining = {k: float(pocket.boundary.intersection(s.buffer(tol)).length) * (hi - lo)
                          for k, s in zip(ks, secs) if k in rounded}
                self.space_pieces.append(dict(
                    kind="channel", junction_2d=junction_ids[j], junction=jid,
                    z0=lo, z1=hi, area=float(pocket.area), volume=float(pocket.area) * (hi - lo),
                    lining={k: a for k, a in lining.items() if a > 0},
                    # other junctions this pocket reaches: a wall between them vanished (step 3c)
                    reaches=sorted(junction_ids[o] for o in others
                                   if pocket.distance(Point(o)) <= JUNCTION_KEY_TOL)))
        self.intercellular_report["channels"] = len(self.space_pieces)

    @staticmethod
    def _polygon_getter(gdf):
        """``polygon(c2d)``: the 2D cell's polygon (its largest part), cached."""
        cache = {}

        def polygon(c2d):
            if c2d not in cache:
                p = gdf.loc[c2d, "geometry"]
                cache[c2d] = p if p.geom_type == "Polygon" else max(p.geoms, key=lambda g: g.area)
            return cache[c2d]
        return polygon

    def _end_rings(self, rows, row_at, rounded, gdf, walls_of_cell, walls_at_junction,
                   walls2d, cells3d):
        """Add to ``self.space_pieces`` the rings at the cell ends (option A:
        one piece per cell end).

        A ring is the space that touches the prism of a file, within ``r`` of
        one of its cell ends (the height the channels leave out): what the two
        rows lose there, and the pockets at the file's corners.  Rings of
        neighbouring files whose heights overlap are one piece.  The volume is
        the ring's area integrated over z (:func:`integrate_over_z`).
        """
        polygon = self._polygon_getter(gdf)

        def around(c2d):
            juncs = {walls2d[wi][e] for wi in walls_of_cell.get(c2d, [])
                     for e in ("junc_start", "junc_end")}
            return {c for j in juncs for wi in walls_at_junction[j] for c in walls2d[wi]["cells"]}

        # every cell end with a rounded side: (2D cell, z of the end, z0, z1, rows)
        ends = []
        for c2d, ks in rows.items():
            for below, above in zip(ks, ks[1:]):
                zb = cells3d[above]["z0"]
                rb = rounded[below].r if below in rounded and rounded[below].round_top else 0.0
                ra = rounded[above].r if above in rounded and rounded[above].round_bottom else 0.0
                if rb > 0 or ra > 0:
                    ends.append((c2d, zb, zb - rb, zb + ra, (below, above)))
        if not ends:
            return
        nbrs = {c2d: around(c2d) for c2d in {e[0] for e in ends}}

        # rings of neighbouring files that overlap in height are one piece
        parent = list(range(len(ends)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        by_cell: Dict[int, List[int]] = {}
        for i, e in enumerate(ends):
            by_cell.setdefault(e[0], []).append(i)
        for i, (c2d, _, lo, hi, _) in enumerate(ends):
            for n in nbrs[c2d] - {c2d}:
                for j in by_cell.get(n, []):
                    if ends[j][2] < hi and ends[j][3] > lo:
                        parent[find(i)] = find(j)
        groups: Dict[int, List[int]] = {}
        for i in range(len(ends)):
            groups.setdefault(find(i), []).append(i)

        n_rings = 0
        for members in groups.values():
            mem = [ends[i] for i in members]
            lo, hi = min(e[2] for e in mem), max(e[3] for e in mem)
            band = sorted(set().union(*(nbrs[e[0]] for e in mem)))
            tol = 1e-9 * np.sqrt(max(polygon(c).area for c in band))
            breaks = {lo, hi} | {z for e in mem for z in (e[1], e[2], e[3])}
            for c in band:                       # where the cells around change regime
                for k in rows[c]:
                    if k in rounded:
                        breaks |= {z for z in rounded[k].zone_breaks() if lo < z < hi}
            # each ending file, grown by a hair: a piece of space touches it
            # when it overlaps it or meets it at a corner
            touch = {e[0]: prep(polygon(e[0]).buffer(2 * tol)) for e in mem}
            cache = {}

            def pieces(c, k, z):
                """The space inside 2D cell ``c`` (row ``k``) at ``z``: its polygon
                minus its section grown by ``tol`` (which removes the float
                slivers along flat walls); cached where it does not change."""
                rc = rounded.get(k)
                if rc is None:
                    return []
                varying = rc.rho(z) < rc.r
                if not varying and (c, k) in cache:
                    return cache[(c, k)]
                gap = polygon(c).difference(rc.section(z).buffer(tol))
                out = [g for g in getattr(gap, "geoms", [gap])
                       if g.geom_type == "Polygon" and g.area > tol * tol]
                if not varying:
                    cache[(c, k)] = out
                return out

            def ring_at(z):
                """The pieces of space that touch a file ending near ``z``."""
                targets = [touch[e[0]] for e in mem if e[2] <= z <= e[3]]
                if not targets:
                    return []
                return [g for c in band for g in pieces(c, row_at(c, z), z)
                        if any(t.intersects(g) for t in targets)]

            def area(z):
                return float(sum(g.area for g in ring_at(z)))

            volume = integrate_over_z(area, sorted(breaks))
            if volume <= 0:
                continue
            # the cells whose surface lines the ring, read in each half of
            # every end zone
            lining = set()
            for e in mem:
                for z in (0.5 * (e[2] + e[1]), 0.5 * (e[1] + e[3])):
                    ring = unary_union(ring_at(z))
                    if ring.is_empty:
                        continue
                    for c in band:
                        k = row_at(c, z)
                        sc = rounded[k].section(z) if k in rounded else polygon(c)
                        if ring.distance(sc) <= 2 * tol:
                            lining.add(k)
            n_rings += 1
            self.space_pieces.append(dict(
                kind="ring", z0=lo, z1=hi, volume=volume,
                ends=[(e[0], e[1]) for e in mem], lining=sorted(lining)))
        self.intercellular_report["rings"] = n_rings
        self.intercellular_report["rings_merged"] = sum(len(m) > 1 for m in groups.values())

    # ------------------------------------------------------------------
    @property
    def _cells_gdf(self):
        """One row per 3D cell, in cell-node order (row k = node
        ``n_walls + n_junctions + k``): its 2D cell's polygon and centroid
        (``geometry``, ``x``, ``y``, ``area``), its own ``type``, and
        ``id_cell`` = k, ``cell_2d``, ``row``, ``z0``, ``z1``.  The same table
        the 2D organ exposes, so consumers that read it work on both."""
        if self._cells_table is None:
            import geopandas as gpd
            section = self.result.section
            records = []
            for k, c in enumerate(self.result.cells):
                geom = section.loc[c["cell_2d"], "geometry"]
                centre = geom.centroid
                records.append(dict(id_cell=k, type=c["type"], x=centre.x, y=centre.y,
                                    area=geom.area, cell_2d=c["cell_2d"], row=c["row"],
                                    z0=c["z0"], z1=c["z1"], geometry=geom))
            self._cells_table = gpd.GeoDataFrame(records, geometry="geometry")
        return self._cells_table

    def nodes_of(self, kind: str) -> List[int]:
        """Node ids of one ``kind``: side / end / face (walls), vertical / rim
        (junctions)."""
        return [n for n, k in self.graph.nodes(data="kind") if k == kind]
