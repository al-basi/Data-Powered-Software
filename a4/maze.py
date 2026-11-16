"""Maze graph and pellet map, read from the first screen of an episode.

The 150 pellets sit on a regular grid (8 px apart horizontally, 12 px vertically, with
one extra column in the middle of the maze). Every grid point that is not inside a wall
is a node; two neighbouring nodes are joined when the straight corridor between them is
free of wall pixels. Rows that are open at both screen edges are joined by a tunnel.
Shortest maze distances and the first move along a shortest path are precomputed.
"""
from collections import deque

import numpy as np
from scipy import ndimage

WALL_RGB = (228, 111, 111)  # walls and pellets share this colour in the maze area
PLAY_H = 172                # rows of the screen that show the maze
XS = np.array([9.5 + 8 * k for k in range(9)] + [79.5] + [85.5 + 8 * k for k in range(9)])
YS = np.array([7.5 + 12 * k for k in range(14)])

# RAM -> screen pixel centre, fitted on 3 000 frames (max error about 3 px, the sprite's mouth)
def ram_to_px(x, y):
    return x - 8.3, y + 5.6

UP, RIGHT, LEFT, DOWN = 1, 2, 3, 4   # action ids (config.ACTIONS)
_DIRS = {UP: (-1, 0), RIGHT: (0, 1), LEFT: (0, -1), DOWN: (1, 0)}
INF = 10_000


# Maze graph read from the first frame: walls, pellets, nodes, edges and all-pairs maze distances.
class Maze:
    def __init__(self, frame):
        f = frame[:PLAY_H]
        pink = np.all(f == WALL_RGB, axis=-1)
        lab, n = ndimage.label(pink)
        sizes = ndimage.sum(pink, lab, range(1, n + 1))
        # walls are the large blobs; pellets are 8 px, blinking power pellets 28 px
        self.wall = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s > 40])

        # pellets: 2x4 pink blobs
        boxes = ndimage.find_objects(lab)
        pel = []
        for i, s in enumerate(sizes):
            if s == 8:
                sl = boxes[i]
                pel.append(((sl[1].start + sl[1].stop - 1) / 2, (sl[0].start + sl[0].stop - 1) / 2))
        self.pellet_px = np.array(pel)  # (x, y) pixel centres

        # nodes
        self.node_id = -np.ones((len(YS), len(XS)), int)
        self.node_rc = []
        for r, y in enumerate(YS):
            for c, x in enumerate(XS):
                if self._free(x, y):
                    self.node_id[r, c] = len(self.node_rc)
                    self.node_rc.append((r, c))
        self.n = len(self.node_rc)
        self.node_px = np.array([(XS[c], YS[r]) for r, c in self.node_rc])

        # edges: neighbours[node] = {action: node}
        self.nbr = [dict() for _ in range(self.n)]
        for i, (r, c) in enumerate(self.node_rc):
            if c + 1 < len(XS) and self.node_id[r, c + 1] >= 0 and self._seg(XS[c], YS[r], XS[c + 1], YS[r]):
                j = self.node_id[r, c + 1]
                self.nbr[i][RIGHT] = j
                self.nbr[j][LEFT] = i
            if r + 1 < len(YS) and self.node_id[r + 1, c] >= 0 and self._seg(XS[c], YS[r], XS[c], YS[r + 1]):
                j = self.node_id[r + 1, c]
                self.nbr[i][DOWN] = j
                self.nbr[j][UP] = i
        for r, y in enumerate(YS):  # tunnels
            a, b = self.node_id[r, 0], self.node_id[r, -1]
            if a >= 0 and b >= 0 and self._free(1, y) and self._free(158, y):
                self.nbr[a][LEFT] = b
                self.nbr[b][RIGHT] = a

        # all-pairs BFS: dist[s, t] and first move from s towards t
        self.dist = np.full((self.n, self.n), INF, np.int32)
        self.first = np.zeros((self.n, self.n), np.int8)
        for s in range(self.n):
            self.dist[s, s] = 0
            q = deque()
            for a, j in self.nbr[s].items():
                if self.dist[s, j] == INF:
                    self.dist[s, j] = 1
                    self.first[s, j] = a
                    q.append(j)
            while q:
                u = q.popleft()
                for j in self.nbr[u].values():
                    if self.dist[s, j] == INF:
                        self.dist[s, j] = self.dist[s, u] + 1
                        self.first[s, j] = self.first[s, u]
                        q.append(j)

        # pellet -> node
        self.pellet_node = np.array([self.nearest_node(x, y) for x, y in self.pellet_px])

        # pixel -> nearest node lookup (distance in grid steps, 8 px across, 12 px down)
        gy, gx = np.mgrid[0:PLAY_H, 0:160]
        d = (np.abs(gx[..., None] + 0.5 - self.node_px[:, 0]) / 8
             + np.abs(gy[..., None] + 0.5 - self.node_px[:, 1]) / 12)
        self._lookup = d.argmin(-1).astype(np.int16)

    # True if the 2x2 pixel block at (x, y) has no wall.
    def _free(self, x, y):
        xi, yi = int(round(x - .5)), int(round(y - .5))
        return not self.wall[yi:yi + 2, xi:xi + 2].any()

    # True if the straight line between two points never touches a wall.
    def _seg(self, x0, y0, x1, y1):
        m = int(max(abs(x1 - x0), abs(y1 - y0)))
        return all(self._free(x0 + t * (x1 - x0), y0 + t * (y1 - y0)) for t in np.linspace(0, 1, m + 1))

    # Closest node to a pixel (in grid steps: 8 px across, 12 px down).
    def nearest_node(self, px, py):
        d = np.abs(self.node_px[:, 0] - px) / 8 + np.abs(self.node_px[:, 1] - py) / 12
        return int(d.argmin())

    # Same as nearest_node, via the precomputed lookup table (fast, used every decision).
    def node_at(self, px, py):
        xi = int(min(max(px, 0), 159))
        yi = int(min(max(py, 0), PLAY_H - 1))
        return int(self._lookup[yi, xi])
