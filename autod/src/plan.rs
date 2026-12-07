//! Routes over the map's grid: where the duck can walk to from where it stands, and the way there.
//!
//! `docs/design/autonomous.md` §7 (`--plan-routes`). The brain's own goals are straight lines, 1 to
//! 3 m long, picked without knowing what is in the way; the obstacle gate then stops the duck at
//! the first wall. That suits a big room. In a small one, or a corridor with doorways off it,
//! nearly every straight line ends in a wall a pace away, and the floor the map has already seen
//! clear round the corner is never walked to. So: flood the floor the map has seen clear, keeping
//! the body's width off its walls, and a goal is any cell the flood reached, with the way it
//! reached it as the route.
//!
//! Pure, like the rest of the brain: a grid and a start in, a field of reachable cells out, and a
//! route to any one of them. The map chooses where to go and how; the ToF gate still decides,
//! every tick, whether the next step is clear.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::map::{Cell, Grid};

/// A wall this close to the middle of the body is in the way: the body has to be able to turn on
/// the spot there, beak and all. A cell nearer than this to a wall cell is not walked through.
/// Just under 20 cm, so that on a 5 cm grid a cell four cells from a wall is walked. On Dukki's
/// first map that keeps every passage it had seen open (56 % of the seen floor walkable); at
/// 22 cm one of them shuts (44 %).
pub const CLEARANCE_M: f64 = 0.19;
/// Walking nearer than this to a wall costs extra, so a route keeps to the middle of what room
/// there is, and takes the narrow way only when it is the only one.
const COMFORT_M: f64 = 0.35;
/// How much a step right at a wall costs against one in the open.
const CROWDING: f64 = 3.0;
/// The robot rarely stands on a cell the flood may walk: it has just been stopped by something,
/// or the map is a few centimetres out. The flood starts from the nearest such cell within this.
const START_REACH_M: f64 = 0.45;

/// The floor reachable from a start: for each cell, how far it is to walk there (metres of path,
/// crowding counted in), and which neighbour the way there comes through.
pub struct Field {
    res: f64,
    width: usize,
    height: usize,
    passable: Vec<bool>,
    /// Metres to the nearest wall, out to the comfort distance.
    wall_d: Vec<f32>,
    cost: Vec<f32>,
    parent: Vec<u32>,
    start: usize,
    centres: Vec<[f64; 2]>,
}

/// A way to a goal: the corners of it, the goal last, and its length.
#[derive(Debug, Clone, PartialEq)]
pub struct Route {
    pub waypoints: Vec<[f64; 2]>,
    pub length_m: f64,
}

const NONE: u32 = u32::MAX;

impl Field {
    /// Flood the seen floor from `from`. `shut` are points the ToF found shut (where an obstacle
    /// stopped the duck), each closing the floor within `shut_m` of it: the map may not know them.
    /// `None` when there is no walkable floor near `from`.
    pub fn flood(grid: &Grid, from: [f64; 2], shut: &[[f64; 2]], shut_m: f64) -> Option<Self> {
        let (width, height) = grid.size();
        let res = grid.res();
        let n = width * height;
        let at = |i: usize, j: usize| j * width + i;

        // Distance to the nearest wall, in cells, out to the comfort distance: a brute-force
        // stamp of every wall cell's neighbourhood. A grid is a few thousand cells.
        let reach = (COMFORT_M / res).ceil() as i64;
        let mut wall_d = vec![f32::INFINITY; n];
        let stamp = |ci: i64, cj: i64, wall_d: &mut Vec<f32>| {
            for dj in -reach..=reach {
                for di in -reach..=reach {
                    let (i, j) = (ci + di, cj + dj);
                    if i < 0 || j < 0 || i >= width as i64 || j >= height as i64 {
                        continue;
                    }
                    let d = ((di * di + dj * dj) as f32).sqrt() * res as f32;
                    let slot = &mut wall_d[at(i as usize, j as usize)];
                    *slot = slot.min(d);
                }
            }
        };
        for j in 0..height {
            for i in 0..width {
                if grid.cell(i, j) == Cell::Wall {
                    stamp(i as i64, j as i64, &mut wall_d);
                }
            }
        }
        let centres: Vec<[f64; 2]> = (0..n).map(|k| grid.centre(k % width, k / width)).collect();
        let passable: Vec<bool> = (0..n)
            .map(|k| {
                grid.cell(k % width, k / width) == Cell::Free
                    && f64::from(wall_d[k]) > CLEARANCE_M
                    && !shut
                        .iter()
                        .any(|s| (s[0] - centres[k][0]).hypot(s[1] - centres[k][1]) < shut_m)
            })
            .collect();

        // The start: the robot's own cell, or the nearest walkable one.
        let start = (0..n)
            .filter(|&k| passable[k])
            .map(|k| {
                let d = (centres[k][0] - from[0]).hypot(centres[k][1] - from[1]);
                (d, k)
            })
            .filter(|(d, _)| *d <= START_REACH_M)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, k)| k)?;

        let mut cost = vec![f32::INFINITY; n];
        let mut parent = vec![NONE; n];
        let mut heap: BinaryHeap<(Reverse<u32>, usize)> = BinaryHeap::new();
        cost[start] = 0.0;
        heap.push((Reverse(0), start));
        let key = |c: f32| (c * 10_000.0) as u32;
        while let Some((Reverse(k), cell)) = heap.pop() {
            if k > key(cost[cell]) {
                continue;
            }
            let (ci, cj) = ((cell % width) as i64, (cell / width) as i64);
            for (di, dj) in [
                (1i64, 0i64),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (1, -1),
                (-1, 1),
                (-1, -1),
            ] {
                let (i, j) = (ci + di, cj + dj);
                if i < 0 || j < 0 || i >= width as i64 || j >= height as i64 {
                    continue;
                }
                let next = at(i as usize, j as usize);
                if !passable[next] {
                    continue;
                }
                // No cutting a corner between two cells that are not both walkable.
                if di != 0
                    && dj != 0
                    && !(passable[at(i as usize, cj as usize)]
                        && passable[at(ci as usize, j as usize)])
                {
                    continue;
                }
                let step = if di != 0 && dj != 0 {
                    std::f32::consts::SQRT_2
                } else {
                    1.0
                } * res as f32;
                let near = ((COMFORT_M as f32 - wall_d[next]) / (COMFORT_M - CLEARANCE_M) as f32)
                    .clamp(0.0, 1.0);
                let c = cost[cell] + step * (1.0 + (CROWDING as f32 - 1.0) * near);
                if c < cost[next] {
                    cost[next] = c;
                    parent[next] = cell as u32;
                    heap.push((Reverse(key(c)), next));
                }
            }
        }
        Some(Self {
            res,
            width,
            height,
            passable,
            wall_d,
            cost,
            parent,
            start,
            centres,
        })
    }

    /// Every cell the flood reached, but the start: its index (for [`Self::route`]) and its
    /// middle, in the map.
    pub fn reached(&self) -> impl Iterator<Item = (usize, [f64; 2])> + '_ {
        (0..self.cost.len())
            .filter(|&k| k != self.start && self.cost[k].is_finite())
            .map(|k| (k, self.centres[k]))
    }

    /// How far it is to walk to a reached cell, metres, crowding by walls counted in.
    pub fn walk_m(&self, cell: usize) -> f64 {
        f64::from(self.cost[cell])
    }

    /// How many cells the flood reached: nothing to plan with under a handful.
    pub fn len(&self) -> usize {
        self.cost.iter().filter(|c| c.is_finite()).count()
    }

    /// The way to a reached cell: the flood's own path with every corner it does not need pulled
    /// straight, so the duck walks lines rather than a staircase of cells.
    pub fn route(&self, goal: usize) -> Option<Route> {
        if goal >= self.cost.len() || !self.cost[goal].is_finite() || goal == self.start {
            return None;
        }
        let mut cells = vec![goal];
        let mut at = goal;
        while self.parent[at] != NONE {
            at = self.parent[at] as usize;
            cells.push(at);
        }
        cells.reverse();
        let mut waypoints = Vec::new();
        let mut anchor = 0;
        while anchor + 1 < cells.len() {
            // The farthest cell along the path in a straight walkable line from the anchor — a
            // line no nearer the walls than the stretch of path it replaces, or pulling the path
            // straight would put back by the wall what the flood kept to the middle.
            let mut next = anchor + 1;
            let mut room = f32::INFINITY;
            let mut rooms = Vec::with_capacity(cells.len() - anchor);
            for &c in &cells[anchor..] {
                room = room.min(self.wall_d[c]);
                rooms.push(room);
            }
            for k in (anchor + 2..cells.len()).rev() {
                if self.sight(cells[anchor], cells[k], rooms[k - anchor]) {
                    next = k;
                    break;
                }
            }
            waypoints.push(self.centres[cells[next]]);
            anchor = next;
        }
        let mut length_m = 0.0;
        let mut from = self.centres[self.start];
        for w in &waypoints {
            length_m += (w[0] - from[0]).hypot(w[1] - from[1]);
            from = *w;
        }
        Some(Route {
            waypoints,
            length_m,
        })
    }

    /// Whether the straight line between two cells runs over walkable cells all the way, each
    /// with at least `room` metres to the nearest wall (less a cell's rounding).
    fn sight(&self, a: usize, b: usize, room: f32) -> bool {
        let room = room.min(COMFORT_M as f32) - 0.5 * self.res as f32;
        let (pa, pb) = (self.centres[a], self.centres[b]);
        let origin = [
            self.centres[0][0] - 0.5 * self.res,
            self.centres[0][1] - 0.5 * self.res,
        ];
        let length = (pb[0] - pa[0]).hypot(pb[1] - pa[1]);
        let steps = (length / (0.5 * self.res)).ceil().max(1.0) as usize;
        (0..=steps).all(|s| {
            let t = s as f64 / steps as f64;
            let p = [pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])];
            let i = ((p[0] - origin[0]) / self.res).floor();
            let j = ((p[1] - origin[1]) / self.res).floor();
            i >= 0.0
                && j >= 0.0
                && (i as usize) < self.width
                && (j as usize) < self.height
                && self.passable[j as usize * self.width + i as usize]
                && self.wall_d[j as usize * self.width + i as usize] >= room
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::tests::grid;

    /// Rows as drawn, the top row the highest y — `map::tests::grid` wants the lowest first.
    fn drawn(rows: &[&str]) -> Grid {
        let flipped: Vec<&str> = rows.iter().rev().copied().collect();
        grid(&flipped, 0.1)
    }

    /// Two rooms with a wall between them and a doorway at the top: the way from one to the other
    /// goes up, through the door and down, not through the wall.
    #[test]
    fn a_route_goes_round_the_wall_through_the_door() {
        let g = drawn(&[
            "#####################",
            "#...................#",
            "#...................#",
            "#...................#",
            "#...................#",
            "#.........#.........#",
            "#.........#.........#",
            "#.........#.........#",
            "#.........#.........#",
            "#.........#.........#",
            "#.........#.........#",
            "#.........#.........#",
            "#####################",
        ]);
        let from = [0.45, 0.45];
        let field = Field::flood(&g, from, &[], 0.0).expect("floor to stand on");
        let goal = field
            .reached()
            .min_by(|a, b| {
                let d = |p: [f64; 2]| (p[0] - 1.65).hypot(p[1] - 0.45);
                d(a.1).total_cmp(&d(b.1))
            })
            .expect("the other room is reached")
            .0;
        let route = field.route(goal).expect("a route");
        // Straight across, through the wall, would be 1.2 m.
        assert!(
            route.length_m > 1.5,
            "{:.2} m: {:?}",
            route.length_m,
            route.waypoints
        );
        assert!(
            route.waypoints.len() >= 2 && route.waypoints.len() <= 6,
            "{route:?}"
        );
        // Every leg keeps the body off the walls.
        let mut at = from;
        for w in &route.waypoints {
            for s in 0..=20 {
                let t = f64::from(s) / 20.0;
                let p = [at[0] + t * (w[0] - at[0]), at[1] + t * (w[1] - at[1])];
                assert_eq!(g.at(p), Cell::Free, "the route leaves the floor at {p:?}");
                assert!(!g.wall_near(p, 0.03), "the route touches a wall at {p:?}");
            }
            at = *w;
        }
        let last = route.waypoints.last().unwrap();
        assert!((last[0] - 1.65).hypot(last[1] - 0.45) < 0.11);
    }

    /// Floor the map has not seen is not walked on, and neither is floor too near a wall or near
    /// where the ToF found the way shut.
    #[test]
    fn only_seen_clear_floor_with_room_for_the_body_is_reached() {
        let g = drawn(&[
            "##########",
            "#....????#",
            "#....????#",
            "#....????#",
            "#....????#",
            "#........#",
            "#........#",
            "#........#",
            "#........#",
            "##########",
        ]);
        let field = Field::flood(&g, [0.45, 0.35], &[], 0.0).unwrap();
        for (_, p) in field.reached() {
            assert_eq!(g.at(p), Cell::Free, "{p:?}");
            assert!(!g.wall_near(p, 0.12), "too near a wall: {p:?}");
        }
        assert!(field.reached().any(|(_, p)| p[0] > 0.6 && p[1] < 0.5));
        assert!(!field.reached().any(|(_, p)| p[0] > 0.5 && p[1] > 0.5));
        // The ToF found the way east shut: nothing beyond it is reached any more.
        let shut = Field::flood(&g, [0.35, 0.35], &[[0.55, 0.35], [0.55, 0.25]], 0.15).unwrap();
        assert!(
            !shut.reached().any(|(_, p)| p[0] > 0.5),
            "walked through what the ToF shut"
        );
    }

    /// Standing closer to a wall than the flood will walk, the route starts from the nearest
    /// walkable cell; standing in the unknown, there is nothing to plan with.
    #[test]
    fn the_flood_starts_from_the_nearest_walkable_cell() {
        let g = drawn(&[
            "##########",
            "#........#",
            "#........#",
            "#........#",
            "#........#",
            "#........#",
            "##########",
            "??????????",
            "??????????",
            "??????????",
            "??????????",
            "??????????",
            "??????????",
        ]);
        let by_the_wall = Field::flood(&g, [0.15, 0.95], &[], 0.0).expect("a start nearby");
        assert!(by_the_wall.len() > 5);
        assert!(Field::flood(&g, [0.5, 0.1], &[], 0.0).is_none());
    }
}
