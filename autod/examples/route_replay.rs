//! The route planner on a saved map: what floor it would walk, and the way to a few goals.
//!
//! ```text
//! cargo run -p autod --release --example route_replay -- <map.json> <out.ppm> [x y]
//! ```
//!
//! Loads `mapd`'s `map.json`, renders the grid `mapd` hands the brain (5 cm cells, or `RES=0.1`
//! in the environment for another size), floods it from
//! `x y` (default: the map's last stop) and draws: walls black, seen floor white, the floor the
//! flood may walk pale green, the start blue, and the routes to the six reached cells furthest
//! by path in red. Prints how much of the seen floor is walkable and each route's length. It is
//! the check that the planner's clearance suits a real room before the robot is asked to trust
//! it: a doorway the flood does not pass is a room never visited.
//!
//! From the environment: `SHUT=file` and `TRACK=file` (an `x y` a line) mark where the brain was
//! stopped and where the robot went, `PX_PER_M` sets the picture's scale, and `GRID_OUT=file`
//! writes the grid as text.

#[path = "../src/map.rs"]
#[allow(dead_code)]
mod map;
#[path = "../src/plan.rs"]
#[allow(dead_code)]
mod plan;

mod brain {
    pub fn wrap_angle(a: f64) -> f64 {
        (a + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
    }
}

use duck_ipc_proto as proto;
use maploc::mapper::{Mapper, MapperConfig, Session};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        return Err("usage: route_replay <map.json> <out.ppm> [x y]".into());
    }
    let session: Session = serde_json::from_slice(&std::fs::read(&args[0])?)?;
    let mapper = Mapper::resume(MapperConfig::default(), session);
    let res: f64 = std::env::var("RES")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(0.05);
    let og = mapper.grid(res).ok_or("the map is empty")?;
    let cells: String = og
        .cells
        .iter()
        .map(|c| match c {
            maploc::grid::Cell::Free => '.',
            maploc::grid::Cell::Occupied => '#',
            maploc::grid::Cell::Unknown => '?',
        })
        .collect();
    // `GRID_OUT=file`: the grid as text, for measuring against a recording: a line of
    // `origin_x origin_y res width height`, then a row of cells a line, south first.
    if let Ok(out) = std::env::var("GRID_OUT") {
        let mut text = format!(
            "{} {} {} {} {}\n",
            og.origin[0], og.origin[1], og.res, og.w, og.h
        );
        for row in cells.as_bytes().chunks(og.w) {
            text.push_str(std::str::from_utf8(row)?);
            text.push('\n');
        }
        std::fs::write(out, text)?;
    }
    let grid = map::Grid::of(&proto::MapGridResult {
        res_m: og.res,
        origin: og.origin,
        width: og.w as u32,
        height: og.h as u32,
        cells,
        ..Default::default()
    })
    .ok_or("the grid does not add up")?;

    let from = match (args.get(2), args.get(3)) {
        (Some(x), Some(y)) => [x.parse()?, y.parse()?],
        _ => mapper
            .map_keyframes()
            .last()
            .map(|(pose, _)| [pose.x, pose.y])
            .ok_or("no stops in the map")?,
    };
    let (w, h) = grid.size();
    let free = (0..w * h)
        .filter(|k| grid.cell(k % w, k / w) == map::Cell::Free)
        .count();
    println!(
        "grid {w}x{h} at {:.2} m, {free} cells of seen floor ({:.1} m²); from {:.2} {:.2}",
        grid.res(),
        free as f64 * grid.res() * grid.res(),
        from[0],
        from[1]
    );
    // `SHUT=file` (x y a line): places the flood may not pass within 0.2 m of, as the brain
    // shuts the ground where an obstacle stopped it. `TRACK=file`: where the robot went.
    let points = |name: &str| -> Vec<[f64; 2]> {
        std::env::var(name)
            .ok()
            .and_then(|f| std::fs::read_to_string(f).ok())
            .map(|text| {
                text.lines()
                    .filter_map(|l| {
                        let mut it = l.split_whitespace().map(str::parse::<f64>);
                        Some([it.next()?.ok()?, it.next()?.ok()?])
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    let (shut, track) = (points("SHUT"), points("TRACK"));
    let Some(field) = plan::Field::flood(&grid, from, &shut, 0.2) else {
        println!("no walkable floor near the start");
        return Ok(());
    };
    println!(
        "the flood reaches {} cells: {:.0} % of the seen floor",
        field.len(),
        100.0 * field.len() as f64 / free.max(1) as f64
    );

    // Draw at 8 px to 10 cm, north up.
    let px_per_m: f64 = std::env::var("PX_PER_M")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(80.0);
    let s_px = ((px_per_m * res).round() as usize).max(2);
    #[allow(non_snake_case)]
    let S = s_px;
    let mut img = vec![0xd8u8; w * S * h * S * 3];
    let mut put = |i: usize, j: usize, rgb: [u8; 3], r: usize| {
        let (px, py) = (i * S + S / 2, (h - 1 - j) * S + S / 2);
        for y in py.saturating_sub(r)..(py + r).min(h * S) {
            for x in px.saturating_sub(r)..(px + r).min(w * S) {
                img[(y * w * S + x) * 3..(y * w * S + x) * 3 + 3].copy_from_slice(&rgb);
            }
        }
    };
    for j in 0..h {
        for i in 0..w {
            match grid.cell(i, j) {
                map::Cell::Free => put(i, j, [255, 255, 255], S / 2),
                map::Cell::Wall => put(i, j, [0, 0, 0], S / 2),
                map::Cell::Unknown => {}
            }
        }
    }
    let mut reached: Vec<(usize, [f64; 2])> = field.reached().collect();
    for (_, p) in &reached {
        if let Some((i, j)) = grid.index_of(*p) {
            put(i, j, [200, 240, 200], S / 2);
        }
    }
    // The six goals furthest by route, each at least a metre from those already taken.
    let mut routes: Vec<(plan::Route, [f64; 2])> = Vec::new();
    reached.sort_by(|a, b| {
        let len = |k: usize| field.route(k).map_or(0.0, |r| r.length_m);
        len(b.0).total_cmp(&len(a.0))
    });
    for (k, p) in &reached {
        if routes.len() == 6 {
            break;
        }
        if routes
            .iter()
            .all(|(_, q)| (q[0] - p[0]).hypot(q[1] - p[1]) > 1.0)
            && let Some(route) = field.route(*k)
        {
            routes.push((route, *p));
        }
    }
    for (route, goal) in &routes {
        println!(
            "to {:+.2} {:+.2}: {:.2} m in {} legs",
            goal[0],
            goal[1],
            route.length_m,
            route.waypoints.len()
        );
        let mut at = from;
        for wp in &route.waypoints {
            let n = ((wp[0] - at[0]).hypot(wp[1] - at[1]) / 0.02)
                .ceil()
                .max(1.0) as usize;
            for s in 0..=n {
                let t = s as f64 / n as f64;
                let p = [at[0] + t * (wp[0] - at[0]), at[1] + t * (wp[1] - at[1])];
                if let Some((i, j)) = grid.index_of(p) {
                    put(i, j, [220, 40, 40], 1);
                }
            }
            if let Some((i, j)) = grid.index_of(*wp) {
                put(i, j, [220, 40, 40], 3);
            }
            at = *wp;
        }
    }
    for p in &track {
        if let Some((i, j)) = grid.index_of(*p) {
            put(i, j, [255, 150, 0], 1);
        }
    }
    for p in &shut {
        if let Some((i, j)) = grid.index_of(*p) {
            put(i, j, [200, 0, 200], 3);
        }
    }
    if let Some((i, j)) = grid.index_of(from) {
        put(i, j, [40, 90, 255], 4);
    }
    let mut out = format!("P6 {} {} 255\n", w * S, h * S).into_bytes();
    out.extend_from_slice(&img);
    std::fs::write(&args[1], out)?;
    println!("wrote {}", args[1]);
    Ok(())
}
