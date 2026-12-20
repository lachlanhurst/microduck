# `autod` — the autonomous brain

Status: draft · Date: 2026-11-12 · Owner: antoine

The runtime's `autonomous.rs`, ported as a daemon of its own. It owns four things: what the duck
does when nobody is driving it, when it chases a laser dot or plays with the ball, how it gets out
of the way of a pad that is driving, and how it avoids walking into things with the head ToF. [`ideas/autonomous_behavior.md`](../ideas/autonomous_behavior.md)
stays the holding pen for what comes after the port (the social and musical behaviours); this
page is what exists.

## 1. Shape

`autod` is an unprivileged socket client, like `padd`. It reads `robot.state` from `robotd` and
`tof.frame` from `tofd`, and it sends ordinary intents back. It has no access the pad or the app
does not have, and it is safe to kill: the deadman stops the robot within `[safety] deadman_ms`.

```text
  tofd ── tof.frame (15 Hz) ──┐
                              ▼
  robotd ── robot.state ──▶ autod ──▶ robot.move · robot.head · robot.mouth · robot.sound
     ▲          (50 Hz)       │        robot.do (ground_pick, sit_toggle) · robot.enable
     │                        │        robot.laserTrack · robot.soccer
     └────────────────────────┘
```

**It is off by default and runs only when switched on.** The switch is `robotd`'s:
`robot.autonomous {active}` sets it, and `robot.state.autonomous` and `robot.mode`'s `autonomous`
read it back (v60). It starts every boot from `[autonomous] enabled` in `robotd.toml`
(`robotctl configure`, "features"), and three things change it until the next boot:

- `robotctl autonomous on|off`;
- an NFC `autonomous_mode` tag, which switches it on, after the laser and soccer off and the robot
  into walk. Every other mode tag switches it off (`nfc/src/modes.rs`);
- nothing else. In particular a pad does not: touching one only takes over for a while (§3).

The switch lives in `robotd` rather than in the file because nothing that reads an NFC tag may
write `robotd.toml`, and because a switch made with a tag is a decision for now, not for every
boot. The unit ships and is enabled like every other daemon, because no unit in this repository is
started or stopped by a setting ([`tof-on-demand.md`](../project/tof-on-demand.md) §"Why not start
and stop the unit"). **Switched off, the duck costs nothing**: `autod` holds one connection to
`robotd` and asks `robot.mode` once a second — no state stream, no depth, no map, no brain —
and `mapd`, unless `[map] enabled`, asks every two seconds and maps nothing. Laser tracking and
soccer stay off unless somebody switches them on. Switched on, `autod` opens a session: the state
stream, the ToF and the map, and a fresh brain (the novelty grid is kept on disk); switched off,
the session closes all three. Measured against a `--fake` `robotd`: no CPU at all off, and the
streams gone within a second of the switch.

Switching it off from on stops the robot where it stands (one zero twist, beak closed, body pose
released, the wheee stopped). The robot is left standing: switching the duck off is not a reason to
sit it down. **`robotd` switches laser tracking and autonomous soccer off with the switch** — not
`autod`, which may be down or restarting at that moment and would otherwise leave the camera
looking for a dot and the legs following it. Soccer by hand, a pad's, is left alone.

**The map comes with it.** `mapd` maps whenever `[map] enabled` is set, and otherwise exactly while
the duck on its own is switched on, saving the map when it goes off
([`mapping-design.md`](mapping-design.md) owns the map). §6 is what the brain does with it.

The brain itself (`autod/src/brain.rs`) is pure: it reads a snapshot of the world each tick and
returns targets and one-shot events. It never touches a socket, which is what lets the ten-minute
soak test run it in a loop without a robot.

## 2. Standing up without a pad

A robot boots limp with its policy off, and until now only the pad's Start brought it up. With the
duck on its own switched on, `autod` does it: `robot.enable {on: true}`, then waits until the
policy drives. A robot booted sitting rises through `sitstand`, the same way Start does it.

**It does this when the switch goes on, and once per `robotd` for the switch already on.**
Switching it on (a tag, `robotctl autonomous on`) is somebody asking for it now, so the robot
stands up. The switch already on when `autod` starts is different: that is the boot, an update
(which restarts `robotd` and `autod` together), or `autod` alone restarting after a crash. Once the
robot is up, `autod` writes which `robotd` it stood up with to `/var/lib/autod/started`, its
`StateDirectory`: the kernel's `boot_id` and the second that `robotd` started (`robot.state`'s
`t_ns − t`). The first time it sees the switch on, it stands the robot up unless that marker names
the `robotd` running now. (It is not under `/run/autod`: that directory goes away with the unit,
so that a stopped daemon leaves no identity behind.)

- **A new `robotd`** (a boot, an update) came up limp by itself. Nobody stopped the robot, so it
  stands up again. The first version keyed the marker on the boot alone, and a duck updated
  without a reboot stayed limp after the update.
- **The same `robotd`**, with only `autod` restarted: the robot is as somebody left it. If it is
  limp, someone may have stopped it, and standing it up behind their back is the bug this rule
  exists to prevent. To bring it back up, press Start, switch the duck off and on, or reboot.

**After a fall, it sees the get-up through.** `robotd` catches a fall (limp, land, pose back) and
hands the robot to the standing policy, which works it upright. When that fails, a robot left to
it flails on the floor until somebody comes. So `autod` watches the get-up the way `robotctl stress`
does (`autod/src/getup.rs`, ported from the `stress-test` branch): up is `fallen` clear for 1 s.
Still down 5 s after the policy took over, it turns the policy off for 2 s, so the robot settles
into its init pose, and gives it back for a second try. Still down after that, it turns the torque
off and asks for help with the questioning quack: the robot needs a hand, and Start once it is on
its feet. A pad touched mid-get-up, or the policy turned off by somebody else, ends the watch. This
is the one time `autod` re-enables a policy: its own cut, given back.

In the same spirit, `autod` **never re-enables a policy somebody else disabled.** It drives only
while the policy is driving (the `policy` label is `walk` or `stand`). In any other state it holds
its clock and sends nothing:

- a skill is running;
- the robot is seated by someone else;
- the robot is limp, fallen or homing.

## 3. The pad takes over, and gives it back

There is no arbitration inside `robotd`: every intent slot is last-writer-wins. So the handoff is
two cooperating clients and one fact `robotd` reports.

- **`padd` is silent until the pad is touched** while the duck on its own is on, which it learns
  from `robot.mode`, polled once a second (so a tag switching it is heard within a second). A
  button press, or a stick or trigger past the deadzone, *engages* it. From then on it drives
  exactly as it always has, heartbeat included. After `[autonomous] pad_idle_s` (default 30 s) with
  no touch, it sends one zero twist and goes silent again. A pad that disconnects while it is not
  engaged does not sit the robot down: it was not the one driving. With autonomy off, `padd` is
  unchanged. `pad_map::engage` is the rule. `netpadd` does not take part: a UDP pad is a program
  somebody is running on purpose, and it drives as it always has.
- **The pad can be the switch** (`padd --home-autonomy`, off as shipped). A tap of Home then sends
  `robot.autonomous`, on and then off, in place of the flashlight: for a robot with no flashlight
  that is started away from a computer or a tag. Switched on, the press is a switch and not a
  touch: `padd` sends its one zero twist on the next tick and stays silent until the pad has been
  let go of and touched again, so the brain does not wait out `pad_idle_s`. Switched off, the pad
  drives. The greeting sounds for on, the coo for off. A tap on the release, as the flashlight
  is, because the hold that powers a pad off must not send the robot wandering as the pad leaves.
  Going quiet also forgets `padd`'s holds where it used to mark them spent: no frame is mapped
  while it is quiet, so a spent hold swallowed a Start or Home tap that was the first touch.
- **`robotd` says whose twist it is.** Clients name themselves in `hello {client}`, and
  `robot.state.move.source` carries the name of the client whose `robot.move` filled the twist
  slot (v60).
- **`autod` yields while the pad is driving:** `move.source == "padd"` and the twist is not stale
  (`limited_by` has no `deadman`). While it yields it sends nothing at all, so the pad also gets
  the head, mouth and sounds to itself. Its brain is reset on resume, but its memories (energy,
  the novelty grid, how bored it is of the ball) are kept. It takes back over 1 s after the pad's
  twist goes stale. A pad that disables the policy (Start) leaves it disabled, per §2. A ball
  game the brain had started is switched off when the pad takes over: it would otherwise take
  the legs back the moment the stick is centred.
- **A ball game somebody else started is theirs.** Autonomous soccer switched on by anyone but
  `autod` (the pad's D-pad down in soccer mode) makes `autod` stand aside exactly as for the pad,
  until it is switched off.

A pad that is merely connected therefore costs `autod` nothing, and touching it is all it takes
to drive.

## 4. The brain

A state machine on an energy model, ported from the runtime as it was at its last commit. These
states come over:

| state | what it does |
|---|---|
| Chill | stands, small slow head drifts, breathing mouth |
| LookAround | big glances, head cocks |
| Wander | walks to a goal point 1–3 m away in the odometry frame (below), brief side glances that snap back so the ToF keeps seeing the path; between glances the head is on where the feet are going (§7, drops) |
| TurnInPlace | spins toward the least-visited direction, head leading |
| Zoomies | full speed, jerky turns, the wheee ride; only with fresh, clear ToF ahead |
| Stretch | crane up, yawn, coo, head shake |
| Ruffle | fast feather shiver |
| Dance | body-pose groove, the head grooving along |
| Sneeze | inhale, hitch, CHOO, dazed look |
| GroundPick | `robot.do ground_pick`, then a happy quack |
| Nap | `sit_toggle`: either a doze (head droops, snaps up, dream twitches) or a seated relax |
| Petted | melt, excited wiggle, or sleepy melt that can fall asleep into a nap |
| Laser | chasing a dot: `robotd` drives (below), the duck quacks and tires |
| BallPlay | playing with the ball: autonomous soccer on, `robotd` drives (below) |

Across all states:

- **Energy, from 0 to 1.** Walking and zoomies burn it; chilling, naps and petting refill it. It
  weights the next state, the walking speed and how chatty the duck is.
- **Novelty grid.** Dwell time is kept per 0.5 m cell of the odometry frame and decays over about
  15 minutes. Wander goals and turn headings lean toward space the duck has not been in.
- **Quack bursts.** One to four `chirp`s, with the mouth and a head toss.
- **Head bob while walking.**
- **Sounds.** A voice gets an attentive perk and a quacked answer after a beat. A sharp noise
  stirs a dozing duck without waking it. The duck's own sounds never count: anything heard within
  1.5 s of the brain asking for a sound, or while the wheee plays, is dropped.

**The laser and the ball are `robotd`'s to drive, and the brain's to want.** Following a dot and
playing soccer already exist in `robotd` (`laser.rs`, `soccer.rs`), each taking the legs and the
head only while no client asks for them. So the brain's part is the switches (`robot.laserTrack`,
`robot.soccer`, held as levels by `main.rs` and asked again at most every 3 s when refused) and
standing aside while one drives: it then sends a zero twist and a centred head, which `robotd`
reads as nobody asking, rather than going silent and leaving its last command winning until it
goes stale. `robotd` runs one of the two at a time, and switching soccer on switches the laser off.

- **The laser is on whenever the duck could chase**: not tired, not being petted (a dot would walk
  it out from under the hand), not playing ball. A dot being followed interrupts any standing or
  walking state with an excited quack, and **wakes a napping duck**: it stands up at once, no
  stretch, and goes after the dot (or looks for it, if it went). The nap that follows a chase is
  the exception: the duck is tired then, the laser is off, and no dot is seen. The chase ends 2 s after the dot goes, into
  a look around for it. Chasing burns energy at twice a walk's rate (one unit per 50 s). Below 0.2
  the duck has had enough: the laser goes off and it naps (or chills, with no sit/stand policy).
  It comes back on only above 0.45, which a nap gets to.
- **The ball is something the duck goes looking for**, picked from the standing pool like any other
  state when its energy is above 0.35 and no cooldown is running, with a weight that falls with
  energy and with boredom. It switches autonomous soccer on and stands aside.
  - **No ball in 20 s** is no ball around: it gives up, and does not look again for 3 minutes,
    doubling with every miss in a row up to 30. A room with no ball stops costing a spin.
  - **A game** ends on a kick goal of 3 to 8, after a play time of 1 to 3 minutes that shrinks with
    boredom, when the ball has not been seen for 15 s, or below 0.2 energy. Then a ruffle, and no
    new game for 4 to 8 minutes, longer the more bored it is. Playing costs one unit of energy per
    70 s.
  - **Boredom**, 0 to 1, fills over 5 minutes of play (half as fast while only searching) and
    wears off over 20 minutes of not playing.

There is no obstacle avoidance while `robotd` drives the dot or the ball: the ToF gate is the
brain's, and the brain is standing aside. Both are games somebody is watching.

**Left behind on purpose:**

- **Held.** Pickup detection was shelved as unreliable.
- **Startle, and the curiosity glance built on the same per-bin change memory.** Neither worked
  well enough.
- **Preen**, and the seated preening in a nap. It did not read well.

**Body pose** carries Dance, and the body halves of Stretch, Ruffle and Petted. The velstand gait
takes body pose again, so `autod` sends it whenever a state poses, and once with `active: false`
when the state ends.

**Wander walks to goals.** A goal is picked in the brain's frame — the map's when there is one
(§6), odometry's otherwise — and walked to on odometry, which is smooth and good over a few metres.
The runtime's version, holding a random heading for a few seconds at a time, stayed within half a
metre of its start on a robot.

- **Picking a goal.** Each bout tries 16 directions at 1, 2 and 3 m. It takes the point whose
  straight path crosses the least-visited ground of the novelty grid, preferring far over near,
  with a small cost for turning.
- **Avoiding dead ends.** It avoids paths within 0.4 m of where an obstacle stopped the duck in the
  last five minutes, so the next goal is not behind the same wall.
- **Walking it.** The duck pivots first when the goal is more than 0.7 rad off its heading, steers
  as it walks, and slows inside 0.4 m.
- **Ending a bout.** A bout ends on arrival (0.25 m), or after 8 s without getting 10 cm closer.
  A timer computed from distance and speed was wrong, because the gait does not walk as fast as it
  is asked to.
- **The bout log.** Every bout ends with one `wander bout over` line: distance covered against the
  goal's distance, metres walked and metres asked for, and seconds spent clear, aging, unseen and
  slowed by the obstacle gate. When a duck does not get far, that line says why.

**A forward command the gait will walk at.** The walking policy stands still at small commands,
with its label still saying `walk`. On the twin, a walking duck stops below about 0.12 m/s, and a
standing one does not start below 0.25. Everything that scales speed down (aging ToF data, closing
on an obstacle, arriving at a goal) used to land there. So `autod` never asks for less than
`MIN_WALK_VX` (0.15 m/s), and every start from a standstill gets 0.6 s at full speed.

**Speeds are the pad's.** Linear 0.3 m/s and angular 1.5 rad/s: `robotd_params::drive`, which
`padd`'s stick scaling defaults to as well. There is no separate autonomous speed knob.

**Smoothing.** `robotd` slews the head at `[control] head_alpha` for everyone. The brain's calm
glances are fine at that rate, but a 4.5 Hz feather shiver comes out at a third of its amplitude.
So `robot.head` takes an optional `alpha` for that one intent (v60). The brain sends its own
per-state rate, and every other client keeps the shared feel.

## 5. Obstacles

The runtime's avoidance was built when the ToF arrived at about 1 Hz over a bit-banged bus, and it
was unreliable. `autod/src/obstacle.rs` rebuilds it for the real 15 Hz:

1. **Pair each frame with the state nearest its `t_ns`**, not the latest one. The state carries
   head joints, gravity and odometry. `autod` keeps the last second of states.
2. **Statuses.** 255 means *observed clear*. A trusted status is a range. Anything else is
   *unknown*, never clear. The runtime counted only 5 and 9 as observed at all, so a dark target
   past about 30 cm (status 4 or 13) left bins uncovered, the summary went stale and the duck
   stalled. The trusted set is the theremin's (`[4, 5, 6, 9, 10, 12, 13]`), and step 4 is what
   keeps the extra noise out.
3. **Classify with `kinematics::tof::Reprojector`.** It is levelled by the IMU's gravity, at the
   odometry's trunk height. The runtime's floor rule used a fixed 0.12 m trunk height and no IMU,
   so a pitched trunk read the floor as a wall. Hits higher than `MAX_HEIGHT_M` above the floor
   (0.35 m, above the duck) or farther than 1.5 m are dropped: the duck walks under tables.
4. **Confirm before believing.** A hit counts only if a second hit, in the same frame or the one
   before, lies within 8 cm of it. A single noisy zone stops nothing.
5. **Remember in the world.** Confirmed hits are stored in the odometry frame and re-expressed in
   the *current* body frame every tick, so a remembered chair leg keeps getting closer as the duck
   walks at it. A hit expires after `STALE_S` (1.5 s). It is not dropped just because a later
   frame failed to see it again, which was the runtime's "clear overwrites remembered" bug.
6. **Ask about a corridor, not a cone.** The question is whether the body will hit something:
   the nearest hit with `x > 0` and `|y|` under half the body width plus a margin, measured from
   the beak (`BEAK_M`), not from the trunk origin. Clear space to the left and to the right picks
   which way to steer.
7. **Freshness.** Fresh means the forward corridor was observed within `FRESH_S`, either by a
   trusted range or by a 255 (the head is not glancing away). The gate is the runtime's:

   | data ahead | result |
   |---|---|
   | fresh | full speed |
   | aging, under 1.5 s | half speed |
   | stale | stop advancing, keep turning |
   | hit under `REACT_M` (0.45 m) | slow down and steer away |
   | hit under `STOP_M` (0.15 m) | spin away |
   | three hard stops within the heat window | a boxed-in break-out spin |

**Nothing sees behind, so the duck must not go there.** The brain never asks for a backward twist.
The robot backs up anyway: the walking policy drifts backwards when it turns in place (to be fixed
in the policy), autonomous soccer steps back to line up a kick, and the gait may step back to hold
a body pose that leans. Three things keep that off the walls, all needing the map's grid (§6) —
without it nothing knows what is behind, and backing up is only logged:

- **Turns creep forward by a wall.** With a wall the map knows (or a spot where the ToF stopped the
  duck) within 45 cm behind, and fresh clear floor ahead, a turn in place or a wander pivot walks
  forward at the slowest speed the gait walks at instead of pivoting on the spot.
- **No leaning by a wall.** Stretch and Dance are not picked with a wall within 40 cm behind.
- **Backing up is stopped.** Odometry's forward speed, smoothed over 0.4 s, below −4 cm/s is
  walking backwards: logged once per stretch with what was moving the robot (`walking backwards`,
  with the brain's state, its command, the body pose and the ball). With a wall within 35 cm
  behind, the duck braces: whatever it was doing ends (a ball game with it), the body pose is let
  go, and it steps forward for a second if the ToF shows clear floor ahead, or stands.

## 6. The map

`mapd`'s map does two things for the brain, and the brain does one for the map. `autod/src/map.rs`
holds the pure part; `main.rs` reads `map.stream` and fetches `map.grid`. With no `mapd`, or one
that is not mapping, none of this happens and the duck walks on odometry as it always has.

**The map is an offset, not a pose.** The brain keeps reading odometry at 50 Hz: it is smooth, and
it is what the obstacle model and the gait live in. `map.stream`'s pose (4 Hz, and jumping when a
stop is matched or a loop closes) is paired with the odometry sample of the same `t_ns` to give
where the odometry frame sits in the map. Everything the brain remembers — the novelty grid, where
the way was shut, the current goal — is kept in the **brain's frame**: the map's from the first fix
of the session, odometry's until then. At the first fix, what was kept in odometry's frame is
carried into the map's. A goal is converted back through the latest offset every tick, so a
correction moves the goal, never the duck's footing.

**The duck makes stops worth mapping.** The map grows only where the robot stands still and looks
(`mapping-design.md` §2), and wider views match better. So with a map:

- **A wander bout that reaches its goal ends in a survey**: 4–6 s standing still, the head
  sweeping ±0.9 rad, level. The ToF's 45° wedge covers ~150° of the place.
- **Checked after a sit, one survey.** Standing up from a sit, `mapd` reports `sat` until a stop
  or two confirm the robot is where it sat: a carry while seated looks the same to it
  (`mapping-design.md` §4). `bumped` is the same nearby check. The brain answers both with one
  survey at its next change of state and otherwise carries on — a duck that sat by itself is not
  lost.
- **Lost, it stays put.** When `map.state` says lost for real (carried, fell, booted, or what it
  sees stopped matching), a walking duck stops into a survey, and from then on it alternates surveys with short turns in place — the
  stops the map's search needs, made where it lost itself rather than metres away. It walks again
  as soon as the map finds itself, or after 90 s regardless: a place the map never recognises
  becomes an island the map may join later, and the duck has a life to live. Nothing else
  changes while lost — the laser, the ball, naps and petting carry on. The novelty grid is not
  written while lost, since where the robot is is exactly what is not known.

**Goals know the room.** Every 20 s while the map knows where the robot is, `autod` fetches the
grid at 10 cm. A goal whose straight path passes within 15 cm of a wall the map knows is shut, like
one behind a spot where the ToF stopped the duck; and a goal with unseen floor within 50 cm of it
scores better, one unit per share of unknown cells against the novelty grid's dwell. So the duck
explores where there is something to discover. The ToF's obstacle gate is unchanged: the map
chooses where to go, never whether the way ahead is clear.

**The novelty grid outlives a reboot.** Once it is in the map's frame, it is written to
`/var/lib/autod/visits.json` every minute, and read back at start, faded by the time since at the
running rate (3 % per 30 s): yesterday's haunts are new again, the last hour's are not. It is merged
at the first fix, when the map's frame is known to be the same one.

## 7. What a robot can leave out, or ask for

The brain's speeds, thresholds and states are constants. A handful of things are `autod` arguments, for a
robot that is not the one the constants were found on. With none of them given, the brain is as
this page describes it. They are arguments, not `[autonomous]` keys, so that a robot that needs
one does not need every daemon that reads `robotd.toml` rebuilt for it; a unit drop-in sets them.

| argument | what it does |
|---|---|
| `--no-body-pose` | Stretch, Ruffle and Dance are never entered (the duck looks around instead), and no `robot.pose` is sent, Petted's sway included. `robotd` hands a posed robot to its stand network whether or not that network stands the robot day to day (`[policy] stand_only_to_get_up`), so this is for a robot whose stand network only gets it up. |
| `--no-ball` | BallPlay is never picked: autonomous soccer is not switched on. |
| `--no-laser` | Laser tracking is kept off, and a dot wakes nobody. |
| `--survey-every-stop` | A survey (§6) wherever the duck comes to a stand 0.3 m from its last survey or turned 1 rad from it, before the standing state it was going to: after a bout that gave up on its goal or was turned away by an obstacle, after zoomies, before a nap. And where an obstacle ends a walk, before the turn away, when the last survey was at least 15 s ago: a duck going from wall to wall never comes to a stand by itself, and what stopped it is news for the map. For a mapper that believes a stop only with the wide view. |
| `--lost-turn-rad R` | Lost, the turn between two surveys ends when odometry has turned `R`, not on the clock, and every turn of one spell goes the same way round. For a mapper that wants the stop confirming a place to be a different look from the first (`reloc_apart_rad`, `mapping-design.md` §4): as shipped the turn is 0.4 to 2.2 rad asked for, either way, and two surveys a short turn apart confirm nothing. Give `R` some margin over the mapper's figure. |
| `--turn-until-clear` | Stopped by an obstacle, the duck turns until the corridor ahead reads fresh and clear beyond the reaction distance for 0.3 s, or right round once, with the head looking where the body points (led 0.7 rad into the turn, as shipped, the sensor never sees the path the body will walk). If it then walks, it walks that way. And a walk an obstacle cut short carries on after the turn until the path walked matches the distance of the goal it set out for, at most eight turns: it then counts as arrived (and is surveyed, §6). As shipped the turn lasts 0.8 to 2.2 s whatever is ahead at the end of it, the next goal is picked without a look, and a walk ends at its first wall. For a room where a wall is never far. |
| `--plan-routes` | Goals come from the map's grid, not from straight lines (`plan.rs`). The floor the map has seen clear is flooded from where the duck stands, keeping 19 cm off every wall cell (room for the body to turn on the spot) and off where the ToF stopped it in the last minute; any cell the flood reached is a goal, scored as the straight-line goals are (little visited, unseen floor near it, about 1.5 m of walking, not behind the duck), and the flood's own way there, pulled straight wherever that takes it no nearer a wall, is the route. The duck walks it corner to corner, slower when off a corner's bearing, and surveys on arrival. Stopped by an obstacle on a route, it plans again round it (three times in one walk) and does not plan to that goal again for a minute. Something inside the stop distance while the next corner is more than 0.3 rad off the nose is not on the route: the duck turns to the corner on the spot and is stopped, or not, by what is ahead of it then (a new route starts with the obstacle that ended the last one still at the beak). A walk that finds itself shut in by the last minute's stops, on a map that shows a way out, goes by the map: the stops are a memory of what the map does not hold, a foot or a misread, and a wall the map holds shuts the way by itself. With no map that knows where the duck is, or no route, the straight-line goals are used, and the log says why there was no route. The grid is then fetched at 5 cm every 3 s, not 10 cm every 20: at 10 cm a wall shares its cell with the floor in front of it and is outvoted wherever more stops saw the floor than the wall. Also, with this or `--turn-until-clear`: turning on the spot towards a goal is not an obstacle stop, whatever the beak swings past. And a walk is not followed by a turn on the spot for its own sake (one walk in five as shipped): a route sets its own heading. |
| `--no-nap` | The duck never sits itself down. Standing up from a sit, `mapd` cannot know the robot was not carried, and has to find it again (§6); on a robot where that costs half a minute every time, naps cost the map more than they are worth. A robot somebody else sat down is still stood back up. A duck that may not nap gets its energy back standing (Chill restores as a nap does), or it is tired for good after two minutes. |
| `--react-m`, `--stop-m` | The obstacle gate's two distances from the beak (§5), 0.45 and 0.15 m as shipped. In a room where every wall is within the reaction distance the duck is always reacting. |
| `--floor-like-mapper` | A return the mapper would call floor is floor to the obstacle model too (`obstacle::FloorRule`): the sensor taken as 3° further down than the head's kinematics say, its distance as along the optical axis, and floor as anything under 3 cm plus 3 cm per metre of range. As shipped, floor is what lands within 15 % of the sensor's height of the ground by the kinematics alone, about 3 cm; a sensor that sits 3° low puts the floor 0.65 m ahead above that, and the duck stops for it. The price is the mapper's: nothing under about 5 cm high is seen half a metre off. |
| `--floor-offset-m M`, `--floor-offset-within-m W` | With `--floor-like-mapper`: `M` metres are added to the height of a return within `W` metres of the sensor along the floor (0.35 unless given, fading out over the next 0.1 m) before it is judged, for a robot whose floor does not read at zero. Dukki's reads 2 cm low within half a metre (the median walking over four recordings, 05/12 to 08/12/2026: -1.8 to -2.6 cm), so with the margin on top nothing under 5 to 6 cm was an obstacle, and it walked into what stood 4 or 5 cm high and fell. Further off than `W` the top rows graze the floor and read it centimetres high, and raising those as well stops the walk for the floor. As shipped, 0: no offset. |
| `--floor-plane-m H` (`--floor-plane-within-m`, `--floor-plane-reach-m`, `--floor-plane-far-per-m`) | The floor is the plane each depth frame itself shows (`obstacle::PlaneRule`), and a return is an obstacle once it stands `H` metres out of that plane, plus 6 cm per metre beyond 0.45 m along the floor. For a robot whose head does not always point where its joints say: the plane tilts and sinks with the head, so no one `--floor-offset-m` suits it. Dukki's head sat 2 to 7° further down than its joints said from one run to the next (12/12/2026), and with the offset the floor itself then stopped it. A frame with no clean floor in it is judged by the rule before this one. 0 is off. |
| `--floor-derived-m H`, `--head-imu-mount w,x,y,z` (`--floor-derived-within-m`, `--floor-derived-far-per-m`, `--floor-derived-frame-m`) | The floor is where the kinematics put it once the robot has corrected them itself (`obstacle::DerivedRule`), and a return is an obstacle once it stands `H` metres above that. Two corrections, both measured as it goes: which way is up to the depth sensor, from the head's own IMU (`tofd`'s `head_imu.stream`) against the trunk's IMU and the head's joints, learnt only while the head is steady; and how far below the sensor the floor is, from the sensor's own floor returns, slowly, with a frame's own figure used when it is within `--floor-derived-frame-m` (3 cm) of the slow one. The mount is the head IMU's axes in the depth sensor's, this robot's own, solved from its recordings (dukki `scripts/policy/head_imu_mount.py`). Until both are measured, or when the head IMU has not been heard from for 100 ms, the frame is judged by `--floor-plane-m` if given, else as before. Every 30 s the log says what it has measured. 0 is off. |
| `--hit-statuses`, `--hit-max-sigma-mm` | Which returns may be an obstacle (`obstacle::Quality`): the statuses named (as shipped 4, 5, 6, 9, 10, 12 and 13; ST calls 5 and 9 valid), and a sigma, by the sensor's own figure, no higher than the limit (as shipped none; it needs `tofd` built with `quality`, and a frame without sigma is taken as before). A row of an 8×8 sensor that grazes the floor a metre off comes back short and weak, and lands 5 to 30 cm above clear floor half a metre ahead, two or three zones together and frame after frame, so that the neighbour rule of §5 confirms it. Its sigma is 10 to 20 mm where a wall's is 1 or 2. Only what is taken for an obstacle is gated: a return turned away still counts as the beam having been looked along. The price: something dark, thin or far that the sensor is unsure of is not stopped for until it is close enough to be sure of. |
| `--frame-lag-ms L` | A depth frame is paired with the robot as it was `L` ms before the frame's stamp. The stamp is the read-out and the measurement is the frame period before it; a robot whose trunk and head nod as it steps has moved on by then, and the floor ahead reads centimetres high. |
| `--keen P` | `P` of the times (0 to 1) a walk that has ended, or the survey after it, is followed at once by another walk, before the pick of §4 gets its say; a duck under a quarter of its energy picks as ever. As shipped four walks in ten lead to another. For a robot that is out to see the house. |
| `--pace P` | On clear ground the walk asks for at least `P` (0 to 1) of the top speed, however tired. As shipped each stretch is walked at 60 to 100 % of the top speed, less up to a third as the brain's energy runs down; a duck that never naps stays tired, and ambles at half its speed for good. Corners of a route and the gate's reaction distance slow it as before. |
| `--walk-turns` | A turn of more than 0.7 rad towards the next goal is made walking, on a circle, where the map has seen the floor the circle crosses clear for 0.3 m to either side and nothing is inside the reaction distance. The circle is walked at 0.25 m/s at most (0.28 m radius at a 1 rad/s turn), and tighter where the goal is near, so that the goal is never inside it; a goal too near for the slowest walk, no map, or ground not seen clear, and the turn is on the spot as shipped. A walked turn that meets something goes on on the spot. |
| `--drop-m D` | Stop where the floor is missing: a beam that the head's geometry says reaches the floor within 0.6 m and that comes back with nothing, or from more than `D` metres under the floor. As shipped the gate knows no drops (§5: nothing coming back is "observed clear", a return under the floor is the floor). Where a drop stops the duck is kept off until it is switched off. Below. |
| `--status-socket PATH` | A line of JSON four times a second to whoever connects: the brain's state, the route it is walking, where it was stopped and is keeping off, what the gate has ahead. Nothing is read from it. For a viewer; the unit has `/run/autod` for it. |
| `--speak`, `--say-socket PATH` | Where the brain has a word for what is happening, it raises a remark (`brain::Remark`: switched on, the floor ending at an edge not met before, boxed in, a walk ended by something in the way, lost and found in the map, a voice, a hand on its head, setting off, tired, standing about), and `main.rs` asks `sayd` on its socket (`/run/sayd/say.sock` unless given) for one of that occasion's phrases (`say/phrases.txt`); up again after a fall and giving up on one are asked for from the get-up watch. Remarks are at least 12 s apart, the edge excepted, which has its own 30 s; several are raised only some of the times. While `sayd` talks it has the beak (`autod` sends no `robot.mouth`), the quacks are dropped, and what the microphone hears is the duck's own. The remarks have their own dice: a duck that speaks gives the commands of one that does not, tick for tick. With no `sayd` answering the duck quacks as shipped. The socket may be `thinkd`'s (`/run/thinkd/think.sock`, crate `think`), which speaks `sayd`'s protocol in its place: a language model on the NPU writes the words for the occasion and `sayd` says them a piece at a time as they are written, and a remark the model cannot answer goes to `sayd`'s phrases as before. For it a remark also carries `sees`, the things in the camera's latest look with which way each is and, where the map could place it, how far (`voice::InView`; `sayd` ignores it), and a piece announced with `more` to come keeps the beak and the quacks waiting through the gap before the next. |
| `--talk X` | How much a duck that speaks has to say: the chance of each remark is multiplied by X and the waits between remarks (the 12 s, the idle wait) divided by it. 1 as shipped. |
| `--muse-s N` | Never quiet for long: after N to 2N seconds with nothing said, the brain raises `Remark::Musing` (the `musing` phrases, about nothing in particular) whatever it is doing, a nap apart. 0 as shipped: it speaks only when there is an occasion. The brain also raises `Remark::Survey` at one stop to look around in five. |
| `--see`, `--media-socket PATH` | Say what the camera sees (`sight.rs`): for as long as the duck is on its own, `mediad` is asked for looks with its `things` detector (`media.detect`), read without waiting like `sayd`'s answers, and a thing found gets a word: `sayd` is asked for occasion `saw` with the thing's name, and says one of the thing's own phrases (`saw_dog`) where the phrases file has some. `--see-hz` (2) looks a second, `--see-looks` (2) looks running a thing must be found in, `--see-score` (0.5) the least score, `--see-again-s` (45) before the same thing is spoken of again, `--see-gap-s` (8) after anything else said. The brain's own remarks come first, and are told of these (`Brain::spoke`) so that they keep their distance. Needs `--speak`. |
| `--start-kick-s` | Seconds of full speed at every start from standing (0.6 as shipped, §4). 0 for a gait that starts walking at the lowest command asked: at full speed the kick is a lunge of up to 30 cm at whatever is ahead. |

Dukki runs all of them (`--lost-turn-rad 1.2` against `reloc_apart_rad` 1.0, `--react-m 0.35
--stop-m 0.10 --start-kick-s 0`, `--hit-statuses 5,9 --hit-max-sigma-mm 5 --frame-lag-ms 50
--keen 0.6 --pace 0.9 --walk-turns --drop-m 0.40`, the status socket, `--speak --talk 2 --muse-s 12`
and `--see --see-hz 4 --see-looks 1 --see-score 0.55 --see-again-s 20 --see-gap-s 5`). In the mapper's
simulator, a lost robot sweeping, turning 1.2 rad and sweeping again is found at its third stop,
within 0.16 m and 6°, in three places of three; turning 0.6 rad there and back, never
(`maploc/tests/sim.rs`).

`--turn-until-clear` came of Dukki's first run on its own (2026-12-06), in a space where the map
put the nearest obstacle 0.4 to 0.8 m away in most directions. In six minutes it stayed within
0.6 m of where it started: 30 wander bouts, every one ended by an obstacle, 2.4 m covered between
them, 15 ended before a step, and it walked 9 % of the time. The brain's own test pen (1.4 m
across, ten minutes, `brain.rs`) does the same as shipped — 36 bouts, 13 without a step, 12 m,
walking 10 % of the time — and with the argument 84 bouts, 4 without a step, 50 m, 45 %.

`--plan-routes`, `--no-nap` and the gate's distances came of its second run, the same evening in
the same place: a corridor about 0.7 m wide with openings off it. Turning until clear got it
5.3 m in six minutes, but nine times it turned right round and found nowhere clear by the shipped
reaction distance, it spent a third of its time turning on the spot, every one of three naps cost
the map its place, and it never walked into floor the map had already seen clear a metre away.
The brain's test rooms (`brain.rs`: a corridor 0.7 m wide, three rooms off it through 0.6 m
doorways, the map growing from wherever the head points while the duck stands) over 48 seeds,
ten minutes each, at Dukki's 0.5 m/s:

| | walks that arrived | walks ended by an obstacle | floor mapped at 5 min | at 10 min | spaces entered, of 4 |
|---|---|---|---|---|---|
| as shipped | 13.1 | 26.7 | 65 % | 75 % | 2.9 |
| turning until clear, Dukki's distances, no naps | 21.5 | 31.3 | 75 % | 87 % | 3.6 |
| the same on routes | 30.4 | 0.0 | 95 % | 97 % | 3.9 |
| on routes, stopped for nothing every 10 s of walking | 26.9 | 2.1 | 89 % | 98 % | 3.9 |
| on routes, keen 0.6 | 33.8 | 0.1 | 95 % | 98 % | 3.9 |
| on routes, keen 0.6, stopped for nothing every 10 s of walking | 29.0 | 3.1 | 90 % | 99 % | 4.0 |

The rooms are a drawing and the duck in them walks exactly where it is told, knowing exactly
where it is: what they show is the planning, not the walking.

`--floor-like-mapper`, and the planner's short memory for stops, came of the third run
(2026-12-07, the same place, on routes). It stayed in a pocket about 1 m by 0.5 m for three and
a half minutes, with 5 m² of floor on the map and the way out two steps to one side. Of ten
routes one arrived, and it was 0.23 m long. `obstacle_replay` on the recording: of the 22 times
the gate stopped a walk, 11 were for returns 3.3 to 4.9 cm above the floor and nothing else,
which the mapper's reading calls floor (the first route, out of the pocket, ended on three of
them), and two more nearly so. Each stop shut 0.2 m of ground to the planner for five minutes;
after 31 of them (a stop, a new route past the same obstacle, a stop again, three times in
60 ms, since the duck had not turned yet) the flood reached four cells of a map on which,
without them, it reaches 1,099 (`route_replay` with `SHUT=`). From then on no route was found
and the duck went from wall to wall on straight-line goals, without a survey, because it never
came to a stand. In the test rooms a stop for nothing every ten seconds of walking, with the
stops remembered for five minutes, costs the duck a quarter of its walking and leaves the map
at 78 % at five minutes and 90 % at ten; remembered for one minute, 91 % and 99 %.

`--hit-statuses`, `--hit-max-sigma-mm`, `--frame-lag-ms` and `--keen` came of the fourth run
(2026-12-07, eleven minutes). It got out of the place it started in and about 5 m on, with
15.8 m² of floor on the map by the end, but of 87 routes 5 arrived: the gate stopped it 74 times,
after 0.2 to 0.4 m as a rule, and it walked 30 % of the time (looking around 23 %, surveying
23 %, turning on the spot 16 %). The recording against the map it made:

- At 63 of the 74 stops the map has no wall in the corridor within 0.45 m of the beak. At 46
  none of the mapper's 52 standing scans ever held anything within 7 cm of what the gate stopped
  for, and 4 to 20 of them saw floor there.
- Of the returns that land on floor the map has clear, 0.25 m or more from any wall and 0.2 to
  0.7 m ahead of the trunk, 6 % read as obstacles standing and 12 % turning or walking; one
  walking frame in five had one in the corridor inside the reaction distance. They come from the
  top four rows, 5 to 30 cm up, with a signal of 50 kcps where a return off a wall has 400 to
  800, and a sigma of 12 mm where a wall's is 1.
- With the frame paired 50 ms before its stamp, strong returns off clear floor read as obstacles
  0.10 % of the time walking, from 1.37 %; 0.30 % turning on the spot, from 2.26 %; and 0.07 %
  standing with the head sweeping, from 0.43 %. Any lag from 30 to 70 ms does most of it; 50 is
  the flattest floor.
- Replayed with statuses 5 and 9, a sigma of at most 5 mm and the 50 ms: where the map has
  nothing within half a metre of the beak, the gate reads "slow down" 5.4 % of the time, from
  87 %, and "stop" 1.8 %, from 13.8 %; where the map has a wall within 0.25 m of the beak it
  still reacts 99.0 % of the time, from 99.8 %. Of the 74 stops 15 remain, 12 of them with
  something the map holds within 0.25 m.

The mapper pairs frames at their stamp too; it reads them only standing, where the lag costs
less, and it has not been given the 50 ms.

The fifth run (2026-12-07, thirteen minutes, the same place, with those four arguments) is the
first the brain spent mostly walking: 49 % of the time, with turning on the spot down to 1 %,
surveys 21 % and looking around 20 %. It went through the place and came back to where it
began, 88 m by odometry over a map 5 m by 8.5 m with 23 m² of floor on it. Of 84 routes 23
arrived; the gate stopped it 42 times, once in 2.1 m where the run before was stopped once in
0.7 m. At 21 of the 42 stops one or more of the mapper's 46 standing scans held something
within 7 cm of what the gate stopped for; at the other 21 none did, and one to eleven saw
floor there. Those are no longer weak returns off the floor: at 16 of the 21 ten or more
returns sat in the corridor, 10 to 35 cm up, and at some the whole sensor was filled by a
surface a quarter of a metre off. What they were the recording cannot say.

It also showed a fault in the routes: a route planned round an obstacle in the middle of a walk
took the walk's clock for its own, so a walk more than eight seconds old gave its new route up
on the next tick ("no closer to the goal") and the brain chose again. 14 of the run's 18
given-up walks went that way. A route now starts its patience when it is planned.

`--pace` and `--walk-turns` came of the fifth run too. With 0.5 m/s as its top speed the brain
asked for 0.22 m/s on average over the 284 s it walked forward: its energy ran from full to 0.07
in the thirteen minutes (no naps to restore it), every corner of a route slows the walk, and for
63 of those seconds something was inside the reaction distance. And 70 times it turned on the
spot towards a corner, 87 s in all, the gait stopping and starting each time (it turned at
0.69 rad/s of the 0.9 asked). Held against the final map, 29 of those turns were in floor open
enough to walk a 0.28 m circle with 0.3 m to spare either side (32 a 0.17 m circle). In the test
rooms, over 48 seeds, a pace of 0.9 takes the walking speed asked from 0.25 to 0.32 m/s and the
ground covered in ten minutes from 54.7 to 62.2 m, with 37.2 walks arriving and 99 % of the floor
mapped; the rooms are 1.4 m across, too small for a walked turn, and show nothing of those.

**Drops** (`--drop-m`, and the mapper's `project.drop_m`). Nothing here knew of one. To the gate
a beam that comes back with nothing is clear, and a return under the floor is the floor; the
mapper draws a return under the floor as floor seen clear out to where it landed. The sensor is
about 0.23 m above the floor, and with the head as it is held walking the nearest floor it sees
is 0.25 to 0.35 m ahead of the trunk. A flight of stairs falls at about 35°, steeper than every
beam but the lowest, so from the top most beams past the edge fly over the treads and come back
with nothing, or from the floor below; only beams steeper than the stair land on the first tread,
and only once the edge is within a step. So the sign is the floor missing where the geometry
says it should be, not a thing seen. Where the edge is, is known from one side only: no nearer
than the furthest floor the same column of the sensor saw short of the missing beam. The hazard
goes there, and at the beak when no floor was seen short of it. A missing beam is believed with
a neighbour in the same frame and another within 0.15 m in the frame before. A frame taken with
the head pitching is read with the pitch allowed for (below, 17/12/2026); until then it was thrown
away above 0.5 rad/s.

What it costs on flat floor is measured; what it does at an edge is not. Readings under the floor
are not rare on Dukki's floor: in the fifth run 1,329 returns the sensor was sure of landed 10 cm
or more under it within 0.9 m, nine in ten of them within 0.25 m of a wall on the map (the floor
shining a wall back at the sensor is one way to read that; it was not looked into), and half with
the head pitching. Replayed over the nine recordings that carry sigma (72 minutes), a depth of
0.12 m stops the duck for nothing twice, neither time walking; in the last two runs (28 minutes)
0.10 m does five times and 0.13 m never. On a recording without sigma 0.12 m stops it 21 times
in seven minutes: it needs `tofd`'s quality feature. A single step shallower than `D` is not seen at all.
**It has not been tried at a real edge**: the tests draw one from the same geometry the rule
uses. `obstacle_replay --drop-m D` says of any recording when it would have stopped and where,
which is the way to try a real stair first: a recording, walked up to the edge by the pad.

On the robot it did worse than the replays said. Dukki's first full run with `--drop-m 0.12`
(2026-12-07, 22 minutes, 194 m) stopped nine times for a floor that ended, and every one was
floor: the map has it clear, and the robot itself later walked within 2 to 9 cm of each. No beam
in that run came back with nothing; all nine were returns read from under the floor, in frames
facing a wall half a metre to 0.8 m off, where beams of the bottom rows read 0.6 to 0.73 m beside
neighbours reading 0.5. Replayed on that run a depth of 0.15 m stops it twice, 0.20 m once and
0.25 m never, by which depth the first tread of a stair is the floor again. As it stands the rule
does not earn its place on this floor: what is left to try is the missing return alone, which a
stair seen from more than a step away should give and this floor never did, and that wants a
recording at a real edge first.

Then a real stair (the same evening): the robot seated 0.4 m from the top of a flight, head
level, the sensor 0.17 m up. The bottom row read the landing at 0.36 to 0.44 m; every row above
it, in the five middle columns, read 2.8 m, the far side of the stairwell, which the floor rule
puts 0.4 to 1.0 m under the floor. Nothing came back empty and nothing came back from a tread.
Those far returns have sigmas of 7 to 23 mm, so the rule as first written, which believed only
what passes for an obstacle (5 mm), saw clear floor, as the gate as shipped does. The rule now
takes a range by its status alone and adds three sigmas to the depth asked; a return under the
floor by less than the depth asked but more than 8 cm is neither a drop nor floor. With a depth
of 0.40 m it stops for that stair in every frame of the recording, and replayed over the last
three runs on flat floor (48 minutes) it stops for nothing once. One stair, from one place,
sitting still: walking up to it is still to do.

Walked up to that stair by the pad three times, at 0.13 to 0.19 m/s, the gate as shipped never
said stop; the rule did each time, 0.19 to 0.33 m of odometry before where the walk was halted
by hand, and held it from then on. At the stop the sensor's bottom row, which reaches 0.36 to
0.45 m ahead of the trunk, had just gone over the edge, and with no floor seen short of it the
hazard is at the beak: the edge is then about 0.4 m ahead of the trunk. But the slowing began
only 2 to 14 cm before the stop, which at the pace Dukki walks on its own is a stop from nearly
full speed. So two things more:

- Floor missing further off, from 0.6 m out to 1.0 m (`DropRule::far_m`), is a warning and
  stops nothing. On it the brain holds the walk to 0.2 m/s and bears at 0.8 rad/s (0.5 at first) towards where
  the floor still is, by which side of the way the missing floor lies. On the three approaches
  the warning came 0.66 to 0.88 m before where the walk was halted and stayed on to the stop,
  bearing right on the two that came at the edge from one side and left on the one from the
  other. On the last flat-floor run it is on for 19 s of the 492 s walked, 2.3 m of 148 m asked
  for; on the two before it, never.
- A drop stops the duck within 0.25 m to either side of its way, where a wall must be within
  0.12 m: an edge is not something to walk along at the width of the body. With that the rule
  stops for nothing twice on the last flat run and not at all on the two before.

On its own at that stair (08/12/2026), started about 1.1 m back and facing it: the warning was
on before the first step, the 0.78 m to the edge was walked at 0.2 m/s where open floor is
walked at 0.45, and the duck stopped with the last floor it saw 0.33 to 0.39 m ahead of the
trunk, marked the place and walked off. Three things it showed, each changed since:

- The bearing away did next to nothing: asked 0.2 to 0.5 rad/s the gait turned 19 degrees in
  4 s. Walking, Dukki's gait makes nothing of a turn under about 0.25 rad/s (asked 0.2, 0.4 and
  0.6 it turns at 0.06, 0.17 and 0.37). The bearing is now 0.8 rad/s, and it replaces a route's
  turn towards the edge where it was added to it.
- Turning away, the duck was stopped by the same edge twice more and marked two more places for
  good, 0.24 and 0.40 m back from the edge on floor. A stop met standing or turning within
  0.5 m of a place already marked marks nothing; a walk into an edge always does.
- Between its side glances the head held the yaw of whatever turn came before the walk (it was
  set once per glance), and in the run before this one the duck walked at 0.4 m/s with its head
  28 degrees to the left: the sensor sees 22 degrees to either side, so straight ahead was out
  of view. The head now follows the walk tick by tick, looking at where the duck will be 0.4 m
  on by the turn its gait will make of what is asked, and under a warning it looks straight
  ahead and does not glance. Over 48 seeds of the test rooms nothing moves by more than a point
  or two.

A second run there the same evening (20 minutes on its own, started facing the stair at an
angle) met the edge twice, 13 minutes apart, stopped both times and left one mark each time. Both
times it came on the edge while turning on the spot, so the bearing away was not tried: the
warning was up five times, each time standing or turning. What the run did show was not about
stairs:

- It fell twice, forwards, at the same place about 0.7 m from where the edge was marked: beside
  something tall with a lip 3 to 5 cm high by the sensor's reading at its foot. The lip was seen
  clearly from 0.25 m (sigma 1 mm, 800 to 1200 kcps) and taken for floor. The floor itself reads
  2 cm low on Dukki, so the mapper's margin of 3 cm and 3 cm a metre asked for 5 to 6 cm of real
  height. `--floor-offset-m 0.02` puts the floor at zero for returns within 0.35 m. Replayed
  over that run the gate then goes inside its stop distance 1.9 s before the first fall. It sees
  nothing until 0.1 s before the second, which it would not have saved: there the duck had
  turned on the spot beside the lip and stepped onto it from the side, under the sensor's view.
  The price over the same run is 51 more times inside the stop distance while walking, 27 of
  them within 3 s of a stop the duck made anyway and 24 where it walked on (9 of those beside
  something tall); over two older runs, 17 in 492 s of walking and 10 in 287 s. Applied at every
  range it was 77, 57 of them from the top rows grazing the floor 0.35 to 0.7 m off.
- Of the 120 places the gate stopped it for something standing, the map had a wall within
  0.25 m of 39. `mapping-design.md` §2.2 is why, and what was changed in the mapper for it.

With the offset and the mapper's two settings on the robot (09/12/2026, ten minutes from an
empty map, 61 m): 39 stops for something standing, one at the stair edge (met turning again, so
the bearing away is still untried in a walk) and no fall. That is 11.5 stops a minute of walking
asked for, where the same length of the run before had 15.8, and a third of the stops were at a
place it was stopped three times or more, where it had been three quarters. One run, started
somewhere else. Ten of the 39 were for something under 8 cm. About five were for one or two weak
returns 4 to 6 cm up and 0.4 to 0.6 m off, the floor by the look of them, and two of those the
offset let in where it fades out between 0.35 and 0.45 m: `--floor-offset-within-m 0.30` is the
thing to try if they are a nuisance.

The offset did not last (11 to 12/12/2026). It puts the floor at zero only for a head that points
where its joints say. Dukki's head sat 2 to 7° further down than that, a different amount from
one recording to the next, and at the far end of that range the offset reads clear floor as
something standing. Two rules that do not lean on the joints replaced it. `--floor-plane-m` takes
the floor from the frame itself. `--floor-derived-m` corrects the kinematics, with the head's own
IMU for the tilt and the sensor's own floor returns for the distance. Walking, the whole floor's
reading moves together by a centimetre or two from one frame to the next; the head IMU is steady
in about one walking frame in twenty and explains almost none of that. Only the frame's own floor
returns take it out, which is why the derived rule uses a frame's own figure for the distance
when it agrees with the slow one. Replayed through the gate (`obstacle_replay.rs`) over the same
recordings, times inside the stop distance while walking:

| Recording | No floor rule | Offset 0.02 | Plane 0.025 | Derived 0.035 |
|---|---|---|---|---|
| Autonomy, head 4° down (11.9 min) | 51 | 75 | 65 | 59 |
| Autonomy, head 7° down (9.2 min) | 88 | 125 | 83 | 52 |
| Autonomy, head 3° down (10.9 min) | 49 | 66 | 69 | 68 |
| Autonomy, two walk policies back to back (3.5 and 2.6 min) | 19, 22 | 60, 44 | 15, 20 | 13, 20 |
| Clear floor, walked by hand | 4 | 8 | 9 | 11 |
| A 6 cm thing, walked at by hand | 0 | 6 | 7 | 13 |

The 6 cm thing is seen from 0.6 m by the plane and the derived rule alike. Live, the derived
rule made 2.7 stops a minute with the head 4° down, and the plane alone 4.4 a minute with it 7°
down, 15 of its 40 stops in frames the plane could not judge, which fall to the rule before it.
Dukki runs the derived rule with the plane behind it. Neither has been tried against something 3
to 4 cm high, which is where they would differ.

With `project.drop_m` (0, off, by default) the mapper drops a return further than that under the
floor whole, so the tread below is not drawn as floor. Past an edge the map then stays unseen,
which to the planner is what an unexplored room looks like and the best place to go; so where a
drop has stopped the duck is shut to routes for as long as it stays switched on, where the memory
of a wall lasts a minute.

**Walked over the edge (17/12/2026).** On its own from an empty map
(`mapsession-think2-softJ-20261217-110731`), Dukki stopped at the top of the stairs and marked
it, and 42 s later came at the same edge 0.34 m along, was told to stop with the edge no more
than 8 cm past its beak while walking at 0.37 m/s, and went over; it was caught by hand. The
recording replayed (`obstacle_replay`, with `--zones` for every return):

- It came at the edge round the end of a wall. The wall was inside the reaction distance on its
  left, the gate turned it right at 0.8 rad/s, away from the wall and round its end, and with the
  wall clear the open stairwell was the clearest way there was: the walk went back to 0.33 to
  0.37 m/s.
- In the half second before the stairwell came into view the head was on a side glance, 0.5 rad
  to the left of a walk that was turning right.
- The first frame to show the stairwell (5 beams back from more than a metre under the floor) was
  0.42 s before the stop, with the edge at most 0.20 m past the beak. Seven frames showed it, 17
  to 36 beams each from the second on. The rule threw at least three of them away for the head
  pitching (0.54 to 0.81 rad/s) and wants two kept frames running: the first two it read a drop
  in were the sixth and seventh.
- So a walking head had made the rule nearly blind, and had since autonomy began: on its own the
  duck's head pitches at a median 0.55 rad/s while it walks (the walk policy, softJ or nohopF
  alike), 55 % of walking frames were thrown away, 18 to 21 % could confirm a drop, and the
  longest stretch with none that could was 1 to 3 s in each of nine runs. The stair approaches
  that set the rule's distances (07/12) were walked by the pad with the head still.
- The warning never came: the floor 0.6 to 1.0 m off was behind the wall.
- The mark of 42 s before shut 0.2 m of floor to routes, and nothing else looked at it.

Three changes, none of them tried at the stair:

- A pitching head is allowed for, not thrown away (`DropRule::pitch_slack_s`, 0.15 s;
  `max_pitch_rate` now off). The head is taken to be within its pitch rate times 0.15 s of where
  the joints put it: a beam is asked for the floor only if it would meet it near enough with the
  head that much higher, and a return is under the floor only by `--drop-m` and that much more of
  its range. The far side of a stairwell is a metre and more under the floor, which no nod is.
  Replayed, this run's stop comes at the second frame, about 0.4 s earlier, with the edge at most
  0.19 m past the beak, and the duck also stops as it walks past near the stair top 70 s before. Over
  26 minutes of walking on flat floor in six runs the rule stops the duck 4 times where it did
  twice, one of them for what looks like the same stairwell seen on 12/12 (with no allowance and
  no limit, 25 times; 0.1 s, 7; 0.2 s, 3).
- A place marked as where the floor ends warns and stops by itself (`with_marked_drops`): within
  0.35 m of the way and 0.8 m of the beak it is the warning (0.2 m/s, bearing away, no glances),
  and within 0.25 m of the way and 0.3 m of the beak it is a drop ahead, which is 0.2 m further
  back than the beak was when the sensor stopped it. By the recording's odometry the first mark
  was about 0.25 m to the right of the way from two seconds before the stop.
- No side glance while the walk turns faster than 0.3 rad/s, turns first, or has something
  inside the reaction distance.

Still as they were: a mark is one point for an edge a metre wide, and is forgotten when `autod`
restarts or the map is wiped; the planner sends the duck to unseen floor, and past an edge the
floor is unseen for good; a stop from 0.37 m/s takes about 0.1 m; and a false stop for a drop now
leaves a mark that slows the duck there until `autod` restarts.

`--status-socket` is what Dukki's map viewer draws the route, the stops and the gate from
(`scripts/policy/map_view.py` in the dukki repository).

**Two things that run found in the brain as shipped**, both fixed for every robot:

- Sitting down carries the trunk back over its heels. With a wall the map knew within 35 cm
  behind, that read as backing into it: the duck braced, the brace was at once taken for somebody
  having sat the robot down, a new nap began, and so on every tick of the sit (46 times in two
  naps). A seated duck's odometry is no longer read for walking backwards.
- `autod/examples/obstacle_replay.rs` runs the obstacle model over a recorded session and says
  which returns made the gate act: by sensor row, height and distance, and against what the
  mapper's stricter projection makes of the same return. On that run 69 % of the returns in the
  corridor were obstacles to the mapper too, 16 % it calls floor (the obstacle model takes the
  sensor's distance as along the beam, knows nothing of the 3° the sensor sits low, and calls
  floor only what falls within 15 % of the sensor's height), and 15 % carried a status the mapper
  does not believe. `--dump` and `--trace` give every return and the summary the brain was
  handed, to find what a given stop was made of; `--zones` every return, floor or not, with
  the sensor's sigma and signal; `--floor-like-mapper`, `--floor-offset-m`, `--floor-plane-m`,
  `--floor-derived-m` with `--head-imu-mount` (it reads the recording's `head_imu.jsonl`), `--statuses`,
  `--max-sigma-mm` and `--frame-lag-ms` replay with those arguments' model, and `--gate-hits FILE` writes
  what the gate took for obstacles under the rule in force. `route_replay.rs` with `GRID_OUT=`
  writes the map's grid as text, to hold a recording against.

### Where things are (`--remember`)

A duck that says what it sees (`--see`) hears, for each of `mediad`'s looks, what the detector
found and where in the picture: the camera rays of each box's centre and foot. With `--remember`
each finding is put on the map and kept (`things.rs`).

- **A thing that stands on the floor** (a person, a dog, a chair) is where the ray of its foot
  meets the floor, by the head's joints and the trunk's measured gravity and height: the
  projection `robotd`'s follower walks after. A box cut off by the bottom of the picture has its
  foot nearer than that, so it is no further than the first wall the map has that way.
- **A thing that does not** (a television, a cup) is put at the first wall `mapd`'s grid has
  along its bearing, the cabinet or table it is on, and not placed where the map has none.
- The robot is taken as it was `--see-lag-ms` (150) before the look was heard, from the last
  second of state samples: during a head sweep the head is not where it was.
- Only while the map pose is known, and never fallen or carried.

The memory joins a finding to a thing of the same name within 0.7 m plus a fifth of the distance
it was seen from, the near sightings counting most for its place. A thing found in one look only
is dropped after a minute; a thing that moves about (person, cat, dog, bird, ball) is where it
was last seen and is dropped five minutes after. A remembered thing met again where it was after
two minutes away is raised to `sayd` as `saw_again`, and the one remembered dog met somewhere
else as `saw_moved`, in place of `saw`. What is known goes out on the status socket (`things`:
name, place, looks, age) and into `things.json` in the state directory every minute and at the
end of a session. A map that shrinks to nothing, or is less than half the size of the one the
things were saved with, is another map, and the memory is emptied.

`autod/examples/things_replay.rs` runs it over a recording with the looks
`things_watch.py` logged beside it. On the one such run there is (11/12/2026, 1,310 looks) repeat
findings of the same thing fall 0.2 to 0.5 m apart, and most findings of chairs and beds
are single looks that never repeat: what the memory can know is set by the detector, not by the
geometry.

### Walking up to somebody (`--greet`)

With `--greet` the duck goes over to the people and pets it sees and says hello. It builds on
`--remember`: who is where is the memory's word, in the map's frame, so it happens only while
the map knows where the duck is.

- **Who.** `main.rs` offers the brain one friend a tick (`World::friend`): the nearest thing of
  a kind in `--greet-things` (person, cat, dog) that the memory takes as there, found in three
  looks one after another (none more than a second after the last, `Thing::run`) with a score
  of `--greet-score` (0.6) or better among them, seen in the last ten seconds, and of a kind not
  visited in the last `--greet-again-s` (180). The looks have to be running ones: counted over
  all the time a person has been known, one stray look that says person sets the duck off. That is surer than what earns a remark:
  a word about a person who is not there costs nothing, a walk across the room to nobody does.
  While a visit is on it offers the one being visited, wherever the memory now has them.
- **When.** Somebody seen in the last two seconds interrupts Chill, LookAround and Wander.
  Somebody seen in the last six is gone to when the brain was about to pick its next state
  anyway, which is how a survey that swept the head past them ends. Not within 30 s of the last
  visit, not below 0.2 energy, not while warned of a drop, and not from further than 3 m.
- **The way (Approach).** With `--plan-routes`, a route to the floor the map has seen clear
  that is `--greet-m` (0.5) to 0.9 m from them with no wall of the map's between it and them,
  the shortest walk winning: round the end of a wall to their side of it. Where the map has no
  such floor (a person in the middle of a room often stands on floor it has not seen), the
  straight line to a spot `--greet-m` short of them, unless the map has a wall on it or the
  duck was lately stopped on it. No way, no visit, and none looked for again for 4 s. The walk
  is Wander's, obstacle gate, drop caution and all, without the side glances: the head stays on
  the way, which is where they are. When they move 0.35 m the way is set afresh, at most every
  1.5 s. It lasts 40 s at most.
- **Arriving.** Within 0.1 m of the stand-off from them; or at the end of the way; or when what
  the sensor has ahead, inside the react distance, is towards them and about as far off as
  they are (within 0.45 m). That last is them, legs and all: the place is not marked as shut
  and the duck does not turn away. Anything else that stops the walk is gone round by a new way
  (three times at most) or ends the visit.
- **The greeting (Greet).** Four to six seconds standing: the body turns to face them when
  they are more than 0.5 rad off, the head does the rest, pitched up 0.45 rad at a person and
  level at a pet, cocking from side to side. Somebody who came to the duck (already within
  0.75 m) is greeted where it stands. Somebody not seen for 8 s on arriving has gone: a look to
  both sides instead.
- **Words.** `approach` on setting off, `greet` in front of them, `missed` when they have
  gone, each with the friend's name, so `sayd` takes `greet_person` and so on. These are said
  whatever was said just before (a visit is paced by the visits), and `main.rs` holds one up to
  4 s for the duck to finish what it is saying. Nothing the camera sees is remarked on during
  a visit, and whoever was greeted is not then also "seen".

`World::friend` is `None` on a robot without the argument, and the brain then draws no dice
and takes no branch it did not before: ten minutes with and without are the same commands
(`with_nobody_about_a_duck_that_greets_is_the_same_duck`). In the test rooms, with a stand-in
for the camera that puts a person and a cat a hand's width or two out
(`in_the_rooms_whoever_is_about_is_greeted`, three seeds of ten minutes): 3 to 6 greetings,
from 0.5 to 1.0 m, none through a wall, never nearer than 0.49 m to anybody on a visit, and
the rooms explored as far as without (96 to 99 % of the floor mapped).

Not there yet: it has not run on a robot; it does not follow somebody who walks off (it goes
to where they were last seen, and says they have gone); the camera does not tell one person
from another, so "the same kind" is the whole of whom it has greeted.

## 8. What is not here yet

- **A drop it can trust.** `--drop-m` (§7) is geometry and two flat-floor numbers until it has met
  a stair. It sees a drop only ahead, with the head pitched down as it is walking; nothing looks
  behind, and while the duck is lost in its map it does not know where the drops it met are.

- **Going somewhere on purpose.** Planning a path on the grid around what the map knows — back to a
  favourite nap spot, to where the ball was last seen. Goals are still straight lines.
- **A wiped map leaves the saved novelty grid behind**, in a frame that no longer exists. It fades
  like any other memory; nothing yet notices the wipe.
- **The social and musical ideas.** See the holding pen; they land as inputs and states of this
  brain, not as modes beside it.
- **A real arbitration layer in `robotd`.** That would let the app or a remote peer preempt as
  well (`architecture.md` §6). §3 is two cooperating clients, which is all that two local clients
  need.
