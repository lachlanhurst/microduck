# The servo bridge protocol

How the compute module talks to the servo bridge on a J288 microduck: the link, the frames, what
each message carries, the timing and the watchdog. `duck-bridge-proto` is the one implementation
and is built by both ends; this page owns the reasoning, the crate owns the byte layout.

The bridge is an STM32G474 on a WeAct core board in the trunk. It owns up to four J288 servo bus
segments (single-wire, 6 Mbps; three on this robot) and the trunk IMU (LSM6DSV16X with on-chip SFLP fusion), and its
firmware lives in the `dukki` repository (`src/bridge`). On this side, `duck-control`'s
`BridgeIo` implements `RobotIo` over the protocol, and robotd selects it with `[bus] backend =
"bridge"`. The hardware — pins, wiring, why there is a bridge at all — is `dukki`'s
`docs/hardware.md` §5.

## 1. The shape: the bridge runs freely, the compute module asks

The bridge polls every servo on its own schedule, about 500 times a second each, serving its
segments side by side so a pass over all fifteen takes about 0.7 ms, and always holds the latest
reply from each servo and the latest IMU sample. The compute module, once per control tick:

1. sends a `SampleRequest`; the bridge starts a pass over the servos at once and answers with a
   `Sample` when a pass that started after the request completes, so the positions in it are
   under a millisecond old;
2. runs the policy;
3. sends `Targets`, which the bridge applies on its very next exchange with each servo, mid-pass
   if one is under way.

The control rate is still the compute module's choice alone. `control.hz` can be 50 or 100 — or
anything the link budget below allows — with no change to the bridge or the protocol. A full
`Command` (modes, gains, actions) goes only when one of those changes and about once a second as a
refresh, and a full `State` (temperatures, faults, counters) is asked for about once a second just
after a tick's targets, so neither sits between a sample and the policy.

Protocol 1 answered every tick's `StateRequest` at once from memory, with a 628-byte `State`, and
sent a 367-byte `Command`. Measured on the bench with `examples/bridge_latency` at kp 1, the time
from a servo's sample in the frame a tick read to that servo acting on the tick's command was about
12.75 ms at the median, almost all of it the link and the wait for the bridge's next pass.
Protocol 2 with the bridge's segments side by side measures 4.75 ms (`dukki` hardware.md §5.5).
That figure, plus inference, is what the RL simulation's command delay stands for.

The alternative of the bridge pushing a sample after each command does not suit a fixed control
rate: the sample would be most of a tick old when the next tick reads it.

## 2. The link

USART1 on the bridge (PA9 TX, PA10 RX) to UART7 on the CM4-NANO-A header (pin 18 RX, pin 16 TX),
full duplex, 3.3 V both sides, 8N1, no flow control, **2 Mbps**. 168 MHz / 2 Mbps is an integer
divider on the bridge; 4 Mbps (also integer) is the planned step once the neck harness has been
checked on a scope. `[bus] bridge_baud` must match what the firmware runs.

The bridge receives into a circular DMA buffer. Its servo transactions run as polled register
loops with interrupts masked for about 120 µs each, and an interrupt-driven receiver would lose
link bytes in those windows; the DMA keeps receiving through them. It runs USART1 with the
hardware FIFO off, because DMA transmits with it on never reached the pin after boot.

On the compute module the vendor kernel receives UART7 in interrupt mode (its DMA receive lost
frames), with a 16-byte FIFO that leaves about 40 µs per interrupt at 2 Mbps. A boot service from
`dukki`'s `setup-bridge-link.sh` moves the interrupt off CPU 0, which takes nearly every other
one, to a little core of its own. On bench leads about 3 to 5 state requests in 6,000 went
unanswered at 100 Hz; `BridgeIo` reports each as a failed read, which robotd coasts over. `dukki`
hardware.md §5.5 has the measurements.

## 3. Frames

```
SYNC 0xD5 0x6B · version (1) · kind (1) · payload length (2, LE) · payload · CRC-32 (4, LE)
```

- **CRC-32** is the standard one (ISO-HDLC, as zlib and Ethernet use), over everything after the
  sync bytes. Any tool can check a captured frame.
- **Resynchronisation.** A receiver drops bytes up to the next sync pair, and a frame that fails
  its CRC costs only its first byte, so a sync pair inside a corrupt frame cannot hide the good
  frame after it. Bad frames are counted on both ends.
- **Version.** `PROTOCOL_VERSION` is bumped whenever a layout changes. A frame of another version
  is rejected, not misread. `BridgeIo::open` asks for `Info` first, so a bridge on another
  version fails the open with a message that says so, before anything is commanded.
- Fixed-length payloads, little-endian, `f32` for physical quantities.

## 4. Messages

| kind | direction | reply | sent |
|---|---|---|---|
| `SampleRequest` 0x06 | compute → bridge | `Sample` 0x86, after a fresh pass | every tick, at the start |
| `Targets` 0x05 | compute → bridge | none | every tick, after the policy |
| `Command` 0x01 | compute → bridge | none | when a mode, gain or action changes, and about once a second |
| `StateRequest` 0x02 | compute → bridge | `State` 0x81, at once | about once a second, after a tick's targets |
| `InfoRequest` 0x03 | compute → bridge | `Info` 0x83 | at open |
| `HostStatus` 0x04 | compute → bridge | none | once a second, and at once when its state changes |

**Servo slots are servo IDs.** Every J288's ID is its joint's index (`dukki`'s `motor-setup.md`),
so slot `j` of a command or state is joint `j` of `JOINT_NAMES`. The bridge does not know which
segment a slot should be on; it reports which segment each ID answered on.

**Units** are output side and SI: rad, rad/s, N·m, N·m/rad, N·m·s/rad. Position is the J288's
multi-turn position relative to where it powered up. Joint zeros and directions belong to the
compute module and are a calibration step that does not exist yet.

### `Command` (367 bytes framed)

A sequence number, the compute module's clock, and per servo: mode (`Stop`, J288 mode 0, a
viscous brake; or `Foc`, mode 1), target position, target speed, kp, kd and feed-forward torque —
the J288's full hybrid control, not only position. Held until the next command.

Per servo there is also a one-shot **action** (clear faults, J288 mode 6; reset, mode 7) with an
`action_id`. The bridge performs the action when the id changes, and 0 never triggers, so a lost
or repeated frame neither skips nor repeats it. `BridgeIo` uses clear-faults for
`RobotIo::reboot`; reset is not used, because it is not known whether a J288 keeps its multi-turn
position across one.

### `Targets` (82 bytes framed)

A sequence number (shared with `Command`'s), the compute module's clock and a target position for
each servo. The bridge takes everything else — mode, speed, gains, torque, actions — from the last
full `Command`. It feeds the watchdog and counts as a command for `command_seq`. `BridgeIo` sends
targets alone when nothing but the positions changed since its last full command, sent under a
second ago.

### `Sample` (228 bytes framed)

What a tick reads: the bridge's sequence number, the request's timestamp echoed (as for `State`),
the bridge's clock, the last command's sequence number and age, the flags; per servo the segment
or absent, position (`f32`), the bridge's velocity and the torque as signed 16-bit counts of
0.002 rad/s and 0.0001 N·m (±65 rad/s and ±3.3 N·m, saturating), and the reply's age; and the IMU's
status, 14-byte block, age and rotation-sample counter. `BridgeIo` builds `Sensors` from it.

### `State` (636 bytes framed)

- **Sequence and timing:** the bridge's own sequence number; the last command's sequence number
  (so the compute module sees when a command landed); the request's timestamp echoed (so a reply
  that arrives after its wait gave up is recognised and skipped, never taken as the next tick's);
  the bridge's clock; how long ago the last command arrived.
- **Flags:** `COMMANDED` (a command has arrived since the bridge started), `WATCHDOG` (§5) and
  `SHUTDOWN_REQUESTED` (the bridge's shutdown button was held, below).
- **Per servo:** the segment it answered on, or absent; position; the servo's own filtered speed;
  a velocity the bridge computes from position differences over about 15 ms of polls (the one the
  policy gets, `dukki` hardware.md §5.1.1); torque; housing and winding temperature; supply
  voltage; mode; fault and warning bits; the 13-bit output-shaft encoder; how old the reply is;
  replies and failures counted.
- **IMU:** the 14-byte block `SflpDecoder::decode_bridge` reads: gyro counts as on the
  `imu_to_dxl` board, then the orientation as w, x, y, z in `i16` counts of 2⁻¹⁴
  (`IMU_QUAT_LSB`). The gyro is at ±2000 dps (`IMU_GYRO_MDPS_PER_LSB`, protocol version 3,
  23/11/2026), not the board's ±500: Dukki's roll-overs pass the ±500 range's 10 rad/s. The
  orientation is the chip's SFLP game rotation carried between its samples by the bias-corrected
  gyro (protocol version 4, 08/12/2026). The chip itself sends only x, y and z as half floats,
  and w rebuilt from them is lost within a few degrees of a half turn from its start frame:
  up to 2.8° of error, seen on Dukki as about 1.5° of flicker with nothing moving (`dukki`
  `src/bridge/src/attitude.rs`). The chip's last word goes along unchanged as `sflp_raw` for
  comparison; plus the chip's gravity and gyro-bias estimates, sample counters, FIFO overruns and the sample's age.
  `BridgeIo` judges staleness by the rotation-sample counter, not by comparing bytes.
- **Pack voltage** from the bridge's ADC in mV, 0 until it measures; `BridgeIo` falls back to the
  servos' mean supply voltage until then.
- **Bridge health:** passes over the segments, the last pass's duration, link frames rejected.

### `Info`

Protocol version, firmware version, system clock, link baud, watchdog period, and the segment
each servo ID was found on.

### `HostStatus` (13 bytes framed) and the shutdown button

The compute module's state, `Running` or `ShuttingDown`, and its hottest thermal zone in 0.1 °C
(`TEMP_UNKNOWN` when unread), for the bridge's status display. Not answered.

The bridge has a shutdown button (`dukki` hardware.md §5.8). Held for 3 s, it sets
`SHUTDOWN_REQUESTED` in every `State` until a `HostStatus` reports `ShuttingDown`, which is the
acknowledgement; a request nobody acknowledges lapses after 10 s, so a press while robotd is not
running cannot shut the head down when it next starts. robotd answers it with its own shutdown,
sitting the robot down before `systemctl poweroff`, as for the pad's held Select: the request is
latched like `robot.shutdown` and acknowledged on the tick it is seen (`RobotIo::shutdown_requested`
and `report_host`). robotd also reports `ShuttingDown` for a shutdown from any other cause, and
sends a `HostStatus` once a second with the hottest thermal zone. `examples/bridge_probe` still
stands in for it when robotd is not running.

The bridge cannot see the compute module halt. Once a `HostStatus` has said `ShuttingDown` and
commands have then stopped for 20 s, it shows the head as off and safe to cut power, and on the
carrier PCB releases its power hold, which turns the robot off; a request left unanswered for
10 s cuts the power without waiting (`dukki` bridge-pcb.md §6.5). Timed 24/10/2026, the CM4 is
through its shutdown about 2 s after `systemctl poweroff`.

Both arrived without a version bump: no existing layout changed, older bridge firmware counts a
`HostStatus` as a bad message and carries on, and older compute-side software ignores the flag.

## 5. The watchdog

If no `Command` arrives for **100 ms** — five ticks at 50 Hz, ten at 100 Hz — the bridge stops
every servo (mode 0) and sets `WATCHDOG` in each state frame; the next command clears it. It
exists because the J288's own frame timeout can never fire on this robot: the bridge keeps every
servo's link alive by polling, so a crashed robotd or a cut link would otherwise leave the servos
holding the last command indefinitely.

**This conflicts with robotd's restart contract,** and the conflict is open. robotd is written so
that a restart mid-update leaves a standing robot standing: "the servos hold their last commanded
goal while this process is dead" (`adopt_startup_pose` in `robotd/src/main.rs`). With the watchdog as built, a robotd
restart stops every servo after 100 ms and the robot sags into the brake. The two options are a
watchdog that holds the last command (the Dynamixel behaviour, and the restart contract kept) or
one that stops (a dead robotd cannot leave a fallen robot pushing). Until it is settled the
firmware stops.

Before the first command since power-up, the bridge's servos follow its bench console's test modes
(stop by default), so a bridge with no compute module behaves as it did on the bench.

## 6. Link budget

Per tick: a sample request (18 bytes) and targets (82) one way, a sample (228) the other. Once a
second also a full command (367), a state request (18) and a state (636). At 2 Mbps, 10 bits per
byte:

| | 50 Hz | 100 Hz |
|---|---|---|
| compute → bridge, per tick | 0.5 ms of 20 ms | 0.5 ms of 10 ms |
| bridge → compute, per tick | 1.1 ms of 20 ms | 1.1 ms of 10 ms |
| sample round trip (measured) | about 3.5 ms | about 3.5 ms |

The sample round trip includes the bridge's pass over the servos. `HostStatus` adds 13 bytes a
second. The link is full duplex, so the two directions do not add, and the once-a-second full
frames go in the part of a tick that has nothing else on the link. 4 Mbps halves every wire
figure. `BridgeIo` waits 8 ms for a sample or a state before failing the read.

## 7. What is not here yet

- Joint zeros and directions (`dukki` hardware.md §12).
- robotd's side of the shutdown button: acting on `SHUTDOWN_REQUESTED` and sending `HostStatus`.
- The bridge's own pack-voltage ADC on PA0; the field is in the frame.
- Reflashing the bridge from the compute module over this same link (`dukki` hardware.md §5.5).
