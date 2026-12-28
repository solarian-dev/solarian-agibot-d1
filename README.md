# solarian-agibot-d1

The Agibot D1 Ultra quadruped for the [Solarian](https://solarian.dev)
robotics framework: its walking base, its head camera, what each hand sign
makes it do, the MuJoCo body it glides on in simulation, and the bridge that
drives the real robot over `dog_task`'s L1 protocol (JSON over UDP), from a
computer on the dog's Wi-Fi.

> **It works only with the D1 Ultra.** That is the one model it was written for
> and tried on. The other D1 models are not supported: do not run it on them.

Agibot and D1 are trademarks of their owner, and ZSL-1 of ZsiBot; this
project is not affiliated with or endorsed by Agibot or ZsiBot.

## Status

The modules and skills are tested in simulation, on the `fake` transport and
against an emulator of `dog_task`. On the real robot, this is what has been tried,
with one D1 Ultra:

- **Done:** taking control and giving it back with the dog lying still, standing
  up, slow turns, and a timed walk of about half a metre.
- **Read only:** the hand signs, with the dog's camera and nothing commanded.
- **Not done:** any hand sign or palm acting on the dog, a completed walk to a
  goal, how it brakes when the link is lost, taking it back with the remote while
  it walks, and leaving lock with a stand up. How this version gives control back
  (repeated until the robot confirms it, after zeros if the dog walked) was tested
  only against the emulator.

Pauses of 0.5 s or more in the dog's state were frequent over Wi-Fi. Each one
disarms the base until a person takes control again.

## Installation

```bash
pip install solarian-agibot-d1
```

Or from a clone, which works before the package is on PyPI:

```bash
git clone https://github.com/solarian-dev/solarian-agibot-d1
pip install ./solarian-agibot-d1
```

### To recognize hand signs

The hand signs come from the
[solarian-hand-signs](https://github.com/solarian-dev/solarian-hand-signs) plugin, a
dependency. To recognize them you also need MediaPipe, on the computer that runs the
robot process. MediaPipe asks for `opencv-contrib-python`, which overwrites the
`opencv-python` that Solarian pins (both ship `cv2`), so install it without its
dependencies. The `signs` extra brings the one other package it needs:

```bash
pip install "solarian-agibot-d1[signs]"
pip install --no-deps "mediapipe>=1.4,<2"
```

From a clone, the first line is `pip install "./solarian-agibot-d1[signs]"`.
`pip check` then says that `opencv-contrib-python` is missing: that is expected.

MediaPipe sends Google metrics about its performance and use, not the images: see
Privacy in the [solarian-hand-signs README](https://github.com/solarian-dev/solarian-hand-signs#readme).

## Quick start in simulation

No robot is contacted here, and MediaPipe is not needed. Create a project and seed its configs:

```bash
pip install "solarian[sim]"
solarian create-project my_d1
cd my_d1
solarian install agibot-d1
solarian install hand-signs
mkdir -p assets
```

With a clone beside the project, use `solarian install ../solarian-agibot-d1` for
the first of the two installs.

`my_d1/robot.py`:

```python
from solarian.core import Robot
from solarian.sim import CameraMount, ModuleAttachment, SceneConfig
from solarian_agibot_d1 import D1_BODY_MJCF
from solarian_agibot_d1.camera import D1CameraModule
from solarian_agibot_d1.module import D1BaseModule
from solarian_hand_signs import SignsModule


class MyD1Robot(Robot):
    base = D1BaseModule()
    head_camera = D1CameraModule()
    signs = SignsModule()

    scene = SceneConfig(
        world_mjcf="assets/sim_scene.xml",
        attachments=[ModuleAttachment(module="base", mjcf=D1_BODY_MJCF, prefix="body/")],
        cameras=[CameraMount(name="head_cam", site="body/camera", fovy=70.0)],
    )
```

`my_d1/observation.py`:

```python
from solarian.core.observation import ModuleObs, Observation, SensorField

from my_d1.robot import MyD1Robot


class BaseObs(ModuleObs):
    x = SensorField(MyD1Robot.base.x.pos)
    y = SensorField(MyD1Robot.base.y.pos)
    yaw = SensorField(MyD1Robot.base.yaw.pos)
    height = SensorField(MyD1Robot.base.height.pos)


class HeadCameraObs(ModuleObs):
    image = SensorField(MyD1Robot.head_camera.camera.rgb_image)


class SignsObs(ModuleObs):
    pass


class MyD1Observation(Observation):
    base = BaseObs()
    head_camera = HeadCameraObs()
    signs = SignsObs()
```

`my_d1/action.py`:

```python
from solarian.core.action import Action, ModuleAction


class BaseAction(ModuleAction):
    pass


class HeadCameraAction(ModuleAction):
    pass


class SignsAction(ModuleAction):
    pass


class MyD1Action(Action):
    base = BaseAction()
    head_camera = HeadCameraAction()
    signs = SignsAction()
```

`assets/sim_scene.xml` (it must set `integrator="implicitfast"`):

```xml
<mujoco>
  <option integrator="implicitfast"/>
  <worldbody>
    <light pos="0 0 3"/>
    <geom type="plane" size="0 0 0.05"/>
  </worldbody>
</mujoco>
```

`my_d1/controller.py`:

```python
from solarian.core import Controller
from solarian.core.action import Action, ActionType
from solarian.core.event import EventType, event_handler
from solarian.core.skill import Tool
from solarian_agibot.action import AgibotAction
from solarian_agibot.skills import WalkSkill
from solarian_agibot_d1.skills import D1PostureSkill, D1StopSkill


class MyD1Controller(Controller):
    tools = {
        "walk": Tool(WalkSkill, {"base": "base"}),
        "posture": Tool(D1PostureSkill, {"base": "base"}),
        "stop": Tool(D1StopSkill, {"base": "base"}),
    }

    @event_handler(EventType.KEY_DOWN)
    def on_key(self, event):
        # A person takes the dog and gives it back: never the agent.
        asked = {"t": AgibotAction.RESUME_CONTROL, "p": AgibotAction.HAND_OVER}.get(event.data.get("key"))
        if asked is not None:
            self.send_action(Action(
                action_type=ActionType.MODULE_ACTION,
                data={"base": {"action_type": asked, "data": {}, "params": {}}},
            ))
```

Then, each in its own terminal:

```bash
solarian run-server
solarian run-robot --sim --view
solarian run-controller
```

In sim the dog starts standing and nobody has to take control. On the real dog, `t`
takes control and `p` gives it back.

To try the hand signs, install [MediaPipe](#to-recognize-hand-signs), use the
controller under [The hand signs](#the-hand-signs) and, as the simulated camera sees
no hands, set `hand_sign_webcam: 0` and `hand_sign_crop: null` in the deployment.

## Modules and skills

| Name | Class | What it is |
| --- | --- | --- |
| Base | `D1BaseModule` (`solarian_agibot_d1.module`) | `x`, `y`, `yaw`: the planar pose in the odometry frame, commanded by a body twist (`ActionType.SET_VELOCITY`); `height`, 0 lying to 100 standing; `D1Action.STAND_UP`, `D1Action.LIE_DOWN` and `D1Action.LOCK` |
| Head camera | `D1CameraModule` (`solarian_agibot_d1.camera`) | `camera`: the dog's RTSP stream, a webcam or black |
| Posture skill | `D1PostureSkill` (`solarian_agibot_d1.skills`) | stand up, lie down or lock standing, as an agent tool or a key |
| Stop skill | `D1StopSkill` (`solarian_agibot_d1.skills`) | a zero twist to the base for 1 s |
| Hand-sign skill | `D1HandSignSkill` (`solarian_agibot_d1.skills`) | `solarian-hand-signs`' skill with the D1's mapping and caps, reported to that plugin's `SignsModule` |

`solarian install agibot-d1` seeds `conf/modules/base.yaml` and
`head_camera.yaml`, and `solarian install hand-signs` seeds
`conf/modules/signs.yaml`. The base's `sim_joint` names match the `body/` prefix
of the [quick start](#quick-start-in-simulation)'s robot.

### The base

The seeded limits are 0.3 m/s forward, 0.15 m/s lateral and 0.4 rad/s, and
walking stops 0.3 s after the last `SET_VELOCITY`. The bridge has no
speed limit of its own but the dog's: it reads the speed level that the dog
reports (1, 2 or 3 m/s forward) and sends each speed at that scale, so 0.3 m/s
is 0.3 m/s at every level. While the level is unknown it assumes the fastest,
and the dog walks slower than asked. Raising the config's limits is the way to
walk faster. `stop_at_once: true` sends a zero twist at once, as letting go the
remote's stick does, instead of ramping down. A twist that only turns also ends
the walk at once, and the turn keeps its ramp. On the robot `height` only reports, from the
odometry's z, and reads 0 while the odometry is stale. The dog walks only
standing: in sim while `height` is under 100, on the robot unless its
`feedback.control_mode` is `rl`, the base streams zeros and logs why.

A posture change cancels queued walking commands and the acceleration
ramp. Send a new command after the bridge confirms a walking posture.
`AgibotAction.HAND_OVER` cancels an active or pending takeover, stops
motion and returns control while keeping telemetry open. Read-only
transports never send commands. Check `bridge.authority()` for the
current state and start of the uninterrupted walking interval. An
`OPERATOR_TOOK_OVER` event indicates loss of permission. Only fresh
`remote` feedback confirms the return. A new session requires an
explicit `RESUME_CONTROL`.

On the robot the bridge logs its 50 Hz loop's timing every
`bridge_report_every_s` (10 s seeded, 0 for none): how late cycles woke,
the longest gaps, slots dropped after a stall, and the joysticks sent. A
gap of 0.15 s or more, half the transport's 0.3 s watchdog, is a warning
whatever that setting says. Each change of the robot's `feedback`
(`function`, `control_mode`) is logged once.

`D1Action.LOCK` sends lock (`0x9B`), only to a standing dog: it stays up and
the base does not walk it (zeros, and a log saying why) until a stand up or
lie down is sent, through a takeover too. Locked, the dog reported
`control_mode` `stay` under the remote. That `0x7A` (stand up) takes the real
dog out of lock has not been confirmed. In sim the dog stays standing and
refuses to walk the same way.

`D1PostureSkill` takes one `posture` parameter, `stand_up`, `lie_down` or
`lock`. It holds the base at zero twist until the odometry is still for
0.5 s, sends the change once and ends: ending means sent, not done. A
refused posture is reported as `D1Event.POSTURE_REFUSED` (`posture`, `why`;
`not standing` for a lock of a dog that is not up). If the dog never confirms
a posture, a warning says so after 7 s and it does not walk: send it again. Bind it with
`{"base": "base"}`; it preempts driving, so restart the drive skill after
it.

`D1StopSkill` streams a zero twist to `params["base"]` for 1 s, longer than
a held palm's repeat, and ends. Bound with `{"base": "base"}` it preempts
whatever moves the base, whoever started it, so it is the stop for the
agent, a key and a hand sign.

### The head camera

The sensor's `port` is the source:

- `rtsp`: the dog's H.264 1920x1080 stream at
  `rtsp://$SOLARIAN_D1_HOST:<rtsp_port>/<rtsp_path>` (8554 and `test` by
  default). Connecting with it is contacting the dog.
- `webcam:<index>`: a camera of this computer.
- `fake`: black frames.

A thread decodes each frame as its packet arrives (frame threading would
hold frames back unseen) and keeps the newest; a read shrinks it to
`width`x`height` (640x360 seeded, 16:9). A source that fails, or sends no
packet or no frame for 2 s, is opened again: 0.2 s after a session that
streamed 5 s or more, else after 1 s, then up to 5 s apart. A read with no
frame newer than `stale_s` returns black, with a warning at most every
10 s: nothing raises, but black has no hands, so `D1HandSignSkill` and
its palm stop see nothing until frames come back. A frame's stamp is its
packet's arrival minus the module's `receive_latency`. `report_every_s`
logs the rates, frame ages and conversion time. In sim it renders the
`head_cam` camera.

When the robot process runs on the dog itself, `decoder: hardware`
(`d1_camera_decoder` in the deployment) decodes `rtsp` on its RK3588 through
GStreamer's `mppvideodec`. On the dog, reading its camera 10 times a second
took 15% of a core instead of 45%, with frames about 20 ms older.
Without GStreamer, `mppvideodec` or its Python bindings (`python3-gi`), or if
it fails, the camera logs why and decodes in software, the default.

The camera runs as a process of its own, the default for a camera, so
decoding 1080p stays off the base's 50 Hz bridge.

### The hand signs

`D1HandSignSkill` is the `HandSignSkill` of the `solarian-hand-signs` plugin,
for this dog. How a sign is recognized, how long it is held, the settings, the
event and the controller's side are in that plugin's README. What this plugin
adds is the mapping, its caps, a fixed stop sign and the part of the image it
reads:

| Sign | Tool | Params |
| --- | --- | --- |
| `Closed_Fist` | `posture` | `posture: lock` |
| `Thumb_Down` | `posture` | `posture: lie_down` |
| `Thumb_Up` | `posture` | `posture: stand_up` |
| `Pointing_Up` | `walk` | `forward_m: 0.3` |
| `Pointing_Down` (index down) | `walk` | `forward_m: -0.3` |
| `Pointing_Left`, `Pointing_Right` (index to a side) | `walk` | `lateral_m: 0.3`, `lateral_m: -0.3` |
| `Thumb_Left`, `Thumb_Right` (thumb to a side) | `walk` | `turn_deg: 45`, `turn_deg: -45` |

- **The palm always stops, where it is seen.** `stop_sign` must stay `Open_Palm`,
  which cannot be mapped. With any other value the skill fails at start. It is
  not an emergency stop: keep the remote in hand, and read
  [how to take the dog back](#safety) first.
- **At 1 m, do not count on the palm: use the remote.** The standing dog's camera is low: a palm at
  face height or raised was not read there, only one at waist height. At 2 m all
  three were.
- **Only the top middle of the image is read**, 35% of its width and 62% of
  its height (`crop: [0.325, 0.0, 0.35, 0.62]`). Stand in front of the dog and hold the palm
  upright, in front of your body. On recordings of one person at 1 m and 2 m, with
  the dog standing and lying down, a palm with the fingers up, straight or tilted
  about 30 degrees, was recognized as the stop sign with either hand. With the arm stretched out to a
  side, or the palm held sideways, it is not. Live, this crop has been tried at 2 m only. Other people and distances have
  not been tried.
- **The other signs are not validated on the dog.** With the default `min_area`
  they do not work even at 1 m: a thumb covered about 0.3% of the image there, and
  the minimum is 1%. Lowering it far enough to read them at 3 m once gave a false
  `Thumb_Up`.
- **Only postures and short walks, never a trick.** A sign may start `posture`
  (`stand_up`, `lie_down` or `lock`) or `walk`, at most 0.3 m in all (0.3 m
  forward plus 0.3 m sideways is 0.42 m, too far) and 45 deg. The caps hold
  whatever the tool is called, and a mapping that breaks them fails the skill at
  start. `check_d1_commands` (`solarian_agibot_d1.skills.hand_sign`) is the
  same check, for a controller to repeat on what an event brings.
- **The dog goes where the person points.** Left and right are the image's, the
  dog's own: its camera is not mirrored. A webcam standing in for it must be
  unmirrored too, as OpenCV reads it.

The tools on the controller must have those names, `posture` (`D1PostureSkill`)
and `walk` (solarian-agibot's `WalkSkill`). Bind the skill with
`{"camera": "head_camera", "signs": "signs"}`, never with a `base` key, or
driving preempts it, and the palm's stop with it. The skill only reports: the
controller acts on each sign, the palm's stop included. With that plugin's
`SignCommands`, override `on_hand_sign_stop` to start `D1StopSkill` too: its
default only ends the running skills. The whole controller, which needs
[MediaPipe](#to-recognize-hand-signs) even in sim:

```python
from solarian.core import Controller
from solarian.core.action import Action, ActionType
from solarian.core.event import EventType, event_handler
from solarian.core.skill import Tool
from solarian_agibot.action import AgibotAction
from solarian_agibot.skills import WalkSkill
from solarian_agibot_d1.skills import D1HandSignSkill, D1PostureSkill, D1StopSkill
from solarian_hand_signs import SignCommands


class MyD1Controller(SignCommands, Controller):
    tools = {
        "walk": Tool(WalkSkill, {"base": "base"}),
        "posture": Tool(D1PostureSkill, {"base": "base"}),
        "stop": Tool(D1StopSkill, {"base": "base"}),
        "hand_sign": Tool(D1HandSignSkill, {"camera": "head_camera", "signs": "signs"}),
    }

    def control_step(self):
        self.watch_hand_signs()
        return super().control_step()

    def on_hand_sign_stop(self, event):
        super().on_hand_sign_stop(event)
        self.start_tool("stop")

    @event_handler(EventType.KEY_DOWN)
    def on_key(self, event):
        # A person takes the dog and gives it back: never the agent.
        asked = {"t": AgibotAction.RESUME_CONTROL, "p": AgibotAction.HAND_OVER}.get(event.data.get("key"))
        if asked is not None:
            self.send_action(Action(
                action_type=ActionType.MODULE_ACTION,
                data={"base": {"action_type": asked, "data": {}, "params": {}}},
            ))
```

A project changes the mapping, or any of solarian-hand-signs' settings, in
`conf/skills/hand_sign.yaml`. An entry replaces the default one whole, so it
needs both `skill` and `params`; `null` removes it:

```yaml
commands:
  Pointing_Up: {skill: walk, params: {forward_m: 0.2}}
  Closed_Fist: null
```

The other signs' directions still need checking at the dog's real camera distance.

## Simulation

`D1_BODY_MJCF` is the D1's body for `solarian run-robot --sim`. Attach it
with `prefix="body/"`, in a world that sets
`<option integrator="implicitfast"/>`: attached models' options are
dropped, and under Euler the servos diverge. It glides on planar `base_x`,
`base_y` and `base_yaw` joints instead of walking: footsteps and balance
are `dog_task`'s job, and what Solarian commands is a body twist. A
`base_z` joint lowers and raises the trunk for the postures, with the hips
and knees following, and a `camera` site looks forward.

The D1 is a rebadged ZsiBot ZSL-1. The body model and meshes under
`solarian_agibot_d1/assets/` (`d1_body.xml` and `meshes/`) are built
from ZsiBot's [genisom_model](https://github.com/zsibot/genisom_model)
(folder `genisom_l1`, commit 4b288f76), Copyright (c) 2025 ZsiBot, under the
BSD 3-Clause License (`solarian_agibot_d1/assets/LICENSE-zsibot-model`).
The links, joint frames, limits, masses and inertias are `genisom_l1.urdf`'s,
and the visual meshes are unchanged. The changes: the floating base became
planar joints and `base_z`, the legs are drawn standing and are visual only,
the joints got velocity and position actuators, the legs are gravity
compensated, and the camera site was added.

## Hardware

What you need:

- **A D1 Ultra**, and no other model.
- **Motion control firmware `0.5.1-xg`**, exactly. With any other the plugin only
  reads. `udp_probe` (below) records the version. If yours differs, open an issue
  instead of adding it to the list.
- **The dog's lowest speed level**, set with the remote before taking control. The
  plugin's speeds are computed for that level and it does not check it: at a higher
  one the dog goes two or three times faster than asked.
- **Battery at 20% or more.** Under that, or with no battery reading, it does not
  take control; if it falls under 20% later, it gives control back.
  `battery_floor_pct` in `conf/modules/base.yaml` changes that minimum, and 0 removes
  it: whoever operates the dog then watches its battery.
- **The remote with its app.** Tried with 2.4.9; L2+R2+A needs 2.4.5 or later.

Run the robot process on a computer joined to the dog's Wi-Fi access point,
such as the operator's laptop: nothing is installed on the dog. Set the
dog's address in the environment, never in a file of the project:

```bash
export SOLARIAN_D1_HOST=<the dog's address on its Wi-Fi>
solarian run-robot --deployment d1
```

`SOLARIAN_D1_HOST` has no default: unset, the UDP transports and the `rtsp`
camera fail and say how to set it.

Each base port is `<transport>:base`. The transport comes from the
deployment's `d1_transport`:

- `udp_read_only`, the default: the bridge sends heartbeats only and reads
  the robot's state. Nothing is commanded.
- `udp`: the bridge reads the robot and sends commands.
- `fake`: a D1 in memory that takes the same commands. The whole command
  path runs on a laptop with no robot.

The seeded configs read these deployment keys, each with a default:

| Key | Default | Read by |
| --- | --- | --- |
| `d1_transport` | `udp_read_only` | `base.yaml` |
| `d1_camera` | `fake` | `head_camera.yaml`: `rtsp`, `webcam:<index>` or `fake` |
| `head_camera_enabled` | `true` | `head_camera.yaml` |
| `d1_camera_decoder` | `software` | `head_camera.yaml`: `hardware` when the robot process runs on the dog |
| `d1_camera_latency` | `0.0` | `head_camera.yaml`: s from the picture to its packet's arrival |
| `d1_camera_report_every_s` | `0` (off) | `head_camera.yaml` |
| `hand_sign_crop` | `[0.325, 0.0, 0.35, 0.62]` | `D1HandSignSkill`: the part of the image it reads. Set `null`, the whole image, in a profile whose camera is not the dog's. A profile that extends it inherits the `null` |
| `hand_sign_execution_place` | `robot` | `D1HandSignSkill`, from solarian-hand-signs' `hand_sign.yaml`: `server` recognizes the signs on the relay. Not tried with the dog |
| `hand_sign_webcam` | `null` | `D1HandSignSkill`, from solarian-hand-signs' `hand_sign.yaml` |

For example, `conf/deployment/d1.yaml`:

```yaml
extends: localhost
d1_transport: udp_read_only   # udp to walk, fake for no robot
d1_camera: fake               # rtsp for the dog's camera
hand_sign_crop: [0.325, 0.0, 0.35, 0.62]   # the dog's camera, even if localhost sets null for a webcam
```

The base and signs modules run as threads of the robot process, their
default: every D1 bus in the process shares one bridge
(`solarian_agibot_d1.bridge`). Never set `execution: process` on them.

Two probes check a link before a session, each sending as little as it can:

- `python -m solarian_agibot_d1.udp_probe --out <file>` sends
  heartbeats only and records what the dog says, its rates and its modes.
- `python -m solarian_agibot_d1.control_probe --out <new file>`, with the
  dog lying still, takes control (`0xB3`), waits up to 120 s
  (`--operator-wait`) for a person to press L2+R2+A on the remote's app, takes
  it once more and gives it back (`0xAA`). If nobody presses, it gives control
  back and exits with an error. It sends no other command. `--give-back` sends
  only `0xAA`, until the remote has control.

Both need `SOLARIAN_D1_HOST`. Their captures hold the robot's serial
number: keep them out of any repository.

To rehearse with no robot over the real UDP path, `python -m
solarian_agibot_d1.emulator --log <file>` serves an emulated dog on
127.0.0.1:8081 (`--posture`, `--battery`, `--speed-factor`,
`--motion-timeout-s`); run the robot process with `d1_transport: udp` and
`SOLARIAN_D1_HOST=127.0.0.1`. On its stdin, `takeover` is the remote's
L2+R2+A, `level F` a faster speed level and `quit` ends it. It logs every
change as an `emulator:` line, and anything the client may never send as a
violation.

## Safety

- **While Solarian has control, the remote's sticks do not drive the dog.** To take
  it back, press **L2+R2+A** on the remote's app. That was confirmed only with the
  dog lying still, not while it walks. The remote's emergency stop has not been
  tried under Solarian's control. Keep a clear area around the dog.
- **A fixed allow-list of messages.** The client can build only three:
  `heartbeat`, `cmd` with an allow-listed code (sit down, stand up, the move
  and balance modes, lock, and the two control hand-overs), and `remote`
  with every button zero (`solarian_agibot_d1.protocol`). The
  emergency stop, LAB switching, tricks, jumps and speed levels are not on the generic list. The client
  sends to no port but the dog's 8081. The `rtsp` camera source is a second
  contact: it opens a TCP session to the dog's RTSP port (8554 by default),
  so a deployment turns it on only when that is allowed.
- **Solarian never takes the dog by itself.** The robot starts under its
  remote, reported as `AgibotEvent.OPERATOR_TOOK_OVER` (`by: remote`).
  `AgibotAction.RESUME_CONTROL`, from a key the project binds to it, asks
  the robot for control, which it gives only standing still, and the base
  commands once the robot confirms it, with `AgibotEvent.CONTROL_RESUMED`.
  Leave that key to a person, never to the agent.
- **Any takeover hands it back.** A person taking the dog with the remote's
  app, `AgibotAction.HAND_OVER`, a lost link, a low battery, too high a speed and
  a close each stop the joystick and then send `0xAA`, again every 0.25 s until
  the robot confirms the remote has control. A close gives up after 2.5 s and
  says so. `OPERATOR_TOOK_OVER` says why (`by`: `remote`, `hand_over`, `link`,
  `unknown`, `battery` or `overspeed`). After `gap`, a short loss of state, the
  bridge keeps control but the dog does not move until `RESUME_CONTROL`.
- **The speed check is a last resort.** It trips when the measured speed passes
  what the dog's reported level gives, by a margin, whatever was asked:

  | Level | Forward | Lateral | Turning |
  | --- | --- | --- | --- |
  | `low` | 1.55 m/s | 0.85 m/s | 1.7 rad/s |
  | `mid` | 2.85 m/s | 1.24 m/s | 3.0 rad/s |
  | `high`, or not reported | 4.15 m/s | 1.5 m/s | 4.3 rad/s |

  So a dog can go faster than asked without reaching it.
  `overspeed_hands_back: false` in `conf/modules/base.yaml` only brakes the dog
  while that lasts, and Solarian keeps control.
- **What is asked meanwhile is dropped.** A `SET_VELOCITY` or a posture
  asked without control is not replayed: send it again after
  `CONTROL_RESUMED`.
- **Loss of communication.** After 0.3 s without a refreshed velocity
  the transport attempts zero commands for a second. After 0.5 s without
  fresh state, feedback or valid body velocity the bridge disarms. Even
  a brief outage requires a new `RESUME_CONTROL` once the dog is still. If the
  outage persists for 3 s (`state_lost_s` in `conf/modules/base.yaml`, 1 to
  60), or the base receives `HOLD_SAFE`, the bridge attempts to return
  control. A joystick that cannot be sent counts as an outage. Until control is
  returned, only holding `L2+R2+A` on the remote takes the dog back. Only a
  new explicit `remote` report confirms the return. The read-only profile never commands.
- **A disconnected computer cannot guarantee a stop.** The dog's
  `dog_task` heartbeat timeout raises a warning. Whether its downstream
  motion controller brakes on stale input still needs hardware validation.
- **Postures only with control and the dog still.** Solarian may stand the
  dog up, lay it down and lock it standing, and nothing else changes its
  mode.
- **One client at a time.** Only one D1 client runs on a computer: the
  second cannot open UDP port 8080 and says why. Run one client at a time
  against a dog, from any computer: an SDK client that takes the dog from
  another computer is left to it with a warning, since the last writer wins
  and the two would fight.
- **Never SIGKILL the robot process while the dog walks.** Ctrl-C, SIGTERM and a
  closed terminal or SSH session all end in a close. On close the
  bridge sends a zero joystick and hands control back: the remote cannot
  take it back by itself. A process killed with SIGKILL leaves the dog under
  the SDK. The next robot process that finds it so, over `udp` and with an
  allowed firmware, hands it back (a zero joystick, then `0xAA` until the
  robot confirms); over `udp_read_only` it only says how. By hand: press
  L2+R2+A on the remote's app, or, with the dog lying still, run
  `python -m solarian_agibot_d1.control_probe --give-back --out <new file>`.
- **Keep the remote at hand** whenever the dog is powered.

## Development

From a clone of the repository:

```bash
pip install -e ".[dev]"
pytest tests
```

The tests talk to loopback only: `tests/conftest.py` fails any datagram to
another address. `tests/test_fake_robot.py` builds the modules from the
seeded configs and drives the fake D1 end to end; run it after any change
to the command path.

`solarian_agibot_d1/common/` is a deliberate copy of
solarian-agibot-a3's bridge, bus, actuator, operator and camera plumbing, so
that this plugin depends only on the released solarian-agibot; a fix to one
copy may apply to the others. `common/__init__.py` lists where this copy
differs from the A3's.


### Discrete operator commands

The base defaults to an empty `operator_actions` set. Only a dedicated
project profile can opt in. It must check live operator authority and vision,
restrict the allowed names on Robot, and attach a short
Robot-local deadline to each `D1Action.OPERATOR`. A discrete action consumes
one request. Never retry a missing reply automatically.

The [L1 command definitions](https://github.com/zsibot/genisom_L1_sdk/blob/main/include/zsibot_sdk/zsibot_define.h)
distinguish the balance and move modes, three speed levels, GREET, two-leg
stand, jumps, backflip and forward crawl. The robot takes a speed
level in any posture and while it walks, so the bridge asks only for live SDK
control. The other commands also need it still. Tricks need confirmed LAB readiness.
`TURBO_ON` and `TURBO_OFF` switch LAB with the codes of the vendor's own
example, from which they were taken: `CRAWL` lowers the standing dog in place,
`RISE` stands it up from there, and a second `BIPED` brings it down from two
legs. They follow the documentation and the emulator only: none has been sent
to a real dog. On two legs every other command is refused. The bridge reads both motion fields. Under
the SDK, `running` alone cannot confirm a trick or prove readiness. A
candidate idle baseline requires explicit `motion_type=unknown`, a
stationary transfer from `remote/rl/rest/unknown` through this bridge,
and 0.5 s of stable `sdk/rl/running/unknown`. Gaps of 0.2 s or more discard
the baseline. The SDK pair still needs verification on hardware. This path
is limited to opted-in levels, Stay and GREET. Set `turbo_verified` on the
base module only after a person has checked that signal on the robot with
Turbo on: until then the bridge refuses the other tricks. Any posture
or trick request consumes the baseline. No trick is confirmed by this signal.

With `operator_drive` set on the base module, the dog can also be driven
between these commands, crouched included. In Stay a twist leans the body instead of walking:
`vx` tilts it, nose down when positive, and `wz` turns it. 0.25 m/s and
0.4 rad/s go as far as the remote's stick: about 24° to each side, 14° up and
17° down. The speed limit follows the reported level.

With `crouch_first` set on the base module, lie down takes two steps. Standing,
it only crouches the dog, which is what `0x6A` does on the robot. Asked again,
crouched, still and with the body at 0.25 m or lower, the bridge sends `0x5A`,
the vendor's emergency stop, which leaves the legs limp: the body drops about
13 cm. It is never sent standing, nor as a stop. Tried once on a real D1 Ultra:
it lay down limp and stood up again with `0x7A`. A lock asked crouched stands the dog up first. Without `crouch_first`
the code never goes out.

Forward crawl requires Moderate and may move
immediately. GREET does not establish a separate paw action.

Results distinguish observed feedback, activity without identification,
simulation, refusal and timeout. There is no guarantee that a twist stop
interrupts a discrete action. Test each action and its exit on the target
firmware before normal use. The simulator checks dispatch, not body dynamics.
