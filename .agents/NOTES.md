# Project notes for coding agents

AGENTS.md sends agents here. Solarian regenerates AGENTS.md and the skills, but
never touches this file, so write project-specific guidance here: which robot
this is, the hardware on the bench, conventions, things that went wrong before.

## The robot

The Agibot D1 Ultra quadruped, reached over `dog_task`'s L1 protocol: JSON
over UDP to port 8081 on the dog's Wi-Fi access point, state back to port
8080 on the same socket. The facts come from the robot's own `dog_task`,
read from a real one. Every fact not yet seen on the robot is marked
ASSUMPTION in a comment. The package is called `d1`, but it supports only
the Ultra: the README, the PyPI description and `agent/AGENTS.md` say so.

## Safety invariants (the tests enforce them; keep them)

- `protocol.py` is the allow-list: only `heartbeat`, `cmd` with a code in
  `ALLOWED_CMDS` or an exact typed `OperatorCommand`, and `remote` with pitch 0 and every button 0. Never add
  `recovery`, `process_control`, calibrations, `speed_set_*`,
  `wifi_hotspot_rename`, `target_id`, `uwb_*`, `debug_speed`, `dev_rename`
  or `save_motor_log`, nor the emergency stop, tricks, LAB or speed levels,
  without the maintainers' decision.
- Nothing is sent to any port but 8081: never 9081, 9090-9095 or 43999.
- `udp_read_only` sends heartbeats only.
- Solarian never takes control by itself: only `resume()`, with the dog
  still. Any takeover, lost link, low battery, overspeed, refused take and
  close sends a zero joystick and then `0xAA`, again every 0.25 s until a
  `feedback` that arrived after an `0xAA` explicitly says `remote` (a close
  gives up after `CLOSE_CONFIRM_S`). SIGHUP closes like SIGTERM.
- A state gap (over 0.5 s) stops commanding and streams zeros and disarms, but
  keeps control, until a person resumes control. Past 3 s the link is lost.
  HOLD_SAFE also disarms and requests hand-back.
- Postures: Solarian may stand the dog up, lay it down and lock it standing
  (`D1Action.STAND_UP`, `LIE_DOWN`, `LOCK`), only with control and the dog
  still (and standing, to lock): a maintainers' decision, unlike the A3,
  where only a person changes the robot's mode. The base does not walk a
  locked dog until a stand up or lie down is sent.
  Generic integer commands still exclude tricks, jumps and levels. The
  experimental OperatorCommand path requires separate project opt-in, a
  named request and a deadline from Robot. LAB toggles are among them since
  2026-12-24, by the maintainers' decision; the emergency stop remains excluded. No operator action is validated on hardware yet.
- The transport's watchdog sends zeros for 1 s after a joystick is not
  refreshed for 0.3 s. Nothing safety-relevant is sent once: UDP loses datagrams.
- Tests talk only to loopback; `tests/conftest.py` fails any other
  destination.

## Hand signs

The recognizer, the hold and release rules, the signs module and the controller
mixin are solarian-hand-signs': fix them there. Here, `skills/hand_sign.py` and
its yaml keep what is the dog's, and `tests/test_hand_sign.py` enforces it:

- `stop_sign` is always `Open_Palm`, which cannot be mapped.
- A sign starts only the tools `posture` (stand up, lie down, lock) and `walk`,
  at most 0.3 m in all and 45 deg. The caps are checked before the tool's name,
  so renaming a tool does not skip them.
- Bindings: `{"camera": "head_camera", "signs": "signs"}`, never a `base` key,
  or driving would end the skill and the palm's stop with it.
- `solarian install` of solarian-hand-signs seeds `signs.yaml`, not this
  plugin's. A project's override entry needs both `skill` and `params`: it
  replaces the default one whole.

Action 167 and event 165 carried the hand signs up to 0.1.0. They are retired:
never reuse them.

## Shared plumbing

`solarian_agibot_d1/common/` is a deliberate copy of solarian-agibot-a3's
plumbing (bridge base, bus, actuator, operator, camera), kept because this
plugin depends on the released solarian-agibot, which does not have it. A fix
in one copy may apply to the others. `common/__init__.py` lists where this
copy differs from the A3's; keep that list current.

`tests/test_fake_robot.py` builds the base and solarian-hand-signs' signs
module from the seeded configs through solarian's config loading and drives the
fake D1 through the real bus and bridge: run it after any change to the command
path.

## Repository hygiene

Keep robot identifiers out of every file and commit: no serial numbers (nor
their format), no robot or LAN IPs, no MAC addresses, no passwords or tokens,
no Wi-Fi names or keys, no personal emails. `tests/test_hygiene.py` checks
the files and, in a git checkout, every line a commit added and every commit
message (not the author and committer; `Signed-off-by` and `Co-authored-by`
trailers and GitHub's noreply addresses may carry addresses there). Set
locally, never committed: `SOLARIAN_HYGIENE_SECRETS` (comma-separated strings
to look for: the serial and each of its parts, the dog's Wi-Fi and device
names, its MAC addresses, passwords) and `SOLARIAN_HYGIENE_KNOWN`
(comma-separated sha256 of history lines that match on purpose). Run it with
both set before every push.
