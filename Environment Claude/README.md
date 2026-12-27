# AWRAS flight simulator

A 6-DOF simulator of the AWRAS flying wing (v1.2 / 1.3), with a live 3D viewer for flying by hand and a headless Gymnasium environment for control benchmarks. Both run the same physics.

## Start

Needs Python 3.10 or newer. From this folder:

```
pip install -r requirements.txt
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** in Chrome or Edge. Use `localhost`, not the machine's IP address: browsers can block controllers on plain-http addresses. Everything is served locally, so no internet is needed.

## Fly with the RadioMaster Zorro

1. Plug it in by USB and choose **USB Joystick (HID)** on its screen.
2. Move a stick all the way, so the browser notices it.
3. Open **Controller** and press **Auto-map sticks**, then follow the three prompts. To do it by hand, use the buttons under each axis.
4. For reset, flip a switch, see which axis bar moves, and press **Reset** under it.

The default mapping is AETR with pitch inverted. Mapping, deadzone and expo are remembered per controller. INAV angle is the gentler mode for a first flight.

| Key | Action | Key | Action |
|---|---|---|---|
| W / S | nose down / up | C | next camera |
| A / D | roll left / right | R | reset |
| ↑ / ↓ or Shift / Ctrl | throttle | P | pause |
| V | record | G | altitude rings |

Prefer ↓ to Ctrl for throttle: Ctrl+W closes the browser tab. On the keyboard, direct mode limits the stick to 42% so the aircraft stays manageable, which also means it cannot stall.

## Flight setup

**Flight setup** chooses where you start: in the air, on the two-rail bungee catapult, or from a hand throw. For a launch, push the throttle past half to go. If the throttle is already up, lower it first.

You can also land. Touch down on the belly wings level, under 17 m/s and sinking slower than 1.5 m/s, and it counts as a landing instead of a crash.

## Train or test an agent

```python
from awras_sim import AwrasEnv, DomainRandomization, Recorder, WindParams

env = AwrasEnv(control_mode="direct", wind=WindParams.level(1), randomization=DomainRandomization())
obs, info = env.reset(seed=0)
rec = Recorder("my-agent", pilot="PPO")
done = False
while not done:
    action = env.trim_action                 # your policy here: [roll, pitch, throttle]
    obs, reward, terminated, truncated, info = env.step(action)
    rec.add(env.sim, action)
    done = terminated or truncated
rec.save("replays")                          # now listed under Replays in the viewer
```

The physics runs on the CPU; a GPU only speeds up your policy network. The observation layout is documented at the top of `awras_sim/env.py`.

**Realistic sensors.** Observations are perfect unless you ask otherwise:

```python
from awras_sim import SensorParams
AwrasEnv(sensors=SensorParams())             # noise, bias, 40 ms delay, 10 Hz GPS, airspeed sensor
AwrasEnv(sensors=SensorParams.as_built())    # the real 1.3: no GPS, no airspeed sensor
```

**Ground launches.** `FreeFlightTask(start=Start(launch=LaunchParams.catapult()))`, or `LaunchParams.hand()`. `info` reports `crashed` and `landed`.

**New task:** subclass `Task` in `awras_sim/tasks.py`, set `goal_dim`, override `reset`, `goal_obs` and `step`, then pass it as `AwrasEnv(task=...)`. `test_gymnasium_api_and_task_plugin` is a working 10-line example. `physics.py` stays untouched.

## Check it

```
pytest -s                             # test suite, prints measured speeds
python scripts/verify_envelope.py     # flies the envelope and compares it with the spec
python scripts/vlm_derivatives.py     # redo the stability-derivative estimate
python scripts/compare_launch_video.py  # compare with the real launch video (pip install scipy)
python scripts/make_demo_replays.py   # regenerate the five demo flights
```

| | Target | Simulated |
|---|---|---|
| Stall speed | ~9.9 m/s | 10.05 m/s |
| Throttle at 15 m/s | 30–40% | 35% |
| Top level speed | ~33 m/s | 33.1 m/s |
| Full-stick roll rate, 16 m/s | – | ~360 °/s |

## Conventions

- **World:** ENU, X East, Y North, Z Up. **Body:** x forward, y left, z up. The identity quaternion `(w, x, y, z)` is wings level, facing East.
- **Rates in observations** follow the right-hand rule on those body axes: x + rolls right, y + is nose **down**, z + is nose **left**.
- **Actions** are pilot-style: roll + right, pitch + nose up, throttle 0..1. Neutral stick is trim at the spawn speed.
- **Elevons:** trailing edge down is positive.

## Compared with a real flight

`compare_launch_video.py` fits the simulator to half a second of the hand-throw video in the AWRAS-1.2 repo.

- The flight path matches to about 1 cm rms, and pitch to about 5°. Release speed, throttle, initial rotation and image scale were fitted, so this is a sanity check, not a validation.
- Release was at about 3.3 m/s, with about **6.5 N** of thrust. The spec's 25 N would give about 23 N at that speed.
- With 25 N, the simulator can fly away from that throw at full throttle. The real aircraft did not, even on the full-throttle attempt. **Measure static thrust before trusting anything here that depends on it.**

## What the model assumes

- **From the spec or measured:** mass, geometry, MH60 zero-lift angle, CL_max, CD_0, static margin, static thrust, lags.
- **From a vortex-lattice model of the CAD planform, then derated:** damping, elevon power, fin stability. Each value in `params.py` is tagged with its source.
- **From the AWRAS repos:** MG90S servo speed, mirrored 7-inch 3-blade props, which sensors are fitted, and the catapult layout (judged by eye from photos).
- **Estimated:** moments of inertia, post-stall behaviour, sideslip and elevon drag, prop torque, bungee pull, sensor noise, landing limits.
- **Stall:** each half-wing stalls on its own, and a small random left/right difference per flight decides which wing drops first.
- **CL_max is treated as trimmed.** A 3D lift slope of 3.55/rad needs about 16° to reach it, so 13° is where separation begins and where the stall warning starts, not the peak.
- **Elevon lift is deliberately low** (`CL_de`), because the trimmed CL_max already includes the trim loss. The lattice model suggests the real trim loss at 12% static margin could be larger. If the real aircraft runs out of up-elevon at low speed, look there first.
- **Prop torque** and gyroscopic effects are modelled, but they cancel because the props counter-rotate. They show up with `motor_health` below 1 or `prop_spin=(1, 1)`.
- **Not modelled:** airframe flex, loose hinges, propwash over the elevons, ground effect, battery sag, sliding along the ground. Trees, buildings and hills are only visual; the ground is flat at z = 0.

## Your CAD mesh

The viewer looks for `assets/awras.glb`, then `assets/awras.stl`. It scales the mesh to 0.85 m, finds the nose and centres it. GLB bodies with "elevon" or "prop" in their names are animated; an STL has no separate bodies, so it stays rigid.

## Layout

```
awras_sim/   params.py  physics.py  env.py  tasks.py  sensors.py  recorder.py
server/      app.py                  FastAPI + WebSocket, one aircraft per browser tab
web/         main.js  world.js  awras_mesh.js  gamepad.js  hud.js  replay.js  vendor/
scripts/     envelope check, derivative estimate, video comparison, demo flights
tests/  assets/  replays/
```

Bundled third-party files: three.js (MIT) and the B612 fonts (SIL OFL), with licences in `web/vendor/`.
