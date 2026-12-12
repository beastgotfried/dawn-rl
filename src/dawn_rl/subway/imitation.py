"""Option B: Demonstration recording (vision bot or live human) and Behavior Cloning into SB3."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .config import SubwayEnvConfig
from .env import ACTION_NAMES, SubwayAction, SubwaySurfersEnv
from .features import extract_lane_grid, runner_on_station, station_lane_candidates
from .vision import SubwayScreenState, preprocess_observation

# Horizontal flip permutation for Discrete(5): NOOP->NOOP, LEFT<->RIGHT, JUMP->JUMP, ROLL->ROLL
_HFLIP_ACTION_MAP = np.array([0, 2, 1, 3, 4], dtype=np.int64)


class ApproachTracker:
    """Estimate seconds until each lane's first blocked cell reaches the runner.

    The grid gives six depth cells. Recent depth history separates an approaching locomotive
    from a stationary obstacle with the same current depth. Values are conservative when
    fewer than three samples exist.
    """

    def __init__(self, *, window_steps: int = 4, base_rate: float = 8.0) -> None:
        self._window_steps = max(3, int(window_steps))
        self._base_rate = float(base_rate)  # depth cells per second at ordinary running speed
        self._samples: deque[tuple[float, tuple[int, int, int]]] = deque(maxlen=self._window_steps)

    def reset(self) -> None:
        self._samples.clear()

    def update(self, grid: np.ndarray, now: float) -> tuple[float, float, float]:
        depths = tuple(
            int(np.flatnonzero(grid[lane, :, 0] >= SubwayVisionBot._TRAIN_THRESHOLD)[0])
            if bool((grid[lane, :, 0] >= SubwayVisionBot._TRAIN_THRESHOLD).any())
            else int(grid.shape[1])
            for lane in range(3)
        )
        self._samples.append((float(now), depths))
        if len(self._samples) < 3:
            return tuple(float("inf") if depth >= grid.shape[1] else depth / self._base_rate for depth in depths)
        times = np.asarray([sample[0] - self._samples[0][0] for sample in self._samples])
        variance = float(np.sum((times - times.mean()) ** 2))
        estimates: list[float] = []
        for lane in range(3):
            values = np.asarray([sample[1][lane] for sample in self._samples], dtype=float)
            rate = self._base_rate
            if variance > 1e-6 and values[-1] < grid.shape[1]:
                slope = float(np.sum((times - times.mean()) * (values - values.mean())) / variance)
                rate = max(self._base_rate, -slope)
            estimates.append(float("inf") if values[-1] >= grid.shape[1] else float(values[-1] / rate))
        return tuple(estimates)


class SubwayVisionBot:
    """Fast heuristic Subway Surfers demonstrator operating directly on live 540x1200 frames."""

    _TRAIN_THRESHOLD = 0.42

    _RAMP_BASE_MAX_ROW = 610  # a ramp whose base is lower on the screen is too close to reach

    def __init__(
        self,
        *,
        action_cooldown_steps: int = 2,
        lateral_hold_steps: int | None = None,
        hold_on_roof: bool = False,
        seek_ramps: bool = False,
        use_approach: bool = False,
        use_station: bool = False,
        lookahead_depth: int = 2,
    ) -> None:
        self._cooldown_steps = max(1, action_cooldown_steps)
        # hold_on_roof: on a ramp or roof the grid reads the roof as a train; do nothing there.
        # seek_ramps: move to an adjacent lane that has a ramp ahead when the way to it is clear.
        self._hold_on_roof = bool(hold_on_roof)
        self._seek_ramps = bool(seek_ramps)
        self._use_approach = bool(use_approach)
        self._use_station = bool(use_station)
        self._lookahead_depth = int(lookahead_depth)
        self._station_actions: list[int] = []
        self._station_target_age = 0
        self._approach = ApproachTracker()
        # The camera pans for a few frames after a lane change and the grid is not
        # reliable until it settles, so a second lateral move must wait.
        self._lateral_hold_steps = max(1, lateral_hold_steps or 2 * self._cooldown_steps)
        # One jump or roll per bar: a second swipe mid-action is wasted or cancels the first.
        self._vertical_hold_steps = 3 * self._cooldown_steps
        self._steps_since_move = 99
        self._steps_since_lateral = 99
        self._tracked_lane = 1

    def reset(self) -> None:
        self._steps_since_move = 99
        self._steps_since_lateral = 99
        self._tracked_lane = 1
        self._approach.reset()
        self._station_actions = []
        self._station_target_age = 0

    @classmethod
    def _free_depth(cls, grid: np.ndarray, lane: int) -> int:
        """Index of the first depth cell that reads train in a lane; 6 when the lane is open."""
        blocked = np.flatnonzero(grid[lane, :, 0] >= cls._TRAIN_THRESHOLD)
        return int(blocked[0]) if blocked.size else int(grid.shape[1])

    @classmethod
    def _target_free(cls, grid: np.ndarray, lane: int, ramp: tuple[int, int] | None) -> int:
        """Free depth of a candidate lane; a reachable ramp is a valid elevated route."""
        free = cls._free_depth(grid, lane)
        if ramp is not None and ramp[1] <= cls._RAMP_BASE_MAX_ROW and not bool((grid[lane, :2, 1:3] >= 0.5).any()):
            return max(free, 4)
        return free

    def act(self, rgb: np.ndarray, *, is_jumping: bool = False, lane: int | None = None) -> int:
        """Choose an action. Pass `lane` to use the caller's lane tracker instead of the private one."""
        if lane is not None:
            self._tracked_lane = int(lane)
        summary = extract_lane_grid(rgb, fallback_lane=self._tracked_lane, is_jumping=is_jumping)
        if lane is None and summary.visual_confident:
            self._tracked_lane = summary.estimated_lane
        lane = self._tracked_lane
        grid = summary.grid  # (3, 6, 4): [train, low_bar, high_bar, coin]
        self._steps_since_move += 1
        self._steps_since_lateral += 1

        if self._hold_on_roof and summary.on_roof:
            if summary.roof_gap_depth is not None and self._steps_since_move >= self._vertical_hold_steps:
                self._steps_since_move = 0
                return int(SubwayAction.JUMP)
            return int(SubwayAction.NOOP)

        if self._use_station:
            if runner_on_station(rgb, lane, float(lane - 1)):
                return int(SubwayAction.NOOP)
            self._station_target_age += 1
            if self._station_actions and is_jumping and self._station_target_age <= 6:
                action = self._station_actions.pop(0)
                self._station_target_age = 0
                return action
            self._station_actions = []
            if self._steps_since_move >= self._vertical_hold_steps:
                for side, _, _, _, bottom in station_lane_candidates(rgb):
                    target_lane = 0 if side < 0 else 2
                    if not 480 <= bottom <= 720 or abs(target_lane - lane) > 2:
                        continue
                    if target_lane < lane:
                        self._station_actions = [int(SubwayAction.LEFT)] * (lane - target_lane)
                    elif target_lane > lane:
                        self._station_actions = [int(SubwayAction.RIGHT)] * (target_lane - lane)
                    else:
                        self._station_actions = []
                    self._station_target_age = 0
                    self._steps_since_move = 0
                    return int(SubwayAction.JUMP)

        # 1. Nearest barrier in the lane: channel 1 says jump, channel 2 says roll. Act about
        # 0.35 s ahead; earlier the jump ends before the barrier. A jump barrier is located by
        # its panel base, which is lower on the screen than a bar at the same distance.
        bar_depths = np.flatnonzero((grid[lane, :, 1] >= 0.5) | (grid[lane, :, 2] >= 0.5))
        if bar_depths.size:
            depth = int(bar_depths[0])
            must_jump = grid[lane, depth, 1] >= grid[lane, depth, 2]
            if depth <= (2 if must_jump else 3):
                if self._steps_since_move >= self._vertical_hold_steps:
                    self._steps_since_move = 0
                    return int(SubwayAction.JUMP if must_jump else SubwayAction.ROLL)
                return int(SubwayAction.NOOP)

        # A ramp ahead in an adjacent lane: go to it when that lane is clear up to the ramp.
        # A roof is a way out when the ground lanes close; a ramp in the own lane needs no move.
        if self._seek_ramps and summary.ramp_extents[lane] is None and self._steps_since_lateral >= self._lateral_hold_steps:
            for target, action in ((lane - 1, SubwayAction.LEFT), (lane + 1, SubwayAction.RIGHT)):
                if not 0 <= target <= 2 or summary.ramp_extents[target] is None:
                    continue
                if summary.ramp_extents[target][1] <= self._RAMP_BASE_MAX_ROW and self._free_depth(grid, target) >= 4:
                    self._tracked_lane = target
                    self._steps_since_move = 0
                    self._steps_since_lateral = 0
                    return int(action)

        # 2. Train within d=0..2 of the current lane -> move only to an adjacent lane that is
        # clear beside the runner and open for longer than the current lane. Otherwise stay:
        # a swipe into a train side costs a stumble and the next one ends the run.
        own_free = self._free_depth(grid, lane)
        eta = self._approach.update(grid, time.monotonic()) if self._use_approach else (float("inf"),) * 3
        own_eta = eta[lane]
        if (
            (own_free <= self._lookahead_depth or (self._use_approach and own_eta <= 0.45))
            and self._steps_since_move >= self._cooldown_steps
            and self._steps_since_lateral >= self._lateral_hold_steps
        ):
            candidates: list[tuple[float, float, int, int]] = []
            for target, action in ((lane - 1, SubwayAction.LEFT), (lane + 1, SubwayAction.RIGHT)):
                if not 0 <= target <= 2:
                    continue
                target_free = self._target_free(grid, target, summary.ramp_extents[target])
                target_eta = eta[target] if self._use_approach else float(target_free / 8.0)
                if summary.ramp_extents[target] is not None and summary.ramp_extents[target][1] <= self._RAMP_BASE_MAX_ROW:
                    target_eta = max(target_eta, 0.8)  # the ramp itself is the escape, not a collision
                better = target_free > own_free if not self._use_approach else target_eta > own_eta + 0.05
                if target_free >= 2 and better:
                    coins = float(grid[target, 1:4, 3].mean())
                    candidates.append((target_eta if self._use_approach else float(target_free), coins, target, int(action)))
            if candidates:
                _, _, target, action = max(candidates)
                self._tracked_lane = target
                self._steps_since_move = 0
                self._steps_since_lateral = 0
                return action

        return int(SubwayAction.NOOP)


_KEY_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Dawn-RL play</title><style>
body{margin:0;background:#0c101c;color:#d2def5;font:15px ui-monospace,Menlo,monospace}
.wrap{display:flex;gap:24px;justify-content:center;align-items:flex-start;padding:14px}
#game{height:92vh;aspect-ratio:9/16;border:2px solid #33415a;border-radius:10px;background:#000;touch-action:none;user-select:none;-webkit-user-drag:none}
.side{width:330px;padding-top:10px}
#state{font-size:26px;font-weight:700;margin:6px 0 10px}#last{font-size:54px;height:66px;color:#86efac}
#warn{display:none;background:#b45309;color:#fff;font-weight:700;padding:10px;border-radius:8px;margin:10px 0}
.k{display:inline-block;border:1px solid #33415a;border-radius:8px;padding:5px 11px;margin:3px;background:#182034}
button{font:inherit;font-size:17px;padding:10px 20px;border-radius:8px;border:0;background:#dc2626;color:#fff;margin-top:18px}
small{color:#8fa3c8;line-height:1.5}</style></head><body><div class="wrap">
<img id="game" src="/stream.mjpg" draggable="false">
<div class="side"><div id="state">connecting</div><div id="last">&nbsp;</div><div id="warn">NO KEY RECEIVED IN THIS RUN. Click this page once, then use W A S D.</div>
<div><span class="k">A</span> left <span class="k">D</span> right</div><div><span class="k">W</span> jump <span class="k">S</span> roll</div>
<div><small>Arrow keys work too. You can also swipe on the picture with the mouse.</small></div>
<div id="info" style="margin-top:14px"></div><button id="stop">Stop and save</button>
<div><small>A new run starts by itself after each crash.<br>Do not play in the Device panel: touches there are not recorded.<br>One push is one swipe. Do not hold a key down.</small></div></div></div>
<script>
const codes={KeyA:1,ArrowLeft:1,KeyD:2,ArrowRight:2,KeyW:3,ArrowUp:3,KeyS:4,ArrowDown:4},names=['','LEFT','RIGHT','JUMP','ROLL'];
let done=false;
function send(a){if(done)return;fetch('/key?a='+a,{method:'POST',keepalive:true});document.getElementById('last').textContent=names[a]}
addEventListener('keydown',e=>{const a=codes[e.code];if(!a)return;e.preventDefault();if(!e.repeat)send(a)});
const g=document.getElementById('game');let p0=null;
g.addEventListener('pointerdown',e=>{p0=[e.clientX,e.clientY];g.setPointerCapture(e.pointerId);e.preventDefault()});
g.addEventListener('pointerup',e=>{if(!p0)return;const dx=e.clientX-p0[0],dy=e.clientY-p0[1];p0=null;
 if(Math.max(Math.abs(dx),Math.abs(dy))<25)return;send(Math.abs(dx)>Math.abs(dy)?(dx<0?1:2):(dy<0?3:4))});
document.getElementById('stop').onclick=()=>fetch('/stop',{method:'POST'});
const st=document.getElementById('state'),warn=document.getElementById('warn');
const timer=setInterval(async()=>{try{const s=await (await fetch('/status')).json();
 st.textContent=s.state;st.style.color=s.state.startsWith('PLAY')?'#86efac':'#fb923c';
 warn.style.display=(s.state.startsWith('PLAY')&&s.run_seconds>6&&s.keys_this_run===0)?'block':'none';
 document.getElementById('info').textContent=`runs saved ${s.episodes} | ${s.minutes.toFixed(1)} min | this run ${s.run_seconds.toFixed(0)} s, ${s.keys_this_run} keys`;
 if(s.final){done=true;clearInterval(timer);warn.style.display='none'}}
 catch(e){if(!done)st.textContent='recorder is not running'}},300);
</script></body></html>"""


class KeyboardActionServer:
    """Local play page: live game picture, W A S D (or arrows, or a mouse swipe) as agent actions.

    Each key is sent to the game at once through `on_action` (the same swipe that the agent
    uses) and queued so that the recorder can store the exact label. Touches made in a
    screen-mirror panel are injected events; the kernel input device does not see them, so
    `HumanSwipeListener` cannot record that way of play.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8778,
        *,
        on_action: Any = None,
        frame_source: Any = None,
    ) -> None:
        self.host, self.port = host, int(port)
        self._on_action = on_action
        self._frame_source = frame_source
        self._queue: deque[tuple[float, int]] = deque(maxlen=16)
        self._lock = threading.Lock()
        self._status: dict[str, Any] = {
            "state": "starting", "episodes": 0, "minutes": 0.0, "run_seconds": 0.0, "keys_this_run": 0, "final": False,
        }
        self.accepting = False  # keys count only while a run is live
        self.armed = threading.Event()  # set by the first key: the player is at the page
        self.stop_requested = threading.Event()
        self._server: Any = None

    def push(self, action: int) -> None:
        if not (1 <= int(action) <= 4):
            return
        self.armed.set()
        if not self.accepting:
            return
        if self._on_action is not None:
            self._on_action(int(action))
        with self._lock:
            self._queue.append((time.monotonic(), int(action)))
            self._status["keys_this_run"] += 1

    def pop_recent_action(self, max_age_seconds: float = 0.3) -> int:
        now = time.monotonic()
        with self._lock:
            while self._queue and (now - self._queue[0][0]) > max_age_seconds:
                self._queue.popleft()
            if self._queue:
                return self._queue.popleft()[1]
        return int(SubwayAction.NOOP)

    def begin_run(self) -> None:
        with self._lock:
            self._queue.clear()
            self._status.update(state="PLAY", run_seconds=0.0, keys_this_run=0)
        self.accepting = True

    def end_run(self) -> None:
        self.accepting = False

    def set_status(self, **fields: Any) -> None:
        with self._lock:
            self._status.update(fields)

    def start(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        import cv2

        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _stream(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    while outer._server is not None:
                        rgb = outer._frame_source()
                        ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70])
                        if ok:
                            data = jpeg.tobytes()
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(data))
                            self.wfile.write(data + b"\r\n")
                        time.sleep(1.0 / 40.0)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            def do_GET(self) -> None:
                route = self.path.split("?", 1)[0]
                if route == "/status":
                    with outer._lock:
                        body = json.dumps(outer._status).encode("utf-8")
                    self._send(200, body, "application/json")
                elif route == "/stream.mjpg" and outer._frame_source is not None:
                    self._stream()
                else:
                    self._send(200, _KEY_PAGE.encode("utf-8"), "text/html; charset=utf-8")

            def do_POST(self) -> None:
                route, _, query = self.path.partition("?")
                if route == "/key" and query.startswith("a=") and query[2:].isdigit():
                    outer.push(int(query[2:]))
                elif route == "/stop":
                    outer.stop_requested.set()
                self._send(204, b"", "text/plain")

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.shutdown()
            server.server_close()


class HumanSwipeListener:
    """Reads real touch swipes from `adb shell getevent -l` while the user plays live."""

    _RE_ABS = re.compile(r"(ABS_MT_POSITION_X|ABS_MT_POSITION_Y|ABS_MT_TRACKING_ID)\s+([0-9a-fA-F]+)")

    def __init__(self, serial: str = "emulator-5554", min_delta_raw: int = 1200) -> None:
        self.serial = serial
        self.min_delta_raw = min_delta_raw
        self._queue: deque[tuple[float, int]] = deque(maxlen=64)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._proc = subprocess.Popen(
            ["adb", "-s", self.serial, "shell", "getevent", "-l"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        active = False
        x0 = y0 = x1 = y1 = None
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            m = self._RE_ABS.search(line)
            if not m:
                continue
            code, val_hex = m.group(1), m.group(2)
            val = int(val_hex, 16)
            if code == "ABS_MT_TRACKING_ID":
                if val == 0xFFFFFFFF:
                    if active and x0 is not None and y0 is not None and x1 is not None and y1 is not None:
                        dx = x1 - x0
                        dy = y1 - y0
                        if max(abs(dx), abs(dy)) >= self.min_delta_raw:
                            if abs(dx) >= abs(dy):
                                act = int(SubwayAction.RIGHT if dx > 0 else SubwayAction.LEFT)
                            else:
                                act = int(SubwayAction.ROLL if dy > 0 else SubwayAction.JUMP)
                            with self._lock:
                                self._queue.append((time.monotonic(), act))
                    active = False
                    x0 = y0 = x1 = y1 = None
                else:
                    active = True
                    x0 = y0 = x1 = y1 = None
            elif code == "ABS_MT_POSITION_X" and active:
                if x0 is None:
                    x0 = val
                x1 = val
            elif code == "ABS_MT_POSITION_Y" and active:
                if y0 is None:
                    y0 = val
                y1 = val

    def pop_recent_action(self, max_age_seconds: float = 0.25) -> int:
        now = time.monotonic()
        with self._lock:
            while self._queue and (now - self._queue[0][0]) > max_age_seconds:
                self._queue.popleft()
            if self._queue:
                return self._queue.popleft()[1]
        return int(SubwayAction.NOOP)

    def stop(self) -> None:
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


@dataclass(frozen=True)
class BCResult:
    saved_model: str
    algo: str
    obs_mode: str
    num_samples: int
    num_augmented_samples: int
    epochs: int
    train_loss: float
    val_loss: float
    val_accuracy: float
    val_non_noop_accuracy: float
    class_counts: dict[str, int]
    wall_seconds: float


def record_demonstrations(
    config: SubwayEnvConfig,
    *,
    output_path: str | Path,
    source: str = "bot",
    episodes: int = 10,
    min_survival_seconds: float = 0.0,
    max_steps_per_episode: int = 600,
    serial: str = "emulator-5554",
    env: SubwaySurfersEnv | None = None,
) -> dict[str, Any]:
    """Record live Subway Surfers trajectories (RGB pixel stacks + actions) to an .npz dataset."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    owns_env = env is None
    if env is None:
        env = SubwaySurfersEnv(config=config)

    all_obs: list[np.ndarray] = []
    all_actions: list[int] = []
    all_ep_ids: list[int] = []
    kept_episodes: list[dict[str, Any]] = []
    dropped_episodes = 0

    bot = SubwayVisionBot() if source == "bot" else None
    listener = HumanSwipeListener(serial=serial) if source == "human" else None
    if listener is not None:
        listener.start()

    try:
        ep_idx = 0
        attempts = 0
        max_attempts = max(episodes * 3, episodes + 5)
        while ep_idx < episodes and attempts < max_attempts:
            attempts += 1
            if source == "bot":
                assert bot is not None
                bot.reset()
                obs, info = env.reset(seed=attempts)
                ep_obs: list[np.ndarray] = []
                ep_acts: list[int] = []
                done = False
                steps = 0
                while not done and steps < max_steps_per_episode:
                    assert env._last_rgb is not None
                    act = bot.act(env._last_rgb)
                    ep_obs.append(obs.copy())
                    ep_acts.append(act)
                    obs, _, terminated, truncated, info = env.step(act)
                    steps += 1
                    done = terminated or truncated
                surv = float(info.get("survival_seconds", 0.0))
            else:
                # Human mode: observe live gameplay frames directly without sending synthetic swipes,
                # aligning each real swipe with the frame stack immediately preceding it.
                assert listener is not None
                backend = env._get_backend()
                obs, info = env.reset(seed=attempts)
                ep_obs = []
                ep_acts = []
                start_t = time.monotonic()
                steps = 0
                frame_stack = deque(
                    [preprocess_observation(env._last_rgb, config.observation)] * config.observation.frame_stack,
                    maxlen=config.observation.frame_stack,
                )
                while steps < max_steps_per_episode:
                    prev_stack = np.concatenate(list(frame_stack), axis=0).astype(np.uint8)
                    time.sleep(config.control.step_interval_seconds)
                    rgb, _ = backend.capture_frame()
                    reading = env._detector.classify(rgb)
                    act = listener.pop_recent_action(max_age_seconds=max(0.25, config.control.step_interval_seconds * 1.8))
                    if reading.state != SubwayScreenState.GAMEPLAY:
                        break
                    ep_obs.append(prev_stack)
                    ep_acts.append(act)
                    frame_stack.append(preprocess_observation(rgb, config.observation))
                    steps += 1
                surv = time.monotonic() - start_t

            # Trim the final 2 fatal steps before crash so BC does not clone the fatal mistake!
            if len(ep_obs) > 4:
                ep_obs = ep_obs[:-2]
                ep_acts = ep_acts[:-2]

            if surv < min_survival_seconds or not ep_obs:
                dropped_episodes += 1
                print(
                    f"[record attempt {attempts}] DROPPED surv={surv:.2f}s (< {min_survival_seconds:.2f}s)",
                    flush=True,
                )
                continue

            ep_idx += 1
            all_obs.extend(ep_obs)
            all_actions.extend(ep_acts)
            all_ep_ids.extend([ep_idx] * len(ep_acts))
            counts = {ACTION_NAMES[a]: int(sum(1 for x in ep_acts if x == a)) for a in range(5)}
            kept_episodes.append({
                "episode": ep_idx,
                "steps": len(ep_acts),
                "survival_seconds": round(surv, 2),
                "action_counts": counts,
            })
            print(
                f"[record ep {ep_idx:2d}/{episodes}] steps={len(ep_acts):3d} surv={surv:5.2f}s actions={counts}",
                flush=True,
            )
    finally:
        if listener is not None:
            listener.stop()
        if owns_env:
            env.close()

    if not all_obs:
        raise RuntimeError("No demonstration transitions were recorded.")

    obs_arr = np.stack(all_obs, axis=0)
    act_arr = np.asarray(all_actions, dtype=np.int64)
    ep_arr = np.asarray(all_ep_ids, dtype=np.int32)
    np.savez_compressed(
        out_file,
        obs=obs_arr,
        actions=act_arr,
        episode_ids=ep_arr,
        obs_mode=np.array(config.observation.obs_mode),
    )

    total_counts = {ACTION_NAMES[a]: int((act_arr == a).sum()) for a in range(5)}
    summary = {
        "dataset_path": str(out_file),
        "source": source,
        "obs_mode": config.observation.obs_mode,
        "obs_shape": list(obs_arr.shape),
        "kept_episodes": len(kept_episodes),
        "dropped_episodes": dropped_episodes,
        "total_transitions": int(len(act_arr)),
        "action_counts": total_counts,
        "episodes": kept_episodes,
    }
    out_file.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _augment_horizontal_flip(obs: np.ndarray, actions: np.ndarray, obs_mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Mirror pixel observations left-to-right and swap LEFT <-> RIGHT actions to double dataset size."""
    if obs_mode != "pixels" or obs.ndim != 4:
        return obs, actions
    flipped_obs = np.ascontiguousarray(obs[:, :, :, ::-1])
    flipped_actions = _HFLIP_ACTION_MAP[actions]
    return np.concatenate([obs, flipped_obs], axis=0), np.concatenate([actions, flipped_actions], axis=0)


def train_behavior_cloning(
    dataset_paths: list[str | Path],
    config: SubwayEnvConfig,
    *,
    output_model_path: str | Path,
    algo: str = "ppo",
    epochs: int = 25,
    batch_size: int = 64,
    learning_rate: float = 3e-4,
    horizontal_flip_aug: bool = True,
    device: str = "cpu",
    seed: int = 0,
) -> BCResult:
    """Pretrain a Stable-Baselines3 PPO or DQN policy directly from recorded demonstrations."""
    from stable_baselines3 import DQN, PPO
    from .backend import FakeSubwayBackend

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    obs_parts: list[np.ndarray] = []
    act_parts: list[np.ndarray] = []
    for p in dataset_paths:
        data = np.load(p, allow_pickle=False)
        obs_parts.append(data["obs"])
        act_parts.append(data["actions"].astype(np.int64))
    obs_raw = np.concatenate(obs_parts, axis=0)
    act_raw = np.concatenate(act_parts, axis=0)
    num_raw = int(len(act_raw))
    class_counts = {ACTION_NAMES[a]: int((act_raw == a).sum()) for a in range(5)}

    obs_mode = config.observation.obs_mode
    if horizontal_flip_aug and obs_mode == "pixels":
        obs_all, act_all = _augment_horizontal_flip(obs_raw, act_raw, obs_mode)
    else:
        obs_all, act_all = obs_raw, act_raw
    num_aug = int(len(act_all))

    # Train/val split (85% / 15%)
    perm = rng.permutation(num_aug)
    val_n = max(1, int(round(0.15 * num_aug))) if num_aug >= 10 else 0
    val_idx = perm[:val_n]
    tr_idx = perm[val_n:] if val_n > 0 else perm

    # Inverse-sqrt class weights so LEFT/RIGHT/JUMP/ROLL are not drowned out by NOOP
    n_actions = 5
    counts_vec = np.bincount(act_all[tr_idx], minlength=n_actions).astype(np.float32)
    weights = np.where(counts_vec > 0, 1.0 / np.sqrt(np.maximum(counts_vec, 1.0)), 0.0)
    if weights.sum() > 0:
        weights = weights * (n_actions / weights.sum())
    class_weights_t = torch.tensor(weights, dtype=torch.float32, device=device)

    # Instantiate matching SB3 model on a lightweight dummy env (zero live I/O)
    dummy_env = SubwaySurfersEnv(
        config=config,
        backend=FakeSubwayBackend(crash_after_steps=8),
        sleep_fn=lambda _s: None,
    )
    policy_name = "MlpPolicy" if obs_mode == "features" else "CnnPolicy"
    policy_kwargs = {"net_arch": [256, 256]} if policy_name == "MlpPolicy" else None
    algo_l = algo.lower()
    if algo_l == "ppo":
        model = PPO(policy_name, dummy_env, policy_kwargs=policy_kwargs, device=device, verbose=0)
        net_params = list(model.policy.parameters())
    else:
        model = DQN(policy_name, dummy_env, policy_kwargs=policy_kwargs, device=device, verbose=0)
        net_params = list(model.q_net.parameters())

    optimizer = torch.optim.Adam(net_params, lr=learning_rate, weight_decay=1e-4)

    def _forward_logits(obs_batch_np: np.ndarray) -> torch.Tensor:
        if obs_mode == "pixels":
            x = torch.as_tensor(obs_batch_np, dtype=torch.float32, device=device) / 255.0
        else:
            x = torch.as_tensor(obs_batch_np, dtype=torch.float32, device=device)
        if algo_l == "ppo":
            dist = model.policy.get_distribution(x)
            return dist.distribution.logits
        return model.q_net(x)

    train_loss = 0.0
    for _epoch in range(epochs):
        ep_perm = rng.permutation(tr_idx)
        batch_losses: list[float] = []
        for start in range(0, len(ep_perm), batch_size):
            idx = ep_perm[start : start + batch_size]
            logits = _forward_logits(obs_all[idx])
            targets = torch.as_tensor(act_all[idx], dtype=torch.long, device=device)
            loss = F.cross_entropy(logits, targets, weight=class_weights_t)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net_params, 1.0)
            optimizer.step()
            batch_losses.append(float(loss.item()))
        train_loss = float(np.mean(batch_losses)) if batch_losses else 0.0

    # Sync DQN target network with freshly trained online q_net!
    if algo_l == "dqn":
        model.q_net_target.load_state_dict(model.q_net.state_dict())

    # Evaluate on held-out validation split
    eval_idx = val_idx if len(val_idx) > 0 else tr_idx
    with torch.no_grad():
        val_logits = _forward_logits(obs_all[eval_idx])
        val_targets = torch.as_tensor(act_all[eval_idx], dtype=torch.long, device=device)
        val_loss = float(F.cross_entropy(val_logits, val_targets, weight=class_weights_t).item())
        preds = val_logits.argmax(dim=-1).cpu().numpy()
        y_true = act_all[eval_idx]
        val_acc = float((preds == y_true).mean())
        non_noop = y_true != 0
        val_non_noop_acc = float((preds[non_noop] == y_true[non_noop]).mean()) if non_noop.any() else val_acc

    out_path = Path(output_model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_stem = str(out_path.with_suffix("")) if out_path.suffix == ".zip" else str(out_path)
    model.save(save_stem)
    dummy_env.close()

    return BCResult(
        saved_model=save_stem + ".zip",
        algo=algo_l,
        obs_mode=obs_mode,
        num_samples=num_raw,
        num_augmented_samples=num_aug,
        epochs=epochs,
        train_loss=round(train_loss, 4),
        val_loss=round(val_loss, 4),
        val_accuracy=round(val_acc, 4),
        val_non_noop_accuracy=round(val_non_noop_acc, 4),
        class_counts=class_counts,
        wall_seconds=round(time.perf_counter() - t0, 2),
    )
