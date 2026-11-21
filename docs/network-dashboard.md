# Network dashboard

The local webpage displays the HUD-aware model's actual computation graph,
activations, parameters, optional parameter gradients, action probabilities,
and recorded PPO metrics. It is a read-only viewer: opening it does not start
training, drive the emulator, or call Parsewave.

## Start with the saved untrained policy

From the project root, publish one genuine archived-image snapshot:

```bash
.venv/bin/python -m dawn_rl.dashboard_sample \
  --frame artifacts/hcr1/gas-1000.png \
  --checkpoint artifacts/hud-realtime-verified/untrained-hud-policy.pt \
  --config configs/hcr-realtime.json \
  --weights-status untrained \
  --run-dir artifacts/network-dashboard

.venv/bin/python -m dawn_rl.dashboard \
  --run-dir artifacts/network-dashboard --port 8765
```

Open `http://127.0.0.1:8765`. The server binds the local machine and serves only
the dashboard's packaged assets and the selected telemetry directory. The
`dawn-rl-dashboard` command is also available after reinstalling the package.
PyTorch is needed by the snapshot producer; the viewer server does not import
it. Install project dependencies with `pip install -e '.[test,rl]'` as usual.

The sample uses the production observation builder and model. Its four image
slots contain one saved frame plus reset padding, so it is not evidence of
motion or a live 30 FPS stream. The model remains untrained. The viewer must
show unavailable gradients and training history as unavailable, not invent data.

## What “all neurons” means here

The model has **1,626,356 trainable parameters** at the default configuration.
That number counts weights and biases, not neurons. CNN activations also have
channel and spatial dimensions; a channel contains many individual activation
values. The graph therefore supports several levels of inspection:

- The architecture overview groups the scene CNN, fuel/RPM branches, shared
  decision layers, and outputs.
- The full operation graph includes every executed leaf layer, normalization,
  concatenation, and residual addition. Skip connections remain explicit.
- Layer inspection exposes each activation scalar through a spatial/channel
  view or bounded tensor pages, with its actual numeric value and index.
- Selecting a neuron exposes its real incoming connections, source activation
  values, contributions and bias. Convolution/Linear connections use learned
  weights; normalization, ReLU, pooling, residual addition, concatenation and
  reshape operations use explicitly labelled operator coefficients. Input nodes
  are graph leaves. Convolution padding is explicit. Large dense fan-ins are
  paginated, with all connections reachable.
- Weight, bias, and available gradient tensors are inspectable in pages and
  downloadable in full as NPZ arrays. Pagination changes rendering cost, not
  the data retained in the snapshot.

Rendering every connection in one unfiltered picture would obscure the network
and stall the browser. The operation graph and selected tensor views preserve
access to the complete data while keeping inspection usable. Node colors and
heatmaps represent measured tensors, not a causal explanation of the model's
decision. A bright activation does not by itself establish feature importance.

## Attach to a future training run

```python
from dawn_rl.network_telemetry import NetworkRecorder
from dawn_rl.ppo import PPOTrainer

recorder = NetworkRecorder(model, "artifacts/my-training-run")
trainer = PPOTrainer(model, device="cpu", observer=recorder.on_ppo_update)

# Once a verified live collector supplies an on-policy rollout and the game
# is stopped with controls released:
stats = trainer.update(rollout)
```

For a resumed learner, attach the runtime observer after loading its checkpoint:

```python
trainer = PPOTrainer.load_checkpoint("learner.pt", device="cpu")
recorder = NetworkRecorder(trainer.model, "artifacts/my-training-run")
trainer.observer = recorder.on_ppo_update
```

The observer is optional and is not serialized in a checkpoint. It runs after
an update commits and model/counters are consistent. If telemetry fails, the
completed update is retained and its result contains an `observer_error`.
Do not retry the same rollout merely because diagnostic output failed.

Snapshots use the first observation of the supplied batch. Activations and
weights describe the post-update model; parameter gradients, when included,
are the last minibatch's clipped gradients from before its optimizer step.
They are labelled accordingly and are not per-neuron activation gradients for
the displayed representative image. The viewer must not suggest they came
from that exact image's backward pass.

Full snapshots are throttled, retain a bounded number of archives, and retain
a bounded metrics history. Capture is synchronous at an optimizer boundary
and can add update-time I/O overhead. It is deliberately outside the 20 Hz
acting path. The browser polls at at most 2 Hz and fetches selected tensor data
only when needed. Its refresh rate is not the emulator's capture/control rate.

The current real-device stream, persistent input, live reward extraction and
reset pipeline still need completion and validation. This dashboard does not
remove those prerequisites or grant permission to start gameplay training.

## Verified on the saved HCR1 model

The untrained archived-frame snapshot exposes 68 operations, 73 data-flow edges,
118 tensors, 1,626,356 parameters, and 1,468,229 captured activation values.
The capture exported about 9.4 MB of compressed arrays; a single local CPU
capture took roughly 250–266 ms. This is a diagnostic sample, not a sustained
performance benchmark, and confirms that full capture belongs outside acting.

On 2026-11-21, all 603 project tests and the wheel build passed. Synthetic
learner integration verifies that committed PPO updates publish exact weights
and gradients without turning telemetry errors into failed learning updates.
Connection reconstruction tests match actual scalar outputs throughout all
stock operations, including pooling, residual paths and normalization.

Browser checks covered the final spatial activation in a convolution, the last
of 1,474,560 weights in the scene projection, absent gradients, incoming neuron
connections and source navigation through learned and fixed operators,
every-operation mode, refreshed snapshots,
disconnect/reconnect status, and a 390-pixel layout without page overflow. The
visible sample remains offline and untrained; no gameplay training was run.

## Telemetry contract

See [dashboard-contract.md](dashboard-contract.md) for the exact JSON, tensor
pagination, snapshot-consistency, and read-only HTTP interfaces. A run directory
contains actual model tensors and should be shared intentionally; the server
does not publish it to the internet.
