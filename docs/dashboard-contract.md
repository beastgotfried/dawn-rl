# Network dashboard implementation contract

Local read-only dashboard. No device actions, optimizer updates, or training start
endpoints. Actual model tensors only; unavailable gradients/metrics stay absent.

Telemetry is opt-in and captured at optimizer boundaries, not on every 20 Hz
driving tick. The producer owns a run directory and atomically writes arrays to
`snapshot-<id>.npz`, then publishes `latest.json`. Snapshot IDs are hex strings.
Keep a bounded number of completed snapshots. The server reads only this run
directory and package-owned static assets; binds loopback by default.

`latest.json` schema version 1:

```text
schema_version: 1
snapshot_id: hex string
arrays_file: snapshot-<id>.npz (basename only)
created_at_utc: ISO timestamp
mode: offline | training | evaluation
model: {type, parameter_count, activation_value_count}
sample: {description, history_valid_frames, source, weights_status}
graph: {
  nodes: [{id, label, op, branch, group, shape, parameter_count,
           activation_count, tensors: {activation?, weight?, bias?,
                                      weight_gradient?, bias_gradient?}}],
  edges: [{source, target, kind: data | residual}]
}
tensors: {key: {shape, dtype, count, min, max, mean, std,
                zero_fraction, nonfinite_count, kind, node_id,
                histogram: {counts, edges}}}
images: {screen: data:image/png;base64,..., fuel: ..., rpm: ...}
policy: {action_names, logits, probabilities, value}
metrics: object (real numeric measurements only, optional nulls)
history: [{created_at_utc, ...numeric metrics}] (bounded 256 entries)
notes: string[] (provenance and limitations)
```

Graph includes every executed leaf module, input, normalization, concatenation,
and residual addition. Nodes correspond to operations/tensors, not one dot per
trainable parameter. Every activation scalar and parameter is inspectable via
the tensor API. Gradients, when present after PPO update, are explicitly labelled
as the last minibatch gradients (pre-update, clipped); activations/weights are
captured post-update from one representative observation. No claim of matching
per-activation gradients is made.

Producer interface:

```python
NetworkRecorder(model, run_dir, *, max_snapshots=3, history_limit=256)
recorder.capture(observations, *, mode="offline", sample=None, metrics=None,
                 include_gradients=False) -> dict  # published manifest
recorder.on_ppo_update(trainer, batch, metrics) -> None
```

`observations` is the actual HUD input mapping; capture first batch item only.
The recorder performs an inference-only forward pass and must restore model
mode, remove all hooks, and leave model weights/RNG/grads unchanged. Snapshot
capture is synchronous and intended at stopped-game optimizer boundaries. The
PPO observer is opt-in, throttled and non-fatal; errors are surfaced in update
results without rolling back a completed training update.

HTTP interface:

- `GET /api/state`: latest manifest; if none, HTTP 200
  `{schema_version:1,status:"waiting",message:"Waiting for model telemetry"}`.
- `GET /api/tensor?snapshot=<id>&key=<key>&offset=0&limit=4096`:
  `{snapshot_id,key,shape,count,offset,values:[...],returned,has_more}`. Default
  limit 4096, maximum 65536. Values are flattened row-major, exact float values;
  nonfinite values become null with their count retained in metadata. Unknown
  tensor is 404; invalid bounds 400; unavailable snapshot 409.
- `GET /api/arrays?snapshot=<id>`: download complete current NPZ; same snapshot
  availability semantics. No unvalidated filesystem path accepted.
- `GET /api/neuron?snapshot=<id>&node=<node-id>&index=0&offset=0&limit=512`:
  selected activation's actual incoming connections, paginated.
  Returns selected `coordinates`, `value`, `bias`, `total_connections`, `offset`,
  `returned`, `has_more`, and `connections` containing `source_node`,
  `source_index`, `coordinates`, `value`, `weight`, `contribution`, and `padding`.
  Convolution padding has null source index/coordinates and zero value. Page
  limit is at most 4096. `coefficient_kind` distinguishes learned weights from
  operator coefficients (normalization, ReLU gating, pooling, residual addition,
  concatenation and reshaping). Source inputs are graph leaves. Unsupported
  configurations return an explicit reason. Contributions plus bias reconstruct
  the selected output within floating-point tolerance. This is anatomical
  connectivity, not a claim of causal feature importance or activation gradients.
- `/`, `/app.js`, `/styles.css`: packaged static assets only.

Frontend polls state at <=2 Hz, skips unchanged IDs, and fetches selected tensor
pages on demand. Handle waiting, stale, disconnected, and corrupt-source states.
Show actual sample provenance, age, model parameters vs activation values, no
fake live status or reward curves. Layer DAG pan/zoom, searchable layer selection,
channel/spatial activation inspection, paginated weights/gradients, exact neuron
values, histogram, action probabilities, and real metric history. All gradients
or charts without observations explicitly say awaiting training data. Default
presentation is a dark scientific workbench, readable at laptop and mobile widths.
