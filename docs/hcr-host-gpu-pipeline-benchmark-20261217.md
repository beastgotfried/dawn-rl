# HCR host-GPU pipeline benchmark

Date: 2026-12-17

## Scope

This benchmark uses the HCR1 Android 14 emulator with no optimizer update. The transport benchmark sends only coast/release input. A separate smoke run sends frozen-policy actions. Neither run claims driving improvement.

## Renderer verification

The emulator launched with:

```text
-gpu host -feature -Vulkan,-GuestAngle
```

The launch log reports:

```text
vulkan_mode_selected:host gles_mode_selected:host
Hardware GPU requirements ... passed
Graphics API Version OpenGL ES 3.0 (4.1 Metal - 91.7)
androidboot.debug.hwui.renderer=skiagl
```

The device AVD configuration also contains `hw.gpu.enabled=yes` and `hw.gpu.mode=host`.

## Root cause found

The stream contract is orientation-dependent. Before the emulator switched to landscape, the same request returned a portrait-sized source:

```text
request 1200x540 -> response 243x540, rotation 0
```

The production `FrameDecoder` correctly rejected that source as `geometry_changed`. The direct zero-copy path did not validate or orient the message geometry. Its earlier successful latency result was therefore not valid production evidence.

The direct path now validates every frame and orients source bytes before model inference.

The corrected request depends on the active emulator orientation.

For the current landscape session, use:

```json
"rotate_quarter_turns": 0,
"expected_rotation": 1,
"width": 1200,
"height": 540
```

This requests `1200x540` source frames and keeps them in model orientation.

For the earlier portrait-source session, use `rotate_quarter_turns=1` and `expected_rotation=0`, which requests `540x1200` source frames.

## Corrected RaceCapture result

The corrected landscape configuration processed 180 gameplay samples in about 3 seconds.

| Measure | Result |
|---|---:|
| Source rate | 60.0024 Hz |
| Source interval p95 | 17.074 ms |
| Source interval maximum | 17.447 ms |
| Publication age p50 | 8.400 ms |
| Publication age p95 | 9.201 ms |
| Source-to-gRPC receipt p95 | 8.205 ms |
| Decode p95 | 0.066 ms |
| Recognition p95 | 0.336 ms |
| History p95 | 0.371 ms |
| Preprocessing p95 | 0.323 ms |
| gRPC deserialize p95 | 0.030 ms |
| gRPC iterator wait p95 | 18.181 ms |
| Source sequence gaps | 0 |
| Consumer overwritten frames | 0 |
| Frames with model images | 60 |

The run sent only release input. It did not evaluate driving distance.

## Controlled action smoke

A separate run used the frozen checkpoint with the persistent stream input at the v2 10 Hz decision cadence. It did not update weights.

| Measure | Result |
|---|---:|
| Decisions | 156 |
| Recognized gameplay decisions | 152 |
| Unknown decisions | 3 |
| Terminal decisions | 1 |
| First recognized distance | 27 m |
| Last recognized distance | 134 m |
| Action dispatch p50 | 0.013 ms |
| Action dispatch p95 | 0.020 ms |
| Actions | 87 accelerate, 68 brake/reverse |

This smoke run proves live action dispatch and frame freshness. It is not a matched distance evaluation because the run began with a nonzero recognized distance and used one vehicle state.

## Corrected direct inference result

The current tracked checkpoint is `models/hcr1-policy-165.pt`. The benchmark uses Apple BNNS and the live MMAP frame stream.

Two 60-decision runs produced these p95 ranges:

| Input mode | Fused prep + inference p95 | Dispatch p95 | End-to-end source-to-ack p95 |
|---|---:|---:|---:|
| `atomic_unary` | 0.887–0.897 ms | 0.666–0.704 ms | 4.354–4.554 ms |
| `stream` | 0.953–1.067 ms | 0.016–0.018 ms | 3.582–3.666 ms |

The persistent `stream` input mode removes almost all dispatch overhead. It is the preferred candidate for the next controlled live validation.

## Vehicle evidence

The current emulator state shows the default Hill Climber with AWD level 4 and 4/5 parts. It has 187,025 coins.

Research reports a 200,000-coin Trophy Truck unlock, leaving a 12,975-coin shortfall. Research reports a 1,500,000-coin UFO unlock. Do not install a mod APK or replace the active game.

Current external evidence favors **UFO** for maximum Countryside distance. Cyberscore reports an 853,219 m Countryside result with UFO. Tank and Trophy Truck have strong Android and PC records, but they remain ground vehicles.

The current vehicle choice needs a matched emulator comparison. Do not train a new policy until the vehicle and transport configuration are fixed.

## Candidate configurations

`configs/hcr-live-10hz-host-stream.json` matches the current `models/hcr1-policy-165.pt` v2 PPO settings. It is the next live-validation configuration.

`configs/hcr-live-20hz-visual-v10-host-stream.json` preserves the v8 reward and PPO settings for a later 20 Hz model.

Both candidates make the source orientation explicit and select the measured low-latency transport:

- Landscape source geometry for the current emulator.
- Expected source rotation `1`.
- MMAP frame transport.
- Persistent input stream.

No training run started.
