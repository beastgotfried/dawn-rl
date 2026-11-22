# Retained HCR1 policy

`hcr1-policy-165.pt` is the last completed resumable PPO checkpoint from the previous visual-reward experiment. It contains model, optimizer and RNG state; failed partial rollouts are excluded. SHA-256: `40a8a2928a37374c492ad7369ef0a6d9a3064d0e9892d32b00afb5e9560344e6`.

It is a19MiB PyTorch checkpoint published here to make the requested optimized20Hz continuation reproducible. The new profile requires the explicit gamma/lambda migration described in `docs/pipeline-20hz-repair.md`; all other model/PPO settings remain unchanged.

Original native recordings, operational manifests, session credentials and full diagnostic archives remain outside Git. Compact measured evidence is tracked in `docs/evidence/`.
