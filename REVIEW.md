# Code review and verification

Release candidate: v1-reference-rc1.

- Scope was trimmed to single/dual MIR nodes and four small tensor/routing modules. Unused evidence-export helper for later experiments, whole-fork bootstrap, checkpoint discovery/loading, and model-folder creation were removed.
- The release keeps the recurrence, method of reference pooling, parameter layout, and block placement. The standalone nodes have distinct registration names and permit only the initialized no-op checkpoint setting.
- Both wrappers now avoid mutable default dictionaries. The single wrapper clears any inherited MIR mask before setting the current request's mask. When correction is a no-op the base block's audio/video container stays untouched. Non-finite and empty ownership input is rejected before independent bank application.
- The package passed eight CPU tests on Kali using installed ComfyUI modules and PyTorch 2.11.0. Synthetic checks covered exact no-op, gradient at initialization, independent masked updates at the hook, invalid masks, temporal/writable-mask projection, both node hooks, and insertion into an API-format graph. The mocked patcher is not an end-to-end rendering test.
- Remaining limits: compatibility is not verified on other ComfyUI revisions or a different LTX family; no live sampler or GPU render was run for this release candidate. Block 35 can conflict with another patch. Mask validation and trained-path zero checks synchronize for scalar decisions; this candidate does not claim throughput improvements. No likeness benchmarks, weights, or private media are included.

