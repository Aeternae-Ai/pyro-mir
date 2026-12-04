# PYRO MIR v1: Public Reference Implementation

This source release candidate demonstrates Mythos Identity Recurrence (MIR), an experimental identity-conditioning adapter for LTX-2.3. It includes the actual recurrence, mask projection, one- and two-subject routing, and ComfyUI hooks. It includes no model weights, photos, renders, or training data. It does not demonstrate identity transfer or likeness preservation with trained weights.

## How it works

The matching video VAE encodes each reference. MIR averages each reference latent over space and time to obtain a per-view memory vector, then projects and pools those vectors. A patch after zero-based transformer block 35 applies two learned-form residual updates to the video stream; it does not merge weights into the base. The dual node keeps references separate and enforces non-overlapping token masks. This is not a tracker, and masked latent corrections do not guarantee pixel-local changes after later transformer blocks. Audio is passed through the hooked block, not guaranteed unchanged by a trained variant farther downstream.

At initialization, the final low-rank projection is zero. At inference the recurrence returns the original tensor exactly, even though other parameters are initialized to nonzero values. The untrained source can instantiate this baseline without any checkpoint. The public ComfyUI nodes deliberately reject arbitrary checkpoint loading.

## ComfyUI setup

1. Copy the ComfyUI-PYRO-MIR-Reference folder to custom_nodes and restart ComfyUI. This is a standalone node pack; a working 48-block LTX video workflow, a compatible loader, and matching VAE are separate prerequisites. This package does not include ComfyUI, the GGUF loader, or the LTX backbone.
2. Add PYRO MIR Reference (Single) between MODEL loader and sampler. Connect matching VAE and a consented or synthetic IMAGE input. Use initialized no-op. Dual takes two reference batches and two non-overlapping MASK inputs. Set white for owned regions. Keep a gap between static masks so bilinear resizing does not blend edges.
3. Compare two runs of the same graph with identical seed, sampler, inputs and settings. Toggle enabled only. Compare decoded frames and audio, not MP4 container bytes. Clean inference provides integration evidence, not likeness evidence.
4. Do not chain the single and dual nodes on the same model path or combine with another replacement for block 35. Keep one replacement per path.

For an API-format workflow, run python tools/insert_mir.py --help. The utility inserts a single MIR node into an existing LTX prompt graph; it makes no HTTP requests and generates no media. The JSON in examples/ is a wiring example, not a standalone render.

## CPU checks

From a ComfyUI environment, run its Python interpreter with PYTHONPATH pointing to the ComfyUI checkout and run tests/test_reference.py --cpu. The tests use small synthetic tensors, real ComfyUI imports, and a mock model patcher. No production workflow or models are needed. They do not replace an end-to-end GPU render.

## Release scope

PROVENANCE.json records the source snapshot and original extracted source hashes. REVIEW.md records review changes and limits. The reference package is AGPL-3.0-only. See LICENSE and NOTICE.md. The original Apache-2.0 text is preserved in LICENSES/Apache-2.0.txt. Nothing in this package grants rights to third-party model weights or input images.

