# Modified for the AETERNAE PYRO MIR public reference candidate; see REVIEW.md.
"""Experimental Mythos Identity Recurrence integration for LTX-2.3."""

import logging

import torch

import comfy.patcher_extension

from ..modules.mythos_identity_recurrence import MythosIdentityRecurrence
from ..modules.temporal_ownership import mask_to_video_tokens


logger = logging.getLogger(__name__)

LTX23_MIR_CATEGORY = "PYRO MIR/LTX-2.3/Reference"
MIR_INSERT_AFTER_BLOCK = 35
MIR_LOOPS = 2
MIR_MAX_REFERENCES = 32
MIR_NOOP_CHECKPOINT = "initialized no-op"

def _match_batch(value, batch_size):
    if value.shape[0] == batch_size:
        return value
    if value.shape[0] == 1:
        return value.expand(batch_size, *value.shape[1:])
    repeats = (batch_size + value.shape[0] - 1) // value.shape[0]
    return value.repeat(repeats, *([1] * (value.ndim - 1)))[:batch_size]


def _video_part(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return value[0]
    if getattr(value, "is_nested", False):
        return value.unbind()[0]
    return value


def _mask_to_video_tokens(mask, video_latent, denoise_mask=None):
    """Map static or temporal ownership onto writable target video tokens."""
    return mask_to_video_tokens(mask, video_latent, denoise_mask)


def _build_clean_identity_memory(model, vae, references, max_references):
    pixels = references[:max_references, :, :, :3]
    pooled = []
    for index in range(pixels.shape[0]):
        latent = vae.encode(pixels[index:index + 1])
        latent = model.model.process_latent_in(latent)
        pooled.append(latent.mean(dim=tuple(range(2, latent.ndim))))
    return torch.stack(pooled, dim=1).detach().to(device="cpu", dtype=torch.float32).clone()


class LTXV23MythosIdentityRecurrencePatch:
    """Install a removable, late, video-only identity-memory recurrence."""

    CATEGORY = LTX23_MIR_CATEGORY
    TITLE = "LTX-2.3 Mythos Identity Recurrence [Experimental]"
    SEARCH_ALIASES = ["mir", "mythos identity", "identity recurrence", "identity memory"]
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    EXPERIMENTAL = True
    DESCRIPTION = (
        "Experimental zero-init MIR adapter after video block 35. Supply only clean, "
        "high-confidence real photographs of one identity. Do not include wing, "
        "corruption, wardrobe, concept-art, or scene references.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE", {"tooltip": "The matching LTX video VAE."}),
                "clean_identity_references": ("IMAGE", {
                    "tooltip": "Clean real face/body photographs of one person only. "
                               "An IMAGE batch may contain up to 32 views."}),
                "enabled": ("BOOLEAN", {"default": True}),
                "mir_checkpoint": ([MIR_NOOP_CHECKPOINT], {
                    "tooltip": "This reference edition does not load any checkpoint files."}),
            },
            "optional": {
                "identity_mask": ("MASK", {
                    "tooltip": "Optional spatial influence mask. White enables identity "
                               "refresh; black leaves video tokens untouched."}),
                "max_references": ("INT", {
                    "default": 16, "min": 1, "max": MIR_MAX_REFERENCES, "step": 1}),
                "rank": ("INT", {"default": 64, "min": 8, "max": 256, "step": 8}),
            },
        }

    def patch(self, model, vae, clean_identity_references, enabled=True,
              mir_checkpoint=MIR_NOOP_CHECKPOINT, identity_mask=None,
              max_references=16, rank=64):
        if not enabled:
            return (model,)

        if mir_checkpoint != MIR_NOOP_CHECKPOINT:
            raise ValueError("The public reference edition accepts only initialized no-op")

        cfg = model.model.model_config.unet_config
        if cfg.get("image_model") not in ("ltxv", "ltxav") or cfg.get("num_layers") != 48:
            raise ValueError(
                "MIR v1 requires a 48-block LTX video model; got "
                f"image_model={cfg.get('image_model')} num_layers={cfg.get('num_layers')}")

        dm = model.model.diffusion_model
        dim = int(dm.inner_dim)
        reference_dim = int(dm.in_channels)
        max_references = max(1, min(int(max_references), MIR_MAX_REFERENCES))
        references = clean_identity_references[:max_references]
        if references.shape[0] == 0:
            raise ValueError("MIR requires at least one clean identity reference")

        identity_memory = _build_clean_identity_memory(
            model, vae, references, max_references)
        if identity_memory.shape[-1] != reference_dim:
            raise ValueError(
                f"MIR reference latent width {identity_memory.shape[-1]} does not "
                f"match LTX input width {reference_dim}")

        mir = MythosIdentityRecurrence(
            dim=dim, reference_dim=reference_dim, rank=int(rank), loops=MIR_LOOPS)
        mir.eval()

        m = model.clone()
        m.add_object_patch("diffusion_model.mythos_identity_recurrence", mir)

        def block_patch(args, extra_options):
            out = extra_options["original_block"](args)
            transformer_options = args.get("transformer_options", {})
            e_id = transformer_options.get("mythos_identity_memory")
            if e_id is None:
                return out
            image = out["img"]
            mask = transformer_options.get("mythos_identity_mask")
            if isinstance(image, (list, tuple)):
                video, audio = image
                corrected = mir(video, e_id, mask)
                if corrected is not video:
                    out["img"] = [corrected, audio] if isinstance(image, list) else (corrected, audio)
            else:
                out["img"] = mir(image, e_id, mask)
            return out

        m.set_model_patch_replace(
            block_patch, "dit", "double_block", MIR_INSERT_AFTER_BLOCK)

        def wrapper(executor, x, timesteps, context, attention_mask, frame_rate=25,
                    transformer_options=None, keyframe_idxs=None, denoise_mask=None, **kwargs):
            transformer_options = dict(transformer_options or {})
            video_latent = _video_part(x)
            batch_size = video_latent.shape[0]
            transformer_options["mythos_identity_memory"] = _match_batch(
                identity_memory, batch_size)
            transformer_options.pop("mythos_identity_mask", None)
            token_mask = _mask_to_video_tokens(
                identity_mask, video_latent, denoise_mask)
            if token_mask is not None:
                transformer_options["mythos_identity_mask"] = token_mask
            return executor(x, timesteps, context, attention_mask, frame_rate,
                            transformer_options, keyframe_idxs,
                            denoise_mask=denoise_mask, **kwargs)

        m.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            "mythos_identity_recurrence", wrapper)
        logger.info(
            "LTX-2.3 MIR: %d clean reference(s), memory %s, block %d, K=%d, "
            "rank=%d, params=%d, checkpoint=%s",
            references.shape[0], tuple(identity_memory.shape),
            MIR_INSERT_AFTER_BLOCK, MIR_LOOPS, mir.rank,
            mir.trainable_parameter_count, mir_checkpoint)
        return (m,)


NODE_CLASS_MAPPINGS = {
    "PyroMIRReferenceSingle": LTXV23MythosIdentityRecurrencePatch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PyroMIRReferenceSingle": LTXV23MythosIdentityRecurrencePatch.TITLE,
}
