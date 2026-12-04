# Modified for the AETERNAE PYRO MIR public reference candidate; see REVIEW.md.
"""Two-person spatially exclusive MIR integration for LTX-2.3."""

import logging

import comfy.patcher_extension

from ..modules.mythos_identity_recurrence import MythosIdentityRecurrence
from ..modules.multi_identity_recurrence import (
    IdentityBankRuntime,
    apply_identity_banks,
    validate_exclusive_masks,
)
from .ltx23_mir import (
    LTX23_MIR_CATEGORY,
    MIR_INSERT_AFTER_BLOCK,
    MIR_LOOPS,
    MIR_MAX_REFERENCES,
    MIR_NOOP_CHECKPOINT,
    _build_clean_identity_memory,
    _match_batch,
    _mask_to_video_tokens,
    _video_part,
)


logger = logging.getLogger(__name__)


def _load_mir(dim, reference_dim, rank, checkpoint):
    mir = MythosIdentityRecurrence(
        dim=dim, reference_dim=reference_dim, rank=int(rank), loops=MIR_LOOPS)
    mir.eval()
    return mir


class LTXV23MythosDualIdentityRecurrencePatch:
    """Install two separately masked identity memories at block 35."""

    CATEGORY = LTX23_MIR_CATEGORY
    TITLE = "LTX-2.3 Mythos Dual Identity Recurrence [Experimental]"
    SEARCH_ALIASES = ["dual mir", "two person identity", "multi identity recurrence"]
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    EXPERIMENTAL = True
    DESCRIPTION = (
        "Two independent MIR banks with mandatory non-overlapping masks. "
        "References and checkpoints are never pooled across people.")

    @classmethod
    def INPUT_TYPES(cls):
        checkpoints = [MIR_NOOP_CHECKPOINT]
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE", {"tooltip": "The matching LTX video VAE."}),
                "person_a_references": ("IMAGE",),
                "person_a_mask": ("MASK",),
                "person_a_checkpoint": (checkpoints,),
                "person_b_references": ("IMAGE",),
                "person_b_mask": ("MASK",),
                "person_b_checkpoint": (checkpoints,),
                "enabled": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "person_a_max_references": ("INT", {
                    "default": 8, "min": 1, "max": MIR_MAX_REFERENCES, "step": 1}),
                "person_b_max_references": ("INT", {
                    "default": 8, "min": 1, "max": MIR_MAX_REFERENCES, "step": 1}),
                "rank": ("INT", {"default": 64, "min": 8, "max": 256, "step": 8}),
            },
        }

    def patch(
        self,
        model,
        vae,
        person_a_references,
        person_a_mask,
        person_a_checkpoint,
        person_b_references,
        person_b_mask,
        person_b_checkpoint,
        enabled=True,
        person_a_max_references=8,
        person_b_max_references=8,
        rank=64,
    ):
        if not enabled:
            return (model,)

        if (person_a_checkpoint, person_b_checkpoint) != (MIR_NOOP_CHECKPOINT,) * 2:
            raise ValueError("The public reference edition accepts only initialized no-op")

        cfg = model.model.model_config.unet_config
        if cfg.get("image_model") not in ("ltxv", "ltxav") or cfg.get("num_layers") != 48:
            raise ValueError(
                "Dual MIR requires a 48-block LTX video model; got "
                f"image_model={cfg.get('image_model')} num_layers={cfg.get('num_layers')}")

        dm = model.model.diffusion_model
        dim = int(dm.inner_dim)
        reference_dim = int(dm.in_channels)
        counts = (
            max(1, min(int(person_a_max_references), MIR_MAX_REFERENCES)),
            max(1, min(int(person_b_max_references), MIR_MAX_REFERENCES)),
        )
        references = (
            person_a_references[:counts[0]],
            person_b_references[:counts[1]],
        )
        if any(value.shape[0] == 0 for value in references):
            raise ValueError("Dual MIR requires references for both people")

        memories = tuple(
            _build_clean_identity_memory(model, vae, value, count)
            for value, count in zip(references, counts)
        )
        if any(memory.shape[-1] != reference_dim for memory in memories):
            raise ValueError("Dual MIR reference latent width does not match LTX input width")

        modules = (
            _load_mir(dim, reference_dim, rank, person_a_checkpoint),
            _load_mir(dim, reference_dim, rank, person_b_checkpoint),
        )
        m = model.clone()
        m.add_object_patch("diffusion_model.mythos_identity_recurrence_a", modules[0])
        m.add_object_patch("diffusion_model.mythos_identity_recurrence_b", modules[1])

        def block_patch(args, extra_options):
            out = extra_options["original_block"](args)
            transformer_options = args.get("transformer_options", {})
            runtime_banks = transformer_options.get("mythos_identity_banks")
            if not runtime_banks:
                return out
            image = out["img"]
            if isinstance(image, (list, tuple)):
                video, audio = image
                corrected = apply_identity_banks(video, runtime_banks)
                if corrected is not video:
                    out["img"] = [corrected, audio] if isinstance(image, list) else (corrected, audio)
            else:
                out["img"] = apply_identity_banks(image, runtime_banks)
            return out

        m.set_model_patch_replace(
            block_patch, "dit", "double_block", MIR_INSERT_AFTER_BLOCK)

        source_masks = (person_a_mask, person_b_mask)

        def wrapper(executor, x, timesteps, context, attention_mask, frame_rate=25,
                    transformer_options=None, keyframe_idxs=None, denoise_mask=None, **kwargs):
            transformer_options = dict(transformer_options or {})
            video_latent = _video_part(x)
            batch_size = video_latent.shape[0]
            token_masks = tuple(
                _mask_to_video_tokens(mask, video_latent, denoise_mask)
                for mask in source_masks
            )
            validate_exclusive_masks(token_masks)
            transformer_options["mythos_identity_banks"] = tuple(
                IdentityBankRuntime(
                    module=module,
                    memory=_match_batch(memory, batch_size),
                    mask=mask,
                    person_id=person_id,
                )
                for module, memory, mask, person_id in zip(
                    modules, memories, token_masks, ("PERSON_A", "PERSON_B"))
            )
            return executor(x, timesteps, context, attention_mask, frame_rate,
                            transformer_options, keyframe_idxs,
                            denoise_mask=denoise_mask, **kwargs)

        m.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            "mythos_dual_identity_recurrence", wrapper)
        logger.info(
            "LTX-2.3 Dual MIR: refs=%s block=%d K=%d rank=%d checkpoints=(%s, %s)",
            tuple(value.shape[0] for value in references), MIR_INSERT_AFTER_BLOCK,
            MIR_LOOPS, int(rank), person_a_checkpoint, person_b_checkpoint)
        return (m,)


NODE_CLASS_MAPPINGS = {
    "PyroMIRReferenceDual":
        LTXV23MythosDualIdentityRecurrencePatch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PyroMIRReferenceDual":
        LTXV23MythosDualIdentityRecurrencePatch.TITLE,
}
