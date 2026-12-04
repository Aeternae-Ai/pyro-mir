"""ComfyUI adapter registration for the PYRO MIR reference edition."""
from .nodes import ltx23_mir, ltx23_mir_dual

NODE_CLASS_MAPPINGS = {**ltx23_mir.NODE_CLASS_MAPPINGS, **ltx23_mir_dual.NODE_CLASS_MAPPINGS}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PyroMIRReferenceSingle": "PYRO MIR Reference (Single)",
    "PyroMIRReferenceDual": "PYRO MIR Reference (Dual)",
}
