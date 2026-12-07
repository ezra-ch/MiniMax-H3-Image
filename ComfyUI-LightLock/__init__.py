import numpy as np
import torch

from .lightlock import lock_u8


class LightLock:
    """Light Lock: keep the result's fine detail, restore the original's
    broad light/colour. Registered with Farneback flow; the drift field is
    locked with a broad low-pass (sigma_big)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "result": ("IMAGE",),
                "original": ("IMAGE",),
                "sigma_big": ("FLOAT", {"default": 200.0, "min": 1.0, "max": 2000.0, "step": 1.0}),
                "sigma": (
                    "FLOAT",
                    {"default": -1.0, "min": -1.0, "max": 512.0, "step": 0.25},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("IMAGE",)
    OUTPUT_NODE = True
    FUNCTION = "lock"

    def lock(self, result, original, sigma_big, sigma):
        r_np = result.detach().cpu().numpy()
        o_np = original.detach().cpu().numpy()
        o_count = o_np.shape[0]

        frames = []
        for i in range(r_np.shape[0]):
            r_u8 = np.clip(np.rint(r_np[i] * 255.0), 0, 255).astype(np.uint8)
            o_u8 = np.clip(np.rint(o_np[i % o_count] * 255.0), 0, 255).astype(np.uint8)
            frames.append(lock_u8(r_u8, o_u8, float(sigma_big), float(sigma)))

        out = np.stack(frames, axis=0).astype(np.float32) / 255.0
        return (torch.from_numpy(out),)


NODE_CLASS_MAPPINGS = {"LightLock": LightLock}
NODE_DISPLAY_NAME_MAPPINGS = {"LightLock": "Light Lock"}