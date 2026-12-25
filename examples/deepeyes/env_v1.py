"""Opt-in visual_toolbox_v2 environment. All coordinates refer to the first, unresized image."""
from __future__ import annotations

import json
import math
from pathlib import Path
from PIL import Image

from examples.deepeyes.env_deepeyes import DeepeyesEnv
from examples.deepeyes.vision_v1 import FOLLOWUP, prepare_pixels


class OriginalImageEnv(DeepeyesEnv):
    uses_v1_chatml = True

    def __init__(self, *, metadata, max_turns, normalize_bbox):
        super().__init__(max_turns=max_turns, image=None, normalize_bbox=normalize_bbox)
        self.source = Path(metadata["v1_source"])
        self.source_wh = tuple(metadata["v1_dims"]["source_wh"])
        self.mode = metadata.get("final_protocol", "training")
        if self.mode not in ("training", "tools", "direct"):
            raise ValueError("Unknown DeepEyes protocol")

    def reset(self):
        self.turn = 0
        self.tool_calls.clear()
        return {}, {"has_image": True}

    def _get_original(self):
        if self.origin_image is None:
            with Image.open(self.source) as f:
                if f.size != self.source_wh:
                    raise ValueError("The stored source has the wrong dimensions")
                self.origin_image = f.convert("RGB")
        return self.origin_image

    def close(self):
        if self.origin_image is not None:
            self.origin_image.close()
            self.origin_image = None

    def _box(self, bounds):
        if not isinstance(bounds, list) or len(bounds) != 4 or not all(
            type(v) in (float, int) and math.isfinite(v) for v in bounds
        ):
            raise ValueError("Expected four finite coordinates")
        width, height = self.source_wh
        if self.normalize_bbox:
            bounds = [val * dim / 1000 for val, dim in zip(bounds, self.source_wh * 2, strict=True)]
        x1, y1, x2, y2 = bounds
        # Use PIL's pixel rounding, then clamp to the true frame, never to the previous crop.
        rect = (max(0, round(x1)), max(0, round(y1)), min(width, round(x2)), min(height, round(y2)))
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        if min(w,h) <= 0:
            raise ValueError("Empty crop")
        # The original train-time toolbox checks geometry. Official eval accepts small boxes.
        if self.mode == "training" and not self._validate_bbox(*rect):
            raise ValueError("ZOOM IN ARGUMENTS ARE INVALID")
        if max(w, h) > min(w, h) * 200:
            raise ValueError("Crop exceeds processor aspect-ratio limit")
        return rect

    def step(self, response_text):
        self.turn += 1
        if self.mode == "direct" or "</answer>" in response_text or "<tool_call>" not in response_text:
            return {}, True, {"tool_executed": False, "reason": "terminal"}
        if self.turn >= self.max_turns:
            return {}, True, {"tool_executed": False, "reason": "turn_limit"}
        # Parse data only. Do not execute Python found in a model response.
        chunk = response_text.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0].strip()
        info = {"tool_executed": False, "status": "failed", "source_wh": self.source_wh}
        try:
            action = json.loads(chunk)
            if not isinstance(action, dict) or not isinstance(action.get("arguments"), dict):
                raise ValueError("Invalid tool arguments")
            info["tool_call"] = action
            name = action.get("name")
            args = action["arguments"]
            if name == "image_zoom_in_tool":
                box = self._box(args["bbox_2d"])
                info["bbox_pixels"] = box
                crop = self._get_original().crop(box)
            elif name == "image_rotate_tool" and self.mode == "training":
                crop = self._get_original().rotate(float(args["angle"]))
            else:
                raise ValueError("Unknown tool")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            info["error"] = str(exc)
            if self.mode != "training":
                return {}, True, info
            return self._build_obs_text(text="Error: "+str(exc), role="user"), False, info
        image, dimensions = prepare_pixels(crop)
        info.update(tool_executed=True, status="success", tool_used=name, crop=dimensions)
        self.tool_calls.append(info)
        obs = self._build_obs_text(text=FOLLOWUP, role="user", image=image)
        return obs, False, info

    def format_observation(self, observation):
        images = observation.get("multi_modal_data", {}).get("image") or []
        if not images:
            return {"role": "user", "content": [{"type": "text", "text": observation["obs_str"]}]}
        return {"role": "user", "content": [
            {"type": "text", "text": "<tool_response>"},
            {"type": "image", "image": images[0]},
            {"type": "text", "text": FOLLOWUP + "</tool_response>"},
        ]}


def build_env(sample, args, **kwargs):
    return OriginalImageEnv(metadata=sample.metadata, max_turns=args.max_turns, normalize_bbox=args.normalize_bbox)
