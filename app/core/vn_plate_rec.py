"""Inference for the exported VN plate PARSeq recognizer."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


DEFAULT_RECOGNIZER_PATH = Path(__file__).resolve().parents[2] / "models" / "vn_plate_rec"


def prepare_rec_image(image: np.ndarray, size: tuple[int, int], trim_margin: bool = False) -> np.ndarray:
    """Convert an OCR payload to normalized RGB in CHW order."""
    if trim_margin and image.shape[0] > 32 and image.shape[1] > 48:
        # The shared geometry helper adds this uniform white frame for Paddle's text detector.
        margins = (image[:16], image[-16:], image[:, :24], image[:, -24:])
        if all(np.all(margin == 255) for margin in margins):
            image = image[16:-16, 24:-24]
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    conversion = cv2.COLOR_GRAY2RGB if resized.ndim == 2 else cv2.COLOR_BGR2RGB
    rgb = cv2.cvtColor(resized, conversion)
    return rgb.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1.0


class VNPlateRecognizer:
    def __init__(self, artifact: str | Path, device: str = "cpu"):
        import torch

        directory = Path(artifact)
        metadata = json.loads((directory / "recognizer.json").read_text(encoding="utf-8"))
        self.charset = metadata["charset"]
        self.size = tuple(metadata["size"])
        self.trim_margin = metadata.get("trim_margin", False)
        self.device = device
        self.model = torch.jit.load(str(directory / "recognizer.pt"), map_location=device).eval()

    def __call__(self, image: np.ndarray) -> tuple[str, float]:
        import torch

        if image is None or image.size == 0:
            return "", 0.0
        tensor = torch.from_numpy(prepare_rec_image(image, self.size, self.trim_margin)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            conf, tokens = self.model(tensor)[0].softmax(-1).max(-1)
        ids = tokens.tolist()
        length = ids.index(0) if 0 in ids else len(ids)
        text = "".join(self.charset[token - 1] for token in ids[:length]).upper()
        return text, float(conf[:length].mean()) if length else 0.0
