"""Minimal CPU wrapper around pretrained RAFT-Stereo (princeton-vl/RAFT-Stereo).

Expects the official repo and its weights OUTSIDE this repository, by default
    <parent of repo>/third_party/RAFT-Stereo      (git clone princeton-vl/RAFT-Stereo)
    <parent of repo>/third_party/raft_models      (unzipped models.zip)
Override with the environment variables RAFT_STEREO_DIR and RAFT_WEIGHTS_DIR.
"""
from __future__ import annotations

import os
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

_THIRD_PARTY = Path(__file__).resolve().parents[3] / "third_party"
RAFT_REPO = Path(os.environ.get("RAFT_STEREO_DIR", _THIRD_PARTY / "RAFT-Stereo"))
RAFT_WEIGHTS = Path(os.environ.get("RAFT_WEIGHTS_DIR", _THIRD_PARTY / "raft_models"))
sys.path.insert(0, str(RAFT_REPO / "core"))

from raft_stereo import RAFTStereo  # noqa: E402
from utils.utils import InputPadder  # noqa: E402


class RaftStereoCPU:
    def __init__(self, checkpoint: str = "raftstereo-sceneflow.pth", iters: int = 32, threads: int | None = None):
        if threads:
            torch.set_num_threads(threads)
        args = Namespace(
            hidden_dims=[128] * 3, corr_implementation="reg", shared_backbone=False,
            corr_levels=4, corr_radius=4, n_downsample=2, context_norm="batch",
            slow_fast_gru=False, n_gru_layers=3, mixed_precision=False,
        )
        model = RAFTStereo(args)
        state = torch.load(RAFT_WEIGHTS / checkpoint, map_location="cpu", weights_only=True)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        model.load_state_dict(state)
        self.model = model.eval()
        self.iters = iters
        self.name = f"RAFT-Stereo ({checkpoint.removesuffix('.pth')}, {iters} it)"

    @torch.no_grad()
    def __call__(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
        def to_tensor(img):
            rgb = img[:, :, ::-1].copy()
            return torch.from_numpy(rgb).permute(2, 0, 1).float()[None]
        im1, im2 = to_tensor(left_bgr), to_tensor(right_bgr)
        padder = InputPadder(im1.shape, divis_by=32)
        im1, im2 = padder.pad(im1, im2)
        _, flow_up = self.model(im1, im2, iters=self.iters, test_mode=True)
        flow = padder.unpad(flow_up).squeeze().numpy()
        return (-flow).astype(np.float32)  # RAFT outputs negative x-flow = disparity
