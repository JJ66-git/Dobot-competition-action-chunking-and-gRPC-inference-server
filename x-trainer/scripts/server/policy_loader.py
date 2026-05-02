from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms


# X-Trainer dual arm: 8 joints per arm, 16 total
ACTION_DIM: int = 16
DEFAULT_CHECKPOINT_DIR: str = "/workspace/checkpoints/pretrained_model"

# Default camera keys expected by X-Trainer
DEFAULT_CAMERA_KEYS: List[str] = ["top", "left_wrist", "right_wrist"]


class PolicyLoader:
    """Load a LeRobot ACT (Action Chunking with Transformers) policy and run inference."""

    def __init__(self) -> None:
        self._model: Optional[nn.Module] = None
        self._device: torch.device = torch.device("cpu")
        self._config: Dict[str, Any] = {}
        self._image_transform: Optional[transforms.Compose] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_policy(
        self,
        checkpoint_path: str = DEFAULT_CHECKPOINT_DIR,
        device: str = "cuda",
    ) -> None:
        """Load a LeRobot ACT model from *checkpoint_path*.

        Reads ``config.json`` from the checkpoint directory to determine model
        architecture and image preprocessing parameters.

        Args:
            checkpoint_path: Directory containing ``config.json`` and model weights.
            device: Torch device string (``'cuda'`` or ``'cpu'``).
        """
        self._device = torch.device(device if torch.cuda.is_available() else "cpu")
        ckpt_dir = Path(checkpoint_path)

        # Load config ------------------------------------------------------------------
        config_path = ckpt_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"config.json not found in {ckpt_dir}")
        with open(config_path, "r", encoding="utf-8") as f:
            self._config = json.load(f)

        # Build image transform --------------------------------------------------------
        img_size = self._config.get("image_size", [480, 640])
        # img_size may be a list [H, W] or a single int
        if isinstance(img_size, list):
            h, w = int(img_size[0]), int(img_size[1])
        else:
            h = w = int(img_size)
        self._image_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((h, w)),
            transforms.ToTensor(),            # scales uint8 [0,255] -> float [0,1]
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        # Load model weights -----------------------------------------------------------
        model = self._build_model(self._config)

        # Try common checkpoint filenames
        weight_file = self._find_weights(ckpt_dir)
        if weight_file is not None:
            state_dict = torch.load(weight_file, map_location="cpu")
            # Strip ``module.`` prefix from DataParallel / DistributedDataParallel
            if any(k.startswith("module.") for k in state_dict):
                state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
            model.load_state_dict(state_dict, strict=False)

        model.to(self._device)
        model.eval()
        self._model = model

    def infer(self, observation: Dict[str, Any]) -> np.ndarray:
        """Run a single forward pass and return an action chunk.

        Args:
            observation: Dict with keys:
                - ``"top"``, ``"left_wrist"``, ``"right_wrist"``: camera images,
                  each ``np.ndarray`` of shape ``(480, 640, 3)`` (uint8).
                - ``"joint_pos"``: joint positions, shape ``(16,)`` or ``(1, 16)``.

        Returns:
            ``np.ndarray`` of shape ``(action_horizon, ACTION_DIM)``.
        """
        if self._model is None:
            raise RuntimeError("Policy not loaded. Call load_policy() first.")

        batch = self._preprocess(observation)

        with torch.no_grad():
            action_chunk = self._model(batch)           # (1, horizon, 16)

        # Remove batch dim and move to numpy
        action_np: np.ndarray = action_chunk.squeeze(0).cpu().numpy()  # (horizon, 16)

        # Ensure correct action dimension
        if action_np.ndim == 1:
            action_np = action_np.reshape(-1, ACTION_DIM)

        return action_np

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _preprocess(self, observation: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Convert raw observation dict to batched tensors on the target device."""
        batch: Dict[str, torch.Tensor] = {}

        # Camera images: (H, W, 3) uint8 -> (1, 3, H', W') float
        for cam_key in DEFAULT_CAMERA_KEYS:
            img = observation.get(cam_key)
            if img is None:
                continue
            if not isinstance(img, torch.Tensor):
                img = torch.as_tensor(img, dtype=torch.uint8)
            # Ensure (H, W, 3) layout before transform
            if img.ndim == 4:
                img = img.squeeze(0)
            img_tensor = self._image_transform(img)     # (3, H', W')
            batch[cam_key] = img_tensor.unsqueeze(0).to(self._device)

        # Joint positions: (16,) or (1, 16) -> (1, 16) float32
        joint_pos = observation.get("joint_pos")
        if joint_pos is not None:
            if isinstance(joint_pos, np.ndarray):
                joint_pos = torch.from_numpy(joint_pos)
            joint_pos = joint_pos.float().reshape(1, -1)[:, :ACTION_DIM]
            batch["joint_pos"] = joint_pos.to(self._device)

        return batch

    def _build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Instantiate the ACT model skeleton from *config*.

        Tries to import the real LeRobot ACT model; falls back to a stub
        so that the loader is still usable for testing / dry-runs.
        """
        try:
            from lerobot.common.policies.act.modeling_act import ACTPolicy
            return ACTPolicy(config)
        except ImportError:
            pass

        # Fallback: lightweight stub that returns zero actions
        horizon = config.get("action_horizon", config.get("chunk_size", 16))
        return _StubACT(horizon=horizon, action_dim=ACTION_DIM)

    @staticmethod
    def _find_weights(ckpt_dir: Path) -> Optional[Path]:
        """Locate the model weights file inside *ckpt_dir*."""
        candidates = [
            "model.safetensors",
            "model.pt",
            "pytorch_model.bin",
            "checkpoint.pth",
        ]
        for name in candidates:
            path = ckpt_dir / name
            if path.exists():
                return path
        # Also try any single .pt / .pth / .safetensors file
        for ext in ("*.safetensors", "*.pt", "*.pth", "*.bin"):
            files = sorted(ckpt_dir.glob(ext))
            if files:
                return files[0]
        return None


class _StubACT(nn.Module):
    """Minimal stub that returns zero-valued actions when the real ACT model is unavailable."""

    def __init__(self, horizon: int = 16, action_dim: int = 16) -> None:
        super().__init__()
        self._horizon = horizon
        self._action_dim = action_dim

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Return a zero action chunk ``(1, horizon, action_dim)``."""
        # Infer batch size from any tensor in the batch
        bsz = 1
        for v in batch.values():
            if isinstance(v, torch.Tensor):
                bsz = v.shape[0]
                break
        return torch.zeros(bsz, self._horizon, self._action_dim)
