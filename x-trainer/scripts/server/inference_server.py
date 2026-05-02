from __future__ import annotations

import argparse
import io
import logging
import pickle  # nosec B403: internal serialization only
import sys
import threading
import time
from concurrent import futures
from pathlib import Path
from typing import Optional

import grpc
import numpy as np

# ---------------------------------------------------------------------------
# Ensure the leisaac transport package is importable
# ---------------------------------------------------------------------------
_SERVER_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _SERVER_DIR.parent
_REPO_ROOT = _SCRIPTS_DIR.parent.parent
_LEISAAC_SRC = _REPO_ROOT / "x-trainer" / "source" / "leisaac"

for p in (_LEISAAC_SRC, str(_LEISAAC_SRC)):
    if p not in sys.path:
        sys.path.insert(0, str(p))

from leisaac.policy.lerobot.transport import services_pb2, services_pb2_grpc  # noqa: E402
from leisaac.policy.lerobot.transport.utils import (  # noqa: E402
    MAX_MESSAGE_SIZE,
    grpc_channel_options,
)
from leisaac.policy.lerobot.helpers import RemotePolicyConfig, TimedAction  # noqa: E402

from .action_chunker import ActionChunker  # noqa: E402
from .policy_loader import PolicyLoader  # noqa: E402

logger = logging.getLogger(__name__)

# Transfer states from proto
_TRANSFER_BEGIN = services_pb2.TransferState.TRANSFER_BEGIN
_TRANSFER_MIDDLE = services_pb2.TransferState.TRANSFER_MIDDLE
_TRANSFER_END = services_pb2.TransferState.TRANSFER_END


# ---------------------------------------------------------------------------
# Servicer
# ---------------------------------------------------------------------------
class AsyncInferenceServicer(services_pb2_grpc.AsyncInferenceServicer):
    """gRPC servicer compatible with LeRobot's AsyncInference protocol.

    Lifecycle:
        1. Client calls ``Ready`` — server replies with ``Empty``.
        2. Client calls ``SendPolicyInstructions`` with a pickled
           ``RemotePolicyConfig`` — server loads the policy model.
        3. Client streams ``Observation`` messages via ``SendObservations`` —
           server reassembles the bytes, deserializes the ``TimedObservation``,
           runs inference, and stores the resulting action chunks.
        4. Client calls ``GetActions`` — server returns the next action chunk
           (or empty bytes if none are available).
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cuda",
    ) -> None:
        self._policy_loader = PolicyLoader()
        self._checkpoint_path = checkpoint_path
        self._device = device
        self._policy_loaded = False

        # Action chunk queue — protected by _lock
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []  # each element: (horizon, 16)
        self._chunk_index: int = 0

    # ------------------------------------------------------------------
    # AsyncInference RPCs
    # ------------------------------------------------------------------

    def Ready(self, request: services_pb2.Empty, context: grpc.ServicerContext) -> services_pb2.Empty:
        """Health-check endpoint."""
        logger.info("Ready called — server is alive.")
        return services_pb2.Empty()

    def SendPolicyInstructions(
        self,
        request: services_pb2.PolicySetup,
        context: grpc.ServicerContext,
    ) -> services_pb2.Empty:
        """Receive policy config from the client and load the model."""
        try:
            config: RemotePolicyConfig = pickle.loads(request.data)  # nosec B301
            logger.info(
                "Received policy instructions: type=%s, path=%s, device=%s",
                config.policy_type,
                config.pretrained_name_or_path,
                config.device,
            )
            # Use the CLI checkpoint path if the client didn't specify one
            ckpt = self._checkpoint_path
            if config.pretrained_name_or_path and Path(config.pretrained_name_or_path).exists():
                ckpt = config.pretrained_name_or_path

            self._policy_loader.load_policy(checkpoint_path=ckpt, device=self._device)
            self._policy_loaded = True
            logger.info("Policy loaded successfully from %s", ckpt)
        except Exception:
            logger.exception("Failed to load policy from instructions")
            context.abort(grpc.StatusCode.INTERNAL, "Failed to load policy")
        return services_pb2.Empty()

    def SendObservations(
        self,
        request_iterator,
        context: grpc.ServicerContext,
    ) -> services_pb2.Empty:
        """Receive chunked observation stream, infer, and enqueue action chunks."""
        # ---- Reassemble the streamed bytes (mirrors receive_bytes_in_chunks) ----
        buffer = io.BytesIO()
        for item in request_iterator:
            if item.transfer_state == _TRANSFER_BEGIN:
                buffer.seek(0)
                buffer.truncate(0)
                buffer.write(item.data)
            elif item.transfer_state == _TRANSFER_MIDDLE:
                buffer.write(item.data)
            elif item.transfer_state == _TRANSFER_END:
                buffer.write(item.data)
                raw = buffer.getvalue()
                self._process_observation_bytes(raw)
                # Reset for potential next observation in the same stream
                buffer.seek(0)
                buffer.truncate(0)
            else:
                logger.warning("Unknown transfer_state: %s", item.transfer_state)
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Unknown transfer state")

        return services_pb2.Empty()

    def GetActions(
        self,
        request: services_pb2.Empty,
        context: grpc.ServicerContext,
    ) -> services_pb2.Actions:
        """Return the next action chunk, or empty bytes if none are ready.

        Returns a pickled ``list[TimedAction]`` so the client can iterate and
        call ``.get_action()`` on each element — matching the protocol expected
        by ``LeRobotServicePolicyClient._receive_action``.
        """
        with self._lock:
            if self._chunk_index < len(self._chunks):
                chunk: np.ndarray = self._chunks[self._chunk_index]  # (horizon, 16)
                self._chunk_index += 1

                # Wrap each row as a TimedAction (torch.Tensor)
                import torch
                timed_actions = [
                    TimedAction(
                        timestamp=time.time(),
                        timestep=self._chunk_index,
                        action=torch.from_numpy(row).float(),
                    )
                    for row in chunk
                ]
                data = pickle.dumps(timed_actions)  # nosec B403
                logger.debug("GetActions: returning chunk %d (%d bytes, %d actions)",
                             self._chunk_index, len(data), len(timed_actions))
                return services_pb2.Actions(data=data)

        logger.debug("GetActions: no chunks available, returning empty")
        return services_pb2.Actions(data=b"")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _process_observation_bytes(self, raw: bytes) -> None:
        """Deserialize a ``TimedObservation``, run inference, and enqueue chunks."""
        if not self._policy_loaded:
            logger.warning("Observation received but policy not loaded — skipping")
            return

        try:
            timed_obs = pickle.loads(raw)  # nosec B301
            observation = timed_obs.get_observation()
        except Exception:
            logger.exception("Failed to deserialize observation")
            return

        # ---- Build the observation dict expected by PolicyLoader.infer ----
        obs_dict = self._build_obs_dict(observation)
        if obs_dict is None:
            return

        try:
            action_chunk = self._policy_loader.infer(obs_dict)  # (horizon, 16)
        except Exception:
            logger.exception("Inference failed")
            return

        # Enqueue sub-chunks via ActionChunker
        chunker = ActionChunker()
        chunker.load_trajectory(action_chunk)
        with self._lock:
            while chunker.has_more():
                self._chunks.append(chunker.get_next_chunk())
        logger.info("Enqueued %d action sub-chunks from inference result", chunker.get_total_chunks())

    def _build_obs_dict(self, raw_obs: dict) -> Optional[dict]:
        """Convert the raw observation dict from ``TimedObservation`` to the
        format expected by ``PolicyLoader.infer``.

        Expected raw_obs keys (from the XTrainer client):
            - ``"top"``, ``"left_wrist"``, ``"right_wrist"``: ``np.ndarray`` (H, W, 3) uint8
            - ``"{joint_name}.pos"``: float  (for each of the 16 joint names)
            - ``"task"``: str
        """
        obs_dict: dict = {}

        # Camera images — pass through as-is
        for cam_key in ("top", "left_wrist", "right_wrist"):
            img = raw_obs.get(cam_key)
            if img is not None:
                obs_dict[cam_key] = img

        # Joint positions — collect "{name}.pos" entries into a flat (16,) array
        from leisaac.utils.constant import XTRAINER_DUAL_JOINT_NAMES

        joint_values = []
        for name in XTRAINER_DUAL_JOINT_NAMES:
            key = f"{name}.pos"
            if key not in raw_obs:
                logger.warning("Missing joint key '%s' in observation", key)
                return None
            joint_values.append(float(raw_obs[key]))
        obs_dict["joint_pos"] = np.array(joint_values, dtype=np.float32)

        return obs_dict


# ---------------------------------------------------------------------------
# Server bootstrap
# ---------------------------------------------------------------------------

def serve(checkpoint_path: str, device: str, port: int) -> None:
    """Start the gRPC inference server."""
    servicer = AsyncInferenceServicer(
        checkpoint_path=checkpoint_path,
        device=device,
    )

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=4),
        options=grpc_channel_options(),
    )
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(servicer, server)

    bind_addr = f"0.0.0.0:{port}"
    server.add_insecure_port(bind_addr)
    server.start()
    logger.info("Inference server ready on port %d", port)

    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        server.stop(grace=5)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LeRobot AsyncInference gRPC server")
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="/workspace/checkpoints/pretrained_model",
        help="Path to the policy checkpoint directory (default: /workspace/checkpoints/pretrained_model)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device for inference (default: cuda)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5555,
        help="Port to listen on (default: 5555)",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    serve(
        checkpoint_path=args.checkpoint_path,
        device=args.device,
        port=args.port,
    )


if __name__ == "__main__":
    main()
