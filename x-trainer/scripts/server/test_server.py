"""Integration test client for the AsyncInference gRPC server.

Mirrors the behaviour of ``LeRobotServicePolicyClient`` from the existing
codebase: sends mock observations (random images + joint positions) and
validates the action chunks returned by the server.

Usage:
    python -m server.test_server --host localhost --port 5555 --num_tests 5
"""
from __future__ import annotations

import argparse
import io
import pickle  # nosec B403: internal test only
import statistics
import sys
import time
from pathlib import Path
from typing import Any, List

import grpc
import numpy as np
import torch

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
from leisaac.policy.lerobot.transport.utils import grpc_channel_options  # noqa: E402
from leisaac.policy.lerobot.helpers import RemotePolicyConfig, TimedObservation, TimedAction  # noqa: E402
from leisaac.utils.constant import XTRAINER_DUAL_JOINT_NAMES  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ACTION_DIM = 16
IMG_HEIGHT = 480
IMG_WIDTH = 640
CAMERA_KEYS = ("top", "left_wrist", "right_wrist")
CHUNK_SIZE = 2 * 1024 * 1024  # 2 MB — must match server/utils


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_observation(step: int) -> TimedObservation:
    """Build a ``TimedObservation`` with random images and joint positions."""
    raw_obs: dict[str, Any] = {}

    # Random camera images
    for cam_key in CAMERA_KEYS:
        raw_obs[cam_key] = np.random.randint(
            0, 256, (IMG_HEIGHT, IMG_WIDTH, 3), dtype=np.uint8
        )

    # Random joint positions (small values to stay within typical limits)
    for name in XTRAINER_DUAL_JOINT_NAMES:
        raw_obs[f"{name}.pos"] = float(np.random.uniform(-1.0, 1.0))

    raw_obs["task"] = "test_pick_and_place"

    return TimedObservation(
        timestamp=time.time(),
        observation=raw_obs,
        timestep=step,
    )


def _make_policy_config() -> RemotePolicyConfig:
    """Create a minimal ``RemotePolicyConfig`` for XTrainer dual arm."""
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (ACTION_DIM,),
            "names": [f"{n}.pos" for n in XTRAINER_DUAL_JOINT_NAMES],
        },
    }
    for cam_key in CAMERA_KEYS:
        features[f"observation.images.{cam_key}"] = {
            "dtype": "image",
            "shape": (IMG_HEIGHT, IMG_WIDTH, 3),
            "names": ["height", "width", "channels"],
        }

    return RemotePolicyConfig(
        policy_type="act",
        pretrained_name_or_path="",
        lerobot_features=features,
        actions_per_chunk=16,
        device="cuda",
    )


def _send_bytes_in_chunks(data: bytes):
    """Yield ``Observation`` messages in chunks, mirroring ``send_bytes_in_chunks``."""
    buf = io.BytesIO(data)
    buf.seek(0, io.SEEK_END)
    total = buf.tell()
    buf.seek(0)

    sent = 0
    while sent < total:
        if sent + CHUNK_SIZE >= total:
            state = services_pb2.TransferState.TRANSFER_END
        elif sent == 0:
            state = services_pb2.TransferState.TRANSFER_BEGIN
        else:
            state = services_pb2.TransferState.TRANSFER_MIDDLE

        chunk = buf.read(min(CHUNK_SIZE, total - sent))
        yield services_pb2.Observation(transfer_state=state, data=chunk)
        sent += len(chunk)


# ---------------------------------------------------------------------------
# Test runner
# ---------------------------------------------------------------------------

class TestResult:
    def __init__(self, name: str) -> None:
        self.name = name
        self.passed: bool = False
        self.latency_ms: float = 0.0
        self.detail: str = ""


def run_single_test(
    stub: services_pb2_grpc.AsyncInferenceStub,
    step: int,
) -> TestResult:
    """Send one observation, retrieve the action chunk, and validate it."""
    result = TestResult(f"test_step_{step}")

    # ---- SendObservations ------------------------------------------------
    obs = _make_mock_observation(step)
    obs_bytes = pickle.dumps(obs)  # nosec B403
    t0 = time.perf_counter()
    stub.SendObservations(_send_bytes_in_chunks(obs_bytes))

    # ---- GetActions ------------------------------------------------------
    resp: services_pb2.Actions = stub.GetActions(services_pb2.Empty())
    t1 = time.perf_counter()
    result.latency_ms = (t1 - t0) * 1000.0

    # ---- Validate --------------------------------------------------------
    if len(resp.data) == 0:
        result.detail = "Server returned empty bytes — no action chunk available"
        return result

    try:
        action_list = pickle.loads(resp.data)  # nosec B301
    except Exception as exc:
        result.detail = f"Failed to unpickle action chunk: {exc}"
        return result

    # Server returns list[TimedAction] — same format as LeRobotServicePolicyClient expects
    if not isinstance(action_list, list) or len(action_list) == 0:
        result.detail = f"Expected non-empty list, got {type(action_list).__name__}"
        return result

    if not isinstance(action_list[0], TimedAction):
        result.detail = f"Expected TimedAction elements, got {type(action_list[0]).__name__}"
        return result

    # Reconstruct the full action array the same way the client does
    try:
        action_tensors = [ta.get_action()[None, :] for ta in action_list]
        concat_action = torch.cat(action_tensors, dim=0).cpu().numpy()  # (horizon, action_dim)
    except Exception as exc:
        result.detail = f"Failed to reconstruct action array: {exc}"
        return result

    if concat_action.ndim != 2 or concat_action.shape[1] != ACTION_DIM:
        result.detail = f"Unexpected shape: {concat_action.shape}, expected (*, {ACTION_DIM})"
        return result

    # Joint limits check — relaxed bounds (typical robot joint range)
    if np.any(np.abs(concat_action) > 10.0):
        outliers = int(np.sum(np.abs(concat_action) > 10.0))
        result.detail = f"{outliers} values exceed [-10, 10] range"
        return result

    result.passed = True
    result.detail = f"shape={concat_action.shape}, range=[{concat_action.min():.3f}, {concat_action.max():.3f}]"
    return result


def run_tests(host: str, port: int, num_tests: int) -> None:
    """Connect to the server and run *num_tests* round-trip tests."""
    addr = f"{host}:{port}"
    print(f"Connecting to {addr} ...")

    channel = grpc.insecure_channel(addr, grpc_channel_options())

    # Wait for the channel to be ready
    try:
        grpc.channel_ready_future(channel).result(timeout=10)
    except grpc.FutureTimeoutError:
        print(f"ERROR: Could not connect to {addr} within 10 s")
        sys.exit(1)

    stub = services_pb2_grpc.AsyncInferenceStub(channel)

    # ---- Step 1: Ready ---------------------------------------------------
    print("[1/4] Ready() ... ", end="", flush=True)
    t0 = time.perf_counter()
    stub.Ready(services_pb2.Empty())
    print(f"OK ({(time.perf_counter() - t0) * 1000:.1f} ms)")

    # ---- Step 2: SendPolicyInstructions ----------------------------------
    print("[2/4] SendPolicyInstructions() ... ", end="", flush=True)
    config = _make_policy_config()
    config_bytes = pickle.dumps(config)  # nosec B403
    t0 = time.perf_counter()
    stub.SendPolicyInstructions(services_pb2.PolicySetup(data=config_bytes))
    print(f"OK ({(time.perf_counter() - t0) * 1000:.1f} ms)")

    # ---- Step 3 & 4: SendObservations + GetActions × num_tests -----------
    results: List[TestResult] = []
    print(f"[3/4] Running {num_tests} observation→action round-trips ...")
    for i in range(num_tests):
        result = run_single_test(stub, step=i + 1)
        results.append(result)
        status = "PASS" if result.passed else "FAIL"
        print(f"  [{status}] {result.name}  {result.latency_ms:.1f} ms  {result.detail}")

    # ---- Summary ---------------------------------------------------------
    print("\n" + "=" * 60)
    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed
    latencies = [r.latency_ms for r in results]

    print(f"Results: {passed} passed, {failed} failed out of {num_tests}")

    if latencies:
        print(f"Latency (ms):"
              f"  min={min(latencies):.1f}"
              f"  max={max(latencies):.1f}"
              f"  mean={statistics.mean(latencies):.1f}"
              f"  median={statistics.median(latencies):.1f}")
        if len(latencies) > 1:
            print(f"  stdev={statistics.stdev(latencies):.1f}")

    print("=" * 60)

    channel.close()
    sys.exit(0 if failed == 0 else 1)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test client for AsyncInference gRPC server")
    parser.add_argument("--host", type=str, default="localhost", help="Server host (default: localhost)")
    parser.add_argument("--port", type=int, default=5555, help="Server port (default: 5555)")
    parser.add_argument("--num_tests", type=int, default=5, help="Number of round-trip tests (default: 5)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_tests(host=args.host, port=args.port, num_tests=args.num_tests)


if __name__ == "__main__":
    main()
