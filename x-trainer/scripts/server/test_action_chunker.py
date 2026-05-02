"""Unit tests for the ActionChunker and ActionSharder modules."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Import action_chunker directly (avoids pulling in torch via __init__.py)
# ---------------------------------------------------------------------------
_SERVER_DIR = Path(__file__).resolve().parent
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))

from action_chunker import ActionChunker, ActionSharder  # noqa: E402

ACTION_DIM = 16
HORIZON = 16


class TestActionChunker(unittest.TestCase):
    """Tests for the basic sliding-window chunker."""

    # ---- basic chunking --------------------------------------------------

    def test_basic_chunking(self) -> None:
        """(48, 16) with horizon=16 → 3 chunks."""
        traj = np.random.randn(48, ACTION_DIM).astype(np.float32)
        chunker = ActionChunker(horizon=HORIZON)
        chunker.load_trajectory(traj)
        self.assertEqual(chunker.get_total_chunks(), 3)

    def test_chunk_size(self) -> None:
        """Every chunk should have shape (horizon, ACTION_DIM)."""
        traj = np.random.randn(48, ACTION_DIM).astype(np.float32)
        chunker = ActionChunker(horizon=HORIZON)
        chunker.load_trajectory(traj)
        while chunker.has_more():
            chunk = chunker.get_next_chunk()
            self.assertEqual(chunk.shape, (HORIZON, ACTION_DIM))

    def test_padding(self) -> None:
        """(10, 16) with horizon=16 → 1 chunk padded to (16, 16)."""
        traj = np.random.randn(10, ACTION_DIM).astype(np.float32)
        chunker = ActionChunker(horizon=HORIZON)
        chunker.load_trajectory(traj)
        self.assertEqual(chunker.get_total_chunks(), 1)
        chunk = chunker.get_next_chunk()
        self.assertEqual(chunk.shape, (HORIZON, ACTION_DIM))
        # Padded rows should equal the last real row, repeated
        np.testing.assert_array_equal(chunk[10:], np.tile(traj[-1:], (6, 1)))

    # ---- boundary cases --------------------------------------------------

    def test_exact_horizon(self) -> None:
        """Trajectory length exactly equals horizon → 1 chunk, no padding."""
        traj = np.random.randn(HORIZON, ACTION_DIM).astype(np.float32)
        chunker = ActionChunker(horizon=HORIZON)
        chunker.load_trajectory(traj)
        self.assertEqual(chunker.get_total_chunks(), 1)
        chunk = chunker.get_next_chunk()
        np.testing.assert_array_equal(chunk, traj)

    def test_one_more_than_horizon(self) -> None:
        """Trajectory length = horizon + 1 → 2 chunks, second is padded."""
        traj = np.random.randn(HORIZON + 1, ACTION_DIM).astype(np.float32)
        chunker = ActionChunker(horizon=HORIZON)
        chunker.load_trajectory(traj)
        self.assertEqual(chunker.get_total_chunks(), 2)

        first = chunker.get_next_chunk()
        np.testing.assert_array_equal(first, traj[:HORIZON])

        second = chunker.get_next_chunk()
        self.assertEqual(second.shape, (HORIZON, ACTION_DIM))
        # Only the first row of the second chunk is real data
        np.testing.assert_array_equal(second[0], traj[HORIZON])
        # Rows 1..15 are padding (repeat of the last real row)
        np.testing.assert_array_equal(second[1:], np.tile(traj[HORIZON:], (HORIZON - 1, 1)))

    def test_reset(self) -> None:
        """After reset(), get_next_chunk() should start from the beginning."""
        traj = np.random.randn(48, ACTION_DIM).astype(np.float32)
        chunker = ActionChunker(horizon=HORIZON)
        chunker.load_trajectory(traj)

        first_pass = []
        while chunker.has_more():
            first_pass.append(chunker.get_next_chunk().copy())

        chunker.reset()

        second_pass = []
        while chunker.has_more():
            second_pass.append(chunker.get_next_chunk().copy())

        self.assertEqual(len(first_pass), len(second_pass))
        for a, b in zip(first_pass, second_pass):
            np.testing.assert_array_equal(a, b)

    # ---- error handling --------------------------------------------------

    def test_wrong_dim_raises(self) -> None:
        """Loading a trajectory with wrong action dim should raise ValueError."""
        chunker = ActionChunker(horizon=HORIZON)
        with self.assertRaises(ValueError):
            chunker.load_trajectory(np.zeros((10, 8)))

    def test_get_next_chunk_when_empty_raises(self) -> None:
        """get_next_chunk() on exhausted iterator should raise StopIteration."""
        traj = np.random.randn(HORIZON, ACTION_DIM).astype(np.float32)
        chunker = ActionChunker(horizon=HORIZON)
        chunker.load_trajectory(traj)
        chunker.get_next_chunk()
        with self.assertRaises(StopIteration):
            chunker.get_next_chunk()


class TestActionSharder(unittest.TestCase):
    """Tests for the advanced sharding strategies."""

    def test_overlap_sharding(self) -> None:
        """Overlap sharding should produce more chunks than fixed sharding."""
        traj = np.random.randn(48, ACTION_DIM).astype(np.float32)
        sharder = ActionSharder(horizon=HORIZON, overlap_ratio=0.5)

        fixed_chunks = sharder.shard_trajectory(traj, strategy="fixed")
        overlap_chunks = sharder.shard_trajectory(traj, strategy="overlap")

        self.assertGreater(len(overlap_chunks), len(fixed_chunks))
        # All chunks should have correct shape
        for chunk in overlap_chunks:
            self.assertEqual(chunk.shape, (HORIZON, ACTION_DIM))

    def test_adaptive_sharding(self) -> None:
        """Adaptive sharding should use shorter windows in high-change regions."""
        # Build a trajectory: flat for 32 frames, then rapid changes for 16
        flat = np.zeros((32, ACTION_DIM), dtype=np.float32)
        spike = np.cumsum(np.ones((16, ACTION_DIM), dtype=np.float32) * 5.0, axis=0)
        traj = np.concatenate([flat, spike], axis=0)

        sharder = ActionSharder(horizon=HORIZON)
        chunks = sharder.shard_trajectory(traj, strategy="adaptive")

        # Should produce at least 2 chunks (flat region gets a large window,
        # spike region gets a smaller one)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertEqual(chunk.shape, (HORIZON, ACTION_DIM))

    def test_empty_trajectory(self) -> None:
        """Empty trajectory should return empty list for all strategies."""
        sharder = ActionSharder(horizon=HORIZON)
        empty = np.zeros((0, ACTION_DIM), dtype=np.float32)

        for strategy in ("fixed", "overlap", "adaptive"):
            with self.subTest(strategy=strategy):
                chunks = sharder.shard_trajectory(empty, strategy=strategy)
                self.assertEqual(len(chunks), 0)

    def test_single_frame(self) -> None:
        """Single-frame trajectory → 1 chunk, fully padded with that frame."""
        traj = np.random.randn(1, ACTION_DIM).astype(np.float32)
        sharder = ActionSharder(horizon=HORIZON)

        for strategy in ("fixed", "overlap", "adaptive"):
            with self.subTest(strategy=strategy):
                chunks = sharder.shard_trajectory(traj, strategy=strategy)
                self.assertGreaterEqual(len(chunks), 1)
                for chunk in chunks:
                    self.assertEqual(chunk.shape, (HORIZON, ACTION_DIM))
                    # Every row should be the single frame repeated
                    np.testing.assert_array_equal(chunk[0], traj[0])

    # ---- overlap edge cases ----------------------------------------------

    def test_overlap_ratio_zero_matches_fixed(self) -> None:
        """overlap_ratio=0.0 should produce the same result as 'fixed'."""
        traj = np.random.randn(48, ACTION_DIM).astype(np.float32)
        sharder = ActionSharder(horizon=HORIZON, overlap_ratio=0.0)

        fixed = sharder.shard_trajectory(traj, strategy="fixed")
        overlap = sharder.shard_trajectory(traj, strategy="overlap")

        self.assertEqual(len(fixed), len(overlap))
        for a, b in zip(fixed, overlap):
            np.testing.assert_array_equal(a, b)

    def test_invalid_overlap_ratio_raises(self) -> None:
        """overlap_ratio outside [0, 1) should raise ValueError."""
        with self.assertRaises(ValueError):
            ActionSharder(horizon=HORIZON, overlap_ratio=1.0)
        with self.assertRaises(ValueError):
            ActionSharder(horizon=HORIZON, overlap_ratio=-0.1)

    def test_invalid_strategy_raises(self) -> None:
        """Unknown strategy name should raise ValueError."""
        traj = np.random.randn(16, ACTION_DIM).astype(np.float32)
        sharder = ActionSharder(horizon=HORIZON)
        with self.assertRaises(ValueError):
            sharder.shard_trajectory(traj, strategy="unknown")

    # ---- validation of all output shapes ---------------------------------

    def test_all_strategies_output_correct_shape(self) -> None:
        """Every strategy should return (horizon, ACTION_DIM) chunks."""
        traj = np.random.randn(50, ACTION_DIM).astype(np.float32)
        sharder = ActionSharder(horizon=HORIZON, overlap_ratio=0.3)

        for strategy in ("fixed", "overlap", "adaptive"):
            with self.subTest(strategy=strategy):
                chunks = sharder.shard_trajectory(traj, strategy=strategy)
                self.assertGreater(len(chunks), 0)
                for i, chunk in enumerate(chunks):
                    self.assertEqual(
                        chunk.shape, (HORIZON, ACTION_DIM),
                        f"{strategy} chunk {i} has wrong shape",
                    )


if __name__ == "__main__":
    unittest.main()
