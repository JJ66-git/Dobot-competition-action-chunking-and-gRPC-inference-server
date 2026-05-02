from __future__ import annotations

from typing import List, Literal

import numpy as np


class ActionChunker:
    """Sliding-window chunker that splits a trajectory into fixed-size action chunks."""

    ACTION_DIM: int = 16
    DEFAULT_ACTION_HORIZON: int = 16

    def __init__(self, horizon: int = DEFAULT_ACTION_HORIZON) -> None:
        self._horizon = horizon
        self._trajectory: np.ndarray | None = None
        self._chunks: List[np.ndarray] = []
        self._index: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_trajectory(self, trajectory: np.ndarray) -> None:
        """Load a full trajectory and pre-compute chunks.

        Args:
            trajectory: Shape ``(T, ACTION_DIM)``.
        """
        if trajectory.ndim != 2 or trajectory.shape[1] != self.ACTION_DIM:
            raise ValueError(
                f"Expected trajectory shape (T, {self.ACTION_DIM}), got {trajectory.shape}"
            )
        self._trajectory = trajectory
        self._chunks = self._make_chunks(trajectory, self._horizon)
        self._index = 0

    def get_next_chunk(self) -> np.ndarray:
        """Return the next action chunk, shape ``(horizon, ACTION_DIM)``.

        Raises:
            StopIteration: If no more chunks are available.
        """
        if not self.has_more():
            raise StopIteration("No more action chunks available.")
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk

    def has_more(self) -> bool:
        """Return ``True`` if there are undelivered chunks."""
        return self._index < len(self._chunks)

    def reset(self) -> None:
        """Reset the chunk iterator to the beginning."""
        self._index = 0

    def get_total_chunks(self) -> int:
        """Return the total number of chunks for the loaded trajectory."""
        return len(self._chunks)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _make_chunks(trajectory: np.ndarray, horizon: int) -> List[np.ndarray]:
        """Split *trajectory* into fixed-size windows, padding the last one."""
        total_frames = trajectory.shape[0]
        chunks: List[np.ndarray] = []
        for start in range(0, total_frames, horizon):
            chunk = trajectory[start : start + horizon]
            if len(chunk) < horizon:
                pad = np.repeat(chunk[-1:], horizon - len(chunk), axis=0)
                chunk = np.concatenate([chunk, pad], axis=0)
            chunks.append(chunk)
        return chunks


class ActionSharder:
    """Advanced trajectory sharding with overlap and adaptive strategies."""

    ACTION_DIM: int = 16
    DEFAULT_HORIZON: int = 16

    def __init__(
        self,
        horizon: int = DEFAULT_HORIZON,
        overlap_ratio: float = 0.0,
    ) -> None:
        if not 0.0 <= overlap_ratio < 1.0:
            raise ValueError("overlap_ratio must be in [0.0, 1.0).")
        self._horizon = horizon
        self._overlap_ratio = overlap_ratio

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def shard_trajectory(
        self,
        trajectory: np.ndarray,
        strategy: Literal["fixed", "overlap", "adaptive"] = "fixed",
    ) -> List[np.ndarray]:
        """Shard a trajectory using the chosen strategy.

        Args:
            trajectory: Shape ``(T, ACTION_DIM)``.
            strategy: One of ``'fixed'``, ``'overlap'``, or ``'adaptive'``.

        Returns:
            List of action chunks, each shape ``(horizon, ACTION_DIM)``.
        """
        if trajectory.ndim != 2 or trajectory.shape[1] != self.ACTION_DIM:
            raise ValueError(
                f"Expected trajectory shape (T, {self.ACTION_DIM}), got {trajectory.shape}"
            )

        if strategy == "fixed":
            return ActionChunker._make_chunks(trajectory, self._horizon)
        if strategy == "overlap":
            return self._overlap_chunks(trajectory)
        if strategy == "adaptive":
            return self._adaptive_chunks(trajectory)
        raise ValueError(f"Unknown strategy: {strategy!r}")

    # ------------------------------------------------------------------
    # Strategy implementations
    # ------------------------------------------------------------------

    def _overlap_chunks(self, trajectory: np.ndarray) -> List[np.ndarray]:
        """Fixed-size windows with configurable overlap."""
        horizon = self._horizon
        step = max(1, int(horizon * (1.0 - self._overlap_ratio)))
        total_frames = trajectory.shape[0]
        chunks: List[np.ndarray] = []
        for start in range(0, total_frames, step):
            chunk = trajectory[start : start + horizon]
            if len(chunk) < horizon:
                pad = np.repeat(chunk[-1:], horizon - len(chunk), axis=0)
                chunk = np.concatenate([chunk, pad], axis=0)
            chunks.append(chunk)
        return chunks

    def _adaptive_chunks(self, trajectory: np.ndarray) -> List[np.ndarray]:
        """Dynamically adjust window size based on action rate-of-change.

        High-change regions get shorter windows for finer control;
        low-change regions get longer windows for smoother playback.
        """
        total_frames = trajectory.shape[0]
        if total_frames == 0:
            return []

        # Per-frame L2 rate-of-change (first frame gets 0).
        diffs = np.linalg.norm(np.diff(trajectory, axis=0, prepend=trajectory[:1]), axis=1)

        # Normalise to [0, 1] to avoid scale dependence.
        max_diff = diffs.max()
        if max_diff > 0:
            diffs = diffs / max_diff

        # Map rate-of-change to window size: high change → short window.
        min_win = max(4, self._horizon // 4)
        max_win = self._horizon * 2
        window_sizes = np.clip(
            (1.0 - diffs) * (max_win - min_win) + min_win, min_win, max_win
        ).astype(int)

        chunks: List[np.ndarray] = []
        idx = 0
        while idx < total_frames:
            win = int(window_sizes[idx])
            chunk = trajectory[idx : idx + win]
            if len(chunk) < self._horizon:
                pad = np.repeat(chunk[-1:], self._horizon - len(chunk), axis=0)
                chunk = np.concatenate([chunk, pad], axis=0)
            elif len(chunk) > self._horizon:
                chunk = chunk[: self._horizon]
            chunks.append(chunk)
            idx += win
        return chunks
