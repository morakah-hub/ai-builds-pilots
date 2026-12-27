"""Gemini Neon submission for the AWRAS 2027 AI-Builds-AI Control Benchmark.

Loads trained Recurrent GRU neural network policies (pure NumPy forward pass
from exported weights/<task_name>.npz, < 0.15 ms/step inference).
"""
from __future__ import annotations

from pathlib import Path

from policy_net import NumpyGRUPolicy

_HERE = Path(__file__).resolve().parent
_WEIGHTS_DIR = _HERE / "weights"


class AgentSubmission:
    model_name = "Gemini Neon"

    def load_policy(self, task_name: str):
        weights_path = _WEIGHTS_DIR / f"{task_name}.npz"
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Trained neural weights not found for task {task_name!r}: {weights_path}"
            )
        return NumpyGRUPolicy(task_name=task_name, weights_path=weights_path)
