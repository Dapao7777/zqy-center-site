"""Deterministic environment fingerprinting and seed controls."""

from __future__ import annotations

import os
import platform
import random
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class EnvironmentFingerprint:
    timestamp_utc: str
    seed: int
    python_version: str
    platform: str
    git_commit: Optional[str]
    torch_version: Optional[str]
    cuda_version: Optional[str]
    cuda_available: bool
    cublas_workspace_config: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _git_head() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        return out.strip() or None
    except Exception:
        return None


def apply_deterministic_seed(seed: int = 42) -> None:
    """Apply deterministic seed across stdlib and optional NumPy/PyTorch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def capture_environment(seed: int = 42) -> EnvironmentFingerprint:
    """Capture runtime versions, determinism flags, and git commit."""
    torch_ver: Optional[str] = None
    cuda_ver: Optional[str] = None
    cuda_ok = False
    try:
        import torch  # type: ignore

        torch_ver = str(torch.__version__)
        cuda_ver = str(torch.version.cuda) if torch.version.cuda else None
        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        pass

    return EnvironmentFingerprint(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        seed=seed,
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        git_commit=_git_head(),
        torch_version=torch_ver,
        cuda_version=cuda_ver,
        cuda_available=cuda_ok,
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    )
