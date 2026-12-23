"""PyTorch CUDA allocator peak-memory telemetry with graceful CPU fallback."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

MIB = 1024.0 * 1024.0


@dataclass(frozen=True)
class MemorySnapshot:
    label: str
    device: str
    allocated_peak_mib: Optional[float]
    reserved_peak_mib: Optional[float]
    allocated_current_mib: Optional[float]
    cuda_active: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def reset_cuda_peak_stats(device: Optional[int] = None) -> bool:
    """Reset PyTorch peak memory statistics if CUDA is initialized."""
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available():
            return False
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        return True
    except Exception:
        return False


def collect_memory_snapshot(
    label: str = "step",
    device: Optional[int] = None,
) -> MemorySnapshot:
    """Collect PyTorch allocated-peak vs reserved-peak telemetry in MiB.

    Follows the strict convention of reporting PyTorch allocated peak separately
    from caching-allocator reserved peak so checkpoint savings and input
    rematerialization deltas are not conflated.
    """
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            idx = torch.cuda.current_device() if device is None else device
            torch.cuda.synchronize(idx)
            return MemorySnapshot(
                label=label,
                device=f"cuda:{idx}",
                allocated_peak_mib=round(torch.cuda.max_memory_allocated(idx) / MIB, 2),
                reserved_peak_mib=round(torch.cuda.max_memory_reserved(idx) / MIB, 2),
                allocated_current_mib=round(torch.cuda.memory_allocated(idx) / MIB, 2),
                cuda_active=True,
            )
    except Exception:
        pass

    return MemorySnapshot(
        label=label,
        device="cpu",
        allocated_peak_mib=None,
        reserved_peak_mib=None,
        allocated_current_mib=None,
        cuda_active=False,
    )
