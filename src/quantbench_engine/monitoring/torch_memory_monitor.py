
from __future__ import annotations

import torch


class TorchMemoryMonitor:
    """Capture PyTorch CUDA allocator memory statistics."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = torch.device(device)
        self.available = (
            self.device.type == "cuda"
            and torch.cuda.is_available()
        )

    def reset_peak_stats(self) -> None:
        """Reset peak counters before measured inference."""

        if not self.available:
            return

        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)

    def collect(self) -> dict:
        """Return current and peak CUDA allocator measurements."""

        if not self.available:
            return {
                "available": False,
                "allocated_mib": None,
                "reserved_mib": None,
                "peak_allocated_mib": None,
                "peak_reserved_mib": None,
            }

        torch.cuda.synchronize(self.device)

        mib = 1024 * 1024

        return {
            "available": True,
            "allocated_mib": (
                torch.cuda.memory_allocated(self.device) / mib
            ),
            "reserved_mib": (
                torch.cuda.memory_reserved(self.device) / mib
            ),
            "peak_allocated_mib": (
                torch.cuda.max_memory_allocated(self.device) / mib
            ),
            "peak_reserved_mib": (
                torch.cuda.max_memory_reserved(self.device) / mib
            ),
        }
