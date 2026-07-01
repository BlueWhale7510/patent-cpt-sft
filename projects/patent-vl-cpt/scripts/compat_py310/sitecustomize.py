"""Small runtime compatibility shims for Python 3.10.

This project uses a recent LlamaFactory checkout whose metadata requires
Python 3.11. The training environment currently stays on Python 3.10 to avoid
rebuilding a populated conda env. Python 3.10 can parse the code, but it lacks
enum.StrEnum. Adding this shim to PYTHONPATH lets the training entrypoint run
without changing the global environment.
"""

from __future__ import annotations

import enum
import typing

try:
    import typing_extensions
except ImportError:  # pragma: no cover
    typing_extensions = None


if not hasattr(enum, "StrEnum"):

    class StrEnum(str, enum.Enum):
        def __str__(self) -> str:
            return str(self.value)

    enum.StrEnum = StrEnum

if typing_extensions is not None:
    for name in ["NotRequired", "Required", "Self", "TypeAlias", "TypeGuard"]:
        if not hasattr(typing, name) and hasattr(typing_extensions, name):
            setattr(typing, name, getattr(typing_extensions, name))
