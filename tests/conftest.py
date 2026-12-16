"""Pytest configuration and DG-01 anti-mock guard for code-inspector V3.

DG-01 check on WSL2 ext4 (/home/tinyadie/repos/code-inspector):
Run `grep -rn "unittest.mock" tests/` before locking POISON_UNITTEST_MOCK = True.
Replace any legacy unittest.mock usage with explicit in-memory Protocol fakes.
"""

import importlib.abc
import importlib.machinery
import sys
from collections.abc import Sequence
from types import ModuleType

import pytest

POISON_UNITTEST_MOCK = True


class _BlockUnittestMockFinder(importlib.abc.MetaPathFinder):
    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname == "unittest.mock" or fullname.startswith("unittest.mock."):
            raise ImportError(
                "unittest.mock is banned in code-inspector tests; "
                "use explicit in-memory Protocol fakes instead."
            )
        return None


def pytest_configure(config: pytest.Config) -> None:
    _ = config
    if not POISON_UNITTEST_MOCK:
        return
    already_installed = any(
        isinstance(finder, _BlockUnittestMockFinder) for finder in sys.meta_path
    )
    if not already_installed:
        sys.meta_path.insert(0, _BlockUnittestMockFinder())
