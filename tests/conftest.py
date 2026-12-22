"""Shared pytest setup.

Git hooks export repository-local ``GIT_*`` variables (notably ``GIT_DIR``
and ``GIT_WORK_TREE``) to the processes they run. Tests that create temporary
repositories must not inherit those variables, or their ``git`` commands act
on the developer's checkout instead of the temporary repository. Clear them
for every test so the suite behaves the same inside and outside a hook.
"""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _isolate_git_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in tuple(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name, raising=False)
