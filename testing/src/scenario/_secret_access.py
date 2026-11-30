# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

"""Secrets that exist in the model but that the dispatching unit can't read.

In Juju, reading a secret that doesn't exist fails with "not found", which
ops raises as :class:`ops.SecretNotFoundError`. Reading one that exists but
hasn't been granted to the unit's application fails with "permission
denied", which ops raises as a plain :class:`ops.ModelError`. A unit's
:class:`~ops.testing.State` only has the secrets it can read, so
:class:`~ops.testing.Juju` sets the IDs of the others here for the length of
a dispatch, and the mock backend tells the two apart.
"""

from __future__ import annotations

import contextlib
from collections.abc import Collection, Generator

_unreadable: frozenset[str] = frozenset()


def _canonical(secret_id: str) -> str:
    # Secret IDs may or may not carry the "secret:" prefix, and may carry a model UUID.
    return secret_id.split('/')[-1].removeprefix('secret:')


@contextlib.contextmanager
def unreadable(secret_ids: Collection[str]) -> Generator[None]:
    """For the duration, the secrets with these IDs exist but can't be read."""
    global _unreadable
    saved = _unreadable
    _unreadable = frozenset(_canonical(s) for s in secret_ids)
    try:
        yield
    finally:
        _unreadable = saved


def current() -> list[str]:
    """The IDs set by :func:`unreadable`, to pass to a worker process."""
    return sorted(_unreadable)


def is_unreadable(secret_id: str) -> bool:
    return _canonical(secret_id) in _unreadable
