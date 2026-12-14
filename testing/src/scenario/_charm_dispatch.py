# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

"""What running a charm needs, both in the test process and in a worker."""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import os
import pathlib
import runpy
import sys
import traceback
import types
import unittest.mock
from collections.abc import Generator, Mapping

import ops

from . import _runtime
from . import state as _state

#: The alphabet of a Juju secret ID: an xid, 20 characters of base32hex.
_XID_ALPHABET = '0123456789abcdefghijklmnopqrstuv'


@contextlib.contextmanager
def secret_ids(seed: str | None) -> Generator[None]:
    """Make the IDs of secrets created inside the block depend only on ``seed``.

    Scenario gives a new secret a random ID. Under ``Juju`` that would make
    the final ``State`` differ from run to run, so each dispatch passes a
    seed, and the n-th secret it creates gets an ID derived from the seed and
    n. ``None`` leaves the IDs random.
    """
    if seed is None:
        yield
        return
    count = 0

    def generate() -> str:
        nonlocal count
        digest = hashlib.sha256(f'{seed}/{count}'.encode()).digest()
        count += 1
        value = int.from_bytes(digest[:13], 'big')
        chars: list[str] = []
        for _ in range(20):
            value, index = divmod(value, len(_XID_ALPHABET))
            chars.append(_XID_ALPHABET[index])
        return f'secret:{"".join(chars)}'

    with unittest.mock.patch.object(_state, '_generate_secret_id', generate):
        yield


@contextlib.contextmanager
def consistency_checks_skipped(skip: bool) -> Generator[None]:
    """Skip ``Context``'s consistency checks for one dispatch, if ``skip``.

    :meth:`Juju.run` validates the parameters itself, against the schema Juju
    builds. ``Context``'s checker rejects any parameter the action doesn't
    declare, which Juju 3 accepts unless the action sets
    ``additionalProperties: false``.
    """
    if not skip or os.environ.get('SCENARIO_SKIP_CONSISTENCY_CHECKS'):
        yield
        return
    os.environ['SCENARIO_SKIP_CONSISTENCY_CHECKS'] = '1'
    try:
        yield
    finally:
        del os.environ['SCENARIO_SKIP_CONSISTENCY_CHECKS']


def load_charm_type(charm_source: pathlib.Path, module_name: str = 'charm') -> type[ops.CharmBase]:
    """Import the charm module and return its CharmBase subclass.

    Adds ``charm_source/src`` and ``charm_source/lib`` to ``sys.path`` so that
    the charm's own source files and bundled charm libraries are importable.

    Args:
        charm_source: Path to the charm repository root.
        module_name: The name to import ``src/charm.py`` under. The worker
            runs one charm, so it uses ``charm``. Several charms loaded into
            one process each need their own name, and are loaded from the
            file rather than found on ``sys.path``.

    Returns:
        The charm class (a :class:`ops.CharmBase` subclass).

    Raises:
        RuntimeError: if zero or more than one charm class is found.
    """
    module = _import_charm_module(charm_source, module_name)
    return _only_charm_type(module, charm_source)


def dispatched_charm_type(
    charm_source: pathlib.Path, module_name: str = 'charm'
) -> type[ops.CharmBase] | None:
    """The charm class Juju would run, or ``None`` if it would run none.

    Juju runs ``src/charm.py`` as a script for every hook (``dispatch`` execs
    it), so the charm runs only if the script calls ``ops.main``, and it is
    the class passed to ``ops.main`` that runs. This imports the module as
    :func:`load_charm_type` does, then runs the file again as ``__main__``
    with ``ops.main`` replaced, to see which class it is given, stopping at
    that call. A charm whose script never calls ``ops.main`` (an
    ``if __name__ == '__main__':`` block that does something else, or none
    at all) gets ``None``: on Juju, every hook would run without running any
    of the charm's code.

    Raises:
        RuntimeError: if the script calls ``ops.main`` with something that
            isn't a charm class.
        CharmScriptError: if the script itself raises, an import error
            included, with what it raised as the cause.
    """
    try:
        module = _import_charm_module(charm_source, module_name)
        called = _ops_main_target(charm_source / 'src' / 'charm.py')
    except Exception as e:
        raise CharmScriptError(f'{charm_source}/src/charm.py raised {e!r}.') from e
    if called is _NOT_CALLED:
        return None
    if not (isinstance(called, type) and issubclass(called, ops.CharmBase)):
        raise RuntimeError(
            f'{charm_source}/src/charm.py calls ops.main with {called!r}, not a charm class.'
        )
    if called.__module__ != '__main__':
        # Imported from another module, so the same class the import found.
        return called
    # Defined in charm.py itself: the class of that name in the imported module.
    found: object = module
    for part in called.__qualname__.split('.'):
        found = getattr(found, part, None)
    if isinstance(found, type) and issubclass(found, ops.CharmBase):
        return found
    return called


class CharmScriptError(Exception):
    """The charm's own script raised while it was being loaded, as Juju would run it.

    On Juju that's a failed hook, so the cause goes to the unit as one.
    """


class _OpsMainCalled(BaseException):
    """Stops the script at its ``ops.main`` call.

    A ``BaseException``, so that the script's own ``except Exception`` doesn't catch it.
    """

    def __init__(self, charm_class: object):
        super().__init__()
        self.charm_class = charm_class


_NOT_CALLED = object()


def _ops_main_target(script: pathlib.Path) -> object:
    """What the script passes to ``ops.main`` when run as ``__main__``, or ``_NOT_CALLED``.

    ``ops.main(...)``, the legacy ``ops.main.main(...)`` and
    ``from ops.main import main`` all end in ``ops._main.main``, so that is
    the one replaced.
    """
    from ops import _main

    def record(charm_class: object, *args: object, **kwargs: object) -> None:
        raise _OpsMainCalled(charm_class)

    with unittest.mock.patch.object(_main, 'main', record):
        try:
            runpy.run_path(str(script), run_name='__main__')
        except _OpsMainCalled as e:
            return e.charm_class
    return _NOT_CALLED


def _import_charm_module(charm_source: pathlib.Path, module_name: str) -> types.ModuleType:
    sources = [str(charm_source / 'src'), str(charm_source / 'lib')]
    for entry in sources:
        if pathlib.Path(entry).exists() and entry not in sys.path:
            sys.path.insert(0, entry)

    if module_name == 'charm':
        return importlib.import_module('charm')
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, charm_source / 'src' / 'charm.py')
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load {charm_source}/src/charm.py.')
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        # As the import system does, so that a later import runs it again.
        del sys.modules[module_name]
        raise
    return module


def _only_charm_type(module: types.ModuleType, charm_source: pathlib.Path) -> type[ops.CharmBase]:
    charm_types = [
        t
        for t in module.__dict__.values()
        if isinstance(t, type) and issubclass(t, ops.CharmBase) and t is not ops.CharmBase
    ]
    if not charm_types:
        raise RuntimeError(f'No CharmBase subclass found in {charm_source}/src/charm.py.')
    if len(charm_types) > 1:
        raise RuntimeError(
            f'Multiple CharmBase subclasses found in {charm_source}/src/charm.py: '
            f'{[t.__name__ for t in charm_types]}. '
            'Exactly one is required.'
        )
    return charm_types[0]


def charm_exception(error: BaseException) -> BaseException:
    """The exception to report for a charm that raised.

    That's the charm's own exception if ``SCENARIO_BARE_CHARM_ERRORS`` is set,
    and otherwise the ``UncaughtCharmError`` that wraps it, as ``Context.run``
    would raise.
    """
    return (error.__cause__ or error) if _runtime._bare_charm_errors() else error


def charm_traceback(error: BaseException) -> str:
    """The traceback of :func:`charm_exception`, as text, to cross a process boundary."""
    return ''.join(traceback.format_exception(charm_exception(error)))


def charm_stderr(error: BaseException) -> str:
    """What the charm process would have printed to stderr: the charm's own exception's traceback.

    Unlike :func:`charm_traceback`, never the ``UncaughtCharmError`` wrapper,
    since there's no ``Context`` in a real charm process.
    """
    return ''.join(traceback.format_exception(error.__cause__ or error))


def machine_id(machines: Mapping[str, int], app_name: str, unit_id: int) -> str | None:
    """The unit's machine, as Juju gives it in ``JUJU_MACHINE_ID``; none on Kubernetes."""
    machine = machines.get(f'{app_name}/{unit_id}')
    return None if machine is None else str(machine)
