# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

"""Tests for Juju.refresh: replacing an application's charm, as juju refresh does."""

from __future__ import annotations

import pathlib
import textwrap
from typing import Any, cast

import pytest

import ops
from ops import testing

from .helpers import charm_script

JujuError = testing.errors.JujuError

META: dict[str, Any] = {
    'name': 'registry',
    'peers': {'cluster': {'interface': 'registry-peer'}},
    'config': {'options': {'label': {'type': 'string', 'default': 'unlabelled'}}},
}


def old_revision() -> type[ops.CharmBase]:
    class RegistryCharm(ops.CharmBase):
        """The old revision: a flat instance_id in stored state."""

        _stored = ops.StoredState()

        def __init__(self, framework: ops.Framework):
            super().__init__(framework)
            framework.observe(self.on.install, self._on_install)

        def _on_install(self, _: ops.EventBase):
            self._stored.instance_id = f'id-of-{self.unit.name}'

    return RegistryCharm


def new_revision() -> type[ops.CharmBase]:
    class RegistryCharm(ops.CharmBase):
        """The new revision: migrates instance_id on upgrade-charm, and reports it."""

        _stored = ops.StoredState()

        def __init__(self, framework: ops.Framework):
            super().__init__(framework)
            self._stored.set_default(registry=None)
            framework.observe(self.on.upgrade_charm, self._on_upgrade)
            framework.observe(self.on.config_changed, self._on_config_changed)
            framework.observe(self.on.start, self._on_start)

        def _on_upgrade(self, _: ops.EventBase):
            legacy = getattr(self._stored, 'instance_id', None)
            self._stored.registry = {'instance_id': legacy}

        def _on_config_changed(self, _: ops.EventBase):
            registry = cast('dict[str, str]', self._stored.registry or {})
            self.unit.status = ops.ActiveStatus(
                f'{registry.get("instance_id")} ({self.config["label"]})'
            )

        def _on_start(self, _: ops.EventBase):
            raise AssertionError('a refresh runs no start')

    return RegistryCharm


@pytest.fixture
def juju():
    with testing.Juju(model_name='refresh-model') as j:
        yield j


def test_refresh_keeps_stored_state_for_upgrade_charm(juju: testing.Juju):
    app = juju.deploy(testing.CharmSpec(old_revision(), meta=META), num_units=2)
    juju.settle()
    juju.refresh(app, testing.CharmSpec(new_revision(), meta=META))
    juju.settle()
    for unit in app.units:
        assert unit.state.unit_status == testing.ActiveStatus(f'id-of-{unit.name} (unlabelled)')


def test_refresh_runs_upgrade_charm_then_config_changed_on_every_unit(juju: testing.Juju):
    # Juju 3.6's uniter queues config-changed when upgrade-charm commits, and
    # nothing else: a started unit gets no start.
    app = juju.deploy(testing.CharmSpec(old_revision(), meta=META), num_units=2)
    juju.settle()
    juju.refresh(app, testing.CharmSpec(new_revision(), meta=META))
    trace = juju.settle()
    for unit in app.units:
        assert [d.event.name for d in trace if d.unit_name == unit.name] == [
            'upgrade_charm',
            'config_changed',
        ]


def test_refresh_keeps_set_config_and_takes_new_defaults(juju: testing.Juju):
    meta = {
        **META,
        'config': {
            'options': {
                'label': {'type': 'string', 'default': 'unlabelled'},
                'gone': {'type': 'int', 'default': 1},
                'unset': {'type': 'string', 'default': 'old'},
            }
        },
    }
    app = juju.deploy(testing.CharmSpec(old_revision(), meta=meta), config={'label': 'mine'})
    juju.config(app, {'gone': 5})
    juju.settle()
    new_meta = {
        **META,
        'config': {
            'options': {
                'label': {'type': 'string', 'default': 'unlabelled'},
                'unset': {'type': 'string', 'default': 'new'},
                'added': {'type': 'boolean', 'default': True},
            }
        },
    }
    juju.refresh(app, testing.CharmSpec(new_revision(), meta=new_meta))
    juju.settle()
    assert dict(app.leader.state.config) == {'label': 'mine', 'unset': 'new', 'added': True}


def test_a_unit_in_error_gets_nothing_from_a_refresh(juju: testing.Juju):
    class Failing(ops.CharmBase):
        def __init__(self, framework: ops.Framework):
            super().__init__(framework)
            framework.observe(self.on.install, self._boom)

        def _boom(self, _: ops.EventBase):
            raise RuntimeError('install failed')

    app = juju.deploy(testing.CharmSpec(Failing, meta=META))
    with pytest.raises(JujuError):
        juju.settle()
    juju.refresh(app, testing.CharmSpec(new_revision(), meta=META))
    assert juju.settle() == []


def test_refresh_refuses_a_change_of_peer_relations(juju: testing.Juju):
    app = juju.deploy(testing.CharmSpec(old_revision(), meta=META))
    juju.settle()
    other = {**META, 'peers': {'other': {'interface': 'x'}}}
    with pytest.raises(JujuError, match='peer relations'):
        juju.refresh(app, testing.CharmSpec(new_revision(), meta=other))


def _write_charm(
    root: pathlib.Path, body: str, extra: dict[str, str] | None = None
) -> pathlib.Path:
    (root / 'src').mkdir(parents=True)
    (root / 'charmcraft.yaml').write_text(
        textwrap.dedent("""\
        name: on-disk
        type: charm
        summary: A charm on disk.
        description: A charm on disk.
    """)
    )
    (root / 'src' / 'charm.py').write_text(charm_script(body))
    for name, text in (extra or {}).items():
        (root / name).write_text(text)
    return root


def test_refresh_replaces_the_charm_files_and_keeps_what_the_charm_wrote(
    juju: testing.Juju, tmp_path: pathlib.Path
):
    old = _write_charm(
        tmp_path / 'old',
        """\
        import pathlib
        import ops

        class OnDisk(ops.CharmBase):
            def __init__(self, framework):
                super().__init__(framework)
                framework.observe(self.on.install, self._on_install)

            def _on_install(self, _):
                pathlib.Path('written-by-charm.txt').write_text('kept')
    """,
        {'only-in-old.txt': 'old'},
    )
    new = _write_charm(
        tmp_path / 'new',
        """\
        import pathlib
        import ops

        class OnDisk(ops.CharmBase):
            def __init__(self, framework):
                super().__init__(framework)
                framework.observe(self.on.upgrade_charm, self._on_upgrade)

            def _on_upgrade(self, _):
                kept = pathlib.Path('written-by-charm.txt').read_text()
                gone = not pathlib.Path('only-in-old.txt').exists()
                self.unit.status = ops.ActiveStatus(f'{kept} {gone}')
    """,
    )
    app = juju.deploy(old)
    juju.settle()
    juju.refresh(app, new)
    juju.settle()
    assert app.leader.state.unit_status == testing.ActiveStatus('kept True')


def test_refresh_a_charm_in_a_worker(juju: testing.Juju, tmp_path: pathlib.Path):
    import sys

    old = _write_charm(
        tmp_path / 'old',
        """\
        import ops

        class OnDisk(ops.CharmBase):
            def __init__(self, framework):
                super().__init__(framework)
                framework.observe(self.on.install, self._on_install)

            def _on_install(self, _):
                self.unit.status = ops.ActiveStatus('old')
    """,
    )
    new = _write_charm(
        tmp_path / 'new',
        """\
        import ops

        class OnDisk(ops.CharmBase):
            def __init__(self, framework):
                super().__init__(framework)
                framework.observe(self.on.upgrade_charm, self._on_upgrade)

            def _on_upgrade(self, _):
                self.unit.status = ops.ActiveStatus('new')
    """,
    )
    app = juju._deploy(old, python_executable=sys.executable)
    juju.settle()
    assert app.leader.state.unit_status == testing.ActiveStatus('old')
    juju.refresh(app, new)
    juju.settle()
    assert app.leader.state.unit_status == testing.ActiveStatus('new')
