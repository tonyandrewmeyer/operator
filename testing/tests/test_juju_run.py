# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

"""Tests for Juju.run: actions on a unit, as ``juju run`` runs them."""

from __future__ import annotations

import pathlib
import sys
import textwrap
from typing import Any

import pytest
from scenario import _actions

import ops
from ops import testing

JujuError = testing.errors.JujuError
TaskError = testing.errors.TaskError

ACTIONS: dict[str, Any] = {
    'bump': {
        'description': 'Add to the shared counter.',
        'params': {'by': {'type': 'integer', 'default': 1}},
        'additionalProperties': False,
    },
    'echo': {
        'params': {'text': {'type': 'string'}},
        'required': ['text'],
    },
    'refuse': {'params': {'why': {'type': 'string'}}},
    'crash': {},
}

META: dict[str, Any] = {
    'name': 'counter',
    'peers': {'cluster': {'interface': 'counter-peer'}},
    'actions': ACTIONS,
    'config': {'options': {'explode': {'type': 'boolean', 'default': False}}},
}


class CounterCharm(ops.CharmBase):
    """A peer counter that only the leader may bump, like charmtutor's A3 lesson."""

    def __init__(self, framework: ops.Framework):
        super().__init__(framework)
        framework.observe(self.on.bump_action, self._on_bump)
        framework.observe(self.on.echo_action, self._on_echo)
        framework.observe(self.on.refuse_action, self._on_refuse)
        framework.observe(self.on.crash_action, self._on_crash)
        framework.observe(self.on['cluster'].relation_changed, self._on_changed)
        framework.observe(self.on.config_changed, self._on_config_changed)

    def _on_config_changed(self, _: ops.EventBase):
        if self.config['explode']:
            raise RuntimeError('config-changed exploded')

    def _count(self) -> int:
        relation = self.model.get_relation('cluster')
        assert relation is not None
        return int(relation.data[self.app].get('count', '0'))

    def _on_bump(self, event: ops.ActionEvent):
        if not self.unit.is_leader():
            event.fail('only the leader can bump the counter')
            return
        relation = self.model.get_relation('cluster')
        assert relation is not None
        count = self._count() + event.params['by']
        relation.data[self.app]['count'] = str(count)
        event.log(f'bumped by {event.params["by"]}')
        event.set_results({'count': count})

    def _on_echo(self, event: ops.ActionEvent):
        event.set_results({'params': repr(sorted(event.params.items()))})

    def _on_refuse(self, event: ops.ActionEvent):
        self.unit.status = ops.BlockedStatus('refused')
        event.set_results({'partial': 'yes'})
        if 'why' in event.params:
            event.fail(event.params['why'])
        else:
            event.fail()

    def _on_crash(self, event: ops.ActionEvent):
        self.unit.status = ops.BlockedStatus('about to crash')
        event.log('starting')
        event.set_results({'partial': 'yes'})
        raise RuntimeError('boom')

    def _on_changed(self, _: ops.EventBase):
        self.unit.status = ops.ActiveStatus(f'count={self._count()}')


def deploy(juju: testing.Juju, num_units: int = 3, **kwargs: Any) -> testing.App:
    app = juju.deploy(testing.CharmSpec(CounterCharm, meta=META), num_units=num_units, **kwargs)
    juju.settle()
    return app


@pytest.fixture
def juju():
    with testing.Juju(model_name='run-model') as j:
        yield j


# What a successful action gives back.


def test_run_returns_the_results_and_log(juju: testing.Juju):
    app = deploy(juju)
    task = juju.run(app.leader, 'bump', {'by': 2})
    assert task.status == 'completed'
    assert task.success
    assert task.results == {'count': '2'}
    assert list(task.log) == ['bumped by 2']
    assert task.return_code == 0
    assert task.message == ''


def test_run_fills_in_defaults_as_juju_does(juju: testing.Juju):
    app = deploy(juju)
    task = juju.run(app.leader, 'bump')
    assert task.results == {'count': '1'}


def test_task_ids_follow_juju_s_shared_sequence(juju: testing.Juju):
    app = deploy(juju)
    first = juju.run(app.leader, 'bump')
    second = juju.run(app.units[1], 'echo', {'text': 'hi'})
    # Operations and tasks share Juju's sequence: operation 1, task 2, operation 3, task 4.
    assert (first.id, second.id) == ('2', '4')


def test_action_changes_reach_the_rest_of_the_model_on_settle(juju: testing.Juju):
    app = deploy(juju)
    juju.run(app.leader, 'bump', {'by': 5})
    juju.settle()
    for unit in app.units:
        if unit is not app.leader:
            assert unit.state.unit_status == testing.ActiveStatus('count=5')


def test_run_runs_ahead_of_queued_events(juju: testing.Juju):
    app = juju.deploy(testing.CharmSpec(CounterCharm, meta=META), num_units=2)
    # Nothing has settled yet: install and the rest are still queued.
    assert juju._state.pending() > 0
    task = juju.run(app.units[1], 'echo', {'text': 'early'})
    assert task.success
    assert juju._state.pending() > 0
    juju.settle()


def test_task_records_its_dispatch(juju: testing.Juju):
    app = deploy(juju)
    task = juju.run(app.leader, 'bump')
    assert task._dispatch is not None
    assert task._dispatch.unit_name == app.leader.name
    assert task._dispatch.event.name == 'bump_action'
    assert task._dispatch.error is None


# Failing actions.


def test_event_fail_raises_task_error_and_keeps_the_changes(juju: testing.Juju):
    app = deploy(juju)
    unit = app.units[1]
    with pytest.raises(TaskError) as excinfo:
        juju.run(unit, 'refuse', {'why': 'not today'})
    task = excinfo.value.task
    assert task.status == 'failed'
    assert task.message == 'not today'
    assert task.return_code == 0
    assert task.results == {'partial': 'yes'}
    # Juju commits a hook that called action-fail, and the unit isn't in error.
    assert unit.state.unit_status == testing.BlockedStatus('refused')


def test_bare_event_fail_has_an_empty_message(juju: testing.Juju):
    # ops runs `action-fail -- ""`, which Juju 3.6 takes as an empty message.
    app = deploy(juju)
    with pytest.raises(TaskError) as excinfo:
        juju.run(app.leader, 'refuse')
    assert excinfo.value.task.message == ''


def test_a_non_leader_bump_fails(juju: testing.Juju):
    app = deploy(juju)
    with pytest.raises(TaskError, match='only the leader'):
        juju.run(app.units[2], 'bump')


def test_charm_that_raises_fails_the_task_and_discards_changes(juju: testing.Juju):
    app = deploy(juju)
    unit = app.units[1]
    before = unit.state
    with pytest.raises(TaskError) as excinfo:
        juju.run(unit, 'crash')
    task = excinfo.value.task
    assert task.status == 'failed'
    assert task.return_code == 1
    assert task.message == 'exit status 1'
    assert task.stderr.rstrip().splitlines()[-1] == 'RuntimeError: boom'
    assert 'UncaughtCharmError' not in task.stderr
    assert task.results == {'partial': 'yes'}
    assert list(task.log) == ['starting']
    assert task._dispatch is not None and task._dispatch.error is not None
    # Nothing committed, and no error status: actions don't error the unit.
    assert unit.state == before
    assert (app.name, unit.id) not in juju._state.failed
    juju.settle()


def test_action_runs_on_a_unit_in_error(juju: testing.Juju):
    # Juju resolves a pending action before the failed hook's retry.
    app = deploy(juju)
    juju.config(app, {'explode': True})
    with pytest.raises(JujuError, match='went into error status'):
        juju.settle()
    unit = app.units[1]
    assert unit.state.unit_status == testing.ErrorStatus('hook failed: "config-changed"')
    task = juju.run(unit, 'echo', {'text': 'still here'})
    assert task.success


# What Juju refuses before the action is queued.


def test_unknown_action_is_refused(juju: testing.Juju):
    app = deploy(juju)
    with pytest.raises(JujuError, match='action "nope" not defined on unit "counter/0"'):
        juju.run(app.leader, 'nope')


def test_missing_required_parameter_is_refused(juju: testing.Juju):
    app = deploy(juju)
    with pytest.raises(JujuError, match=r'validation failed: \(root\): text is required'):
        juju.run(app.leader, 'echo')


def test_wrong_type_is_refused(juju: testing.Juju):
    app = deploy(juju)
    with pytest.raises(JujuError, match=r'by: Invalid type\. Expected: integer, given: string'):
        juju.run(app.leader, 'bump', {'by': 'two'})


def test_a_boolean_is_not_an_integer(juju: testing.Juju):
    app = deploy(juju)
    with pytest.raises(JujuError, match='given: boolean'):
        juju.run(app.leader, 'bump', {'by': True})


def test_undeclared_parameter_refused_when_the_action_says_so(juju: testing.Juju):
    app = deploy(juju)
    with pytest.raises(JujuError, match='Additional property bye is not allowed'):
        juju.run(app.leader, 'bump', {'bye': 1})


def test_juju_3_passes_undeclared_parameters_to_the_charm(juju: testing.Juju):
    app = deploy(juju)
    task = juju.run(app.leader, 'echo', {'text': 'hi', 'extra': 'yes'})
    assert task.results == {'params': repr([('extra', 'yes'), ('text', 'hi')])}


def test_juju_4_refuses_undeclared_parameters_by_default(juju: testing.Juju):
    app = deploy(juju, juju_version='4.0.0')
    with pytest.raises(JujuError, match='Additional property extra is not allowed'):
        juju.run(app.leader, 'echo', {'text': 'hi', 'extra': 'yes'})


def test_removed_unit_is_refused():
    with testing.Juju(model_name='run-machine', type='lxd') as juju:
        app = deploy(juju)
        unit = app.units[2]
        juju.remove_unit(unit)
        juju.settle()
        with pytest.raises(JujuError, match='has been removed'):
            juju.run(unit, 'echo', {'text': 'hi'})


def test_run_after_close_is_refused():
    juju = testing.Juju(model_name='run-closed')
    app = deploy(juju)
    juju.close()
    with pytest.raises(JujuError):
        juju.run(app.leader, 'bump')


# The schema, on its own.


@pytest.mark.parametrize(
    ('schema', 'params', 'expected'),
    [
        (
            {'properties': {'n': {'type': 'integer', 'minimum': 1}}},
            {'n': 0},
            ['n: Must be greater than or equal to 1'],
        ),
        (
            {'properties': {'n': {'type': 'number', 'maximum': 1}}},
            {'n': 1.5},
            ['n: Must be less than or equal to 1'],
        ),
        ({'properties': {'n': {'type': 'number'}}}, {'n': 3}, []),
        (
            {'properties': {'s': {'type': 'string', 'enum': ['a', 'b']}}},
            {'s': 'c'},
            ['s: s must be one of the following: "a", "b"'],
        ),
        (
            {'properties': {'s': {'type': 'string', 'pattern': '^x'}}},
            {'s': 'y'},
            ["s: Does not match pattern '^x'"],
        ),
        (
            {'properties': {'s': {'type': 'string', 'minLength': 2}}},
            {'s': 'y'},
            ['s: String length must be greater than or equal to 2'],
        ),
        (
            {
                'properties': {
                    'o': {
                        'type': 'object',
                        'properties': {'k': {'type': 'string'}},
                        'required': ['k'],
                    }
                }
            },
            {'o': {}},
            ['o: k is required'],
        ),
        (
            {'properties': {'a': {'type': 'array', 'items': {'type': 'string'}}}},
            {'a': ['x', 1]},
            ['a.1: Invalid type. Expected: string, given: integer'],
        ),
    ],
)
def test_schema_messages(schema: dict[str, Any], params: dict[str, Any], expected: list[str]):
    assert _actions.validate({'type': 'object', **schema}, params) == expected


def test_schema_is_built_as_juju_builds_it():
    spec = {
        'description': 'd',
        'params': {'n': {'type': 'integer'}},
        'required': ['n'],
        'parallel': True,
        'execution-group': 'g',
    }
    assert _actions.schema('act', spec, '3.6.0') == {
        'type': 'object',
        'title': 'act',
        'properties': {'n': {'type': 'integer'}},
        'required': ['n'],
    }
    assert _actions.schema('act', spec, '4.0.0')['additionalProperties'] is False
    # The action's own setting wins over Juju 4's default.
    overridden = _actions.schema('act', {**spec, 'additionalProperties': True}, '4.0.0')
    assert overridden['additionalProperties'] is True


def test_results_come_back_as_juju_stores_them():
    # action-set takes key=value, so every value is a string, and the dotted
    # keys ops flattens nested dicts into come back nested.
    results = {'count': 2, 'ok': True, 'nested': {'a': 1, 'b': {'c': 'x'}}}
    assert _actions.results_as_juju_returns(results) == {
        'count': '2',
        'ok': 'True',
        'nested': {'a': '1', 'b': {'c': 'x'}},
    }


def test_defaults_fill_nested_objects():
    schema = {
        'properties': {
            'o': {'type': 'object', 'properties': {'k': {'type': 'string', 'default': 'v'}}},
            'n': {'type': 'integer', 'default': 3},
        }
    }
    assert _actions.insert_defaults(schema, {'o': {}}) == {'o': {'k': 'v'}, 'n': 3}


# A charm in a worker process.


_CHARM_YAML = """\
name: worker-counter
type: charm
summary: A counter run in a worker process.
description: A counter run in a worker process.
actions:
  bump:
    params:
      by:
        type: integer
        default: 1
  refuse: {}
  crash: {}
  echo:
    params:
      text:
        type: string
"""

_CHARM_PY = """\
import ops


class WorkerCharm(ops.CharmBase):
    def __init__(self, framework):
        super().__init__(framework)
        framework.observe(self.on.bump_action, self._on_bump)
        framework.observe(self.on.refuse_action, self._on_refuse)
        framework.observe(self.on.crash_action, self._on_crash)
        framework.observe(self.on.echo_action, self._on_echo)

    def _on_bump(self, event):
        self.unit.status = ops.ActiveStatus(f"bumped by {event.params['by']}")
        event.log('bumping')
        event.set_results({'by': event.params['by']})

    def _on_refuse(self, event):
        self.unit.status = ops.BlockedStatus('refused')
        event.fail('no')

    def _on_crash(self, event):
        event.set_results({'partial': 'yes'})
        raise RuntimeError('boom')

    def _on_echo(self, event):
        event.set_results({'keys': ','.join(sorted(event.params))})


if __name__ == '__main__':
    ops.main(WorkerCharm)
"""


@pytest.fixture
def worker_charm(tmp_path: pathlib.Path) -> pathlib.Path:
    root = tmp_path / 'worker-counter'
    (root / 'src').mkdir(parents=True)
    (root / 'charmcraft.yaml').write_text(_CHARM_YAML)
    (root / 'src' / 'charm.py').write_text(textwrap.dedent(_CHARM_PY))
    return root


def test_worker_charm_action_results_cross_the_process_boundary(worker_charm: pathlib.Path):
    with testing.Juju(model_name='run-worker') as juju:
        app = juju._deploy(worker_charm, python_executable=sys.executable)
        juju.settle()
        task = juju.run(app.leader, 'bump', {'by': 4})
        assert task.results == {'by': '4'}
        assert list(task.log) == ['bumping']
        assert app.leader.state.unit_status == testing.ActiveStatus('bumped by 4')


def test_worker_charm_event_fail_keeps_changes(worker_charm: pathlib.Path):
    with testing.Juju(model_name='run-worker') as juju:
        app = juju._deploy(worker_charm, python_executable=sys.executable)
        juju.settle()
        with pytest.raises(TaskError) as excinfo:
            juju.run(app.leader, 'refuse')
        assert excinfo.value.task.message == 'no'
        assert app.leader.state.unit_status == testing.BlockedStatus('refused')


def test_worker_charm_raising_keeps_results_and_discards_state(worker_charm: pathlib.Path):
    with testing.Juju(model_name='run-worker') as juju:
        app = juju._deploy(worker_charm, python_executable=sys.executable)
        juju.settle()
        before = app.leader.state
        with pytest.raises(TaskError) as excinfo:
            juju.run(app.leader, 'crash')
        task = excinfo.value.task
        assert task.return_code == 1
        assert task.results == {'partial': 'yes'}
        assert task.stderr.rstrip().splitlines()[-1] == 'RuntimeError: boom'
        assert 'UncaughtCharmError' not in task.stderr
        assert app.leader.state == before


def test_worker_charm_gets_undeclared_parameters_on_juju_3(worker_charm: pathlib.Path):
    with testing.Juju(model_name='run-worker') as juju:
        app = juju._deploy(worker_charm, python_executable=sys.executable)
        juju.settle()
        task = juju.run(app.leader, 'echo', {'text': 'a', 'more': 'b'})
        assert task.results == {'keys': 'more,text'}


# A charm whose script never calls ops.main.


def _write_worker_charm(root: pathlib.Path, source: str) -> pathlib.Path:
    (root / 'src').mkdir(parents=True)
    (root / 'charmcraft.yaml').write_text(_CHARM_YAML)
    (root / 'src' / 'charm.py').write_text(textwrap.dedent(source))
    return root


def _deploy(juju: testing.Juju, root: pathlib.Path, where: str) -> testing.App:
    if where == 'worker':
        return juju._deploy(root, python_executable=sys.executable)
    return juju.deploy(root)


@pytest.mark.parametrize('where', ['in-process', 'worker'])
@pytest.mark.parametrize(
    'ending',
    [
        # The __main__ block is there, but does something else.
        "if __name__ == '__main__':\n    pass\n",
        # There's no __main__ block at all.
        '',
    ],
)
def test_a_charm_that_never_calls_ops_main_runs_nothing(
    tmp_path: pathlib.Path, where: str, ending: str
):
    # Juju runs src/charm.py as a script for every hook, so a script that
    # doesn't call ops.main runs none of the charm: each hook succeeds and
    # changes nothing, and an action completes with no results.
    source = _CHARM_PY.replace("if __name__ == '__main__':\n    ops.main(WorkerCharm)\n", ending)
    assert 'ops.main(' not in source
    root = _write_worker_charm(tmp_path / 'no-main', source)
    with testing.Juju(model_name='no-main') as juju:
        app = _deploy(juju, root, where)
        trace = juju.settle()
        assert [d.event.name for d in trace] == [
            'install',
            'leader_elected',
            'config_changed',
            'start',
        ]
        assert app.leader.state.unit_status == testing.UnknownStatus()
        task = juju.run(app.leader, 'bump', {'by': 4})
        assert task.status == 'completed'
        assert task.results == {}
        assert list(task.log) == []
        assert app.leader.state.unit_status == testing.UnknownStatus()


@pytest.mark.parametrize('where', ['in-process', 'worker'])
def test_a_charm_that_fails_to_import_fails_its_first_hook(tmp_path: pathlib.Path, where: str):
    # Juju runs src/charm.py for every hook, so an import that fails is a
    # failed hook (install, the first), not a failed deploy.
    source = 'import no_such_module_for_this_test  # noqa: F401\n' + _CHARM_PY
    root = _write_worker_charm(tmp_path / 'bad-import', source)
    with testing.Juju(model_name='bad-import') as juju:
        app = _deploy(juju, root, where)
        with pytest.raises(testing.errors.JujuError, match='went into error status') as exc_info:
            juju.settle()
        assert "No module named 'no_such_module_for_this_test'" in str(exc_info.value)
        assert [d.event.name for d in juju._state.trace] == ['install']
        assert (app.name, 0) in juju._state.failed


@pytest.mark.parametrize('where', ['in-process', 'worker'])
@pytest.mark.parametrize(
    'call',
    [
        'ops.main(Second)',
        # The legacy entry point, and importing it, end in the same place.
        'ops.main.main(Second)',
        'from ops.main import main\n    main(Second)',
    ],
)
def test_the_class_passed_to_ops_main_is_the_one_that_runs(
    tmp_path: pathlib.Path, where: str, call: str
):
    # A module with two charm classes is fine on Juju: ops.main says which runs.
    source = _CHARM_PY.replace('ops.main(WorkerCharm)', call) + textwrap.dedent("""

        class Second(WorkerCharm):
            def _on_bump(self, event):
                event.set_results({'second': 'yes'})
        """)
    # Second is defined after the __main__ block, so move the block to the end.
    block = f"if __name__ == '__main__':\n    {call}\n"
    source = source.replace(block, '') + '\n\n' + block
    root = _write_worker_charm(tmp_path / 'two-classes', source)
    with testing.Juju(model_name='two-classes') as juju:
        app = _deploy(juju, root, where)
        juju.settle()
        assert juju.run(app.leader, 'bump').results == {'second': 'yes'}


def test_ops_main_with_something_other_than_a_charm_class_is_refused(tmp_path: pathlib.Path):
    source = _CHARM_PY.replace('ops.main(WorkerCharm)', "ops.main('WorkerCharm')")
    root = _write_worker_charm(tmp_path / 'not-a-class', source)
    with testing.Juju(model_name='not-a-class') as juju:
        with pytest.raises(
            RuntimeError, match=r"calls ops\.main with 'WorkerCharm', not a charm class"
        ):
            juju.deploy(root)
