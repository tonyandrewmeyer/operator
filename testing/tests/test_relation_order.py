# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

"""The order of relation hooks under a Juju, against what Juju 3.6's uniter does.

Juju's uniter enters a relation's scope before it runs ``relation-created``
(``createdRelationsResolver.NextOp`` calls ``SynchronizeScopes``), and its
relation resolver (``nextHookForRelation``) picks each unit's next relation
hook from what that unit has seen: a remote application's data it hasn't seen
comes first, then a ``relation-joined`` for each remote unit, each followed
straight away by ``relation-changed`` for that unit. On Juju 3.6.29, relating
two applications whose provider writes application data in its
``relation-created`` ran both ``relation-created``, both ``relation-joined``,
then ``relation-changed`` once on the provider and twice on the requirer.
"""

from __future__ import annotations

from typing import Any

import pytest

import ops
from ops import testing

PROVIDER_META: dict[str, Any] = {'name': 'provider', 'provides': {'db': {'interface': 'x'}}}
REQUIRER_META: dict[str, Any] = {'name': 'requirer', 'requires': {'db': {'interface': 'x'}}}


def recorder(writes_in: str | None) -> type[ops.CharmBase]:
    """A charm that, as leader, writes app and unit data in one relation hook."""

    class Recorder(ops.CharmBase):
        def __init__(self, framework: ops.Framework):
            super().__init__(framework)
            for kind in ('relation_created', 'relation_joined', 'relation_changed'):
                framework.observe(getattr(self.on['db'], kind), self._on_relation)

        def _on_relation(self, event: ops.RelationEvent):
            if event.handle.kind == f'db_{writes_in}' and self.unit.is_leader():
                event.relation.data[self.app]['greeting'] = 'hello'
                event.relation.data[self.unit]['name'] = self.unit.name

    return Recorder


def hooks(trace: list[testing.Dispatch], unit: testing.Unit) -> list[str]:
    """A unit's relation hooks, each with the remote unit it names, or ``app``."""
    out: list[str] = []
    for d in trace:
        if d.unit_name != unit.name or d.event.relation is None:
            continue
        kind = d.event.name.removeprefix('db_relation_')
        if kind == 'created':
            out.append(kind)
        elif d.event.relation_remote_app_only:
            out.append(f'{kind} app')
        else:
            out.append(f'{kind} {d.event.relation_remote_unit_id}')
    return out


@pytest.fixture
def juju():
    with testing.Juju(model_name='test-model', uuid='00000000-0000-4000-8000-000000000000') as j:
        yield j


def deploy(
    juju: testing.Juju, writer: str, writes_in: str, first: str
) -> tuple[testing.App, testing.App]:
    specs = {
        'provider': testing.CharmSpec(
            recorder(writes_in if writer == 'provider' else None), meta=PROVIDER_META
        ),
        'requirer': testing.CharmSpec(
            recorder(writes_in if writer == 'requirer' else None), meta=REQUIRER_META
        ),
    }
    second = 'requirer' if first == 'provider' else 'provider'
    apps = {first: juju.deploy(specs[first]), second: juju.deploy(specs[second])}
    juju.settle()
    return apps['provider'], apps['requirer']


@pytest.mark.parametrize('first', ['provider', 'requirer'])
def test_a_provider_writing_in_relation_created_reaches_the_requirer_after_the_join(
    juju: testing.Juju, first: str
):
    prov, req = deploy(juju, 'provider', 'relation_created', first)
    juju.integrate(prov, req)
    trace = juju.settle()
    assert hooks(trace, prov.leader) == ['created', 'joined 0', 'changed 0']
    assert hooks(trace, req.leader) == ['created', 'joined 0', 'changed 0', 'changed app']
    relation = req.leader.state.get_relation(prov_relation_id(prov))
    assert isinstance(relation, testing.Relation)
    assert relation.remote_app_data == {'greeting': 'hello'}


@pytest.mark.parametrize('first', ['provider', 'requirer'])
def test_a_requirer_writing_in_relation_created_reaches_the_provider_after_the_join(
    juju: testing.Juju, first: str
):
    prov, req = deploy(juju, 'requirer', 'relation_created', first)
    juju.integrate(prov, req)
    trace = juju.settle()
    assert hooks(trace, req.leader) == ['created', 'joined 0', 'changed 0']
    assert hooks(trace, prov.leader) == ['created', 'joined 0', 'changed 0', 'changed app']


@pytest.mark.parametrize('first', ['provider', 'requirer'])
def test_a_write_in_relation_joined_reaches_the_other_side_after_its_join(
    juju: testing.Juju, first: str
):
    prov, req = deploy(juju, 'provider', 'relation_joined', first)
    juju.integrate(prov, req)
    trace = juju.settle()
    assert hooks(trace, prov.leader) == ['created', 'joined 0', 'changed 0']
    # The unit data the provider wrote in relation-joined is seen by the
    # requirer's relation-changed for the provider's unit, which hasn't run
    # yet, so it isn't queued again.
    assert hooks(trace, req.leader) == ['created', 'joined 0', 'changed 0', 'changed app']


def test_a_unit_added_later_sees_the_application_data_before_any_join(juju: testing.Juju):
    # The remote application's data was written before this unit had the
    # relation, so its uniter's first relation hook after relation-created
    # is the application change, then the joins.
    prov, req = deploy(juju, 'provider', 'relation_created', 'provider')
    juju.integrate(prov, req)
    juju.settle()
    unit = juju.add_unit(req)
    trace = juju.settle()
    assert hooks(trace, unit) == ['created', 'changed app', 'joined 0', 'changed 0']
    assert hooks(trace, prov.leader) == ['joined 1', 'changed 1']


@pytest.mark.parametrize('writes_in', ['relation_created', 'relation_joined'])
@pytest.mark.parametrize('first', ['provider', 'requirer'])
def test_no_relation_changed_is_lost_or_duplicated(juju: testing.Juju, first: str, writes_in: str):
    prov, req = deploy(juju, 'provider', writes_in, first)
    juju.add_unit(prov)
    juju.add_unit(req)
    juju.settle()
    juju.integrate(prov, req)
    trace = juju.settle()
    for unit in req.units:
        events = hooks(trace, unit)
        # One join and one change for each provider unit, and one change for
        # the provider's application data, after the first join. (Juju's
        # resolver looks for application data it hasn't seen before each
        # further join, so it can come before the second.)
        assert sorted(events) == sorted([
            'created',
            'joined 0',
            'changed 0',
            'joined 1',
            'changed 1',
            'changed app',
        ])
        assert events[:3] == ['created', 'joined 0', 'changed 0']
        relation = unit.state.get_relation(prov_relation_id(prov))
        assert isinstance(relation, testing.Relation)
        assert relation.remote_app_data == {'greeting': 'hello'}
        assert relation.remote_units_data[0]['name'] == 'provider/0'
    for unit in prov.units:
        events = hooks(trace, unit)
        assert sorted(events) == sorted([
            'created',
            'joined 0',
            'changed 0',
            'joined 1',
            'changed 1',
        ])
        assert events[0] == 'created'


def prov_relation_id(prov: testing.App) -> int:
    (relation,) = [r for r in prov.leader.state.relations if r.endpoint == 'db']
    return relation.id
