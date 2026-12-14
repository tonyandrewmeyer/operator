# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

"""Tests for relating applications under a Juju: integrate, remove_relation, and settling."""

from __future__ import annotations

import contextlib
import pathlib
import sys
from typing import Any, cast

import pytest
from scenario import _charm_mocking
from scenario._deployment import Juju

import ops
from ops import testing

_CHARMS = pathlib.Path(__file__).parent / 'test_isolation' / 'charms'
DBSERVER = _CHARMS / 'dbserver'
WEBAPP = _CHARMS / 'webapp'


class ProviderCharm(ops.CharmBase):
    """Publishes its unit name and, as leader, a greeting; records what it sees."""

    def __init__(self, framework: ops.Framework):
        super().__init__(framework)
        framework.observe(self.on['db'].relation_joined, self._on_joined)
        framework.observe(self.on['db'].relation_changed, self._on_changed)

    def _on_joined(self, event: ops.RelationJoinedEvent):
        event.relation.data[self.unit]['name'] = self.unit.name
        if self.unit.is_leader():
            event.relation.data[self.app]['greeting'] = 'hello'

    def _on_changed(self, event: ops.RelationChangedEvent):
        seen = sorted(event.relation.data[u].get('name', '?') for u in event.relation.units)
        self.unit.status = ops.ActiveStatus(f'seen={",".join(seen)}')


class RequirerCharm(ProviderCharm):
    """The same behaviour, on the requires side."""


PROVIDER_META: dict[str, Any] = {
    'name': 'provider',
    'provides': {'db': {'interface': 'test-db'}},
}
REQUIRER_META: dict[str, Any] = {
    'name': 'requirer',
    'requires': {'db': {'interface': 'test-db'}},
}


def provider(meta: dict[str, Any] = PROVIDER_META) -> testing.CharmSpec[Any]:
    return testing.CharmSpec(ProviderCharm, meta=meta)


def requirer(meta: dict[str, Any] = REQUIRER_META) -> testing.CharmSpec[Any]:
    return testing.CharmSpec(RequirerCharm, meta=meta)


def relation(unit: testing.Unit, endpoint: str = 'db') -> testing.Relation:
    relations = [r for r in unit.state.relations if r.endpoint == endpoint]
    assert len(relations) == 1, relations
    assert isinstance(relations[0], testing.Relation)
    return relations[0]


def relation_events(trace: list[testing.Dispatch], unit: testing.Unit) -> list[tuple[str, Any]]:
    return [
        (d.event.name, d.event.relation_remote_unit_id)
        for d in trace
        if d.unit_name == unit.name and d.event.relation is not None
    ]


@pytest.fixture
def juju():
    with testing.Juju(model_name='test-model', uuid='00000000-0000-4000-8000-000000000000') as j:
        yield j


# integrate


def test_integrate_adds_the_relation_to_every_unit_on_both_sides(juju: testing.Juju):
    prov = juju.deploy(provider(), num_units=2)
    req = juju.deploy(requirer(), num_units=3)
    juju.integrate(prov, req)
    # A unit only has the relation from its relation-created, which settle() runs.
    for unit in (*prov.units, *req.units):
        assert not [r for r in unit.state.relations if r.endpoint == 'db']
    juju.settle()
    ids = {relation(u).id for u in (*prov.units, *req.units)}
    assert len(ids) == 1
    for unit in prov.units:
        assert relation(unit).remote_app_name == 'requirer'
        assert relation(unit).interface == 'test-db'
    for unit in req.units:
        assert relation(unit).remote_app_name == 'provider'


def test_integrate_fires_created_then_joined_and_changed_for_each_remote_unit(
    juju: testing.Juju,
):
    prov = juju.deploy(provider(), num_units=2)
    req = juju.deploy(requirer(), num_units=2)
    juju.settle()
    juju.integrate(prov, req)
    trace = juju.settle()
    for unit, remote in ((prov.units[0], req), (req.units[1], prov)):
        events = relation_events(trace, unit)
        assert events[0] == ('db_relation_created', None)
        joined = [e for e in events if e[0] == 'db_relation_joined']
        assert joined == [('db_relation_joined', u.id) for u in remote.units]
        # Each joined is followed by a changed for the same remote unit.
        for remote_unit in remote.units:
            at = events.index(('db_relation_joined', remote_unit.id))
            assert events[at + 1] == ('db_relation_changed', remote_unit.id)


def test_deploy_integrate_settle_runs_relation_created_straight_after_install(
    juju: testing.Juju,
):
    # As Juju 3.6's uniter does for a relation that exists when the unit is
    # deployed: relation-created is the next hook after install, ahead of
    # leadership, config-changed and start.
    prov = juju.deploy(provider())
    req = juju.deploy(requirer())
    juju.integrate(prov, req)
    trace = juju.settle()
    for unit in (prov.leader, req.leader):
        assert [
            (d.event.name, d.event.relation_remote_unit_id)
            for d in trace
            if d.unit_name == unit.name
        ] == [
            ('install', None),
            ('db_relation_created', None),
            ('leader_elected', None),
            ('config_changed', None),
            ('start', None),
            ('db_relation_joined', 0),
            ('db_relation_changed', 0),
            # The other leader wrote its application databag in relation-joined:
            # Juju runs that change as its own relation-changed, with no remote unit.
            ('db_relation_changed', None),
        ]


def test_only_relation_created_and_later_dispatches_see_the_relation(juju: testing.Juju):
    prov = juju.deploy(provider(), num_units=2)
    req = juju.deploy(requirer())
    juju.integrate(prov, req)
    trace = juju.settle()
    for unit in (*prov.units, *req.units):
        dispatches = [d for d in trace if d.unit_name == unit.name]
        created = next(
            i for i, d in enumerate(dispatches) if d.event.name == 'db_relation_created'
        )
        for d in dispatches[:created]:
            assert not [r for r in d.state_in.relations if r.endpoint == 'db'], d.event.name
        for d in dispatches[created:]:
            assert [r for r in d.state_in.relations if r.endpoint == 'db'], d.event.name
        # What Juju writes into the unit's databag is there from relation-created.
        view = next(r for r in dispatches[created].state_in.relations if r.endpoint == 'db')
        assert 'ingress-address' in view.local_unit_data
        assert {d.event.name for d in dispatches[:created]} >= {'install'}
        assert 'start' not in {d.event.name for d in dispatches[:created]}


def test_relation_created_runs_before_events_already_waiting(juju: testing.Juju):
    meta = {**PROVIDER_META, 'config': {'options': {'mode': {'type': 'string', 'default': 'a'}}}}
    prov = juju.deploy(provider(meta), num_units=2)
    req = juju.deploy(requirer())
    juju.settle()
    juju.config(prov, {'mode': 'b'})
    juju.integrate(prov, req)
    trace = juju.settle()
    for unit in prov.units:
        events = [d.event.name for d in trace if d.unit_name == unit.name]
        assert events[:2] == ['db_relation_created', 'config_changed']
        config_changed = next(
            d for d in trace if d.unit_name == unit.name and d.event.name == 'config_changed'
        )
        assert [r for r in config_changed.state_in.relations if r.endpoint == 'db']
    first = next(d for d in trace if d.unit_name == req.leader.name)
    assert first.event.name == 'db_relation_created'


def test_two_integrations_before_settling_each_run_relation_created_first(
    juju: testing.Juju,
):
    meta = {
        'name': 'provider',
        'provides': {'db': {'interface': 'test-db'}, 'replica': {'interface': 'test-db'}},
    }
    req_meta = {
        'name': 'requirer',
        'requires': {'db': {'interface': 'test-db'}, 'db2': {'interface': 'test-db'}},
    }
    prov = juju.deploy(provider(meta))
    req = juju.deploy(requirer(req_meta))
    juju.integrate((prov, 'db'), (req, 'db'))
    juju.integrate((prov, 'replica'), (req, 'db2'))
    trace = juju.settle()
    assert [d.event.name for d in trace if d.unit_name == prov.leader.name][:4] == [
        'install',
        'db_relation_created',
        'replica_relation_created',
        'leader_elected',
    ]


def test_integrated_units_see_each_other_and_their_data(juju: testing.Juju):
    prov = juju.deploy(provider(), num_units=2)
    req = juju.deploy(requirer(), num_units=2)
    juju.integrate(prov, req)
    juju.settle()
    for unit in req.units:
        view = relation(unit)
        assert view.remote_app_data == {'greeting': 'hello'}
        assert {k: v['name'] for k, v in view.remote_units_data.items()} == {
            0: 'provider/0',
            1: 'provider/1',
        }
        assert unit.state.unit_status == testing.ActiveStatus('seen=provider/0,provider/1')
    for unit in prov.units:
        assert unit.state.unit_status == testing.ActiveStatus('seen=requirer/0,requirer/1')
    # The follower's view of its own application databag matches the leader's.
    assert relation(prov.units[1]).local_app_data == {'greeting': 'hello'}


def test_a_unit_sees_a_remote_unit_join_only_once_both_are_in_scope(juju: testing.Juju):
    prov = juju.deploy(provider(), num_units=2)
    req = juju.deploy(requirer(), num_units=3)
    juju.integrate(prov, req)
    trace = juju.settle()
    # A unit added later only enters scope after its install and
    # relation-created, so the other side can't see it join before that.
    juju.add_unit(prov)
    trace += juju.settle()
    created = {
        d.unit_name: i for i, d in enumerate(trace) if d.event.name == 'db_relation_created'
    }
    joins = [(i, d) for i, d in enumerate(trace) if d.event.name == 'db_relation_joined']
    assert len(joins) == 2 * 3 * 2 + 3 * 2
    for i, d in joins:
        app = prov if d.unit_name.startswith('provider/') else req
        remote = req if app is prov else prov
        remote_name = f'{remote.name}/{d.event.relation_remote_unit_id}'
        assert created[d.unit_name] < i
        assert created[remote_name] < i


def test_a_joining_unit_sees_what_the_remote_unit_wrote_in_relation_created(
    juju: testing.Juju,
):
    class EagerProvider(ProviderCharm):
        def __init__(self, framework: ops.Framework):
            super().__init__(framework)
            framework.observe(self.on['db'].relation_created, self._on_created)

        def _on_created(self, event: ops.RelationCreatedEvent):
            event.relation.data[self.unit]['early'] = 'yes'

    seen: list[str | None] = []

    class Watcher(RequirerCharm):
        def _on_joined(self, event: ops.RelationJoinedEvent):
            assert event.unit is not None
            seen.append(event.relation.data[event.unit].get('early'))
            super()._on_joined(event)

    prov = juju.deploy(testing.CharmSpec(EagerProvider, meta=PROVIDER_META))
    juju.deploy(testing.CharmSpec(Watcher, meta=REQUIRER_META), num_units=2)
    juju.integrate(prov, juju.apps['requirer'])
    juju.settle()
    juju.add_unit(prov)
    juju.settle()
    assert seen == ['yes', 'yes', 'yes', 'yes']


def test_a_unit_in_error_at_relation_created_is_already_in_scope(juju: testing.Juju):
    # Juju's uniter enters a relation's scope before it runs relation-created
    # (SynchronizeScopes, then the hook), so the other side sees the unit
    # join even though its relation-created failed.
    class Broken(RequirerCharm):
        def __init__(self, framework: ops.Framework):
            super().__init__(framework)
            framework.observe(self.on['db'].relation_created, self._on_created)

        def _on_created(self, event: ops.RelationCreatedEvent):
            raise RuntimeError('boom')

    prov = juju.deploy(provider())
    req = juju.deploy(testing.CharmSpec(Broken, meta=REQUIRER_META))
    juju.settle()
    juju.integrate(prov, req)
    with pytest.raises(testing.errors.JujuError):
        juju.settle()
    assert list(relation(prov.leader).remote_units_data) == [0]
    assert ('requirer', 0, relation(prov.leader).id) in juju._state.in_scope


def test_integrate_takes_an_endpoint_where_more_than_one_pair_matches(juju: testing.Juju):
    meta = {
        'name': 'provider',
        'provides': {'db': {'interface': 'test-db'}, 'replica': {'interface': 'test-db'}},
    }
    prov = juju.deploy(provider(meta))
    req = juju.deploy(requirer())
    with pytest.raises(testing.errors.JujuError, match=r'^ambiguous relation') as exc_info:
        juju.integrate(prov, req)
    # Juju's words: the names given, then each candidate, requirer first.
    assert str(exc_info.value).startswith(
        'ambiguous relation: "provider requirer" could refer to '
        '"requirer:db provider:db"; "requirer:db provider:replica".'
    )
    juju.integrate((prov, 'replica'), req)
    juju.settle()
    assert relation(prov.leader, 'replica').remote_app_name == 'requirer'


@pytest.mark.parametrize(
    ('prov_meta', 'match'),
    [
        ({'name': 'provider', 'provides': {'db': {'interface': 'other'}}}, '^no relations found'),
        (
            {'name': 'provider', 'requires': {'db': {'interface': 'test-db'}}},
            '^no relations found',
        ),
        ({'name': 'provider'}, 'no provides or requires endpoints'),
    ],
)
def test_integrate_rejects_apps_with_no_matching_endpoints(
    juju: testing.Juju, prov_meta: dict[str, Any], match: str
):
    prov = juju.deploy(provider(prov_meta))
    req = juju.deploy(requirer())
    with pytest.raises(testing.errors.JujuError, match=match):
        juju.integrate(prov, req)


def test_integrate_rejects_an_unknown_endpoint(juju: testing.Juju):
    prov = juju.deploy(provider())
    req = juju.deploy(requirer())
    with pytest.raises(testing.errors.JujuError, match=r"^application 'provider' has no 'nope'"):
        juju.integrate((prov, 'nope'), req)


def test_integrate_finds_no_relation_through_a_peer_endpoint(juju: testing.Juju):
    # Juju leaves peer endpoints out when it looks for a pair, so naming one
    # finds nothing, rather than an unknown endpoint.
    prov = juju.deploy(provider({**PROVIDER_META, 'peers': {'ring': {'interface': 'test-db'}}}))
    req = juju.deploy(requirer())
    with pytest.raises(testing.errors.JujuError, match=r'^no relations found'):
        juju.integrate((prov, 'ring'), req)


def test_integrate_rejects_relating_twice(juju: testing.Juju):
    prov = juju.deploy(provider())
    req = juju.deploy(requirer())
    juju.integrate(prov, req)
    with pytest.raises(testing.errors.JujuError, match='already related') as exc_info:
        juju.integrate(req, prov)
    assert str(exc_info.value).startswith(
        'cannot add relation "requirer:db provider:db": relation requirer:db provider:db'
    )


def _requirers(juju: testing.Juju, count: int) -> list[testing.App]:
    return [juju.deploy(requirer(), app=f'requirer{i}') for i in range(count)]


def test_integrate_refuses_past_a_provides_limit(juju: testing.Juju):
    prov = juju.deploy(
        provider({**PROVIDER_META, 'provides': {'db': {'interface': 'test-db', 'limit': 2}}})
    )
    req0, req1, req2 = _requirers(juju, 3)
    juju.settle()
    juju.integrate(prov, req0)
    juju.integrate(prov, req1)
    with pytest.raises(testing.errors.JujuError) as exc_info:
        juju.integrate(prov, req2)
    assert str(exc_info.value) == (
        'cannot add relation "requirer2:db provider:db": establishing a new relation '
        'for provider:db would exceed its maximum relation limit of 2'
    )
    # Refused up front, as Juju does: nothing is related or dispatched.
    assert len(juju._state.integrations) == 2
    assert all(d.app != 'requirer2' for d in juju.settle() if d.event.name.startswith('db_'))
    assert len(prov.leader.state.relations) == 2


def test_integrate_refuses_past_a_requires_limit(juju: testing.Juju):
    req = juju.deploy(
        requirer({**REQUIRER_META, 'requires': {'db': {'interface': 'test-db', 'limit': 1}}})
    )
    prov0 = juju.deploy(provider())
    prov1 = juju.deploy(provider(), app='provider1')
    juju.integrate(req, prov0)
    with pytest.raises(
        testing.errors.JujuError, match='requirer:db would exceed its maximum relation limit of 1'
    ):
        juju.integrate(req, prov1)


@pytest.mark.parametrize('limit', [None, 0])
def test_integrate_has_no_limit_unless_the_metadata_sets_one(
    juju: testing.Juju, limit: int | None
):
    spec: dict[str, Any] = {'interface': 'test-db'}
    if limit is not None:
        spec['limit'] = limit
    prov = juju.deploy(provider({**PROVIDER_META, 'provides': {'db': spec}}))
    for req in _requirers(juju, 3):
        juju.integrate(prov, req)
    assert len(juju._state.integrations) == 3


def test_integrate_refuses_a_pair_whose_relation_is_dying(juju: testing.Juju):
    # Juju keeps a removed relation, dying, until its last unit has left it,
    # and refuses to add the same relation again until then.
    prov = juju.deploy(provider())
    req = juju.deploy(requirer())
    juju.integrate(prov, req)
    juju.settle()
    juju.remove_relation(prov, req)
    with pytest.raises(testing.errors.JujuError) as exc_info:
        juju.integrate(req, prov)
    assert str(exc_info.value).startswith(
        'cannot add relation "requirer:db provider:db": relation requirer:db provider:db '
        'is dying, but not yet removed'
    )
    juju.settle()
    juju.integrate(req, prov)
    juju.settle()
    assert relation(prov.leader).remote_app_name == 'requirer'


def test_integrate_counts_a_dying_relation_against_a_limit(juju: testing.Juju):
    prov = juju.deploy(
        provider({**PROVIDER_META, 'provides': {'db': {'interface': 'test-db', 'limit': 1}}})
    )
    req0, req1 = _requirers(juju, 2)
    juju.integrate(prov, req0)
    juju.settle()
    juju.remove_relation(prov, req0)
    with pytest.raises(testing.errors.JujuError, match='maximum relation limit of 1'):
        juju.integrate(prov, req1)


def test_integrate_counts_a_limit_against_live_relations_only(juju: testing.Juju):
    prov = juju.deploy(
        provider({**PROVIDER_META, 'provides': {'db': {'interface': 'test-db', 'limit': 1}}})
    )
    req0, req1 = _requirers(juju, 2)
    juju.integrate(prov, req0)
    juju.settle()
    juju.remove_relation(prov, req0)
    juju.settle()
    juju.integrate(prov, req1)
    juju.settle()
    assert relation(prov.leader).remote_app_name == 'requirer1'


def test_integrate_rejects_relating_an_app_to_itself(juju: testing.Juju):
    meta = {**PROVIDER_META, 'requires': {'up': {'interface': 'test-db'}}}
    prov = juju.deploy(provider(meta))
    with pytest.raises(testing.errors.JujuError, match='itself'):
        juju.integrate(prov, prov)


def test_integrate_rejects_subordinate_endpoints(juju: testing.Juju):
    meta = {'name': 'sub', 'requires': {'db': {'interface': 'test-db', 'scope': 'container'}}}
    prov = juju.deploy(provider())
    sub = juju.deploy(requirer(meta))
    with pytest.raises(testing.errors.JujuError, match='subordinate'):
        juju.integrate(prov, sub)


def test_integrate_rejects_an_app_from_another_juju(juju: testing.Juju):
    prov = juju.deploy(provider())
    with testing.Juju() as other:
        req = other.deploy(requirer())
        with pytest.raises(testing.errors.JujuError, match='not deployed in this Juju'):
            juju.integrate(prov, req)


def test_relation_ids_are_per_juju(juju: testing.Juju):
    # Juju numbers relations per model, so a test's relation IDs don't depend
    # on what ran before it in the same process.
    prov = juju.deploy(provider())
    req = juju.deploy(requirer())
    juju.integrate(prov, req)
    juju.settle()
    assert relation(prov.leader).id == 0


# remove_relation


def test_remove_relation_departs_each_remote_unit_then_breaks(juju: testing.Juju):
    prov = juju.deploy(provider(), num_units=2)
    req = juju.deploy(requirer(), num_units=2)
    juju.integrate(prov, req)
    juju.settle()
    juju.remove_relation(prov, req)
    trace = juju.settle()
    for unit, remote in ((prov.units[1], req), (req.units[0], prov)):
        assert relation_events(trace, unit) == [
            *[('db_relation_departed', u.id) for u in remote.units],
            ('db_relation_broken', None),
        ]
        assert unit.state.relations == frozenset()


def test_remove_relation_keeps_the_relation_until_broken_is_dispatched(juju: testing.Juju):
    prov = juju.deploy(provider())
    req = juju.deploy(requirer())
    juju.integrate(prov, req)
    juju.settle()
    juju.remove_relation(prov, req)
    assert relation(prov.leader).id == relation(req.leader).id
    trace = juju.settle()
    broken = next(d for d in trace if d.event.name == 'db_relation_broken')
    # During relation-broken, no remote unit is left in the relation.
    assert isinstance(broken.event.relation, testing.Relation)
    assert broken.event.relation.remote_units_data == {}


def test_remove_relation_before_settling_runs_created_then_broken(juju: testing.Juju):
    prov = juju.deploy(provider())
    req = juju.deploy(requirer(), num_units=2)
    juju.settle()
    juju.integrate(prov, req)
    juju.remove_relation(prov, req)
    trace = juju.settle()
    # No unit enters the scope of a relation that is being removed, so none
    # sees another join or depart.
    for unit in (*prov.units, *req.units):
        assert relation_events(trace, unit) == [
            ('db_relation_created', None),
            ('db_relation_broken', None),
        ]
        assert not [r for r in unit.state.relations if r.endpoint == 'db']
    assert not juju._state.closing
    assert not juju._state.in_scope


def test_remove_relation_before_settling_a_new_deploy_runs_created_then_broken(
    juju: testing.Juju,
):
    prov = juju.deploy(provider())
    req = juju.deploy(requirer())
    juju.integrate(prov, req)
    juju.remove_relation(prov, req)
    trace = juju.settle()
    for unit in (prov.leader, req.leader):
        assert [d.event.name for d in trace if d.unit_name == unit.name] == [
            'install',
            'db_relation_created',
            'leader_elected',
            'config_changed',
            'start',
            'db_relation_broken',
        ]
        assert not [r for r in unit.state.relations if r.endpoint == 'db']


def test_remove_relation_rejects_apps_that_are_not_related(juju: testing.Juju):
    prov = juju.deploy(provider())
    req = juju.deploy(requirer())
    with pytest.raises(testing.errors.JujuError, match='not related'):
        juju.remove_relation(prov, req)


def test_remove_relation_takes_endpoints(juju: testing.Juju):
    meta = {
        'name': 'provider',
        'provides': {'db': {'interface': 'test-db'}, 'replica': {'interface': 'test-db'}},
    }
    prov = juju.deploy(provider(meta))
    req1 = juju.deploy(requirer(), app='req1')
    juju.integrate((prov, 'db'), req1)
    juju.integrate((prov, 'replica'), juju.deploy(requirer(), app='req2'))
    juju.settle()
    with pytest.raises(testing.errors.JujuError, match='provider:replica and req1 are not'):
        juju.remove_relation((prov, 'replica'), req1)
    juju.remove_relation(req1, (prov, 'db'))
    juju.settle()
    assert [r.endpoint for r in prov.leader.state.relations] == ['replica']


def test_remove_relation_rejects_an_ambiguous_pair(juju: testing.Juju):
    meta = {
        'name': 'provider',
        'provides': {'db': {'interface': 'test-db'}, 'replica': {'interface': 'test-db'}},
    }
    prov = juju.deploy(provider(meta))
    req = juju.deploy(requirer())
    juju.integrate((prov, 'db'), req)
    with pytest.raises(testing.errors.JujuError, match='already related'):
        juju.integrate((prov, 'db'), req)
    # A second relation needs a second requires endpoint.
    req_meta = {
        'name': 'requirer',
        'requires': {'db': {'interface': 'test-db'}, 'db2': {'interface': 'test-db'}},
    }
    req2 = juju.deploy(requirer(req_meta), app='req2')
    juju.integrate((prov, 'db'), (req2, 'db'))
    juju.integrate((prov, 'replica'), (req2, 'db2'))
    with pytest.raises(testing.errors.JujuError, match='more than once') as exc_info:
        juju.remove_relation(prov, req2)
    assert 'provider:db req2:db' in str(exc_info.value)


# add_unit and remove_unit on related applications


def test_add_unit_joins_the_new_unit_to_related_applications(juju: testing.Juju):
    prov = juju.deploy(provider())
    req = juju.deploy(requirer(), num_units=2)
    juju.integrate(prov, req)
    juju.settle()
    new = juju.add_unit(prov)
    trace = juju.settle()
    assert [
        (d.event.name, d.event.relation_remote_unit_id) for d in trace if d.unit_name == new.name
    ] == [
        ('install', None),
        ('db_relation_created', None),
        ('leader_settings_changed', None),
        ('config_changed', None),
        ('start', None),
        # The requirer's application databag already has data: Juju runs that
        # change first, with no remote unit, then the joins.
        ('db_relation_changed', None),
        ('db_relation_joined', 0),
        ('db_relation_changed', 0),
        ('db_relation_joined', 1),
        ('db_relation_changed', 1),
    ]
    for unit in req.units:
        assert relation_events(trace, unit)[:2] == [
            ('db_relation_joined', 1),
            ('db_relation_changed', 1),
        ]
        assert unit.state.unit_status == testing.ActiveStatus('seen=provider/0,provider/1')
    assert relation(new).remote_app_data == {'greeting': 'hello'}
    assert relation(new).local_app_data == {'greeting': 'hello'}


def test_an_added_unit_has_the_relation_from_its_relation_created(juju: testing.Juju):
    prov = juju.deploy(provider())
    req = juju.deploy(requirer())
    juju.integrate(prov, req)
    juju.settle()
    new = juju.add_unit(prov)
    assert not [r for r in new.state.relations if r.endpoint == 'db']
    trace = juju.settle()
    seen = {
        d.event.name: bool([r for r in d.state_in.relations if r.endpoint == 'db'])
        for d in trace
        if d.unit_name == new.name
    }
    assert seen['install'] is False
    assert seen['db_relation_created'] is True
    assert seen['start'] is True


def test_a_unit_removed_before_its_relation_created_never_enters(juju: testing.Juju):
    prov = juju.deploy(provider())
    req = juju.deploy(requirer())
    juju.integrate(prov, req)
    juju.settle()
    new = juju.add_unit(prov)
    juju.remove_unit(prov, num_units=1)  # Kubernetes removes the newest unit.
    trace = juju.settle()
    assert [d.event.name for d in trace if d.unit_name == new.name] == [
        'install',
        'leader_settings_changed',
        'config_changed',
        'start',
        'stop',
        'remove',
    ]
    assert relation_events(trace, req.leader) == []


def test_remove_unit_departs_it_from_related_applications(juju: testing.Juju):
    prov = juju.deploy(provider(), num_units=2)
    req = juju.deploy(requirer(), num_units=2)
    juju.integrate(prov, req)
    juju.settle()
    juju.remove_unit(prov, num_units=1)
    trace = juju.settle()
    for unit in req.units:
        assert relation_events(trace, unit) == [('db_relation_departed', 1)]
        assert list(relation(unit).remote_units_data) == [0]
    departing = [
        (d.event.name, d.event.relation_remote_unit_id)
        for d in trace
        if d.unit_name == 'provider/1'
    ]
    assert departing == [
        ('db_relation_departed', 0),
        ('db_relation_departed', 1),
        ('db_relation_broken', None),
        ('stop', None),
        ('remove', None),
    ]


# Propagation


class ChattyProvider(ops.CharmBase):
    """Bumps a counter in its databag whenever the other side changes."""

    def __init__(self, framework: ops.Framework):
        super().__init__(framework)
        framework.observe(self.on['db'].relation_changed, self._on_changed)

    def _on_changed(self, event: ops.RelationChangedEvent):
        databag = event.relation.data[self.unit]
        databag['n'] = str(int(databag.get('n', '0')) + 1)


class FlipFlop(ops.CharmBase):
    """The provider flips the other side's value and the requirer copies it: a cycle."""

    def __init__(self, framework: ops.Framework):
        super().__init__(framework)
        framework.observe(self.on['db'].relation_changed, self._on_changed)

    def _on_changed(self, event: ops.RelationChangedEvent):
        assert event.unit is not None
        other = event.relation.data[event.unit].get('v', '0')
        if self.app.name == 'provider':
            other = '1' if other == '0' else '0'
        event.relation.data[self.unit]['v'] = other


def test_settle_reports_a_cross_application_loop(juju: testing.Juju):
    prov = juju.deploy(testing.CharmSpec(FlipFlop, meta=PROVIDER_META))
    req = juju.deploy(testing.CharmSpec(FlipFlop, meta=REQUIRER_META))
    juju.integrate(prov, req)
    with pytest.raises(testing.errors.JujuError, match='same State') as exc_info:
        juju.settle()
    assert 'db_relation_changed on' in str(exc_info.value)


def test_settle_gives_up_on_charms_that_never_converge(juju: testing.Juju):
    prov = juju.deploy(testing.CharmSpec(ChattyProvider, meta=PROVIDER_META))
    req = juju.deploy(testing.CharmSpec(ChattyProvider, meta=REQUIRER_META))
    juju.integrate(prov, req)
    with pytest.raises(testing.errors.JujuError, match='Did not converge after 200 events'):
        juju.settle()


def test_only_the_leader_can_write_application_data(
    juju: testing.Juju, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv('SCENARIO_BARE_CHARM_ERRORS', raising=False)

    class Writer(ops.CharmBase):
        def __init__(self, framework: ops.Framework):
            super().__init__(framework)
            framework.observe(self.on['db'].relation_joined, self._on_joined)

        def _on_joined(self, event: ops.RelationJoinedEvent):
            event.relation.data[self.app]['by'] = self.unit.name

    prov = juju.deploy(testing.CharmSpec(Writer, meta=PROVIDER_META), num_units=2)
    req = juju.deploy(requirer())
    juju.integrate(prov, req)
    # ops refuses the write on the follower, as Juju would, so the hook fails.
    with pytest.raises(testing.errors.JujuError, match='provider/1') as exc_info:
        juju.settle()
    uncaught = exc_info.value.__cause__
    assert isinstance(uncaught, testing.errors.UncaughtCharmError)
    assert isinstance(uncaught.__cause__, ops.RelationDataAccessError)
    assert prov.units[1].state.unit_status == testing.ErrorStatus(
        'hook failed: "db-relation-joined"'
    )


class FailingInstall(ops.CharmBase):
    """Changes its status and its peer data, then raises, on install."""

    def __init__(self, framework: ops.Framework):
        super().__init__(framework)
        framework.observe(self.on.install, self._on_install)
        framework.observe(self.on.config_changed, self._on_config_changed)

    def _on_install(self, _: ops.InstallEvent):
        self.unit.status = ops.MaintenanceStatus('installing')
        raise RuntimeError('install went wrong')

    def _on_config_changed(self, _: ops.ConfigChangedEvent):
        self.unit.status = ops.ActiveStatus('configured')


FAILING_META: dict[str, Any] = {
    'name': 'failing',
    'config': {'options': {'x': {'type': 'string'}}},
}


def test_a_charm_that_raises_puts_its_unit_in_error(
    juju: testing.Juju, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv('SCENARIO_BARE_CHARM_ERRORS', raising=False)
    failing = juju.deploy(testing.CharmSpec(FailingInstall, meta=FAILING_META))
    with pytest.raises(testing.errors.JujuError, match='failing/0') as exc_info:
        juju.settle()
    uncaught = exc_info.value.__cause__
    assert isinstance(uncaught, testing.errors.UncaughtCharmError)
    assert isinstance(uncaught.__cause__, RuntimeError)
    assert 'install went wrong' in str(exc_info.value)
    # The status the charm set before raising is discarded with everything else.
    assert failing.leader.state.unit_status == testing.ErrorStatus('hook failed: "install"')


def test_bare_charm_errors_change_the_cause_but_not_the_outcome(
    juju: testing.Juju, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv('SCENARIO_BARE_CHARM_ERRORS', '1')
    failing = juju.deploy(testing.CharmSpec(FailingInstall, meta=FAILING_META))
    with pytest.raises(testing.errors.JujuError, match='failing/0') as exc_info:
        juju.settle()
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert 'UncaughtCharmError' not in str(exc_info.value)
    assert failing.leader.state.unit_status == testing.ErrorStatus('hook failed: "install"')


def test_a_unit_in_error_gets_no_more_events_and_the_rest_settle(juju: testing.Juju):
    failing = juju.deploy(testing.CharmSpec(FailingInstall, meta=FAILING_META))
    prov = juju.deploy(provider())
    req = juju.deploy(requirer())
    juju.integrate(prov, req)
    with pytest.raises(testing.errors.JujuError):
        juju.settle()
    assert relation(req.leader).remote_app_data == {'greeting': 'hello'}

    juju.config(failing, {'x': 'y'})
    trace = juju.settle()  # Doesn't raise: no unit went into error this time.
    assert [d for d in trace if d.unit_name == failing.leader.name] == []
    assert failing.leader.state.unit_status == testing.ErrorStatus('hook failed: "install"')


def test_the_trace_records_the_charm_s_traceback(juju: testing.Juju):
    failing = juju.deploy(testing.CharmSpec(FailingInstall, meta=FAILING_META))
    with pytest.raises(testing.errors.JujuError):
        juju.settle()
    (dispatch,) = [d for d in juju._state.trace if d.error is not None]
    assert dispatch.unit_name == failing.leader.name
    assert dispatch.event.name == 'install'
    assert dispatch.error is not None
    assert 'RuntimeError: install went wrong' in dispatch.error
    assert all(d.error is None for d in juju._state.trace if d is not dispatch)


@pytest.mark.parametrize('bare', [False, True])
def test_an_isolated_charm_that_raises_puts_its_unit_in_error(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, bare: bool
):
    if bare:
        monkeypatch.setenv('SCENARIO_BARE_CHARM_ERRORS', '1')
    else:
        monkeypatch.delenv('SCENARIO_BARE_CHARM_ERRORS', raising=False)
    root = tmp_path / 'failing'
    (root / 'src').mkdir(parents=True)
    (root / 'metadata.yaml').write_text('name: failing\n')
    (root / 'src' / 'charm.py').write_text(
        'import ops\n'
        '\n'
        '\n'
        'class Failing(ops.CharmBase):\n'
        '    def __init__(self, framework):\n'
        '        super().__init__(framework)\n'
        '        framework.observe(self.on.install, self._on_install)\n'
        '\n'
        '    def _on_install(self, _):\n'
        "        raise RuntimeError('install went wrong')\n"
        '\n'
        "if __name__ == '__main__':\n"
        '    ops.main(Failing)\n'
    )
    with testing.Juju() as juju:
        failing = juju._deploy(root, python_executable=sys.executable)
        with pytest.raises(testing.errors.JujuError, match='install went wrong') as exc_info:
            juju.settle()
        assert failing.leader.state.unit_status == testing.ErrorStatus('hook failed: "install"')
    assert ('UncaughtCharmError' in str(exc_info.value)) is not bare


def test_a_follower_application_data_write_that_bypasses_ops_is_refused(juju: testing.Juju):
    prov = juju.deploy(provider(), num_units=2)
    req = juju.deploy(requirer())
    juju.integrate(prov, req)
    runner = prov._runner
    original = runner.run

    def run(unit_id: int, event: Any, state: testing.State, secret_seed: str) -> testing.State:
        out = original(unit_id, event, state, secret_seed)
        if unit_id == 1 and event.name == 'db_relation_created':
            view = next(iter(out.relations))
            cast('dict[str, str]', view.local_app_data)['sneaky'] = 'yes'
        return out

    runner.run = run
    with pytest.raises(testing.errors.JujuError, match='provider/1 is not the leader'):
        juju.settle()


def test_application_status_is_shared_with_followers(juju: testing.Juju):
    class Status(ops.CharmBase):
        def __init__(self, framework: ops.Framework):
            super().__init__(framework)
            framework.observe(self.on.start, self._on_start)

        def _on_start(self, _: ops.StartEvent):
            if self.unit.is_leader():
                self.app.status = ops.ActiveStatus('serving')

    app = juju.deploy(testing.CharmSpec(Status, meta={'name': 'status'}), num_units=2)
    juju.settle()
    assert app.units[1].state.app_status == testing.ActiveStatus('serving')


def test_the_new_leader_keeps_the_application_status():
    class Status(ops.CharmBase):
        def __init__(self, framework: ops.Framework):
            super().__init__(framework)
            framework.observe(self.on.start, self._on_start)

        def _on_start(self, _: ops.StartEvent):
            if self.unit.is_leader():
                self.app.status = ops.ActiveStatus('serving')

    with testing.Juju(type='lxd') as juju:
        app = juju.deploy(testing.CharmSpec(Status, meta={'name': 'status'}), num_units=2)
        juju.settle()
        juju.remove_unit(app.leader)
        juju.settle()
        assert app.leader.id == 1
        assert app.leader.state.app_status == testing.ActiveStatus('serving')


# Ordering


def test_applications_take_turns(juju: testing.Juju):
    juju.deploy(provider())
    juju.deploy(requirer())
    trace = juju.settle()
    assert [d.unit_name for d in trace[:4]] == [
        'provider/0',
        'requirer/0',
        'provider/0',
        'requirer/0',
    ]


def test_a_waiting_changed_event_is_not_queued_twice(juju: testing.Juju):
    # A config change before the first settle is covered by the
    # config-changed in the startup sequence, which sees the new value.
    meta = {**PROVIDER_META, 'config': {'options': {'x': {'type': 'string'}}}}
    app = juju.deploy(provider(meta))
    juju.config(app, {'x': 'y'})
    trace = juju.settle()
    assert [d.event.name for d in trace].count('config_changed') == 1


# Secrets


@pytest.fixture
def db_and_web(juju: testing.Juju) -> tuple[testing.App, testing.App]:
    db = juju.deploy(DBSERVER, num_units=2)
    web = juju.deploy(WEBAPP, num_units=2)
    juju.integrate(web, db)
    juju.settle()
    return db, web


def test_a_granted_secret_is_readable_on_the_other_side(
    juju: testing.Juju, db_and_web: tuple[testing.App, testing.App]
):
    db, web = db_and_web
    owned = [s for s in db.leader.state.secrets if s.owner == 'app']
    assert len(owned) == 1
    for unit in web.units:
        (secret,) = unit.state.secrets
        assert secret.id == owned[0].id
        assert secret.owner is None
        assert secret.tracked_content == {'password': 'first'}
        assert unit.state.unit_status == testing.ActiveStatus(
            'db=dbserver.example:5432 password=first hosts=dbserver/0,dbserver/1'
        )
    # The other units of the owning application see it as the application's.
    assert [s.owner for s in db.units[1].state.secrets] == ['app']


def test_new_secret_content_reaches_the_other_side(
    juju: testing.Juju, db_and_web: tuple[testing.App, testing.App]
):
    db, web = db_and_web
    juju.config(db, {'password': 'second'})
    trace = juju.settle()
    for unit in web.units:
        assert ('secret_changed', unit.name) in [(d.event.name, d.unit_name) for d in trace]
        assert 'password=second' in unit.state.unit_status.message
        (secret,) = unit.state.secrets
        assert secret.tracked_content == secret.latest_content == {'password': 'second'}
    # Once every reader tracks revision 2, the owner is told revision 1 is unused.
    removes = [d for d in trace if d.event.name == 'secret_remove']
    assert [(d.unit_name, d.event.secret_revision) for d in removes] == [('dbserver/0', 1)]
    assert db.leader.state.unit_status == testing.ActiveStatus('removed revision 1')


def test_removing_the_relation_takes_the_secret_away(
    juju: testing.Juju, db_and_web: tuple[testing.App, testing.App]
):
    db, web = db_and_web
    juju.remove_relation(db, web)
    juju.settle()
    for unit in web.units:
        assert unit.state.secrets == frozenset()
        assert unit.state.unit_status == testing.BlockedStatus('no database')
    (secret,) = [s for s in db.leader.state.secrets if s.owner == 'app']
    assert secret.remote_grants == {}


def test_a_secret_granted_over_a_removed_relation_is_readable_until_broken(
    juju: testing.Juju,
):
    # Juju keeps a relation, and the access granted over it, until its last
    # unit has left it, after that unit's relation-broken.
    class Granter(ops.CharmBase):
        def __init__(self, framework: ops.Framework):
            super().__init__(framework)
            framework.observe(self.on['db'].relation_created, self._on_created)

        def _on_created(self, event: ops.RelationCreatedEvent):
            if self.unit.is_leader():
                secret = self.app.add_secret({'key': 'value'})
                secret.grant(event.relation)
                event.relation.data[self.app]['secret'] = secret.id or ''

    class Reader(ops.CharmBase):
        _stored = ops.StoredState()

        def __init__(self, framework: ops.Framework):
            super().__init__(framework)
            self._stored.set_default(secret='', seen=[])
            framework.observe(self.on['db'].relation_changed, self._on_changed)
            framework.observe(self.on['db'].relation_departed, self._read)
            framework.observe(self.on['db'].relation_broken, self._read)

        def _on_changed(self, event: ops.RelationChangedEvent):
            assert event.app is not None
            self._stored.secret = event.relation.data[event.app].get('secret', '')

        def _read(self, event: ops.RelationEvent):
            try:
                value = self.model.get_secret(id=self._stored.secret).get_content()['key']
            except (ops.SecretNotFoundError, ops.ModelError) as e:
                value = type(e).__name__
            self._stored.seen.append(f'{event.handle.kind}={value}')
            self.unit.status = ops.ActiveStatus(' '.join(self._stored.seen))

    prov = juju.deploy(testing.CharmSpec(Granter, meta=PROVIDER_META))
    req = juju.deploy(testing.CharmSpec(Reader, meta=REQUIRER_META))
    juju.integrate(prov, req)
    juju.settle()
    juju.remove_relation(prov, req)
    trace = juju.settle()
    # The provider leaves the relation first, and the secret is still readable.
    order = [(d.unit_name, d.event.name) for d in trace]
    assert order.index(('provider/0', 'db_relation_broken')) < order.index((
        'requirer/0',
        'db_relation_broken',
    ))
    assert req.leader.state.unit_status == testing.ActiveStatus(
        'db_relation_departed=value db_relation_broken=value'
    )
    # Once both have left, the grant and the secret are gone.
    assert req.leader.state.secrets == frozenset()
    assert prov.leader.state.secrets
    assert all(s.remote_grants == {} for s in prov.leader.state.secrets)


def test_revoking_a_grant_takes_the_secret_away(juju: testing.Juju):
    class Revoker(ops.CharmBase):
        def __init__(self, framework: ops.Framework):
            super().__init__(framework)
            framework.observe(self.on['db'].relation_created, self._on_created)
            framework.observe(self.on.config_changed, self._on_config_changed)

        def _on_created(self, event: ops.RelationCreatedEvent):
            if self.unit.is_leader():
                secret = self.app.add_secret({'key': 'value'}, label='s')
                secret.grant(event.relation)

        def _on_config_changed(self, _: ops.ConfigChangedEvent):
            relation = self.model.get_relation('db')
            if relation is not None and self.config.get('revoke'):
                self.model.get_secret(label='s').revoke(relation)

    options = {'revoke': {'type': 'boolean', 'default': False}}
    meta = {**PROVIDER_META, 'config': {'options': options}}
    prov = juju.deploy(testing.CharmSpec(Revoker, meta=meta))
    req = juju.deploy(requirer(), num_units=2)
    juju.integrate(prov, req)
    juju.settle()
    assert all(len(u.state.secrets) == 1 for u in req.units)
    juju.config(prov, {'revoke': True})
    juju.settle()
    assert all(u.state.secrets == frozenset() for u in req.units)


def test_secret_ids_are_the_same_on_every_run():
    def run() -> list[str]:
        with testing.Juju(model_name='m', uuid='00000000-0000-4000-8000-000000000001') as j:
            db = j.deploy(DBSERVER)
            web = j.deploy(WEBAPP)
            j.integrate(web, db)
            j.settle()
            return sorted(s.id for s in db.leader.state.secrets)

    first = run()
    assert len(first) == 1
    assert first[0].startswith('secret:')
    assert run() == first


# Charms from different sources


class StandInDb(ops.CharmBase):
    """What a charm library's stand-in for the database would do: answer the request."""

    def __init__(self, framework: ops.Framework):
        super().__init__(framework)
        framework.observe(self.on['database'].relation_joined, self._on_joined)

    def _on_joined(self, event: ops.RelationJoinedEvent):
        event.relation.data[self.unit]['host'] = 'stand-in'
        if self.unit.is_leader():
            secret = self.app.add_secret({'password': 'from-stand-in'})
            secret.grant(event.relation)
            event.relation.data[self.app]['endpoint'] = 'stand-in:5432'
            event.relation.data[self.app]['secret-id'] = secret.id or ''


STAND_IN_META = {'name': 'db-stand-in', 'provides': {'database': {'interface': 'dbtest'}}}


def test_a_charm_spec_stand_in_relates_to_a_charm_on_disk(juju: testing.Juju):
    calls: list[str] = []

    @contextlib.contextmanager
    def mocking():
        calls.append('open')
        yield

    db = juju.deploy(testing.CharmSpec(StandInDb, meta=STAND_IN_META, mocking=mocking))
    web = juju.deploy(WEBAPP)
    juju.integrate(web, db)
    juju.settle()
    assert web.leader.state.unit_status == testing.ActiveStatus(
        'db=stand-in:5432 password=from-stand-in hosts=stand-in'
    )
    assert calls  # The stand-in's own mocking was open around its dispatches.


@pytest.mark.parametrize('isolated', ['webapp', 'dbserver'])
def test_relations_reach_a_charm_in_a_worker(isolated: str):
    with Juju(model_name='m') as juju:

        def kwargs(name: str) -> dict[str, Any]:
            return {'python_executable': sys.executable} if name == isolated else {}

        db = juju._deploy(DBSERVER, num_units=2, **kwargs('dbserver'))
        web = juju._deploy(WEBAPP, num_units=2, **kwargs('webapp'))
        juju.integrate(web, db)
        juju.settle()
        for unit in web.units:
            assert unit.state.unit_status == testing.ActiveStatus(
                'db=dbserver.example:5432 password=first hosts=dbserver/0,dbserver/1'
            )
        juju.config(db, {'password': 'second'})
        juju.settle()
        for unit in web.units:
            assert 'password=second' in unit.state.unit_status.message
        for unit in db.units:
            assert unit.state.unit_status.message.startswith(('clients=', 'removed revision'))


# User secrets


class UserSecretReader(ops.CharmBase):
    """Reads the secret named by its config, and reports its content in its status."""

    def __init__(self, framework: ops.Framework):
        super().__init__(framework)
        framework.observe(self.on.config_changed, self._report)
        framework.observe(self.on.secret_changed, self._on_secret_changed)

    def _report(self, _: ops.EventBase):
        secret_id = self.config.get('secret')
        if not secret_id:
            self.unit.status = ops.WaitingStatus('no secret')
            return
        try:
            content = self.model.get_secret(id=str(secret_id)).get_content()
        except (ops.SecretNotFoundError, ops.ModelError):
            self.unit.status = ops.BlockedStatus('cannot read secret')
            return
        self.unit.status = ops.ActiveStatus(content['password'])

    def _on_secret_changed(self, event: ops.SecretChangedEvent):
        content = event.secret.get_content(refresh=True)
        self.unit.status = ops.ActiveStatus(content['password'])


READER_META: dict[str, Any] = {
    'name': 'reader',
    'config': {'options': {'secret': {'type': 'secret'}}},
}


def test_a_user_secret_is_only_readable_once_granted(juju: testing.Juju):
    reader = juju.deploy(testing.CharmSpec(UserSecretReader, meta=READER_META), num_units=2)
    uri = juju.add_secret('db-password', {'password': 'one'}, info='for the db')
    juju.config(reader, {'secret': uri})
    juju.settle()
    assert reader.leader.state.unit_status == testing.BlockedStatus('cannot read secret')

    juju.grant_secret('db-password', reader)
    for unit in reader.units:
        assert any(s.id == uri for s in unit.state.secrets)


def test_updating_a_user_secret_notifies_its_readers(juju: testing.Juju):
    reader = juju.deploy(testing.CharmSpec(UserSecretReader, meta=READER_META), num_units=2)
    uri = juju.add_secret('db-password', {'password': 'one'})
    juju.grant_secret(uri, reader)
    juju.config(reader, {'secret': uri})
    juju.settle()
    assert [u.state.unit_status for u in reader.units] == [testing.ActiveStatus('one')] * 2

    juju.update_secret('db-password', {'password': 'two'})
    trace = juju.settle()
    assert sorted(d.unit_name for d in trace if d.event.name == 'secret_changed') == [
        'reader/0',
        'reader/1',
    ]
    assert [u.state.unit_status for u in reader.units] == [testing.ActiveStatus('two')] * 2


class SecretErrorRecorder(ops.CharmBase):
    """Reports which exception reading the configured secret raises."""

    def __init__(self, framework: ops.Framework):
        super().__init__(framework)
        framework.observe(self.on.config_changed, self._on_config_changed)

    def _on_config_changed(self, _: ops.EventBase):
        try:
            self.model.get_secret(id=str(self.config['secret'])).get_content()
        except ops.SecretNotFoundError:
            self.unit.status = ops.BlockedStatus('not found')
        except ops.ModelError as e:
            self.unit.status = ops.BlockedStatus(f'model error: {str(e).strip()}')
        else:
            self.unit.status = ops.ActiveStatus('read')


def test_an_ungranted_user_secret_is_permission_denied_not_not_found(juju: testing.Juju):
    # Juju answers "permission denied" for a secret that exists but isn't granted,
    # which ops raises as ModelError; only a secret that doesn't exist is
    # SecretNotFoundError.
    reader = juju.deploy(testing.CharmSpec(SecretErrorRecorder, meta=READER_META))
    uri = juju.add_secret('db-password', {'password': 'one'})
    juju.config(reader, {'secret': uri})
    juju.settle()
    assert reader.leader.state.unit_status == testing.BlockedStatus(
        'model error: ERROR permission denied'
    )

    juju.config(reader, {'secret': 'secret:d0000000000000000000'})
    juju.settle()
    assert reader.leader.state.unit_status == testing.BlockedStatus('not found')

    juju.grant_secret(uri, reader)
    juju.config(reader, {'secret': uri})
    juju.settle()
    assert reader.leader.state.unit_status == testing.ActiveStatus('read')


def test_removing_a_user_secret_takes_it_from_every_unit(juju: testing.Juju):
    reader = juju.deploy(testing.CharmSpec(UserSecretReader, meta=READER_META))
    uri = juju.add_secret('db-password', {'password': 'one'})
    juju.grant_secret(uri, [reader])
    juju.settle()
    juju.remove_secret(uri)
    assert all(s.id != uri for s in reader.leader.state.secrets)


def test_user_secret_ids_are_the_same_on_every_run():
    with testing.Juju() as first:
        first_ids = [first.add_secret('a', {'k': 'v'}), first.add_secret('b', {'k': 'v'})]
    # The same test gets the same model UUID, so the same IDs.
    with testing.Juju() as second:
        second_ids = [second.add_secret('a', {'k': 'v'}), second.add_secret('b', {'k': 'v'})]
    assert first_ids == second_ids
    assert first_ids[0] != first_ids[1]


def test_user_secret_errors(juju: testing.Juju):
    juju.add_secret('a', {'k': 'v'})
    with pytest.raises(testing.errors.JujuError, match='already exists'):
        juju.add_secret('a', {'k': 'v'})
    with pytest.raises(testing.errors.JujuError, match='No secret'):
        juju.update_secret('nope', {'k': 'v'})
    with pytest.raises(testing.errors.JujuError, match='needs some content'):
        juju.add_secret('b', {})


# Addresses


def test_each_unit_has_its_own_address_in_relation_data_and_networks(juju: testing.Juju):
    prov = juju.deploy(provider(), num_units=2)
    req = juju.deploy(requirer())
    juju.integrate(prov, req)
    juju.settle()
    seen = relation(req.leader).remote_units_data
    addresses = {
        unit_id: _charm_mocking.unit_address(juju.name, f'provider/{unit_id}')
        for unit_id in (0, 1)
    }
    assert addresses[0] != addresses[1]
    for unit_id, address in addresses.items():
        assert seen[unit_id]['ingress-address'] == address
        assert seen[unit_id]['private-address'] == address
        assert seen[unit_id]['egress-subnets'] == f'{address}/32'
    (network,) = [n for n in prov.units[1].state.networks if n.binding_name == 'db']
    assert network.ingress_addresses == [addresses[1]]


def test_a_template_network_is_what_juju_writes_to_relation_data(juju: testing.Juju):
    template = testing.State(
        networks={
            testing.Network(
                'db',
                [testing.BindAddress([testing.Address('192.0.2.7')])],
                ingress_addresses=['203.0.113.7'],
                egress_subnets=['203.0.113.0/24'],
            )
        }
    )
    prov = juju.deploy(provider(), state_template=template)
    req = juju.deploy(requirer())
    juju.integrate(prov, req)
    juju.settle()
    assert relation(req.leader).remote_units_data[0] == {
        'name': 'provider/0',
        'ingress-address': '203.0.113.7',
        'private-address': '192.0.2.7',
        'egress-subnets': '203.0.113.0/24',
    }


def test_a_remote_application_databag_change_has_no_remote_unit(juju: testing.Juju):
    # Juju runs the remote application's databag change as its own
    # relation-changed, with no remote unit, and a unit databag change as
    # another, naming the unit.
    prov = juju.deploy(provider())
    req = juju.deploy(requirer())
    juju.integrate(prov, req)
    trace = juju.settle()
    changed = [
        (d.event.relation_remote_unit_id, d.event.relation_remote_app_only)
        for d in trace
        if d.unit_name == req.leader.name and d.event.name == 'db_relation_changed'
    ]
    assert (None, True) in changed
    assert (0, False) in changed
