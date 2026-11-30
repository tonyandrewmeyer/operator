# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

"""Tests for Juju.trigger_secret_rotation, and reading another application's secrets."""

from __future__ import annotations

from typing import Any

import pytest

import ops
from ops import testing

JujuError = testing.errors.JujuError

OWNER_META: dict[str, Any] = {
    'name': 'owner',
    'provides': {'creds': {'interface': 'secret-id'}},
    'config': {
        'options': {
            'rotate': {'type': 'boolean', 'default': True},
            'grant': {'type': 'boolean', 'default': True},
        }
    },
}
CONSUMER_META: dict[str, Any] = {
    'name': 'consumer',
    'requires': {'creds': {'interface': 'secret-id'}},
}


class Owner(ops.CharmBase):
    """Creates a secret on install, shares its ID, and rotates it if configured to."""

    def __init__(self, framework: ops.Framework):
        super().__init__(framework)
        framework.observe(self.on.install, self._on_install)
        framework.observe(self.on['creds'].relation_joined, self._on_joined)
        framework.observe(self.on.secret_rotate, self._on_rotate)

    def _on_install(self, _: ops.EventBase):
        if self.unit.is_leader():
            self.app.add_secret(
                {'password': 'one'}, label='creds', rotate=ops.SecretRotate.MONTHLY
            )
            self.app.add_secret({'password': 'still'}, label='static')

    def _on_joined(self, event: ops.RelationJoinedEvent):
        if not self.unit.is_leader():
            return
        secret = self.model.get_secret(label='creds')
        if self.config['grant']:
            secret.grant(event.relation)
        # A secret got by label has no ID until something looks it up.
        event.relation.data[self.app]['secret-id'] = secret.get_info().id

    def _on_rotate(self, event: ops.SecretRotateEvent):
        if self.config['rotate']:
            event.secret.set_content({'password': 'two'})


class Consumer(ops.CharmBase):
    """Reads the shared secret, and reports what it reads or how reading failed."""

    def __init__(self, framework: ops.Framework):
        super().__init__(framework)
        framework.observe(self.on['creds'].relation_changed, self._read)
        framework.observe(self.on.secret_changed, self._on_changed)

    def _read(self, event: ops.RelationChangedEvent):
        secret_id = event.relation.data[event.relation.app].get('secret-id')
        if not secret_id:
            return
        try:
            content = self.model.get_secret(id=secret_id).get_content()
        except ops.SecretNotFoundError:
            self.unit.status = ops.BlockedStatus('not found')
        except ops.ModelError as e:
            self.unit.status = ops.BlockedStatus(f'model error: {str(e).strip()}')
        else:
            self.unit.status = ops.ActiveStatus(content['password'])

    def _on_changed(self, event: ops.SecretChangedEvent):
        self.unit.status = ops.ActiveStatus(event.secret.get_content(refresh=True)['password'])


@pytest.fixture
def juju():
    with testing.Juju(model_name='rotation-model') as j:
        yield j


def deploy(juju: testing.Juju, **config: Any) -> tuple[testing.App, testing.App]:
    owner = juju.deploy(testing.CharmSpec(Owner, meta=OWNER_META), config=config)
    consumer = juju.deploy(testing.CharmSpec(Consumer, meta=CONSUMER_META))
    juju.integrate(owner, consumer)
    juju.settle()
    return owner, consumer


def creds(app: testing.App) -> str:
    (secret,) = [s for s in app.leader.state.secrets if s.label == 'creds']
    return secret.id


def test_rotation_runs_secret_rotate_on_the_owner_and_readers_see_the_new_revision(
    juju: testing.Juju,
):
    owner, consumer = deploy(juju)
    assert consumer.leader.state.unit_status == testing.ActiveStatus('one')
    juju.trigger_secret_rotation(creds(owner))
    trace = juju.settle()
    assert [(d.unit_name, d.event.name) for d in trace][:1] == [('owner/0', 'secret_rotate')]
    assert ('consumer/0', 'secret_changed') in [(d.unit_name, d.event.name) for d in trace]
    assert consumer.leader.state.unit_status == testing.ActiveStatus('two')


def test_a_rotate_handler_that_makes_no_revision_changes_nothing_for_readers(
    juju: testing.Juju,
):
    owner, consumer = deploy(juju, rotate=False)
    juju.trigger_secret_rotation(creds(owner))
    trace = juju.settle()
    assert [d.event.name for d in trace] == ['secret_rotate']
    assert consumer.leader.state.unit_status == testing.ActiveStatus('one')


def test_a_secret_with_no_rotation_policy_never_rotates(juju: testing.Juju):
    owner, _ = deploy(juju)
    (static,) = [s for s in owner.leader.state.secrets if s.label == 'static']
    with pytest.raises(JujuError, match='no rotation policy'):
        juju.trigger_secret_rotation(static.id)
    with pytest.raises(JujuError, match='No charm owns'):
        juju.trigger_secret_rotation('secret:d0000000000000000000')


def test_reading_another_application_s_ungranted_secret_is_permission_denied(
    juju: testing.Juju,
):
    # As for a user secret: Juju answers "permission denied", which ops raises
    # as ModelError, not SecretNotFoundError.
    _, consumer = deploy(juju, grant=False)
    assert consumer.leader.state.unit_status == testing.BlockedStatus(
        'model error: ERROR permission denied'
    )
