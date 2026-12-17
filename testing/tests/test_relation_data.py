# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

from __future__ import annotations

import dataclasses
import json

import pydantic
import pytest
from scenario import Context, Relation, State, decode_relation_data, encode_relation_data

import ops


@dataclasses.dataclass
class Endpoint:
    host: str
    port: int = 5432
    api_url: str | None = dataclasses.field(default=None, metadata={'alias': 'api-url'})


class EndpointModel(pydantic.BaseModel):
    host: str
    port: int = 5432
    api_url: str | None = pydantic.Field(default=None, alias='api-url')


class Plain:
    host: str
    port: int

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port

    def address(self) -> str:
        return f'{self.host}:{self.port}'


def test_encode_dataclass():
    data = encode_relation_data(Endpoint('db.local', api_url='https://db.local'))
    assert data == {'host': '"db.local"', 'port': '5432', 'api-url': '"https://db.local"'}


def test_encode_pydantic():
    obj = EndpointModel.model_validate({'host': 'db.local', 'api-url': 'https://db.local'})
    data = encode_relation_data(obj)
    assert data == {'host': '"db.local"', 'port': '5432', 'api-url': '"https://db.local"'}


def test_encode_annotated_class():
    assert encode_relation_data(Plain('db.local', 1)) == {'host': '"db.local"', 'port': '1'}


def test_encode_mapping():
    data = encode_relation_data({'host': 'db.local', 'ports': [1, 2], 'tls': True})
    assert data == {'host': '"db.local"', 'ports': '[1, 2]', 'tls': 'true'}


def test_encode_custom_encoder():
    data = encode_relation_data(Endpoint('db.local'), encoder=str)
    assert data == {'host': 'db.local', 'port': '5432', 'api-url': 'None'}


@pytest.mark.parametrize('cls', [Endpoint, EndpointModel])
def test_decode_data_class(cls: type[Endpoint | EndpointModel]):
    raw = {'host': '"db.local"', 'port': '1', 'api-url': '"https://db.local"', 'other': '"x"'}
    obj = decode_relation_data(cls, raw)
    assert isinstance(obj, cls)
    assert obj.host == 'db.local'
    assert obj.port == 1
    assert obj.api_url == 'https://db.local'


def test_decode_dict():
    raw = {'host': '"db.local"', 'ports': '[1, 2]', 'tls': 'true'}
    assert decode_relation_data(dict, raw) == {'host': 'db.local', 'ports': [1, 2], 'tls': True}


def test_decode_custom_decoder_and_kwargs():
    raw = {'host': 'db.local'}
    obj = decode_relation_data(Endpoint, raw, decoder=lambda v: v, port=1)
    assert obj == Endpoint('db.local', port=1)


def test_decode_kwarg_named_data():
    # ``data`` is positional-only, so a class can still take a ``data`` argument.
    @dataclasses.dataclass
    class WithData:
        data: str
        host: str = ''

    obj = decode_relation_data(WithData, {'host': '"db.local"'}, data='x')
    assert obj == WithData(data='x', host='db.local')


def test_round_trip():
    endpoint = Endpoint('db.local', 1)
    assert decode_relation_data(Endpoint, encode_relation_data(endpoint)) == endpoint
    plain = decode_relation_data(Plain, encode_relation_data(Plain('db.local', 1)))
    assert plain.address() == 'db.local:1'


class RelayCharm(ops.CharmBase):
    """Read the remote app's endpoint and publish it, with the port bumped, as our own."""

    def __init__(self, framework: ops.Framework):
        super().__init__(framework)
        framework.observe(self.on['db'].relation_changed, self._on_db_changed)

    def _on_db_changed(self, event: ops.RelationChangedEvent):
        assert event.app is not None
        endpoint = event.relation.load(Endpoint, event.app)
        endpoint.port += 1
        event.relation.save(endpoint, self.app)


def test_matches_relation_load_and_save():
    ctx = Context(RelayCharm, meta={'name': 'relay', 'requires': {'db': {'interface': 'db'}}})
    relation = Relation(
        'db',
        remote_app_data=encode_relation_data(Endpoint('db.local', api_url='https://db.local')),
    )
    state_out = ctx.run(
        ctx.on.relation_changed(relation), State(leader=True, relations={relation})
    )

    local_app_data = state_out.get_relation(relation.id).local_app_data
    assert decode_relation_data(Endpoint, local_app_data) == Endpoint(
        'db.local', port=5433, api_url='https://db.local'
    )
    assert decode_relation_data(dict, local_app_data) == {
        'host': 'db.local',
        'port': 5433,
        'api-url': 'https://db.local',
    }
    assert local_app_data == encode_relation_data({
        'host': 'db.local',
        'port': 5433,
        'api-url': 'https://db.local',
    })
    # The encoding is plain JSON, so a hand-written test would see the same data.
    assert json.loads(local_app_data['port']) == 5433
