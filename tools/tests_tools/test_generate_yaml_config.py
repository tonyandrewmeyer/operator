# Copyright 2025 Canonical Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import dataclasses
import datetime
import enum
import textwrap
from typing import ClassVar, Optional, Union

import ops_tools
import pydantic
import pydantic.dataclasses
import pytest
import yaml

import ops


class MyConfig:
    basic_bool: bool
    basic_int: int
    basic_float: float
    basic_str: str

    my_bool: bool = False
    """A Boolean value."""

    my_int: int = 42
    """A positive integer value."""

    my_float: float = 3.14
    """A floating point value."""

    my_str: str = 'foo'
    """A string value."""

    my_secret: ops.Secret | None = None
    """A user secret."""

    my_date: datetime.date = datetime.date(2023, 9, 4)
    """A date value."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class MyDataclassConfig:
    basic_bool: bool
    basic_int: int
    basic_float: float
    basic_str: str

    my_bool: bool = False
    """A Boolean value."""

    my_int: int = 42
    """A positive integer value."""

    my_float: float = 3.14
    """A floating point value."""

    my_str: str = 'foo'
    """A string value."""

    my_secret: ops.Secret | None = None
    """A user secret."""

    my_date: datetime.date = datetime.date(2023, 9, 4)
    """A date value."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class MyExplicitDataclassConfig:
    basic_bool: bool
    basic_int: int
    basic_float: float
    basic_str: str
    my_bool: bool = dataclasses.field(default=False, metadata={'description': 'A Boolean value.'})
    my_int: int = dataclasses.field(
        default=42, metadata={'description': 'A positive integer value.'}
    )
    my_float: float = dataclasses.field(
        default=3.14, metadata={'description': 'A floating point value.'}
    )
    my_str: str = dataclasses.field(default='foo', metadata={'description': 'A string value.'})
    my_secret: ops.Secret | None = dataclasses.field(
        default=None, metadata={'description': 'A user secret.'}
    )
    my_date: datetime.date = dataclasses.field(
        default=datetime.date(2023, 9, 4), metadata={'description': 'A date value.'}
    )


@pydantic.dataclasses.dataclass(frozen=True, config={'arbitrary_types_allowed': True})
class MyPydanticDataclassConfig:
    basic_bool: bool
    basic_int: int
    basic_float: float
    basic_str: str
    my_bool: bool = pydantic.Field(False, description='A Boolean value.')
    my_int: int = pydantic.Field(42, description='A positive integer value.')
    my_float: float = pydantic.Field(3.14, description='A floating point value.')
    my_str: str = pydantic.Field('foo', description='A string value.')
    my_secret: ops.Secret | None = pydantic.Field(None, description='A user secret.')
    my_date: datetime.date = pydantic.Field(datetime.date(2023, 9, 4), description='A date value.')


class MyPydanticBaseModelConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True, frozen=True)

    basic_bool: bool
    basic_int: int
    basic_float: float
    basic_str: str
    my_bool: bool = pydantic.Field(False, description='A Boolean value.')
    my_int: int = pydantic.Field(42, description='A positive integer value.')
    my_float: float = pydantic.Field(3.14, description='A floating point value.')
    my_str: str = pydantic.Field('foo', description='A string value.')
    my_secret: ops.Secret | None = pydantic.Field(None, description='A user secret.')
    my_date: datetime.date = pydantic.Field(datetime.date(2023, 9, 4), description='A date value.')


class MyPydanticDocstringConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True, frozen=True)

    basic_bool: bool
    basic_int: int
    basic_float: float
    basic_str: str

    my_bool: bool = False
    """A Boolean value."""

    my_int: int = 42
    """A positive integer value."""

    my_float: float = 3.14
    """A floating point value."""

    my_str: str = 'foo'
    """A string value."""

    my_secret: ops.Secret | None = None
    """A user secret."""

    my_date: datetime.date = datetime.date(2023, 9, 4)
    """A date value."""


_CONFIG_CLASSES: list[type[object]] = [
    MyConfig,
    MyDataclassConfig,
    MyExplicitDataclassConfig,
    MyPydanticDataclassConfig,
    MyPydanticBaseModelConfig,
    MyPydanticDocstringConfig,
]

_EXPECTED_YAML = """\
config:
  options:
    basic-bool:
      type: boolean
    basic-int:
      type: int
    basic-float:
      type: float
    basic-str:
      type: string
    my-bool:
      type: boolean
      default: false
      description: A Boolean value.
    my-int:
      type: int
      default: 42
      description: A positive integer value.
    my-float:
      type: float
      default: 3.14
      description: A floating point value.
    my-str:
      type: string
      default: foo
      description: A string value.
    my-secret:
      type: secret
      description: A user secret.
    my-date:
      type: string
      default: '2023-09-04'
      description: A date value.
"""


@pytest.mark.parametrize('config_class', _CONFIG_CLASSES)
def test_config_juju_schema(config_class: type[object]):
    assert ops_tools.config_to_juju_schema(config_class) == {
        'options': {
            'basic-bool': {'type': 'boolean'},
            'basic-int': {'type': 'int'},
            'basic-float': {'type': 'float'},
            'basic-str': {'type': 'string'},
            'my-bool': {'type': 'boolean', 'default': False, 'description': 'A Boolean value.'},
            'my-int': {'type': 'int', 'default': 42, 'description': 'A positive integer value.'},
            'my-float': {
                'type': 'float',
                'default': 3.14,
                'description': 'A floating point value.',
            },
            'my-str': {'type': 'string', 'default': 'foo', 'description': 'A string value.'},
            'my-secret': {'type': 'secret', 'description': 'A user secret.'},
            'my-date': {'type': 'string', 'default': '2023-09-04', 'description': 'A date value.'},
        },
    }


@pytest.mark.parametrize('config_class', _CONFIG_CLASSES)
def test_config_yaml(config_class: type[object]):
    # Every way of writing the same config must generate exactly the same YAML.
    assert ops_tools.config_to_yaml(config_class) == _EXPECTED_YAML


@dataclasses.dataclass(frozen=True, kw_only=True)
class SpecExampleConfig:
    log_level: str = 'info'
    """The level to log at."""
    api_token: ops.Secret | None = None
    """A secret holding the workload's API token."""


class LogLevel(enum.Enum):
    DEBUG = 'debug'
    INFO = 'info'


@dataclasses.dataclass(frozen=True, kw_only=True)
class AwkwardConfig:
    port: int | str = 8080
    """Either a port number or a service name.

    Juju can't express a union, so this is a string option.
    """
    log_level: LogLevel = LogLevel.INFO
    """The level to log at, as an enum."""
    hosts: list[str] = dataclasses.field(default_factory=lambda: ['a', 'b'])
    """A list, which Juju can't express."""
    greeting: str = 'Kia ora, café: "hello"'
    """A default that needs quoting."""
    unset: str | None = None
    retries: ClassVar[int] = 3
    """A class variable, which isn't an option."""


class PlainChildConfig(MyConfig):
    my_int: int = 7
    """The child's integer value."""
    extra: bool = True
    """An extra option."""


@pydantic.dataclasses.dataclass
class AliasConfig:
    log_level: str = pydantic.Field('info', alias='verbosity')
    """The level to log at."""


@pytest.mark.parametrize(
    ('config_class', 'expected'),
    [
        (
            SpecExampleConfig,
            """\
            config:
              options:
                log-level:
                  type: string
                  default: info
                  description: The level to log at.
                api-token:
                  type: secret
                  description: A secret holding the workload's API token.
            """,
        ),
        (
            AwkwardConfig,
            """\
            config:
              options:
                port:
                  type: string
                  default: '8080'
                  description: |-
                    Either a port number or a service name.

                    Juju can't express a union, so this is a string option.
                log-level:
                  type: string
                  default: info
                  description: The level to log at, as an enum.
                hosts:
                  type: string
                  default: '[''a'', ''b'']'
                  description: A list, which Juju can't express.
                greeting:
                  type: string
                  default: 'Kia ora, café: "hello"'
                  description: A default that needs quoting.
                unset:
                  type: string
            """,
        ),
        (
            PlainChildConfig,
            """\
            config:
              options:
                basic-bool:
                  type: boolean
                basic-int:
                  type: int
                basic-float:
                  type: float
                basic-str:
                  type: string
                my-bool:
                  type: boolean
                  default: false
                  description: A Boolean value.
                my-int:
                  type: int
                  default: 7
                  description: The child's integer value.
                my-float:
                  type: float
                  default: 3.14
                  description: A floating point value.
                my-str:
                  type: string
                  default: foo
                  description: A string value.
                my-secret:
                  type: secret
                  description: A user secret.
                my-date:
                  type: string
                  default: '2023-09-04'
                  description: A date value.
                extra:
                  type: boolean
                  default: true
                  description: An extra option.
            """,
        ),
        (
            AliasConfig,
            """\
            config:
              options:
                verbosity:
                  type: string
                  default: info
                  description: The level to log at.
            """,
        ),
    ],
)
def test_config_yaml_examples(config_class: type[object], expected: str):
    generated = ops_tools.config_to_yaml(config_class)
    assert generated == textwrap.dedent(expected)
    # The output must also be valid YAML that loads back to the same schema.
    assert yaml.safe_load(generated) == {'config': ops_tools.config_to_juju_schema(config_class)}


@pytest.mark.parametrize(
    ('annotation', 'expected'),
    [
        (str, 'string'),
        (int, 'int'),
        (float, 'float'),
        (bool, 'boolean'),
        (ops.Secret, 'secret'),
        (int | None, 'int'),
        (None | int, 'int'),
        (Optional[int], 'int'),  # ruff: ignore[non-pep604-annotation-optional]
        (Union[int, None], 'int'),  # ruff: ignore[non-pep604-annotation-union]
        (ops.Secret | None, 'secret'),
        (Optional[ops.Secret], 'secret'),  # ruff: ignore[non-pep604-annotation-optional]
        (bool | None, 'boolean'),
        (int | str, 'string'),
        (Union[int, str], 'string'),  # ruff: ignore[non-pep604-annotation-union]
        (int | float, 'string'),
        (int | str | None, 'string'),
        (Optional[Union[int, float]], 'string'),  # ruff: ignore[non-pep604-annotation-union, non-pep604-annotation-optional]
        (list[int], 'string'),
        (dict[str, int], 'string'),
        (datetime.date, 'string'),
        (LogLevel, 'string'),
    ],
)
def test_juju_type(annotation: object, expected: str):
    config_class = type('Config', (), {'__annotations__': {'option': annotation}})
    assert ops_tools.config_to_juju_schema(config_class) == {
        'options': {'option': {'type': expected}}
    }


def test_plain_class_skips_class_variables():
    class Config:
        name: str = 'x'
        """The name."""
        retries: ClassVar[int] = 3

    assert ops_tools.config_to_juju_schema(Config) == {
        'options': {'name': {'type': 'string', 'default': 'x', 'description': 'The name.'}},
    }
