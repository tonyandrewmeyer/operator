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
from typing import Any, ClassVar, Optional, Union

import ops_tools
import pydantic
import pydantic.dataclasses
import pytest
import yaml

import ops


class MyAction:
    """An action description."""

    basic_bool: bool
    basic_int: int
    basic_float: float
    basic_str: str
    basic_list: list[int]

    my_bool: bool = False
    """A Boolean value."""

    my_int: int = 42
    """A positive integer value."""

    my_float: float = 3.14
    """A floating point value."""

    my_str: str = 'foo'
    """A string value."""

    my_tags: tuple[str, ...] = ('a', 'b')
    """A tuple of strings."""

    my_date: datetime.date | None = None
    """An optional date value."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class MyDataclassAction:
    """An action description."""

    basic_bool: bool
    basic_int: int
    basic_float: float
    basic_str: str
    basic_list: list[int]

    my_bool: bool = False
    """A Boolean value."""

    my_int: int = 42
    """A positive integer value."""

    my_float: float = 3.14
    """A floating point value."""

    my_str: str = 'foo'
    """A string value."""

    my_tags: tuple[str, ...] = ('a', 'b')
    """A tuple of strings."""

    my_date: datetime.date | None = None
    """An optional date value."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class MyExplicitDataclassAction:
    """An action description."""

    basic_bool: bool
    basic_int: int
    basic_float: float
    basic_str: str
    basic_list: list[int]
    my_bool: bool = dataclasses.field(default=False, metadata={'description': 'A Boolean value.'})
    my_int: int = dataclasses.field(
        default=42, metadata={'description': 'A positive integer value.'}
    )
    my_float: float = dataclasses.field(
        default=3.14, metadata={'description': 'A floating point value.'}
    )
    my_str: str = dataclasses.field(default='foo', metadata={'description': 'A string value.'})
    my_tags: tuple[str, ...] = dataclasses.field(
        default=('a', 'b'), metadata={'description': 'A tuple of strings.'}
    )
    my_date: datetime.date | None = dataclasses.field(
        default=None, metadata={'description': 'An optional date value.'}
    )


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True)
class MyPydanticDataclassAction:
    """An action description."""

    basic_bool: bool
    basic_int: int
    basic_float: float
    basic_str: str
    basic_list: list[int]
    my_bool: bool = pydantic.Field(False, description='A Boolean value.')
    my_int: int = pydantic.Field(42, description='A positive integer value.')
    my_float: float = pydantic.Field(3.14, description='A floating point value.')
    my_str: str = pydantic.Field('foo', description='A string value.')
    my_tags: tuple[str, ...] = pydantic.Field(('a', 'b'), description='A tuple of strings.')
    my_date: datetime.date | None = pydantic.Field(None, description='An optional date value.')


class MyPydanticBaseModelAction(pydantic.BaseModel):
    """An action description."""

    model_config = pydantic.ConfigDict(frozen=True)

    basic_bool: bool
    basic_int: int
    basic_float: float
    basic_str: str
    basic_list: list[int]
    my_bool: bool = pydantic.Field(False, description='A Boolean value.')
    my_int: int = pydantic.Field(42, description='A positive integer value.')
    my_float: float = pydantic.Field(3.14, description='A floating point value.')
    my_str: str = pydantic.Field('foo', description='A string value.')
    my_tags: tuple[str, ...] = pydantic.Field(('a', 'b'), description='A tuple of strings.')
    my_date: datetime.date | None = pydantic.Field(None, description='An optional date value.')


class MyPydanticDocstringAction(pydantic.BaseModel):
    """An action description."""

    model_config = pydantic.ConfigDict(frozen=True)

    basic_bool: bool
    basic_int: int
    basic_float: float
    basic_str: str
    basic_list: list[int]

    my_bool: bool = False
    """A Boolean value."""

    my_int: int = 42
    """A positive integer value."""

    my_float: float = 3.14
    """A floating point value."""

    my_str: str = 'foo'
    """A string value."""

    my_tags: tuple[str, ...] = ('a', 'b')
    """A tuple of strings."""

    my_date: datetime.date | None = None
    """An optional date value."""


_ACTION_CLASSES: list[tuple[type[object], str]] = [
    (MyAction, 'my'),
    (MyDataclassAction, 'my-dataclass'),
    (MyExplicitDataclassAction, 'my-explicit-dataclass'),
    (MyPydanticDataclassAction, 'my-pydantic-dataclass'),
    (MyPydanticBaseModelAction, 'my-pydantic-base-model'),
    (MyPydanticDocstringAction, 'my-pydantic-docstring'),
]

_EXPECTED_YAML = """\
actions:
  {name}:
    description: An action description.
    params:
      basic-bool:
        type: boolean
      basic-int:
        type: integer
      basic-float:
        type: number
      basic-str:
        type: string
      basic-list:
        type: array
        items:
          type: integer
      my-bool:
        type: boolean
        description: A Boolean value.
        default: false
      my-int:
        type: integer
        description: A positive integer value.
        default: 42
      my-float:
        type: number
        description: A floating point value.
        default: 3.14
      my-str:
        type: string
        description: A string value.
        default: foo
      my-tags:
        type: array
        description: A tuple of strings.
        default: [a, b]
        items:
          type: string
      my-date:
        type: string
        description: An optional date value.
    required: [basic-bool, basic-int, basic-float, basic-str, basic-list]
    additionalProperties: false
"""


@pytest.mark.parametrize(('action_class', 'action_name'), _ACTION_CLASSES)
def test_action_juju_schema(action_class: type[object], action_name: str):
    expected: dict[str, Any] = {
        action_name: {
            'description': 'An action description.',
            'params': {
                'basic-bool': {'type': 'boolean'},
                'basic-int': {'type': 'integer'},
                'basic-float': {'type': 'number'},
                'basic-str': {'type': 'string'},
                'basic-list': {'type': 'array', 'items': {'type': 'integer'}},
                'my-bool': {
                    'type': 'boolean',
                    'description': 'A Boolean value.',
                    'default': False,
                },
                'my-int': {
                    'type': 'integer',
                    'description': 'A positive integer value.',
                    'default': 42,
                },
                'my-float': {
                    'type': 'number',
                    'description': 'A floating point value.',
                    'default': 3.14,
                },
                'my-str': {'type': 'string', 'description': 'A string value.', 'default': 'foo'},
                'my-tags': {
                    'type': 'array',
                    'description': 'A tuple of strings.',
                    'default': ['a', 'b'],
                    'items': {'type': 'string'},
                },
                'my-date': {'type': 'string', 'description': 'An optional date value.'},
            },
            'required': ['basic-bool', 'basic-int', 'basic-float', 'basic-str', 'basic-list'],
            'additionalProperties': False,
        },
    }
    assert ops_tools.action_to_juju_schema(action_class) == expected


@pytest.mark.parametrize(('action_class', 'action_name'), _ACTION_CLASSES)
def test_action_yaml(action_class: type[object], action_name: str):
    # Every way of writing the same action must generate exactly the same YAML.
    assert ops_tools.actions_to_yaml(action_class) == _EXPECTED_YAML.format(name=action_name)


class Compression(enum.Enum):
    GZ = 'gzip'
    BZ = 'bzip2'


@dataclasses.dataclass(frozen=True, kw_only=True)
class RunBackupAction:
    """Back up the database."""

    filename: str
    """The name of the backup file."""
    compression: Compression = Compression.GZ
    """The type of compression to use."""


class Priority(enum.IntEnum):
    LOW = 1
    HIGH = 2


class Mixed(enum.Enum):
    ONE = 1
    TWO = 'two'


@dataclasses.dataclass(frozen=True, kw_only=True)
class AwkwardAction:
    """Do something awkward.

    The description has more than one paragraph.
    """

    target: int | str
    """Either a unit number or a unit name.

    JSON Schema can't express this union here, so this is a string parameter.
    """
    port: int | str = 8080
    """A union with a default, which becomes a string."""
    priority: Priority = Priority.HIGH
    """An enum with integer values."""
    mixed: Mixed = Mixed.ONE
    """An enum with values of different types."""
    priorities: list[Priority] = dataclasses.field(default_factory=lambda: [Priority.LOW])
    """A list of enum members."""
    pairs: tuple[int, str] = (1, 'a')
    """A tuple with different element types."""
    anything: list = dataclasses.field(default_factory=list)  # type: ignore
    """A list without an element type."""
    greeting: str = 'Kia ora, café: "hello"'
    """A default that needs quoting."""
    retries: ClassVar[int] = 3
    """A class variable, which isn't a parameter."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class NoDocstringAction:
    dry_run: bool = False


class BaseAction:
    """Base action."""

    x: int = 42
    """X-ray."""


class ChildAction(BaseAction):
    """Derived action."""

    y: str = 'foo'
    """Yellow."""


class GrandchildAction(ChildAction):
    """Grandchild action."""

    x: int = 24
    """Xylophone."""
    z: float = 3.14
    """Zebra."""


@pydantic.dataclasses.dataclass
class AliasAction:
    """Set the log level."""

    log_level: str = pydantic.Field(alias='verbosity')
    """The level to log at."""


@pytest.mark.parametrize(
    ('action_class', 'expected'),
    [
        (
            RunBackupAction,
            """\
            actions:
              run-backup:
                description: Back up the database.
                params:
                  filename:
                    type: string
                    description: The name of the backup file.
                  compression:
                    type: string
                    description: The type of compression to use.
                    default: gzip
                    enum: [gzip, bzip2]
                required: [filename]
                additionalProperties: false
            """,
        ),
        (
            AwkwardAction,
            """\
            actions:
              awkward:
                description: |-
                  Do something awkward.

                  The description has more than one paragraph.
                params:
                  target:
                    type: string
                    description: |-
                      Either a unit number or a unit name.

                      JSON Schema can't express this union here, so this is a string parameter.
                  port:
                    type: string
                    description: A union with a default, which becomes a string.
                    default: '8080'
                  priority:
                    type: integer
                    description: An enum with integer values.
                    default: 2
                    enum: [1, 2]
                  mixed:
                    type: string
                    description: An enum with values of different types.
                    default: '1'
                    enum: ['1', two]
                  priorities:
                    type: array
                    description: A list of enum members.
                    default: [1]
                    items:
                      type: integer
                      enum: [1, 2]
                  pairs:
                    type: array
                    description: A tuple with different element types.
                    default: [1, a]
                  anything:
                    type: array
                    description: A list without an element type.
                    default: []
                  greeting:
                    type: string
                    description: A default that needs quoting.
                    default: 'Kia ora, café: "hello"'
                required: [target]
                additionalProperties: false
            """,
        ),
        (
            NoDocstringAction,
            """\
            actions:
              no-docstring:
                params:
                  dry-run:
                    type: boolean
                    default: false
                additionalProperties: false
            """,
        ),
        (
            GrandchildAction,
            """\
            actions:
              grandchild:
                description: Grandchild action.
                params:
                  x:
                    type: integer
                    description: Xylophone.
                    default: 24
                  y:
                    type: string
                    description: Yellow.
                    default: foo
                  z:
                    type: number
                    description: Zebra.
                    default: 3.14
                additionalProperties: false
            """,
        ),
        (
            AliasAction,
            """\
            actions:
              alias:
                description: Set the log level.
                params:
                  verbosity:
                    type: string
                    description: The level to log at.
                required: [verbosity]
                additionalProperties: false
            """,
        ),
    ],
)
def test_action_yaml_examples(action_class: type[object], expected: str):
    generated = ops_tools.actions_to_yaml(action_class)
    assert generated == textwrap.dedent(expected)
    # The output must also be valid YAML that loads back to the same schema.
    assert yaml.safe_load(generated) == {'actions': ops_tools.action_to_juju_schema(action_class)}


def test_actions_yaml_several_classes():
    # The actions are in the order of the classes, not sorted.
    generated = ops_tools.actions_to_yaml(RunBackupAction, NoDocstringAction, GrandchildAction)
    assert list(yaml.safe_load(generated)['actions']) == [
        'run-backup',
        'no-docstring',
        'grandchild',
    ]


def test_actions_yaml_no_classes():
    assert ops_tools.actions_to_yaml() == 'actions: {}\n'


def test_actions_yaml_duplicate_name():
    other = type('RunBackup', (), {'__annotations__': {'path': str}})
    with pytest.raises(ValueError, match="'run-backup'"):
        ops_tools.actions_to_yaml(RunBackupAction, other)


def test_action_without_params():
    class PauseAction:
        """Pause the workload."""

    assert ops_tools.action_to_juju_schema(PauseAction) == {
        'pause': {'description': 'Pause the workload.', 'additionalProperties': False},
    }


def test_optional_param_without_default_is_required():
    @dataclasses.dataclass
    class Action:
        name: str | None

    assert ops_tools.action_to_juju_schema(Action)['action'] == {
        'params': {'name': {'type': 'string'}},
        'required': ['name'],
        'additionalProperties': False,
    }


def test_plain_class_skips_class_variables():
    class Action:
        name: str = 'x'
        """The name."""
        retries: ClassVar[int] = 3

    assert ops_tools.action_to_juju_schema(Action)['action'] == {
        'params': {'name': {'type': 'string', 'description': 'The name.', 'default': 'x'}},
        'additionalProperties': False,
    }


@pytest.mark.parametrize(
    ('class_name', 'action_name'),
    [
        ('RunBackupAction', 'run-backup'),
        ('RunBackup', 'run-backup'),
        ('Action', 'action'),
        ('OneAction', 'one'),
        ('TheOneAction', 'the-one'),
        ('HTTPCheckAction', 'http-check'),
        ('CheckHTTPAction', 'check-http'),
        ('ABC', 'abc'),
        ('Backup2Action', 'backup2'),
        ('myOneAction', 'my-one'),
        ('get_status', 'get-status'),
        ('oneaction', 'oneaction'),
        ('DoThisThing', 'do-this-thing'),
    ],
)
def test_action_name(class_name: str, action_name: str):
    # Create the classes with `type()`, because most of these names don't
    # follow the naming convention for classes.
    action_class = type(class_name, (), {})
    assert list(ops_tools.action_to_juju_schema(action_class)) == [action_name]


@pytest.mark.parametrize(
    ('annotation', 'expected'),
    [
        (str, {'type': 'string'}),
        (int, {'type': 'integer'}),
        (float, {'type': 'number'}),
        (bool, {'type': 'boolean'}),
        (int | None, {'type': 'integer'}),
        (None | int, {'type': 'integer'}),
        (Optional[int], {'type': 'integer'}),  # ruff: ignore[non-pep604-annotation-optional]
        (Union[int, None], {'type': 'integer'}),  # ruff: ignore[non-pep604-annotation-union]
        (bool | None, {'type': 'boolean'}),
        (int | str, {'type': 'string'}),
        (Union[int, str], {'type': 'string'}),  # ruff: ignore[non-pep604-annotation-union]
        (int | str | None, {'type': 'string'}),
        (list, {'type': 'array'}),
        (tuple, {'type': 'array'}),
        (list[int], {'type': 'array', 'items': {'type': 'integer'}}),
        (list[str] | None, {'type': 'array', 'items': {'type': 'string'}}),
        (tuple[float, ...], {'type': 'array', 'items': {'type': 'number'}}),
        (tuple[int, int], {'type': 'array', 'items': {'type': 'integer'}}),
        (tuple[int, str], {'type': 'array'}),
        (list[int | None], {'type': 'array', 'items': {'type': 'integer'}}),
        (
            list[list[int]],
            {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'integer'}}},
        ),
        (
            list[Compression],
            {'type': 'array', 'items': {'type': 'string', 'enum': ['gzip', 'bzip2']}},
        ),
        (Compression, {'type': 'string', 'enum': ['gzip', 'bzip2']}),
        (Compression | None, {'type': 'string', 'enum': ['gzip', 'bzip2']}),
        (Priority, {'type': 'integer', 'enum': [1, 2]}),
        (dict[str, int], {'type': 'string'}),
        (datetime.date, {'type': 'string'}),
        (ops.Secret, {'type': 'string'}),
    ],
)
def test_json_type(annotation: object, expected: dict[str, object]):
    action_class = type('Action', (), {'__annotations__': {'param': annotation}})
    assert ops_tools.action_to_juju_schema(action_class) == {
        'action': {
            'params': {'param': expected},
            'required': ['param'],
            'additionalProperties': False,
        },
    }
