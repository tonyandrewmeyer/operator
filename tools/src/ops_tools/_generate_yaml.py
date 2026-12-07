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

"""Generate the ``config`` and ``actions`` sections of ``charmcraft.yaml`` from Python classes."""

from __future__ import annotations

import dataclasses
import enum
import inspect
import re
import types
import typing
from collections.abc import Iterable, Mapping
from typing import Any, Final, TypedDict, get_args, get_origin, get_type_hints

import yaml
from typing_extensions import NotRequired

import ops

from . import _attrdocs


class OptionDict(TypedDict):
    """A config option, as it appears in ``charmcraft.yaml``."""

    type: str
    """The Juju config option type."""

    default: NotRequired[bool | int | float | str]
    """The default value for the option, if there is one."""

    description: NotRequired[str]
    """A description of the option."""


class ParamDict(TypedDict):
    """An action parameter, as it appears in ``charmcraft.yaml``.

    This is a JSON Schema, limited to the keys that are generated.
    """

    type: str
    """The JSON Schema type of the parameter."""

    description: NotRequired[str]
    """A description of the parameter."""

    default: NotRequired[object]
    """The default value for the parameter, if there is one."""

    enum: NotRequired[list[object]]
    """The values that the parameter can have, if they are limited."""

    items: NotRequired[ParamDict]
    """The schema for each item, if the parameter is an array."""


class ActionDict(TypedDict):
    """An action, as it appears in ``charmcraft.yaml``."""

    description: NotRequired[str]
    """A description of the action."""

    params: NotRequired[dict[str, ParamDict]]
    """The parameters of the action, if it has any."""

    required: NotRequired[list[str]]
    """The names of the parameters that must be provided, if there are any."""

    additionalProperties: NotRequired[bool]
    """Whether parameters other than the ones in ``params`` are allowed."""


JUJU_TYPES: Final[Mapping[object, str]] = {
    str: 'string',
    int: 'int',
    float: 'float',
    bool: 'boolean',
    ops.Secret: 'secret',
}

JSON_TYPES: Final[Mapping[object, str]] = {
    str: 'string',
    int: 'integer',
    float: 'number',
    bool: 'boolean',
}

# A type that Juju can't express is most likely to be loaded from a string.
_FALLBACK_JUJU_TYPE: Final[str] = 'string'
_FALLBACK_JSON_TYPE: Final[str] = 'string'

_ARRAY_TYPES: Final[tuple[type, ...]] = (list, tuple)


class _NoDefault:
    """The type of :data:`_NO_DEFAULT`."""


# A field that has no default value, as distinct from a default of `None`.
_NO_DEFAULT: Final = _NoDefault()

_UNION_TYPES: Final[frozenset[object]] = frozenset({typing.Union, types.UnionType})


def config_to_juju_schema(cls: type[object]) -> dict[str, dict[str, OptionDict]]:
    """Translate a config class to the ``config`` section of ``charmcraft.yaml``.

    The class can be a dataclass, a Pydantic model, or any other class that
    :meth:`ops.CharmBase.load_config` supports. Underscores in attribute names
    become hyphens in option names, and options are in the order that the
    class defines them.

    For example::

        >>> import dataclasses
        >>> @dataclasses.dataclass(frozen=True, kw_only=True)
        ... class Config:
        ...     log_level: str = dataclasses.field(
        ...         default='info', metadata={'description': 'The level to log at.'}
        ...     )
        ...     api_token: ops.Secret | None = None
        >>> config_to_juju_schema(Config)
        {'options': {'log-level': {'type': 'string', 'default': 'info', \
'description': 'The level to log at.'}, 'api-token': {'type': 'secret'}}}

    An option's type comes from the attribute's type annotation: ``str``,
    ``int``, ``float``, ``bool`` and :class:`ops.Secret` map to the Juju
    ``string``, ``int``, ``float``, ``boolean`` and ``secret`` types. An
    optional type (``X | None``) maps to the type of ``X``. Any other type,
    including a union that Juju can't express (such as ``int | str``), maps to
    ``string``.

    An option has a ``default`` if the attribute has a default value other than
    ``None``. An :class:`enum.Enum` default uses the member's value. A default
    for a ``string`` option, or one that isn't a ``bool``, ``int`` or ``float``,
    is converted with :func:`str`.

    An option's description is the attribute's explicit description, if it has
    one (``dataclasses.field(metadata={'description': ...})`` or
    ``pydantic.Field(description=...)``), and otherwise the attribute's
    docstring.
    """
    descriptions = _attrdocs.get_attr_descriptions(cls)
    hints = get_type_hints(cls)
    options: dict[str, OptionDict] = {}
    for attr, option_name in _fields(cls):
        option: OptionDict = {'type': _juju_type(hints.get(attr))}
        default = _default(cls, attr)
        if isinstance(default, enum.Enum):
            default = default.value
        if default is not None and default is not _NO_DEFAULT:
            # Check the exact type, because YAML can't represent subclasses
            # such as `enum.IntEnum`. A string option needs a string default,
            # even when the annotation is a union such as `int | str`.
            if option['type'] != 'string' and type(default) in (bool, int, float):
                option['default'] = typing.cast('bool | int | float', default)
            else:
                option['default'] = str(default)
        description = descriptions.get(attr)
        if description:
            option['description'] = description
        options[option_name.replace('_', '-')] = option
    return {'options': options}


def config_to_yaml(cls: type[object]) -> str:
    """Generate the ``config`` section of ``charmcraft.yaml`` from a config class.

    The YAML is generated from :func:`config_to_juju_schema`. For example::

        >>> import dataclasses
        >>> @dataclasses.dataclass(frozen=True, kw_only=True)
        ... class Config:
        ...     log_level: str = dataclasses.field(
        ...         default='info', metadata={'description': 'The level to log at.'}
        ...     )
        ...     api_token: ops.Secret | None = dataclasses.field(
        ...         default=None,
        ...         metadata={'description': "A secret holding the workload's API token."},
        ...     )
        >>> print(config_to_yaml(Config), end='')
        config:
          options:
            log-level:
              type: string
              default: info
              description: The level to log at.
            api-token:
              type: secret
              description: A secret holding the workload's API token.
    """
    return _dump_yaml({'config': config_to_juju_schema(cls)})


def action_to_juju_schema(cls: type[object]) -> dict[str, ActionDict]:
    """Translate an action class to an entry in the ``actions`` section of ``charmcraft.yaml``.

    The class can be a dataclass, a Pydantic model, or any other class that
    :meth:`ops.ActionEvent.load_params` supports. The action's name is the
    class name in kebab case, without an ``Action`` suffix, so
    ``RunBackupAction`` is the ``run-backup`` action. The action's description
    is the class docstring.

    Underscores in attribute names become hyphens in parameter names, and
    parameters are in the order that the class defines them. For example::

        >>> import dataclasses
        >>> @dataclasses.dataclass(frozen=True, kw_only=True)
        ... class RunBackupAction:
        ...     '''Back up the database.'''
        ...     filename: str = dataclasses.field(
        ...         metadata={'description': 'The name of the backup file.'}
        ...     )
        ...     dry_run: bool = False
        >>> action_to_juju_schema(RunBackupAction)
        {'run-backup': {'description': 'Back up the database.', \
'params': {'filename': {'type': 'string', 'description': 'The name of the backup file.'}, \
'dry-run': {'type': 'boolean', 'default': False}}, \
'required': ['filename'], 'additionalProperties': False}}

    A parameter's type comes from the attribute's type annotation: ``str``,
    ``int``, ``float`` and ``bool`` map to the JSON Schema ``string``,
    ``integer``, ``number`` and ``boolean`` types. A ``list`` or ``tuple`` maps
    to ``array``, with ``items`` set from the element type if there is a single
    element type. An :class:`enum.Enum` maps to an ``enum`` of the members'
    values, with the type of those values (usually ``string``). An optional
    type (``X | None``) maps to the type of ``X``. Any other type, including a
    union that JSON Schema can't express here (such as ``int | str``), maps to
    ``string``.

    A parameter without a default value is listed in ``required``. A parameter
    has a ``default`` if the attribute has a default value other than ``None``.
    An :class:`enum.Enum` default uses the member's value. A default for a
    ``string`` parameter, or one that isn't a ``bool``, ``int``, ``float``,
    ``str``, ``list`` or ``tuple``, is converted with :func:`str`.

    A parameter's description is the attribute's explicit description, if it
    has one (``dataclasses.field(metadata={'description': ...})`` or
    ``pydantic.Field(description=...)``), and otherwise the attribute's
    docstring.

    ``additionalProperties`` is always ``False``, so Juju rejects parameters
    that the class doesn't define.
    """
    descriptions = _attrdocs.get_attr_descriptions(cls)
    hints = get_type_hints(cls)
    params: dict[str, ParamDict] = {}
    required: list[str] = []
    for attr, param_name in _fields(cls):
        param_name = param_name.replace('_', '-')
        schema = _json_schema(hints.get(attr))
        param: ParamDict = {'type': schema['type']}
        description = descriptions.get(attr)
        if description:
            param['description'] = description
        default = _default(cls, attr)
        if default is _NO_DEFAULT:
            required.append(param_name)
        elif default is not None:
            param['default'] = _json_value(default, schema)
        # The keys that restrict the values go after the description and
        # default, so that the more commonly read keys come first.
        if 'enum' in schema:
            param['enum'] = schema['enum']
        if 'items' in schema:
            param['items'] = schema['items']
        params[param_name] = param

    action: ActionDict = {}
    description = _class_description(cls)
    if description:
        action['description'] = description
    if params:
        action['params'] = params
    if required:
        action['required'] = required
    action['additionalProperties'] = False
    return {_action_name(cls): action}


def actions_to_yaml(*classes: type[object]) -> str:
    """Generate the ``actions`` section of ``charmcraft.yaml`` from action classes.

    Each class is translated with :func:`action_to_juju_schema`, and the
    actions are in the order of the classes. For example::

        >>> import dataclasses
        >>> @dataclasses.dataclass(frozen=True, kw_only=True)
        ... class RunBackupAction:
        ...     '''Back up the database.'''
        ...     filename: str = dataclasses.field(
        ...         metadata={'description': 'The name of the backup file.'}
        ...     )
        ...     compression: str = dataclasses.field(
        ...         default='gzip',
        ...         metadata={'description': 'The type of compression to use.'},
        ...     )
        >>> print(actions_to_yaml(RunBackupAction), end='')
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
            required: [filename]
            additionalProperties: false

    Raises:
        ValueError: if two of the classes generate actions with the same name.
    """
    actions: dict[str, ActionDict] = {}
    for cls in classes:
        for name, action in action_to_juju_schema(cls).items():
            if name in actions:
                raise ValueError(f'more than one class generates the {name!r} action')
            actions[name] = action
    return _dump_yaml({'actions': actions})


class _Dumper(yaml.SafeDumper):
    """A YAML dumper that lays out the output in the way people write ``charmcraft.yaml``.

    Lists are in flow style, such as ``[a, b]``, and a string that has more
    than one line is a literal block scalar, so that its lines are the same as
    in the docstring it came from.
    """


def _represent_list(dumper: yaml.SafeDumper, data: list[object]) -> yaml.Node:
    return dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True)


def _represent_str(dumper: yaml.SafeDumper, data: str) -> yaml.Node:
    style = '|' if '\n' in data else None
    return yaml.ScalarNode('tag:yaml.org,2002:str', data, style=style)


_Dumper.add_representer(list, _represent_list)
_Dumper.add_representer(str, _represent_str)


def _dump_yaml(data: Mapping[str, Any]) -> str:
    # Keep the order that the class defines its attributes in, rather than
    # sorting, so that the YAML reads in the same order as the code. Don't
    # wrap long lines, so that a small change to a description is a small
    # change to the YAML.
    return yaml.dump(
        dict(data),
        Dumper=_Dumper,
        sort_keys=False,
        allow_unicode=True,
        width=float('inf'),
    )


def _fields(cls: type[object]) -> list[tuple[str, str]]:
    """Get the attribute name and the Juju name of each field of the class.

    The Juju name is the field's alias if it has one, matching the names that
    :meth:`ops.CharmBase.load_config` looks for.
    """
    # Pydantic models and Pydantic dataclasses both have this attribute. Look
    # in the class's own namespace, so that a plain dataclass that subclasses
    # a Pydantic dataclass is treated as a plain dataclass.
    pydantic_fields: dict[str, Any] | None = cls.__dict__.get('__pydantic_fields__')
    if pydantic_fields is not None:
        return [(name, info.alias or name) for name, info in pydantic_fields.items()]
    if dataclasses.is_dataclass(cls):
        return [
            (field.name, field.metadata.get('alias', field.name))
            for field in dataclasses.fields(cls)
        ]
    return [
        (name, name)
        for name, hint in get_type_hints(cls).items()
        if get_origin(hint) is not typing.ClassVar
    ]


def _juju_type(hint: object) -> str:
    """Map a type annotation to a Juju config option type."""
    if get_origin(hint) in _UNION_TYPES:
        args = [arg for arg in get_args(hint) if arg is not type(None)]
        if len(args) != 1:
            return _FALLBACK_JUJU_TYPE
        hint = args[0]
    try:
        return JUJU_TYPES.get(hint, _FALLBACK_JUJU_TYPE)
    except TypeError:
        # The annotation isn't hashable, so it can't be one of the Juju types.
        return _FALLBACK_JUJU_TYPE


def _json_schema(hint: object) -> ParamDict:
    """Map a type annotation to a JSON Schema for an action parameter.

    The schema has a ``type``, and also has ``enum`` for an enum and ``items``
    for an array with a single element type.
    """
    if get_origin(hint) in _UNION_TYPES:
        args: list[object] = [arg for arg in get_args(hint) if arg is not type(None)]
        if len(args) != 1:
            return {'type': _FALLBACK_JSON_TYPE}
        hint = args[0]
    if isinstance(hint, type) and issubclass(hint, enum.Enum):
        values: list[object] = [member.value for member in hint]
        value_types: set[type[object]] = {type(value) for value in values}
        if len(value_types) == 1 and (json_type := JSON_TYPES.get(value_types.pop())):
            return {'type': json_type, 'enum': values}
        return {'type': _FALLBACK_JSON_TYPE, 'enum': [str(value) for value in values]}
    if hint in _ARRAY_TYPES:
        return {'type': 'array'}
    if get_origin(hint) in _ARRAY_TYPES:
        # A homogeneous tuple is written `tuple[int, ...]`.
        item_types: set[object] = {arg for arg in get_args(hint) if arg is not Ellipsis}
        if len(item_types) == 1:
            return {'type': 'array', 'items': _json_schema(item_types.pop())}
        return {'type': 'array'}
    try:
        return {'type': JSON_TYPES.get(typing.cast('object', hint), _FALLBACK_JSON_TYPE)}
    except TypeError:
        # The annotation isn't hashable, so it can't be one of the JSON types.
        return {'type': _FALLBACK_JSON_TYPE}


def _json_value(value: object, schema: ParamDict | None) -> object:
    """Convert a default value to one that fits the parameter's schema."""
    if isinstance(value, enum.Enum):
        value = value.value
    json_type = schema['type'] if schema else None
    if json_type == 'array' and isinstance(value, _ARRAY_TYPES):
        items = schema.get('items') if schema else None
        return [_json_value(item, items) for item in typing.cast('Iterable[object]', value)]
    # Check the exact type, because YAML can't represent subclasses such as
    # `enum.IntEnum`. A string parameter needs a string default, even when the
    # annotation is a union such as `int | str`.
    if json_type != 'string' and type(value) in (bool, int, float, str):
        return value
    return str(value)


def _action_name(cls: type[object]) -> str:
    """Convert a class name to an action name.

    For example, ``RunBackupAction`` becomes ``run-backup`` and
    ``HTTPCheckAction`` becomes ``http-check``.
    """
    name = cls.__name__
    if name.endswith('Action') and name != 'Action':
        name = name[: -len('Action')]
    # Put a hyphen before each word that starts with a capital letter, where a
    # run of capitals (such as an acronym) counts as a word.
    name = re.sub(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])', '-', name)
    return name.replace('_', '-').lower()


def _class_description(cls: type[object]) -> str | None:
    """Get the class's own docstring, if it has one."""
    doc = cls.__dict__.get('__doc__')
    if not isinstance(doc, str) or not doc.strip():
        return None
    # A dataclass without a docstring is given one that shows its signature,
    # such as "RunBackupAction(filename: str)", which isn't a description.
    if dataclasses.is_dataclass(cls) and doc.startswith(f'{cls.__name__}('):
        return None
    return inspect.cleandoc(doc)


def _default(cls: type[object], attr: str) -> object:
    """Get the default value of an attribute, or ``_NO_DEFAULT`` if there isn't one."""
    pydantic_fields: dict[str, Any] = getattr(cls, '__pydantic_fields__', None) or {}
    field_info = pydantic_fields.get(attr)
    if field_info is not None:
        if field_info.is_required():
            return _NO_DEFAULT
        return field_info.get_default(call_default_factory=True)
    if dataclasses.is_dataclass(cls):
        for field in dataclasses.fields(cls):
            if field.name == attr:
                break
        else:
            return _NO_DEFAULT
        if field.default is not dataclasses.MISSING:
            return field.default
        if field.default_factory is not dataclasses.MISSING:
            return field.default_factory()
        return _NO_DEFAULT
    return getattr(cls, attr, _NO_DEFAULT)
