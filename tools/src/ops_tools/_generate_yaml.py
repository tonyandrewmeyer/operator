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

"""Generate the ``config`` section of ``charmcraft.yaml`` from a Python class."""

from __future__ import annotations

import dataclasses
import enum
import types
import typing
from collections.abc import Mapping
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


JUJU_TYPES: Final[Mapping[object, str]] = {
    str: 'string',
    int: 'int',
    float: 'float',
    bool: 'boolean',
    ops.Secret: 'secret',
}

# A type that Juju can't express is most likely to be loaded from a string.
_FALLBACK_JUJU_TYPE: Final[str] = 'string'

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
        if default is not None:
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


class _Dumper(yaml.SafeDumper):
    """A YAML dumper that lays out the output in the way people write ``charmcraft.yaml``.

    A string that has more than one line is a literal block scalar, so that its
    lines are the same as in the docstring it came from.
    """


def _represent_str(dumper: yaml.SafeDumper, data: str) -> yaml.Node:
    style = '|' if '\n' in data else None
    return yaml.ScalarNode('tag:yaml.org,2002:str', data, style=style)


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


def _default(cls: type[object], attr: str) -> object:
    """Get the default value of an attribute, or ``None`` if there isn't one."""
    pydantic_fields: dict[str, Any] = getattr(cls, '__pydantic_fields__', None) or {}
    field_info = pydantic_fields.get(attr)
    if field_info is not None:
        if field_info.is_required():
            return None
        return field_info.get_default(call_default_factory=True)
    if dataclasses.is_dataclass(cls):
        for field in dataclasses.fields(cls):
            if field.name == attr:
                break
        else:
            return None
        if field.default is not dataclasses.MISSING:
            return field.default
        if field.default_factory is not dataclasses.MISSING:
            return field.default_factory()
        return None
    return getattr(cls, attr, None)
