# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

"""Action parameters as Juju checks them before it queues an action.

Juju turns each action in ``charmcraft.yaml`` into a JSON Schema (draft 4)
object, validates ``juju run``'s parameters against it, and fills in the
schema's defaults before the unit sees them. A parameter that fails is an
error from ``juju run`` itself: the action is never queued, and the charm
never runs.

The schema is built as Juju builds it: the action's ``params`` become the
object's ``properties``, and every other key (``required``,
``additionalProperties``, ...) is copied across. Juju 3 adds nothing else, so
``additionalProperties`` is JSON Schema's default, true, and an undeclared
parameter reaches the charm. Juju 4 starts every action's schema with
``additionalProperties: false``, so there it is rejected unless the action
says otherwise.

This covers the keywords charms use in practice (``type``, ``required``,
``additionalProperties``, ``enum``, ``default``, the numeric and string
bounds, ``pattern``, ``items`` and nested ``properties``), with gojsonschema's
messages, which is what Juju prints. Anything else in a schema is ignored.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any, cast

#: Keys of an action that are Juju's, not part of its parameter schema.
_NOT_SCHEMA = frozenset({'description', 'params', 'parallel', 'execution-group'})


def schema(name: str, spec: Mapping[str, Any] | None, juju_version: str) -> dict[str, Any]:
    """The JSON Schema Juju validates the action's parameters against."""
    built: dict[str, Any] = {'type': 'object', 'title': name, 'properties': {}}
    if _major(juju_version) >= 4:
        built['additionalProperties'] = False
    for key, value in (spec or {}).items():
        if key == 'params':
            built['properties'] = dict(value or {})
        elif key not in _NOT_SCHEMA:
            built[key] = value
    return built


def validate(schema: Mapping[str, Any], params: Mapping[str, Any]) -> list[str]:
    """Each way ``params`` fails ``schema``, as gojsonschema words it for Juju."""
    errors: list[str] = []
    _validate(schema, params, '(root)', errors)
    return errors


def insert_defaults(schema: Mapping[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    """``params`` with the schema's defaults for anything not given, as Juju fills them."""
    out = copy.deepcopy(dict(params))
    for name, raw in (_mapping(schema.get('properties')) or {}).items():
        prop = _mapping(raw)
        if prop is None:
            continue
        if name not in out:
            if 'default' in prop:
                out[name] = copy.deepcopy(prop['default'])
        elif (given := _mapping(out[name])) is not None and prop.get('properties'):
            out[name] = insert_defaults(prop, given)
    return out


def results_as_juju_returns(results: Mapping[str, Any]) -> dict[str, Any]:
    """The results the charm set, as Juju gives them back to ``juju run``.

    ops passes them to ``action-set`` as ``key=value`` arguments, with nested
    dicts flattened to dotted keys, so Juju stores every value as a string,
    and nests the dotted keys again when it reports them:
    ``{'a': {'b': 1}}`` comes back as ``{'a': {'b': '1'}}``.
    """
    from ops.hookcmds._action import format_result_dict  # private: how ops runs action-set

    out: dict[str, Any] = {}
    for key, value in format_result_dict(dict(results)).items():
        *parents, leaf = key.split('.')
        node = out
        for parent in parents:
            node = node.setdefault(parent, {})
        node[leaf] = str(value)
    return out


def _mapping(value: Any) -> Mapping[str, Any] | None:
    """``value`` as a mapping with string keys, or ``None`` if it isn't a mapping."""
    return cast('Mapping[str, Any]', value) if isinstance(value, Mapping) else None


def _major(version: str) -> int:
    match = re.match(r'\d+', version)
    return int(match.group()) if match else 0


def _type_name(value: Any) -> str:
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'boolean'
    if isinstance(value, int):
        return 'integer'
    if isinstance(value, float):
        return 'integer' if value.is_integer() else 'number'
    if isinstance(value, str):
        return 'string'
    if isinstance(value, Mapping):
        return 'object'
    if isinstance(value, Sequence):
        return 'array'
    return type(value).__name__


def _is_type(value: Any, expected: str) -> bool:
    given = _type_name(value)
    # Every integer is also a number.
    return given == expected or (expected == 'number' and given == 'integer')


def _field(path: str, name: str) -> str:
    return name if path == '(root)' else f'{path}.{name}'


def _format(value: Any) -> str:
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if value is None:
        return 'null'
    return str(value)


def _validate(schema: Mapping[str, Any], value: Any, path: str, errors: list[str]) -> None:
    expected = schema.get('type')
    if expected is not None:
        types = [expected] if isinstance(expected, str) else list(expected)
        if not any(_is_type(value, t) for t in types):
            errors.append(
                f'{path}: Invalid type. Expected: {"/".join(types)}, given: {_type_name(value)}'
            )
            return
    if 'enum' in schema and value not in schema['enum']:
        allowed = ', '.join(_format(v) for v in schema['enum'])
        errors.append(f'{path}: {path} must be one of the following: {allowed}')
    if _type_name(value) in ('integer', 'number'):
        if 'minimum' in schema and value < schema['minimum']:
            errors.append(f'{path}: Must be greater than or equal to {schema["minimum"]}')
        if 'maximum' in schema and value > schema['maximum']:
            errors.append(f'{path}: Must be less than or equal to {schema["maximum"]}')
    if isinstance(value, str):
        if 'minLength' in schema and len(value) < schema['minLength']:
            errors.append(
                f'{path}: String length must be greater than or equal to {schema["minLength"]}'
            )
        if 'maxLength' in schema and len(value) > schema['maxLength']:
            errors.append(
                f'{path}: String length must be less than or equal to {schema["maxLength"]}'
            )
        if 'pattern' in schema and re.search(schema['pattern'], value) is None:
            errors.append(f"{path}: Does not match pattern '{schema['pattern']}'")
    if (mapping := _mapping(value)) is not None:
        properties = _mapping(schema.get('properties')) or {}
        required = cast('Sequence[str]', schema.get('required') or ())
        for name in required:
            if name not in mapping:
                errors.append(f'{path}: {name} is required')
        if schema.get('additionalProperties') is False:
            for name in mapping:
                if name not in properties:
                    errors.append(f'{path}: Additional property {name} is not allowed')
        for name, item in mapping.items():
            prop = _mapping(properties.get(name))
            if prop is not None:
                _validate(prop, item, _field(path, name), errors)
    elif isinstance(value, Sequence) and not isinstance(value, str):
        items = _mapping(schema.get('items'))
        if items is not None:
            for index, item in enumerate(cast('Sequence[Any]', value)):
                _validate(items, item, f'{path}.{index}', errors)
