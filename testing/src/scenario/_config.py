# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

"""Charm config options and settings, as Juju reads and checks them.

Juju reads a charm's options when it reads the charm, before anything is
deployed (``ReadConfig`` in ``github.com/juju/charm/v12``'s ``config.go``,
which Juju 3.6 uses). An option with no ``type`` is a string, an unknown type
is an error, and each default is coerced to its option's type by the
``github.com/juju/schema`` v1.2.0 checkers, so a default that can't be is an
error too, and ``juju deploy`` fails::

    invalid config default: option "port" expected int, got "eighty"

A ``string`` default must be a string (``""`` and a missing default are always
accepted), an ``int`` default an integer or a string that parses as one
(``strconv.ParseInt`` with base 0, so ``"0x10"`` is 16), a ``float`` default a
number, and a ``boolean`` default a boolean or a string ``strconv.ParseBool``
accepts.

Settings given to ``juju config`` and ``juju deploy --config`` are
``key=value`` text, and Juju parses each value by its option's type
(``Config.ParseSettingsStrings``): a string is taken as it is, an int with
``strconv.ParseInt`` (base 10), a float with ``strconv.ParseFloat``, and a
boolean with ``strconv.ParseBool``. Python values are turned into that text as
Jubilant does: ``True`` and ``False`` become ``true`` and ``false``, and
anything else is ``str(value)``.
"""

from __future__ import annotations

import datetime
import json
import math
import re
from collections.abc import Mapping
from typing import Any, cast

from .errors import JujuError

_TYPES = frozenset({'string', 'secret', 'int', 'float', 'boolean'})

# strconv.ParseBool.
_BOOLS = {
    **dict.fromkeys(('1', 't', 'T', 'TRUE', 'true', 'True'), True),
    **dict.fromkeys(('0', 'f', 'F', 'FALSE', 'false', 'False'), False),
}

_INT64 = (-(2**63), 2**63 - 1)

# strconv.ParseInt with base 10: an optional sign and decimal digits, nothing else.
_DECIMAL = re.compile(r'[+-]?[0-9]+')

# strconv.ParseInt with base 0: a sign, then a 0x, 0o or 0b prefix (or a bare
# leading 0 for octal), and digits that may be separated by single underscores.
_BASE0 = re.compile(
    r'(?P<sign>[+-]?)(?:'
    r'0[xX](?P<hex>_?[0-9a-fA-F]+(?:_[0-9a-fA-F]+)*)'
    r'|0[oO](?P<oct>_?[0-7]+(?:_[0-7]+)*)'
    r'|0[bB](?P<bin>_?[01]+(?:_[01]+)*)'
    r'|0(?P<oct0>_?[0-7]+(?:_[0-7]+)*)'
    r'|(?P<dec>[0-9]+(?:_[0-9]+)*)'
    r')'
)

# strconv.ParseFloat's decimal form, inf and nan. Go accepts no surrounding
# space and no underscores in a decimal number, both of which Python's float()
# would. (Go's hexadecimal floats aren't accepted here.)
_FLOAT = re.compile(
    r'[+-]?(?:(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|inf(?:inity)?|nan)',
    re.IGNORECASE,
)


def options(config_schema: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The charm's config schema as Juju reads it, or ``None`` if it has none.

    Each option gets its type (``string`` if it has none), and each default is
    coerced to that type, as Juju stores it.

    Raises:
        JujuError: if an option's type is unknown or its default can't be
            coerced to its type, with Juju's message.
    """
    if config_schema is None:
        return None
    read: dict[str, Any] = dict(config_schema)
    opts: dict[str, Any] = {}
    declared = cast('Mapping[str, Any]', config_schema.get('options') or {})
    for name, raw in declared.items():
        option: dict[str, Any] = dict(cast('Mapping[str, Any]', raw or {}))
        kind = str(option.get('type') or 'string')
        if kind not in _TYPES:
            raise JujuError(
                f'invalid config: option {_quote(name)} has unknown type {_quote(kind)}'
            )
        option['type'] = kind
        default = option.get('default')
        if default == '' and kind in ('string', 'secret'):
            # Juju skips the check here, for compatibility with pyjuju.
            pass
        elif default is not None:
            value = _coerce(kind, default)
            if value is _INVALID:
                raise JujuError(
                    f'invalid config default: option {_quote(name)} expected {kind}, '
                    f'got {_go_value(default)}'
                )
            option['default'] = value
        opts[name] = option
    read['options'] = opts
    return read


def settings(config_schema: Mapping[str, Any] | None, values: Mapping[str, Any]) -> dict[str, Any]:
    """``values`` as ``juju config`` or ``juju deploy --config`` parses them.

    Raises:
        JujuError: if an option is unknown, or a value doesn't parse as its
            option's type, with Juju's message. Nothing is parsed past the
            first error, so nothing should be stored.
    """
    opts = cast('Mapping[str, Mapping[str, Any]]', (config_schema or {}).get('options') or {})
    parsed: dict[str, Any] = {}
    for name, value in values.items():
        if name not in opts:
            # Juju parses the settings against the charm's options before it
            # stores any (setConfig and parseCharmSettings in
            # apiserver/facades/client/application/application.go).
            raise JujuError(f'unknown option {_quote(name)}')
        kind = str(opts[name].get('type') or 'string')
        text = _as_cli_text(value)
        result = _parse(kind, text)
        if result is _INVALID:
            raise JujuError(f'option {_quote(name)} expected {kind}, got {_quote(text)}')
        parsed[name] = result
    return parsed


class _Invalid:
    pass


_INVALID: Any = _Invalid()


def _coerce(kind: str, value: Any) -> Any:
    """A default coerced by juju/schema's checker for ``kind``, or ``_INVALID``."""
    if kind in ('string', 'secret'):
        if isinstance(value, datetime.date):
            # YAML 1.1 reads an unquoted date as one; Go's yaml.v2, decoding into
            # an interface{}, keeps it as the string it was written as.
            return value.isoformat()
        if not isinstance(value, str):
            return _INVALID
        if kind == 'secret' and not value.startswith('secret:'):
            return _INVALID
        return value
    if kind == 'int':
        if isinstance(value, bool):
            return _INVALID
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            return _parse_int_base0(value)
        return _INVALID
    if kind == 'float':
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return _INVALID
        return float(value)
    # boolean
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value in _BOOLS:
        return _BOOLS[value]
    return _INVALID


def _parse(kind: str, text: str) -> Any:
    """``text`` parsed as Juju's ``Option.parse`` does, or ``_INVALID``."""
    if kind in ('string', 'secret'):
        return text
    if kind == 'int':
        if not _DECIMAL.fullmatch(text):
            return _INVALID
        number = int(text)
        return number if _INT64[0] <= number <= _INT64[1] else _INVALID
    if kind == 'float':
        if not _FLOAT.fullmatch(text):
            return _INVALID
        number = float(text)
        # ParseFloat fails on a finite number too large for a float64, where
        # Python's float() gives inf.
        return _INVALID if math.isinf(number) and 'inf' not in text.lower() else number
    return _BOOLS.get(text, _INVALID)


def _parse_int_base0(text: str) -> Any:
    match = _BASE0.fullmatch(text)
    if match is None:
        return _INVALID
    for group, base in (('hex', 16), ('oct', 8), ('bin', 2), ('oct0', 8), ('dec', 10)):
        digits = match.group(group)
        if digits is not None:
            number = int(digits.replace('_', ''), base)
            break
    else:  # pragma: no cover
        return _INVALID
    if match.group('sign') == '-':
        number = -number
    return number if _INT64[0] <= number <= _INT64[1] else _INVALID


def _as_cli_text(value: Any) -> str:
    """A Python value as Jubilant writes it in ``key=value``."""
    if isinstance(value, bool):
        return 'true' if value else 'false'
    return str(value)


def _quote(text: str) -> str:
    """A string as Go's ``%q`` writes it (closely enough)."""
    return json.dumps(text, ensure_ascii=False)


def _go_value(value: Any) -> str:
    """A YAML value as Go's ``%#v`` writes it, as Juju's message shows it."""
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer() and abs(value) < 1e21:
            return str(int(value))
        return repr(value).replace('inf', '+Inf').replace('nan', 'NaN').replace('-+', '-')
    if isinstance(value, str):
        return _quote(value)
    if isinstance(value, list):
        items = cast('list[Any]', value)
        return '[]interface {}{' + ', '.join(_go_value(v) for v in items) + '}'
    if isinstance(value, dict):
        pairs = cast('dict[Any, Any]', value).items()
        items = ', '.join(f'{_go_value(k)}:{_go_value(v)}' for k, v in pairs)
        return 'map[interface {}]interface {}{' + items + '}'
    return repr(value)
