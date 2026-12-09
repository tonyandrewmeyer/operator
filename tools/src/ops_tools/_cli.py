# Copyright 2026 Canonical Ltd.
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

"""The ``ops-tools`` command."""

from __future__ import annotations

import argparse
import difflib
import importlib
import pathlib
import re
import sys
import types
from collections.abc import Sequence

from . import _edit_yaml
from ._generate_yaml import _dump_yaml, action_to_juju_schema, config_to_juju_schema


class _CommandError(Exception):
    """A problem to report to the user without a traceback."""


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``ops-tools`` command, and return its exit status.

    The exit status is 0 on success, 1 if ``--check`` finds that the file
    doesn't match the generated YAML, and 2 for any other problem.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return _generate(args)
    except _CommandError as e:
        print(f'ops-tools {args.command}: error: {e}', file=sys.stderr)
        return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='ops-tools',
        description='Tools for developing charms with Ops.',
    )
    subparsers = parser.add_subparsers(dest='command', required=True, metavar='COMMAND')
    commands = (
        (
            'generate-config',
            'config',
            'Config',
            'Generate the config section of charmcraft.yaml from Python classes.',
        ),
        (
            'generate-actions',
            'actions',
            '.+Action',
            'Generate the actions section of charmcraft.yaml from Python classes.',
        ),
    )
    for command, section, default_class, description in commands:
        subparser = subparsers.add_parser(command, help=description, description=description)
        subparser.add_argument(
            '--class',
            dest='classes',
            action='append',
            metavar='CLASS',
            help=(
                'A class to generate the YAML from. Give the name of a class in src/charm.py, '
                'a regular expression that matches the names of classes in src/charm.py, or '
                'module:Class for a class in another module. Classes that src/charm.py '
                'imports count as being in src/charm.py. Can be given more than once. '
                f'Defaults to {default_class}.'
            ),
        )
        subparser.add_argument(
            '--path',
            type=pathlib.Path,
            default=pathlib.Path(),
            help="The charm's root directory. Defaults to the current directory.",
        )
        subparser.add_argument(
            '--out',
            default='charmcraft.yaml',
            help=(
                'The file to write the YAML to, relative to the charm directory. '
                'If the file exists, only the generated section is replaced. '
                'Use - to write to standard output. Defaults to charmcraft.yaml.'
            ),
        )
        subparser.add_argument(
            '--check',
            action='store_true',
            help=(
                "Don't write anything. If the file doesn't match the generated YAML, "
                'print a diff and exit with status 1.'
            ),
        )
        subparser.set_defaults(section=section, default_class=default_class)
    return parser


def _generate(args: argparse.Namespace) -> int:
    root: pathlib.Path = args.path
    section: str = args.section
    classes = _find_classes(args.classes or [args.default_class], root)
    schema = _schema(section, classes)
    if args.out == '-':
        if args.check:
            raise _CommandError('--check needs a file to compare with, so --out cannot be -')
        sys.stdout.write(_dump_yaml({section: schema}))
        return 0

    path = root / args.out
    old = path.read_text() if path.exists() else ''
    new = _updated_file(old, path.name, section, schema)
    if args.check:
        if new == old:
            return 0
        sys.stdout.writelines(
            difflib.unified_diff(
                _diff_lines(old), _diff_lines(new), str(path), f'{path} (generated)'
            )
        )
        print(f"{path} doesn't match the generated YAML.", file=sys.stderr)
        return 1
    if new != old:
        path.write_text(new)
    return 0


def _schema(section: str, classes: Sequence[type[object]]) -> dict[str, object]:
    """Generate the schema for the section from all of the classes.

    For config, this is the value of the ``config`` key, with the options from
    every class under ``options``. For actions, it's the value of the
    ``actions`` key.
    """
    merged: dict[str, object] = {}
    for cls in classes:
        if section == 'config':
            schema: dict[str, object] = dict(config_to_juju_schema(cls)['options'])
            kind = 'config option'
        else:
            schema = dict(action_to_juju_schema(cls))
            kind = 'action'
        for name, value in schema.items():
            if name in merged:
                raise _CommandError(f'more than one class generates the {name!r} {kind}')
            merged[name] = value
    if section == 'config':
        return {'options': merged}
    return merged


def _updated_file(old: str, filename: str, section: str, schema: dict[str, object]) -> str:
    """Get the new content of the output file, with the generated YAML in it."""
    # A charm can have separate actions.yaml and config.yaml files instead of
    # putting everything in charmcraft.yaml. These have the content of the
    # section without the top-level key: all of actions.yaml is generated,
    # and config.yaml has the options under a top-level options key.
    if section == 'actions' and filename == 'actions.yaml':
        return _dump_yaml(schema)
    if section == 'config' and filename == 'config.yaml':
        return _edit_yaml.replace_section(old, 'options', _dump_yaml(schema))
    return _edit_yaml.replace_section(old, section, _dump_yaml({section: schema}))


def _diff_lines(text: str) -> list[str]:
    # Without a final newline, the last line would run into the next line of
    # the diff.
    return [line if line.endswith('\n') else f'{line}\n' for line in text.splitlines(True)]


def _find_classes(specs: Sequence[str], root: pathlib.Path) -> list[type[object]]:
    """Find the classes that the ``--class`` arguments refer to.

    A class that a regular expression matches is left out if another of the
    matched classes inherits from it, so that a base class that a charm
    imports only to subclass doesn't generate YAML of its own. A class given
    by name is always kept.
    """
    _add_charm_to_path(root)
    # Map each class to whether it was only matched by a regular expression,
    # keeping the order the classes were found in.
    found: dict[type[object], bool] = {}
    for spec in specs:
        module_name, colon, pattern = spec.rpartition(':')
        module = _import(module_name) if colon else _import_charm(root)
        is_name = pattern.isidentifier()
        try:
            regex = re.compile(pattern)
        except re.error as e:
            raise _CommandError(
                f'{pattern!r} is not a class name or a regular expression: {e}'
            ) from None
        matches = [
            value
            for name, value in vars(module).items()
            if isinstance(value, type) and regex.fullmatch(name)
        ]
        if not matches:
            what = 'named' if is_name else 'matching'
            raise _CommandError(f'there is no class {what} {pattern!r} in {_describe(module)}')
        for cls in matches:
            found[cls] = found.get(cls, True) and not is_name
    return [
        cls
        for cls, from_regex in found.items()
        if not from_regex or not any(issubclass(other, cls) for other in found if other is not cls)
    ]


def _add_charm_to_path(root: pathlib.Path) -> None:
    # Charm code imports its own modules from src/, and charm libraries from
    # lib/, in the same way as when the charm runs.
    for directory in ('lib', 'src'):
        path = str((root / directory).resolve())
        if path not in sys.path:
            sys.path.insert(0, path)


def _import_charm(root: pathlib.Path) -> types.ModuleType:
    path = root / 'src' / 'charm.py'
    if not path.is_file():
        raise _CommandError(
            f'{path} does not exist. Use --path to give the charm directory, '
            'or module:Class to give a class in another module.'
        )
    module = _import('charm')
    if module.__file__ is None or pathlib.Path(module.__file__).resolve() != path.resolve():
        raise _CommandError(f"importing 'charm' found {module.__file__}, not {path}")
    return module


def _import(name: str) -> types.ModuleType:
    try:
        return importlib.import_module(name)
    except ImportError as e:
        raise _CommandError(
            f"can't import {name}: {e}. Run ops-tools in an environment that has the "
            "charm's dependencies installed."
        ) from None


def _describe(module: types.ModuleType) -> str:
    if module.__name__ == 'charm':
        return 'src/charm.py'
    return module.__name__
