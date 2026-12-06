# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.

"""Globbing inside a unit's filesystem translation.

Python 3.13's ``pathlib`` globs through ``glob._StringGlobber``, which holds
``os.scandir`` and ``os.lstat`` as class attributes taken when ``glob`` was
imported, so replacing them on ``os`` alone left ``Path.glob()`` and
``Path.rglob()`` listing the host's directories.
"""

from __future__ import annotations

import glob
import os
import pathlib

import pytest
from scenario._unit_filesystem import UnitFilesystem, translated


@pytest.fixture
def root(tmp_path: pathlib.Path) -> pathlib.Path:
    root = tmp_path / 'root'
    (root / 'srv' / 'data' / 'sub').mkdir(parents=True)
    (root / 'srv' / 'data' / 'sub' / 'x.csv').write_text('n\n1\n')
    (root / 'srv' / 'data' / 'y.json').write_text('{}')
    return root


def test_path_glob_and_rglob_see_the_units_files(root: pathlib.Path):
    with translated(UnitFilesystem(root)):
        data = pathlib.Path('/srv/data')
        assert sorted(map(str, data.rglob('*'))) == [
            '/srv/data/sub',
            '/srv/data/sub/x.csv',
            '/srv/data/y.json',
        ]
        assert [str(p) for p in data.glob('*/*.csv')] == ['/srv/data/sub/x.csv']
        # A pattern with no wildcard is checked for existence, not listed.
        assert [str(p) for p in data.glob('sub/x.csv')] == ['/srv/data/sub/x.csv']
        assert sorted(glob.glob('/srv/data/**', recursive=True)) == [
            '/srv/data/',
            '/srv/data/sub',
            '/srv/data/sub/x.csv',
            '/srv/data/y.json',
        ]
    # Outside the block, globbing is the host's again.
    assert list(root.rglob('*.csv')) == [root / 'srv' / 'data' / 'sub' / 'x.csv']


def test_a_function_the_platform_lacks_is_left_out(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    # Pyodide's os has no link(), and translation must still work there.
    monkeypatch.delattr(os, 'link')
    with translated(UnitFilesystem(root)):
        assert [str(p) for p in pathlib.Path('/srv/data').glob('*.json')] == ['/srv/data/y.json']
    assert not hasattr(os, 'link')


def _held_by_glob_classes() -> list[tuple[type, str]]:
    return [
        (cls, name)
        for cls in vars(glob).values()
        if isinstance(cls, type) and cls.__module__ == glob.__name__
        for name, attr in vars(cls).items()
        if isinstance(attr, staticmethod) and attr.__func__ in (os.scandir, os.lstat)
    ]


@pytest.mark.skipif(
    not _held_by_glob_classes(),
    reason="this Python's glob holds no os function as a class attribute (only 3.13's does)",
)
def test_glob_class_attributes_are_replaced_and_put_back(root: pathlib.Path):
    held = _held_by_glob_classes()
    before = [vars(cls)[name] for cls, name in held]
    with translated(UnitFilesystem(root)):
        for (cls, name), original in zip(held, before, strict=True):
            attr = vars(cls)[name]
            assert isinstance(attr, staticmethod)
            # The same replacement that os has for the length of the block.
            assert attr.__func__ == getattr(os, original.__func__.__name__)
            assert attr.__func__ is not original.__func__
    # The static methods themselves are put back, not the functions they hold.
    assert [vars(cls)[name] for cls, name in held] == before
