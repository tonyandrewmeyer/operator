# Copyright 2027 Canonical Ltd.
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

"""Hypothesis property-based tests for ops.JujuVersion.

``JujuVersion`` parses ``JUJU_VERSION`` and orders versions the way Juju
does, and the feature gates (``has_secrets`` and friends) are built on that
ordering. The tests check parsing and ordering against a plain port of
Juju's own rules (``Parse`` and ``Number.Compare`` in the ``juju/version``
Go module), that ``repr`` round-trips, and that a feature gate never turns
off as the version goes up, apart from the one documented exception.

Juju's strict ``Parse`` needs a patch number, but ``JujuVersion`` also
accepts ``major.minor`` and reads it as ``major.minor.0``, so the oracle
does too.
"""

from __future__ import annotations

import dataclasses
import functools
import string

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from ops import JujuVersion

# Juju allows up to nine digits in each number.
_MAX_NUMBER = 999_999_999


@dataclasses.dataclass(frozen=True)
class _Version:
    major: int
    minor: int
    tag: str
    patch: int
    build: int


# ── Oracle: Juju's parsing and ordering ─────────────────────────────────────


def _number(text: str) -> int | None:
    # Go's regexp \d is ASCII only.
    if not 1 <= len(text) <= 9 or any(c not in string.digits for c in text):
        return None
    return int(text)


def _juju_parse(s: str) -> _Version | None:
    """Parse a version string the way Juju does, without regular expressions."""
    parts = s.split('.')
    if len(parts) < 2:
        return None
    major = _number(parts[0])
    if major is None:
        return None
    tag = ''
    minor_text, dash, tagged = parts[1].partition('-')
    minor = _number(minor_text)
    if minor is None:
        return None
    rest = parts[2:]
    if dash:
        # The form is major.minor-<tag><patch>[.<build>].
        letters = tagged.rstrip(string.digits)
        tag, patch_text = letters, tagged[len(letters) :]
        if not tag or any(c not in string.ascii_lowercase for c in tag):
            return None
        patch = _number(patch_text)
    elif rest:
        # The form is major.minor.<patch>[.<build>].
        patch = _number(rest.pop(0))
    else:
        # The form is major.minor, which JujuVersion reads as major.minor.0.
        return _Version(major, minor, '', 0, 0)
    if patch is None or len(rest) > 1:
        return None
    build = 0
    if rest:
        build = _number(rest[0])
        if build is None:
            return None
    return _Version(major, minor, tag, patch, build)


def _juju_compare(a: _Version, b: _Version) -> int:
    """Port of Number.Compare: -1, 0 or 1."""
    if a == b:
        return 0
    if a.major != b.major:
        less = a.major < b.major
    elif a.minor != b.minor:
        less = a.minor < b.minor
    elif a.tag != b.tag:
        if a.tag == '':
            less = False
        elif b.tag == '':
            less = True
        else:
            less = a.tag < b.tag
    elif a.patch != b.patch:
        less = a.patch < b.patch
    else:
        less = a.build < b.build
    return -1 if less else 1


def _cmp(a: JujuVersion | str, b: JujuVersion | str) -> int:
    lt, eq, gt = a < b, a == b, a > b
    assert [lt, eq, gt].count(True) == 1, (a, b, lt, eq, gt)
    assert (a <= b) == (lt or eq)
    assert (a >= b) == (gt or eq)
    assert (a != b) == (not eq)
    return -1 if lt else 0 if eq else 1


# ── Strategies ──────────────────────────────────────────────────────────────

# Many draws stay near the versions the feature gates care about, so that
# gate boundaries, equal parts and tag-vs-release ties come up often.
_small = st.integers(0, 8)
_numbers = st.one_of(_small, st.integers(0, _MAX_NUMBER))
_tags = st.one_of(
    st.sampled_from(['', '', 'alpha', 'beta', 'rc']),
    st.text(string.ascii_lowercase, min_size=1, max_size=4),
)


@st.composite
def _versions(draw: st.DrawFn) -> _Version:
    return _Version(
        major=draw(st.one_of(st.integers(2, 4), _numbers)),
        minor=draw(_numbers),
        tag=draw(_tags),
        patch=draw(_numbers),
        build=draw(st.one_of(st.just(0), _numbers)),
    )


def _zeros(draw: st.DrawFn, n: int) -> str:
    # Leading zeros are allowed, as long as the number stays within 9 digits.
    text = str(n)
    return '0' * draw(st.integers(0, 9 - len(text))) + text


@st.composite
def _spellings(draw: st.DrawFn) -> tuple[_Version, str]:
    """A version and one of the ways to write it."""
    v = draw(_versions())
    if draw(st.booleans()):
        # Each number may have leading zeros.
        major, minor, patch, build = (
            _zeros(draw, n) for n in (v.major, v.minor, v.patch, v.build)
        )
    else:
        major, minor, patch, build = (str(n) for n in (v.major, v.minor, v.patch, v.build))
    if v.tag:
        s = f'{major}.{minor}-{v.tag}{patch}'
    elif v.patch == 0 and v.build == 0 and draw(st.booleans()):
        return v, f'{major}.{minor}'
    else:
        s = f'{major}.{minor}.{patch}'
    if v.build or draw(st.booleans()):
        s += f'.{build}'
    return v, s


# Strings made of the characters versions use, plus a few near misses, so that
# most are almost valid. Non-ASCII digits and newlines are left to
# test_rejects_non_ascii_digits_and_trailing_newline.
_near_misses = st.text(string.digits + '.-abrz_A +', max_size=16)


# Every feature gate, so that a new one is covered without editing this file.
_GATES = sorted(
    name for name in vars(JujuVersion) if name.startswith(('has_', 'is_', 'supports_'))
)


def _gate(v: JujuVersion, name: str) -> bool:
    value = getattr(v, name)
    return bool(value() if callable(value) else value)


def _build(v: _Version) -> JujuVersion:
    if v.tag:
        s = f'{v.major}.{v.minor}-{v.tag}{v.patch}.{v.build}'
    else:
        s = f'{v.major}.{v.minor}.{v.patch}.{v.build}'
    return JujuVersion(s)


# ── Properties ──────────────────────────────────────────────────────────────


@given(_spellings())
@example((_Version(3, 6, '', 0, 0), '3.6'))
@example((_Version(3, 6, 'beta', 0, 0), '3.6-beta0'))
@example((_Version(2, 9, '', 42, 1), '002.09.042.1'))
def test_parses_each_field(case: tuple[_Version, str]):
    v, s = case
    assert _juju_parse(s) == v  # Check the oracle too.
    parsed = JujuVersion(s)
    assert (parsed.major, parsed.minor, parsed.tag, parsed.patch, parsed.build) == (
        v.major,
        v.minor,
        v.tag,
        v.patch,
        v.build,
    )


@given(_near_misses)
@example('3.6-1')
@example('3.6.1-beta')
@example('3.6.1.2.3')
@example('1234567890.1')
@example('3.')
def test_accepts_exactly_what_juju_accepts(s: str):
    expected = _juju_parse(s)
    try:
        v = JujuVersion(s)
    except RuntimeError:
        assert expected is None, s
    else:
        assert expected == _Version(v.major, v.minor, v.tag, v.patch, v.build), s


@st.composite
def _lookalikes(draw: st.DrawFn) -> str:
    """A valid version with a non-ASCII digit swapped in, or a newline added."""
    _, s = draw(_spellings())
    if draw(st.booleans()):
        return s + '\n'
    # Swap one ASCII digit for the same digit in another script: Arabic-Indic,
    # Devanagari or fullwidth.
    i = draw(st.sampled_from([i for i, c in enumerate(s) if c in string.digits]))
    base = draw(st.sampled_from([0x0660, 0x0966, 0xFF10]))
    return s[:i] + chr(base + int(s[i])) + s[i + 1 :]


@pytest.mark.xfail(
    strict=True,
    reason='JujuVersion accepts non-ASCII digits and a trailing newline, which Juju rejects',
)
@given(_lookalikes())
@example('3.6.1\n')
@example('\uff13.6.1')
def test_rejects_non_ascii_digits_and_trailing_newline(s: str):
    assert _juju_parse(s) is None  # Check the oracle too.
    with pytest.raises(RuntimeError):
        JujuVersion(s)


@given(_versions())
def test_repr_round_trips(v: _Version):
    version = _build(v)
    text = repr(version)
    again = JujuVersion(text)
    assert again == version
    assert repr(again) == text
    assert _juju_parse(text) == v


@given(_versions(), _versions())
@example(_Version(3, 0, 'beta', 3, 0), _Version(3, 0, '', 0, 0))
@example(_Version(3, 6, 'rc', 1, 0), _Version(3, 6, 'rc', 1, 1))
@example(_Version(3, 6, '', 0, 0), _Version(3, 6, '', 0, 0))
def test_order_matches_juju(a: _Version, b: _Version):
    expected = _juju_compare(a, b)
    va, vb = _build(a), _build(b)
    assert _cmp(va, vb) == expected
    # A string on either side compares the same as a JujuVersion.
    assert _cmp(va, repr(vb)) == expected
    assert _cmp(repr(va), vb) == expected


@given(st.lists(_versions(), max_size=8))
def test_sorting_matches_juju(vs: list[_Version]):
    ordered = sorted(_build(v) for v in vs)
    expected = sorted(vs, key=functools.cmp_to_key(_juju_compare))
    assert [repr(v) for v in ordered] == [repr(_build(v)) for v in expected]


@pytest.mark.parametrize('gate', _GATES)
@given(_versions(), _versions())
@example(_Version(3, 0, 'beta', 3, 0), _Version(3, 0, '', 0, 0))
@example(_Version(3, 1, 'beta', 6, 0), _Version(3, 1, '', 5, 0))
@example(_Version(3, 2, '', 0, 0), _Version(3, 2, '', 1, 0))
def test_feature_gates_do_not_turn_off(gate: str, a: _Version, b: _Version):
    if _juju_compare(a, b) > 0:
        a, b = b, a
    low, high = _build(a), _build(b)
    if not _gate(low, gate):
        return
    # Documented exception: 3.2.0, and the 3.2 pre-releases before it,
    # shipped an older Pebble than 3.1.6 did.
    if (
        gate == 'supports_exec_service_context'
        and (b.major, b.minor) == (3, 2)
        and (b.tag or (b.patch, b.build) < (1, 0))
    ):
        return
    assert _gate(high, gate), (repr(low), repr(high))
