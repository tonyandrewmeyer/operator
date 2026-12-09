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

from __future__ import annotations

import textwrap

import pytest
from ops_tools._edit_yaml import replace_section

SECTION = 'config:\n  options:\n    new: {type: int}\n'


@pytest.mark.parametrize(
    ('before', 'after'),
    [
        pytest.param(
            """\
            name: my-charm
            config:
              options:
                old:
                  type: string
            actions:
              do-thing: {}
            """,
            """\
            name: my-charm
            config:
              options:
                new: {type: int}
            actions:
              do-thing: {}
            """,
            id='middle',
        ),
        pytest.param(
            """\
            config:
              options:
                old: {type: string}
            name: my-charm
            """,
            """\
            config:
              options:
                new: {type: int}
            name: my-charm
            """,
            id='start',
        ),
        pytest.param(
            """\
            name: my-charm
            config:
              options:
                old: {type: string}
            """,
            """\
            name: my-charm
            config:
              options:
                new: {type: int}
            """,
            id='end',
        ),
        pytest.param(
            """\
            name: my-charm
            config:
              options:
                old: {type: string}""",
            """\
            name: my-charm
            config:
              options:
                new: {type: int}
            """,
            id='end-without-newline',
        ),
        pytest.param(
            """\
            # The charm's name.
            name: my-charm  # A trailing comment.

            # Config, generated from the Config class.
            config:
              # A comment inside the section.
              options:
                old: {type: string}
            # An unindented comment inside the section.
                other: {type: string}

            # Actions come next.

            actions:
              do-thing: {}
            """,
            """\
            # The charm's name.
            name: my-charm  # A trailing comment.

            # Config, generated from the Config class.
            config:
              options:
                new: {type: int}

            # Actions come next.

            actions:
              do-thing: {}
            """,
            id='comments',
        ),
        pytest.param(
            """\
            name: my-charm
            config: {options: {old: {type: string}}}
            parts: {}
            """,
            """\
            name: my-charm
            config:
              options:
                new: {type: int}
            parts: {}
            """,
            id='flow-style',
        ),
        pytest.param(
            """\
            name: my-charm
            config:
            parts: {}
            """,
            """\
            name: my-charm
            config:
              options:
                new: {type: int}
            parts: {}
            """,
            id='empty-section',
        ),
        pytest.param(
            """\
            configuration: {}
            config:
                options:
                    old: {type: string}
            config-two: {}
            """,
            """\
            configuration: {}
            config:
              options:
                new: {type: int}
            config-two: {}
            """,
            id='similar-keys',
        ),
        pytest.param(
            """\
            parts:
              charm:
                config:
                  key: value
            config:
              options: {}
            """,
            """\
            parts:
              charm:
                config:
                  key: value
            config:
              options:
                new: {type: int}
            """,
            id='indented-key',
        ),
    ],
)
def test_replace_section(before: str, after: str):
    assert replace_section(textwrap.dedent(before), 'config', SECTION) == textwrap.dedent(after)


@pytest.mark.parametrize(
    ('before', 'after'),
    [
        pytest.param('', SECTION, id='empty'),
        pytest.param('name: my-charm\n', f'name: my-charm\n\n{SECTION}', id='newline'),
        pytest.param('name: my-charm\n\n', f'name: my-charm\n\n{SECTION}', id='blank-line'),
        pytest.param('name: my-charm', f'name: my-charm\n\n{SECTION}', id='no-newline'),
        pytest.param(
            'name: my-charm\n# config:\n', f'name: my-charm\n# config:\n\n{SECTION}', id='comment'
        ),
    ],
)
def test_replace_missing_section(before: str, after: str):
    assert replace_section(before, 'config', SECTION) == after


def test_replace_section_only_replaces_the_first():
    before = 'config:\n  options: {}\nconfig:\n  options: {}\n'
    after = f'{SECTION}config:\n  options: {{}}\n'
    assert replace_section(before, 'config', SECTION) == after
