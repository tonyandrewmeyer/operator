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

"""Replace a section of an existing YAML file, keeping the rest of the file as it is."""

from __future__ import annotations

import re


def replace_section(text: str, key: str, section: str) -> str:
    """Replace the top-level ``key`` section of a YAML document with ``section``.

    The section starts at the first line that begins with ``key:``, and runs
    until the next line that starts with something other than whitespace or
    ``#``. Blank lines and unindented comments at the end of the section are
    kept, because they usually belong with whatever comes next. Everything
    outside the section is left exactly as it was, including comments and the
    order of the other keys.

    This edits the text rather than loading and dumping the YAML, because
    PyYAML doesn't keep comments or layout.

    If there's no ``key`` section, ``section`` is added at the end of the
    document, after a blank line.

    Args:
        text: The existing YAML document.
        key: The top-level key to replace, such as ``config``.
        section: The YAML to put in its place, starting with ``key:`` and
            ending with a newline.
    """
    lines = text.splitlines(keepends=True)
    start_pattern = re.compile(rf'{re.escape(key)}:(\s|$)')
    start = next((i for i, line in enumerate(lines) if start_pattern.match(line)), None)
    if start is None:
        if not text:
            return section
        if text.endswith('\n\n'):
            return text + section
        if text.endswith('\n'):
            return f'{text}\n{section}'
        return f'{text}\n\n{section}'
    end = start + 1
    while end < len(lines) and _continues_section(lines[end]):
        end += 1
    while end > start + 1 and (not lines[end - 1].strip() or lines[end - 1].startswith('#')):
        end -= 1
    return ''.join(lines[:start]) + section + ''.join(lines[end:])


def _continues_section(line: str) -> bool:
    return not line.strip() or line[0].isspace() or line.startswith('#')
