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

import dataclasses
import textwrap

import ops_tools
import yaml


@dataclasses.dataclass(frozen=True, kw_only=True)
class LongConfig:
    endpoint: str = (
        'https://example.com/a/rather/long/path/that/goes/past/eighty/columns/on/its/own'
    )
    """The endpoint to connect to. This description is long enough that it goes well past eighty columns."""  # ruff: ignore[line-too-long]

    log_format: str = 'text'
    """The format of the log output.

    Each line of a docstring that runs over more than one line stays on its own line,
    and the indentation of an example is kept:

        log-format: json
    """

    trailing_space: str = 'x'
    """A line that ends with a space \nhas to be quoted instead."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class LongAction:
    """Do something that needs a long description, which goes well past eighty columns."""

    first_parameter_name: str
    second_parameter_name: str
    third_parameter_name: str
    fourth_parameter_name: str
    choice: str = 'a'
    """The choice to make.

    Choose carefully.
    """


def test_config_yaml_layout():
    generated = ops_tools.config_to_yaml(LongConfig)
    assert generated == textwrap.dedent("""\
        config:
          options:
            endpoint:
              type: string
              default: https://example.com/a/rather/long/path/that/goes/past/eighty/columns/on/its/own
              description: The endpoint to connect to. This description is long enough that it goes well past eighty columns.
            log-format:
              type: string
              default: text
              description: |-
                The format of the log output.

                Each line of a docstring that runs over more than one line stays on its own line,
                and the indentation of an example is kept:

                    log-format: json
            trailing-space:
              type: string
              default: x
              description: "A line that ends with a space \\nhas to be quoted instead."
        """)  # ruff: ignore[line-too-long]
    assert yaml.safe_load(generated) == {'config': ops_tools.config_to_juju_schema(LongConfig)}


def test_actions_yaml_layout():
    generated = ops_tools.actions_to_yaml(LongAction)
    assert generated == textwrap.dedent("""\
        actions:
          long:
            description: Do something that needs a long description, which goes well past eighty columns.
            params:
              first-parameter-name:
                type: string
              second-parameter-name:
                type: string
              third-parameter-name:
                type: string
              fourth-parameter-name:
                type: string
              choice:
                type: string
                description: |-
                  The choice to make.

                  Choose carefully.
                default: a
            required: [first-parameter-name, second-parameter-name, third-parameter-name, fourth-parameter-name]
            additionalProperties: false
        """)  # ruff: ignore[line-too-long]
    assert yaml.safe_load(generated) == {'actions': ops_tools.action_to_juju_schema(LongAction)}
