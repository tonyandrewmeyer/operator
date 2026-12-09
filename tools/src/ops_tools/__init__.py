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

"""Tools for developing Ops charms.

Generate the ``config`` section of ``charmcraft.yaml`` from the Python class
that a charm loads its config into with :meth:`ops.CharmBase.load_config`, and
the ``actions`` section from the classes that it loads action parameters into
with :meth:`ops.ActionEvent.load_params`.

Most charms use the ``ops-tools`` command rather than these functions. For
example, ``ops-tools generate-config`` replaces the ``config`` section of
``charmcraft.yaml`` with the YAML generated from the ``Config`` class in
``src/charm.py``.
"""

from ._generate_yaml import (
    ActionDict,
    OptionDict,
    ParamDict,
    action_to_juju_schema,
    actions_to_yaml,
    config_to_juju_schema,
    config_to_yaml,
)

__all__ = [
    'ActionDict',
    'OptionDict',
    'ParamDict',
    'action_to_juju_schema',
    'actions_to_yaml',
    'config_to_juju_schema',
    'config_to_yaml',
]
