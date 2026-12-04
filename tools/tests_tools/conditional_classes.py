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

"""Classes that are defined conditionally, for the attribute docstring tests."""

from __future__ import annotations

import dataclasses
import typing

if typing.TYPE_CHECKING:
    # This import only happens when type checking, so the annotation below
    # can't be evaluated at runtime.
    import ops

try:
    import pydantic
except ImportError:
    pydantic = None

# The first definition never runs. Before Python 3.13, `inspect.getsource()`
# returns the first class in the module with a matching name, so this makes
# sure that the docstrings come from the definition that ran.
_USE_LEGACY_CONFIG = False

if _USE_LEGACY_CONFIG:

    @dataclasses.dataclass
    class Config:  # pyright: ignore[reportRedeclaration]
        name: str = 'legacy'
        """The legacy name."""

else:

    @dataclasses.dataclass
    class Config:
        name: str = 'current'
        """The current name."""

        port: int = 8080
        """The port to listen on."""


if pydantic is None:

    @dataclasses.dataclass
    class MaybePydanticConfig:  # pyright: ignore[reportRedeclaration]
        name: str = 'plain'
        """The name, from a dataclass."""

else:

    class MaybePydanticConfig(pydantic.BaseModel):
        name: str = 'pydantic'
        """The name, from a Pydantic model."""


@dataclasses.dataclass
class TypeCheckingConfig:
    token: ops.Secret | None = None
    """A secret holding the token."""
