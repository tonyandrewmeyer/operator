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

from __future__ import annotations

import ast
import dataclasses
import textwrap

import pydantic
import pydantic.dataclasses
import pytest
from ops_tools import _attrdocs

from . import conditional_classes


def _extract(source: str) -> dict[str, str]:
    tree = ast.parse(textwrap.dedent(source))
    node = tree.body[0]
    assert isinstance(node, ast.ClassDef)
    return _attrdocs._attr_docstrings_from_node(node)


def test_extract_annotated_attributes():
    docs = _extract("""\
        class Foo:
            bar: str = "bar"
            '''This is bar.'''
            baz: int = 42
            '''This is baz.'''
    """)
    assert docs == {'bar': 'This is bar.', 'baz': 'This is baz.'}


def test_extract_no_docstrings():
    docs = _extract("""\
        class Foo:
            bar: str = "bar"
            baz: int = 42
    """)
    assert docs == {}


def test_extract_some_docstrings():
    docs = _extract("""\
        class Foo:
            bar: str = "bar"
            '''This is bar.'''
            baz: int = 42
            qux: float = 3.14
            '''This is qux.'''
    """)
    assert docs == {'bar': 'This is bar.', 'qux': 'This is qux.'}


def test_extract_attribute_without_annotation():
    docs = _extract("""\
        class Foo:
            bar = "bar"
            '''This is bar.'''
    """)
    assert docs == {'bar': 'This is bar.'}


def test_extract_attribute_without_value():
    docs = _extract("""\
        class Foo:
            bar: str
            '''This is bar.'''
    """)
    assert docs == {'bar': 'This is bar.'}


def test_extract_ignores_class_docstring():
    docs = _extract("""\
        class Foo:
            '''Class docstring.'''
            bar: str = "bar"
            '''This is bar.'''
    """)
    assert docs == {'bar': 'This is bar.'}


def test_extract_method_between_attributes():
    docs = _extract("""\
        class Foo:
            bar: str = "bar"
            '''This is bar.'''

            def method(self):
                return self.bar

            baz: int = 42
            '''This is baz.'''
    """)
    assert docs == {'bar': 'This is bar.', 'baz': 'This is baz.'}


def test_extract_string_after_method_is_not_a_docstring():
    docs = _extract("""\
        class Foo:
            bar: str = "bar"

            def method(self):
                return self.bar

            '''Not a docstring for bar.'''
    """)
    assert docs == {}


def test_extract_ignores_nested_class():
    docs = _extract("""\
        class Foo:
            bar: str = "bar"
            '''This is bar.'''

            class Nested:
                baz: int = 42
                '''This is baz.'''
    """)
    assert docs == {'bar': 'This is bar.'}


def test_extract_multiple_targets():
    # There's no single attribute for the docstring to belong to.
    docs = _extract("""\
        class Foo:
            bar = baz = "bar"
            '''Not a docstring.'''
    """)
    assert docs == {}


def test_extract_cleans_multiline_docstring():
    docs = _extract("""\
        class Foo:
            bar: str = "bar"
            '''This is bar.

            It has more than one line.
            '''
    """)
    assert docs == {'bar': 'This is bar.\n\nIt has more than one line.'}


class PlainClass:
    x: int = 1
    """X doc."""
    y: str = 'hello'
    """Y doc."""


def test_plain_class():
    assert _attrdocs.get_attr_descriptions(PlainClass) == {'x': 'X doc.', 'y': 'Y doc.'}


@dataclasses.dataclass
class StdlibDataclass:
    a: int = 10
    """A doc."""
    b: str = 'world'
    """B doc."""


def test_stdlib_dataclass():
    assert _attrdocs.get_attr_descriptions(StdlibDataclass) == {'a': 'A doc.', 'b': 'B doc.'}


class ParentClass:
    x: int = 1
    """Parent X."""
    y: str = 'hello'
    """Parent Y."""


class ChildClass(ParentClass):
    x: int = 2
    """Child X."""
    z: float = 3.14
    """Child Z."""


def test_inherited_attributes():
    docs = _attrdocs.get_attr_descriptions(ChildClass)
    # The parent's docstring for x mustn't overwrite the child's.
    assert docs == {'x': 'Child X.', 'y': 'Parent Y.', 'z': 'Child Z.'}


class GrandparentClass:
    a: int = 1
    """Grandparent A."""


class MiddleClass(GrandparentClass):
    b: str = 'mid'
    """Middle B."""


class GrandchildClass(MiddleClass):
    a: int = 99
    """Grandchild A."""
    c: float = 2.0
    """Grandchild C."""


def test_deep_inheritance():
    docs = _attrdocs.get_attr_descriptions(GrandchildClass)
    assert docs == {'a': 'Grandchild A.', 'b': 'Middle B.', 'c': 'Grandchild C.'}


@dataclasses.dataclass
class ParentDataclass:
    x: int = 1
    """Parent X."""
    y: str = 'hello'
    """Parent Y."""


@dataclasses.dataclass
class ChildDataclass(ParentDataclass):
    x: int = 2
    """Child X."""


def test_inherited_dataclass_fields():
    docs = _attrdocs.get_attr_descriptions(ChildDataclass)
    assert docs == {'x': 'Child X.', 'y': 'Parent Y.'}


@dataclasses.dataclass
class ExplicitDataclass:
    a: int = dataclasses.field(default=1, metadata={'description': 'Explicit A.'})
    """Docstring A."""
    b: int = 2
    """Docstring B."""


def test_dataclass_explicit_description_wins():
    docs = _attrdocs.get_attr_descriptions(ExplicitDataclass)
    assert docs == {'a': 'Explicit A.', 'b': 'Docstring B.'}


@dataclasses.dataclass
class ExplicitChildDataclass(ParentDataclass):
    y: str = dataclasses.field(default='hi', metadata={'description': 'Explicit child Y.'})


def test_inherited_explicit_description_wins():
    docs = _attrdocs.get_attr_descriptions(ExplicitChildDataclass)
    assert docs == {'x': 'Parent X.', 'y': 'Explicit child Y.'}


class PydanticModel(pydantic.BaseModel):
    x: int = pydantic.Field(default=1, description='X from Pydantic.')
    """X docstring."""
    y: str = 'hi'
    """Y docstring."""
    z: float = 1.5


def test_pydantic_model():
    docs = _attrdocs.get_attr_descriptions(PydanticModel)
    assert docs == {'x': 'X from Pydantic.', 'y': 'Y docstring.'}


class PydanticChildModel(PydanticModel):
    y: str = 'hello'
    """Child Y docstring."""


def test_inherited_pydantic_model():
    docs = _attrdocs.get_attr_descriptions(PydanticChildModel)
    assert docs == {'x': 'X from Pydantic.', 'y': 'Child Y docstring.'}


@pydantic.dataclasses.dataclass
class PydanticDataclass:
    x: int = pydantic.Field(default=1, description='X from Pydantic.')
    y: str = 'hi'
    """Y docstring."""


def test_pydantic_dataclass():
    docs = _attrdocs.get_attr_descriptions(PydanticDataclass)
    assert docs == {'x': 'X from Pydantic.', 'y': 'Y docstring.'}


class NoDocstringsClass:
    x: int = 1
    y: str = 'hello'


def test_no_docstrings():
    assert _attrdocs.get_attr_descriptions(NoDocstringsClass) == {}


def test_no_source():
    namespace: dict[str, object] = {}
    exec('class NoSource:\n    x: int = 1\n    """X doc."""\n', namespace)  # ruff: ignore[exec-builtin]
    cls = namespace['NoSource']
    assert isinstance(cls, type)
    assert _attrdocs.get_attr_descriptions(cls) == {}


def test_class_defined_in_function():
    class Local:
        x: int = 1
        """Local X."""

    assert _attrdocs.get_attr_descriptions(Local) == {'x': 'Local X.'}


def test_conditionally_defined_class():
    docs = _attrdocs.get_attr_descriptions(conditional_classes.Config)
    assert docs == {'name': 'The current name.', 'port': 'The port to listen on.'}


def test_class_defined_after_conditional_import():
    docs = _attrdocs.get_attr_descriptions(conditional_classes.MaybePydanticConfig)
    assert docs == {'name': 'The name, from a Pydantic model.'}


def test_annotation_from_type_checking_import():
    docs = _attrdocs.get_attr_descriptions(conditional_classes.TypeCheckingConfig)
    assert docs == {'token': 'A secret holding the token.'}


@pytest.mark.parametrize('description', ['', None, 42])
def test_ignores_unusable_explicit_description(description: object):
    @dataclasses.dataclass
    class Config:
        x: int = dataclasses.field(default=1, metadata={'description': description})
        """X docstring."""

    assert _attrdocs.get_attr_descriptions(Config) == {'x': 'X docstring.'}
