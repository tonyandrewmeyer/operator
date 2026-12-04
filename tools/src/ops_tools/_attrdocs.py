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

"""Find the descriptions of class attributes.

An explicit description takes priority: ``dataclasses.field(metadata={'description': ...})``
for a dataclass, or ``pydantic.Field(description=...)`` for a Pydantic model or
Pydantic dataclass. Otherwise, the description is the attribute docstring: a
string literal directly after the attribute in the class body. For example::

    class Config:
        log_level: str = 'info'
        '''The level to log at.'''

gives ``log_level`` the description "The level to log at."
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import logging
from typing import Any

logger = logging.getLogger(__name__)


def get_attr_descriptions(cls: type[object]) -> dict[str, str]:
    """Get the description of each attribute of a class.

    Explicit descriptions take priority over attribute docstrings. Attribute
    docstrings are collected from the class and its base classes, and a
    docstring on a subclass takes priority over one on a base class.

    Returns:
        A dictionary mapping attribute names to descriptions. Attributes that
        have no description are not included.
    """
    descriptions = get_attr_docstrings(cls)
    # Pydantic's own base classes have attribute docstrings, so only keep the
    # ones for the model's fields.
    pydantic_fields: dict[str, Any] | None = getattr(cls, '__pydantic_fields__', None)
    if pydantic_fields is not None:
        descriptions = {attr: doc for attr, doc in descriptions.items() if attr in pydantic_fields}
    descriptions.update(_explicit_descriptions(cls))
    return descriptions


def get_attr_docstrings(cls: type[object]) -> dict[str, str]:
    """Get the attribute docstrings of a class and its base classes.

    The docstrings are found by parsing the source code of each class, so a
    class without available source contributes nothing.
    """
    docs: dict[str, str] = {}
    # Iterate child-first, so that a subclass's docstring for an attribute
    # takes priority over the base class's docstring.
    for klass in cls.__mro__:
        if klass is object:
            continue
        node = _find_class_node(klass)
        if node is None:
            continue
        for attr, doc in _attr_docstrings_from_node(node).items():
            docs.setdefault(attr, doc)
    return docs


def _explicit_descriptions(cls: type[object]) -> dict[str, str]:
    descriptions: dict[str, str] = {}
    # A plain dataclass can subclass a Pydantic dataclass, so collect from the
    # dataclass fields first and let the Pydantic fields overwrite them.
    if dataclasses.is_dataclass(cls):
        for field in dataclasses.fields(cls):
            description = field.metadata.get('description')
            if isinstance(description, str) and description:
                descriptions[field.name] = description
    # Pydantic models and Pydantic dataclasses both have this attribute. Using
    # it means that we don't need to import Pydantic here.
    pydantic_fields: dict[str, Any] = getattr(cls, '__pydantic_fields__', None) or {}
    for name, field_info in pydantic_fields.items():
        description = getattr(field_info, 'description', None)
        if isinstance(description, str) and description:
            descriptions[name] = description
    return descriptions


def _find_class_node(cls: type[object]) -> ast.ClassDef | None:
    """Find the class definition in the source code of the class's module."""
    module = inspect.getmodule(cls)
    if module is None:
        return None
    try:
        source = inspect.getsource(module)
    except (OSError, TypeError):
        logger.debug('No source code found for %s', cls.__qualname__)
        return None
    try:
        tree = ast.parse(source)
    except SyntaxError:
        logger.debug('Failed to parse source code for %s', cls.__qualname__)
        return None
    candidates = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name == cls.__name__
    ]
    if len(candidates) <= 1:
        return candidates[0] if candidates else None
    # A module can define more than one class with the same name, for example
    # in the branches of an `if` or `try` statement. From Python 3.13, the
    # class records the line where its definition starts.
    first_line = getattr(cls, '__firstlineno__', None)
    if first_line is not None:
        for node in candidates:
            start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
            if first_line in (start, node.lineno):
                return node
        return None
    # On older versions of Python, pick the definition that has the same base
    # classes and annotates the same attributes as the class does. If the
    # definitions only differ in other ways, such as their docstrings, then
    # this might find the wrong one, but it never finds a definition with
    # different attributes.
    own_attrs = set(inspect.get_annotations(cls))
    base_names = [base.__name__ for base in cls.__bases__ if base is not object]
    for node in candidates:
        if _annotated_names(node) == own_attrs and _base_names(node) == base_names:
            return node
    return None


def _annotated_names(node: ast.ClassDef) -> set[str]:
    return {
        child.target.id
        for child in node.body
        if isinstance(child, ast.AnnAssign) and isinstance(child.target, ast.Name)
    }


def _base_names(node: ast.ClassDef) -> list[str]:
    names: list[str] = []
    for base in node.bases:
        # A generic base, such as `Base[int]`, is named by the subscripted value.
        while isinstance(base, ast.Subscript):
            base = base.value
        if isinstance(base, ast.Name):
            names.append(base.id)
        elif isinstance(base, ast.Attribute):
            names.append(base.attr)
    return names


def _attr_docstrings_from_node(node: ast.ClassDef) -> dict[str, str]:
    """Extract the attribute docstrings from the body of a class definition.

    Only the class's own body is examined: attributes of nested classes are
    not included.
    """
    docs: dict[str, str] = {}
    last_attr: str | None = None
    for child in node.body:
        if isinstance(child, ast.AnnAssign) and isinstance(child.target, ast.Name):
            last_attr = child.target.id
        elif (
            isinstance(child, ast.Assign)
            and len(child.targets) == 1
            and isinstance(child.targets[0], ast.Name)
        ):
            last_attr = child.targets[0].id
        elif (
            last_attr is not None
            and isinstance(child, ast.Expr)
            and isinstance(child.value, ast.Constant)
            and isinstance(child.value.value, str)
        ):
            docs[last_attr] = inspect.cleandoc(child.value.value)
            last_attr = None
        else:
            # A docstring only belongs to an attribute if it comes directly
            # after it, so anything else in between (such as a method) means
            # that the next string isn't an attribute docstring.
            last_attr = None
    return docs
