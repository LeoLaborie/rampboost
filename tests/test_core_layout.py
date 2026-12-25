"""How the files of ``rampboost/_core`` are organised.

A name means the same thing in every module, and modules import names, never modules or aliases.

These tests read the source code without running it. The last one finds methods and attributes
that are read but defined nowhere: Python only reports them when the line runs, and some lines of
the core run on very few datasets.
"""

import ast
from collections import defaultdict
from pathlib import Path

import rampboost._core

FILES = sorted(Path(rampboost._core.__file__).parent.glob("*.py"))
TREES = {path.name: ast.parse(path.read_text(encoding="utf-8")) for path in FILES}

ALLOWED_IMPORTS = {
    "dataclasses",
    "functools",
    "math",
    "numpy",
    "scipy",
    "sklearn.base",
    "sklearn.exceptions",
    "sklearn.model_selection",
    "sklearn.utils.validation",
}


def nodes(*kinds):
    """(place, node) for every node of these kinds in the folder."""
    for file, tree in TREES.items():
        for node in ast.walk(tree):
            if isinstance(node, kinds):
                yield f"{file}:{node.lineno}", node


def top_level_names(file):
    """(name, what it means) for the definitions and the outside imports of a module."""
    for node in TREES[file].body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            yield node.name, file
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                yield from ((n.id, file) for n in ast.walk(target) if isinstance(n, ast.Name))
        elif isinstance(node, ast.Import | ast.ImportFrom) and not is_internal(node):
            module = f"{node.module}." if isinstance(node, ast.ImportFrom) else ""
            yield from ((name.asname or name.name, module + name.name) for name in node.names)


def is_internal(node):
    return isinstance(node, ast.ImportFrom) and node.level > 0


# One file.


def test_a_name_means_the_same_thing_in_every_module():
    meanings = defaultdict(set)
    for file in TREES:
        for name, meaning in top_level_names(file):
            meanings[name].add(meaning)
    assert {name: found for name, found in meanings.items() if len(found) > 1} == {}


def test_modules_import_names_from_each_other():
    """``from ._loss import _refit``, but not ``from . import _loss`` or ``from .. import x``."""
    wrong = [
        place
        for place, node in nodes(ast.ImportFrom)
        if is_internal(node) and (node.level > 1 or not node.module or node.names[0].name == "*")
    ]
    assert wrong == []


def test_internal_imports_have_no_alias():
    wrong = [
        place
        for place, node in nodes(ast.ImportFrom)
        if is_internal(node) and any(name.asname for name in node.names)
    ]
    assert wrong == []


def test_imports_are_at_the_top_level():
    top_level = {id(node) for tree in TREES.values() for node in tree.body}
    wrong = [place for place, n in nodes(ast.Import, ast.ImportFrom) if id(n) not in top_level]
    assert wrong == []


def test_constants_have_no_annotation():
    """``X = 7`` and not ``X: int = 7``."""
    wrong = [
        f"{file}:{node.lineno}"
        for file, tree in TREES.items()
        for node in tree.body
        if isinstance(node, ast.AnnAssign)
    ]
    assert wrong == []


# What this folder does not use.


def test_only_allowed_modules_are_imported():
    wrong = []
    for place, node in nodes(ast.Import, ast.ImportFrom):
        if is_internal(node):
            continue
        modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
        for module in modules:
            if module not in ALLOWED_IMPORTS and module.split(".")[0] not in ALLOWED_IMPORTS:
                wrong.append(f"{place} {module}")
    assert wrong == []


def test_no_getattr_or_setattr():
    wrong = [place for place, node in nodes(ast.Name) if node.id in ("getattr", "setattr")]
    assert wrong == []


def test_no_special_names():
    """``__all__``, ``__version__``, ``__slots__``, ``type(x).__name__``... Special methods, such
    as ``__init__`` and ``__getitem__``, can be defined."""
    names = [(place, node.id) for place, node in nodes(ast.Name)]
    names += [(place, node.attr) for place, node in nodes(ast.Attribute) if node.attr != "__init__"]
    assert [f"{place} {name}" for place, name in names if name.startswith("__")] == []


# Methods and attributes.


def main_class():
    """The model itself: the class of ``_model.py`` that has a ``fit`` method."""
    [name] = [
        node.name
        for node in TREES["_model.py"].body
        if isinstance(node, ast.ClassDef) and "fit" in methods(node)
    ]
    return name


def methods(class_node):
    return {node.name for node in class_node.body if isinstance(node, ast.FunctionDef)}


def class_variables(class_node):
    """``x = 0`` in the body of a class, and the fields ``x: int`` of a dataclass."""
    for node in class_node.body:
        if isinstance(node, ast.AnnAssign):
            yield node.target.id
        elif isinstance(node, ast.Assign):
            yield from (target.id for target in node.targets)


def owner(node, class_name):
    """The class whose attribute is read or set, if the code says it: ``self.x`` belongs to the
    class around it, ``self.model.x`` and ``model.x`` to the main class."""
    if isinstance(node.value, ast.Name):
        return {"self": class_name, "model": main_class()}.get(node.value.id)
    if isinstance(node.value, ast.Attribute) and node.value.attr == "model":
        return main_class()
    return None


def test_every_attribute_that_is_read_is_defined():
    classes = {node.name: node for _, node in nodes(ast.ClassDef)}
    defined = {name: methods(node) | set(class_variables(node)) for name, node in classes.items()}
    read = []
    for file, tree in TREES.items():
        for class_node in tree.body:
            for node in ast.walk(class_node):
                if not isinstance(node, ast.Attribute):
                    continue
                name = owner(node, getattr(class_node, "name", None))
                if name not in classes:
                    continue
                if isinstance(node.ctx, ast.Store):
                    defined[name].add(node.attr)
                else:
                    read.append((f"{file}:{node.lineno}", name, node.attr))

    def is_defined(name, attribute):
        parents = [base.id for base in classes[name].bases if base.id in classes]
        return attribute in defined[name] or any(is_defined(p, attribute) for p in parents)

    assert [f"{place} {a}" for place, name, a in read if not is_defined(name, a)] == []
