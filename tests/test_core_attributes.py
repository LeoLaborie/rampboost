"""Every method and attribute that the core reads is defined somewhere.

This test reads the source code without running it. Python only reports a missing attribute when
the line runs, and some lines of the core run on very few datasets.
"""

import ast
from pathlib import Path

import rampboost._core

FILES = sorted(Path(rampboost._core.__file__).parent.glob("*.py"))
TREES = {path.name: ast.parse(path.read_text(encoding="utf-8")) for path in FILES}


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
    classes = {
        node.name: node
        for tree in TREES.values()
        for node in tree.body
        if isinstance(node, ast.ClassDef)
    }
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
