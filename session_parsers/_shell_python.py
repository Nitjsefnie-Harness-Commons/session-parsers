"""Paths a Python script given inline (`python -c`, a `python -` heredoc) opens for writing, ported from claudit.

Only a path written down in the script counts: a literal, a name bound to one in force, `Path('lit')`,
a literal list loop's values, or a same-script helper called with one. Anything computed names nothing.
"""
import ast
import functools
import importlib
import importlib.util
import warnings
from pathlib import Path
from typing import NamedTuple


def _sibling(name: str):
    if __package__:
        return importlib.import_module(f"{__package__}.{name}")
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    if spec is None or spec.loader is None:
        raise ImportError(f"no {name}.py beside {__file__}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_words = _sibling("_shell_words")
_NULL_SINKS, _MAX_LITERAL_CHARS = _words.NULL_SINKS, _words.MAX_LITERAL_CHARS
_WRITE_ATTRS = ("write_text", "write_bytes", "writelines", "write")
_DEFERRED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


class _PathValue(str):
    """A known Path object, which never joins a string concatenation."""


class _Target(NamedTuple):
    path: str | None
    is_path: bool


Helper = tuple[tuple[str, ...], tuple[ast.expr, ...]]


def _const_str(node: ast.expr) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _func_name(func: ast.expr) -> str:
    return func.attr if isinstance(func, ast.Attribute) else (func.id if isinstance(func, ast.Name) else "")


def _resolve_str(node: ast.expr, consts: dict[str, str]) -> str | None:
    budget = 512

    def resolve(expr: ast.expr, depth: int) -> str | None:
        nonlocal budget
        budget -= 1
        if depth > 32 or budget < 0:
            return None
        value = consts.get(expr.id) if isinstance(expr, ast.Name) else _const_str(expr)
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            left, right = resolve(expr.left, depth + 1), resolve(expr.right, depth + 1)
            if left is not None and right is not None and len(left) + len(right) <= _MAX_LITERAL_CHARS:
                value = left + right
        if isinstance(value, _PathValue):
            return None
        return value if value is not None and len(value) <= _MAX_LITERAL_CHARS else None

    return resolve(node, 0)


def _resolve_binding(node: ast.expr, consts: dict[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        return consts.get(node.id)
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        func = node.func
        name = func.id if isinstance(func, ast.Name) else ""
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            name = func.value.id + "." + func.attr
        if name in ("Path", "pathlib.Path"):
            value = _resolve_str(node.args[0], consts)
            return _PathValue(value) if value is not None else None
    return _resolve_str(node, consts)


def _stored_names(node: ast.AST) -> set[str]:
    names = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
            names.add(child.id)
        elif isinstance(child, ast.alias):
            names.add(child.asname or child.name.split(".")[0])
        elif isinstance(child, _DEFERRED):
            names.add(child.name)
    return names


def _statement_nodes(stmt: ast.AST) -> list[ast.AST]:
    """The statement's executed syntax, never entering a deferred scope."""
    nodes: list[ast.AST] = []
    pending = [stmt]
    while pending:
        node = pending.pop()
        if isinstance(node, (*_DEFERRED, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            continue
        nodes.append(node)
        pending.extend(ast.iter_child_nodes(node))
    return nodes


def _single_target(stmt: ast.stmt) -> ast.Name | None:
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
        return stmt.targets[0]
    return None


def _loop_exit(stmt: ast.stmt) -> str | None:
    if isinstance(stmt, ast.Continue):
        return "continue"
    if isinstance(stmt, ast.Break):
        return "break"
    if not isinstance(stmt, ast.For) and any(
            isinstance(node, (ast.Continue, ast.Break, ast.Return, ast.Raise)) for node in _statement_nodes(stmt)):
        return "uncertain"
    return None


def _loop_paths(loop: ast.For, consts: dict[str, str], helpers: dict[str, Helper]) -> list[str]:
    """Candidate paths of a literal list loop, bindings carried in order, abandoned past the budget."""
    paths: list[str] = []
    budget = 512

    def visit_loop(stmt: ast.For, bindings: dict[str, str], depth: int) -> None:
        if isinstance(stmt.target, ast.Name) and isinstance(stmt.iter, (ast.List, ast.Tuple)) and len(stmt.iter.elts) <= 64:
            values = [value for e in stmt.iter.elts if (value := _resolve_str(e, bindings)) is not None]
            iteration_bindings = bindings.copy()
            for value in values if len(values) == len(stmt.iter.elts) else []:
                iteration_bindings[stmt.target.id] = value
                if visit(stmt.body, iteration_bindings, depth + 1) in ("break", "uncertain"):
                    break
        for name in _stored_names(stmt):
            bindings.pop(name, None)

    def visit(statements: list[ast.stmt], bindings: dict[str, str], depth: int) -> str | None:
        nonlocal budget
        if depth > 8:
            return "uncertain"
        for stmt in statements:
            budget -= 1
            if budget < 0:
                return "uncertain"
            if control := _loop_exit(stmt):
                return control
            if isinstance(stmt, ast.For):
                visit_loop(stmt, bindings, depth)
            elif isinstance(stmt, ast.If):
                condition_stores = _stored_names(stmt.test)
                condition_bindings = {k: v for k, v in bindings.items() if k not in condition_stores}
                visit(stmt.body, condition_bindings.copy(), depth + 1)
                visit(stmt.orelse, condition_bindings.copy(), depth + 1)
                for name in _stored_names(stmt):
                    bindings.pop(name, None)
            elif isinstance(stmt, _DEFERRED):
                bindings.pop(stmt.name, None)
            else:
                paths.extend(p for p in _statement_paths(stmt, bindings, helpers) if p not in paths)
        return None

    visit([loop], consts.copy(), 0)
    return paths if budget >= 0 else []


def _opens_for_writing(node: ast.Call) -> bool:
    if not (isinstance(node.func, ast.Name) and node.func.id == "open"):
        return False
    modes = [_const_str(a) for a in node.args[1:2]] + [_const_str(kw.value) for kw in node.keywords if kw.arg == "mode"]
    return any(m and any(ch in m for ch in "wax") for m in modes)


def _is_file_write_attr(func: ast.expr) -> bool:
    """`x.write_text(...)`, `x.write(...)` and kin, minus `sys.stdout.write` and `sys.stderr.write`."""
    if not (isinstance(func, ast.Attribute) and func.attr in _WRITE_ATTRS):
        return False
    value = func.value
    std_stream = (isinstance(value, ast.Attribute) and value.attr in ("stdout", "stderr")) or (
        isinstance(value, ast.Name) and value.id in ("stdout", "stderr"))
    return not (func.attr == "write" and std_stream)


def _snapshot(expr: ast.expr, bindings: dict[str, ast.expr], depth: int = 0) -> ast.expr:
    """The literal provenance of a helper's destination, built without touching the source tree."""
    if depth > 32:
        return ast.Constant(None)
    if isinstance(expr, ast.Name):
        return bindings.get(expr.id, ast.Constant(None))
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return ast.BinOp(_snapshot(expr.left, bindings, depth + 1), ast.Add(), _snapshot(expr.right, bindings, depth + 1))
    if isinstance(expr, ast.Call) and len(expr.args) == 1 and not expr.keywords and _func_name(expr.func) == "Path":
        return ast.Call(expr.func, [_snapshot(expr.args[0], bindings, depth + 1)], [])
    return expr if isinstance(expr, ast.Constant) else ast.Constant(None)


def _helper_receiver(expr: ast.expr, bindings: dict[str, ast.expr], receivers: dict[str, ast.expr]) -> ast.expr | None:
    if isinstance(expr, ast.Name):
        return receivers.get(expr.id)
    if isinstance(expr, ast.Call) and expr.args and (_opens_for_writing(expr) or _func_name(expr.func) == "Path"):
        return _snapshot(expr.args[0], bindings)
    return None


def _helper_template(fd: ast.FunctionDef) -> Helper:
    params = tuple(arg.arg for arg in fd.args.args)
    bindings: dict[str, ast.expr] = {name: ast.Name(name, ast.Load()) for name in params}
    receivers: dict[str, ast.expr] = {}
    destinations: list[ast.expr] = []
    writes = _PythonWrites()
    for stmt in fd.body:
        if isinstance(stmt, _DEFERRED):
            bindings.pop(stmt.name, None)
            receivers.pop(stmt.name, None)
            continue
        stores = _stored_names(stmt)
        view = bindings if _single_target(stmt) else {k: v for k, v in bindings.items() if k not in stores}
        local_receivers = receivers.copy()
        for item in stmt.items if isinstance(stmt, ast.With) else []:
            receiver = _helper_receiver(item.context_expr, view, receivers)
            if isinstance(item.optional_vars, ast.Name) and receiver is not None:
                local_receivers[item.optional_vars.id] = receiver
        allowed = writes.observe(stmt, {}, {})
        for node in _statement_nodes(stmt):
            if not isinstance(node, ast.Call):
                continue
            if id(node) in allowed and isinstance(node.func, ast.Attribute):
                if (destination := _helper_receiver(node.func.value, view, local_receivers)) is not None:
                    destinations.append(destination)
            if _opens_for_writing(node) and node.args:
                destinations.append(_snapshot(node.args[0], view))
        assigned = stmt.targets if isinstance(stmt, ast.Assign) else []
        value = _snapshot(stmt.value, bindings) if isinstance(stmt, ast.Assign) else ast.Constant(None)
        receiver = _helper_receiver(stmt.value, bindings, receivers) if isinstance(stmt, ast.Assign) else None
        for name in stores:
            bindings.pop(name, None)
            receivers.pop(name, None)
        for target in assigned:
            if isinstance(target, ast.Name):
                if len(assigned) == 1:
                    bindings[target.id] = value
                if receiver is not None:
                    receivers[target.id] = receiver
    return params, tuple(destinations)


def _helper_paths(spec: Helper, node: ast.Call, consts: dict[str, str]) -> list[str | None]:
    bound = dict(zip(spec[0], node.args))
    bound.update({kw.arg: kw.value for kw in node.keywords if kw.arg})
    bindings = {name: value for name, arg in bound.items() if (value := _resolve_binding(arg, consts)) is not None}
    paths: list[str | None] = []
    for destination in spec[1]:
        path = _resolve_binding(destination, bindings)
        if path not in _NULL_SINKS and path not in paths:
            paths.append(path)
    return paths


def _call_paths(node: ast.Call, consts: dict[str, str], helpers: dict[str, Helper]) -> list[str | None]:
    func = node.func
    if isinstance(func, ast.Name) and func.id in helpers:
        return _helper_paths(helpers[func.id], node, consts)
    if _opens_for_writing(node) and node.args:
        return [_resolve_binding(node.args[0], consts)]
    if isinstance(func, ast.Attribute) and _is_file_write_attr(func):
        return [_resolve_binding(func.value, consts)]
    return []


class _PythonWrites:
    """The names bound to a file receiver, and whether the script writes to a real file at all."""

    def __init__(self) -> None:
        self.targets: dict[str, _Target] = {}
        self.recognized = False

    def target(self, expr: ast.expr, consts: dict[str, str]) -> _Target | None:
        if isinstance(expr, ast.Name):
            return self.targets.get(expr.id)
        if isinstance(expr, ast.Call):
            if _opens_for_writing(expr) and expr.args:
                return _Target(_resolve_binding(expr.args[0], consts), False)
            func = expr.func
            is_path = (isinstance(func, ast.Name) and func.id == "Path") or (
                isinstance(func, ast.Attribute) and func.attr == "Path"
                and isinstance(func.value, ast.Name) and func.value.id == "pathlib")
            if is_path and expr.args:
                return _Target(_resolve_str(expr.args[0], consts), True)
        return None

    def _call(self, node: ast.Call, consts: dict[str, str], helpers: dict[str, Helper]) -> bool:
        func = node.func
        if _opens_for_writing(node) and node.args:
            self.recognized |= _resolve_binding(node.args[0], consts) not in _NULL_SINKS
        if isinstance(func, ast.Name) and func.id in helpers:
            self.recognized |= bool(_helper_paths(helpers[func.id], node, consts))
        if not isinstance(func, ast.Attribute) or func.attr not in _WRITE_ATTRS or not node.args:
            return False
        receiver = self.target(func.value, consts)
        if receiver is None or receiver.path in _NULL_SINKS or receiver.is_path != (func.attr in ("write_text", "write_bytes")):
            return False
        self.recognized = True
        return True

    def observe(self, stmt: ast.stmt, consts: dict[str, str], helpers: dict[str, Helper]) -> set[int]:
        """The ids of the statement's write calls on a known receiver; a compound's own stores never bind later."""
        saved = self.targets.copy()
        allowed: set[int] = set()
        if isinstance(stmt, (ast.For, ast.If)):
            for branch in (stmt.body, stmt.orelse):
                for child in branch:
                    allowed.update(self.observe(child, consts, helpers))
                self.targets = saved.copy()
        for item in stmt.items if isinstance(stmt, ast.With) else []:
            if isinstance(item.optional_vars, ast.Name) and (target := self.target(item.context_expr, consts)):
                self.targets[item.optional_vars.id] = target
        for node in _statement_nodes(stmt):
            if isinstance(node, ast.Call) and self._call(node, consts, helpers):
                allowed.add(id(node))
        self.targets = saved
        target = self.target(stmt.value, consts) if isinstance(stmt, ast.Assign) else None
        for name in _stored_names(stmt):
            self.targets.pop(name, None)
        for name in stmt.targets if isinstance(stmt, ast.Assign) and target is not None else []:
            if isinstance(name, ast.Name) and target is not None:
                self.targets[name.id] = target
        return allowed


def _statement_paths(stmt: ast.stmt, consts: dict[str, str], helpers: dict[str, Helper],
                     allowed_writes: set[int] | None = None) -> list[str]:
    """One statement's paths under the bindings in force, then its own effect on those bindings."""
    if isinstance(stmt, ast.For):
        paths = _loop_paths(stmt, consts, helpers)
        for name in _stored_names(stmt):
            consts.pop(name, None)
        return paths
    target = _single_target(stmt)
    shadow = set() if target else _stored_names(stmt)
    view = {k: v for k, v in consts.items() if k not in shadow}
    paths: list[str] = []
    for node in _statement_nodes(stmt):
        if isinstance(node, ast.Call):
            if allowed_writes is not None and _is_file_write_attr(node.func) and id(node) not in allowed_writes:
                continue
            paths.extend(p for p in _call_paths(node, view, helpers) if p and p not in paths)
    if target is not None and isinstance(stmt, ast.Assign):
        literal = _resolve_binding(stmt.value, consts)
        if literal is not None:
            consts[target.id] = literal
        else:
            consts.pop(target.id, None)
    for name in shadow:
        consts.pop(name, None)
    return paths


@functools.lru_cache(maxsize=512)
def script_write_paths(src: str) -> tuple[str, ...]:
    try:
        with warnings.catch_warnings():  # a stray `\$` in transcript text warns on every parse
            warnings.simplefilter("ignore")
            tree = ast.parse(src)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return ()
    if not any(_is_file_write_attr(n.func) or _opens_for_writing(n) for n in ast.walk(tree) if isinstance(n, ast.Call)):
        return ()
    helpers = {fd.name: spec for fd in tree.body if isinstance(fd, ast.FunctionDef) and (spec := _helper_template(fd))[1]}
    consts: dict[str, str] = {}
    paths: list[str] = []
    writes = _PythonWrites()
    for stmt in tree.body:
        if not isinstance(stmt, _DEFERRED):
            allowed = writes.observe(stmt, consts, helpers)
            paths.extend(p for p in _statement_paths(stmt, consts, helpers, allowed) if p not in paths)
    return tuple(paths) if writes.recognized else ()
