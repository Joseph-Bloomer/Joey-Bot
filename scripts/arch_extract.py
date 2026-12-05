"""Extract deterministic architecture facts from the Joey-Bot source with `ast`.

No LLM is involved: every edge comes from parsing the code. Outputs go to
docs/architecture/generated/:

  imports.txt / imports.svg  module import graph (app/, main.py, config.py, utils/)
  calls.txt                  function-level call graph, callers in app/services/ and main.py
  calls.svg                  the same graph rolled up to class/module level
  externals.txt              calls into external systems from every project module
  routes.txt                 Flask routes in main.py and what each handler calls
  pyan-calls.txt             pyan3's edge list (only if --pyan-dot is given)
  pydeps-imports.txt         pydeps' edge list (only if --pydeps-json is given)

Why not only pyan3? It can't resolve calls on injected objects
(`self.gatekeeper.classify`, `self.memory_service.store.count`), which is how the
orchestrator reaches every other service. This script infers attribute types from
`__init__` assignments, parameter annotations and the constructor calls in
main.py, and marks anything it can't resolve as UNRESOLVED instead of guessing.

Usage:
    python scripts/arch_extract.py [--pyan-dot FILE] [--pydeps-json FILE]
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "architecture" / "generated"

# External libraries and the system each one reaches.
EXTERNAL_SYSTEMS = {
    "litellm": "LiteLLM (Ollama / Gemini)",
    "requests": "HTTP (requests)",
    "qdrant_client": "Qdrant (local)",
    "flask_sqlalchemy": "SQLite (SQLAlchemy)",
    "sqlalchemy": "SQLite (SQLAlchemy)",
    "apscheduler": "APScheduler",
    "rank_bm25": "rank_bm25 (in-process)",
    "flask": None,  # the web framework itself: tracked so it isn't UNRESOLVED, not reported
}
SQLA_MODEL_ATTRS = {"query"}  # Model.query.* is a SQLAlchemy query


def module_name(path: Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def project_files() -> list[Path]:
    files = [ROOT / "main.py", ROOT / "config.py"]
    for sub in ("app", "utils"):
        files += sorted((ROOT / sub).rglob("*.py"))
    return [f for f in files if "__pycache__" not in f.parts]


# ---------------------------------------------------------------------------
# Index: modules, classes, functions, imports
# ---------------------------------------------------------------------------

@dataclass
class FuncInfo:
    qualname: str          # e.g. app.services.orchestrator.ChatOrchestrator._stage_classify
    node: ast.FunctionDef
    module: str
    cls: str | None        # fully-qualified class name, or None
    is_property: bool = False


@dataclass
class ClassInfo:
    qualname: str
    module: str
    node: ast.ClassDef
    bases: list[str] = field(default_factory=list)
    methods: dict[str, FuncInfo] = field(default_factory=dict)
    # attribute -> list of raw expressions assigned in __init__ (or class body)
    init_attrs: dict[str, list[ast.expr]] = field(default_factory=dict)
    params: dict[str, ast.expr | None] = field(default_factory=dict)  # __init__ param -> annotation
    param_order: list[str] = field(default_factory=list)


class Index:
    def __init__(self):
        self.trees: dict[str, ast.Module] = {}
        self.paths: dict[str, Path] = {}
        self.classes: dict[str, ClassInfo] = {}
        self.funcs: dict[str, FuncInfo] = {}
        # module -> local name -> fully-qualified target ("ext:litellm.completion" for externals)
        self.names: dict[str, dict[str, str]] = defaultdict(dict)
        self.import_edges: list[tuple[str, str, int]] = []
        # module-level variable -> list of assigned expressions (module, expr)
        self.module_vars: dict[str, list[ast.expr]] = defaultdict(list)

    def rel(self, module: str) -> str:
        return self.paths[module].relative_to(ROOT).as_posix()

    def build(self):
        for path in project_files():
            mod = module_name(path)
            self.paths[mod] = path
            self.trees[mod] = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        project_mods = set(self.trees)
        for mod, tree in self.trees.items():
            self._index_imports(mod, tree, project_mods)
            self._index_defs(mod, tree)
        for mod, tree in self.trees.items():
            for stmt in tree.body:
                self._index_module_assign(mod, stmt)

    def _index_imports(self, mod, tree, project_mods):
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    top = a.name.split(".")[0]
                    if a.name in project_mods or top in ("app", "utils", "config", "main"):
                        self.import_edges.append((mod, a.name, node.lineno))
                        self.names[mod][a.asname or a.name] = a.name
                    elif top in EXTERNAL_SYSTEMS:
                        self.names[mod][a.asname or top] = f"ext:{a.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if node.module in project_mods:
                    self.import_edges.append((mod, node.module, node.lineno))
                    for a in node.names:
                        self.names[mod][a.asname or a.name] = f"{node.module}.{a.name}"
                elif top in EXTERNAL_SYSTEMS:
                    for a in node.names:
                        self.names[mod][a.asname or a.name] = f"ext:{node.module}.{a.name}"

    def _index_defs(self, mod, tree):
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._add_func(mod, None, node, f"{mod}.{node.name}")
            elif isinstance(node, ast.ClassDef):
                cq = f"{mod}.{node.name}"
                ci = ClassInfo(cq, mod, node, bases=[ast.unparse(b) for b in node.bases])
                self.classes[cq] = ci
                self.names[mod][node.name] = cq
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        fi = self._add_func(mod, cq, item, f"{cq}.{item.name}")
                        ci.methods[item.name] = fi
                        if item.name == "__init__":
                            self._index_init(ci, item)
                        else:
                            self._index_self_assigns(ci, item)
                    elif (isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
                          and item.value is not None):
                            ci.init_attrs.setdefault(item.target.id, []).append(item.value)

    def _add_func(self, mod, cls, node, qual):
        is_prop = any(ast.unparse(d) == "property" for d in node.decorator_list)
        fi = FuncInfo(qual, node, mod, cls, is_prop)
        self.funcs[qual] = fi
        if cls is None:
            self.names[mod][node.name] = qual
        # nested functions (e.g. main.chat.generate_and_record)
        for sub in ast.walk(node):
            if sub is not node and isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.funcs[f"{qual}.{sub.name}"] = FuncInfo(f"{qual}.{sub.name}", sub, mod, cls)
        return fi

    def _index_init(self, ci: ClassInfo, init: ast.FunctionDef):
        args = init.args.args[1:]
        for a in args:
            ci.params[a.arg] = a.annotation
            ci.param_order.append(a.arg)
        for node in ast.walk(init):
            targets = []
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = [node.target], node.value
            for t in targets:
                if (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                        and t.value.id == "self"):
                    ci.init_attrs.setdefault(t.attr, []).append(value)
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Attribute):
                # self._client: QdrantClient | None = None  -> keep the annotation as a type hint
                ci.init_attrs.setdefault(node.target.attr, []).append(node.annotation)

    def _index_self_assigns(self, ci: ClassInfo, fn: ast.FunctionDef):
        """self.x = SomeClass(...) outside __init__ (e.g. a lazily built BM25 index)."""
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                for t in node.targets:
                    if (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                            and t.value.id == "self"):
                        ci.init_attrs.setdefault(t.attr, []).append(node.value)

    def _index_module_assign(self, mod, stmt):
        if isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                if isinstance(t, ast.Name):
                    self.module_vars[f"{mod}.{t.id}"].append(stmt.value)
                    self.names[mod].setdefault(t.id, f"{mod}.{t.id}")
        # registry["x"] = Something(...) and plain names assigned inside module-level loops / ifs
        for node in ast.walk(stmt):
            if isinstance(stmt, (ast.If, ast.For)) and isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        self.module_vars[f"{mod}.{t.id}"].append(node.value)
                        self.names[mod].setdefault(t.id, f"{mod}.{t.id}")
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                        self.module_vars[f"{mod}.{t.value.id}[]"].append(node.value)


# ---------------------------------------------------------------------------
# Type inference (best effort, conservative)
# ---------------------------------------------------------------------------

class Types:
    """Resolve expressions to sets of fully-qualified types ('ext:...' for externals)."""

    def __init__(self, idx: Index):
        self.idx = idx
        self._bindings = self._constructor_bindings()

    def _constructor_bindings(self) -> dict[tuple[str, str], list[tuple[str, ast.expr]]]:
        """(class, param) -> [(module, arg expr)] from every constructor call in the project."""
        out = defaultdict(list)
        for mod, tree in self.idx.trees.items():
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                target = self._name_target(mod, node.func)
                if target not in self.idx.classes:
                    continue
                ci = self.idx.classes[target]
                for i, arg in enumerate(node.args):
                    if i < len(ci.param_order):
                        out[(target, ci.param_order[i])].append((mod, arg))
                for kw in node.keywords:
                    if kw.arg:
                        out[(target, kw.arg)].append((mod, kw.value))
        return out

    def _name_target(self, mod, expr):
        if isinstance(expr, ast.Name):
            return self.idx.names[mod].get(expr.id)
        if isinstance(expr, ast.Attribute):
            base = self._name_target(mod, expr.value)
            if base and not base.startswith("ext:"):
                return f"{base}.{expr.attr}"
            if base and base.startswith("ext:"):
                return f"{base}.{expr.attr}"
        return None

    def annotation_types(self, mod, ann, depth=0) -> set[str]:
        if ann is None:
            return set()
        if isinstance(ann, ast.BinOp):  # X | None
            return self.annotation_types(mod, ann.left, depth) | self.annotation_types(mod, ann.right, depth)
        if isinstance(ann, ast.Subscript):  # dict[str, Any] etc.
            return set()
        t = self._name_target(mod, ann)
        if t and (t in self.idx.classes or t.startswith("ext:")):
            return {t}
        return set()

    def attr_types(self, cls: str, attr: str, depth=0) -> set[str]:
        if depth > 6 or cls not in self.idx.classes:
            return set()
        ci = self.idx.classes[cls]
        if attr in ci.methods and ci.methods[attr].is_property:
            return self.return_types(ci.methods[attr], depth + 1)
        out: set[str] = set()
        for expr in ci.init_attrs.get(attr, []):
            out |= self._expr_in_init(ci, expr, depth + 1)
        if not out:
            for base in ci.bases:  # inherited attribute
                bt = self._name_target(ci.module, ast.parse(base, mode="eval").body)
                if bt in self.idx.classes:
                    out |= self.attr_types(bt, attr, depth + 1)
        return out

    def _expr_in_init(self, ci: ClassInfo, expr, depth) -> set[str]:
        if isinstance(expr, ast.BoolOp):  # local_llm or chat_service.llm
            out = set()
            for v in expr.values:
                out |= self._expr_in_init(ci, v, depth)
            return out
        if isinstance(expr, ast.Name) and expr.id in ci.params:
            out = set()
            for mod, arg in self._bindings.get((ci.qualname, expr.id), []):
                out |= self.expr_types(mod, arg, {}, None, depth)
            return out or self.annotation_types(ci.module, ci.params[expr.id], depth)
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id in ci.params:
            # chat_service.llm  -> attribute of a bound parameter
            out = set()
            for t in self._expr_in_init(ci, expr.value, depth):
                out |= self.attr_types(t, expr.attr, depth + 1)
            return out
        return self.expr_types(ci.module, expr, {}, ci.qualname, depth)

    def return_types(self, fi: FuncInfo, depth=0) -> set[str]:
        if depth > 6:
            return set()
        out = set()
        for node in ast.walk(fi.node):
            if isinstance(node, ast.Return) and node.value is not None:
                out |= self.expr_types(fi.module, node.value, {}, fi.cls, depth + 1)
        if not out:
            out = self.annotation_types(fi.module, fi.node.returns, depth)
        return out

    def expr_types(self, mod, expr, local: dict[str, set[str]], cls: str | None, depth=0) -> set[str]:
        if depth > 8 or expr is None:
            return set()
        if isinstance(expr, ast.Name):
            if expr.id in local:
                return local[expr.id]
            if expr.id == "self" and cls:
                return {cls}
            t = self.idx.names[mod].get(expr.id)
            if t in self.idx.module_vars:
                out = set()
                for v in self.idx.module_vars[t]:
                    out |= self.expr_types(mod, v, {}, None, depth + 1)
                return out | ({f"{t}"} if not out else set())
            return {t} if t and (t in self.idx.classes or t.startswith("ext:")) else set()
        if isinstance(expr, ast.Call):
            target = self._name_target(mod, expr.func)
            if target in self.idx.classes or (target and target.startswith("ext:") and target.split(".")[-1][:1].isupper()):
                return {target}
            # method call -> its return types
            for fi in self.resolve_callee(mod, expr.func, local, cls, depth + 1):
                if fi in self.idx.funcs:
                    return self.return_types(self.idx.funcs[fi], depth + 1)
            return set()
        if isinstance(expr, ast.Attribute):
            out = set()
            for bt in self.expr_types(mod, expr.value, local, cls, depth + 1):
                out |= self.attr_types(bt, expr.attr, depth + 1)
            return out
        if isinstance(expr, ast.Subscript):
            # registry[name] -> element types of a module-level dict var
            base = expr.value
            if isinstance(base, ast.Attribute):
                elems = set()
                for bt in self.expr_types(mod, base.value, local, cls, depth + 1):
                    elems |= self._dict_elem_types(bt, base.attr, depth + 1)
                return elems
            if isinstance(base, ast.Name):
                key = self.idx.names[mod].get(base.id)
                return self._module_dict_elems(mod, key, depth)
        if isinstance(expr, ast.BoolOp):
            out = set()
            for v in expr.values:
                out |= self.expr_types(mod, v, local, cls, depth + 1)
            return out
        return set()

    def _module_dict_elems(self, mod, key, depth):
        out = set()
        if not key:
            return out
        for v in self.idx.module_vars.get(key, []):
            if isinstance(v, ast.Dict):
                for val in v.values:
                    out |= self.expr_types(mod, val, {}, None, depth + 1)
        for v in self.idx.module_vars.get(f"{key}[]", []):
            out |= self.expr_types(mod, v, {}, None, depth + 1)
        return out

    def _dict_elem_types(self, cls, attr, depth):
        """Element types of a dict attribute bound from a module-level dict (model_registry)."""
        if cls not in self.idx.classes:
            return set()
        ci = self.idx.classes[cls]
        out = set()
        for expr in ci.init_attrs.get(attr, []):
            exprs = expr.values if isinstance(expr, ast.BoolOp) else [expr]
            for e in exprs:
                if isinstance(e, ast.Name) and e.id in ci.params:
                    for mod, arg in self._bindings.get((cls, e.id), []):
                        if isinstance(arg, ast.Name):
                            out |= self._module_dict_elems(mod, self.idx.names[mod].get(arg.id), depth)
        return out

    def resolve_callee(self, mod, func, local, cls, depth=0) -> list[str]:
        """Return fully-qualified callee names (project funcs, classes, or 'ext:...')."""
        if isinstance(func, ast.Name):
            if func.id in local:
                return []
            t = self.idx.names[mod].get(func.id)
            if t in self.idx.funcs or t in self.idx.classes:
                return [t]
            if t and t.startswith("ext:"):
                return [t]
            return []
        if isinstance(func, ast.Attribute):
            base_types = self.expr_types(mod, func.value, local, cls, depth + 1)
            out = []
            for bt in sorted(base_types):
                if bt.startswith("ext:"):
                    out.append(f"{bt}.{func.attr}")
                    continue
                m = self._lookup_method(bt, func.attr)
                if m:
                    out.append(m)
            if out:
                return out
            # module attribute: utils.logger.get_logger, config.X
            t = self._name_target(mod, func)
            if t in self.idx.funcs or t in self.idx.classes:
                return [t]
            if t and t.startswith("ext:"):
                return [t]
            # SQLAlchemy: Model.query.x(...) / db.session.x(...)
            chain = ast.unparse(func)
            root = chain.split(".")[0]
            rt = self.idx.names[mod].get(root, "")
            if rt in self.idx.classes and any(f".{a}." in f".{chain}." for a in SQLA_MODEL_ATTRS):
                return [f"ext:sqlalchemy:{root}.{'.'.join(chain.split('.')[1:])}"]
            if rt.endswith(".db") and ".session." in f".{chain}.":
                return [f"ext:sqlalchemy:{chain}"]
        return []

    def _lookup_method(self, cls, name, depth=0):
        if depth > 5 or cls not in self.idx.classes:
            return None
        ci = self.idx.classes[cls]
        if name in ci.methods:
            return ci.methods[name].qualname
        for base in ci.bases:
            bt = self._name_target(ci.module, ast.parse(base, mode="eval").body)
            if bt in self.idx.classes:
                m = self._lookup_method(bt, name, depth + 1)
                if m:
                    return m
        return None


# ---------------------------------------------------------------------------
# Call extraction
# ---------------------------------------------------------------------------

def local_types(types: Types, fi: FuncInfo) -> dict[str, set[str]]:
    """Types of local variables assigned in a function body (single pass, in order)."""
    local: dict[str, set[str]] = {}
    for node in ast.walk(fi.node):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            t = types.expr_types(fi.module, node.value, local, fi.cls)
            if t:
                local[node.targets[0].id] = t
        elif isinstance(node, ast.With):
            for item in node.items:
                if isinstance(item.optional_vars, ast.Name):
                    t = types.expr_types(fi.module, item.context_expr, local, fi.cls)
                    if t:
                        local[item.optional_vars.id] = t
    return local


IGNORED_CALL_ROOTS = {"logger", "print", "len", "str", "int", "float", "dict", "list", "set",
                      "round", "sum", "max", "min", "sorted", "enumerate", "range", "isinstance",
                      "bool", "next", "any", "all", "abs", "zip", "tuple", "hasattr", "getattr",
                      "super", "type", "open", "json", "time", "re", "os", "datetime", "np",
                      "hashlib", "uuid", "math", "yaml", "logging"}


def extract_calls(idx: Index, types: Types, fi: FuncInfo):
    """Yield (callee, line, raw_text) for each call in a function (not nested defs)."""
    local = local_types(types, fi)
    nested = {id(n) for n in ast.walk(fi.node)
              if n is not fi.node and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    skip_nodes = set()
    for n in ast.walk(fi.node):
        if id(n) in nested:
            skip_nodes |= {id(c) for c in ast.walk(n)}
    for d in fi.node.decorator_list:  # @app.route(...) is registration, not a call made at runtime
        skip_nodes |= {id(c) for c in ast.walk(d)}
    call_funcs = {id(n.func) for n in ast.walk(fi.node) if isinstance(n, ast.Call)}
    for node in ast.walk(fi.node):
        # bound-method references used for dispatch, e.g. {'decay': lifecycle.decay_all_strengths}
        if (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load)
                and id(node) not in call_funcs and id(node) not in skip_nodes):
            for c in types.resolve_callee(fi.module, node, local, fi.cls):
                if c in idx.funcs and not idx.funcs[c].is_property:
                    yield c, node.lineno, f"ref: {ast.unparse(node)}"
        if id(node) in skip_nodes or not isinstance(node, ast.Call):
            continue
        raw = ast.unparse(node.func)
        root = raw.split(".")[0].split("(")[0]
        if root in IGNORED_CALL_ROOTS or raw in ("ctx.get",):
            continue
        resolved = types.resolve_callee(fi.module, node.func, local, fi.cls)
        callees = [c for c in resolved if not c.startswith("ext:flask")]
        if (resolved and not callees) or _is_column_expression(idx, fi.module, node.func):
            continue
        if callees:
            for c in callees:
                yield c, node.lineno, raw
        elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, (ast.Name, ast.Attribute, ast.Subscript, ast.Call)):
            # attribute calls on objects we couldn't type: keep project-looking ones visible
            if ((raw.startswith("self.") or root in idx.names[fi.module])
                    and not _is_builtin_method(node.func.attr)):
                    yield "UNRESOLVED", node.lineno, raw
        elif isinstance(node.func, ast.Name):
            # calls to injected callables / lambdas we can't see
            pass


def _is_column_expression(idx: Index, mod: str, func) -> bool:
    """Model.column.desc() / func.sum(...).label(): SQL building, not a call into a system."""
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Call):
        return True
    chain = ast.unparse(func).split(".")
    target = idx.names[mod].get(chain[0], "")
    cls = idx.classes.get(target)
    return bool(cls and "db.Model" in cls.bases and "query" not in chain and len(chain) > 2)


def _is_builtin_method(name):
    return name in {"get", "items", "keys", "values", "append", "extend", "insert", "pop", "join",
                    "split", "strip", "lower", "upper", "replace", "format", "startswith",
                    "endswith", "isoformat", "update", "copy", "add", "setdefault", "decode",
                    "encode", "reverse", "sort", "count", "index", "find", "group", "search",
                    "match", "sub", "findall", "total_seconds", "first", "all"}


def short(name: str) -> str:
    return name.replace("app.services.", "").replace("app.models.", "models.").replace(
        "app.data.", "data.").replace("ext:", "EXT ")


def classify_external(callee: str) -> str | None:
    if not callee.startswith("ext:"):
        return None
    if callee.startswith("ext:sqlalchemy:"):
        return EXTERNAL_SYSTEMS["sqlalchemy"]
    top = callee[4:].split(".")[0]
    return EXTERNAL_SYSTEMS.get(top, top)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

def extract_routes(idx: Index):
    tree = idx.trees["main"]
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for d in node.decorator_list:
            if (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute)
                    and d.func.attr == "route"):
                path = d.args[0].value if d.args and isinstance(d.args[0], ast.Constant) else "?"
                methods = ["GET"]
                for kw in d.keywords:
                    if kw.arg == "methods":
                        methods = [e.value for e in kw.value.elts]
                yield path, methods, node


# ---------------------------------------------------------------------------
# Minimal SVG renderer (layered left-to-right layout; no Graphviz needed)
# ---------------------------------------------------------------------------

def render_svg(nodes: list[str], edges: list[tuple[str, str, str]], title: str,
               groups: dict[str, str] | None = None) -> str:
    groups = groups or {}
    succ = defaultdict(set)
    for a, b, _ in edges:
        if a != b:
            succ[a].add(b)
    # layer = longest path from a source, cycles broken by DFS order
    layer: dict[str, int] = {}
    visiting: set[str] = set()

    def depth(n):
        if n in layer:
            return layer[n]
        if n in visiting:
            return 0
        visiting.add(n)
        preds = [a for a in nodes if n in succ[a]]
        d = 0
        for p in preds:
            if p not in visiting:
                d = max(d, depth(p) + 1)
        visiting.discard(n)
        layer[n] = d
        return d

    for n in nodes:
        depth(n)
    cols = defaultdict(list)
    for n in nodes:
        cols[layer[n]].append(n)
    # barycentre ordering, two sweeps
    order = {n: i for c in cols.values() for i, n in enumerate(sorted(c))}
    for _ in range(4):
        for c in sorted(cols):
            def bary(n, c=c):
                ps = [order[a] for a, b, _ in edges if b == n and a in order and layer[a] < c]
                return sum(ps) / len(ps) if ps else order[n]
            cols[c].sort(key=bary)
            for i, n in enumerate(cols[c]):
                order[n] = i
    box_w, box_h, gap_x, gap_y = 250, 30, 110, 16
    pos = {}
    max_rows = max(len(c) for c in cols.values())
    for c, ns in cols.items():
        offset = (max_rows - len(ns)) * (box_h + gap_y) / 2
        for i, n in enumerate(ns):
            pos[n] = (20 + c * (box_w + gap_x), 50 + offset + i * (box_h + gap_y))
    width = 40 + (max(cols) + 1) * (box_w + gap_x)
    height = 80 + max_rows * (box_h + gap_y)
    palette = {"ext": "#fde2e2", "services": "#e2ecfd", "models": "#e6f6e6", "data": "#fff3d6",
               "main": "#efe2fd", "other": "#f0f0f0"}
    out = [(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
            'font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="12">'),
           ('<defs><marker id="arr" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" '
            'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
            'fill="#555"/></marker></defs>'),
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="20" y="28" font-size="16" font-weight="bold">{_esc(title)}</text>']
    for a, b, label in edges:
        if a == b or a not in pos or b not in pos:
            continue
        x1, y1 = pos[a][0] + box_w, pos[a][1] + box_h / 2
        x2, y2 = pos[b][0], pos[b][1] + box_h / 2
        if layer[b] <= layer[a]:  # back edge: route around the right
            x1, x2 = pos[a][0] + box_w / 2, pos[b][0] + box_w / 2
            y1, y2 = pos[a][1] + box_h, pos[b][1] + box_h
            mid = max(y1, y2) + 30
            path = f"M{x1:.0f},{y1:.0f} C{x1:.0f},{mid:.0f} {x2:.0f},{mid:.0f} {x2:.0f},{y2:.0f}"
        else:
            cx = (x1 + x2) / 2
            path = f"M{x1:.0f},{y1:.0f} C{cx:.0f},{y1:.0f} {cx:.0f},{y2:.0f} {x2:.0f},{y2:.0f}"
        out.append(f'<path d="{path}" fill="none" stroke="#888" stroke-width="1" '
                   f'marker-end="url(#arr)"><title>{_esc(a)} -> {_esc(b)} {_esc(label)}</title></path>')
    for n, (x, y) in pos.items():
        fill = palette.get(groups.get(n, "other"), palette["other"])
        out.append(f'<rect x="{x:.0f}" y="{y:.0f}" width="{box_w}" height="{box_h}" rx="5" '
                   f'fill="{fill}" stroke="#666"/>')
        out.append(f'<text x="{x + 8:.0f}" y="{y + 19:.0f}">{_esc(n[:38])}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def group_of(name: str) -> str:
    if name.startswith(("EXT", "ext:")):
        return "ext"
    for g in ("services", "models", "data"):
        if f"app.{g}" in name or name.startswith(f"{g}."):
            return g
    if name.startswith("main"):
        return "main"
    return "other"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def owner(qualname: str, idx: Index) -> str:
    """Roll a function up to its class (or module for module-level functions)."""
    fi = idx.funcs.get(qualname)
    if fi:
        return fi.cls or fi.module
    if qualname in idx.classes:
        return qualname
    return qualname.rsplit(".", 1)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pyan-dot", help="pyan3 --dot output to convert to an edge list")
    ap.add_argument("--pydeps-json", help="pydeps --show-deps JSON to convert to an edge list")
    args = ap.parse_args()

    idx = Index()
    idx.build()
    types = Types(idx)
    OUT.mkdir(parents=True, exist_ok=True)
    header = "# Generated by scripts/arch_extract.py from the source with ast. Do not edit.\n"

    # -- imports ------------------------------------------------------------
    imp = sorted({(a, b, ln) for a, b, ln in idx.import_edges})
    lines = [header, "# importer -> imported  (importer file:line)\n"]
    for a, b, ln in imp:
        lines.append(f"{a} -> {b}  ({idx.rel(a)}:{ln})\n")
    (OUT / "imports.txt").write_text("".join(lines), encoding="utf-8")
    mod_edges = sorted({(a, b) for a, b, _ in imp if a != b})
    mod_nodes = sorted({n for e in mod_edges for n in e})
    (OUT / "imports.svg").write_text(render_svg(
        mod_nodes, [(a, b, "") for a, b in mod_edges],
        "Joey-Bot module imports (app/, main.py, config.py, utils/)",
        {n: group_of(n) for n in mod_nodes}), encoding="utf-8")

    # -- calls (callers in app/services and main) ---------------------------
    caller_funcs = [fi for q, fi in sorted(idx.funcs.items())
                    if fi.module == "main" or fi.module.startswith("app.services")]
    call_rows = []
    for fi in caller_funcs:
        for callee, ln, raw in extract_calls(idx, types, fi):
            call_rows.append((fi.qualname, callee, f"{idx.rel(fi.module)}:{ln}", raw))
    # module-level code in main.py (service wiring, scheduler)
    main_tree = idx.trees["main"]
    for stmt in main_tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
            continue
        dummy = FuncInfo("main.<module>", stmt, "main", None)  # type: ignore[arg-type]
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                for callee in types.resolve_callee("main", node.func, {}, None):
                    call_rows.append(("main.<module>", callee, f"main.py:{node.lineno}",
                                      ast.unparse(node.func)))
                # lambdas passed to scheduler.add_job
                for a in node.args:
                    if isinstance(a, ast.Lambda):
                        for sub in ast.walk(a.body):
                            if isinstance(sub, ast.Attribute) and not isinstance(sub.ctx, ast.Store):
                                for c in types.resolve_callee("main", sub, {}, None):
                                    call_rows.append(("main.<module>(scheduler job)", c,
                                                      f"main.py:{sub.lineno}", ast.unparse(sub)))
        del dummy
    call_rows = sorted(set(call_rows), key=lambda r: (r[0], int(r[2].split(":")[1]), r[1]))
    lines = [header,
             "# caller -> callee  (call site)  [source expression]\n",
             "# EXT = external library call; UNRESOLVED = attribute call whose type the script\n",
             "# could not infer (check by hand, never assume).\n"]
    for caller, callee, site, raw in call_rows:
        lines.append(f"{caller} -> {callee}  ({site})  [{raw}]\n")
    (OUT / "calls.txt").write_text("".join(lines), encoding="utf-8")

    agg = defaultdict(int)
    for caller, callee, _, _ in call_rows:
        if callee == "UNRESOLVED":
            continue
        a = short(owner(caller, idx) if caller in idx.funcs else caller.split("<")[0].rstrip("."))
        if callee.startswith("ext:"):
            b = "EXT " + (classify_external(callee) or callee)
        else:
            b = short(owner(callee, idx))
        if b.startswith("utils.") or b in ("config",):
            continue
        if a != b:
            agg[(a, b)] += 1
    nodes = sorted({n for e in agg for n in e})
    (OUT / "calls.svg").write_text(render_svg(
        nodes, [(a, b, f"{n} call sites") for (a, b), n in sorted(agg.items())],
        "Joey-Bot call graph, rolled up to class/module (callers: app/services, main.py)",
        {n: group_of(n) for n in nodes}), encoding="utf-8")

    # -- externals across all modules -----------------------------------------
    ext_rows = []
    for q, fi in sorted(idx.funcs.items()):
        for callee, ln, raw in extract_calls(idx, types, fi):
            sysname = classify_external(callee)
            if sysname:
                ext_rows.append((sysname, q, f"{idx.rel(fi.module)}:{ln}", raw))
    for stmt in main_tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
            continue
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                for callee in types.resolve_callee("main", node.func, {}, None):
                    sysname = classify_external(callee)
                    if sysname:
                        ext_rows.append((sysname, "main.<module>", f"main.py:{node.lineno}",
                                         ast.unparse(node.func)))
    ext_rows = sorted(set(ext_rows))
    lines = [header, "# external system <- caller  (call site)  [source expression]\n"]
    for sysname, caller, site, raw in ext_rows:
        lines.append(f"{sysname} <- {caller}  ({site})  [{raw}]\n")
    (OUT / "externals.txt").write_text("".join(lines), encoding="utf-8")

    # -- routes ----------------------------------------------------------------
    lines = [header, "# METHOD path -> handler (main.py:line), then the calls it makes\n"]
    calls_by_caller = defaultdict(list)
    for caller, callee, site, raw in call_rows:
        calls_by_caller[caller].append((callee, site, raw))
    for path, methods, fn in extract_routes(idx):
        lines.append(f"\n{','.join(methods)} {path} -> main.{fn.name} (main.py:{fn.lineno})\n")
        for caller in sorted(c for c in calls_by_caller
                             if c == f"main.{fn.name}" or c.startswith(f"main.{fn.name}.")):
            for callee, site, raw in calls_by_caller[caller]:
                if callee.startswith("utils.") or "render_template" in raw or raw in ("jsonify", "Response", "request.json.get"):
                    continue
                lines.append(f"    {short(callee)}  ({site})  [{raw}]\n")
    (OUT / "routes.txt").write_text("".join(lines), encoding="utf-8")

    # -- optional third-party tool outputs --------------------------------------
    if args.pyan_dot:
        text = Path(args.pyan_dot).read_text(encoding="utf-8")
        edges = sorted(set(re.findall(r'"([^"]+)"\s*->\s*"([^"]+)"', text)))
        lines = ["# pyan3 2.x --uses --no-defines edge list (caller -> callee). Do not edit.\n"]
        lines += [f"{a.replace('__', '.')} -> {b.replace('__', '.')}\n" for a, b in edges]
        (OUT / "pyan-calls.txt").write_text("".join(lines), encoding="utf-8")
    if args.pydeps_json:
        data = json.loads(Path(args.pydeps_json).read_text(encoding="utf-8"))
        edges = sorted({(k, i) for k, v in data.items() for i in v.get("imports", [])
                        if k != i})
        lines = ["# pydeps --show-deps edge list (importer -> imported). Do not edit.\n"]
        lines += [f"{a} -> {b}\n" for a, b in edges]
        (OUT / "pydeps-imports.txt").write_text("".join(lines), encoding="utf-8")

    unresolved = sum(1 for r in call_rows if r[1] == "UNRESOLVED")
    print(f"imports: {len(imp)} edges | calls: {len(call_rows)} edges "
          f"({unresolved} unresolved) | externals: {len(ext_rows)} | output: {OUT}")


if __name__ == "__main__":
    main()
