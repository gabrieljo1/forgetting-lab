"""Reads a proposal's source and refuses code that has no business in a training method.

This is a filter, not a sandbox. runner.py adds a second layer while the code runs.
"""
import ast

from lab.protocol import SOURCE_BYTES

IMPORTS = {"torch", "torch.nn", "torch.nn.functional", "torch.optim", "numpy", "math", "copy"}
NAMES = {"open", "eval", "exec", "compile", "globals", "locals", "vars", "getattr", "setattr", "delattr",
         "input", "breakpoint"}
ATTRIBUTES = {
    "os", "sys", "io", "subprocess", "builtins", "importlib", "inspect", "pickle", "ctypes", "shutil",
    "socket", "gc", "threading", "multiprocessing", "hub", "load", "save", "from_file", "fromfile",
    "tofile", "memmap", "open_memmap", "loadtxt", "genfromtxt", "savetxt", "savez", "savez_compressed",
    "DataSource", "ops", "classes", "package", "jit", "utils", "library", "serialization",
    "distributed", "testing", "ctypeslib",
    "f2py", "compile",
}  # fmt: skip


class Rejected(Exception):
    """The proposal broke a rule or crashed, so it gets no score."""


def _bad_attribute(name):
    return name in ATTRIBUTES or (name.startswith("_") and name != "__init__")


def check_source(source):
    if len(source.encode()) > SOURCE_BYTES:
        raise Rejected(f"method.py is over {SOURCE_BYTES} bytes")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as e:
        raise Rejected(f"method.py does not parse: {e}") from None

    for node in ast.walk(tree):
        problem = None
        if isinstance(node, ast.Import):
            problem = next((a.name for a in node.names if a.name not in IMPORTS), None)
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module not in IMPORTS:
                problem = node.module or "a relative import"
            else:
                problem = next((a.name for a in node.names if a.name == "*" or _bad_attribute(a.name)), None)
        elif isinstance(node, ast.Attribute) and _bad_attribute(node.attr):
            problem = node.attr
        elif isinstance(node, ast.Name) and (node.id in NAMES or node.id.startswith("__")):
            problem = node.id
        if problem:
            raise Rejected(f"line {node.lineno}: {problem} is not allowed")

    if not any(isinstance(n, ast.FunctionDef) and n.name == "learn_task" for n in tree.body):
        raise Rejected("method.py has no learn_task function")
