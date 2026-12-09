"""Private native-boundary installation; no numerical algorithm lives here."""
from functools import wraps
from pathlib import Path
from types import FunctionType, BuiltinFunctionType, MethodDescriptorType, GetSetDescriptorType, WrapperDescriptorType
from . import _native


def _guard(function):
    if getattr(function, "_lamina_ieee_boundary", False):
        return function
    @wraps(function)
    def protected(*args, **kwargs):
        return _native._with_ieee(function, args, kwargs)
    protected._lamina_ieee_boundary = True
    return protected


def _install_class(cls, native=False):
    for name, value in list(vars(cls).items()):
        if isinstance(value, staticmethod):
            setattr(cls, name, staticmethod(_guard(value.__func__)))
        elif isinstance(value, classmethod):
            setattr(cls, name, classmethod(_guard(value.__func__)))
        elif isinstance(value, property):
            setattr(cls, name, property(*(_guard(f) if f else None for f in (value.fget, value.fset, value.fdel)), doc=value.__doc__))
        elif isinstance(value, FunctionType) or (native and isinstance(value, (MethodDescriptorType, WrapperDescriptorType))):
            setattr(cls, name, _guard(value))
        elif native and isinstance(value, GetSetDescriptorType) and name not in {"__dict__", "__weakref__"}:
            def get(instance, descriptor=value):
                return descriptor.__get__(instance, type(instance))
            setattr(cls, name, property(_guard(get), doc=value.__doc__))


def _install_native(module):
    for name, value in list(vars(module).items()):
        if name.startswith("__") or name == "_with_ieee":
            continue
        if isinstance(value, BuiltinFunctionType):
            setattr(module, name, _guard(value))
        elif isinstance(value, type) and not issubclass(value, BaseException):
            _install_class(value, native=True)
            # Preserve the extension type's tp_new slot. CPython rejects a
            # Python replacement of __new__ for these native types; route the
            # private module constructor through a scoped factory instead.
            if isinstance(vars(value).get("__new__"), BuiltinFunctionType):
                setattr(module, name, _guard(value))


def _execute_api(namespace):
    _install_native(_native)
    path = Path(__file__).with_name("_api.py")
    exec(compile(path.read_bytes(), str(path), "exec"), namespace)
    for name, value in list(namespace.items()):
        if getattr(value, "__module__", None) != namespace["__name__"]:
            continue
        if isinstance(value, FunctionType):
            namespace[name] = _guard(value)
        elif isinstance(value, type) and not issubclass(value, BaseException):
            _install_class(value)
