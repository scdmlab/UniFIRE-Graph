"""Return the original model directly, without wrappers or new parameters."""
from universal_v6 import Universal as V6
from universal_v8 import Universal as V8


def Universal(kind):
    if kind in ("self","space"):
        return V6(kind)
    if kind in ("point","message"):
        return V8(kind)
    raise ValueError(kind)
