# Copyright (C) 2019-2022 Intel Corporation
# Copyright (C) 2022 CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT
import inspect
import json
from functools import wraps
from inspect import isclass
from itertools import islice
from typing import Any, Callable, Iterable, Tuple, TypeVar, Union

import attrs
import numpy as np

NOTSET = object()

str_to_bool = attrs.converters.to_bool

T = TypeVar("T")
U = TypeVar("U")


def find(
    iterable: Iterable[T], pred: Callable[[T], bool] = lambda x: True, *, default: U = None
) -> Union[T, U]:
    return next((x for x in iterable if pred(x)), default)


def cast(value, type_conv, default=None):
    if value is None:
        return default
    try:
        return type_conv(value)
    except Exception:
        return default


def to_snake_case(s: str) -> str:
    if not s:
        return ""

    name = [s[0].lower()]
    for idx, char in enumerate(s[1:]):
        idx = idx + 1
        if char.isalpha() and char.isupper():
            prev_char = s[idx - 1]
            if not (prev_char.isalpha() and prev_char.isupper()):
                # avoid "HTML" -> "h_t_m_l"
                name.append("_")
            name.append(char.lower())
        else:
            name.append(char)
    return "".join(name)


def pairs(iterable: Iterable[T]) -> Iterable[Tuple[T, T]]:
    a = iter(iterable)
    return zip(a, a)


def take_by(iterable, count):
    """
    Returns elements from the input iterable by batches of N items.
    ('abcdefg', 3) -> ['a', 'b', 'c'], ['d', 'e', 'f'], ['g']
    """

    it = iter(iterable)
    while True:
        batch = list(islice(it, count))
        if len(batch) == 0:
            break

        yield batch


def filter_dict(d, exclude_keys):
    return {k: v for k, v in d.items() if k not in exclude_keys}


def parse_str_enum_value(value, enum_class, default=NOTSET, unknown_member_error=None):
    if value is None and default is not NOTSET:
        value = default
    elif isinstance(value, str):
        try:
            value = enum_class[value]
        except KeyError:
            raise ValueError(
                (
                    unknown_member_error
                    or "Unknown element of {cls} '{value}'. " "The only known are: {available}"
                ).format(
                    cls=enum_class.__name__,
                    value=value,
                    available=", ".join(e.name for e in enum_class),
                )
            )
    elif isinstance(value, enum_class):
        pass
    else:
        raise TypeError(
            "Expected value type string or %s, but got %s"
            % (enum_class.__name__, type(value).__name__)
        )
    return value


def escape(s: str, escapes: Iterable[Tuple[str, str]]) -> str:
    """
    'escapes' is an iterable of (pattern, substitute) pairs
    """

    for pattern, sub in escapes:
        s = s.replace(pattern, sub)
    return s


def unescape(s: str, escapes: Iterable[Tuple[str, str]]) -> str:
    """
    'escapes' is an iterable of (pattern, substitute) pairs
    """

    for pattern, sub in escapes:
        s = s.replace(sub, pattern)
    return s


def is_method_redefined(method_name, base_class, target) -> bool:
    target_method = getattr(target, method_name, None)
    if not isclass(target) and target_method:
        target_method = getattr(target_method, "__func__", None)
    return getattr(base_class, method_name) != target_method


def optional_arg_decorator(fn):
    @wraps(fn)
    def wrapped_decorator(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return fn(args[0], **kwargs)

        else:

            def real_decorator(decoratee):
                return fn(decoratee, *args, **kwargs)

            return real_decorator

    return wrapped_decorator


def parse_json(data: Union[str, bytes]):
    try:
        return json.loads(data)
    except json.JSONDecodeError as e:
        e.msg += f"\n, error data={data}"
        raise e


def parse_json_file(path: str):
    with open(path, "rb") as f:
        return parse_json(f.read())


def _numpy_float_to_py(value: np.floating) -> float:
    if value.dtype.itemsize < np.dtype(np.float64).itemsize:
        # Use the shortest representation of the original precision,
        # e.g. np.float32(0.1) -> 0.1 instead of 0.10000000149011612
        return float(str(value))

    return float(value)


def _dump_json_numpy_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        # dtype kinds: "b" - bool, "i" - signed int, "u" - unsigned int, "f" - float
        # https://numpy.org/doc/stable/reference/generated/numpy.dtype.kind.html
        if obj.dtype.kind == "f" and obj.dtype.itemsize < np.dtype(np.float64).itemsize:
            # The same as for float scalars: keep the shortest representation
            # of the original precision
            return obj.astype(str).astype(np.float64).tolist()
        elif obj.dtype.kind in "biuf":
            return obj.tolist()

    elif isinstance(obj, np.floating):
        return _numpy_float_to_py(obj)

    elif isinstance(obj, (np.integer, np.bool_)):
        return obj.item()

    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def dump_json(
    data: Any,
    *,
    sort_keys: bool = False,
    allow_numpy: bool = True,
    indent: bool = False,
    append_newline: bool = False,
) -> bytes:
    """
    Serializes data to UTF-8 encoded JSON.

    Args:
        sort_keys: Sort dict keys
        allow_numpy: Serialize numpy arrays of numeric and boolean types,
            and numpy numeric and boolean scalars
        indent: Pretty-print the output with 2-space indentation
        append_newline: Append "\\n" to the output
    """
    # The parameters are backward-compatible with the orjson library used earlier.
    # The library itself is removed for security reasons.

    output = json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=sort_keys,
        indent=2 if indent else None,
        separators=(",", ": ") if indent else (",", ":"),
        default=_dump_json_numpy_default if allow_numpy else None,
    )

    if append_newline:
        output += "\n"

    return output.encode("utf-8")


def dump_json_file(
    path: str,
    data: Any,
    *,
    sort_keys: bool = False,
    allow_numpy: bool = True,
    indent: bool = False,
    append_newline: bool = False,
) -> None:
    with open(path, "wb") as outfile:
        outfile.write(
            dump_json(
                data,
                sort_keys=sort_keys,
                allow_numpy=allow_numpy,
                indent=indent,
                append_newline=append_newline,
            )
        )


def current_function_name(depth=1):
    return inspect.getouterframes(inspect.currentframe())[depth].function
