import datetime
import os
import os.path as osp
import textwrap
from contextlib import suppress
from unittest import TestCase, mock

import numpy as np

from datumaro.util import dump_json, is_method_redefined, parse_json
from datumaro.util.os_util import walk
from datumaro.util.scope import Scope, on_error_do, on_exit_do, scoped

from tests.requirements import Requirements, mark_requirement
from tests.utils.test_utils import TestDir


class TestException(Exception):
    pass


class ScopeTest(TestCase):
    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_calls_only_exit_callback_on_exit(self):
        error_cb = mock.MagicMock()
        exit_cb = mock.MagicMock()

        with Scope() as scope:
            scope.on_error_do(error_cb)
            scope.on_exit_do(exit_cb)

        error_cb.assert_not_called()
        exit_cb.assert_called_once()

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_calls_both_callbacks_on_error(self):
        error_cb = mock.MagicMock()
        exit_cb = mock.MagicMock()

        with self.assertRaises(TestException), Scope() as scope:
            scope.on_error_do(error_cb)
            scope.on_exit_do(exit_cb)
            raise TestException()

        error_cb.assert_called_once()
        exit_cb.assert_called_once()

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_adds_cm(self):
        cm = mock.Mock()
        cm.__enter__ = mock.MagicMock(return_value=42)
        cm.__exit__ = mock.MagicMock()

        with Scope() as scope:
            retval = scope.add(cm)

        cm.__enter__.assert_called_once()
        cm.__exit__.assert_called_once()
        self.assertEqual(42, retval)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_calls_cm_on_error(self):
        cm = mock.Mock()
        cm.__enter__ = mock.MagicMock()
        cm.__exit__ = mock.MagicMock()

        with suppress(TestException), Scope() as scope:
            scope.add(cm)
            raise TestException()

        cm.__enter__.assert_called_once()
        cm.__exit__.assert_called_once()

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_decorator_calls_on_error(self):
        cb = mock.MagicMock()

        @scoped("scope")
        def foo(scope=None):
            scope.on_error_do(cb)
            raise TestException()

        with suppress(TestException):
            foo()

        cb.assert_called_once()

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_decorator_does_not_call_on_no_error(self):
        error_cb = mock.MagicMock()
        exit_cb = mock.MagicMock()

        @scoped("scope")
        def foo(scope=None):
            scope.on_error_do(error_cb)
            scope.on_exit_do(exit_cb)

        foo()

        error_cb.assert_not_called()
        exit_cb.assert_called_once()

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_decorator_supports_implicit_form(self):
        error_cb = mock.MagicMock()
        exit_cb = mock.MagicMock()

        @scoped
        def foo():
            on_error_do(error_cb)
            on_exit_do(exit_cb)
            raise TestException()

        with suppress(TestException):
            foo()

        error_cb.assert_called_once()
        exit_cb.assert_called_once()

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_fowrard_args(self):
        cb = mock.MagicMock()

        with suppress(TestException), Scope() as scope:
            scope.on_error_do(cb, 5, ignore_errors=True, kwargs={"a2": 2})
            raise TestException()

        cb.assert_called_once_with(5, a2=2)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_decorator_can_return_on_success_in_implicit_form(self):
        @scoped
        def f():
            return 42

        retval = f()

        self.assertEqual(42, retval)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_decorator_can_return_on_success_in_explicit_form(self):
        @scoped("scope")
        def f(scope=None):
            return 42

        retval = f()

        self.assertEqual(42, retval)


class TestOsUtils(TestCase):
    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_walk_with_maxdepth(self):
        with TestDir() as rootdir:
            os.makedirs(osp.join(rootdir, "1", "2", "3", "4"))

            visited = set(d for d, _, _ in walk(rootdir, max_depth=2))
            self.assertEqual(
                {
                    osp.join(rootdir),
                    osp.join(rootdir, "1"),
                    osp.join(rootdir, "1", "2"),
                },
                visited,
            )


class TestMemberRedefined(TestCase):
    class Base:
        def method(self):
            pass

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_detect_no_changes_in_derived_class(self):
        class Derived(self.Base):
            pass

        self.assertFalse(is_method_redefined("method", self.Base, Derived))

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_detect_no_changes_in_derived_instance(self):
        class Derived(self.Base):
            pass

        self.assertFalse(is_method_redefined("method", self.Base, Derived()))

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_detect_changes_in_derived_class(self):
        class Derived(self.Base):
            def method(self):
                pass

        self.assertTrue(is_method_redefined("method", self.Base, Derived))

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_detect_changes_in_derived_instance(self):
        class Derived(self.Base):
            def method(self):
                pass

        self.assertTrue(is_method_redefined("method", self.Base, Derived()))

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_detect_changes_in_patched_instance(self):
        obj = self.Base()
        with mock.patch.object(obj, "method"):
            self.assertTrue(is_method_redefined("method", self.Base, obj))


class TestJson(TestCase):
    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_dump_compact(self):
        self.assertEqual(
            b'{"b":[1,{"c":null}],"a":"\xd1\x8f"}',
            dump_json({"b": [1, {"c": None}], "a": "я"}),
        )

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_dump_with_options(self):
        self.assertEqual(
            textwrap.dedent(
                """\
                {
                  "a": [
                    1
                  ],
                  "b": 2
                }
                """,
            ).encode("utf-8"),
            dump_json({"b": 2, "a": [1]}, sort_keys=True, indent=True, append_newline=True),
        )

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_dump_numpy(self):
        for value, expected in [
            (np.float64(0.1), b"0.1"),
            (np.float32(0.1), b"0.1"),
            (np.float16(0.1), b"0.1"),
            (np.int64(-5), b"-5"),
            (np.uint8(200), b"200"),
            (np.bool_(True), b"true"),
            (np.array([[0.1, 2], [3, 4.5]], dtype=np.float32), b"[[0.1,2.0],[3.0,4.5]]"),
            (np.array([0.1, 0.2]), b"[0.1,0.2]"),
            (np.array([1, 2], dtype=np.int32), b"[1,2]"),
            (np.array([True, False]), b"[true,false]"),
        ]:
            with self.subTest(value=value):
                self.assertEqual(expected, dump_json(value))

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_dump_nonfinite_floats_as_null(self):
        for value, expected in [
            (float("nan"), b"null"),
            ([float("inf"), -float("inf")], b"[null,null]"),
            (({"a": float("nan")}, 1.5), b'[{"a":null},1.5]'),
            (np.float64("nan"), b"null"),
            (np.float32("inf"), b"null"),
            (np.array([[0.5, np.nan], [np.inf, 1]], dtype=np.float32), b"[[0.5,null],[null,1.0]]"),
        ]:
            with self.subTest(value=value):
                self.assertEqual(expected, dump_json(value))

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_cant_dump_unsupported_python_types(self):
        for value in [datetime.datetime(2026, 1, 1), datetime.date(2026, 1, 1), {1}, b"x"]:
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(
                    TypeError, f"Object of type {type(value).__name__} is not JSON serializable"
                ),
            ):
                dump_json(value)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_cant_dump_numpy_if_disabled(self):
        for value in [np.array([1, 2]), np.int64(1), np.float32(1)]:
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(
                    TypeError, f"Object of type {type(value).__name__} is not JSON serializable"
                ),
            ):
                dump_json(value, allow_numpy=False)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_cant_dump_unsupported_numpy_types(self):
        for value in [np.array(["a"]), np.array([object()]), np.datetime64(1, "D")]:
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(
                    TypeError, f"Object of type {type(value).__name__} is not JSON serializable"
                ),
            ):
                dump_json(value)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_parse(self):
        expected = {"a": [1, 0.5, None, True], "b": "я"}
        for data in [dump_json(expected), dump_json(expected).decode()]:
            with self.subTest(data_type=type(data)):
                self.assertEqual(expected, parse_json(data))
