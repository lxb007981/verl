# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU-only tests for the Triton driver guard of the Ascend linear cross entropy kernel.

``lce_asc._ensure_ascend_triton_driver`` inspects the driver selection of ``triton.runtime.driver``. The stand-ins
below reproduce the two upstream layouts, so the guard is exercised without an NPU or a Triton install:

* ``LegacyDriverConfig``: triton-ascend 3.2.x binds a public ``active`` to a lazy default and has no ``_active``.
* ``CurrentDriverConfig``: Triton 3.5+ keeps the selection in ``_active`` and derives ``active`` from it.
"""

import sys
import types

import pytest

from verl.workers.kernel.linear_cross_entropy.triton import lce_asc


class AscendDriver:
    """Stand-in for ``ascend_backend.driver``."""

    available = True

    def __init__(self):
        pass

    @staticmethod
    def is_active():
        return AscendDriver.available


class AscendBackend:
    """Stand-in for the ``ascend`` entry of ``triton.backends.backends``."""

    driver = AscendDriver


class LazyDefault:
    """Stands for triton-ascend's ``LazyProxy(_create_driver)``: any attribute use runs the default lookup."""

    def __init__(self, owner):
        self._owner = owner

    def __getattr__(self, name):
        self._owner.default_lookups += 1
        raise AssertionError("the default driver lookup must not run")


class LegacyDriverConfig:
    """``triton.runtime.driver`` on triton-ascend 3.2.x."""

    def __init__(self):
        self.default = LazyDefault(self)
        self.active = self.default
        self.default_lookups = 0
        self.set_active_calls = 0

    def set_active(self, driver):
        self.set_active_calls += 1
        self.active = driver


class CurrentDriverConfig:
    """``triton.runtime.driver`` on Triton 3.5+."""

    def __init__(self):
        self._default = None
        self._active = None
        self.default_lookups = 0
        self.set_active_calls = 0

    @property
    def default(self):
        if self._default is None:
            self.default_lookups += 1
            self._default = AscendDriver()
        return self._default

    @property
    def active(self):
        if self._active is None:
            self._active = self.default
        return self._active

    def set_active(self, driver):
        self.set_active_calls += 1
        self._active = driver


def _use_triton_driver(monkeypatch, driver_config, backend=AscendBackend):
    """Point the guard at ``driver_config`` and serve ``triton.backends.backends`` from a stand-in."""
    triton = types.ModuleType("triton")
    triton.backends = types.ModuleType("triton.backends")
    triton.backends.backends = {} if backend is None else {"ascend": backend}
    monkeypatch.setattr(lce_asc, "_triton_driver", driver_config)
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.backends", triton.backends)


def test_guard_accepts_the_triton_ascend_32_driver_config(monkeypatch):
    """triton-ascend 3.2.x pre-selects a lazy default and has no ``_active`` for the guard to read."""
    driver_config = LegacyDriverConfig()
    _use_triton_driver(monkeypatch, driver_config)

    lce_asc._ensure_ascend_triton_driver()

    assert driver_config.active is driver_config.default
    assert driver_config.default_lookups == 0
    assert driver_config.set_active_calls == 0


def test_guard_selects_the_ascend_driver_when_none_is_selected(monkeypatch):
    driver_config = CurrentDriverConfig()
    _use_triton_driver(monkeypatch, driver_config)

    lce_asc._ensure_ascend_triton_driver()

    assert isinstance(driver_config._active, AscendDriver)
    assert driver_config.set_active_calls == 1
    assert driver_config.default_lookups == 0


def test_guard_keeps_the_driver_that_is_already_selected(monkeypatch):
    driver_config = CurrentDriverConfig()
    selected = object()
    driver_config._active = selected
    _use_triton_driver(monkeypatch, driver_config)

    lce_asc._ensure_ascend_triton_driver()

    assert driver_config._active is selected
    assert driver_config.set_active_calls == 0
    assert driver_config.default_lookups == 0


@pytest.mark.parametrize("backend", [None, "inactive"], ids=["no_ascend_backend", "inactive_ascend_backend"])
def test_guard_selects_nothing_without_an_active_ascend_backend(monkeypatch, backend):
    if backend == "inactive":
        backend = types.SimpleNamespace(driver=types.SimpleNamespace(is_active=lambda: False))
    driver_config = CurrentDriverConfig()
    _use_triton_driver(monkeypatch, driver_config, backend)

    lce_asc._ensure_ascend_triton_driver()

    assert driver_config._active is None
    assert driver_config.set_active_calls == 0
    assert driver_config.default_lookups == 0


def test_guard_is_a_noop_without_triton(monkeypatch):
    monkeypatch.setattr(lce_asc, "_triton_driver", None)

    lce_asc._ensure_ascend_triton_driver()
