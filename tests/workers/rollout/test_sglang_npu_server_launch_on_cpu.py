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
"""SGLang server launch on Ascend: the device SGLang infers must not follow torch_npu's CUDA shim.

``SGLangHttpServer.launch_server`` builds ``ServerArgs`` in the server actor, where nothing imports
SGLang's ``model_runner`` and so nothing runs SGLang's NPU backend init. An unset ``device`` is
inferred from ``torch.cuda.is_available()``, which torch_npu's ``transfer_to_npu`` shim answers
True; every scheduler then takes the CUDA path in ``load_model()`` and dies. The method is
extracted from the source and run against stand-ins, as the PD contract tests next to it do; no
SGLang, torch_npu or device is needed.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import types
from unittest.mock import Mock

import pytest
from test_pd_contracts_on_cpu import _load_functions

SERVER = "verl/workers/rollout/sglang/async_sglang_server.py"
NPU_BACKEND = "sglang.srt.hardware_backend.npu.utils"


class _StopLaunch(Exception):
    """Raised by the stand-in ``ServerArgs``, which is as far as these tests need to go."""


def _version_tuple(text):
    return tuple(int(part) for part in re.findall(r"\d+", text))


def _run_launch(monkeypatch: pytest.MonkeyPatch, *, npu: bool) -> tuple[list[str], str]:
    """Run ``launch_server`` with the shim already active.

    Returns the calls made before ``ServerArgs`` and the device SGLang would infer there.
    """
    torch = types.SimpleNamespace(version=types.SimpleNamespace(hip=None), cuda=types.SimpleNamespace())
    torch.cuda.is_available = lambda: True  # torch_npu's transfer_to_npu was imported earlier in this actor
    events: list[str] = []
    devices: list[str] = []

    def init_npu_backend():
        events.append("init_npu_backend")
        # What SGLang's init does to the shim (sglang/srt/hardware_backend/npu/utils.py).
        torch.cuda.is_available = lambda: False

    npu_backend = types.ModuleType(NPU_BACKEND)
    npu_backend.init_npu_backend = init_npu_backend
    monkeypatch.setitem(sys.modules, NPU_BACKEND, npu_backend)

    def server_args(**kwargs):
        events.append("ServerArgs")
        devices.append("cuda" if torch.cuda.is_available() else "npu")  # sglang.srt.utils.get_device()
        raise _StopLaunch

    config = types.SimpleNamespace(
        engine_kwargs={"sglang": {}},
        quantization=types.SimpleNamespace(enabled=False),
        tensor_model_parallel_size=1,
        data_parallel_size=1,
        expert_parallel_size=1,
        load_format=None,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.6,
        enforce_eager=False,
        prometheus=types.SimpleNamespace(enable=False),
        enable_rollout_routing_replay=False,
        mtp=None,
    )
    config.get = lambda key, default=None: getattr(config, key, default)
    server = types.SimpleNamespace(
        _disaggregation_role="null",
        nnodes=1,
        node_rank=0,
        config=config,
        model_config=types.SimpleNamespace(local_path="model", trust_remote_code=False, lora_rank=0, hf_config=None),
        base_gpu_id=0,
        rollout_mode="hybrid",
        lora_as_adapter=False,
    )
    launch_server = _load_functions(
        SERVER,
        ["launch_server"],
        "SGLangHttpServer",
        os=os,
        json=json,
        torch=torch,
        version=types.SimpleNamespace(parse=_version_tuple),
        sglang=types.SimpleNamespace(__version__="0.5.10"),
        apply_sglang_envs_patch=Mock(),
        resolve_sglang_quantization_config=Mock(return_value=None),
        prepare_sglang_quantization=Mock(),
        uses_sglang_refit_loader=Mock(),
        set_default_sglang_quantization_backends=Mock(),
        default_moe_runner_backend=Mock(return_value=None),
        sglang_lora_target_modules=Mock(return_value=[]),
        lora_rank_of=Mock(return_value=0),
        RLInsightLogger=types.SimpleNamespace(enabled=lambda: False),
        RolloutMode=types.SimpleNamespace(HYBRID="hybrid", COLOCATED="colocated"),
        visible_devices_keyword="CUDA_VISIBLE_DEVICES",
        is_valid_ipv6_address=lambda host: False,
        is_npu_available=npu,
        ServerArgs=server_args,
        Engine=Mock(),
        set_global_state=Mock(),
        _GlobalState=Mock(),
        app=Mock(),
        run_uvicorn=Mock(),
        ServerStatus=Mock(),
    ).launch_server
    server.launch_server = types.MethodType(launch_server, server)
    monkeypatch.setenv("SGLANG_BLOCK_NONZERO_RANK_CHILDREN", "unset")

    with pytest.raises(_StopLaunch):
        asyncio.run(server.launch_server())

    return events, devices[0]


def test_npu_launch_undoes_the_cuda_shim_before_server_args(monkeypatch: pytest.MonkeyPatch):
    events, device = _run_launch(monkeypatch, npu=True)

    assert events == ["init_npu_backend", "ServerArgs"]
    assert device == "npu"


def test_cuda_launch_leaves_the_cuda_probe_alone(monkeypatch: pytest.MonkeyPatch):
    events, device = _run_launch(monkeypatch, npu=False)

    assert events == ["ServerArgs"]
    assert device == "cuda"
