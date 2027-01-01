# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from types import SimpleNamespace

import pytest
import torch

from tests.utils import ensure_current_vllm_config, multi_gpu_test
from vllm.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.mamba.mamba_mixer2 import (
    MambaMixer2,
    Mixer2RMSNormGated,
    _normalize_time_step_limit,
)
from vllm.utils.system_utils import update_environment_variables
from vllm.utils.torch_utils import set_random_seed


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("batch_size", [8])
@pytest.mark.parametrize("seq_len", [128])
@pytest.mark.parametrize(
    "hidden_size_n_groups",
    [
        (64, 1),
        (64, 2),
        (64, 4),  # hidden_size be divisible by num_gpus
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16])
def test_mixer2_gated_norm_multi_gpu(
    batch_size: int,
    seq_len: int,
    hidden_size_n_groups: tuple[int, int],
    dtype: torch.dtype,
    device: str = "cuda",
):
    hidden_size, n_groups = hidden_size_n_groups
    num_processes = 2

    def run_torch_spawn(fn, nprocs):
        # need to use torch.mp.spawn otherwise will have problems with
        # torch.distributed and cuda
        torch.multiprocessing.spawn(
            fn,
            args=(
                num_processes,
                batch_size,
                seq_len,
                hidden_size,
                n_groups,
                dtype,
                device,
            ),
            nprocs=nprocs,
        )

    run_torch_spawn(mixer2_gated_norm_tensor_parallel, 2)


def mixer2_gated_norm_tensor_parallel(
    local_rank: int,
    world_size: int,
    batch_size: int,
    seq_len: int,
    hidden_size: int,
    n_groups: int,
    dtype: torch.dtype,
    device: str,
):
    set_random_seed(0)

    device = torch.device(f"cuda:{local_rank}")
    torch.accelerator.set_device_index(device)
    torch.set_default_device(device)
    torch.set_default_dtype(dtype)

    update_environment_variables(
        {
            "RANK": str(local_rank),
            "LOCAL_RANK": str(local_rank),
            "WORLD_SIZE": str(world_size),
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": "12345",
        }
    )

    # initialize distributed
    init_distributed_environment()
    with ensure_current_vllm_config():
        initialize_model_parallel(tensor_model_parallel_size=world_size)

    # create random weights an inputs
    weight = torch.rand((hidden_size,), dtype=dtype, device=device)
    hidden_states = torch.randn(batch_size, seq_len, hidden_size)
    gate_states = torch.randn(batch_size, seq_len, hidden_size)

    # create gated-norm with TP
    with ensure_current_vllm_config():
        mixer = Mixer2RMSNormGated(
            full_hidden_size=hidden_size,
            full_n_groups=n_groups,
        )
    mixer.weight.weight_loader(mixer.weight, weight)  # load

    # create gated-norm without TP to compute reference
    # - utilize mock patching to disable TP when
    with (
        ensure_current_vllm_config(),
        unittest.mock.patch(
            "vllm.model_executor.layers.mamba.mamba_mixer2."
            "get_tensor_model_parallel_world_size",
            return_value=1,
        ),
        unittest.mock.patch(
            "vllm.model_executor.layers.mamba.mamba_mixer2."
            "get_tensor_model_parallel_rank",
            return_value=0,
        ),
    ):
        mixer_single_gpu = Mixer2RMSNormGated(
            full_hidden_size=hidden_size,
            full_n_groups=n_groups,
        )
    # assign weight to single-gpu mixer
    mixer_single_gpu.weight.data = weight

    # generate and compare
    N = hidden_size // world_size
    output = mixer(
        hidden_states[..., local_rank * N : (local_rank + 1) * N],
        gate_states[..., local_rank * N : (local_rank + 1) * N],
    )
    ref_output = mixer_single_gpu(hidden_states, gate_states)
    torch.testing.assert_close(
        output,
        ref_output[..., local_rank * N : (local_rank + 1) * N],
        atol=5e-3,
        rtol=1e-3,
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, (0.0, float("inf"))),
        ((0.0, float("inf")), (0.0, float("inf"))),
        ([0.001, float("inf")], (0.001, float("inf"))),
        ((0.1, 2.0), (0.1, 2.0)),
        ((0.5, 0.5), (0.5, 0.5)),
    ],
)
def test_normalize_time_step_limit_valid(raw, expected):
    assert _normalize_time_step_limit(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        (0.0,),
        (0.0, 1.0, 2.0),
        (-0.1, 1.0),
        (2.0, 1.0),
        (float("nan"), 1.0),
        (0.0, float("nan")),
        (True, 1.0),
        "01",
    ],
)
def test_normalize_time_step_limit_invalid(raw):
    with pytest.raises(ValueError):
        _normalize_time_step_limit(raw)


def _make_mamba_mixer2_stub(
    time_step_limit: tuple[float, float] | None,
    *,
    use_replayssm: bool = False,
) -> MambaMixer2:
    mixer = object.__new__(MambaMixer2)
    torch.nn.Module.__init__(mixer)
    mixer.tp_size = 1
    mixer.num_heads = 2
    mixer.head_dim = 4
    mixer.n_groups = 1
    mixer.ssm_state_size = 8
    mixer.intermediate_size = 8
    mixer.groups_ssm_state_size = 8
    mixer.conv_dim = 24
    mixer.tped_intermediate_size = 8
    mixer.tped_conv_size = 24
    mixer.tped_dt_size = 2
    mixer.in_proj_groups = (("gate", "x", "B", "C", "dt"),)
    mixer.activation = "silu"
    mixer.prefix = "layer.0.mixer"
    mixer.cache_config = SimpleNamespace(mamba_ssm_cache_dtype="auto")
    mixer.ssm_state_quantized = False
    mixer.num_spec = 0
    mixer.use_replayssm = use_replayssm
    mixer.use_replayssm_trackers = False
    mixer._plans_replayssm_decode = False
    mixer.use_flashinfer_prefill = False
    mixer.is_blackwell = False
    mixer.A = torch.nn.Parameter(torch.full((2,), -1.0, dtype=torch.float32))
    mixer.D = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))
    mixer.dt_bias = torch.nn.Parameter(torch.tensor([-3.0, 2.0], dtype=torch.float32))
    mixer.conv1d = torch.nn.Module()
    mixer.conv1d.bias = None
    mixer.register_buffer(
        "conv_weights", torch.zeros(24, 2, dtype=torch.float32), persistent=False
    )
    mixer.time_step_limit = _normalize_time_step_limit(time_step_limit)
    mixer._has_time_step_limit = mixer.time_step_limit != (0.0, float("inf"))
    if mixer._has_time_step_limit:
        mixer.register_buffer(
            "_zero_dt_bias", torch.zeros_like(mixer.dt_bias), persistent=False
        )
    mixer.split_hidden_states_B_C_fn = lambda t: torch.split(t, [8, 8, 8], dim=-1)
    mixer.kv_cache = (
        torch.zeros(2, 24, 1, dtype=torch.float32),
        torch.zeros(2, 2, 4, 8, dtype=torch.float32),
    )
    return mixer


def test_mamba_mixer2_prefill_forwards_time_step_limit(monkeypatch):
    from vllm.model_executor.layers.mamba import mamba_mixer2 as mod
    from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata

    mixer = _make_mamba_mixer2_stub((0.05, 1.5))
    meta = object.__new__(Mamba2AttentionMetadata)
    meta.has_initial_states_p = None
    meta.prep_initial_states = False
    meta.chunk_size = 4
    meta.seq_idx_p = torch.zeros(1, dtype=torch.int32)
    meta.query_start_loc_p = torch.tensor([0, 4], dtype=torch.int32)
    meta.cu_chunk_seqlen_p = torch.tensor([0, 4], dtype=torch.int32)
    meta.last_chunk_indices_p = torch.tensor([0], dtype=torch.int32)
    meta.state_indices_tensor_p = torch.tensor([0], dtype=torch.int32)
    meta.state_indices_tensor_d = None
    meta.num_accepted_tokens = None
    meta.query_start_loc_d = None
    meta.num_decodes = 0
    meta.num_decode_tokens = 0
    meta.num_prefills = 1
    meta.num_prefill_tokens = 4
    meta.checkpoint_chunk_idx = None
    meta.checkpoint_meta = None

    captured: dict[str, object] = {}

    def fake_scan(*args, **kwargs):
        captured["dt_limit"] = kwargs["dt_limit"]
        return None

    monkeypatch.setattr(
        mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={mixer.prefix: meta}),
    )
    monkeypatch.setattr(mod, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(mod, "causal_conv1d_fn", lambda x, *a, **kw: x)
    monkeypatch.setattr(mod, "mamba_chunk_scan_combined_varlen", fake_scan)

    projected = torch.zeros(4, 34, dtype=torch.float32)
    output = torch.zeros(4, 8, dtype=torch.float32)
    mixer.conv_ssm_forward(projected, output)
    assert captured["dt_limit"] == (0.05, 1.5)


@pytest.mark.parametrize(
    ("limit", "expect_bounded"),
    [
        ((0.05, 1.5), True),
        (None, False),
    ],
)
def test_mamba_mixer2_decode_respects_time_step_limit(
    monkeypatch, limit, expect_bounded
):
    from vllm.model_executor.layers.mamba import mamba_mixer2 as mod
    from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata

    mixer = _make_mamba_mixer2_stub(limit)
    meta = object.__new__(Mamba2AttentionMetadata)
    meta.has_initial_states_p = None
    meta.prep_initial_states = False
    meta.chunk_size = 4
    meta.seq_idx_p = None
    meta.query_start_loc_p = None
    meta.cu_chunk_seqlen_p = None
    meta.last_chunk_indices_p = None
    meta.state_indices_tensor_p = None
    meta.state_indices_tensor_d = torch.tensor([0], dtype=torch.int32)
    meta.num_accepted_tokens = None
    meta.query_start_loc_d = torch.tensor([0, 1], dtype=torch.int32)
    meta.num_decodes = 1
    meta.num_decode_tokens = 1
    meta.num_prefills = 0
    meta.num_prefill_tokens = 0
    meta.checkpoint_chunk_idx = None
    meta.checkpoint_meta = None

    captured: dict[str, object] = {}

    def fake_ssu(state, x, dt, A, B, C, D, dt_bias, **kwargs):
        captured["dt"] = dt.clone()
        captured["dt_bias"] = dt_bias.clone()
        captured["dt_softplus"] = kwargs["dt_softplus"]

    monkeypatch.setattr(
        mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={mixer.prefix: meta}),
    )
    monkeypatch.setattr(mod, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(mod, "causal_conv1d_update", lambda x, *a, **kw: x)
    monkeypatch.setattr(mod, "selective_state_update", fake_ssu)

    projected = torch.zeros(1, 34, dtype=torch.float32)
    projected[:, -2:] = torch.tensor([[-4.0, 5.0]])
    output = torch.zeros(1, 8, dtype=torch.float32)
    mixer.conv_ssm_forward(projected, output)

    if expect_bounded:
        assert captured["dt_softplus"] is False
        torch.testing.assert_close(captured["dt_bias"], torch.zeros(2, 4))
        expected = (
            torch.nn.functional.softplus(projected[:, -2:] + mixer.dt_bias)
            .clamp(min=limit[0], max=limit[1])[:, :, None]
            .expand(-1, -1, 4)
        )
        torch.testing.assert_close(captured["dt"], expected)
    else:
        assert captured["dt_softplus"] is True
        torch.testing.assert_close(
            captured["dt_bias"], mixer.dt_bias[:, None].expand(-1, 4)
        )
        torch.testing.assert_close(
            captured["dt"], projected[:, -2:, None].expand(-1, -1, 4)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_mamba_chunk_scan_combined_varlen_respects_dt_limit_cuda():
    """Verify the Triton SSD prefill kernel clamps dt to dt_limit on GPU."""
    from vllm.model_executor.layers.mamba.ops.ssd_combined import (
        mamba_chunk_scan_combined_varlen,
    )

    torch.manual_seed(0)
    device = torch.device("cuda")
    seqlen, nheads, headdim, ngroups, dstate, chunk_size = 64, 4, 16, 1, 16, 32
    x = torch.randn(seqlen, nheads, headdim, device=device, dtype=torch.float32)
    # Span both below dt_min=0.5 and above dt_max=1.0 after softplus.
    dt = torch.linspace(-5.0, 4.0, seqlen * nheads, device=device).view(seqlen, nheads)
    A = -torch.rand(nheads, device=device, dtype=torch.float32) - 0.1
    B = torch.randn(seqlen, ngroups, dstate, device=device, dtype=torch.float32)
    C = torch.randn(seqlen, ngroups, dstate, device=device, dtype=torch.float32)
    D = torch.randn(nheads, device=device, dtype=torch.float32)
    dt_bias = torch.linspace(-1.0, 1.0, nheads, device=device, dtype=torch.float32)
    cu_seqlens = torch.tensor([0, seqlen], device=device, dtype=torch.int32)
    cu_chunk_seqlens = torch.tensor([0, 32, 64], device=device, dtype=torch.int32)
    last_chunk_indices = torch.tensor([1], device=device, dtype=torch.int32)
    seq_idx = torch.zeros(2, device=device, dtype=torch.int32)

    dt_limit = (0.5, 1.0)
    out_bounded = torch.empty_like(x)
    state_bounded = torch.empty(1, nheads, headdim, dstate, device=device)
    mamba_chunk_scan_combined_varlen(
        x=x,
        dt=dt,
        A=A,
        B=B,
        C=C,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
        cu_chunk_seqlens=cu_chunk_seqlens,
        last_chunk_indices=last_chunk_indices,
        seq_idx=seq_idx,
        out=out_bounded,
        D=D,
        dt_bias=dt_bias,
        dt_softplus=True,
        dt_limit=dt_limit,
        state_dtype=torch.float32,
        final_states_out=state_bounded,
        final_state_indices=torch.tensor([0], device=device, dtype=torch.int32),
    )

    dt_clamped = torch.nn.functional.softplus(dt + dt_bias).clamp(*dt_limit)
    out_ref = torch.empty_like(x)
    state_ref = torch.empty_like(state_bounded)
    mamba_chunk_scan_combined_varlen(
        x=x,
        dt=dt_clamped,
        A=A,
        B=B,
        C=C,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
        cu_chunk_seqlens=cu_chunk_seqlens,
        last_chunk_indices=last_chunk_indices,
        seq_idx=seq_idx,
        out=out_ref,
        D=D,
        dt_bias=None,
        dt_softplus=False,
        dt_limit=(0.0, float("inf")),
        state_dtype=torch.float32,
        final_states_out=state_ref,
        final_state_indices=torch.tensor([0], device=device, dtype=torch.int32),
    )

    out_unbounded = torch.empty_like(x)
    mamba_chunk_scan_combined_varlen(
        x=x,
        dt=dt,
        A=A,
        B=B,
        C=C,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
        cu_chunk_seqlens=cu_chunk_seqlens,
        last_chunk_indices=last_chunk_indices,
        seq_idx=seq_idx,
        out=out_unbounded,
        D=D,
        dt_bias=dt_bias,
        dt_softplus=True,
        dt_limit=(0.0, float("inf")),
        state_dtype=torch.float32,
    )

    torch.testing.assert_close(out_bounded, out_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(state_bounded, state_ref, atol=1e-4, rtol=1e-4)
    assert not torch.allclose(out_bounded, out_unbounded, atol=1e-2, rtol=1e-2)
