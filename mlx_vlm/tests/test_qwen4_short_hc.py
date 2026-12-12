"""Short-sequence 4-stream HC normalization regressions."""

from types import SimpleNamespace
from unittest.mock import Mock

import mlx.core as mx
import numpy as np
import pytest

from mlx_vlm.models.qwen4_exp import fused_ops as fused
from mlx_vlm.models.qwen4_exp.language import (
    Qwen4ExpBatchInvariantForward,
    Qwen4ExpGatedResidual,
)


def _layer(rank, combine):
    config = SimpleNamespace(
        hc_count=4, hidden_size=2048, hc_lowrank=rank, rms_norm_eps=1e-6
    )
    layer = Qwen4ExpGatedResidual(config, use_combine=combine)
    layer.set_dtype(mx.bfloat16)
    layer.eval()
    return layer


@pytest.mark.parametrize("batch,length", [(1, 1), (2, 4), (2, 5)])
def test_hc_normalization_dispatch(batch, length, monkeypatch):
    layer = _layer(256, True)
    shape = (batch, length)
    hidden = mx.zeros((*shape, 8192), dtype=mx.bfloat16)
    branch = mx.zeros((*shape, 2048), dtype=hidden.dtype)
    gates = mx.ones((*shape, 4), dtype=hidden.dtype)
    stats = length > 4
    normed = mx.zeros((*shape, 4), dtype=mx.float32) if stats else mx.zeros_like(hidden)

    monkeypatch.setattr(fused, "_metal_inference", lambda *_: True)
    rms = Mock(return_value=(hidden, normed))
    monkeypatch.setattr(fused, "_metal_rms", rms)
    for prepare, inputs in (
        (fused.inject_and_norm, (branch, hidden, gates)),
        (fused.add_and_norm, (hidden, hidden)),
    ):
        assert prepare(*inputs, layer.hc_norm, defer_norm=True)[1] is normed
        assert rms.call_args.kwargs["stats"] is stats

    down, up = Mock(return_value=(branch, gates)), Mock(return_value=(branch,))
    monkeypatch.setattr(fused, "_hc_down_kernel", lambda _: down)
    monkeypatch.setattr(fused, "_hc_up_kernel", lambda: up)
    rms.reset_mock()
    rms.return_value = normed
    for prepared in (normed, None):
        fused._fused_hc_projections(layer, hidden, prepared, verify=True)
        assert rms.call_count == int(prepared is None)
        for launch, index in ((down, 0), (up, 2)):
            args = launch.call_args.kwargs
            assert dict(args["template"])["STATS"] is stats
            assert args["inputs"][index] is (hidden if stats else normed)
    assert rms.call_args.kwargs["stats"] is stats


def _odd_offset_view(array):
    backing = mx.concatenate((mx.zeros((1,), dtype=array.dtype), array.flatten()))
    view = backing[1:].reshape(array.shape)
    assert np.asarray(mx.view(view, mx.uint16)).ctypes.data % 16 == 2
    return view


def _assert_bits(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == mx.bfloat16
    assert mx.array_equal(mx.view(actual, mx.uint16), mx.view(expected, mx.uint16)).item()


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device() == mx.gpu),
    reason="Requires Metal",
)
@pytest.mark.parametrize("rank,combine", [(256, True), (320, False)])
def test_short_hc_matches_deferred_norm_and_singleton_rows(rank, combine):
    mx.random.seed(19)
    layer = _layer(rank, combine)
    norm = layer.hc_norm
    norm.weight = _odd_offset_view(
        (mx.random.normal((8192,)) * 0.01).astype(mx.bfloat16)
    )
    projections = [layer.input_mix_weight_down, layer.input_mix_weight_up]
    if combine:
        projections.append(layer.block_inject_weight)
    for projection in projections:
        projection.weight = _odd_offset_view(projection.weight)

    def random_view(shape):
        return _odd_offset_view(mx.random.normal(shape).astype(mx.bfloat16))

    hidden = random_view((2, 4, 8192))
    verifier = Qwen4ExpBatchInvariantForward()

    def project(x, normed=None):
        result = verifier._hyper_connection(layer, x, normed=normed)
        if combine:
            mixed, residual, weights = result
            assert residual is x
            return mixed, weights
        return (result,)

    singleton = [
        [project(hidden[b:b + 1, t:t + 1]) for t in range(4)] for b in range(2)
    ]
    for batch in (1, 2):
        for length in (1, 2, 3, 4):
            x = hidden[:batch, :length]
            actual = project(x)
            inverse = fused._metal_rms(x, norm.weight, norm.eps, 2048, stats=True)
            for a, e in zip(actual, project(x, inverse)):
                _assert_bits(a, e)
            for b in range(batch):
                for t in range(length):
                    for a, e in zip(actual, singleton[b][t]):
                        _assert_bits(a[b:b + 1, t:t + 1], e)

    branch = random_view((2, 4, 2048))
    gates = random_view((2, 4, 4))
    ple = random_view((2, 4, 8192))
    for prepare, args, residual in (
        (fused.inject_and_norm, (branch, hidden, gates), ("inject", (branch, gates))),
        (fused.add_and_norm, (hidden, ple), ("add", (ple, hidden))),
    ):
        x, prepared = prepare(*args, norm, defer_norm=True)
        old_x, inverse = fused._metal_rms(
            hidden, norm.weight, norm.eps, 2048, residual=residual, stats=True,
        )
        _assert_bits(x, old_x)
        _assert_bits(prepared, norm(x))
        for a, e in zip(project(x, _odd_offset_view(prepared)), project(old_x, inverse)):
            _assert_bits(a, e)
