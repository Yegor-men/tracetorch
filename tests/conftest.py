"""Shared, isolated randomness and explicit optional CUDA coverage."""

import pytest
import torch


_CUDA_DEVICES = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []


@pytest.fixture(autouse=True)
def isolated_random_seed():
    # Test order must not affect random inputs or leak RNG changes to callers.
    with torch.random.fork_rng(devices=_CUDA_DEVICES):
        torch.manual_seed(0)
        yield


@pytest.fixture(params=[
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not _CUDA_DEVICES, reason="CUDA is not available")),
])
def device(request):
    return torch.device(request.param)
