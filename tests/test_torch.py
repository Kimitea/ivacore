"""ivacore.torch must agree with the NumPy reference, treat batch items independently and pass
gradients."""
import numpy as np
import pytest
import synth
from consistency import check, rel

torch = pytest.importorskip("torch")

import ivacore
import ivacore.torch as it

CFG = it.STFTConfig(1024, 256)
CASES = [(2, 2), (3, 3), (2, 4)]                      # (sources, microphones)
IDS = ["2of2", "3of3", "2of4"]


def mixture(seed, K, M, seconds=4.0):
    x = synth.mixture(seed, seconds=seconds, n_src=K, n_mics=M)[0]
    if M > K:        # without noise the unused directions are empty and arbitrary
        x = x + np.random.default_rng(seed).standard_normal(x.shape) * x.std() * 0.1
    return x


def close(a, b, tol):
    assert np.linalg.norm(a - b) <= tol * np.linalg.norm(b)


def test_stft_round_trip_and_match():
    x = mixture(0, 2, 2, seconds=1.0)
    X = it.stft(torch.from_numpy(x), CFG)
    check("torch/stft", rel(X.numpy(), ivacore.stft(x, CFG, backend="numpy")))
    close(it.istft(X, CFG, length=len(x)).numpy(), x, 1e-10)


@pytest.mark.parametrize("K,M", CASES, ids=IDS)
@pytest.mark.parametrize("method", it.METHODS)
def test_matches_numpy(method, K, M):
    x = mixture(0, K, M)
    ref = ivacore.separate(x, 16000, method, config=CFG, n_src=K, backend="numpy")
    got = it.separate(torch.from_numpy(x), 16000, method, config=CFG, n_src=K)
    assert got.shape == ref.shape and got.dtype == torch.float64
    check("torch/separate", rel(got.numpy(), ref))


@pytest.mark.parametrize("K,M", CASES, ids=IDS)
@pytest.mark.parametrize("method", it.METHODS)
def test_batch_items_are_independent(method, K, M):
    # a normal item, a much quieter one and a silent one
    a, b = mixture(0, K, M, seconds=2.0), 1e-3 * mixture(1, K, M, seconds=2.0)
    x = torch.from_numpy(np.stack([a, b, np.zeros_like(a)]))
    y = it.separate(x, 16000, method, config=CFG, n_src=K)
    assert y.shape == (3, len(a), K) and torch.isfinite(y).all()
    for i in (0, 1):
        close(y[i].numpy(), it.separate(x[i], 16000, method, config=CFG, n_src=K).numpy(), 1e-3)
    assert not y[2].any()


@pytest.mark.parametrize("K,M", CASES, ids=IDS)
@pytest.mark.parametrize("method", it.METHODS)
def test_gradient_flows(method, K, M):
    x = np.stack([mixture(0, K, M, seconds=2.0), np.zeros((32000, M))])
    x = torch.from_numpy(x).float().requires_grad_()
    y = it.separate(x, 16000, method, config=CFG, n_src=K, n_iter=2)
    assert y.dtype == torch.float32
    y[..., 0].pow(2).sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad[0].abs().sum() > 0


def test_gradient_through_iterations_and_detach():
    x = torch.from_numpy(mixture(0, 2, 2, seconds=2.0))
    X = it.stft(x, CFG).requires_grad_()
    W = it.estimate(X, "tvg-iss", n_iter=2)
    W.abs().sum().backward()                            # through the estimation alone
    assert torch.isfinite(X.grad).all() and X.grad.abs().sum() > 0
    assert not it.separate(x.requires_grad_().detach(), 16000, config=CFG).requires_grad


def test_projector_gradient():
    from ivacore.torch.separate import _Projector
    g = torch.Generator().manual_seed(0)
    A = torch.randn(3, 4, 4, dtype=torch.complex128, generator=g)

    def f(A):
        return _Projector.apply(A @ A.mH, 2)

    assert torch.autograd.gradcheck(f, A.requires_grad_())
    # equal eigenvalues inside the discarded directions do not matter
    C = torch.diag(torch.tensor([3.0, 2.0, 0.0, 0.0], dtype=torch.complex128)).requires_grad_()
    _Projector.apply(C, 2).real.sum().backward()
    assert torch.isfinite(C.grad).all()


def test_warm_start_and_invalid():
    X = it.stft(torch.from_numpy(mixture(0, 2, 4, seconds=2.0)), CFG)
    W = it.estimate(X, n_src=2)
    assert it.estimate(X, W0=W, n_src=2).shape == (CFG.freqs, 2, 4)
    for bad in (torch.zeros(100), torch.zeros(100, 1), torch.zeros(2, 2, 100, 2),
                torch.zeros(100, 2, dtype=torch.int64)):
        with pytest.raises(ValueError):
            it.separate(bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_cuda():
    x = torch.from_numpy(mixture(0, 2, 2, seconds=2.0))
    y = it.separate(x.cuda(), config=CFG)
    assert y.is_cuda
    close(y.cpu().numpy(), it.separate(x, config=CFG).numpy(), 1e-2)
