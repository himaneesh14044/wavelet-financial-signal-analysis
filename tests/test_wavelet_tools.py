import numpy as np
import pytest
from src.wavelet_tools import (cwt_transform, dwt_decompose, dwt_reconstruct,
    multiresolution_energy, reconstruction_rmse, wavelet_denoise)


def test_dwt_idwt_reconstructs_signal():
    x = np.random.default_rng(2).normal(size=256)
    coeffs = dwt_decompose(x, wavelet="db4", level=3)
    reconstructed = dwt_reconstruct(coeffs, wavelet="db4", length=len(x))
    assert reconstruction_rmse(x, reconstructed) < 1e-10


def test_denoising_preserves_length_and_is_finite():
    rng = np.random.default_rng(4)
    x = np.sin(np.linspace(0, 8*np.pi, 256)) + rng.normal(0, 0.2, 256)
    y = wavelet_denoise(x)
    assert y.shape == x.shape
    assert np.isfinite(y).all()


def test_cwt_shape_and_frequencies():
    x = np.sin(np.linspace(0, 4*np.pi, 128))
    coefficients, frequencies = cwt_transform(x, scales=np.arange(1, 17))
    assert coefficients.shape == (16, 128)
    assert frequencies.shape == (16,)
    assert np.isfinite(coefficients).all()


def test_multiresolution_energy_keys():
    energies = multiresolution_energy(dwt_decompose(np.arange(128, dtype=float)))
    assert "approximation" in energies
    assert all(value >= 0 for value in energies.values())


def test_invalid_signal_rejected():
    with pytest.raises(ValueError):
        dwt_decompose([1, 2, np.nan, 4, 5, 6, 7, 8])
