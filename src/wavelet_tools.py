"""Wavelet utilities for one-dimensional financial signal research."""
from __future__ import annotations
import numpy as np
import pywt


def _finite_signal(signal) -> np.ndarray:
    values = np.array(signal, dtype=np.float64, copy=True)
    if values.ndim != 1 or values.size < 8:
        raise ValueError("signal must be one-dimensional with at least 8 samples")
    if not np.isfinite(values).all():
        raise ValueError("signal must contain only finite values")
    return values


def dwt_decompose(signal, wavelet="db4", level=3, mode="symmetric"):
    """Return [cA_n, cD_n, ..., cD_1] at the maximum feasible requested level."""
    values = _finite_signal(signal)
    wave = pywt.Wavelet(wavelet)
    feasible = pywt.dwt_max_level(values.size, wave.dec_len)
    if feasible < 1:
        raise ValueError("signal is too short for the selected wavelet")
    return pywt.wavedec(values, wave, level=min(int(level), feasible), mode=mode)


def dwt_reconstruct(coefficients, wavelet="db4", mode="symmetric", length=None):
    """Reconstruct a signal from DWT coefficients (inverse DWT)."""
    reconstructed = pywt.waverec(coefficients, wavelet, mode=mode)
    return reconstructed[:length] if length is not None else reconstructed


def wavelet_denoise(signal, wavelet="db4", level=3, threshold_scale=1.0):
    """Apply universal soft thresholding to detail coefficients."""
    values = _finite_signal(signal)
    coeffs = dwt_decompose(values, wavelet=wavelet, level=level)
    finest = coeffs[-1]
    sigma = np.median(np.abs(finest - np.median(finest))) / 0.67448975
    threshold = threshold_scale * sigma * np.sqrt(2.0 * np.log(values.size))
    filtered = [coeffs[0]] + [pywt.threshold(c, threshold, mode="soft") for c in coeffs[1:]]
    return dwt_reconstruct(filtered, wavelet=wavelet, length=values.size)


def cwt_transform(signal, scales=None, wavelet="morl", sampling_period=1.0):
    """Return CWT coefficients and frequencies for a supplied scale grid."""
    values = _finite_signal(signal)
    if scales is None:
        scales = np.arange(1, 33)
    scales = np.asarray(scales, dtype=float)
    if scales.ndim != 1 or scales.size == 0 or np.any(scales <= 0):
        raise ValueError("scales must be a non-empty array of positive values")
    return pywt.cwt(values, scales, wavelet, sampling_period=sampling_period)


def multiresolution_energy(coefficients):
    """Mean-square energy for approximation and each detail level."""
    if not coefficients:
        raise ValueError("coefficients cannot be empty")
    names = ["approximation"] + [f"detail_level_{i}" for i in range(len(coefficients)-1, 0, -1)]
    return {name: float(np.mean(np.square(np.asarray(c, dtype=float))))
            for name, c in zip(names, coefficients)}


def reconstruction_rmse(original, reconstructed):
    x = _finite_signal(original)
    y = np.array(reconstructed, dtype=float, copy=True)
    if y.ndim != 1 or y.size < x.size:
        raise ValueError("reconstruction must be one-dimensional and at least original length")
    return float(np.sqrt(np.mean((x - y[:x.size]) ** 2)))


def signal_to_noise_ratio_db(reference, estimate):
    """SNR in dB relative to reference; +inf for exact reconstruction."""
    x = _finite_signal(reference)
    y = np.array(estimate, dtype=float, copy=True)
    if y.ndim != 1 or y.size < x.size:
        raise ValueError("estimate must be one-dimensional and at least reference length")
    noise_power = float(np.mean((x - y[:x.size]) ** 2))
    signal_power = float(np.mean(x ** 2))
    if noise_power == 0:
        return float("inf")
    if signal_power == 0:
        return float("-inf")
    return float(10.0 * np.log10(signal_power / noise_power))
