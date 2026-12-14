"""Run a reproducible synthetic wavelet signal-analysis experiment."""
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.wavelet_tools import (cwt_transform, dwt_decompose, dwt_reconstruct,
    multiresolution_energy, reconstruction_rmse, signal_to_noise_ratio_db,
    wavelet_denoise)


def main():
    rng = np.random.default_rng(17)
    n = 512
    t = np.arange(n)
    clean = 0.7*np.sin(2*np.pi*t/48) + 0.25*np.sin(2*np.pi*t/13)
    clean += np.where(t > 300, 0.5*np.sin(2*np.pi*t/80), 0.0)
    noisy = clean + rng.normal(0, 0.35, n)
    coeffs = dwt_decompose(noisy, wavelet="db4", level=4)
    reconstructed = dwt_reconstruct(coeffs, wavelet="db4", length=n)
    denoised = wavelet_denoise(noisy, wavelet="db4", level=4)
    cwt_coeffs, frequencies = cwt_transform(noisy, scales=np.arange(1, 65))
    print("DWT reconstruction RMSE:", reconstruction_rmse(noisy, reconstructed))
    print("Noisy SNR (dB):", signal_to_noise_ratio_db(clean, noisy))
    print("Denoised SNR (dB):", signal_to_noise_ratio_db(clean, denoised))
    print("Multiresolution energies:", multiresolution_energy(coeffs))
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)
    axes[0].plot(t, clean, label="clean reference")
    axes[0].plot(t, noisy, alpha=0.5, label="noisy observation")
    axes[0].legend()
    axes[0].set_title("Synthetic non-stationary signal")
    axes[1].plot(t, noisy, alpha=0.45, label="noisy")
    axes[1].plot(t, denoised, label="DWT soft-threshold estimate")
    axes[1].legend()
    axes[1].set_title("Wavelet denoising")
    axes[2].imshow(np.abs(cwt_coeffs), aspect="auto", origin="lower")
    axes[2].set_title("CWT coefficient magnitude")
    axes[2].set_xlabel("Sample")
    fig.savefig(output / "wavelet_analysis.png", dpi=150)
    print(f"Saved figure to {output / 'wavelet_analysis.png'}")


if __name__ == "__main__":
    main()
