# Wavelet Financial Signal Analysis

A reproducible research project exploring discrete and continuous wavelet transforms for financial time-series signals.

## Research questions
1. How do DWT and CWT represent non-stationary return signals?
2. How does soft-threshold denoising affect signal-to-noise ratio and reconstruction error?
3. How do approximation and detail scales differ?

## Methods
- DWT with PyWavelets wavedec / waverec and explicit boundary handling.
- CWT scalograms using the Morlet wavelet.
- Soft-threshold denoising using a robust MAD noise estimate.
- Reconstruction RMSE and SNR diagnostics.
- Synthetic signals with known components for reproducible experiments.

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_demo.py
pytest -q
```

## Layout
- src/wavelet_tools.py: DWT, IDWT, CWT, denoising and metrics.
- scripts/run_demo.py: reproducible synthetic experiment.
- notebooks/wavelet_signal_analysis.ipynb: guided walkthrough.
- tests/: numerical and shape validation.

## Interpretation and limitations
Wavelet transforms are signal-analysis tools, not proof of predictive edge. Financial returns are noisy, non-stationary and heavy-tailed. This project uses synthetic data for controlled method validation. Any market-data extension should use point-in-time data, chronological validation and explicit transaction costs. Denoising can remove meaningful information as well as noise.

The demo uses a fixed random seed. Results are descriptive signal-processing diagnostics, not investment recommendations.
