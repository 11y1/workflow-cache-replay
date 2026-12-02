# Published lowpass CPU components

Primary component source: Nicholas Pritchard / ICRAR,
`dlg_lowpass_components` v0.2, https://doi.org/10.5281/zenodo.6999896.
Workflow graphs: https://doi.org/10.5281/zenodo.6999672.
Paper: Pritchard and Wicenec, FGCS 166 (2025) 107684,
https://doi.org/10.1016/j.future.2024.107684.
The component source uses BSD-3-Clause; the full original notice is in LICENSE.

`sciready_cf.active.lowpass` adapts the NumPy pointwise and FFT filter kernels,
signal/noise generation and window formula to a CPU-only local artifact runner.
NumPy `.npy` files replace pickled DALiuGE DROPs. The framework and GPU/FFTW
implementations are not executed or claimed as reproduced. Published FFT
padding (next power of two minus one) and precision casts are preserved; inputs
where that padding would be too short are explicitly rejected. The actual
window formula uses Hamming coefficients 0.54/0.46, as in the archived code.
Generator loops are vectorized while keeping the declared formulas and seeded
RandomState. Data are generated scientific signals, not observational samples.

The archived graph uses four frequencies (440, 800, 1000, 2000), sample rate
5000, cutoff 600, window length 256 and Gaussian noise plus a 1200 Hz sinusoid.
Its signal length is 256; the paper's experiment describes 512. We identify the
requested length explicitly and include both compatibility and scaled cases.

The reuse contract is added by SCI2: the declared method determines the valid
output layout, and the declared precision determines a numerical error bound.
For the canonical full convolution and any FFT padding tail, the maximum
absolute error must be below 1e-10 (double) or 1e-5 (single), multiplied by
max(1, maximum absolute reference output). These are predeclared engineering
tolerances for this experiment, not thresholds claimed by the original paper.
Source identity and declared parameters must also match the public request.
The policy-side check uses SciPy FFT convolution; certificate/reference checks
use NumPy direct convolution with fresh file reads. Shared infrastructure and
the pointwise candidate implementation are disclosed; these are not wholly
independent implementations of every layer.
