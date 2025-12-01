# optional1.py
# Streamlit app for a simple Bayesian inverse problem in 1D

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional

# ----------------------------------------------------------
# Page configuration
# ----------------------------------------------------------
st.set_page_config(
    page_title="Bayesian Inverse Problem Demo",
    layout="wide",
)

st.title("Bayesian Inverse Problem: 1D Denoising / Deblurring")

# Text + formulas (Markdown + LaTeX)
st.markdown(
    r"""
This app illustrates a simple **Bayesian inverse problem** in 1D.

We assume a linear model

$ y = A x + \varepsilon,\quad \varepsilon \sim \mathcal{N}(0, \sigma^2 I), $

with a Gaussian prior

$ x \sim \mathcal{N}(0, \tau^2 I). $

Given noisy blurred data $y$, we compute the **posterior mean** and an approximate
**credible band** for the true signal $x$. Use the sliders in the sidebar to change
the noise level and prior strength.
"""
)

# ----------------------------------------------------------
# True signal and blur matrix A
# ----------------------------------------------------------
def make_true_signal(n: int = 100) -> np.ndarray:
    """Construct a simple piecewise-constant 1D signal."""
    x = np.zeros(n)
    x[10:30] = 1.0
    x[40:60] = 0.5
    x[70:90] = 1.3
    return x


def make_blur_matrix(n: int = 100, kernel: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Create a simple 1D convolution-like blur matrix A (n x n).
    We use a small symmetric kernel, e.g. [1, 2, 1] / 4.
    """
    if kernel is None:
        kernel = np.array([1.0, 2.0, 1.0]) / 4.0  # simple smoothing kernel
    k = len(kernel)
    A = np.zeros((n, n))
    half = k // 2
    for i in range(n):
        for j in range(k):
            idx = i + j - half
            if 0 <= idx < n:
                A[i, idx] += kernel[j]
    return A


# Global objects (fixed for the whole app)
N = 100
x_true = make_true_signal(N)
A = make_blur_matrix(N)

# ----------------------------------------------------------
# Data generation and posterior computation
# ----------------------------------------------------------
def generate_data(
    x_true: np.ndarray, A: np.ndarray, sigma: float, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """
    Generate data from the forward model:
        y = A x_true + epsilon,   epsilon ~ N(0, sigma^2 I).
    """
    if rng is None:
        rng = np.random.default_rng()
    mean = A @ x_true
    noise = rng.normal(0.0, sigma, size=mean.shape)
    y = mean + noise
    return y


def posterior_gaussian(
    A: np.ndarray, y: np.ndarray, sigma: float, tau: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute posterior mean and diagonal of posterior covariance
    for the linear-Gaussian model:
        y | x ~ N(Ax, sigma^2 I)
        x ~ N(0, tau^2 I)

    Returns:
        mu_post          : posterior mean (1D array of length n)
        diag_Sigma_post : diagonal of posterior covariance (1D array)
    """
    n, m = A.shape  # here m = n
    # Precision matrix: A^T A / sigma^2 + I / tau^2
    AtA = A.T @ A
    precision = AtA / (sigma**2) + np.eye(m) / (tau**2)

    # Right-hand side: A^T y / sigma^2
    rhs = (A.T @ y) / (sigma**2)

    # Solve linear system for posterior mean
    mu_post = np.linalg.solve(precision, rhs)

    # For visualization we only need the diagonal of the covariance:
    # Sigma_post = precision^{-1}
    Sigma_post = np.linalg.inv(precision)
    diag_Sigma_post = np.diag(Sigma_post)

    return mu_post, diag_Sigma_post


# ----------------------------------------------------------
# Plotting function
# ----------------------------------------------------------
def plot_inverse_result(
    x_true: np.ndarray,
    y: np.ndarray,
    mu_post: np.ndarray,
    diag_Sigma_post: np.ndarray,
    num_samples: int = 5,
    title: Optional[str] = None,
):
    """
    Create a matplotlib figure showing:
        - true signal
        - noisy data
        - posterior mean
        - posterior samples
        - approximate 95% credible band (diagonal approximation)
    """
    n = len(x_true)
    grid = np.arange(n)

    std_post = np.sqrt(np.maximum(diag_Sigma_post, 0.0))

    rng = np.random.default_rng()
    samples = []
    for _ in range(num_samples):
        eps = rng.normal(0.0, 1.0, size=n)
        x_sample = mu_post + std_post * eps
        samples.append(x_sample)

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(grid, x_true, "k-", label="true signal")
    ax.plot(grid, y, "o", ms=3, alpha=0.4, label="noisy observation")
    ax.plot(grid, mu_post, "-", color="C0", lw=2, label="posterior mean")

    for s in samples:
        ax.plot(grid, s, color="gray", alpha=0.3, lw=1)

    ax.fill_between(
        grid,
        mu_post - 1.96 * std_post,
        mu_post + 1.96 * std_post,
        color="C0",
        alpha=0.2,
        label="95% credible band (diag)",
    )

    ax.set_xlabel("Index")
    ax.set_ylabel("Signal value")
    if title is not None:
        ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------
# Sidebar controls
# ----------------------------------------------------------
st.sidebar.header("Model parameters")

sigma = st.sidebar.slider(
    label="Noise standard deviation σ",
    min_value=0.01,
    max_value=1.0,
    value=0.2,
    step=0.01,
    help="Higher σ means noisier observations.",
)

tau = st.sidebar.slider(
    label="Prior standard deviation τ",
    min_value=0.05,
    max_value=2.0,
    value=0.5,
    step=0.05,
    help="Smaller τ means stronger regularization.",
)

seed = st.sidebar.number_input(
    label="Random seed for data generation",
    min_value=0,
    max_value=10_000,
    value=0,
    step=1,
)

regen = st.sidebar.button("Regenerate noisy data")

# Manage data persistence
if "y" not in st.session_state or regen:
    rng = np.random.default_rng(seed)
    st.session_state.y = generate_data(x_true, A, sigma, rng=rng)

y = st.session_state.y

# ----------------------------------------------------------
# Compute posterior and plot result
# ----------------------------------------------------------
mu_post, diag_Sigma_post = posterior_gaussian(A, y, sigma, tau)

fig = plot_inverse_result(
    x_true,
    y,
    mu_post,
    diag_Sigma_post,
    num_samples=5,
    title=f"Posterior reconstruction (σ = {sigma:.2f}, τ = {tau:.2f})",
)

st.pyplot(fig)

# ----------------------------------------------------------
# Interpretation text
# ----------------------------------------------------------
st.markdown(
    r"""
### Interpretation

- **True signal** (black): the clean 1D structure we aim to recover.  
- **Noisy observation** (dots): blurred and corrupted by noise with standard deviation $\sigma$.  
- **Posterior mean** (blue): the Bayesian reconstruction.  
- **Gray curves**: samples from the posterior distribution.  
- **Shaded area**: approximate 95% credible band.

Increasing **$\sigma$** → wider uncertainty band.  
Decreasing **$\tau$** → stronger prior smoothing, more shrinkage toward zero.
"""
)