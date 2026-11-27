import math
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def steady_state_spectrum(
    probe_detunings: np.ndarray,
    kappa: float,
    gamma: float,
    gamma_phi: float,
    g_vec: np.ndarray,
    delta_vec: np.ndarray,
    drive_amp: float = 0.1,
) -> np.ndarray:
    """
    Linearized / weak-drive cavity transmission/reflection proxy for M emitters
    coupled to a single cavity mode in a rotating frame at probe frequency.
    Each emitter i has cavity-emitter detuning delta_i and coupling g_i.
    Total emitter transverse decoherence rate is gamma_perp = gamma/2 + gamma_phi.
    """
    gamma_perp = 0.5 * gamma + gamma_phi
    # Effective emitter susceptibility sum: chi_e(Delta_p) = sum_i g_i^2 / (i*(Delta_p - delta_i) + gamma_perp)
    # Using cavity frame where cavity detuning is Delta_c = 0 relative to cavity resonance,
    # and probe detuning relative to cavity is dp = omega_p - omega_c.
    dp = probe_detunings[:, None]  # (K, 1)
    denom = gamma_perp + 1j * (dp - delta_vec[None, :])  # (K, M)
    chi_e = np.sum((g_vec[None, :] ** 2) / denom, axis=1)  # (K,)

    # Cavity field amplitude alpha proportional to drive / (kappa/2 + i*dp + i*chi_e)
    cav_denom = 0.5 * kappa + 1j * dp[:, 0] + 1j * chi_e
    alpha = drive_amp / cav_denom
    # Measurable observable: intensity |alpha|^2 (normalized)
    return np.abs(alpha) ** 2


def fit_homogeneous(detunings, y_obs, kappa, gamma, gamma_phi, m_emitters, seed=0):
    rng = np.random.default_rng(seed)
    # Fit single (g0, delta0) replicated across M emitters
    x0 = np.array([rng.uniform(0.2, 2.0), rng.uniform(-2.0, 2.0)])
    bounds = ([1e-3, -10.0], [10.0, 10.0])

    def resid(x):
        g_vec = np.full(m_emitters, x[0])
        d_vec = np.full(m_emitters, x[1])
        pred = steady_state_spectrum(detunings, kappa, gamma, gamma_phi, g_vec, d_vec)
        return pred - y_obs

    res = least_squares(resid, x0, bounds=bounds, max_nfev=300)
    pred = steady_state_spectrum(
        detunings, kappa, gamma, gamma_phi,
        np.full(m_emitters, res.x[0]),
        np.full(m_emitters, res.x[1]),
    )
    mse = float(np.mean((pred - y_obs) ** 2))
    return mse, res.x


def fit_inhomogeneous_regularized(detunings, y_obs, kappa, gamma, gamma_phi, m_emitters, reg_w=1e-4, seed=0):
    rng = np.random.default_rng(seed)
    x0 = np.concatenate([
        rng.uniform(0.3, 1.5, size=m_emitters),
        rng.uniform(-1.5, 1.5, size=m_emitters),
    ])
    lb = np.concatenate([np.full(m_emitters, 1e-3), np.full(m_emitters, -10.0)])
    ub = np.concatenate([np.full(m_emitters, 8.0), np.full(m_emitters, 10.0)])

    def resid(x):
        g_vec = x[:m_emitters]
        d_vec = x[m_emitters:]
        pred = steady_state_spectrum(detunings, kappa, gamma, gamma_phi, g_vec, d_vec)
        # Weak L2 regularization on coupling/detuning spread to test identifiability
        reg = math.sqrt(reg_w) * np.concatenate([g_vec - np.mean(g_vec), d_vec - np.mean(d_vec)])
        return np.concatenate([pred - y_obs, reg])

    res = least_squares(resid, x0, bounds=(lb, ub), max_nfev=400)
    g_hat = res.x[:m_emitters]
    d_hat = res.x[m_emitters:]
    pred = steady_state_spectrum(detunings, kappa, gamma, gamma_phi, g_hat, d_hat)
    mse = float(np.mean((pred - y_obs) ** 2))
    return mse, g_hat, d_hat


def run_experiment():
    detunings = np.linspace(-6.0, 6.0, 120)  # in units of reference rate
    kappa = 1.0
    gamma = 0.2
    gamma_phi = 0.15
    m_emitters = 4

    disorder_scales = np.linspace(0.0, 2.5, 11)  # std of emitter detuning & coupling spread
    noise_levels = [0.002, 0.01, 0.03]
    n_trials = 8

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=150)

    # Panel A: Model MSE vs disorder scale for intermediate noise
    noise_mid = 0.01
    hom_means, hom_stds = [], []
    inh_means, inh_stds = [], []
    g_rms_errs = []

    for sigma in disorder_scales:
        h_mses, i_mses, g_errs = [], [], []
        for t in range(n_trials):
            rng = np.random.default_rng(1000 + int(sigma * 100) * 31 + t)
            g_true = np.clip(1.0 + rng.normal(0.0, 0.25 * sigma, size=m_emitters), 0.05, 5.0)
            d_true = rng.normal(0.0, sigma, size=m_emitters)
            y_clean = steady_state_spectrum(detunings, kappa, gamma, gamma_phi, g_true, d_true)
            y_obs = np.clip(y_clean + rng.normal(0.0, noise_mid, size=len(detunings)), 0.0, None)

            h_mse, _ = fit_homogeneous(detunings, y_obs, kappa, gamma, gamma_phi, m_emitters, seed=t)
            i_mse, g_hat, _ = fit_inhomogeneous_regularized(
                detunings, y_obs, kappa, gamma, gamma_phi, m_emitters, reg_w=1e-4, seed=t
            )
            h_mses.append(h_mse)
            i_mses.append(i_mse)
            # Sort g_hat vs g_true to measure distribution recovery error
            g_errs.append(float(np.sqrt(np.mean((np.sort(g_hat) - np.sort(g_true)) ** 2))))

        hom_means.append(np.mean(h_mses))
        hom_stds.append(np.std(h_mses))
        inh_means.append(np.mean(i_mses))
        inh_stds.append(np.std(i_mses))
        g_rms_errs.append(np.mean(g_errs))

    disorder_scales_arr = np.array(disorder_scales)
    hom_means = np.array(hom_means)
    hom_stds = np.array(hom_stds)
    inh_means = np.array(inh_means)
    inh_stds = np.array(inh_stds)

    ax = axes[0]
    ax.plot(disorder_scales_arr, hom_means, "o-", label="Homogeneous model (MSE)")
    ax.fill_between(disorder_scales_arr, np.maximum(0, hom_means - hom_stds), hom_means + hom_stds, alpha=0.2)
    ax.plot(disorder_scales_arr, inh_means, "s-", label="Inhomogeneous fit (MSE)")
    ax.fill_between(disorder_scales_arr, np.maximum(0, inh_means - inh_stds), inh_means + inh_stds, alpha=0.2)
    ax.set_yscale("log")
    ax.set_xlabel(r"Emitter disorder scale $\sigma_\delta$")
    ax.set_ylabel("Spectral MSE (log scale)")
    ax.set_title(f"Model Fit Error vs. Disorder (M={m_emitters}, noise={noise_mid})")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel B: Parameter recovery error across noise levels
    ax2 = axes[1]
    for nl in noise_levels:
        errs = []
        for sigma in disorder_scales:
            trial_errs = []
            for t in range(n_trials):
                rng = np.random.default_rng(5000 + int(nl * 1e5) + int(sigma * 100) * 17 + t)
                g_true = np.clip(1.0 + rng.normal(0.0, 0.25 * sigma, size=m_emitters), 0.05, 5.0)
                d_true = rng.normal(0.0, sigma, size=m_emitters)
                y_obs = np.clip(
                    steady_state_spectrum(detunings, kappa, gamma, gamma_phi, g_true, d_true)
                    + rng.normal(0.0, nl, size=len(detunings)),
                    0.0,
                    None,
                )
                _, g_hat, _ = fit_inhomogeneous_regularized(
                    detunings, y_obs, kappa, gamma, gamma_phi, m_emitters, reg_w=1e-4, seed=t
                )
                trial_errs.append(float(np.sqrt(np.mean((np.sort(g_hat) - np.sort(g_true)) ** 2))))
            errs.append(np.mean(trial_errs))
        ax2.plot(disorder_scales_arr, errs, "o-", label=f"Meas. noise $\\sigma_y={nl}$")

    ax2.set_xlabel(r"Emitter disorder scale $\sigma_\delta$")
    ax2.set_ylabel(r"Sorted $g_i$ RMSE")
    ax2.set_title("Coupling Identifiability vs. Noise & Disorder")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    sweep_path = OUT_DIR / "identifiability_sweep.png"
    fig.savefig(sweep_path)
    plt.close(fig)

    # Second figure: concrete spectrum comparison at sigma_delta = 1.2
    rng = np.random.default_rng(42)
    g_true = np.clip(1.0 + rng.normal(0.0, 0.3, size=m_emitters), 0.05, 5.0)
    d_true = rng.normal(0.0, 1.2, size=m_emitters)
    y_true = steady_state_spectrum(detunings, kappa, gamma, gamma_phi, g_true, d_true)
    y_obs = np.clip(y_true + rng.normal(0.0, 0.01, size=len(detunings)), 0.0, None)

    _, x_hom = fit_homogeneous(detunings, y_obs, kappa, gamma, gamma_phi, m_emitters, seed=0)
    y_hom = steady_state_spectrum(
        detunings, kappa, gamma, gamma_phi, np.full(m_emitters, x_hom[0]), np.full(m_emitters, x_hom[1])
    )
    _, g_hat, d_hat = fit_inhomogeneous_regularized(
        detunings, y_obs, kappa, gamma, gamma_phi, m_emitters, reg_w=1e-4, seed=0
    )
    y_inh = steady_state_spectrum(detunings, kappa, gamma, gamma_phi, g_hat, d_hat)

    fig2, ax3 = plt.subplots(figsize=(6.8, 4.0), dpi=150)
    ax3.plot(detunings, y_obs, ".", markersize=3.5, alpha=0.65, label="Noisy observation")
    ax3.plot(detunings, y_true, "k-", linewidth=1.6, label="True disordered cavity-QED")
    ax3.plot(detunings, y_inh, "--", linewidth=1.5, label="Inhomogeneous fit")
    ax3.plot(detunings, y_hom, ":", linewidth=1.8, label="Homogeneous fit")
    ax3.set_xlabel(r"Probe detuning $\Delta_p / \kappa$")
    ax3.set_ylabel("Normalized cavity response")
    ax3.set_title(r"Cavity-QED Spectrum Fit at Disorder $\sigma_\delta = 1.2$")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8.5)
    fig2.tight_layout()
    spec_path = OUT_DIR / "spectrum_fit_example.png"
    fig2.savefig(spec_path)
    plt.close(fig2)

    print("Saved plots:")
    print(" -", sweep_path)
    print(" -", spec_path)
    print(f"At sigma_delta=1.2, noise=0.01: Hom MSE={np.mean((y_hom - y_obs)**2):.5f}, Inh MSE={np.mean((y_inh - y_obs)**2):.5f}")


if __name__ == "__main__":
    run_experiment()
