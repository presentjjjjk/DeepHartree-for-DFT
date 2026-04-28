import argparse
import numpy as np
import matplotlib.pyplot as plt
import os

def load_jcamp_dx(filepath):
    """Project documentation."""
    if not filepath or not os.path.exists(filepath):
        print(f"Warning: Experimental file {filepath} not found.")
        return None, None

    wns = []
    intens = []
    y_units = "UNKNOWN"
    deltax = None

    with open(filepath, 'r', encoding='ascii', errors='ignore') as f:
        in_data = False
        for line in f:
            line = line.strip()
            if not line: continue

            if line.startswith("##YUNITS="):
                y_units = line.split("=")[1].strip().upper()
            elif line.startswith("##DELTAX="):
                deltax = float(line.split("=")[1].strip())
            elif line.startswith("##XYDATA="):
                in_data = True
                continue
            elif line.startswith("##END="):
                in_data = False
                break
            elif in_data:
                parts = line.split()
                if not parts: continue
                x0 = float(parts[0])
                ys = [float(y) for y in parts[1:]]
                for i, y in enumerate(ys):
                    wns.append(x0 + i * (deltax if deltax is not None else 0))
                    intens.append(y)

    if not wns:
        return None, None

    wns = np.array(wns)
    intens = np.array(intens)

    if "TRANSMITTANCE" in y_units:
        intens = -np.log10(np.clip(intens, 1e-4, 1.2))
        intens = np.clip(intens, 0, None)

    return wns, intens

def compute_dacf_wiener_khinchin(dipole_vel):
    """Project documentation."""
    N = len(dipole_vel)
    N_fft = 2 * N
    acf = np.zeros(N)
    for dim in range(3):
        sig = dipole_vel[:, dim]
        sig = sig - np.mean(sig)
        F = np.fft.rfft(sig, n=N_fft)
        P = np.abs(F)**2
        C = np.fft.irfft(P, n=N_fft)[:N]
        acf += C / N
    return acf

def analyze_ir(data_path, dt_fs, max_wn=4000.0, max_lag_ps=4.096):
    """Project documentation."""
    if not os.path.exists(data_path):
        print(f"Error: Data file {data_path} not found.")
        return None, None

    dipoles = np.load(data_path)
    N = len(dipoles)
    dt_s = dt_fs * 1e-15

    dipole_vel = np.gradient(dipoles, dt_s, axis=0)
    acf_vel = compute_dacf_wiener_khinchin(dipole_vel)

    max_lag_steps = int(np.round(max_lag_ps * 1000 / dt_fs))
    max_lag_steps = min(max_lag_steps, N)
    acf_trunc = acf_vel[:max_lag_steps]
    window = 0.5 * (1.0 + np.cos(np.pi * np.arange(max_lag_steps) / max_lag_steps))
    acf_windowed = acf_trunc * window

    # FFT
    N_pad = 2**16
    sym_acf = np.zeros(N_pad)
    sym_acf[0:max_lag_steps] = acf_windowed
    sym_acf[-max_lag_steps+1:] = acf_windowed[1:][::-1]

    intens_raw = np.real(np.fft.fft(sym_acf))
    freqs_Hz = np.fft.fftfreq(N_pad, d=dt_s)

    pos_idx = freqs_Hz >= 0
    wavenumbers = freqs_Hz[pos_idx] / 29979245800.0
    intensity = intens_raw[pos_idx]

    valid_idx = wavenumbers <= max_wn
    return wavenumbers[valid_idx], intensity[valid_idx]

def lorentzian_broadening(freqs, intensities, x_axis, fwhm=15.0):
    """Project documentation."""
    gamma = fwhm / 2.0
    broadened = np.zeros_like(x_axis)
    for f, i in zip(freqs, intensities):
        if f <= 15.0: continue
        broadened += i * (gamma / (np.pi * ((x_axis - f)**2 + gamma**2)))
    return broadened

def plot_results(wn_corr, int_corr, wn_xtb2, int_xtb2, wn_exp, int_exp, qm_freqs, qm_ints, output_path):
    """Project documentation."""
    plt.figure(figsize=(16, 4))

    if wn_exp is not None:
        mask_exp = (wn_exp >= 500) & (wn_exp <= 4000)
        wn_exp_plot = wn_exp[mask_exp]
        int_exp_plot = int_exp[mask_exp]
        int_exp_plot = int_exp_plot - int_exp_plot.min()
        int_exp_norm = int_exp_plot / (int_exp_plot.max() + 1e-12)
        plt.fill_between(wn_exp_plot, int_exp_norm, color='gray', alpha=0.5, label="Experiment (NIST)", linewidth=0)

    if wn_corr is not None:
        mask_corr = (wn_corr >= 500) & (wn_corr <= 4000)
        wn_corr_plot = wn_corr[mask_corr]
        int_corr_plot = int_corr[mask_corr]
        int_corr_plot = int_corr_plot - int_corr_plot.min()
        int_corr_norm = int_corr_plot / (int_corr_plot.max() + 1e-12)
        plt.plot(wn_corr_plot, int_corr_norm, color='red', linewidth=2.5, label="MD(ANI-1ccx+DeepHartree*)")

    if wn_xtb2 is not None:
        mask_xtb2 = (wn_xtb2 >= 500) & (wn_xtb2 <= 4000)
        wn_xtb2_plot = wn_xtb2[mask_xtb2]
        int_xtb2_plot = int_xtb2[mask_xtb2]
        int_xtb2_plot = int_xtb2_plot - int_xtb2_plot.min()
        int_xtb2_norm = int_xtb2_plot / (int_xtb2_plot.max() + 1e-12)
        plt.plot(wn_xtb2_plot, int_xtb2_norm, color='blue', linewidth=2.5, alpha=0.4, label="MD(xTB2)")

    if qm_freqs is not None:
        x_target = wn_corr if wn_corr is not None else (wn_xtb2 if wn_xtb2 is not None else None)
        if x_target is not None:
            qm_curve = lorentzian_broadening(qm_freqs, qm_ints, x_target, fwhm=50.0)
            mask_qm = (x_target >= 500) & (x_target <= 4000)
            qm_curve_plot = qm_curve[mask_qm]
            qm_curve_plot = qm_curve_plot - qm_curve_plot.min()
            plt.plot(x_target[mask_qm], qm_curve_plot / (qm_curve_plot.max() + 1e-12),
                     color='black', linewidth=2.5, linestyle='--', label="QM harmonic (B3LYP/TZVP)")

    plt.title("Ethanol IR Spectrum Comparison", fontsize=16, fontweight='bold')
    plt.xlabel(r"Wavenumber (cm$^{-1}$)", fontsize=14)
    plt.ylabel("Normalized Intensity", fontsize=14)
    plt.xlim(500, 4000)
    plt.ylim(0, 1.2)
    plt.legend(fontsize=10, loc='upper right', frameon=True, facecolor='white', framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Comparison spectrum saved to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None, help="Command-line option.")
    parser.add_argument("--xtb2-data", default=None, help="Command-line option.")
    parser.add_argument("--dt", type=float, default=2.0, help="Command-line option.")
    parser.add_argument("--scale", type=float, default=1, help="Command-line option.")
    parser.add_argument("--exp", default=None, help="Command-line option.")
    parser.add_argument("--qm-data", default=None, help="QM data (.npz)")
    parser.add_argument("--output", default="ir_spectrum_comparison.png", help="Command-line option.")
    args = parser.parse_args()

    wn_corr, int_corr = None, None
    if args.data and os.path.exists(args.data):
        print(f"\nAnalyzing main data: {args.data}")
        wn_corr, int_corr = analyze_ir(args.data, args.dt)
        if wn_corr is not None:
            wn_corr *= args.scale

    wn_xtb2, int_xtb2 = None, None
    if args.xtb2_data and os.path.exists(args.xtb2_data):
        print(f"Analyzing XTB2 data: {args.xtb2_data}")
        wn_xtb2, int_xtb2 = analyze_ir(args.xtb2_data, args.dt)
        if wn_xtb2 is not None:
            wn_xtb2 *= args.scale

    wn_exp, int_exp = (None, None)
    if args.exp:
        wn_exp, int_exp = load_jcamp_dx(args.exp)

    qm_freqs, qm_ints = None, None
    if args.qm_data and os.path.exists(args.qm_data):
        qm_npz = np.load(args.qm_data)
        qm_freqs, qm_ints = qm_npz['freqs'], qm_npz['intensities']

    plot_results(wn_corr, int_corr, wn_xtb2, int_xtb2, wn_exp, int_exp, qm_freqs, qm_ints, args.output)