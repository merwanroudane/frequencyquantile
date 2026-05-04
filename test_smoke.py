"""Smoke test for the frequencyquantile library."""
import numpy as np


def main():
    np.random.seed(42)
    import frequencyquantile as fq

    print(f"frequencyquantile v{fq.__version__} by {fq.__author__}")
    print(f"Email: {fq.__email__}")
    print()

    # 1. Test QCOR
    y = np.random.randn(200)
    x = 0.5 * y + np.random.randn(200) * 0.5
    r = fq.sample_qcor(y, x, tau=0.25)
    print(f"[1] QCOR(tau=0.25) = {r['qcor']:.4f}, p={r['p_value']:.4f}")

    # 2. Test QPACF
    ts = np.cumsum(np.random.randn(300))
    pacf = fq.qpacf(ts, tau=0.5, max_lag=5)
    print(f"[2] QPACF lags: {pacf['lag'].tolist()}, vals: {[round(float(v), 3) for v in pacf['qpacf']]}")

    # 3. Test QAR
    model = fq.QARModel(tau=0.5)
    model.fit(ts, max_lag=2)
    print(f"[3] QAR(2) intercept={model.intercept:.4f}, coefs={dict((k, round(float(v), 4)) for k, v in model.coefficients.items())}")

    # 4. Test Box-Pierce
    bp = fq.qbp_test(model.residuals, tau=0.5, K=6, p=2)
    print(f"[4] Q_BP(6)={bp['Q_BP']:.3f}, p={bp['p_value']:.4f}")

    # 5. Test three-stage procedure
    print("\n[5] Three-Stage Procedure:")
    final = fq.three_stage_procedure(ts, tau=0.5, K=8, verbose=True)

    # 6. Test EEMD
    dec = fq.eemd_decompose(ts, n_imfs=3)
    print(f"\n[6] EEMD: {dec['n_imfs']} IMFs, shape: {dec['imfs'].shape}")

    # 7. Test MFQR
    print("\n[7] MFQR:")
    y2 = np.cumsum(np.random.randn(200))
    x2 = np.cumsum(np.random.randn(200))
    mfqr = fq.MFQR(n_imfs=3, quantiles=[0.25, 0.50, 0.75])
    mfqr.fit(y2, x2, y_name="GDP", x_name="Energy")
    cm = mfqr.coefficient_matrix()
    print(f"    Coeff matrix: {cm.shape[0]} quantiles x {cm.shape[1]} frequencies")

    # 8. Test MFQGC
    print("\n[8] MFQGC:")
    mfqgc = fq.MFQGC(n_imfs=3, quantiles=[0.25, 0.50, 0.75], max_lag=3)
    mfqgc.fit(y2, x2, y_name="CO2", x_name="REG")
    pm = mfqgc.pvalue_matrix()
    print(f"    P-value matrix: {pm.shape[0]} quantiles x {pm.shape[1]} frequencies")

    # 9. Test Tables
    print("\n[9] Summary Tables:")
    tbl = fq.FrequencyQuantileTable(fmt="simple")
    tbl.qar_summary(final, show=True)

    # 10. Test Uncertain QAR
    print("\n[10] Uncertain QAR:")
    data = [(v - 0.05, v + 0.05) for v in ts[:20]]
    uqar = fq.UncertainQAR(order=2, quantiles=[0.3, 0.5, 0.7])
    uqar.fit(data, verbose=True)
    opt = uqar.optimal_quantile()
    print(f"    Optimal quantile: {opt}")
    tbl.uncertain_qar_summary(uqar, show=True)

    print("\n" + "=" * 50)
    print("  ALL 10 TESTS PASSED!")
    print("=" * 50)


if __name__ == "__main__":
    main()
