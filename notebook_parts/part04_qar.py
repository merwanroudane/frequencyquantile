# %% [markdown]
# ---
# ## 3. Quantile Autoregressive Modeling (QAR)
#
# The QAR model (Li, Li & Tsai, 2015) generalises classical AR models to the quantile framework:
#
# $$Q_\tau(y_t \mid \mathcal{F}_{t-1}) = \varphi_0(\tau) + \sum_{j=1}^{p} \varphi_j(\tau)\, y_{t-j}$$
#
# This allows coefficients to **vary across quantiles**, capturing asymmetric dynamics. We follow the **modified three-stage Box-Jenkins procedure**:
#
# 1. **Identification** via Quantile PACF (QPACF)
# 2. **Estimation** via quantile regression
# 3. **Diagnostic checking** via backward elimination and the quantile Box-Pierce test $Q_{BP}(K)$

# %%
# ── 3.1 QPACF Identification ────────────────────────────────────────
co2_diff = df['CO2'].diff().dropna().values

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle('Figure 4: Quantile PACF of ΔCO₂ — Model Identification',
             fontsize=13, fontweight='bold', color=COLORS['primary'], y=1.04)

target_taus = [0.10, 0.50, 0.90]
tau_colors = [COLORS['warm'], COLORS['primary'], COLORS['success']]

for i, (tau, color) in enumerate(zip(target_taus, tau_colors)):
    ax = axes[i]
    pacf = qpacf(co2_diff, tau=tau, max_lag=12)

    lags = pacf['lag']
    vals = pacf['qpacf']
    ci_lo = pacf['ci_lower']
    ci_hi = pacf['ci_upper']

    ax.fill_between(lags, ci_lo, ci_hi, alpha=0.12, color=color)
    ax.axhline(0, color='#bbb', linewidth=0.8)

    for j, (lag, val) in enumerate(zip(lags, vals)):
        is_sig = abs(val) > abs(ci_hi[j])
        lw = 2.5 if is_sig else 1.0
        alpha = 1.0 if is_sig else 0.4
        c = color if is_sig else '#aaa'
        ax.vlines(lag, 0, val, colors=c, linewidth=lw, alpha=alpha)
        marker = 'D' if is_sig else 'o'
        ms = 7 if is_sig else 4
        ax.plot(lag, val, marker, color=c, markersize=ms, alpha=alpha,
                markeredgecolor='white', markeredgewidth=0.5)

    ax.set_title(f'τ = {tau:.2f}', fontweight='bold', fontsize=11, color=color)
    ax.set_xlabel('Lag')
    ax.set_ylabel('QPACF' if i == 0 else '')
    ax.set_xticks(range(1, 13))

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 3.2 Three-Stage QAR Estimation
#
# We apply the automated three-stage procedure at three representative quantiles: the lower tail (τ = 0.10), median (τ = 0.50), and upper tail (τ = 0.90).

# %%
# ── Run three-stage procedure at multiple quantiles ──────────────────
qar_taus = [0.10, 0.25, 0.50, 0.75, 0.90]
qar_models = {}

for tau in qar_taus:
    print(f"\n{'─' * 60}")
    print(f"  QAR Three-Stage Procedure: τ = {tau:.2f}")
    print(f"{'─' * 60}")
    qar_models[tau] = three_stage_procedure(co2_diff, tau=tau, K=12, verbose=True)

# %%
# ── Table 6: QAR Estimation Results ──────────────────────────────────
qar_rows = []
for tau, model in qar_models.items():
    summ = model.summary()
    for _, row in summ.iterrows():
        sig = row['Sig']
        qar_rows.append({
            'τ': f'{tau:.2f}',
            'Variable': row['Variable'],
            'Coefficient': f'{row["Coef"]:.4f}',
            'Std. Error': f'{row["Std.Err"]:.4f}' if not pd.isna(row['Std.Err']) else '—',
            'z-statistic': f'{row["z-stat"]:.3f}' if not pd.isna(row['z-stat']) else '—',
            'p-value': (f'{row["P>|z|"]:.4f}{sig}' if not pd.isna(row['P>|z|']) else '—'),
        })

qar_summary_df = pd.DataFrame(qar_rows)
display(HTML(styled_table(
    qar_summary_df,
    title='Table 6: QAR Model Estimation Results for ΔCO₂',
    caption='*** p<0.01, ** p<0.05, * p<0.10. Lag selection via modified Box-Jenkins three-stage procedure (Li, Li & Tsai, 2015).'
)))

# %%
# ── Table 7: QAR Diagnostic Tests ───────────────────────────────────
diag_rows = []
for tau, model in qar_models.items():
    if model.residuals is not None and len(model.lags) > 0:
        bp = qbp_test(model.residuals, tau, K=12, p=len(model.lags))
        sig = '***' if bp['p_value'] < 0.01 else ('**' if bp['p_value'] < 0.05 else ('*' if bp['p_value'] < 0.10 else ''))
        diag_rows.append({
            'τ': f'{tau:.2f}',
            'Selected Lags': str(model.lags),
            'n': str(model.n_obs),
            'Q_BP(12)': f'{bp["Q_BP"]:.3f}',
            'd.f.': str(bp['df']),
            'p-value': f'{bp["p_value"]:.4f}{sig}',
            'Adequate': '✓ Yes' if bp['p_value'] >= 0.05 else '✗ No',
        })

diag_df = pd.DataFrame(diag_rows)
display(HTML(styled_table(
    diag_df,
    title='Table 7: Quantile Box-Pierce Diagnostic Tests — Q_BP(12)',
    caption='*** p<0.01, ** p<0.05, * p<0.10. Null: residuals are iid. Model is adequate if we fail to reject H₀.'
)))

# %%
# ── Figure 5: QAR Coefficient Functions φ(τ) ────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))

all_lags = set()
for m in qar_models.values():
    all_lags.update(m.lags)
all_lags = sorted(all_lags)

# If no lags were selected by backward elimination, plot the intercept instead
if len(all_lags) == 0:
    all_lags = [0]

lag_colors = plt.cm.Set2(np.linspace(0, 1, max(len(all_lags), 1)))
taus_plot = sorted(qar_models.keys())

for i, lag in enumerate(all_lags):
    coefs = []
    coefs_se = []
    for tau in taus_plot:
        m = qar_models[tau]
        if lag == 0:
            coefs.append(m.intercept)
            coefs_se.append(m.se.get(0, 0.0))
        else:
            coefs.append(m.coefficients.get(lag, 0.0))
            coefs_se.append(m.se.get(lag, 0.0))
    coefs = np.array(coefs)
    coefs_se = np.array(coefs_se)

    label_str = 'Intercept φ₀(τ)' if lag == 0 else f'φ(y$_{{t-{lag}}}$)'
    ax.plot(taus_plot, coefs, 'o-', color=lag_colors[i], linewidth=2.2,
            markersize=6, label=label_str, zorder=3)
    ax.fill_between(taus_plot, coefs - 1.96*coefs_se, coefs + 1.96*coefs_se,
                    alpha=0.1, color=lag_colors[i])

ax.axhline(0, color='#bbb', linewidth=0.8, linestyle='--')
ax.set_xlabel('Quantile (τ)', fontweight='bold')
ax.set_ylabel('Coefficient φ(τ)', fontweight='bold')
ax.set_title('Figure 5: QAR Coefficient Functions for ΔCO₂',
             fontweight='bold', color=COLORS['primary'], pad=12)
ax.legend(fontsize=9, loc='best', framealpha=0.9)
plt.tight_layout()
plt.show()

# %%
# ── Figure 6: QACF of Residuals ─────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
fig.suptitle('Figure 6: QACF of QAR Residuals — Diagnostic Check',
             fontsize=13, fontweight='bold', color=COLORS['primary'], y=1.06)

for i, (tau, color) in enumerate(zip([0.10, 0.50, 0.90], tau_colors)):
    ax = axes[i]
    model = qar_models[tau]
    if model.residuals is not None:
        acf_res = qacf(model.residuals, tau=tau, max_lag=12)
        lags_a = acf_res['lag']
        vals_a = acf_res['qacf']
        ci_hi_a = acf_res['ci_upper']

        ax.fill_between(lags_a, acf_res['ci_lower'], ci_hi_a, alpha=0.1, color=color)
        ax.axhline(0, color='#bbb', linewidth=0.8)
        for j, (l, v) in enumerate(zip(lags_a, vals_a)):
            c = COLORS['warm'] if abs(v) > abs(ci_hi_a[j]) else '#bbb'
            ax.vlines(l, 0, v, colors=c, linewidth=1.5)
            ax.plot(l, v, 'o', color=c, markersize=4)

    ax.set_title(f'τ = {tau:.2f}', fontweight='bold', color=color, fontsize=11)
    ax.set_xlabel('Lag')
    ax.set_ylabel('QACF' if i == 0 else '')
    ax.set_xticks(range(1, 13))

plt.tight_layout()
plt.show()
