# %% [markdown]
# ---
# ## 7. Uncertain Quantile Autoregressive Model (UQAR)
#
# Following **Shi & Sheng (2025, *Communications in Statistics*)**, the UQAR model handles **imprecise/interval-valued observations** using Liu's uncertainty theory. Instead of precise values, each observation is represented as an interval $\mathcal{L}(a_t, b_t)$ with a linear uncertainty distribution.
#
# The model:
# $$X_t = c_{s,0} + \sum_{i=1}^{k} c_{s,i}\, X_{t-i} + \varepsilon_{s,t}$$
#
# where $s \in (0,1)$ is the uncertainty quantile, and residuals follow a normal uncertain distribution $\mathcal{N}(\hat{e}_s, \hat{\sigma}_s)$.
#
# Key features:
# - **Order selection** via cross-validation (Average Training Error)
# - **Hypothesis testing** under uncertainty theory
# - **Forecasting** with confidence intervals
#
# We apply UQAR to GDP data, treating each observation as having a ±1.5% measurement uncertainty band.

# %%
# ── 7.1 Prepare interval-valued data ────────────────────────────────
print("=" * 60)
print("  Uncertain QAR Analysis: GDP with Measurement Uncertainty")
print("=" * 60)

# Use quarterly GDP (every 3rd obs) for faster computation
gdp_quarterly = df['GDP'].values[::3]
n_uqar = min(len(gdp_quarterly), 80)  # Use manageable sample
gdp_q = gdp_quarterly[:n_uqar]

# Construct intervals: ±1.5% uncertainty band
uncertainty_pct = 0.015
gdp_intervals = [(val * (1 - uncertainty_pct), val * (1 + uncertainty_pct))
                  for val in gdp_q]

print(f"Sample size: {n_uqar} quarterly observations")
print(f"Uncertainty band: ±{uncertainty_pct*100:.1f}%")
print(f"Example interval: ({gdp_intervals[0][0]:.2f}, {gdp_intervals[0][1]:.2f})")

# %%
# ── Figure 14: Interval-Valued GDP Series ────────────────────────────
fig, ax = plt.subplots(figsize=(12, 4.5))

t = np.arange(n_uqar)
lowers = [iv[0] for iv in gdp_intervals]
uppers = [iv[1] for iv in gdp_intervals]
mids = [(iv[0] + iv[1]) / 2 for iv in gdp_intervals]

ax.fill_between(t, lowers, uppers, alpha=0.2, color=COLORS['accent'],
                label='Uncertainty band (±1.5%)')
ax.plot(t, mids, color=COLORS['primary'], linewidth=1.5, label='Midpoint (GDP)')
ax.plot(t, lowers, color=COLORS['accent'], linewidth=0.5, alpha=0.5, linestyle='--')
ax.plot(t, uppers, color=COLORS['accent'], linewidth=0.5, alpha=0.5, linestyle='--')

ax.set_xlabel('Quarter', fontweight='bold')
ax.set_ylabel('GDP (Billions, 2017$)', fontweight='bold')
ax.set_title('Figure 14: Interval-Valued GDP Series with Measurement Uncertainty',
             fontweight='bold', color=COLORS['primary'], fontsize=13, pad=10)
ax.legend(fontsize=9, loc='upper left', framealpha=0.95)
plt.tight_layout()
plt.show()

# %%
# ── 7.2 Fit Uncertain QAR Model ─────────────────────────────────────
uqar = UncertainQAR(
    order=None,         # auto-select via CV
    max_order=4,
    quantiles=[0.1, 0.3, 0.5, 0.7, 0.9],
    sig_level=0.05,
    n_integration=50    # reduced for speed
)

print("\nFitting Uncertain QAR model...")
uqar.fit(gdp_intervals, verbose=True)

# %%
# ── Table 13: UQAR Model Summary ────────────────────────────────────
uqar_summ = uqar.summary()

# Format for display
uqar_display = uqar_summ.copy()
for col in uqar_display.columns:
    if col in ('Quantile (s)', 'Order (k)', 'H0 Test'):
        continue
    if 'c_s' in col:
        uqar_display[col] = uqar_display[col].map(lambda x: f'{x:.4f}')
    elif col in ('e_hat_s', 'sigma_hat_s', 'STE', 'Forecast', 'CI Lower', 'CI Upper'):
        uqar_display[col] = uqar_display[col].map(lambda x: f'{x:.4f}')
    elif col == 'Quantile (s)':
        uqar_display[col] = uqar_display[col].map(lambda x: f'{x:.1f}')

display(HTML(styled_table(
    uqar_display,
    title=f'Table 13: Uncertain QAR Model Summary — GDP (Order k = {uqar.order})',
    caption=f'Optimal quantile s* = {uqar.optimal_quantile():.1f} (minimizes STE among models passing H₀). Shi & Sheng (2025).'
)))

# %%
# ── Table 14: UQAR Coefficient Comparison ───────────────────────────
coef_rows = []
for s, res in uqar.results_.items():
    row = {'Quantile (s)': f'{s:.1f}'}
    for i, c in enumerate(res.coefficients):
        row[f'c_{{s,{i}}}'] = f'{c:.4f}'
    row['H₀ Test'] = '✓ Pass' if res.hypothesis_passed else '✗ Reject'
    row['STE'] = f'{res.ste:.4f}'
    coef_rows.append(row)

coef_df = pd.DataFrame(coef_rows)
display(HTML(styled_table(
    coef_df,
    title='Table 14: UQAR Coefficient Estimates Across Uncertainty Quantiles',
    caption=f'c_{{s,0}} = intercept, c_{{s,i}} = lag-i coefficient. Order k = {uqar.order}. Best model: s* = {uqar.optimal_quantile():.1f}.'
)))

# %%
# ── Figure 15: UQAR Forecasts with Confidence Intervals ─────────────
fig, ax = plt.subplots(figsize=(12, 5.5))

# Plot observed midpoints
ax.plot(t, mids, color=COLORS['primary'], linewidth=1.5, alpha=0.7,
        label='Observed GDP (midpoints)')
ax.fill_between(t, lowers, uppers, alpha=0.08, color=COLORS['accent'])

# Forecast points
results = uqar.results_
quantiles_s = sorted(results.keys())
q_colors = plt.cm.RdYlBu(np.linspace(0.15, 0.85, len(quantiles_s)))

t_fc_base = n_uqar + 0.5
for i, s in enumerate(quantiles_s):
    res = results[s]
    fc = res.forecast
    lo, hi = res.confidence_interval
    passed = res.hypothesis_passed

    marker = 'D' if passed else 'X'
    ms = 10 if passed else 9
    label = f's = {s:.1f}' + (' ✓' if passed else ' ✗')

    ax.errorbar(t_fc_base + i * 0.8, fc,
                yerr=[[fc - lo], [hi - fc]],
                fmt=marker, color=q_colors[i], capsize=6,
                markersize=ms, label=label, linewidth=2,
                markeredgecolor='white', markeredgewidth=0.8)

# Highlight optimal
optimal_s = uqar.optimal_quantile()
optimal_fc = results[optimal_s].forecast
ax.axhline(optimal_fc, color=COLORS['success'], linestyle='--',
           linewidth=1.2, alpha=0.6,
           label=f'Optimal forecast (s* = {optimal_s:.1f})')

ax.set_xlabel('Quarter', fontweight='bold')
ax.set_ylabel('GDP (Billions, 2017$)', fontweight='bold')
ax.set_title('Figure 15: Uncertain QAR Multi-Quantile Forecasts with 95% CIs',
             fontweight='bold', color=COLORS['primary'], fontsize=13, pad=10)
ax.legend(fontsize=8.5, loc='upper left', framealpha=0.95, ncol=2)
plt.tight_layout()
plt.show()

# %%
# ── Figure 16: UQAR Residual Analysis ───────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle('Figure 16: UQAR Residual Analysis',
             fontsize=13, fontweight='bold', color=COLORS['primary'], y=1.06)

# Panel (a): STE by quantile
ax = axes[0]
stes = [results[s].ste for s in quantiles_s]
bar_colors = [COLORS['success'] if results[s].hypothesis_passed else COLORS['warm']
              for s in quantiles_s]
bars = ax.bar([f'{s:.1f}' for s in quantiles_s], stes, color=bar_colors,
              edgecolor='white', linewidth=0.8, alpha=0.85)
ax.set_xlabel('Quantile (s)', fontweight='bold')
ax.set_ylabel('STE', fontweight='bold')
ax.set_title('(a) Summation of Test Errors', fontweight='bold', fontsize=11)

# Annotate optimal
opt_idx = quantiles_s.index(optimal_s)
ax.annotate('Optimal', xy=(opt_idx, stes[opt_idx]),
            xytext=(opt_idx, stes[opt_idx] * 1.15),
            ha='center', fontsize=8, fontweight='bold', color=COLORS['success'],
            arrowprops=dict(arrowstyle='->', color=COLORS['success']))

# Panel (b): Residual mean & std
ax = axes[1]
e_hats = [results[s].residual_mean for s in quantiles_s]
sigma_hats = [results[s].residual_std for s in quantiles_s]
x_pos = np.arange(len(quantiles_s))
w = 0.35
ax.bar(x_pos - w/2, e_hats, w, label='ê_s (mean)', color=COLORS['accent'],
       edgecolor='white', alpha=0.85)
ax.bar(x_pos + w/2, sigma_hats, w, label='σ̂_s (std)', color=COLORS['amber'],
       edgecolor='white', alpha=0.85)
ax.set_xticks(x_pos)
ax.set_xticklabels([f'{s:.1f}' for s in quantiles_s])
ax.set_xlabel('Quantile (s)', fontweight='bold')
ax.set_ylabel('Value', fontweight='bold')
ax.set_title('(b) Residual Distribution Parameters', fontweight='bold', fontsize=11)
ax.legend(fontsize=8)

# Panel (c): Forecast comparison
ax = axes[2]
forecasts = [results[s].forecast for s in quantiles_s]
ci_widths = [results[s].confidence_interval[1] - results[s].confidence_interval[0]
             for s in quantiles_s]
ax.bar([f'{s:.1f}' for s in quantiles_s], forecasts, color=COLORS['primary'],
       edgecolor='white', alpha=0.85)
ax.errorbar([f'{s:.1f}' for s in quantiles_s], forecasts,
            yerr=[w/2 for w in ci_widths], fmt='none',
            color=COLORS['warm'], capsize=5, linewidth=1.5)
ax.set_xlabel('Quantile (s)', fontweight='bold')
ax.set_ylabel('Forecast X_{n+1}', fontweight='bold')
ax.set_title('(c) Point Forecasts with 95% CIs', fontweight='bold', fontsize=11)

plt.tight_layout()
plt.show()
