# %% [markdown]
# ---
# ## 2. Quantile Correlations (QCOR & QPCOR)
#
# Unlike Pearson correlation, which captures only the **mean**-based linear association, quantile correlation (Li, Li & Tsai, 2015) measures the association between the $\tau$-th quantile of $Y$ and a predictor $X$. This reveals **tail-dependent** and **heterogeneous** relationships that are invisible to standard methods.
#
# **Definition (QCOR):**
# $$\text{qcor}_\tau\{Y, X\} = \frac{\text{qcov}_\tau\{Y, X\}}{\sqrt{(\tau - \tau^2)\,\sigma_X^2}}$$
#
# **Definition (QPCOR):** Quantile partial correlation controls for $Z$ when measuring the $\tau$-quantile association between $Y$ and $X$.

# %%
# ── Table 4: Quantile Correlations across the distribution ───────────
taus = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
pairs = [('CO2', 'Energy'), ('CO2', 'GDP'), ('GDP', 'Energy'), ('CPI', 'Energy')]

qcor_rows = []
for y_name, x_name in pairs:
    for tau in taus:
        res = sample_qcor(df[y_name].values, df[x_name].values, tau)
        sig = ''
        if res['p_value'] < 0.01: sig = '***'
        elif res['p_value'] < 0.05: sig = '**'
        elif res['p_value'] < 0.10: sig = '*'
        qcor_rows.append({
            'Pair': f'{y_name}–{x_name}',
            'τ': f'{tau:.2f}',
            'QCOR': f'{res["qcor"]:.4f}',
            'Std. Error': f'{res["se"]:.4f}',
            'z-stat': f'{res["z_stat"]:.3f}',
            'p-value': f'{res["p_value"]:.4f}{sig}',
        })

qcor_df = pd.DataFrame(qcor_rows)
display(HTML(styled_table(
    qcor_df,
    title='Table 4: Quantile Correlations (QCOR) Across Selected Quantiles',
    caption='*** p<0.01, ** p<0.05, * p<0.10. QCOR measures the association between the τ-th quantile of Y and X (Li, Li & Tsai, 2015, JASA).'
)))

# %%
# ── Figure 3: Quantile Correlation Functions ─────────────────────────
fine_taus = np.arange(0.05, 0.96, 0.05)
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
fig.suptitle('Figure 3: Quantile Correlation Functions — QCOR(τ)',
             fontsize=13, fontweight='bold', color=COLORS['primary'], y=1.02)

for idx, (y_name, x_name) in enumerate(pairs):
    ax = axes[idx // 2, idx % 2]
    qcors = []
    ci_lo, ci_hi = [], []
    for tau in fine_taus:
        res = sample_qcor(df[y_name].values, df[x_name].values, tau)
        qcors.append(res['qcor'])
        ci_lo.append(res['qcor'] - 1.96 * res['se'])
        ci_hi.append(res['qcor'] + 1.96 * res['se'])

    pearson_r = df[y_name].corr(df[x_name])

    ax.fill_between(fine_taus, ci_lo, ci_hi, alpha=0.12, color=COLORS['series'][idx])
    ax.plot(fine_taus, qcors, 'o-', color=COLORS['series'][idx],
            linewidth=2, markersize=4, label='QCOR(τ)')
    ax.axhline(pearson_r, color='#888', linestyle='--', linewidth=1,
               label=f'Pearson r = {pearson_r:.3f}')
    ax.axhline(0, color='#ccc', linewidth=0.5)
    ax.set_title(f'{y_name} – {x_name}', fontweight='bold', fontsize=11,
                 color=COLORS['series'][idx])
    ax.set_xlabel('Quantile (τ)')
    ax.set_ylabel('QCOR')
    ax.legend(fontsize=8, loc='best')

plt.tight_layout()
plt.show()

# %%
# ── Table 5: Quantile Partial Correlations (controlling for GDP) ─────
print("Computing Quantile Partial Correlations (CO2–Energy | GDP)...")
qpcor_rows = []
for tau in taus:
    res = sample_qpcor(df['CO2'].values, df['Energy'].values,
                       df['GDP'].values, tau)
    sig = ''
    if res['p_value'] < 0.01: sig = '***'
    elif res['p_value'] < 0.05: sig = '**'
    elif res['p_value'] < 0.10: sig = '*'
    qpcor_rows.append({
        'τ': f'{tau:.2f}',
        'QPCOR(CO₂, Energy | GDP)': f'{res["qpcor"]:.4f}',
        'Std. Error': f'{res["se"]:.4f}',
        'z-stat': f'{res["z_stat"]:.3f}',
        'p-value': f'{res["p_value"]:.4f}{sig}',
    })

qpcor_df = pd.DataFrame(qpcor_rows)
display(HTML(styled_table(
    qpcor_df,
    title='Table 5: Quantile Partial Correlations — CO₂ & Energy (Controlling for GDP)',
    caption='*** p<0.01, ** p<0.05, * p<0.10. QPCOR measures the τ-th quantile association after partialling out GDP (Li, Li & Tsai, 2015).'
)))
