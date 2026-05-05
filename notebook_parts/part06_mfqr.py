# %% [markdown]
# ---
# ## 5. Multi-Frequency Quantile Regression (MFQR)
#
# Following **Adebayo (2026, *Applied Economics*)**, MFQR combines EEMD decomposition with quantile regression to examine how the effect of a predictor on a response variable varies across:
# - **Quantiles** of the conditional distribution (tail vs. centre)
# - **Frequency levels** (short-term shocks vs. long-term structural trends)
#
# The three-step procedure:
# 1. Decompose both $Y$ and $X$ into $K$ IMFs via EEMD
# 2. For each frequency level $k$ and quantile $\tau$, estimate: $\text{IMF}_k^Y = \beta_0(\tau) + \beta_1(\tau)\,\text{IMF}_k^X + \varepsilon$
# 3. Collect and compare coefficients across the frequency–quantile spectrum

# %%
# ── 5.1 MFQR: Energy → CO₂ ──────────────────────────────────────────
print("=" * 60)
print("  MFQR Analysis: Energy Consumption → CO₂ Emissions")
print("=" * 60)

mfqr_eco2 = MFQR(
    n_imfs=4,
    quantiles=[0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
    noise_width=0.05, n_trials=100
)
mfqr_eco2.fit(df['CO2'].values, df['Energy'].values,
              y_name='CO₂', x_name='Energy')
print("[OK] MFQR estimation complete.")

# %%
# ── Table 9: MFQR Results — Energy → CO₂ ────────────────────────────
mfqr_summ = mfqr_eco2.summary()
mfqr_display = mfqr_summ[['Frequency', 'Quantile', 'β(Energy)',
                            'Std.Error', 't-stat', 'p-value', 'Sig']].copy()

for c in ['β(Energy)', 'Std.Error']:
    mfqr_display[c] = mfqr_display[c].map(lambda x: f'{x:.4f}' if not np.isnan(x) else '—')
mfqr_display['t-stat'] = mfqr_display['t-stat'].map(lambda x: f'{x:.3f}' if not np.isnan(x) else '—')
mfqr_display['p-value'] = mfqr_display.apply(
    lambda r: (f'{r["p-value"]:.4f}{r["Sig"]}' if not np.isnan(r['p-value']) else '—'), axis=1)
mfqr_display['Quantile'] = mfqr_display['Quantile'].map(lambda x: f'{x:.2f}')
mfqr_display = mfqr_display.drop(columns='Sig')

display(HTML(styled_table(
    mfqr_display,
    title='Table 9: Multi-Frequency Quantile Regression — Energy → CO₂',
    caption='*** p<0.01, ** p<0.05, * p<0.10. β(Energy) is the quantile-specific coefficient at each EEMD frequency level (Adebayo, 2026).'
)))

# %%
# ── Figure 8: MFQR Coefficient Heatmap — Energy → CO₂ ───────────────
coef_mat = mfqr_eco2.coefficient_matrix()
sig_mat = mfqr_eco2.significance_matrix()

fig, ax = plt.subplots(figsize=(8, 7))

# Build annotation
annot_mat = coef_mat.copy().astype(str)
for r in annot_mat.index:
    for c in annot_mat.columns:
        val = coef_mat.loc[r, c]
        try:
            star = sig_mat.loc[r, c] if pd.notna(sig_mat.loc[r, c]) else ''
        except Exception:
            star = ''
        annot_mat.loc[r, c] = f'{val:.3f}{star}'

cmap = sns.diverging_palette(10, 220, as_cmap=True)
sns.heatmap(coef_mat, annot=annot_mat, fmt='', cmap=cmap, center=0,
            linewidths=0.8, linecolor='#E2E8F0', ax=ax,
            cbar_kws={'label': 'Coefficient β₁(τ)', 'shrink': 0.8},
            xticklabels=[f'IMF{c}' for c in coef_mat.columns],
            yticklabels=[f'{q:.2f}' for q in coef_mat.index])

ax.set_xlabel('Frequency Level', fontweight='bold', fontsize=11)
ax.set_ylabel('Quantile (τ)', fontweight='bold', fontsize=11)
ax.set_title('Figure 8: MFQR Coefficient Heatmap — Energy → CO₂\n',
             fontweight='bold', color=COLORS['primary'], fontsize=13)

plt.tight_layout()
plt.show()

# %%
# ── 5.2 MFQR: GDP → CO₂ ────────────────────────────────────────────
print("\n" + "=" * 60)
print("  MFQR Analysis: GDP → CO₂ Emissions")
print("=" * 60)

mfqr_gco2 = MFQR(
    n_imfs=4,
    quantiles=[0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
    noise_width=0.05, n_trials=100
)
mfqr_gco2.fit(df['CO2'].values, df['GDP'].values,
              y_name='CO₂', x_name='GDP')
print("[OK] MFQR estimation complete.")

# %%
# ── Table 10: MFQR Results — GDP → CO₂ ──────────────────────────────
mfqr_summ2 = mfqr_gco2.summary()
mfqr_display2 = mfqr_summ2[['Frequency', 'Quantile', 'β(GDP)',
                              'Std.Error', 't-stat', 'p-value', 'Sig']].copy()

for c in ['β(GDP)', 'Std.Error']:
    mfqr_display2[c] = mfqr_display2[c].map(lambda x: f'{x:.4f}' if not np.isnan(x) else '—')
mfqr_display2['t-stat'] = mfqr_display2['t-stat'].map(lambda x: f'{x:.3f}' if not np.isnan(x) else '—')
mfqr_display2['p-value'] = mfqr_display2.apply(
    lambda r: (f'{r["p-value"]:.4f}{r["Sig"]}' if not np.isnan(r['p-value']) else '—'), axis=1)
mfqr_display2['Quantile'] = mfqr_display2['Quantile'].map(lambda x: f'{x:.2f}')
mfqr_display2 = mfqr_display2.drop(columns='Sig')

display(HTML(styled_table(
    mfqr_display2,
    title='Table 10: Multi-Frequency Quantile Regression — GDP → CO₂',
    caption='*** p<0.01, ** p<0.05, * p<0.10. Coefficients estimated via bootstrap quantile regression at each EEMD level.'
)))

# %%
# ── Figure 9: MFQR Coefficient Heatmap — GDP → CO₂ ──────────────────
coef_mat2 = mfqr_gco2.coefficient_matrix()
sig_mat2 = mfqr_gco2.significance_matrix()

fig, ax = plt.subplots(figsize=(8, 7))

annot_mat2 = coef_mat2.copy().astype(str)
for r in annot_mat2.index:
    for c in annot_mat2.columns:
        val = coef_mat2.loc[r, c]
        try:
            star = sig_mat2.loc[r, c] if pd.notna(sig_mat2.loc[r, c]) else ''
        except Exception:
            star = ''
        annot_mat2.loc[r, c] = f'{val:.3f}{star}'

sns.heatmap(coef_mat2, annot=annot_mat2, fmt='', cmap=cmap, center=0,
            linewidths=0.8, linecolor='#E2E8F0', ax=ax,
            cbar_kws={'label': 'Coefficient β₁(τ)', 'shrink': 0.8},
            xticklabels=[f'IMF{c}' for c in coef_mat2.columns],
            yticklabels=[f'{q:.2f}' for q in coef_mat2.index])

ax.set_xlabel('Frequency Level', fontweight='bold', fontsize=11)
ax.set_ylabel('Quantile (τ)', fontweight='bold', fontsize=11)
ax.set_title('Figure 9: MFQR Coefficient Heatmap — GDP → CO₂\n',
             fontweight='bold', color=COLORS['primary'], fontsize=13)

plt.tight_layout()
plt.show()

# %%
# ── Figure 10: MFQR Coefficient Profiles by Frequency ────────────────
fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
fig.suptitle('Figure 10: MFQR Coefficient Profiles — Energy → CO₂ by Frequency',
             fontsize=13, fontweight='bold', color=COLORS['primary'], y=1.06)

freq_colors_map = [COLORS['warm'], COLORS['amber'], COLORS['success'], COLORS['accent']]
quantiles_plot = mfqr_eco2.quantiles

for k, res in enumerate(mfqr_eco2.results_):
    ax = axes[k]
    coefs = res.coefficients
    ses = res.std_errors
    ci_lo = coefs - 1.96 * ses
    ci_hi = coefs + 1.96 * ses

    ax.fill_between(quantiles_plot, ci_lo, ci_hi, alpha=0.12, color=freq_colors_map[k])
    ax.plot(quantiles_plot, coefs, 'o-', color=freq_colors_map[k],
            linewidth=2, markersize=5)
    ax.axhline(0, color='#bbb', linewidth=0.8, linestyle='--')

    # Mark significant
    for j in range(len(quantiles_plot)):
        if res.p_values[j] < 0.05:
            ax.plot(quantiles_plot[j], coefs[j], 'D', color=freq_colors_map[k],
                    markersize=8, markeredgecolor='white', markeredgewidth=1, zorder=5)

    label = res.frequency_label.split(' (')[0]
    freq_type = res.frequency_label.split(' (')[1].rstrip(')') if '(' in res.frequency_label else ''
    ax.set_title(f'{label}\n({freq_type})', fontsize=10, fontweight='bold',
                 color=freq_colors_map[k])
    ax.set_xlabel('Quantile (τ)', fontsize=9)
    if k == 0:
        ax.set_ylabel('β(Energy)', fontweight='bold')

plt.tight_layout()
plt.show()
