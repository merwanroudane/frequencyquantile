# %% [markdown]
# ---
# ## 6. Multi-Frequency Quantile Granger Causality (MFQGC)
#
# The MFQGC test (Adebayo, 2026) extends the standard Granger causality framework to operate across both the **quantile** and **frequency** dimensions. The procedure:
#
# 1. Decompose $Y$ and $X$ via EEMD into $K$ frequency levels
# 2. Generate the $\tau$-th quantile series of $Y$ at each level using rolling QAR
# 3. Test whether the decomposed $X$ Granger-causes the quantile series of $Y$
#
# This allows us to answer: _Does Energy Granger-cause CO₂ at the **lower tail** of short-term fluctuations but not at the **median** of long-term trends?_

# %%
# ── 6.1 MFQGC: Energy → CO₂ ────────────────────────────────────────
print("=" * 60)
print("  MFQGC Analysis: Energy → CO₂")
print("=" * 60)

mfqgc_eco2 = MFQGC(
    n_imfs=4,
    quantiles=[0.10, 0.25, 0.50, 0.75, 0.90],
    max_lag=6, noise_width=0.05, n_trials=100
)
mfqgc_eco2.fit(df['CO2'].values, df['Energy'].values,
               y_name='CO₂', x_name='Energy')
print("[OK] MFQGC estimation complete.")

# %%
# ── Table 11: MFQGC Results — Energy → CO₂ ──────────────────────────
gc_summ = mfqgc_eco2.summary()
gc_display = gc_summ[['Frequency', 'Quantile', 'Lag',
                       'F-stat', 'p-value', 'Sig', 'Causal']].copy()

gc_display['Quantile'] = gc_display['Quantile'].map(lambda x: f'{x:.2f}')
gc_display['F-stat'] = gc_display['F-stat'].map(lambda x: f'{x:.3f}' if not np.isnan(x) else '—')
gc_display['p-value'] = gc_display.apply(
    lambda r: (f'{r["p-value"]:.4f}{r["Sig"]}' if not np.isnan(r['p-value']) else '—'), axis=1)
gc_display['Lag'] = gc_display['Lag'].astype(str)
gc_display = gc_display.drop(columns='Sig')

display(HTML(styled_table(
    gc_display,
    title='Table 11: Multi-Frequency Quantile Granger Causality — Energy → CO₂',
    caption='*** p<0.01, ** p<0.05, * p<0.10. H₀: Energy does not Granger-cause CO₂ at quantile τ and frequency level k. Lag selected via AIC.'
)))

# %%
# ── Figure 11: MFQGC Heatmap — Energy → CO₂ ─────────────────────────
pval_mat = mfqgc_eco2.pvalue_matrix()
causal_mat = mfqgc_eco2.causality_matrix()

fig, ax = plt.subplots(figsize=(8, 6))

# Custom annotation
annot_gc = pval_mat.copy().astype(str)
for r in annot_gc.index:
    for c in annot_gc.columns:
        val = pval_mat.loc[r, c]
        try:
            star = causal_mat.loc[r, c] if pd.notna(causal_mat.loc[r, c]) else ''
        except Exception:
            star = ''
        annot_gc.loc[r, c] = f'{val:.3f}{star}'

cmap_pval = sns.light_palette('#C53030', as_cmap=True, reverse=True)
sns.heatmap(pval_mat, annot=annot_gc, fmt='', cmap=cmap_pval,
            vmin=0, vmax=0.15, linewidths=0.8, linecolor='#E2E8F0',
            ax=ax, cbar_kws={'label': 'p-value', 'shrink': 0.8},
            xticklabels=[f'IMF{c}' for c in pval_mat.columns],
            yticklabels=[f'{q:.2f}' for q in pval_mat.index])

ax.set_xlabel('Frequency Level', fontweight='bold', fontsize=11)
ax.set_ylabel('Quantile (τ)', fontweight='bold', fontsize=11)
ax.set_title('Figure 11: MFQGC p-value Heatmap — Energy → CO₂\n',
             fontweight='bold', color=COLORS['primary'], fontsize=13)

plt.tight_layout()
plt.show()

# %%
# ── 6.2 MFQGC: GDP → CO₂ ───────────────────────────────────────────
print("\n" + "=" * 60)
print("  MFQGC Analysis: GDP → CO₂")
print("=" * 60)

mfqgc_gco2 = MFQGC(
    n_imfs=4,
    quantiles=[0.10, 0.25, 0.50, 0.75, 0.90],
    max_lag=6, noise_width=0.05, n_trials=100
)
mfqgc_gco2.fit(df['CO2'].values, df['GDP'].values,
               y_name='CO₂', x_name='GDP')
print("[OK] MFQGC estimation complete.")

# %%
# ── Table 12: MFQGC Results — GDP → CO₂ ─────────────────────────────
gc_summ2 = mfqgc_gco2.summary()
gc_display2 = gc_summ2[['Frequency', 'Quantile', 'Lag',
                         'F-stat', 'p-value', 'Sig', 'Causal']].copy()

gc_display2['Quantile'] = gc_display2['Quantile'].map(lambda x: f'{x:.2f}')
gc_display2['F-stat'] = gc_display2['F-stat'].map(lambda x: f'{x:.3f}' if not np.isnan(x) else '—')
gc_display2['p-value'] = gc_display2.apply(
    lambda r: (f'{r["p-value"]:.4f}{r["Sig"]}' if not np.isnan(r['p-value']) else '—'), axis=1)
gc_display2['Lag'] = gc_display2['Lag'].astype(str)
gc_display2 = gc_display2.drop(columns='Sig')

display(HTML(styled_table(
    gc_display2,
    title='Table 12: Multi-Frequency Quantile Granger Causality — GDP → CO₂',
    caption='*** p<0.01, ** p<0.05, * p<0.10. H₀: GDP does not Granger-cause CO₂. Lag selected via AIC.'
)))

# %%
# ── Figure 12: MFQGC Heatmap — GDP → CO₂ ────────────────────────────
pval_mat2 = mfqgc_gco2.pvalue_matrix()
causal_mat2 = mfqgc_gco2.causality_matrix()

fig, ax = plt.subplots(figsize=(8, 6))

annot_gc2 = pval_mat2.copy().astype(str)
for r in annot_gc2.index:
    for c in annot_gc2.columns:
        val = pval_mat2.loc[r, c]
        try:
            star = causal_mat2.loc[r, c] if pd.notna(causal_mat2.loc[r, c]) else ''
        except Exception:
            star = ''
        annot_gc2.loc[r, c] = f'{val:.3f}{star}'

sns.heatmap(pval_mat2, annot=annot_gc2, fmt='', cmap=cmap_pval,
            vmin=0, vmax=0.15, linewidths=0.8, linecolor='#E2E8F0',
            ax=ax, cbar_kws={'label': 'p-value', 'shrink': 0.8},
            xticklabels=[f'IMF{c}' for c in pval_mat2.columns],
            yticklabels=[f'{q:.2f}' for q in pval_mat2.index])

ax.set_xlabel('Frequency Level', fontweight='bold', fontsize=11)
ax.set_ylabel('Quantile (τ)', fontweight='bold', fontsize=11)
ax.set_title('Figure 12: MFQGC p-value Heatmap — GDP → CO₂\n',
             fontweight='bold', color=COLORS['primary'], fontsize=13)

plt.tight_layout()
plt.show()

# %%
# ── Figure 13: Side-by-side Causality Summary ────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
fig.suptitle('Figure 13: MFQGC Causality Maps — Comparative View',
             fontsize=14, fontweight='bold', color=COLORS['primary'], y=1.03)

# Binary causality maps (reject at 5%)
for ax, pmat, title_str, color in [
    (ax1, pval_mat, 'Energy → CO₂', COLORS['warm']),
    (ax2, pval_mat2, 'GDP → CO₂', COLORS['accent'])
]:
    binary = (pmat < 0.05).astype(float)
    cmap_binary = sns.color_palette(['#FED7D7', '#276749'], as_cmap=True)
    sns.heatmap(binary, annot=pmat.applymap(lambda x: f'{x:.3f}'), fmt='',
                cmap=cmap_binary, vmin=0, vmax=1,
                linewidths=0.8, linecolor='#E2E8F0', ax=ax,
                cbar=False,
                xticklabels=[f'IMF{c}' for c in pmat.columns],
                yticklabels=[f'{q:.2f}' for q in pmat.index])
    ax.set_xlabel('Frequency Level', fontweight='bold')
    ax.set_ylabel('Quantile (τ)', fontweight='bold')
    ax.set_title(title_str, fontweight='bold', color=color, fontsize=12, pad=10)

# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#276749', label='Causal (p < 0.05)'),
                   Patch(facecolor='#FED7D7', label='Not Causal')]
fig.legend(handles=legend_elements, loc='lower center', ncol=2,
           fontsize=10, frameon=True, framealpha=0.95,
           edgecolor='#CBD5E0', bbox_to_anchor=(0.5, -0.02))

plt.tight_layout()
plt.show()
