# %% [markdown]
# ---
# ## 4. EEMD Frequency Decomposition
#
# Before running Multi-Frequency analyses, we decompose each series into **Intrinsic Mode Functions (IMFs)** via Ensemble Empirical Mode Decomposition (EEMD; Wu & Huang, 2009). Each IMF captures oscillations at a distinct time scale:
#
# - **IMF₁–IMF₂**: High-frequency / short-term fluctuations (monthly shocks)
# - **IMF₃**: Medium-frequency / business-cycle dynamics
# - **IMF₄+**: Low-frequency / long-term structural trends

# %%
# ── EEMD Decomposition ──────────────────────────────────────────────
n_imfs_target = 4
print("Decomposing series via EEMD (this may take a moment)...")

dec_co2 = eemd_decompose(df['CO2'].values, n_imfs=n_imfs_target,
                          noise_width=0.05, n_trials=100)
dec_energy = eemd_decompose(df['Energy'].values, n_imfs=n_imfs_target,
                             noise_width=0.05, n_trials=100)
dec_gdp = eemd_decompose(df['GDP'].values, n_imfs=n_imfs_target,
                          noise_width=0.05, n_trials=100)

print(f"[OK] Decomposed into {dec_co2['n_imfs']} IMFs + residual")

# %%
# ── Figure 7: EEMD Decomposition of CO₂ ─────────────────────────────
n_panels = dec_co2['n_imfs'] + 2  # original + IMFs + residual
fig, axes = plt.subplots(n_panels, 1, figsize=(13, 2.8 * n_panels), sharex=True)
fig.suptitle('Figure 7: EEMD Decomposition of CO₂ Emissions',
             fontsize=14, fontweight='bold', color=COLORS['primary'], y=1.005)

# Original
axes[0].plot(df.index, df['CO2'].values, color=COLORS['primary'], linewidth=1.2)
axes[0].set_ylabel('Original', fontweight='bold', fontsize=10)
axes[0].set_title('Original Series', fontsize=10, fontweight='bold', color=COLORS['primary'])

imf_colors = ['#C53030', '#B7791F', '#276749', '#6B46C1', '#2C7A7B']
freq_labels = ['High Freq (Short-term)', 'Medium-High Freq', 'Medium Freq (Business Cycle)', 'Low Freq (Long-term)']

for i in range(dec_co2['n_imfs']):
    ax = axes[i + 1]
    c = imf_colors[i % len(imf_colors)]
    ax.plot(df.index, dec_co2['imfs'][i], color=c, linewidth=1.0, alpha=0.85)
    ax.axhline(0, color='#ddd', linewidth=0.5)
    lbl = freq_labels[i] if i < len(freq_labels) else ''
    ax.set_ylabel(f'IMF{i+1}', fontweight='bold', fontsize=10)
    ax.set_title(f'IMF{i+1} — {lbl}', fontsize=9.5, fontweight='bold', color=c)

# Residual
axes[-1].plot(df.index, dec_co2['residual'], color=COLORS['accent'],
              linewidth=1.5)
axes[-1].set_ylabel('Trend', fontweight='bold', fontsize=10)
axes[-1].set_title('Residual Trend', fontsize=10, fontweight='bold', color=COLORS['accent'])

plt.tight_layout()
plt.show()

# %%
# ── Table 8: IMF Statistics ──────────────────────────────────────────
imf_stats_rows = []
for var_name, dec in [('CO₂', dec_co2), ('Energy', dec_energy), ('GDP', dec_gdp)]:
    for i in range(dec['n_imfs']):
        imf = dec['imfs'][i]
        # Estimate period via zero crossings
        crossings = np.where(np.diff(np.sign(imf)))[0]
        avg_period = 2 * len(imf) / max(len(crossings), 1)
        imf_stats_rows.append({
            'Variable': var_name,
            'Component': f'IMF{i+1}',
            'Mean': f'{np.mean(imf):.4f}',
            'Std. Dev.': f'{np.std(imf):.4f}',
            'Variance %': f'{(np.var(imf) / np.var(dec["imfs"].sum(axis=0) + dec["residual"])) * 100:.1f}%',
            'Avg Period': f'{avg_period:.1f} months',
        })
    # Residual
    imf_stats_rows.append({
        'Variable': var_name,
        'Component': 'Trend',
        'Mean': f'{np.mean(dec["residual"]):.4f}',
        'Std. Dev.': f'{np.std(dec["residual"]):.4f}',
        'Variance %': f'{(np.var(dec["residual"]) / np.var(dec["imfs"].sum(axis=0) + dec["residual"])) * 100:.1f}%',
        'Avg Period': '—',
    })

imf_stats_df = pd.DataFrame(imf_stats_rows)
display(HTML(styled_table(
    imf_stats_df,
    title='Table 8: EEMD Decomposition Statistics',
    caption='Variance % indicates the fraction of total variance explained by each component. Period estimated via zero-crossing method.'
)))
