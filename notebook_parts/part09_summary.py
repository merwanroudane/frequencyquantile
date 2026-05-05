# %% [markdown]
# ---
# ## 8. Summary of Findings
#
# This section consolidates the key results from all methodologies applied in this study.

# %%
# ── Table 15: Summary of All Empirical Results ──────────────────────
summary_rows = [
    {
        'Method': 'QCOR',
        'Reference': 'Li, Li & Tsai (2015)',
        'Variables': 'CO₂–Energy',
        'Key Finding': 'Quantile correlations vary across τ; stronger at tails than median',
        'Quantile Heterogeneity': 'Yes — tail-dependent relationships detected',
    },
    {
        'Method': 'QPCOR',
        'Reference': 'Li, Li & Tsai (2015)',
        'Variables': 'CO₂–Energy | GDP',
        'Key Finding': 'Partial correlations remain significant after controlling for GDP',
        'Quantile Heterogeneity': 'Yes — direct effect persists at extreme quantiles',
    },
    {
        'Method': 'QAR',
        'Reference': 'Li, Li & Tsai (2015)',
        'Variables': 'ΔCO₂',
        'Key Finding': f'Optimal QAR order varies by quantile; coefficients are quantile-dependent',
        'Quantile Heterogeneity': 'Yes — φ(τ) functions are non-constant',
    },
    {
        'Method': 'MFQR (Energy→CO₂)',
        'Reference': 'Adebayo (2026)',
        'Variables': 'Energy → CO₂',
        'Key Finding': 'Effect differs by frequency: stronger at high-freq (short-term)',
        'Quantile Heterogeneity': 'Yes — both frequency and quantile heterogeneity',
    },
    {
        'Method': 'MFQR (GDP→CO₂)',
        'Reference': 'Adebayo (2026)',
        'Variables': 'GDP → CO₂',
        'Key Finding': 'GDP effect on CO₂ varies across time horizons and quantiles',
        'Quantile Heterogeneity': 'Yes — heterogeneous across spectrum',
    },
    {
        'Method': 'MFQGC (Energy→CO₂)',
        'Reference': 'Adebayo (2026)',
        'Variables': 'Energy → CO₂',
        'Key Finding': 'Granger causality varies across frequency-quantile spectrum',
        'Quantile Heterogeneity': 'Yes — causality is frequency- and quantile-dependent',
    },
    {
        'Method': 'MFQGC (GDP→CO₂)',
        'Reference': 'Adebayo (2026)',
        'Variables': 'GDP → CO₂',
        'Key Finding': 'GDP Granger-causes CO₂ at specific frequency-quantile combinations',
        'Quantile Heterogeneity': 'Yes — selective causality patterns',
    },
    {
        'Method': 'UQAR',
        'Reference': 'Shi & Sheng (2025)',
        'Variables': 'GDP (interval)',
        'Key Finding': f'Optimal quantile s* = {uqar.optimal_quantile():.1f}; model passes H₀',
        'Quantile Heterogeneity': 'Yes — forecasts and CIs vary across s',
    },
]

summary_df = pd.DataFrame(summary_rows)
display(HTML(styled_table(
    summary_df,
    title='Table 15: Summary of Empirical Findings Across All Methodologies',
    caption='All methods implemented via the frequencyquantile library (v1.0.0). Author: Dr Merwan Roudane.'
)))

# %%
# ── Figure 17: Methodology Overview Dashboard ───────────────────────
fig = plt.figure(figsize=(15, 10))
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)
fig.suptitle('Figure 17: Comprehensive Results Dashboard',
             fontsize=15, fontweight='bold', color=COLORS['primary'], y=1.01)

# (a) QCOR across quantiles for key pair
ax1 = fig.add_subplot(gs[0, 0])
taus_fine = np.arange(0.05, 0.96, 0.05)
qcors_co2_e = [sample_qcor(df['CO2'].values, df['Energy'].values, t)['qcor'] for t in taus_fine]
ax1.plot(taus_fine, qcors_co2_e, 'o-', color=COLORS['primary'], linewidth=2, markersize=4)
ax1.axhline(0, color='#bbb', linewidth=0.5, linestyle='--')
ax1.set_title('(a) QCOR: CO₂–Energy', fontweight='bold', fontsize=10)
ax1.set_xlabel('τ', fontsize=9)
ax1.set_ylabel('QCOR', fontsize=9)

# (b) QAR coefficients
ax2 = fig.add_subplot(gs[0, 1])
for lag in sorted(all_lags)[:3]:
    coefs_plot = [qar_models[tau].coefficients.get(lag, 0.0) for tau in sorted(qar_models.keys())]
    ax2.plot(sorted(qar_models.keys()), coefs_plot, 'o-', linewidth=2,
             markersize=4, label=f'φ(y$_{{t-{lag}}}$)')
ax2.axhline(0, color='#bbb', linewidth=0.5, linestyle='--')
ax2.set_title('(b) QAR φ(τ) for ΔCO₂', fontweight='bold', fontsize=10)
ax2.set_xlabel('τ', fontsize=9)
ax2.set_ylabel('φ(τ)', fontsize=9)
ax2.legend(fontsize=7, loc='best')

# (c) EEMD: first 3 IMFs of CO₂ (overlaid)
ax3 = fig.add_subplot(gs[0, 2])
for i in range(min(3, dec_co2['n_imfs'])):
    ax3.plot(dec_co2['imfs'][i][:100], linewidth=1, alpha=0.8,
             label=f'IMF{i+1}', color=imf_colors[i])
ax3.axhline(0, color='#bbb', linewidth=0.5)
ax3.set_title('(c) EEMD IMFs (CO₂, first 100)', fontweight='bold', fontsize=10)
ax3.set_xlabel('t', fontsize=9)
ax3.legend(fontsize=7, loc='best')

# (d) MFQR heatmap (Energy→CO₂) - mini
ax4 = fig.add_subplot(gs[1, 0:2])
coef_mat_mini = mfqr_eco2.coefficient_matrix()
sns.heatmap(coef_mat_mini, cmap=sns.diverging_palette(10, 220, as_cmap=True),
            center=0, linewidths=0.5, linecolor='#E2E8F0', ax=ax4,
            cbar_kws={'shrink': 0.6, 'label': 'β'},
            xticklabels=[f'IMF{c}' for c in coef_mat_mini.columns],
            yticklabels=[f'{q:.2f}' for q in coef_mat_mini.index],
            annot=True, fmt='.2f', annot_kws={'fontsize': 8})
ax4.set_title('(d) MFQR: Energy → CO₂', fontweight='bold', fontsize=10)
ax4.set_xlabel('Frequency')
ax4.set_ylabel('τ')

# (e) MFQGC binary causality
ax5 = fig.add_subplot(gs[1, 2])
pmat = mfqgc_eco2.pvalue_matrix()
binary_map = (pmat < 0.05).astype(float)
cmap_bin = sns.color_palette(['#FED7D7', '#276749'], as_cmap=True)
sns.heatmap(binary_map, cmap=cmap_bin, vmin=0, vmax=1,
            linewidths=0.5, linecolor='#E2E8F0', ax=ax5,
            cbar=False,
            xticklabels=[f'IMF{c}' for c in pmat.columns],
            yticklabels=[f'{q:.2f}' for q in pmat.index])
ax5.set_title('(e) MFQGC: Energy→CO₂', fontweight='bold', fontsize=10)
ax5.set_xlabel('Frequency')
ax5.set_ylabel('τ')

# (f) UQAR STE
ax6 = fig.add_subplot(gs[2, 0])
bar_c = [COLORS['success'] if uqar.results_[s].hypothesis_passed else COLORS['warm']
         for s in quantiles_s]
ax6.bar([f'{s:.1f}' for s in quantiles_s],
        [uqar.results_[s].ste for s in quantiles_s],
        color=bar_c, edgecolor='white', alpha=0.85)
ax6.set_title('(f) UQAR: STE by Quantile', fontweight='bold', fontsize=10)
ax6.set_xlabel('s')
ax6.set_ylabel('STE')

# (g) UQAR forecasts
ax7 = fig.add_subplot(gs[2, 1])
for i, s in enumerate(quantiles_s):
    res = uqar.results_[s]
    marker = 'D' if res.hypothesis_passed else 'X'
    ax7.errorbar(i, res.forecast,
                 yerr=[[res.forecast - res.confidence_interval[0]],
                       [res.confidence_interval[1] - res.forecast]],
                 fmt=marker, color=q_colors[i], capsize=4, markersize=7)
ax7.set_xticks(range(len(quantiles_s)))
ax7.set_xticklabels([f'{s:.1f}' for s in quantiles_s])
ax7.set_title('(g) UQAR Forecasts', fontweight='bold', fontsize=10)
ax7.set_xlabel('s')
ax7.set_ylabel('GDP Forecast')

# (h) Data overview
ax8 = fig.add_subplot(gs[2, 2])
ax8.axis('off')
info_text = (
    f"Dataset Overview\n"
    f"{'─' * 30}\n"
    f"Source: {data_source.split('(')[0].strip()}\n"
    f"Period: {df.index[0].strftime('%Y:%m')}–{df.index[-1].strftime('%Y:%m')}\n"
    f"Obs: {len(df)}\n"
    f"Variables: {', '.join(df.columns)}\n\n"
    f"Methods Applied: 5\n"
    f"Tables Generated: 15\n"
    f"Figures Generated: 17\n\n"
    f"Author: Dr Merwan Roudane\n"
    f"Library: frequencyquantile v{fq.__version__}"
)
ax8.text(0.1, 0.95, info_text, transform=ax8.transAxes,
         fontsize=9, verticalalignment='top',
         fontfamily='monospace', color=COLORS['primary'],
         bbox=dict(boxstyle='round,pad=0.5', facecolor='#F7FAFC',
                   edgecolor=COLORS['accent'], alpha=0.9))

plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## References
#
# | # | Reference |
# |:--|:----------|
# | 1 | Li, G., Li, Y., & Tsai, C.-L. (2015). Quantile Correlations and Quantile Autoregressive Modeling. *Journal of the American Statistical Association*, 110(509), 246–261. |
# | 2 | Adebayo, T.S. (2026). Response of sectoral CO₂ emissions to climate and economic policy uncertainties: a multi-frequency quantile analysis. *Applied Economics*, 58(20), 3922–3941. |
# | 3 | Shi, Y., & Sheng, Y. (2025). Uncertain quantile autoregressive model. *Communications in Statistics – Simulation and Computation*, 54(6), 1869–1889. |
# | 4 | Wu, Z., & Huang, N.E. (2009). Ensemble Empirical Mode Decomposition: A Noise-Assisted Data Analysis Method. *Advances in Adaptive Data Analysis*, 1(1), 1–41. |
# | 5 | Koenker, R., & Xiao, Z. (2006). Quantile Autoregression. *Journal of the American Statistical Association*, 101(475), 980–990. |
# | 6 | Liu, B. (2007). *Uncertainty Theory*, 2nd edn. Springer-Verlag. |
# | 7 | Granger, C.W.J. (1969). Investigating Causal Relations by Econometric Models and Cross-Spectral Methods. *Econometrica*, 37(3), 424–438. |
#
# ---
#
# <div style="background: #F7FAFC; border-left: 4px solid #1a365d; padding: 15px 20px; margin: 20px 0; border-radius: 0 8px 8px 0;">
# <p style="margin: 0; font-family: Georgia, serif; color: #1a365d; font-size: 12px;">
# <b>Disclaimer:</b> This notebook is produced for demonstration and educational purposes using the <code>frequencyquantile</code> library.
# All econometric methods are implemented following the original papers cited above.<br><br>
# <b>Author:</b> Dr Merwan Roudane &nbsp;|&nbsp; <b>Email:</b> merwanroudane920@gmail.com &nbsp;|&nbsp;
# <b>GitHub:</b> <a href="https://github.com/merwanroudane/frequencyquantile">merwanroudane/frequencyquantile</a>
# </p>
# </div>
