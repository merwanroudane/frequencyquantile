# %% [markdown]
# ## 1.1 Exploratory Data Analysis
#
# Before applying advanced econometric methods, we examine the distributional properties, temporal dynamics, and pairwise relationships of the four macroeconomic series.

# %%
# ── Helper: journal-quality styled HTML table ─────────────────────────
def styled_table(df, title="", caption="", highlight_cols=None):
    """Render a DataFrame as a publication-quality HTML table."""
    css = """
    <style>
    .table-container {
        background: #ffffff;
        border-radius: 12px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.05);
        padding: 15px;
        margin: 15px 0;
        overflow: hidden;
    }
    .journal-table {
        font-family: 'Inter', 'Segoe UI', Roboto, sans-serif;
        border-collapse: collapse; width: 100%;
        font-size: 13px;
        background: #ffffff;
    }
    .journal-table caption {
        caption-side: top; font-weight: 800; font-size: 15px;
        text-align: left; padding: 10px 15px;
        color: #1a365d;
        background: linear-gradient(90deg, #f0f7ff 0%, #ffffff 100%);
        border-radius: 8px 8px 0 0;
        border-bottom: 3px solid #3182ce;
        letter-spacing: 0.2px;
    }
    .journal-table thead th {
        background: #f7fafc; color: #2b6cb0;
        padding: 12px 15px; text-align: center;
        border-bottom: 2px solid #e2e8f0;
        font-weight: 700; font-size: 12px;
        text-transform: uppercase; letter-spacing: 0.5px;
    }
    .journal-table tbody td {
        padding: 10px 15px; text-align: center;
        border-bottom: 1px solid #edf2f7;
        color: #2d3748; transition: all 0.2s ease;
    }
    .journal-table tbody tr:hover td {
        background: #ebf8ff; color: #1a365d;
        transform: scale(1.01);
    }
    .journal-table tbody tr:last-child td {
        border-bottom: 2px solid #3182ce;
    }
    .journal-table tfoot td {
        font-size: 11px; color: #718096;
        padding: 10px 15px; font-style: italic;
        background: #fdfdfd;
        border-radius: 0 0 8px 8px;
    }
    .sig3 { color: #e53e3e; font-weight: 800; }
    .sig2 { color: #dd6b20; font-weight: 700; }
    .sig1 { color: #319795; font-weight: 600; }
    </style>
    """
    html = css + f'<div class="table-container"><table class="journal-table"><caption>{title}</caption>'
    html += '<thead><tr>' + ''.join(f'<th>{c}</th>' for c in df.columns) + '</tr></thead>'
    html += '<tbody>'
    for _, row in df.iterrows():
        html += '<tr>'
        for c in df.columns:
            val = row[c]
            cls = ''
            if isinstance(val, str):
                if '***' in val: cls = ' class="sig3"'
                elif '**' in val: cls = ' class="sig2"'
                elif '*' in val and '**' not in val: cls = ' class="sig1"'
            html += f'<td{cls}>{val}</td>'
        html += '</tr>'
    html += '</tbody>'
    if caption:
        html += f'<tfoot><tr><td colspan="{len(df.columns)}">{caption}</td></tr></tfoot>'
    html += '</table></div>'
    return html

# %%
# ── Table 1: Descriptive Statistics ──────────────────────────────────
desc = df.describe().T
desc['Skewness'] = df.skew()
desc['Kurtosis'] = df.kurtosis()
desc_display = desc[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max', 'Skewness', 'Kurtosis']].copy()
desc_display.columns = ['N', 'Mean', 'Std. Dev.', 'Min', 'Q1', 'Median', 'Q3', 'Max', 'Skewness', 'Kurtosis']

for c in desc_display.columns:
    if c == 'N':
        desc_display[c] = desc_display[c].astype(int)
    else:
        desc_display[c] = desc_display[c].map(lambda x: f'{x:.3f}')

desc_display.insert(0, 'Variable', desc_display.index)
desc_display = desc_display.reset_index(drop=True)

display(HTML(styled_table(
    desc_display,
    title='Table 1: Descriptive Statistics of Macroeconomic Variables',
    caption=f'Source: {data_source}. Sample period: {df.index[0].strftime("%Y:%m")}–{df.index[-1].strftime("%Y:%m")}. N = {len(df)}.'
)))

# %%
# ── Figure 1: Time Series Plots ──────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
fig.suptitle('Figure 1: Macroeconomic Time Series', fontsize=14, fontweight='bold',
             color=COLORS['primary'], y=1.01)

variables = ['GDP', 'CPI', 'Energy', 'CO2']
colors = [COLORS['primary'], COLORS['warm'], COLORS['success'], COLORS['accent']]
ylabels = ['Billions (2017$)', 'Index (1982=100)', 'Quadrillion BTU', 'Million Metric Tons']

for i, (var, color, ylabel) in enumerate(zip(variables, colors, ylabels)):
    ax = axes[i // 2, i % 2]
    ax.plot(df.index, df[var], color=color, linewidth=1.2, alpha=0.9)
    ax.fill_between(df.index, df[var].min(), df[var], alpha=0.06, color=color)
    ax.set_title(var, fontsize=12, fontweight='bold', color=color, pad=8)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(axis='x', rotation=30)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(6))

plt.tight_layout()
plt.show()

# %%
# ── Table 2: Correlation Matrix ──────────────────────────────────────
corr = df.corr()
corr_display = corr.copy()
for c in corr_display.columns:
    corr_display[c] = corr_display[c].map(lambda x: f'{x:.4f}')
corr_display.insert(0, '', corr_display.index)
corr_display = corr_display.reset_index(drop=True)

display(HTML(styled_table(
    corr_display,
    title='Table 2: Pearson Correlation Matrix',
    caption='Standard (mean-based) linear correlations between macroeconomic variables.'
)))

# %%
# ── Figure 2: Distribution Plots ─────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
fig.suptitle('Figure 2: Empirical Distributions of First Differences',
             fontsize=13, fontweight='bold', color=COLORS['primary'], y=1.06)

for i, (var, color) in enumerate(zip(variables, colors)):
    ax = axes[i]
    diff = df[var].diff().dropna()
    if len(diff) < 2:
        ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center', transform=ax.transAxes)
        continue
    ax.hist(diff, bins=min(35, max(5, len(diff)//4)), density=True, alpha=0.5, color=color, edgecolor='white', linewidth=0.5)
    # KDE
    if len(diff) >= 10:
        xvals = np.linspace(diff.min(), diff.max(), 200)
        kde = stats.gaussian_kde(diff)
        ax.plot(xvals, kde(xvals), color=color, linewidth=2)
    ax.axvline(0, color='#888', linewidth=0.8, linestyle='--')
    ax.set_title(f'Δ{var}', fontsize=11, fontweight='bold', color=color)
    ax.set_ylabel('Density' if i == 0 else '', fontsize=9)

plt.tight_layout()
plt.show()

# %%
# ── Table 3: Unit Root Tests (ADF) ───────────────────────────────────
from statsmodels.tsa.stattools import adfuller

adf_rows = []
for var in variables:
    # Level
    result = adfuller(df[var].dropna(), maxlag=12, autolag='AIC')
    sig = '***' if result[1] < 0.01 else ('**' if result[1] < 0.05 else ('*' if result[1] < 0.10 else ''))
    adf_rows.append({
        'Variable': var,
        'Form': 'Level',
        'ADF Stat': f'{result[0]:.4f}',
        'p-value': f'{result[1]:.4f}{sig}',
        'Lags': str(result[2]),
        'Decision': 'Stationary' if result[1] < 0.05 else 'Non-stationary'
    })
    # First diff
    result = adfuller(df[var].diff().dropna(), maxlag=12, autolag='AIC')
    sig = '***' if result[1] < 0.01 else ('**' if result[1] < 0.05 else ('*' if result[1] < 0.10 else ''))
    adf_rows.append({
        'Variable': var,
        'Form': '1st Diff.',
        'ADF Stat': f'{result[0]:.4f}',
        'p-value': f'{result[1]:.4f}{sig}',
        'Lags': str(result[2]),
        'Decision': 'Stationary' if result[1] < 0.05 else 'Non-stationary'
    })

adf_df = pd.DataFrame(adf_rows)
display(HTML(styled_table(
    adf_df,
    title='Table 3: Augmented Dickey-Fuller Unit Root Tests',
    caption='*** p<0.01, ** p<0.05, * p<0.10. Null hypothesis: series has a unit root. Lag selection via AIC.'
)))
