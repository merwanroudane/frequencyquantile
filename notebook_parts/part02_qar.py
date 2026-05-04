# %% [markdown]
# ## 2. Quantile Autoregressive Modeling (QAR)
# 
# Following **Li, Li & Tsai (2015)**, we will identify and estimate a Quantile Autoregressive Model for the CO2 emissions series.
# 
# ### 2.1 Model Identification using QPACF
# The Quantile Partial Autocorrelation Function (QPACF) helps us identify the optimal lag order for a specific quantile. Let's examine the median ($\tau = 0.50$) and the 90th percentile ($\tau = 0.90$).

# %%
# Calculate QPACF for median and 90th percentile
y_series = df['CO2'].diff().dropna().values # Use differenced series for stationarity

print("Calculating QPACF for median...")
pacf_50 = fq.qpacf(y_series, tau=0.50, max_lag=12)

print("Calculating QPACF for 90th percentile...")
pacf_90 = fq.qpacf(y_series, tau=0.90, max_lag=12)

# Visualize the QPACF
fig = plt.figure(figsize=(15, 6))
ax1 = fig.add_subplot(121)
plotter.plot_qpacf(pacf_50, tau=0.50, title="QPACF of ΔCO2 (Median, τ=0.50)", ax=ax1)

ax2 = fig.add_subplot(122)
plotter.plot_qpacf(pacf_90, tau=0.90, title="QPACF of ΔCO2 (90th Pct, τ=0.90)", ax=ax2)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 2.2 The Three-Stage Box-Jenkins Procedure
# Instead of manually picking lags, we can use the library's automated three-stage procedure which:
# 1. Identifies tentative order via QPACF
# 2. Estimates the full model
# 3. Performs backward elimination of insignificant lags and tests adequacy with the Quantile Box-Pierce test.

# %%
print("Running the three-stage procedure for the 90th percentile (τ=0.90)...\n")
qar_model = fq.three_stage_procedure(y_series, tau=0.90, K=12, verbose=True)

# Display the final publication-ready summary table
from IPython.display import HTML
HTML(table.qar_summary(qar_model, show=False))
