# %% [markdown]
# ## 3. Multi-Frequency Quantile Regression (MFQR)
# 
# Following **Adebayo (2026)**, we decompose the series into Intrinsic Mode Functions (IMFs) representing different frequencies (short, medium, long term) using Ensemble Empirical Mode Decomposition (EEMD), and then apply quantile regression at each frequency level.
# 
# Let's analyze the impact of Energy Consumption on CO2 Emissions across different frequencies and quantiles.

# %%
# 3.1 Run Multi-Frequency Quantile Regression
print("Running MFQR (Energy -> CO2)... This performs EEMD and QR at multiple quantiles.")
mfqr = fq.MFQR(n_imfs=4, quantiles=[0.05, 0.25, 0.50, 0.75, 0.95])
mfqr.fit(df['CO2'].values, df['Energy'].values, y_name="CO2", x_name="Energy")

# Display the summary table
HTML(table.mfqr_summary(mfqr, show=False))

# %% [markdown]
# ### 3.2 Visualizing MFQR Results
# The library provides beautiful heatmap visualizations to quickly spot where relationships are strong and significant.

# %%
plotter.plot_mfqr_heatmap(mfqr)
plt.show()

# %% [markdown]
# ## 4. Multi-Frequency Quantile Granger Causality (MFQGC)
# 
# Now, let's test if Energy Granger-causes GDP across different frequencies and quantiles.

# %%
print("Running MFQGC (Energy -> GDP)...")
mfqgc = fq.MFQGC(n_imfs=4, quantiles=[0.10, 0.30, 0.50, 0.70, 0.90], max_lag=6)
mfqgc.fit(df['GDP'].values, df['Energy'].values, y_name="GDP", x_name="Energy")

# Display Causality Table
HTML(table.mfqgc_summary(mfqgc, show=False))

# %%
# Visualize the Granger Causality results
plotter.plot_mfqgc_heatmap(mfqgc)
plt.show()
