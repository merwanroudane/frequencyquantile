# %% [markdown]
# # Multi-Frequency Quantile Econometrics: A Comprehensive Tutorial
# 
# Welcome to the official tutorial for the `frequencyquantile` library. This library provides a unified toolkit for advanced econometric analysis, combining three major methodologies from the academic literature:
# 
# 1. **Quantile Correlation and Quantile Autoregressive Modeling** (Li, Li & Tsai, 2015, *JASA*)
# 2. **Multi-Frequency Quantile Regression & Granger Causality** (Adebayo, 2026, *Applied Economics*)
# 3. **Uncertain Quantile Autoregressive Model** (Shi & Sheng, 2025, *Communications in Statistics*)
# 
# In this notebook, we will demonstrate how to use each of these methodologies with simulated economic data.
# 
# ## 1. Setup and Data Generation
# Let's begin by importing the necessary libraries and generating some simulated macroeconomic time series (e.g., GDP, CO2 Emissions, and Energy Consumption).

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import frequencyquantile as fq
from frequencyquantile import FrequencyQuantilePlotter, FrequencyQuantileTable

# Set random seed for reproducibility
np.random.seed(42)

# Simulate macroeconomic time series (500 observations)
n_obs = 500
dates = pd.date_range(start='1980-01-01', periods=n_obs, freq='M')

# Generate an underlying common trend
trend = np.linspace(0, 20, n_obs)

# Simulate Energy Consumption with high volatility
energy_shocks = np.random.standard_t(df=3, size=n_obs) * 2
energy = 100 + trend * 2.5 + np.cumsum(energy_shocks) + np.sin(np.linspace(0, 50, n_obs)) * 5

# Simulate GDP (driven by Energy + its own dynamics)
gdp_shocks = np.random.randn(n_obs) * 1.5
gdp = 500 + trend * 10 + 0.6 * energy + np.cumsum(gdp_shocks)

# Simulate CO2 Emissions (driven by Energy and GDP)
co2_shocks = np.random.randn(n_obs) * 0.8
co2 = 50 + trend * 1.2 + 0.4 * energy + 0.1 * gdp + np.cumsum(co2_shocks)

# Combine into a DataFrame
df = pd.DataFrame({
    'Energy': energy,
    'GDP': gdp,
    'CO2': co2
}, index=dates)

# Plot the simulated data
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
df['GDP'].plot(ax=axes[0], title='Simulated GDP', color='#2ca02c')
df['Energy'].plot(ax=axes[1], title='Simulated Energy Consumption', color='#ff7f0e')
df['CO2'].plot(ax=axes[2], title='Simulated CO2 Emissions', color='#1f77b4')
plt.tight_layout()
plt.show()

# Initialize our presentation tools
plotter = FrequencyQuantilePlotter(style='dark', figsize=(12, 6))
table = FrequencyQuantileTable(fmt='html')
