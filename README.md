## Rough Volatility Surface Calibration & Exotic Derivatives Pricing Engine

Rough Bergomi stochastic volatility model, calibrated to live SPY options data,
compared against Black-Scholes for exotic derivatives pricing.

Calibrated via Monte Carlo with antithetic variates: H ≈ 0.15, eta ≈ 2.9–3.6,
rho ≈ -0.47 — consistent with published rough vol research on equity indices.

A down-and-out barrier call priced under these calibrated parameters diverges
~50% from the same option under flat-vol Black-Scholes.
