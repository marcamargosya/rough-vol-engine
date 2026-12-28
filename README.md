## Rough Volatility Surface Calibration & Exotic Derivatives Pricing Engine

Rough Bergomi stochastic volatility model, calibrated to live SPY options data,
compared against Black-Scholes for exotic derivatives pricing.

Calibration uses Monte Carlo pricing with antithetic variates, one expiry at a time.

## Results

Fitted to four SPY expiries, each only a few days from maturity:

| Expiry | H | eta | rho | Average fit error (RMSE, vol points) | ATM vol, market | ATM vol, model |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-07-20 | 0.15 | 2.8 | -0.34 | 8.2 | 8.6% | 16.3% |
| 2026-07-21 | 0.18 | 2.4 | -0.63 | 7.8 | 9.3% | 16.5% |
| 2026-07-22 | 0.26 | 4.3 | -0.42 | 4.9 | 10.3% | 15.0% |
| 2026-07-23 | 0.15 | 2.9 | -0.79 | 4.5 | 10.9% | 14.9% |

## Limitations

- The model does not fit these very short expiries well: it overstates at-the-money
  volatility, and the parameters change a lot from one expiry to the next.
- Exotic prices from this calibration are therefore not evidence of a rough
  volatility effect.
- Next step: calibrate to longer expiries and require a good at-the-money fit
  before pricing exotics.

## Correction

An earlier version of this README said a down-and-out barrier call priced about
50% away from flat-vol Black-Scholes. That gap came from the poor at-the-money
fit, not from the barrier: a plain call shows the same gap, and the barrier
(15% below spot) was not hit in the simulations checked.
