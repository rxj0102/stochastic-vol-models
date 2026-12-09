"""The README claims the three Fourier pricers agree to under 1 bp of implied volatility.

This checks it on a grid of strikes and maturities, for every option worth at least 1e-5
(per 100 of spot). Below that the FFT's absolute error is larger than the price itself, and
an implied volatility read off such a price means nothing.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from fourier_pricing.carr_madan import CarrMadanPricer
from fourier_pricing.cos_method import COSMethodPricer
from fourier_pricing.lewis_method import LewisMethodPricer
from models.heston import HestonParams

PARAMS = HestonParams(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, V0=0.04)
S0, R, Q = 100.0, 0.02, 0.0


def bs_call(K, T, v):
    d1 = (np.log(S0 / K) + (R - Q + 0.5 * v * v) * T) / (v * np.sqrt(T))
    return S0 * np.exp(-Q * T) * norm.cdf(d1) - K * np.exp(-R * T) * norm.cdf(d1 - v * np.sqrt(T))


def implied_vol(price, K, T):
    return brentq(lambda v: bs_call(K, T, v) - price, 1e-4, 3.0)


def test_three_pricers_agree_within_one_bp_of_iv():
    pricers = (COSMethodPricer(), CarrMadanPricer(), LewisMethodPricer())
    checked = 0
    for T in (0.1, 0.25, 0.5, 1.0, 2.0):
        for K in (70, 80, 90, 100, 110, 120, 130):
            prices = [p.price(S0=S0, K=K, T=T, r=R, q=Q, params=PARAMS) for p in pricers]
            if min(prices) < 1e-5:
                continue
            ivs = [implied_vol(c, K, T) for c in prices]
            assert (max(ivs) - min(ivs)) * 1e4 < 1.0, (T, K, ivs)
            checked += 1
    assert checked >= 30
