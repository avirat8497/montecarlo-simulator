import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np


@dataclass
class MonteCarlo:
    """
    Geometric Brownian Motion Monte Carlo simulator.

    Parameters
    ----------
    current_price : float
        Current asset price.
    exp_return : float
        Expected annual return (as decimal, e.g. 0.1 for 10%).
    volatility : float
        Annual volatility (as decimal, e.g. 0.2 for 20%).
    num_days : int
        Number of trading days per simulation.
    num_simulations : int
        Number of Monte Carlo paths for ending-price distribution.
    """

    current_price: float
    exp_return: float
    volatility: float
    num_days: int = 252
    num_simulations: int = 10_000

    def _one_step(self, price: float, dt: float) -> float:
        random_shock = np.random.standard_normal()
        drift = (self.exp_return - (self.volatility ** 2) / 2.0) * dt
        diffusion = self.volatility * random_shock * math.sqrt(dt)
        return price * math.exp(drift + diffusion)

    def simulate_end_prices(
        self,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> np.ndarray:
        """
        Run many simulations and return only the ending prices.

        If progress_callback is provided, it will be called periodically with
        a float in [0, 1] indicating approximate completion.
        """
        dt = 1.0 / 252.0
        prices = np.empty(self.num_simulations)

        # Aim for at most 100 progress updates
        step = max(1, self.num_simulations // 100)

        for i in range(self.num_simulations):
            price = self.current_price
            for _ in range(self.num_days):
                price = self._one_step(price, dt)
            prices[i] = price

            if progress_callback is not None and (i + 1) % step == 0:
                progress_callback((i + 1) / float(self.num_simulations))

        # Ensure we report 100% at the end
        if progress_callback is not None:
            progress_callback(1.0)

        return prices

    def simulate_paths(self, num_paths: int = 100) -> np.ndarray:
        """
        Simulate full price paths (for fan chart).

        Returns
        -------
        np.ndarray
            Array of shape (num_days + 1, num_paths)
            Each column is a single simulated path over time.
        """
        dt = 1.0 / 252.0
        paths = np.empty((self.num_days + 1, num_paths))
        paths[0, :] = self.current_price

        for p in range(num_paths):
            price = self.current_price
            for day in range(1, self.num_days + 1):
                price = self._one_step(price, dt)
                paths[day, p] = price
        return paths

    def stats(self, end_prices: np.ndarray) -> dict:
        """
        Compute summary statistics from ending prices.
        """
        median = float(np.percentile(end_prices, 50))
        pct_5 = float(np.percentile(end_prices, 5))
        pct_95 = float(np.percentile(end_prices, 95))
        prob_profit = float(np.mean(end_prices > self.current_price) * 100.0)
        var_95 = float(self.current_price - pct_5)

        return {
            "starting_price": float(self.current_price),
            "median_ending_price": median,
            "p5": pct_5,
            "p95": pct_95,
            "prob_profit_pct": prob_profit,
            "var_95": var_95,
        }


def run_monte_carlo(
    current_price: float,
    exp_return: float,
    volatility: float,
    num_days: int,
    num_simulations: int,
    num_paths_for_chart: int = 100,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Convenience function used by the web app.

    Returns
    -------
    end_prices : np.ndarray
    paths : np.ndarray
    stats : dict
    """
    mc = MonteCarlo(
        current_price=current_price,
        exp_return=exp_return,
        volatility=volatility,
        num_days=num_days,
        num_simulations=num_simulations,
    )
    end_prices = mc.simulate_end_prices(progress_callback=progress_callback)
    paths = mc.simulate_paths(num_paths=num_paths_for_chart)
    stats = mc.stats(end_prices)
    return end_prices, paths, stats

