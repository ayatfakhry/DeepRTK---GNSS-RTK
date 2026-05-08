"""
data/gnss_simulator.py
──────────────────────
Physics-based GNSS measurement simulator for multi-constellation signals.

Generates synthetic pseudorange and carrier-phase observables including:
  • Satellite geometry (elevation / azimuth)
  • Ionospheric delay  (Klobuchar model)
  • Tropospheric delay (Saastamoinen model)
  • Multipath         (stochastic + deterministic)
  • Receiver noise    (Gaussian)
  • Satellite signal dropout (urban canyon / forest masking)

The output is a pandas DataFrame ready for the preprocessing pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List

# ─── Constellation definitions ───────────────────────────────────────────────

CONSTELLATIONS = {
    "GPS":     {"n_sats": 31, "freq_l1": 1_575.42e6, "code": "G"},
    "Galileo": {"n_sats": 27, "freq_l1": 1_575.42e6, "code": "E"},
    "BeiDou":  {"n_sats": 35, "freq_l1": 1_561.10e6, "code": "C"},
    "GLONASS": {"n_sats": 24, "freq_l1": 1_602.00e6, "code": "R"},
}

C = 299_792_458.0          # speed of light (m/s)


@dataclass
class SimulatorConfig:
    """Parameters controlling the GNSS simulation."""
    n_epochs: int = 3_600                 # one hour @ 1 Hz
    dt: float = 1.0                       # sampling interval (s)
    lat: float = 48.8566                  # receiver latitude  (°)
    lon: float = 2.3522                   # receiver longitude (°)
    alt: float = 50.0                     # receiver altitude  (m)
    constellations: List[str] = field(
        default_factory=lambda: list(CONSTELLATIONS.keys())
    )
    noise_std: float = 0.03               # pseudorange noise σ (m)
    carrier_noise_std: float = 0.003      # carrier-phase noise σ (m)
    multipath_amplitude: float = 2.0      # max multipath bias (m)
    multipath_prob: float = 0.30          # per-epoch multipath probability
    dropout_elevation_mask: float = 10.0  # elevation cutoff (°)
    urban_shadowing_prob: float = 0.15    # probability of signal blockage
    seed: int = 42


class GNSSSimulator:
    """
    Simulate one GNSS receiver session and return tidy observables.

    Example
    -------
    >>> cfg = SimulatorConfig(n_epochs=1800, lat=48.85, lon=2.35)
    >>> sim = GNSSSimulator(cfg)
    >>> df  = sim.generate()
    >>> df.to_csv("data/raw/session_01.csv", index=False)
    """

    def __init__(self, cfg: SimulatorConfig):
        self.cfg = cfg
        self._rng = np.random.default_rng(cfg.seed)

    # ── Public API ────────────────────────────────────────────────────────────

    def generate(self) -> pd.DataFrame:
        """Generate all epochs and return a flat DataFrame of observables."""
        records = []
        t_array = np.arange(self.cfg.n_epochs) * self.cfg.dt

        for const_name in self.cfg.constellations:
            const = CONSTELLATIONS[const_name]
            n_sats = const["n_sats"]
            freq = const["freq_l1"]
            wavelength = C / freq

            # Generate per-satellite orbital paths (simplified circular orbits)
            sat_elevations, sat_azimuths = self._generate_orbits(n_sats, t_array)

            for sv_id in range(n_sats):
                el = sat_elevations[sv_id]  # shape (n_epochs,)
                az = sat_azimuths[sv_id]

                # Mask epochs below elevation cut-off or randomly shadowed
                visible = (el >= self.cfg.dropout_elevation_mask) & (
                    self._rng.random(len(t_array)) > self.cfg.urban_shadowing_prob
                )

                for i, t in enumerate(t_array):
                    if not visible[i]:
                        continue

                    # True geometric range (simplified)
                    geo_range = 20_200_000.0 + 500.0 * np.sin(2 * np.pi * t / 86400)

                    # Error budget
                    iono = self._klobuchar_iono(el[i], az[i], t)
                    tropo = self._saastamoinen_tropo(el[i])
                    mp_pr, mp_cp = self._multipath(el[i])
                    noise_pr = self._rng.normal(0, self.cfg.noise_std)
                    noise_cp = self._rng.normal(0, self.cfg.carrier_noise_std)
                    sv_clock = self._rng.normal(0, 1e-9) * C  # sub-ns clock error

                    # Observables
                    pseudorange = (
                        geo_range + iono + tropo + mp_pr + noise_pr + sv_clock
                    )
                    carrier_phase = (
                        (geo_range - iono + tropo + mp_cp + noise_cp) / wavelength
                    )
                    cn0 = self._cn0(el[i])

                    records.append({
                        "epoch":        i,
                        "time_s":       t,
                        "constellation":const_name,
                        "sv_id":        f"{const['code']}{sv_id+1:02d}",
                        "elevation_deg":round(float(el[i]), 3),
                        "azimuth_deg":  round(float(az[i]), 3),
                        "pseudorange_m":round(pseudorange, 4),
                        "carrier_phase_cy": round(carrier_phase, 6),
                        "cn0_dbhz":     round(cn0, 2),
                        "iono_delay_m": round(iono, 4),
                        "tropo_delay_m":round(tropo, 4),
                        "multipath_m":  round(mp_pr, 4),
                        "sv_clock_m":   round(sv_clock, 6),
                        "wavelength_m": round(wavelength, 6),
                        "lat_ref":      self.cfg.lat,
                        "lon_ref":      self.cfg.lon,
                        "alt_ref":      self.cfg.alt,
                    })

        df = pd.DataFrame(records)
        df.sort_values(["epoch", "constellation", "sv_id"], inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df

    # ── Private helpers ───────────────────────────────────────────────────────

    def _generate_orbits(
        self, n_sats: int, t: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return elevation and azimuth arrays of shape (n_sats, n_epochs)."""
        elevations = np.zeros((n_sats, len(t)))
        azimuths = np.zeros((n_sats, len(t)))
        for sv in range(n_sats):
            # Random orbital parameters per satellite
            inc = self._rng.uniform(45, 65)          # inclination (°)
            raan = self._rng.uniform(0, 360)         # RAAN (°)
            period = self._rng.uniform(11.5, 12.5) * 3600  # ~12h orbital period
            phase0 = self._rng.uniform(0, 360)       # initial mean anomaly (°)

            mean_anomaly = np.radians(phase0 + 360 * t / period)
            # Simplified geometry: project onto local sky
            el = np.degrees(np.arcsin(
                np.sin(np.radians(inc)) * np.sin(mean_anomaly)
            ))
            az = (raan + np.degrees(np.arctan2(
                np.cos(mean_anomaly),
                np.cos(np.radians(inc)) * np.sin(mean_anomaly)
            ))) % 360

            elevations[sv] = el
            azimuths[sv] = az

        return elevations, azimuths

    def _klobuchar_iono(self, elevation_deg: float, azimuth_deg: float, t: float) -> float:
        """
        Klobuchar single-layer ionospheric delay model (L1, metres).

        Reference: IS-GPS-200 Table 20-IV.
        """
        alpha = [2.0e-8, 0.0, -5.96e-8, -5.96e-8]
        beta  = [8.192e4, 0.0, -6.5536e4, 6.5536e4]

        el_r = np.radians(elevation_deg)
        psi = 0.0137 / (elevation_deg / 180.0 + 0.11) - 0.022
        phi_i = np.radians(self.cfg.lat) / np.pi + psi * np.cos(np.radians(azimuth_deg))
        phi_i = np.clip(phi_i, -0.416, 0.416)
        lam_i = np.radians(self.cfg.lon) / np.pi + psi * np.sin(np.radians(azimuth_deg)) / np.cos(phi_i * np.pi)
        phi_m = phi_i + 0.064 * np.cos((lam_i - 1.617) * np.pi)

        t_local = (t % 86400) + lam_i * 43200.0
        t_local = t_local % 86400

        AMP = max(0.0, sum(alpha[n] * phi_m ** n for n in range(4)))
        PER = max(72000.0, sum(beta[n] * phi_m ** n for n in range(4)))
        X   = 2 * np.pi * (t_local - 50400.0) / PER

        F = 1.0 + 16.0 * (0.53 - elevation_deg / 180.0) ** 3
        if abs(X) < 1.57:
            iono = C * F * (5e-9 + AMP * (1 - X**2 / 2 + X**4 / 24))
        else:
            iono = C * F * 5e-9
        return iono

    def _saastamoinen_tropo(self, elevation_deg: float) -> float:
        """
        Simplified Saastamoinen tropospheric delay (metres).
        """
        P = 1013.25  # pressure (hPa)
        T = 288.15   # temperature (K)
        e = 11.691   # water vapour pressure (hPa)
        el_r = np.radians(max(elevation_deg, 5.0))
        zhd = 0.002277 * P / (1 - 0.00266 * np.cos(2 * np.radians(self.cfg.lat)) - 2.8e-7 * self.cfg.alt)
        zwd = 0.002277 * (1255.0 / T + 0.05) * e
        mf  = 1.0 / np.sin(el_r)   # simple mapping function
        return (zhd + zwd) * mf

    def _multipath(self, elevation_deg: float) -> tuple[float, float]:
        """
        Stochastic multipath error: stronger at low elevations.
        Pseudorange multipath is ~5–10× carrier-phase multipath.
        """
        if self._rng.random() > self.cfg.multipath_prob:
            return 0.0, 0.0
        sigma = self.cfg.multipath_amplitude * np.exp(-elevation_deg / 20.0)
        mp_pr = float(self._rng.normal(0, sigma))
        mp_cp = mp_pr / 5.0
        return mp_pr, mp_cp

    def _cn0(self, elevation_deg: float) -> float:
        """Signal strength: higher elevation → better C/N₀."""
        base = 45.0 + 0.3 * elevation_deg
        noise = self._rng.normal(0, 1.5)
        return float(np.clip(base + noise, 20.0, 55.0))
