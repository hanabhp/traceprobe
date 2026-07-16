"""Energy and carbon accounting for TraceProbe.

Three layers, each degrading gracefully:

1. GPU energy. If NVML (pynvml) is importable and a GPU is present, we read the
   device's total energy counter and take the delta across a call. This is the
   accurate path and matches the DCGM-based measurement in the paper.
2. Energy model. On CPU or when NVML is unavailable, we estimate decode energy
   from an energy-per-output-token constant (J/token), scaled by active params
   in metrics.py. This lets the tool run anywhere -- but the number is a MODELED
   estimate, not a measurement, and every axis labels it as such.
3. Carbon. Operational carbon = energy (kWh) x grid intensity (gCO2/kWh). Grid
   intensity comes from the Electricity Maps API if a token is set, else from a
   small static table of representative regional averages.

Nothing here raises if a GPU or API token is missing; it reports which path it
used so results are never silently misattributed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# Energy per output token, joules, for a DENSE ~70B model on H100 (Watt Counts
# anchor). The energy model in metrics.py scales this by a model's active-param
# count, since decode energy is dominated by reading weights from HBM and thus
# scales roughly with active parameters. Override the anchor via
# TRACEPROBE_J_PER_TOKEN_70B.
DEFAULT_J_PER_TOKEN = 1.8
ANCHOR_ACTIVE_PARAMS = 70e9

# Representative average grid carbon intensities (gCO2eq/kWh). Keyed by
# Electricity Maps zone codes so the SAME region value works for both the live
# API and this fallback. Coarse annual averages for illustration, not real-time.
STATIC_GRID_INTENSITY = {
    "SE": 25,            # Sweden
    "FR": 55,            # France
    "US-CAL-CISO": 200,  # California ISO
    "US-NW-PACW": 120,   # Pacific NW
    "US-MIDA-PJM": 380,  # PJM (mid-Atlantic / Virginia)
    "DE": 380,           # Germany
    "GB": 240,           # Great Britain
    "IN": 650,           # India
    "AU": 500,           # Australia (NEM avg)
    "PL": 660,           # Poland
    "_default": 400,
}

# Convenience aliases so common AWS region names also resolve.
REGION_ALIASES = {
    "eu-north-1": "SE",
    "eu-west-1": "GB",
    "eu-west-3": "FR",
    "eu-central-1": "DE",
    "us-west-2": "US-NW-PACW",
    "us-west-1": "US-CAL-CISO",
    "us-east-1": "US-MIDA-PJM",
    "ap-south-1": "IN",
    "ap-southeast-2": "AU",
}


@dataclass
class EnergyEstimate:
    energy_j: float
    source: str  # "nvml" or "model"


class NVMLNotAvailable(Exception):
    pass


def _try_import_nvml():
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        return pynvml
    except Exception as exc:  # ImportError, NVMLError, driver missing, ...
        raise NVMLNotAvailable(str(exc))


class GpuEnergyMeter:
    """Context-managed GPU energy meter using NVML total-energy counters.

    Usage::

        with GpuEnergyMeter(device_index=0) as meter:
            ... run the generation ...
        print(meter.energy_j)

    Falls back to the energy model if NVML is not usable; check ``meter.source``.
    """

    def __init__(self, device_index: int = 0, output_tokens: int | None = None,
                 j_per_token: float | None = None):
        self.device_index = device_index
        self.output_tokens = output_tokens
        self.j_per_token = j_per_token or float(
            os.environ.get("TRACEPROBE_J_PER_TOKEN", DEFAULT_J_PER_TOKEN)
        )
        self.energy_j: float | None = None
        self.source: str | None = None
        self._pynvml = None
        self._handle = None
        self._start_mj = None

    def __enter__(self):
        try:
            self._pynvml = _try_import_nvml()
            self._handle = self._pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            # Total energy consumption since driver load, in millijoules.
            self._start_mj = self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
            self.source = "nvml"
        except Exception:
            self.source = "model"
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.source == "nvml" and self._handle is not None:
            try:
                end_mj = self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
                self.energy_j = max(0.0, (end_mj - self._start_mj) / 1000.0)
            except Exception:
                self.source = "model"
        if self.source == "model":
            self.energy_j = self.model_energy(self.output_tokens or 0, self.j_per_token)
        return False

    @staticmethod
    def model_energy(output_tokens: int, j_per_token: float = DEFAULT_J_PER_TOKEN) -> float:
        return output_tokens * j_per_token


def estimate_energy(output_tokens: int, j_per_token: float | None = None) -> EnergyEstimate:
    """Pure-model energy estimate (no GPU), for the CPU demo path."""
    jpt = j_per_token or float(os.environ.get("TRACEPROBE_J_PER_TOKEN", DEFAULT_J_PER_TOKEN))
    return EnergyEstimate(energy_j=output_tokens * jpt, source="model")


def grid_intensity(region: str | None) -> tuple[float, str]:
    """Return (gCO2/kWh, source). Uses Electricity Maps if ELECTRICITYMAPS_TOKEN
    is set and a zone is given, else a static average. Never raises on network
    failure; falls back to the static table."""
    token = os.environ.get("ELECTRICITYMAPS_TOKEN")
    zone = region or os.environ.get("TRACEPROBE_REGION")
    zone = REGION_ALIASES.get(zone, zone)  # accept AWS names as aliases
    if token and zone:
        try:
            import urllib.request
            import json

            url = (
                "https://api.electricitymap.org/v3/carbon-intensity/latest"
                f"?zone={zone}"
            )
            req = urllib.request.Request(url, headers={"auth-token": token})
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode())
            return float(data["carbonIntensity"]), "electricitymaps"
        except Exception:
            pass  # fall through to static
    key = zone if zone in STATIC_GRID_INTENSITY else "_default"
    return float(STATIC_GRID_INTENSITY[key]), "static"


def energy_to_carbon(energy_j: float, region: str | None) -> tuple[float, float, str]:
    """Convert joules to grams CO2. Returns (carbon_g, intensity, intensity_source)."""
    intensity, src = grid_intensity(region)
    kwh = energy_j / 3.6e6  # joules -> kWh
    carbon_g = kwh * intensity
    return carbon_g, intensity, src
