from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, PositiveInt, confloat


class TriangularParams(BaseModel):
    """Parameters for a triangular distribution."""

    minimum: float
    mode: float
    maximum: float


class TruncNormalParams(BaseModel):
    """Parameters for a lower-truncated normal distribution (default lower bound 0)."""

    mean: float
    stdev: confloat(ge=0.0) = Field(..., description="Standard deviation")
    lower: float = 0.0
    upper: float = float("inf")


class SimulationMeta(BaseModel):
    n_runs: PositiveInt = 50_000
    horizon_years: PositiveInt = 15
    base_currency: str = "EUR"
    hurdle_irr: float = 0.12
    discount_rate: float = 0.10
    random_seed: int = 42
    sampling_method: Literal["mc", "lhs"] = "mc"
    use_numba: bool = False


class BusinessParams(BaseModel):
    opening_passengers_mppa: float = Field(30.0, description="Year 1 passengers in millions")
    base_non_ipp_per_pax: float = 0.0
    tax_rate: float = 0.25


class ShockParams(BaseModel):
    devaluation_probability: float = Field(0.005, description="Annual probability (0..1)")
    devaluation_magnitude: float = Field(0.15, description="Haircut applied to FCF when event triggers")


class Params(BaseModel):
    """All model inputs and meta settings."""

    capex: TriangularParams = Field(
        default_factory=lambda: TriangularParams(minimum=514e6, mode=605e6, maximum=756e6)
    )
    passenger_growth: TruncNormalParams = Field(
        default_factory=lambda: TruncNormalParams(mean=0.036, stdev=0.015, lower=0.0, upper=float("inf"))
    )
    ipp_uplift_per_pax: TriangularParams = Field(
        default_factory=lambda: TriangularParams(minimum=2.0, mode=5.0, maximum=7.5)
    )
    opex_per_pax: TruncNormalParams = Field(
        default_factory=lambda: TruncNormalParams(mean=13.20, stdev=0.05 * 13.20, lower=0.0, upper=float("inf"))
    )

    business: BusinessParams = Field(default_factory=BusinessParams)
    shocks: ShockParams = Field(default_factory=ShockParams)
    meta: SimulationMeta = Field(default_factory=SimulationMeta)

    class Config:
        arbitrary_types_allowed = True


def default_params() -> Params:
    """Return default parameters pre-filled from the specification."""
    return Params()
