"""Plain-language applicant form -> model features (for the demo UI).

The model takes 481 engineered features; a reviewer can't type those. This
maps a handful of human-readable inputs onto the model's most important
features (ranked by LightGBM gain). Every other feature is left missing, which
the pipeline handles exactly as it does for real applicants with no record in
a source table.

Dates in the model are "days relative to the decision date" (negative = past),
so ages and durations are converted accordingly.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

DAYS_PER_YEAR = 365.25
DAYS_PER_MONTH = 30.44


class SimpleApplicant(BaseModel):
    age_years: float = Field(..., ge=18, le=100, description="Applicant age.")
    loan_amount: float = Field(..., gt=0, description="Requested credit amount.")
    monthly_instalment: float = Field(..., gt=0, description="Monthly repayment.")
    n_instalments: int = Field(..., ge=1, le=120, description="Number of monthly payments.")
    interest_rate: float = Field(0.3, ge=0, le=1, description="Annual rate as a fraction (0.3 = 30%).")
    years_employed: float | None = Field(None, ge=0, le=60, description="Years at current employer.")
    existing_debt: float | None = Field(None, ge=0, description="Outstanding balance on other loans.")
    avg_days_late: float | None = Field(None, ge=0, le=365,
                                        description="Average days past due on past payments (24 months).")
    overdue_amount: float | None = Field(None, ge=0, description="Average overdue amount on past payments.")
    months_since_rejection: float | None = Field(None, ge=0, le=240,
                                                 description="Months since last rejected application; empty = never.")
    credit_enquiries_120d: int | None = Field(None, ge=0, le=100,
                                              description="Credit bureau enquiries in the last 120 days.")


# Human-readable labels for the features this form sets (used by the UI to
# explain SHAP reasons). Other features keep their raw names.
FEATURE_LABELS = {
    "birth_259D_min": "Age", "birth_259D_max": "Age",
    "credamount_770A": "Loan amount", "price_1097A": "Credit price",
    "annuity_780A": "Monthly instalment", "pmtnum_254L": "Number of instalments",
    "eir_270L": "Interest rate",
    "employedfrom_700D_max": "Time in employment", "empl_employedfrom_271D_min": "Time in employment",
    "residualamount_856A_mean": "Existing debt",
    "avgdpdtolclosure24_3658938P": "Days late (24 months)", "pmts_dpd_1073P_mean": "Days late on payments",
    "pmts_dpd_303P_mean": "Days late on payments", "maxdpdtolerance_577P_mean": "Worst days late",
    "pmts_overdue_1140A_mean": "Overdue amount",
    "lastrejectdate_50D": "Recent rejected application", "days120_123L": "Recent credit enquiries",
}


def to_features(a: SimpleApplicant) -> dict[str, Any]:
    """Map the plain-language form onto model feature names."""
    f: dict[str, Any] = {
        "birth_259D_min": -a.age_years * DAYS_PER_YEAR,
        "birth_259D_max": -a.age_years * DAYS_PER_YEAR,
        "credamount_770A": a.loan_amount,
        "price_1097A": a.loan_amount,
        "annuity_780A": a.monthly_instalment,
        "pmtnum_254L": a.n_instalments,
        "eir_270L": a.interest_rate,
    }
    if a.years_employed is not None:
        f["employedfrom_700D_max"] = f["empl_employedfrom_271D_min"] = -a.years_employed * DAYS_PER_YEAR
    if a.existing_debt is not None:
        f["residualamount_856A_mean"] = a.existing_debt
    if a.avg_days_late is not None:
        for k in ("avgdpdtolclosure24_3658938P", "pmts_dpd_1073P_mean", "pmts_dpd_303P_mean"):
            f[k] = a.avg_days_late
        f["maxdpdtolerance_577P_mean"] = a.avg_days_late * 2
    if a.overdue_amount is not None:
        f["pmts_overdue_1140A_mean"] = a.overdue_amount
    if a.months_since_rejection is not None:
        f["lastrejectdate_50D"] = -a.months_since_rejection * DAYS_PER_MONTH
    if a.credit_enquiries_120d is not None:
        f["days120_123L"] = a.credit_enquiries_120d
    return f
