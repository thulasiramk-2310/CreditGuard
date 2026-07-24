"""Schema validation for the raw application table.

Fails loudly (raises :class:`SchemaValidationError`) when incoming data drifts
from the expected schema — a missing column, a type change, an out-of-range
target, or an unexpected null in a required field. Run this in CI and at the
top of any training / inference job so bad data never reaches the model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from pandas.api import types as ptypes

from src.config import ID_COLUMN, TARGET


class SchemaValidationError(ValueError):
    """Raised when a DataFrame violates the expected schema."""


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    kind: str  # "numeric" | "integer" | "categorical"
    required: bool = True
    non_null: bool = False


# A curated subset of the ~122 application columns: the identifiers, the target,
# and the highest-signal features. Validating this core catches structural drift
# without pinning every single column.
CORE_APPLICATION_SCHEMA: list[ColumnSpec] = [
    ColumnSpec(ID_COLUMN, "integer", non_null=True),
    ColumnSpec("NAME_CONTRACT_TYPE", "categorical"),
    ColumnSpec("CODE_GENDER", "categorical"),
    ColumnSpec("FLAG_OWN_CAR", "categorical"),
    ColumnSpec("FLAG_OWN_REALTY", "categorical"),
    ColumnSpec("CNT_CHILDREN", "integer"),
    ColumnSpec("AMT_INCOME_TOTAL", "numeric", non_null=True),
    ColumnSpec("AMT_CREDIT", "numeric", non_null=True),
    ColumnSpec("AMT_ANNUITY", "numeric"),
    ColumnSpec("AMT_GOODS_PRICE", "numeric"),
    ColumnSpec("NAME_INCOME_TYPE", "categorical"),
    ColumnSpec("NAME_EDUCATION_TYPE", "categorical"),
    ColumnSpec("NAME_FAMILY_STATUS", "categorical"),
    ColumnSpec("NAME_HOUSING_TYPE", "categorical"),
    ColumnSpec("DAYS_BIRTH", "integer", non_null=True),
    ColumnSpec("DAYS_EMPLOYED", "integer"),
    ColumnSpec("EXT_SOURCE_1", "numeric"),
    ColumnSpec("EXT_SOURCE_2", "numeric"),
    ColumnSpec("EXT_SOURCE_3", "numeric"),
    ColumnSpec("ORGANIZATION_TYPE", "categorical"),
]


def _kind_ok(series: pd.Series, kind: str) -> bool:
    if kind == "numeric":
        return ptypes.is_numeric_dtype(series)
    if kind == "integer":
        # Allow float-encoded integers (pandas promotes int cols with NaN to float).
        return ptypes.is_numeric_dtype(series)
    if kind == "categorical":
        return ptypes.is_object_dtype(series) or isinstance(
            series.dtype, pd.CategoricalDtype
        )
    raise ValueError(f"Unknown kind: {kind}")


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_application(
    df: pd.DataFrame,
    *,
    expect_target: bool,
    schema: list[ColumnSpec] = CORE_APPLICATION_SCHEMA,
    raise_on_error: bool = True,
) -> ValidationReport:
    """Validate an application DataFrame against the core schema.

    Parameters
    ----------
    df:
        The DataFrame to validate.
    expect_target:
        ``True`` for the training table (``TARGET`` must be present, binary,
        non-null); ``False`` for the scoring / inference table.
    raise_on_error:
        When ``True`` (default) raise :class:`SchemaValidationError` on the
        first failure set; otherwise return a report to inspect.
    """
    report = ValidationReport()

    for spec in schema:
        if spec.name not in df.columns:
            if spec.required:
                report.errors.append(f"Missing required column: {spec.name!r}")
            continue

        col = df[spec.name]
        if not _kind_ok(col, spec.kind):
            report.errors.append(
                f"Column {spec.name!r} expected {spec.kind}, got dtype {col.dtype}"
            )
        if spec.non_null and col.isna().any():
            n = int(col.isna().sum())
            report.errors.append(
                f"Column {spec.name!r} must be non-null but has {n} nulls"
            )

    if expect_target:
        if TARGET not in df.columns:
            report.errors.append(f"Missing required target column: {TARGET!r}")
        else:
            t = df[TARGET]
            if t.isna().any():
                report.errors.append(f"{TARGET!r} contains nulls")
            unexpected = set(pd.unique(t.dropna())) - {0, 1}
            if unexpected:
                report.errors.append(
                    f"{TARGET!r} must be binary 0/1; found {sorted(unexpected)}"
                )
    elif TARGET in df.columns:
        report.errors.append(
            f"{TARGET!r} present in a table where it was not expected (leakage risk)"
        )

    if raise_on_error and not report.ok:
        raise SchemaValidationError(
            "Schema validation failed:\n  - " + "\n  - ".join(report.errors)
        )
    return report


if __name__ == "__main__":
    from src.data.load import load_application_test, load_application_train

    validate_application(load_application_train(nrows=5000), expect_target=True)
    validate_application(load_application_test(nrows=5000), expect_target=False)
    print("Schema validation passed.")
