"""Tests for the attrition metrics.

Most tests use small, hand-made tables so the expected answer can be
worked out on paper. The last section checks the real dataset so the
numbers in the printed report stay correct.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.load_data import clean_employee_data, load_employee_data
from src.metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "employees.csv"


@pytest.fixture
def small_df():
    """Six employees with easy-to-check numbers.

    Sales:   3 employees, 2 left  -> 66.67%
    HR:      2 employees, 1 left  -> 50.0%
    Finance: 1 employee,  0 left  -> 0.0%
    Overall: 3 of 6 left          -> 50.0%
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "Finance"],
            "overtime": ["Yes", "Yes", "No", "Yes", "No", "No"],
            "job_satisfaction": [1, 2, 3, 2, 4, 4],
            "monthly_income": [3000, 4000, 6000, 5000, 7000, 8000],
            "attrition": ["Yes", "Yes", "No", "Yes", "No", "No"],
        }
    )


# --- attrition_rate -------------------------------------------------------


def test_attrition_rate_returns_expected_percent(small_df):
    assert attrition_rate(small_df) == 50.0


def test_attrition_rate_is_zero_when_nobody_leaves():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["No", "No"]})
    assert attrition_rate(df) == 0.0


def test_attrition_rate_is_100_when_everyone_leaves():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["Yes", "Yes"]})
    assert attrition_rate(df) == 100.0


def test_attrition_rate_rounds_to_two_decimals():
    df = pd.DataFrame({"employee_id": [1, 2, 3], "attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


@pytest.mark.xfail(strict=True, reason="Known issue: empty data raises ZeroDivisionError")
def test_attrition_rate_handles_empty_data():
    df = pd.DataFrame({"employee_id": [], "attrition": []})
    assert attrition_rate(df) == 0.0


# --- attrition_by_department ---------------------------------------------


def test_attrition_by_department_returns_expected_columns(small_df):
    result = attrition_by_department(small_df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_values(small_df):
    result = attrition_by_department(small_df).set_index("department")

    assert result.loc["Sales", "employees"] == 3
    assert result.loc["Sales", "leavers"] == 2
    assert result.loc["Sales", "attrition_rate"] == 66.67

    assert result.loc["HR", "employees"] == 2
    assert result.loc["HR", "leavers"] == 1
    assert result.loc["HR", "attrition_rate"] == 50.0

    assert result.loc["Finance", "leavers"] == 0
    assert result.loc["Finance", "attrition_rate"] == 0.0


def test_attrition_by_department_sorted_highest_rate_first(small_df):
    result = attrition_by_department(small_df)
    assert list(result["department"]) == ["Sales", "HR", "Finance"]


def test_attrition_by_department_totals_match_whole_company(small_df):
    result = attrition_by_department(small_df)
    assert result["employees"].sum() == len(small_df)
    assert result["leavers"].sum() == (small_df["attrition"] == "Yes").sum()


# --- attrition_by_overtime -----------------------------------------------


def test_attrition_by_overtime_returns_expected_columns(small_df):
    result = attrition_by_overtime(small_df)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]


def test_attrition_by_overtime_values(small_df):
    # Overtime "Yes": 3 employees, all 3 left -> 100%
    # Overtime "No":  3 employees, none left  -> 0%
    result = attrition_by_overtime(small_df).set_index("overtime")

    assert result.loc["Yes", "employees"] == 3
    assert result.loc["Yes", "leavers"] == 3
    assert result.loc["Yes", "attrition_rate"] == 100.0

    assert result.loc["No", "employees"] == 3
    assert result.loc["No", "leavers"] == 0
    assert result.loc["No", "attrition_rate"] == 0.0


# --- average_income_by_attrition -----------------------------------------


def test_average_income_by_attrition_values(small_df):
    # Leavers: (3000 + 4000 + 5000) / 3 = 4000
    # Stayers: (6000 + 7000 + 8000) / 3 = 7000
    result = average_income_by_attrition(small_df)

    assert list(result.columns) == ["attrition", "avg_monthly_income"]
    incomes = result.set_index("attrition")["avg_monthly_income"]
    assert incomes["Yes"] == 4000.0
    assert incomes["No"] == 7000.0


def test_average_income_by_attrition_rounds_to_two_decimals():
    df = pd.DataFrame(
        {"attrition": ["Yes", "Yes", "Yes"], "monthly_income": [1000, 1000, 1001]}
    )
    result = average_income_by_attrition(df)
    assert result.loc[0, "avg_monthly_income"] == 1000.33


# --- satisfaction_summary ------------------------------------------------


def test_satisfaction_summary_returns_expected_columns(small_df):
    result = satisfaction_summary(small_df)
    assert list(result.columns) == [
        "job_satisfaction",
        "total_employees",
        "leavers",
        "attrition_rate",
    ]


def test_satisfaction_summary_rate_uses_group_size():
    # Level 1: 2 employees, both left -> 100%
    # Level 4: 2 employees, one left  -> 50%
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "job_satisfaction": [1, 1, 4, 4],
            "attrition": ["Yes", "Yes", "Yes", "No"],
        }
    )
    result = satisfaction_summary(df)
    assert list(result["attrition_rate"]) == [100.0, 50.0]


def test_satisfaction_summary_sorted_by_level(small_df):
    result = satisfaction_summary(small_df)
    assert list(result["job_satisfaction"]) == [1, 2, 3, 4]


def test_satisfaction_summary_is_zero_not_blank_when_nobody_leaves():
    df = pd.DataFrame(
        {"employee_id": [1, 2], "job_satisfaction": [3, 4], "attrition": ["No", "No"]}
    )
    result = satisfaction_summary(df)
    assert list(result["attrition_rate"]) == [0.0, 0.0]


# --- clean_employee_data -------------------------------------------------


@pytest.fixture
def messy_df():
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3],
            "department": [" Sales ", None, "HR"],
            "age": [30, 40, 50],
            "monthly_income": [4000, None, 6000],
            "job_satisfaction": [2, None, 4],
            "overtime": ["Yes ", None, "No"],
            "travel_frequency": ["Frequent", None, " Rarely"],
            "years_at_company": [1, 5, 10],
            "attrition": [" yes", "NO", "Yes"],
        }
    )


def test_clean_raises_when_required_column_missing(messy_df):
    with pytest.raises(ValueError, match="attrition"):
        clean_employee_data(messy_df.drop(columns=["attrition"]))


def test_clean_standardizes_attrition_values(messy_df):
    cleaned = clean_employee_data(messy_df)
    assert list(cleaned["attrition"]) == ["Yes", "No", "Yes"]


def test_clean_trims_spaces_and_fills_missing_text(messy_df):
    cleaned = clean_employee_data(messy_df)
    assert list(cleaned["department"]) == ["Sales", "Unknown", "HR"]
    assert list(cleaned["overtime"]) == ["Yes", "No", "No"]
    assert list(cleaned["travel_frequency"]) == ["Frequent", "Rarely", "Rarely"]


def test_clean_fills_missing_numbers(messy_df):
    cleaned = clean_employee_data(messy_df)
    assert cleaned.loc[1, "job_satisfaction"] == 3
    assert cleaned.loc[1, "monthly_income"] == 5000  # median of 4000 and 6000


def test_clean_does_not_change_the_original_data(messy_df):
    original = messy_df.copy()
    clean_employee_data(messy_df)
    pd.testing.assert_frame_equal(messy_df, original)


@pytest.mark.xfail(strict=True, reason="Known issue: overtime capitalization is not standardized")
def test_clean_standardizes_overtime_capitalization(messy_df):
    messy_df.loc[0, "overtime"] = "yes"
    cleaned = clean_employee_data(messy_df)
    assert cleaned.loc[0, "overtime"] == "Yes"


# --- Real dataset: numbers shown in the report ---------------------------


@pytest.fixture
def real_df():
    return clean_employee_data(load_employee_data(DATA_PATH))


def test_real_data_overall_attrition(real_df):
    assert len(real_df) == 30
    assert attrition_rate(real_df) == 43.33  # 13 of 30 left


def test_real_data_overtime_pattern(real_df):
    rates = attrition_by_overtime(real_df).set_index("overtime")["attrition_rate"]
    assert rates["Yes"] == 100.0
    assert rates["No"] == 0.0


def test_real_data_satisfaction_pattern(real_df):
    rates = satisfaction_summary(real_df).set_index("job_satisfaction")["attrition_rate"]
    assert rates.to_dict() == {1: 100.0, 2: 100.0, 3: 0.0, 4: 0.0}


def test_real_data_income_by_attrition(real_df):
    incomes = average_income_by_attrition(real_df).set_index("attrition")["avg_monthly_income"]
    assert incomes["Yes"] == 4415.38
    assert incomes["No"] == 6311.76


def test_real_data_department_rates(real_df):
    rates = attrition_by_department(real_df).set_index("department")["attrition_rate"]
    assert rates.to_dict() == {
        "Sales": 60.0,
        "Support": 60.0,
        "Operations": 40.0,
        "HR": 40.0,
        "IT": 40.0,
        "Finance": 20.0,
    }
