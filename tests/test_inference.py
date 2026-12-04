"""
SCRIPT 14: AUTOMATED INFERENCE TESTS

Purpose:
    Test the standalone forecasting inference pipeline.

Tests:
    1. Verify that the saved model exists.
    2. Verify that model metadata exists and is valid.
    3. Verify that the fitted model produces valid forecasts.
    4. Verify that inference output has the expected structure.
    5. Verify that inference forecasts match the deployment forecasts.
    6. Verify that the standalone inference script executes successfully.

Run:
    python -m pytest tests/test_inference.py -v
"""

from pathlib import Path
import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "holt_damped_forecasting"
    / "holt_damped_model.joblib"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "models"
    / "holt_damped_forecasting"
    / "model_metadata.json"
)

INFERENCE_SCRIPT = (
    PROJECT_ROOT
    / "src"
    / "13_model_inference.py"
)

INFERENCE_OUTPUT = (
    PROJECT_ROOT
    / "results"
    / "inference"
    / "holt_damped_inference_forecast.csv"
)

REFERENCE_OUTPUT = (
    PROJECT_ROOT
    / "results"
    / "deployment_forecasts"
    / "holt_damped_future_forecast.csv"
)

FORECAST_HORIZON = 12


# ============================================================
# 2. FIXTURE: RUN INFERENCE SCRIPT
# ============================================================

@pytest.fixture(scope="session")
def inference_execution():

    result = subprocess.run(
        [sys.executable, str(INFERENCE_SCRIPT)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True
    )

    return result


# ============================================================
# 3. TEST SAVED MODEL
# ============================================================

def test_saved_model_exists():

    assert MODEL_PATH.exists(), (
        f"Saved model not found: {MODEL_PATH}"
    )


def test_model_can_be_loaded():

    assert MODEL_PATH.exists(), (
        "Cannot load model because the model file is missing."
    )

    model = joblib.load(MODEL_PATH)

    assert model is not None


# ============================================================
# 4. TEST MODEL METADATA
# ============================================================

def test_metadata_exists():

    assert METADATA_PATH.exists(), (
        f"Metadata file not found: {METADATA_PATH}"
    )


def test_metadata_is_valid():

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    assert metadata["model_name"] == "Holt Damped Trend"

    assert metadata["model_type"] == "Exponential Smoothing"

    assert "training_data" in metadata

    assert "start_month" in metadata["training_data"]

    assert "end_month" in metadata["training_data"]


# ============================================================
# 5. TEST FORECAST GENERATION
# ============================================================

def test_model_generates_valid_forecasts():

    model = joblib.load(MODEL_PATH)

    forecasts = np.asarray(
        model.forecast(FORECAST_HORIZON),
        dtype=float
    )

    assert len(forecasts) == FORECAST_HORIZON

    assert np.isfinite(forecasts).all()

    assert (forecasts >= 0).all()


def test_model_training_endpoint_matches_metadata():

    model = joblib.load(MODEL_PATH)

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    metadata_end = pd.to_datetime(
        metadata["training_data"]["end_month"]
    )

    model_end = pd.Timestamp(
        model.model._index[-1]
    )

    assert (
        metadata_end.to_period("M")
        == model_end.to_period("M")
    )


# ============================================================
# 6. TEST STANDALONE INFERENCE EXECUTION
# ============================================================

def test_inference_script_executes_successfully(
    inference_execution
):

    assert inference_execution.returncode == 0, (
        "Inference script failed.\n\n"
        f"STDOUT:\n{inference_execution.stdout}\n\n"
        f"STDERR:\n{inference_execution.stderr}"
    )

    assert "SCRIPT 13 COMPLETED SUCCESSFULLY." in (
        inference_execution.stdout
    )


# ============================================================
# 7. TEST INFERENCE OUTPUT
# ============================================================

def test_inference_output_exists(inference_execution):

    assert inference_execution.returncode == 0

    assert INFERENCE_OUTPUT.exists(), (
        "Inference output CSV was not created."
    )


def test_inference_output_structure(inference_execution):

    assert inference_execution.returncode == 0

    output = pd.read_csv(INFERENCE_OUTPUT)

    expected_columns = [
        "Forecast_Month",
        "Predicted_Complaints",
        "Rounded_Predicted_Complaints"
    ]

    assert output.columns.tolist() == expected_columns

    assert len(output) == FORECAST_HORIZON

    assert output.notna().all().all()


def test_forecast_months_are_consecutive(inference_execution):

    assert inference_execution.returncode == 0

    output = pd.read_csv(INFERENCE_OUTPUT)

    forecast_months = pd.to_datetime(
        output["Forecast_Month"]
    )

    expected_months = pd.date_range(
        start="2023-08-01",
        periods=FORECAST_HORIZON,
        freq="MS"
    )

    assert forecast_months.tolist() == expected_months.tolist()


def test_inference_predictions_are_valid(inference_execution):

    assert inference_execution.returncode == 0

    output = pd.read_csv(INFERENCE_OUTPUT)

    predictions = output[
        "Predicted_Complaints"
    ].to_numpy(dtype=float)

    rounded_predictions = output[
        "Rounded_Predicted_Complaints"
    ].to_numpy(dtype=int)

    assert np.isfinite(predictions).all()

    assert (predictions >= 0).all()

    assert np.array_equal(
        rounded_predictions,
        np.rint(predictions).astype(int)
    )


# ============================================================
# 8. TEST FORECAST REPRODUCIBILITY
# ============================================================

def test_inference_matches_deployment_forecast(
    inference_execution
):

    assert inference_execution.returncode == 0

    assert REFERENCE_OUTPUT.exists(), (
        "Original deployment forecast file is missing."
    )

    inference = pd.read_csv(INFERENCE_OUTPUT)

    reference = pd.read_csv(REFERENCE_OUTPUT)

    inference_values = inference[
        "Predicted_Complaints"
    ].to_numpy(dtype=float)

    reference_values = reference[
        "predicted_complaints"
    ].to_numpy(dtype=float)

    assert len(inference_values) == len(reference_values)

    assert np.allclose(
        inference_values,
        reference_values,
        rtol=1e-9,
        atol=1e-9
    )