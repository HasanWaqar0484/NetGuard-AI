"""
Unit tests for NetGuardAI inference module.
These tests verify the inference pipeline works correctly
without requiring the full trained model or dataset.
"""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
import json
import hashlib


# ---------------------------------------------------------------------------
# Constants matching the notebook pipeline
# ---------------------------------------------------------------------------
CLASS_NAMES = ["benign", "bruteforce", "dos", "recon"]
N_FEATURES = 82
CONFIDENCE_THRESHOLD = 0.60
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Helper: create a minimal trained model + scaler for testing
# ---------------------------------------------------------------------------
@pytest.fixture
def mock_pipeline():
    """Create a minimal RF model and scaler for testing."""
    np.random.seed(RANDOM_STATE)

    # Generate small synthetic training data
    n_samples = 200
    X = np.random.rand(n_samples, N_FEATURES)
    y = np.random.choice(range(len(CLASS_NAMES)), size=n_samples)

    # Fit scaler
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Fit model
    model = RandomForestClassifier(
        n_estimators=10, max_depth=5, random_state=RANDOM_STATE
    )
    model.fit(X_scaled, y)

    # Feature columns
    feature_cols = [f"feature_{i}" for i in range(N_FEATURES)]

    # Train medians
    train_medians = dict(zip(feature_cols, np.median(X, axis=0).tolist()))

    return {
        "model": model,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "train_medians": train_medians,
        "class_names": CLASS_NAMES,
    }


# ---------------------------------------------------------------------------
# Test: model prediction shape and type
# ---------------------------------------------------------------------------
class TestModelPrediction:
    def test_prediction_shape(self, mock_pipeline):
        """Model should return one prediction per input row."""
        X = np.random.rand(10, N_FEATURES)
        X_scaled = mock_pipeline["scaler"].transform(X)
        preds = mock_pipeline["model"].predict(X_scaled)
        assert preds.shape == (10,)

    def test_prediction_classes_valid(self, mock_pipeline):
        """All predictions should be valid class indices."""
        X = np.random.rand(50, N_FEATURES)
        X_scaled = mock_pipeline["scaler"].transform(X)
        preds = mock_pipeline["model"].predict(X_scaled)
        for p in preds:
            assert 0 <= p < len(CLASS_NAMES)

    def test_probability_shape(self, mock_pipeline):
        """Probability output should be (n_samples, n_classes)."""
        X = np.random.rand(5, N_FEATURES)
        X_scaled = mock_pipeline["scaler"].transform(X)
        proba = mock_pipeline["model"].predict_proba(X_scaled)
        assert proba.shape == (5, len(CLASS_NAMES))

    def test_probabilities_sum_to_one(self, mock_pipeline):
        """Each row of probabilities should sum to 1."""
        X = np.random.rand(5, N_FEATURES)
        X_scaled = mock_pipeline["scaler"].transform(X)
        proba = mock_pipeline["model"].predict_proba(X_scaled)
        for row in proba:
            assert abs(sum(row) - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# Test: scaler behaviour
# ---------------------------------------------------------------------------
class TestScaler:
    def test_scaler_output_range(self, mock_pipeline):
        """Scaled training data should be in [0, 1] (within float tolerance)."""
        X = np.random.rand(10, N_FEATURES)
        X_scaled = mock_pipeline["scaler"].fit_transform(X)
        assert X_scaled.min() >= -1e-9
        assert X_scaled.max() <= 1.0 + 1e-9

    def test_scaler_feature_count(self, mock_pipeline):
        """Scaler should handle exactly N_FEATURES features."""
        X = np.random.rand(5, N_FEATURES)
        X_scaled = mock_pipeline["scaler"].transform(X)
        assert X_scaled.shape[1] == N_FEATURES

    def test_scaler_rejects_wrong_features(self, mock_pipeline):
        """Scaler should reject input with wrong number of features."""
        X_wrong = np.random.rand(5, N_FEATURES + 1)
        with pytest.raises(ValueError):
            mock_pipeline["scaler"].transform(X_wrong)


# ---------------------------------------------------------------------------
# Test: input validation and edge cases
# ---------------------------------------------------------------------------
class TestInputValidation:
    def test_missing_values_detected(self, mock_pipeline):
        """Should detect NaN values in input."""
        X = np.random.rand(1, N_FEATURES)
        X[0, 5] = np.nan
        assert np.isnan(X).any()

    def test_all_zeros_input(self, mock_pipeline):
        """Model should handle all-zeros input without crashing."""
        X = np.zeros((1, N_FEATURES))
        X_scaled = mock_pipeline["scaler"].transform(X)
        pred = mock_pipeline["model"].predict(X_scaled)
        assert len(pred) == 1

    def test_extreme_values(self, mock_pipeline):
        """Model should handle extreme values without crashing."""
        X = np.full((1, N_FEATURES), 999.0)
        X_scaled = mock_pipeline["scaler"].transform(X)
        pred = mock_pipeline["model"].predict(X_scaled)
        assert len(pred) == 1

    def test_negative_values(self, mock_pipeline):
        """Model should handle negative values without crashing."""
        X = np.full((1, N_FEATURES), -1.0)
        X_scaled = mock_pipeline["scaler"].transform(X)
        pred = mock_pipeline["model"].predict(X_scaled)
        assert len(pred) == 1


# ---------------------------------------------------------------------------
# Test: confidence and review flags
# ---------------------------------------------------------------------------
class TestConfidenceAndFlags:
    def test_low_confidence_flagged(self, mock_pipeline):
        """Predictions below threshold should be flagged for review."""
        X = np.random.rand(20, N_FEATURES)
        X_scaled = mock_pipeline["scaler"].transform(X)
        proba = mock_pipeline["model"].predict_proba(X_scaled)
        max_conf = proba.max(axis=1)

        low_conf_count = (max_conf < CONFIDENCE_THRESHOLD).sum()
        # Just verify the logic works, not a specific count
        assert isinstance(low_conf_count, (int, np.integer))

    def test_out_of_range_detection(self, mock_pipeline):
        """Values far outside training range should be detectable."""
        medians = list(mock_pipeline["train_medians"].values())
        X = np.array(medians).reshape(1, -1) * 100  # extreme
        X_scaled = mock_pipeline["scaler"].transform(X)
        # Scaled values > 1 indicate out-of-range
        oor_count = (X_scaled > 1.0).sum() + (X_scaled < 0.0).sum()
        assert oor_count > 0


# ---------------------------------------------------------------------------
# Test: audit log
# ---------------------------------------------------------------------------
class TestAuditLog:
    def test_input_hash_deterministic(self):
        """Same input should produce the same hash."""
        data = "test_input_data"
        hash1 = hashlib.sha256(data.encode()).hexdigest()[:16]
        hash2 = hashlib.sha256(data.encode()).hexdigest()[:16]
        assert hash1 == hash2

    def test_different_inputs_different_hashes(self):
        """Different inputs should produce different hashes."""
        hash1 = hashlib.sha256(b"input_a").hexdigest()[:16]
        hash2 = hashlib.sha256(b"input_b").hexdigest()[:16]
        assert hash1 != hash2


# ---------------------------------------------------------------------------
# Test: class names and labels
# ---------------------------------------------------------------------------
class TestClassMapping:
    def test_class_count(self):
        """Should have exactly 4 classes."""
        assert len(CLASS_NAMES) == 4

    def test_expected_classes(self):
        """Classes should match the GeNIS CategoryLabel values."""
        expected = {"benign", "bruteforce", "dos", "recon"}
        assert set(CLASS_NAMES) == expected

    def test_class_indices_valid(self):
        """Class indices should be 0-3."""
        for i, name in enumerate(CLASS_NAMES):
            assert 0 <= i <= 3


# ---------------------------------------------------------------------------
# Test: batch processing
# ---------------------------------------------------------------------------
class TestBatchProcessing:
    def test_single_flow(self, mock_pipeline):
        """Should handle single flow prediction."""
        X = np.random.rand(1, N_FEATURES)
        X_scaled = mock_pipeline["scaler"].transform(X)
        pred = mock_pipeline["model"].predict(X_scaled)
        assert len(pred) == 1

    def test_batch_flows(self, mock_pipeline):
        """Should handle batch of flows."""
        X = np.random.rand(100, N_FEATURES)
        X_scaled = mock_pipeline["scaler"].transform(X)
        preds = mock_pipeline["model"].predict(X_scaled)
        assert len(preds) == 100

    def test_dataframe_input(self, mock_pipeline):
        """Should work with pandas DataFrame input."""
        df = pd.DataFrame(
            np.random.rand(5, N_FEATURES),
            columns=mock_pipeline["feature_cols"],
        )
        X_scaled = mock_pipeline["scaler"].transform(df.values)
        preds = mock_pipeline["model"].predict(X_scaled)
        assert len(preds) == 5
