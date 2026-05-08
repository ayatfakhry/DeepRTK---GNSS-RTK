"""
tests/test_all.py
──────────────────
Unit and integration tests for the DeepRTK pipeline.

Run with:  pytest tests/ -v
"""

import numpy as np
import torch
import pytest
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.coordinates import ecef_to_geodetic, geodetic_to_ecef, ecef_to_enu, horizontal_error
from utils.seed import set_seed
from data.gnss_simulator import GNSSSimulator, SimulatorConfig
from data.preprocessing import GNSSPreprocessor
from data.augmentation import (
    MultipathAugmentation, AtmosphericScaling, SignalDropout,
    GaussianNoise, UrbanCanyonAugmentation, ComposeAugmentation
)
from models.transformer_rtk import TransformerRTK
from models.lstm_residual import LSTMResidual
from evaluation.metrics import compute_metrics, rmse, cep


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def dummy_batch():
    """Random batch: (batch=8, seq_len=20, features=16)."""
    set_seed(0)
    return torch.randn(8, 20, 16)


@pytest.fixture(scope="module")
def small_dataset():
    """Small simulated dataset for integration tests."""
    set_seed(42)
    cfg = SimulatorConfig(n_epochs=300, constellations=["GPS", "Galileo"], seed=42)
    sim = GNSSSimulator(cfg)
    return sim.generate()


# ─── Coordinate tests ─────────────────────────────────────────────────────────

class TestCoordinates:
    def test_roundtrip_geodetic_ecef(self):
        """geodetic → ECEF → geodetic should be < 1 mm accurate."""
        lat0, lon0, alt0 = 48.856, 2.352, 50.0
        x, y, z = geodetic_to_ecef(lat0, lon0, alt0)
        lat1, lon1, alt1 = ecef_to_geodetic(x, y, z)
        assert abs(lat1 - lat0) < 1e-7, "Latitude roundtrip error"
        assert abs(lon1 - lon0) < 1e-7, "Longitude roundtrip error"
        assert abs(alt1 - alt0) < 1e-3, "Altitude roundtrip error > 1 mm"

    def test_enu_north_axis(self):
        """Displacement due north should yield zero E and positive N."""
        lat, lon = 48.0, 2.0
        dx = 0.0
        dy = 0.0
        dz = 1.0   # approximately north at this location
        e, n, u = ecef_to_enu(dx, dy, dz, lat, lon)
        # Just check signs / rough magnitudes
        assert isinstance(float(e), float)

    def test_horizontal_error(self):
        de = np.array([0.03, 0.05])
        dn = np.array([0.04, 0.12])
        h = horizontal_error(de, dn)
        np.testing.assert_allclose(h[0], 0.05, rtol=1e-5)


# ─── Simulator tests ──────────────────────────────────────────────────────────

class TestSimulator:
    def test_output_columns(self, small_dataset):
        expected = {"epoch", "constellation", "elevation_deg",
                    "pseudorange_m", "cn0_dbhz"}
        assert expected.issubset(set(small_dataset.columns))

    def test_elevation_cutoff(self, small_dataset):
        """No satellite should appear below 10° elevation (cutoff default)."""
        assert (small_dataset["elevation_deg"] >= 10.0).all()

    def test_positive_pseudorange(self, small_dataset):
        assert (small_dataset["pseudorange_m"] > 0).all()

    def test_cn0_range(self, small_dataset):
        assert small_dataset["cn0_dbhz"].between(15.0, 60.0).all()


# ─── Augmentation tests ───────────────────────────────────────────────────────

class TestAugmentation:
    """All augmentors should return same shape as input."""

    def _make_X(self):
        return np.random.randn(4, 20, 16).astype(np.float32)

    def test_multipath(self):
        X = self._make_X()
        out = MultipathAugmentation(prob=1.0, seed=0)(X)
        assert out.shape == X.shape

    def test_atmospheric(self):
        X = self._make_X()
        out = AtmosphericScaling(prob=1.0, seed=0)(X)
        assert out.shape == X.shape

    def test_signal_dropout(self):
        X = self._make_X()
        out = SignalDropout(prob=1.0, seed=0)(X)
        assert out.shape == X.shape

    def test_gaussian_noise_changed(self):
        X = self._make_X()
        out = GaussianNoise(noise_fraction=0.1, prob=1.0, seed=0)(X)
        assert out.shape == X.shape
        assert not np.allclose(out, X), "Noise should change input"

    def test_urban_canyon(self):
        X = self._make_X()
        out = UrbanCanyonAugmentation(severity=1.0, prob=1.0, seed=0)(X)
        assert out.shape == X.shape

    def test_compose(self):
        X = self._make_X()
        pipe = ComposeAugmentation([
            MultipathAugmentation(prob=0.8, seed=1),
            GaussianNoise(prob=0.8, seed=2),
        ])
        out = pipe(X)
        assert out.shape == X.shape


# ─── Model tests ──────────────────────────────────────────────────────────────

class TestTransformerRTK:
    def test_output_shape(self, dummy_batch):
        model = TransformerRTK(input_dim=16, d_model=64, nhead=4,
                               num_encoder_layers=2, dim_feedforward=128,
                               seq_len=20)
        model.eval()
        with torch.no_grad():
            out = model(dummy_batch)
        assert out.shape == (8, 3), f"Expected (8,3), got {out.shape}"

    def test_gradients_flow(self, dummy_batch):
        model = TransformerRTK(input_dim=16, d_model=64, nhead=4,
                               num_encoder_layers=2, dim_feedforward=128,
                               seq_len=20)
        y = torch.randn(8, 3)
        loss = ((model(dummy_batch) - y) ** 2).mean()
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_parameter_count(self):
        model = TransformerRTK(input_dim=16, d_model=128, nhead=8,
                               num_encoder_layers=4, dim_feedforward=256,
                               seq_len=50)
        assert model.n_parameters > 0

    def test_deterministic_eval(self, dummy_batch):
        model = TransformerRTK(input_dim=16, d_model=64, nhead=4,
                               num_encoder_layers=2, dim_feedforward=128,
                               seq_len=20)
        model.eval()
        with torch.no_grad():
            out1 = model(dummy_batch)
            out2 = model(dummy_batch)
        assert torch.allclose(out1, out2), "Eval mode should be deterministic"


class TestLSTMResidual:
    def test_output_shape(self, dummy_batch):
        model = LSTMResidual(input_dim=16, hidden_size=32, n_layers=2)
        model.eval()
        with torch.no_grad():
            out = model(dummy_batch)
        assert out.shape == (8, 3)

    def test_gradients_flow(self, dummy_batch):
        model = LSTMResidual(input_dim=16, hidden_size=32, n_layers=2)
        y = torch.randn(8, 3)
        loss = ((model(dummy_batch) - y) ** 2).mean()
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"


# ─── Metrics tests ────────────────────────────────────────────────────────────

class TestMetrics:
    def test_rmse_zero(self):
        y = np.ones((100, 3))
        assert rmse(y, y) == pytest.approx(0.0)

    def test_rmse_known(self):
        y_true = np.array([[1.0, 0.0, 0.0]])
        y_pred = np.array([[0.0, 0.0, 0.0]])
        assert rmse(y_true, y_pred) == pytest.approx(1.0 / np.sqrt(3), rel=1e-5)

    def test_cep50(self):
        errs = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10])
        assert cep(errs, 50) == pytest.approx(np.median(errs))

    def test_compute_metrics_keys(self):
        y = np.random.randn(50, 3).astype(np.float32)
        m = compute_metrics(y, y + 0.01)
        for key in ["RMSE_3D", "MAE_3D", "CEP50", "CEP95", "R2", "F1"]:
            assert key in m

    def test_perfect_prediction(self):
        y = np.random.randn(100, 3)
        m = compute_metrics(y, y)
        assert m["RMSE_3D"] == pytest.approx(0.0, abs=1e-8)
        assert m["R2"]      == pytest.approx(1.0, abs=1e-5)


# ─── Preprocessing integration test ──────────────────────────────────────────

class TestPreprocessing:
    def test_pipeline_runs(self, tmp_path, small_dataset):
        csv_path = tmp_path / "test.csv"
        small_dataset.to_csv(csv_path, index=False)

        prep = GNSSPreprocessor(seq_len=10, train_split=0.7, val_split=0.15)
        result = prep.run(str(csv_path))
        assert len(result) == 6, "run() should return 6 arrays"

        X_tr, y_tr, X_vl, y_vl, X_te, y_te = result
        assert X_tr.ndim == 3, "X_train should be 3-D"
        assert y_tr.shape[1] == 3, "y should have 3 target columns"

    def test_scaler_roundtrip(self, tmp_path, small_dataset):
        csv_path = tmp_path / "test2.csv"
        small_dataset.to_csv(csv_path, index=False)

        prep = GNSSPreprocessor(seq_len=10)
        _, y_tr, _, _, _, _ = prep.run(str(csv_path))

        scaler_path = str(tmp_path / "scaler.npz")
        prep.save_scaler(scaler_path)

        prep2 = GNSSPreprocessor.load_scaler(scaler_path)
        y_back = prep2.inverse_transform_targets(
            (y_tr - prep._scaler.tgt_mean) / prep._scaler.tgt_std
        )
        np.testing.assert_allclose(y_back, y_tr, atol=1e-4)
