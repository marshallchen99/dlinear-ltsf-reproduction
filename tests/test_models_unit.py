"""Side-effect-free unit tests for PyTorch models, decomposition, RevIN, and training utilities."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from models import (  # noqa: E402
    MODEL_REGISTRY,
    RevIN,
    SeriesDecomp,
    build_model,
)
from utils.metrics import MAE, MSE  # noqa: E402


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class TestModelsAndComponents(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2021)
        np.random.seed(2021)

    def test_all_registered_models_forward_shapes(self):
        B, L, T, C = 4, 96, 24, 7
        x = torch.randn(B, L, C)
        for name in MODEL_REGISTRY:
            for individual in (False, True):
                model = build_model(name, L, T, C, individual=individual)
                y = model(x)
                self.assertEqual(tuple(y.shape), (B, T, C), f"{name} ind={individual}")
                self.assertTrue(torch.isfinite(y).all(), f"non-finite output for {name}")

    def test_build_model_case_insensitive_and_invalid_raises(self):
        m = build_model("dlinear", 32, 16, 3)
        self.assertEqual(tuple(m(torch.randn(2, 32, 3)).shape), (2, 16, 3))
        with self.assertRaises(KeyError):
            build_model("NonExistentModel", 32, 16, 3)

    def test_series_decomp_exact_reconstruction_and_linear_trend(self):
        x = torch.randn(4, 96, 7)
        for k in (5, 25, 49):
            seasonal, trend = SeriesDecomp(kernel_size=k)(x)
            self.assertEqual(seasonal.shape, x.shape)
            self.assertEqual(trend.shape, x.shape)
            err = float((seasonal + trend - x).abs().max())
            self.assertLess(err, 1e-5, f"kernel={k} err={err}")

        # Pure linear ramp -> interior seasonal component must vanish
        ramp = torch.arange(96, dtype=torch.float32).view(1, 96, 1).repeat(2, 1, 3)
        seasonal, _ = SeriesDecomp(kernel_size=25)(ramp)
        self.assertLess(float(seasonal[:, 25:-25, :].abs().mean()), 1e-5)

    def test_revin_invertibility_and_constant_series_stability(self):
        x = torch.randn(4, 96, 7) * 5.0 + 12.0
        for affine in (False, True):
            revin = RevIN(num_features=7, affine=affine)
            x_norm = revin(x, "norm")
            x_back = revin(x_norm, "denorm")
            self.assertLess(float((x_back - x).detach().abs().max()), 1e-4)

        # Constant channel must not produce NaN/Inf
        const = torch.full((2, 48, 3), 7.5)
        revin = RevIN(num_features=3, affine=True)
        out = revin(revin(const, "norm"), "denorm")
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess(float((out - const).detach().abs().max()), 1e-4)

        with self.assertRaises(ValueError):
            revin(const, "bad_mode")

    def test_linear_family_closed_form_param_counts(self):
        L, T, C = 96, 96, 7
        self.assertEqual(count_trainable_params(build_model("Linear", L, T, C, individual=False)), L * T + T)
        self.assertEqual(count_trainable_params(build_model("NLinear", L, T, C, individual=False)), L * T + T)
        self.assertEqual(count_trainable_params(build_model("DLinear", L, T, C, individual=False)), 2 * (L * T + T))
        self.assertEqual(count_trainable_params(build_model("DLinear", L, T, C, individual=True)), 2 * C * (L * T + T))
        self.assertEqual(
            count_trainable_params(build_model("DLinear-RevIN", L, T, C, individual=False, affine=True)),
            2 * (L * T + T) + 2 * C,
        )

    def test_dlinear_and_revin_fit_synthetic_signal(self):
        L, T, C = 48, 24, 3
        t = torch.linspace(0, 6 * np.pi, L + T)
        series = torch.stack([torch.sin(t) + 0.05 * t, torch.cos(1.5 * t), torch.sin(2.0 * t)], dim=-1)
        x = series[:L].unsqueeze(0).repeat(8, 1, 1)
        y = series[L:].unsqueeze(0).repeat(8, 1, 1)

        for name in ("DLinear", "DLinear-RevIN"):
            model = build_model(name, L, T, C)
            opt = torch.optim.Adam(model.parameters(), lr=0.02)
            loss_fn = nn.MSELoss()
            loss_init = float(loss_fn(model(x), y).item())
            for _ in range(120):
                opt.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                opt.step()
            loss_final = float(loss_fn(model(x), y).item())
            self.assertLess(loss_final, loss_init * 0.05, f"{name} did not converge")

    def test_metrics_exact(self):
        pred = np.array([1.0, 2.0, 3.0, 4.0])
        true = np.array([1.0, 3.0, 2.0, 6.0])
        # errors = [0, -1, 1, -2] -> MSE = 6/4 = 1.5, MAE = 4/4 = 1.0
        self.assertAlmostEqual(float(MSE(pred, true)), 1.5, places=6)
        self.assertAlmostEqual(float(MAE(pred, true)), 1.0, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
