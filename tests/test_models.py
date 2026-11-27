import numpy as np
import pytest
import torch

from leuko.modeling.architectures import large_cnn, small_cnn
from leuko.modeling.predict import fit_temperature, macro, risk_curve, threshold_for_coverage
from leuko.plots import gradcam, occlude, small_gradcam


@pytest.mark.parametrize(
    "small,side,channels", [(True, 96, 3), (True, 128, 3), (False, 96, 3), (False, 96, 30)]
)
def test_model_and_explanation(small, side, channels):
    torch.set_num_threads(2)
    net = (small_cnn(18) if small else large_cnn(18, channels)).eval()
    x = torch.rand(1, channels, side, side)
    assert net(x).shape == (1, 18)
    cam = (small_gradcam if small else gradcam)(net, x, 2)
    assert cam.shape == (side, side) and np.isfinite(cam).all()
    strips = np.indices((side, side))[0] // (side // 3 + 1)
    masks = [strips == i for i in range(3)]
    area, delta, flipped = occlude(net, x, masks, cam, 2, np.random.default_rng(42))
    assert area == int(0.10 * side * side)
    assert delta.shape == flipped.shape == (5,)
    assert np.isfinite(delta).all()


def test_selective_metrics():
    scores = np.array([0.9, 0.8, 0.8, 0.3])
    valid = np.array([True, True, False, False])
    coverage, error = risk_curve(scores, valid)
    np.testing.assert_allclose(coverage, [0.25, 0.75, 1])
    np.testing.assert_allclose(error, [0, 1 / 3, 0.5])
    assert threshold_for_coverage(scores, 0.5) == 0.8
    assert macro(np.array([0, 0, 1, 1]), np.array([0, 0, 0, 0])) == pytest.approx(1 / 3)
    logits = torch.tensor([[4.0, 0.0], [4.0, 0.0]])
    labels = np.array([0, 1])
    t = fit_temperature(logits, labels)
    assert t > 1 and torch.equal(logits.argmax(1), (logits / t).argmax(1))
