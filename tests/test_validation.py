import numpy as np

from satmask.raster.mask import compute_overlap_metrics


def test_compute_overlap_metrics_perfect():
    gt = np.zeros((10, 10), dtype=bool)
    gt[2:5, 3:6] = True
    pred = gt.copy()
    m = compute_overlap_metrics(gt, pred)
    assert m["iou"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0


def test_compute_overlap_metrics_partial():
    gt = np.zeros((10, 10), dtype=bool)
    gt[2:5, 3:6] = True
    pred = np.zeros_like(gt)
    pred[2:4, 3:6] = True
    m = compute_overlap_metrics(gt, pred)
    assert 0.0 < m["iou"] < 1.0
    assert 0.0 < m["precision"] <= 1.0
    assert 0.0 < m["recall"] <= 1.0
