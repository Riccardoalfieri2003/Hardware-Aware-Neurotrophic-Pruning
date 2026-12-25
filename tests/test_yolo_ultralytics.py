"""Do pruned models still work with Ultralytics val / export / train?

Slow tests, off by default:  pytest tests/ --run-slow
They use coco8 (8 images, downloaded once), so the mAP values are meaningless:
these only check that the pipeline runs.
"""

import numpy as np
import pytest
import torch
from ultralytics import YOLO

from src.common import apply_physical_pruning, build_depgraph, prepare_model, save_pruned_checkpoint
from src.common.trainer import trainer_for

from yolo_helpers import load_dense, predict, random_mask

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def pruned_checkpoint(model_name, imgsz, tmp_path_factory):
    x = torch.rand(1, 3, imgsz, imgsz)
    prepared = prepare_model(load_dense(model_name))
    group_map = build_depgraph(prepared, x)[0]
    mask = random_mask(group_map)
    pruned = apply_physical_pruning(prepared, group_map, mask, x)
    path = tmp_path_factory.mktemp(model_name) / "pruned.pt"
    return save_pruned_checkpoint(pruned, path, mask)


def test_val(pruned_checkpoint, imgsz, device, tmp_path):
    metrics = YOLO(pruned_checkpoint).val(
        data="coco8.yaml", imgsz=imgsz, batch=4, device=device, workers=0,
        plots=False, project=str(tmp_path),
    )
    assert np.isfinite(metrics.box.map)


def test_onnx_export_matches_pytorch(pruned_checkpoint, imgsz):
    import onnxruntime as ort

    onnx_path = YOLO(pruned_checkpoint).export(format="onnx", imgsz=imgsz, device="cpu")
    x = torch.rand(1, 3, imgsz, imgsz)
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    out = session.run(None, {session.get_inputs()[0].name: x.numpy()})[0]
    expected = predict(YOLO(pruned_checkpoint).model.float(), x)
    np.testing.assert_allclose(out, expected.numpy(), rtol=1e-3, atol=1e-2)


def test_one_epoch_keeps_pruned_architecture(pruned_checkpoint, model_name, imgsz, device, tmp_path):
    model = YOLO(pruned_checkpoint).model
    shapes = [p.shape for p in model.parameters()]
    trainer = trainer_for(model)(overrides=dict(
        model=f"{model_name}.pt", data="coco8.yaml", epochs=1, imgsz=imgsz, batch=4,
        device=device, workers=0, amp=False, plots=False, project=str(tmp_path),
    ))
    trainer.train()
    assert [p.shape for p in trainer.model.parameters()] == shapes
    assert [p.shape for p in YOLO(trainer.last).model.parameters()] == shapes
