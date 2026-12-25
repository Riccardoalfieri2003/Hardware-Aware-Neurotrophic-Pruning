"""Fine-tune a pruned (or prepared) YOLOv8 model with the Ultralytics trainer.

Why this is needed: `YOLO(...).train()` rebuilds the network from its YAML and copies
over only the weights whose shapes still match. On a pruned model that silently gives
back the dense architecture. The trainer below trains the module you pass in.

    trainer_cls = trainer_for(pruned_model)
    trainer = trainer_cls(overrides={"model": "yolov8n.pt", "data": "VOC.yaml", ...})
    trainer.train()

`overrides["model"]` is only used by Ultralytics for bookkeeping; its weights are not
loaded. The dataset must have the same number of classes as the module.
"""

from __future__ import annotations

import copy

import torch.nn as nn
from ultralytics.models.yolo.detect import DetectionTrainer

from .depgraph import unwrap_detection_model


def trainer_for(model: nn.Module) -> type[DetectionTrainer]:
    """Return a DetectionTrainer subclass that trains a copy of `model` as it is."""
    module = unwrap_detection_model(model)

    class _ArchitecturePreservingTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if module.model[-1].nc != self.data["nc"]:
                raise ValueError(
                    f"Model predicts {module.model[-1].nc} classes but the dataset has "
                    f"{self.data['nc']}. Adapt the dense model to the dataset before pruning."
                )
            return copy.deepcopy(module).float()

    return _ArchitecturePreservingTrainer
