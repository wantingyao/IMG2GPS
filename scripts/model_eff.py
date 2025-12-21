import torch.nn as nn
import torch
from transformers import AutoModelForImageClassification
from huggingface_hub import PyTorchModelHubMixin

lat_mean = 39.95166495519515
lat_std = 0.0005917590946748893
lon_mean = -75.19144050123701
lon_std = 0.0006633754441597063

class Model(nn.Module, PyTorchModelHubMixin):
    """
    Template model for the leaderboard.

    Requirements:
    - Must be instantiable with no arguments (called by the evaluator).
    - Must implement `predict(batch)` which receives an iterable of inputs and
      returns a list of predictions (labels).
    - Must implement `eval()` to place the model in evaluation mode.
    - If you use PyTorch, submit a state_dict to be loaded via `load_state_dict`
    """

    def __init__(self, model_name="google/efficientnet-b0", num_classes=2):
        super().__init__()

        self.backbone = AutoModelForImageClassification.from_pretrained(model_name)

        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Identity()
        self.proj = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
            )

    def predict(self, x):
        outputs = []
        for image in x:
            output = self.proj(self.backbone(image.unsqueeze(0)).logits)[0]
            preds = output.cpu() * torch.tensor([lat_std, lon_std]) + torch.tensor([lat_mean, lon_mean])
            outputs.append(preds)
        return outputs
    
    def eval(self) -> None:
        return None


def get_model() -> Model:
    """
    Factory function required by the evaluator.
    Returns an uninitialized model instance. The evaluator may optionally load
    weights (if provided) before calling predict(...).
    """
    return Model()


