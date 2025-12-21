import torch.nn as nn
import torch
from transformers import AutoModelForImageClassification
from huggingface_hub import PyTorchModelHubMixin
import torch.nn.functional as F
from sklearn.neighbors import KNeighborsRegressor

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
    def __init__(self, model_name="google/efficientnet-b0", num_classes=2, embed_dim=256):
        super().__init__()

        self.backbone = AutoModelForImageClassification.from_pretrained(model_name)

        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Identity()
        self.proj = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, embed_dim)
            )
        
        M = 3219 # Number of training samples
        D = 256  # Dimension of the feature embeddings
        self.register_buffer("knn_train_feats", torch.empty(M, D), persistent=True)
        self.register_buffer("knn_train_coords", torch.empty(M, 2), persistent=True)
    
    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(images).logits
        feats = self.proj(feats)
        feats = F.normalize(feats, dim=1)
        return feats

    def forward(self, x):
        outputs = self.backbone(x).logits
        feats = self.proj(outputs)
        feats = F.normalize(feats, dim=-1)
        return feats

    @torch.no_grad()
    def predict(self, x):
        knn = KNeighborsRegressor(n_neighbors=3, metric="cosine", weights='distance')
        knn.fit(self.knn_train_feats, self.knn_train_coords)

        outputs = []
        for image in x:
            pred_feats = self.encode(image.unsqueeze(0))[0]
            pred_coords = knn.predict(pred_feats.detach().cpu().numpy().reshape(1, -1))[0]
            pred_coords = torch.from_numpy(pred_coords).float()
            preds = pred_coords * torch.tensor([lat_std, lon_std]) + torch.tensor([lat_mean, lon_mean])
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


