import torch
import torch.nn as nn
from transformers import AutoModelForImageClassification
from huggingface_hub import PyTorchModelHubMixin
import torch.nn.functional as F
from sklearn.neighbors import KNeighborsRegressor
import vision_transformer as vits

lat_mean = 39.95167462339151
lat_std = 0.0006090376530425164
lon_mean = -75.19140697640188
lon_std = 0.0007036654016022938

class ResNet(nn.Module, PyTorchModelHubMixin):
    def __init__(self, model_name="microsoft/resnet-18", num_classes=2):
        super().__init__()

        self.backbone = AutoModelForImageClassification.from_pretrained(model_name)

        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()

        self.proj =  nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.proj(self.backbone(x).logits)

    def save_model(self, save_path):
        """Save model locally using the Hugging Face format."""
        self.save_pretrained(save_path)

    def push_model(self, repo_name):
        """Push the model to the Hugging Face Hub."""
        self.push_to_hub(repo_name)


class EfficientNet(nn.Module, PyTorchModelHubMixin):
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

    def forward(self, x):
        outputs = self.backbone(x).logits
        return self.proj(outputs)
    
class EfficientNet_KNN(nn.Module, PyTorchModelHubMixin):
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
        knn = KNeighborsRegressor(n_neighbors=5, metric="cosine", weights='distance')
        knn.fit(self.knn_train_feats, self.knn_train_coords)

        outputs = []
        for image in x:
            pred_feats = self.encode(image.unsqueeze(0))[0]
            pred_coords = knn.predict(pred_feats.detach().cpu().numpy().reshape(1, -1))[0]
            pred_coords = torch.from_numpy(pred_coords).float()
            preds = pred_coords * torch.tensor([lat_std, lon_std]) + torch.tensor([lat_mean, lon_mean])
            outputs.append(preds)
        return outputs

class ViT_KNN(nn.Module, PyTorchModelHubMixin):
    def __init__(self):
        super().__init__()

        self.backbone = vits.__dict__['vit_small'](patch_size=8, num_classes=0)
        
        M = 3219 # Number of training samples
        D = 384  # Dimension of the feature embeddings
        self.register_buffer("knn_train_feats", torch.empty(M, D), persistent=True)
        self.register_buffer("knn_train_coords", torch.empty(M, 2), persistent=True)

    def forward(self, x):
        feats = self.backbone(x)
        return feats
    
    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(images)
        return feats
    
    @torch.no_grad()
    def predict(self, x):
        knn = KNeighborsRegressor(n_neighbors=5, metric="cosine", weights='distance')
        knn.fit(self.knn_train_feats, self.knn_train_coords)

        outputs = []
        for image in x:
            pred_feats = self.encode(image.unsqueeze(0))[0]
            pred_coords = knn.predict(pred_feats.detach().cpu().numpy().reshape(1, -1))[0]
            pred_coords = torch.from_numpy(pred_coords).float()
            preds = pred_coords * torch.tensor([lat_std, lon_std]) + torch.tensor([lat_mean, lon_mean])
            outputs.append(preds)
        return outputs