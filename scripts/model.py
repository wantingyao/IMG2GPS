import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification
from huggingface_hub import login, PyTorchModelHubMixin
from geopy.distance import geodesic
from torch.optim.lr_scheduler import StepLR
import torch.nn.functional as F
from PIL import Image
from sklearn.neighbors import KNeighborsRegressor
import vision_transformer as vits

lat_mean = 39.95167462339151
lat_std = 0.0006090376530425164
lon_mean = -75.19140697640188
lon_std = 0.0007036654016022938

class CustomResNetModel(nn.Module, PyTorchModelHubMixin):
    def __init__(self, model_name="microsoft/resnet-18", num_classes=2):
        super().__init__()

        # Load pre-trained ResNet model from Hugging Face
        self.backbone = AutoModelForImageClassification.from_pretrained(model_name)
        # print(self.resnet)
        # Access the Linear layer within the Sequential classifier
        in_features = self.backbone.classifier[1].in_features  # Accessing the Linear layer within the Sequential

        # Modify the classifier layer to have the desired number of output classes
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


class CustomEfficientNetModel(nn.Module, PyTorchModelHubMixin):
    def __init__(self, model_name="google/efficientnet-b3", num_classes=2):
        super().__init__()

        # Load pre-trained ResNet model from Hugging Face
        self.backbone = AutoModelForImageClassification.from_pretrained(model_name)
        # self.backbone = models.efficientnet_v2_s(pretrained=True)
        # self.backbone = timm.create_model('efficientnet_b2', pretrained=True)
        # print(self.backbone)
        # Access the Linear layer within the Sequential classifier
        # in_features = self.backbone.classifier.in_features  # Accessing the Linear layer within the Sequential
        in_features = self.backbone.classifier.in_features

        # Modify the classifier layer to have the desired number of output classes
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
    
class CustomEfficientNetKnnModel(nn.Module, PyTorchModelHubMixin):
    def __init__(self, model_name="google/efficientnet-b0", num_classes=2, embed_dim=256):
        super().__init__()

        # Load pre-trained ResNet model from Hugging Face
        self.backbone = AutoModelForImageClassification.from_pretrained(model_name)
        # print(self.efficientnet)
        # Access the Linear layer within the Sequential classifier
        in_features = self.backbone.classifier.in_features  # Accessing the Linear layer within the Sequential

        # Modify the classifier layer to have the desired number of output classes
        self.backbone.classifier = nn.Identity()
        self.proj = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, embed_dim)
            )
        
        M = 3219
        D = 256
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

def apply_lora_to_vit(vit: nn.Module, r=8, alpha=16, dropout=0.1,
                      lora_on_qkv=True, lora_on_proj=True):
    for p in vit.parameters():
        p.requires_grad = False

    target_blocks = vit.blocks[-4:]

    for blk in target_blocks:
        if lora_on_qkv:
            blk.attn.qkv = vits.LoRALinear(blk.attn.qkv, r=r, alpha=alpha, dropout=dropout)
        if lora_on_proj:
            blk.attn.proj = vits.LoRALinear(blk.attn.proj, r=r, alpha=alpha, dropout=dropout)

    for n, p in vit.named_parameters():
        if "lora_" in n:
            p.requires_grad = True

    return vit

class ViT_KNN(nn.Module, PyTorchModelHubMixin):
    def __init__(self, model_name="google/efficientnet-b0", num_classes=2, embed_dim=256):
        super().__init__()

        # Load pre-trained ResNet model from Hugging Face
        self.backbone = vits.__dict__['vit_small'](patch_size=8, num_classes=0)
        # self.backbone = apply_lora_to_vit(
        #     self.backbone,
        #     r=8,
        #     alpha=8,
        #     dropout=0.1,
        #     lora_on_qkv=True,
        #     lora_on_proj=True
        # )
        
        M = 3219
        D = 384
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

class EFF_KNN(nn.Module, PyTorchModelHubMixin):
    def __init__(self, model_name="google/efficientnet-b0", num_classes=2, embed_dim=256):
        super().__init__()

        # Load pre-trained ResNet model from Hugging Face
        self.backbone = AutoModelForImageClassification.from_pretrained(model_name)
        
        M = 3219
        D = 1000
        self.register_buffer("knn_train_feats", torch.empty(M, D), persistent=True)
        self.register_buffer("knn_train_coords", torch.empty(M, 2), persistent=True)

    def forward(self, x):
        feats = self.backbone(x)
        return feats

class ViT(nn.Module, PyTorchModelHubMixin):
    def __init__(self, model_name="google/efficientnet-b0", num_classes=2, embed_dim=256):
        super().__init__()

        # Load pre-trained ResNet model from Hugging Face
        self.backbone = vits.__dict__['vit_small'](patch_size=8, num_classes=0)
        self.backbone = apply_lora_to_vit(
            self.backbone,
            r=8,
            alpha=8,
            dropout=0.1,
            lora_on_qkv=True,
            lora_on_proj=True
        )
        
        self.proj = nn.Sequential(
            nn.Linear(384, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
            )

    def forward(self, x):
        outputs = self.backbone(x)
        return self.proj(outputs)