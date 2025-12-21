import os
import numpy as np

from datasets import load_dataset
import utils
import vision_transformer as vits

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from huggingface_hub import login, PyTorchModelHubMixin
from torchvision import transforms as pth_transforms

from omegaconf import OmegaConf
import argparse
import torch.nn.functional as F

from model import ViT_KNN
from dataset import GPSImageDataset

transform = pth_transforms.Compose([
    pth_transforms.Resize(256, interpolation=3),
    pth_transforms.CenterCrop(224),
    pth_transforms.ToTensor(),
    pth_transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

inference_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def denormalize(tensor, mean, std):
    mean = np.array(mean)
    std = np.array(std)
    tensor = tensor.numpy().transpose((1, 2, 0))
    tensor = std * tensor + mean
    tensor = np.clip(tensor, 0, 1)
    return tensor

def haversine_distance(lat, lon, radius=6371000.0):
    lat = torch.deg2rad(lat)
    lon = torch.deg2rad(lon)

    lat1 = lat.unsqueeze(1)
    lat2 = lat.unsqueeze(0)
    lon1 = lon.unsqueeze(1)
    lon2 = lon.unsqueeze(0)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = torch.sin(dlat / 2) ** 2 + torch.cos(lat1) * torch.cos(lat2) * torch.sin(dlon / 2) ** 2
    c = 2 * torch.atan2(torch.sqrt(a), torch.sqrt(1 - a))
    d = radius * c
    return d

def cos_similarity_loss(feats, gps_coords, scale=100.0):
    B = feats.size(0)
    lat = gps_coords[:,0]
    lon = gps_coords[:,1]

    cos_similarity = feats @ feats.T

    dist_matrix = haversine_distance(lat, lon)
    target_sim = torch.exp(-dist_matrix / scale)

    mask = ~torch.eye(B, dtype=torch.bool, device=feats.device)

    cos_similarity_masked = cos_similarity[mask]
    target_sim_masked = target_sim[mask]

    loss = F.mse_loss(cos_similarity_masked, target_sim_masked)
    return loss


@torch.no_grad()
def extract_embeddings(model, dataloader, val_dataloader, device):
    model.eval()
    all_feats, all_coords = [], []

    with torch.no_grad():
        for images, gps_coords in dataloader:
            images = images.to(device)
            feats = model(images).cpu().numpy()

            all_feats.append(feats)
            all_coords.append(gps_coords.numpy())
            
        for images, gps_coords in val_dataloader:
            images = images.to(device)
            feats = model(images).cpu().numpy()

            all_feats.append(feats)
            all_coords.append(gps_coords.numpy())

    all_feats = np.concatenate(all_feats, axis=0)
    all_coords = np.concatenate(all_coords, axis=0)
    return all_feats, all_coords


if "__main__" == __name__:
    login()

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", "-e", type=int, default=15)
    parser.add_argument("--model", "-m", type=str, default="knn_vit")
    parser.add_argument("--exp", "-r", type=str, default="knn_vit")
    parser.add_argument("--data", "-d", type=str, default="rwxyzgao/IMG2GPS_ALL")

    args = parser.parse_args()

    config={"learning_rate": 0.001, 
            "epochs": args.epochs, 
            "batch_size": 32,
            "data_path": args.data,
            "load_path": None,
            "save_path": f"../checkpoints/{args.exp}.pth",
            "note": f"debug",}
    
    cfg = OmegaConf.create(config)

    if not os.path.exists(os.path.dirname(cfg.save_path)):
        os.makedirs(os.path.dirname(cfg.save_path), exist_ok=True)

    # data loading
    dataset_train = load_dataset(cfg.data_path, split="train")
    dataset_val = load_dataset(cfg.data_path, split="val")
    
    print(dataset_train)
    print(dataset_val)

    train_dataset = GPSImageDataset(hf_dataset=dataset_train, transform=transform)
    train_dataloader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True)

    lat_mean = train_dataset.latitude_mean
    lat_std = train_dataset.latitude_std
    lon_mean = train_dataset.longitude_mean
    lon_std = train_dataset.longitude_std

    val_dataset = GPSImageDataset(
        hf_dataset=dataset_val,
        transform=inference_transform,
        lat_mean=lat_mean,
        lat_std=lat_std,
        lon_mean=lon_mean,
        lon_std=lon_std
    )
    val_dataloader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False)

    for images, gps_coords in train_dataloader:
        print(images.size(), gps_coords.size())
        break

    if args.model == "knn_vit":
        model = ViT_KNN()
    print(f"Model {'vit_small'} 8x8 built.")
    utils.load_pretrained_weights(model.backbone, '', "teacher", 'vit_small', 8)

    criterion = nn.MSELoss()

    # use gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device}')
    model = model.to(device)

    model.eval()

    # Forward pass
    all_pred_feats, all_coords_train = extract_embeddings(model, train_dataloader, val_dataloader, device)
    
    all_feats = nn.functional.normalize(torch.from_numpy(all_pred_feats), dim=1, p=2)
    all_coords = nn.functional.normalize(torch.from_numpy(all_coords_train), dim=1, p=2)
    
    all_pred_feats_t = all_feats.contiguous()
    all_coords_train_t = all_coords.contiguous()

    ckpt = model.state_dict()
    ckpt["knn_train_feats"] = all_pred_feats_t
    ckpt["knn_train_coords"] = all_coords_train_t

    torch.save(ckpt, cfg.save_path)