import os
import numpy as np

from datasets import load_dataset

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
from PIL import Image
import timm

import wandb
from omegaconf import OmegaConf
import argparse
import torch.nn.functional as F
import matplotlib.pyplot as plt

from model import CustomResNetModel, CustomEfficientNetModel, CustomEfficientNetKnnModel
from dataset import GPSImageDataset, GPSImageDataset_Local
from sklearn.neighbors import KNeighborsRegressor
import random

seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

def worker_init_fn(worker_id):
    worker_seed = seed + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


transform = transforms.Compose([
    transforms.RandomResizedCrop(224),  # Random crop and resize to 224x224
    transforms.RandomHorizontalFlip(),  # Random horizontal flip
    transforms.RandomRotation(degrees=15),  # Random rotation between -15 and 15 degrees
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # Random color jitter
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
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
    tensor = tensor.numpy().transpose((1, 2, 0))  # Convert from C x H x W to H x W x C
    tensor = std * tensor + mean  # Denormalize
    tensor = np.clip(tensor, 0, 1)  # Clip to keep pixel values between 0 and 1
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

    # plt.imshow(target_sim.cpu(), cmap='hot', interpolation='nearest')
    # plt.colorbar()
    # plt.title("Target Similarity Heatmap")
    # plt.show()

    mask = ~torch.eye(B, dtype=torch.bool, device=feats.device)

    cos_similarity_masked = cos_similarity[mask]
    target_sim_masked = target_sim[mask]

    loss = F.mse_loss(cos_similarity_masked, target_sim_masked)
    return loss

@torch.no_grad()
def extract_embeddings(model, dataloader, device):
    model.eval()
    all_feats, all_coords = [], []

    with torch.no_grad():
        for images, gps_coords in dataloader:
            images = images.to(device)
            feats = model(images).cpu().numpy()

            all_feats.append(feats)
            all_coords.append(gps_coords.numpy())

    all_feats = np.concatenate(all_feats, axis=0)
    all_coords = np.concatenate(all_coords, axis=0)
    return all_feats, all_coords

@torch.no_grad()
def extract_all_embeddings(model, dataloader, val_dataloader, device):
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
    login(token="***REMOVED***", add_to_git_credential=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", "-e", type=int, default=15)
    parser.add_argument("--model", "-m", type=str, default="knn")
    parser.add_argument("--exp", "-r", type=str, default="debug")

    args = parser.parse_args()

    config={"learning_rate": 0.001, 
            "epochs": args.epochs, 
            "batch_size": 200,
            "data_path": "rwxyzgao/IMG2GPS_ALL",
            "load_path": None,
            "save_path": f"../checkpoints/{args.exp}.pth",
            "note": f"entire model fine tune",}

    os.environ["WANDB_DIR"] = "/tmp"
    os.environ["WANDB_MODE"] = "online"
    wandb.init(project="cis519_final_project", 
               name=f"train_{args.exp}",
               entity="alkaneyao_workspace",
               config=config)
    
    cfg = OmegaConf.create(config)

    if not os.path.exists(os.path.dirname(cfg.save_path)):
        os.makedirs(os.path.dirname(cfg.save_path), exist_ok=True)

    # data loading
    dataset_train = load_dataset(cfg.data_path, split="train")
    dataset_val = load_dataset(cfg.data_path, split="val")
    
    print(dataset_train)
    print(dataset_val)

    train_dataset = GPSImageDataset(hf_dataset=dataset_train, transform=transform)
    train_dataloader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers = 12, worker_init_fn=worker_init_fn,)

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
    val_dataloader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers = 12, worker_init_fn=worker_init_fn,)

    for images, gps_coords in train_dataloader:
        print(images.size(), gps_coords.size())
        break

    # model definition
    if args.model == "resnet":
        model = CustomResNetModel()
    elif args.model == "efficientnet":
        model = CustomEfficientNetModel()
    elif args.model == "knn":
        model = CustomEfficientNetKnnModel()

    for param in model.backbone.parameters():
        param.requires_grad = True
    for param in model.proj.parameters():
        param.requires_grad = True

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam([
        {"params": model.backbone.parameters(), "lr": 1e-3},
        {"params": model.proj.parameters(), "lr": 1e-3},
    ])
    scheduler = StepLR(optimizer, step_size=5, gamma=0.1)

    # use gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device}')
    model = model.to(device)

    start_epoch = 0

    lat_mean_tensor = torch.tensor(lat_mean, device=device, dtype=torch.float32)
    lon_mean_tensor = torch.tensor(lon_mean, device=device, dtype=torch.float32)
    lat_std_tensor  = torch.tensor(lat_std,  device=device, dtype=torch.float32)
    lon_std_tensor  = torch.tensor(lon_std,  device=device, dtype=torch.float32)

    # training
    min_val_rmse = float('inf')
    for iter in range(cfg.epochs):
        epoch = start_epoch + iter
        if epoch >= 1:
            for param in model.backbone.parameters():
                param.requires_grad = True
                
        model.train()
        running_loss = 0.0
        
        for images, gps_coords in train_dataloader:
            images, gps_coords = images.to(device), gps_coords.to(device)

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(images)
            # loss = criterion(outputs, gps_coords)

            actuals_denorm = gps_coords * torch.tensor([lat_std_tensor, lon_std_tensor], device=device) \
                                        + torch.tensor([lat_mean_tensor, lon_mean_tensor], device=device)
            loss = cos_similarity_loss(outputs, actuals_denorm, scale=150.0)

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            # running_loss += loss.item()

        scheduler.step()
        # epoch_loss = running_loss / len(train_dataloader)
        epoch_loss = loss
        print(f"Epoch [{epoch + 1}/{start_epoch+cfg.epochs}], Training Loss: {epoch_loss:.4f}")
        wandb.log({"Train Loss": epoch_loss, "epoch": epoch + 1})

        all_pred_feats, all_coords_train = extract_embeddings(model, train_dataloader, device)

        knn = KNeighborsRegressor(n_neighbors=5, metric="cosine", weights='distance')
        knn.fit(all_pred_feats, all_coords_train)

        # validation
        model.eval()
        val_loss = 0.0
        val_mse = 0.0
        baseline_mse = 0.0
        total_samples = 0

        with torch.no_grad():
            for images, gps_coords in val_dataloader:
                images = images.to(device)
                gps_coords = gps_coords.to(device)

                batch_size = gps_coords.size(0)
                total_samples += batch_size

                # Model predictions
                outputs = model(images)
                # loss = criterion(outputs, gps_coords)
                # val_loss += loss.item()

                # # Denormalize predictions and actual GPS coordinates
                # preds_denorm = outputs.cpu().numpy() * np.array([lat_std, lon_std]) + np.array([lat_mean, lon_mean])
                # actuals_denorm = gps_coords.cpu().numpy() * np.array([lat_std, lon_std]) + np.array([lat_mean, lon_mean])

                # # Compute geodesic distances between predictions and actuals
                # for pred, actual in zip(preds_denorm, actuals_denorm):
                #     distance = geodesic((actual[0], actual[1]), (pred[0], pred[1])).meters
                #     val_mse += distance ** 2  # Squared distance

        all_pred_feats, all_coords_val = extract_embeddings(model, val_dataloader, device)
        all_pred_coords = knn.predict(all_pred_feats)
        preds_denorm = all_pred_coords * np.array([lat_std, lon_std]) + np.array([lat_mean, lon_mean])
        actuals_denorm = all_coords_val * np.array([lat_std, lon_std]) + np.array([lat_mean, lon_mean])
        for pred, actual in zip(preds_denorm, actuals_denorm):
            distance = geodesic((actual[0], actual[1]), (pred[0], pred[1])).meters
            val_mse += distance ** 2  # Squared distance

        # Baseline predictions
        baseline_preds = np.array([lat_mean, lon_mean])

        # Compute geodesic distances between baseline preds and actuals
        for actual in actuals_denorm:
            distance = geodesic((actual[0], actual[1]), (baseline_preds[0], baseline_preds[1])).meters
            baseline_mse += distance ** 2  # Squared distance

        # Compute average losses
        val_mse /= total_samples
        baseline_mse /= total_samples

        # Compute RMSE
        val_rmse = np.sqrt(val_mse)
        baseline_rmse = np.sqrt(baseline_mse)

        # val_loss = val_loss / len(val_dataloader)
        # print(f"Epoch [{epoch + 1}/{start_epoch+cfg.epochs}], Validation Loss: {val_loss:.4f}")
        print(f"Epoch [{epoch + 1}/{start_epoch+cfg.epochs}], Validation RMSE (meters): {val_rmse:.2f}, Baseline RMSE (meters): {baseline_rmse:.2f}")
        # wandb.log({"Validation Loss": val_loss, 
        #            "Validation RMSE": val_rmse,
        #            "epoch": epoch + 1})
        wandb.log({"Validation RMSE": val_rmse, "epoch": epoch + 1})

        if val_rmse < min_val_rmse:
            min_val_rmse = val_rmse
            # Save the best model
            all_pred_feats, all_coords_train = extract_all_embeddings(model, train_dataloader, val_dataloader, device)
            
            all_pred_feats_t = torch.from_numpy(all_pred_feats).contiguous()
            all_coords_train_t = torch.from_numpy(all_coords_train).contiguous()

            ckpt = model.state_dict()
            ckpt["knn_train_feats"] = all_pred_feats_t
            ckpt["knn_train_coords"] = all_coords_train_t

            torch.save(ckpt, cfg.save_path)
            print(f"Best model saved with Validation RMSE: {min_val_rmse:.2f} meters")

    print('Training complete')

