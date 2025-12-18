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
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error

import wandb
from omegaconf import OmegaConf
import argparse
import torch.nn.functional as F

from model import CustomResNetModel, CustomEfficientNetModel, CustomEfficientNetKnnModel
from dataset import GPSImageDataset, GPSImageDataset_Local
from sklearn.neighbors import KNeighborsRegressor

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


def load_checkpoint(model, optimizer=None, scheduler=None, ckpt_path=None, device=None, test_only=False):
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint)
    if not test_only:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint.get('epoch', 0) + 1
        print(f"Resume training from {ckpt_path} (epoch {start_epoch-1})")
        return model, optimizer, scheduler, start_epoch
    else:
        print(f"Load model for testing from {ckpt_path}")
        return model
    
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

    plt.imshow(target_sim.cpu(), cmap='hot', interpolation='nearest')
    plt.colorbar()
    plt.title("Target Similarity Heatmap")
    plt.show()

    mask = ~torch.eye(B, dtype=torch.bool, device=feats.device)

    cos_similarity_masked = cos_similarity[mask]
    target_sim_masked = target_sim[mask]

    loss = F.mse_loss(cos_similarity_masked, target_sim_masked)
    return loss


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


if "__main__" == __name__:
    login(token="***REMOVED***", add_to_git_credential=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "-m", type=str, default="knn")
    parser.add_argument("--exp", "-r", type=str, default="debug")

    args = parser.parse_args()

    config={"learning_rate": 0.001, 
            "batch_size": 128,
            "data_path": "rwxyzgao/Img2GPS",
            "load_path": f"../checkpoints/{args.exp}.pth",
            "note": f"entire model fine tune",}

    os.environ["WANDB_DIR"] = "/tmp"
    os.environ["WANDB_MODE"] = "online"
    wandb.init(project="cis519_final_project", 
               name=f"eval_{args.exp}",
               entity="alkaneyao_workspace",
               config=config)
    
    cfg = OmegaConf.create(config)

    # data loading
    dataset_train = load_dataset(cfg.data_path, split="train")
    dataset_test = load_dataset(cfg.data_path, split="val")
    
    print(dataset_train)
    print(dataset_test)

    train_dataset = GPSImageDataset(hf_dataset=dataset_train, transform=transform)
    train_dataloader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True)

    lat_mean = train_dataset.latitude_mean
    lat_std = train_dataset.latitude_std
    lon_mean = train_dataset.longitude_mean
    lon_std = train_dataset.longitude_std

    test_dataset = GPSImageDataset(
        hf_dataset=dataset_test,
        transform=inference_transform,
        lat_mean=lat_mean,
        lat_std=lat_std,
        lon_mean=lon_mean,
        lon_std=lon_std
    )
    test_dataloader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False)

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

    # use gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device}')
    model = model.to(device)

    if cfg.load_path is not None:
        model = load_checkpoint(
            model=model, ckpt_path=cfg.load_path, device=device, test_only=True)
    else:
        start_epoch = 0

    # KNN evaluation
    # all_pred_feats, all_coords_train = extract_embeddings(model, train_dataloader, device)
    all_pred_feats = model.knn_train_feats.cpu().numpy()
    all_coords_train = model.knn_train_coords.cpu().numpy()
    
    knn = KNeighborsRegressor(n_neighbors=5, metric="cosine", weights='distance')
    knn.fit(all_pred_feats, all_coords_train)

    test_mse = 0.0
    all_pred_feats, all_coords_test = extract_embeddings(model, test_dataloader, device)
    all_pred_coords = knn.predict(all_pred_feats)
    preds_denorm = all_pred_coords * np.array([lat_std, lon_std]) + np.array([lat_mean, lon_mean])
    actuals_denorm = all_coords_test * np.array([lat_std, lon_std]) + np.array([lat_mean, lon_mean])
    for pred, actual in zip(preds_denorm, actuals_denorm):
        distance = geodesic((actual[0], actual[1]), (pred[0], pred[1])).meters
        test_mse += distance ** 2  # Squared distance

    # Compute average losses
    test_mse /= preds_denorm.shape[0]
    test_rmse = np.sqrt(test_mse)
    mae = mean_absolute_error(actuals_denorm, preds_denorm)

    print(f'Mean Absolute Error: {mae}')
    print(f"Avg Distance Error: {test_rmse}")
    wandb.log({"Mean Absolute Error": mae, 
               "Avg Distance Error": test_rmse})
    
    # plot
    fig = plt.figure(figsize=(10, 8))

    # Plot actual points
    plt.scatter(actuals_denorm[:, 1], actuals_denorm[:, 0], label='Actual', color='blue', alpha=0.6)

    # Plot predicted points
    plt.scatter(preds_denorm[:, 1], preds_denorm[:, 0], label='Predicted', color='red', alpha=0.6)

    # Draw lines connecting actual and predicted points
    for i in range(len(actuals_denorm)):
        plt.plot(
            [actuals_denorm[i, 1], preds_denorm[i, 1]],
            [actuals_denorm[i, 0], preds_denorm[i, 0]],
            color='gray', linewidth=0.5
        )

    plt.legend()
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.title(f'Actual vs. Predicted GPS Coordinates with Error Lines - {args.model}')
    plt.show()
    wandb.log({"gps_plot": wandb.Image(fig)})
    plt.close(fig)