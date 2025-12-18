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
from sklearn.metrics import mean_absolute_error, mean_squared_error
import timm

import wandb
from omegaconf import OmegaConf
import argparse
import matplotlib.pyplot as plt

from model import CustomResNetModel, CustomEfficientNetModel
from dataset import GPSImageDataset, GPSImageDataset_Local
import random

from model_knn_vit import Model as vit_knn
from model_knn_contra import Model as constra_knn
from model_knn_b0 import Model as b0_knn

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


def load_checkpoint(model, optimizer=None, scheduler=None, ckpt_path=None, device=None, test_only=False):
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint)
    return model
    

if "__main__" == __name__:
    login(token="***REMOVED***", add_to_git_credential=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "-m", type=str, default="kNN")
    parser.add_argument("--exp", "-r", type=str, default="debug")

    args = parser.parse_args()

    config={"batch_size": 64,
            "data_path": "gydou/released_img",
            "load_path": f"../checkpoints/knn_models/{args.exp}.pth",
            "note": f"entire model fine tune",}

    os.environ["WANDB_DIR"] = "/tmp"
    os.environ["WANDB_MODE"] = "online"
    wandb.init(project="cis519_final_project", 
               name=f"eval_{args.exp}",
               entity="alkaneyao_workspace",
               config=config)
    
    cfg = OmegaConf.create(config)

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # data loading
    dataset_test = load_dataset(cfg.data_path, split="train")
    
    print(dataset_test)

    lat_mean = 39.95166495519515
    lat_std = 0.0005917590946748893
    lon_mean = -75.19144050123701
    lon_std = 0.0006633754441597063

    test_dataset = GPSImageDataset(
        hf_dataset=dataset_test,
        transform=inference_transform,
        lat_mean=lat_mean,
        lat_std=lat_std,
        lon_mean=lon_mean,
        lon_std=lon_std
    )
    test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers = 12, worker_init_fn=worker_init_fn,)

    for images, gps_coords in test_dataloader:
        print(images.size(), gps_coords.size())
        break
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device}')

    # model = CustomEfficientNetModel()
    model = constra_knn()
    # model = vit_knn()
    # model = b0_knn()

    # use gpu
    model = model.to(device)

    if cfg.load_path is not None:
        model = load_checkpoint(
            model=model, ckpt_path=cfg.load_path, device=device, test_only=True)

    # Initialize lists to store predictions and actual values
    all_preds = []
    all_actuals = []
    distances = []
    model.eval()
    with torch.no_grad():
        for images, gps_coords in test_dataloader:
            images, gps_coords = images.to(device), gps_coords.to(device)

            # outputs = model(images)

            # Denormalize predictions and actual values
            # preds = outputs.cpu() * torch.tensor([lat_std, lon_std]) + torch.tensor([lat_mean, lon_mean])
            preds = model.predict(images)
            preds = torch.stack(preds, dim=0)
            actuals = gps_coords.cpu() * torch.tensor([lat_std, lon_std]) + torch.tensor([lat_mean, lon_mean])

            all_preds.append(preds)
            all_actuals.append(actuals)

            for pred, actual in zip(preds, actuals):
                distance = geodesic((actual[0], actual[1]), (pred[0], pred[1])).meters
                distances.append(distance)

    # Concatenate all batches
    all_preds = torch.cat(all_preds).numpy()
    all_actuals = torch.cat(all_actuals).numpy()

    # Compute error metrics
    mae = mean_absolute_error(all_actuals, all_preds)
    rmse = mean_squared_error(all_actuals, all_preds)

    print(f'Mean Absolute Error: {mae}')
    print(f'Root Mean Squared Error: {rmse}')

    avg_distance = sum(distances) / len(distances)
    print(f"Avg Distance Error: {avg_distance}")
    wandb.log({"Mean Absolute Error": mae, 
               "Root Mean Squared Error": rmse,
               "Avg Distance Error": avg_distance})
    
    # plot
    fig = plt.figure(figsize=(10, 8))

    # Plot actual points
    plt.scatter(all_actuals[:, 1], all_actuals[:, 0], label='Actual', color='blue', alpha=0.6)

    # Plot predicted points
    plt.scatter(all_preds[:, 1], all_preds[:, 0], label='Predicted', color='red', alpha=0.6)

    # Draw lines connecting actual and predicted points
    for i in range(len(all_actuals)):
        plt.plot(
            [all_actuals[i, 1], all_preds[i, 1]],
            [all_actuals[i, 0], all_preds[i, 0]],
            color='gray', linewidth=0.5
        )

    plt.legend()
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.title(f'Actual vs. Predicted GPS Coordinates with Error Lines - {args.model}')
    plt.show()
    wandb.log({"gps_plot": wandb.Image(fig)})
    plt.close(fig)