import os
import numpy as np
import random
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from huggingface_hub import login, PyTorchModelHubMixin
from geopy.distance import geodesic
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR, ReduceLROnPlateau
from datasets import load_dataset
import wandb
from omegaconf import OmegaConf
import argparse

from model import ResNet, EfficientNet
from dataset import GPSImageDataset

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

# data augmentation
transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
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
    tensor = tensor.numpy().transpose((1, 2, 0))
    tensor = std * tensor + mean
    tensor = np.clip(tensor, 0, 1)
    return tensor

if "__main__" == __name__:
    login()

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", "-e", type=int, default=15)
    parser.add_argument("--model", "-m", type=str, default="efficientnet")
    parser.add_argument("--exp", "-r", type=str, default="debug")
    parser.add_argument("--data", "-d", type=str, default="rwxyzgao/IMG2GPS_ALL")

    args = parser.parse_args()

    config={"learning_rate": 0.001, 
            "epochs": args.epochs, 
            "batch_size": 64,
            "data_path": args.data,
            "save_path": f"../checkpoints/{args.exp}.pth",
            "note": f"debug",}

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

    if args.model == "resnet":
        model = ResNet()
    elif args.model == "efficientnet":
        model = EfficientNet()

    for param in model.parameters():
        param.requires_grad = True

    criterion = nn.MSELoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.1)

    # use gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device}')
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total params: {total_params / 1e6:.2f} M")
    print(f"Trainable params: {trainable_params / 1e6:.2f} M")

    start_epoch = 0

    # training
    min_val_rmse = float('inf')
    for iter in range(cfg.epochs):
        epoch = start_epoch + iter

        model.train()
        running_loss = 0.0
        val_loss = 0.0
        for images, gps_coords in train_dataloader:
            images, gps_coords = images.to(device), gps_coords.to(device)

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, gps_coords)

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        scheduler.step()
        epoch_loss = running_loss / len(train_dataloader)
        print(f"Epoch [{epoch + 1}/{start_epoch+cfg.epochs}], Training Loss: {epoch_loss:.4f}")
        wandb.log({"Train Loss": epoch_loss, "epoch": epoch + 1})

        # validation
        model.eval()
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
                loss = criterion(outputs, gps_coords)
                val_loss += loss.item()
                
                # Denormalize predictions and actual GPS coordinates
                preds_denorm = outputs.cpu().numpy() * np.array([lat_std, lon_std]) + np.array([lat_mean, lon_mean])
                actuals_denorm = gps_coords.cpu().numpy() * np.array([lat_std, lon_std]) + np.array([lat_mean, lon_mean])

                # Compute geodesic distances between predictions and actuals
                for pred, actual in zip(preds_denorm, actuals_denorm):
                    distance = geodesic((actual[0], actual[1]), (pred[0], pred[1])).meters
                    val_mse += distance ** 2

                # Baseline predictions
                baseline_preds = np.array([lat_mean, lon_mean])

                # Compute geodesic distances between baseline preds and actuals
                for actual in actuals_denorm:
                    distance = geodesic((actual[0], actual[1]), (baseline_preds[0], baseline_preds[1])).meters
                    baseline_mse += distance ** 2

        # Compute average losses
        val_mse /= total_samples
        baseline_mse /= total_samples

        # Compute RMSE
        val_rmse = np.sqrt(val_mse)
        baseline_rmse = np.sqrt(baseline_mse)

        val_loss = val_loss / len(val_dataloader)
        print(f"Epoch [{epoch + 1}/{start_epoch+cfg.epochs}], Validation Loss: {val_loss:.4f}")
        print(f"Epoch [{epoch + 1}/{start_epoch+cfg.epochs}], Validation RMSE (meters): {val_rmse:.2f}, Baseline RMSE (meters): {baseline_rmse:.2f}")
        wandb.log({"Validation Loss": val_loss, 
                   "Validation RMSE": val_rmse,
                   "epoch": epoch + 1})

        if val_rmse < min_val_rmse:
            min_val_rmse = val_rmse
            torch.save(model.state_dict(), cfg.save_path)
            print(f"Best model saved with Validation RMSE: {min_val_rmse:.2f} meters")

    print('Training complete')
