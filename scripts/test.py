import os
import numpy as np

import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from huggingface_hub import login, PyTorchModelHubMixin
from geopy.distance import geodesic
from sklearn.metrics import mean_absolute_error, mean_squared_error
from datasets import load_dataset
import wandb
from omegaconf import OmegaConf
import argparse
import matplotlib.pyplot as plt

from dataset import GPSImageDataset
import random

from model_eff import Model as EfficientNet
from model_knn_eff import Model as knn_eff
from model_knn_vit import Model as knn_vit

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


def load_checkpoint(model, ckpt_path=None, device=None):
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint)
    return model
    

if "__main__" == __name__:
    login()

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "-m", type=str, default="knn_eff")
    parser.add_argument("--exp", "-r", type=str, default="knn_eff")
    parser.add_argument("--data", "-d", type=str, default="rwxyzgao/IMG2GPS_ALL")

    args = parser.parse_args()

    config={"batch_size": 64,
            "data_path": args.data,
            "load_path": f"../checkpoints/{args.exp}.pth",
            "note": f"debug",}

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
    dataset_test = load_dataset(cfg.data_path, split="val") # "test"
    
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

    if args.model == "efficientnet":
        model = EfficientNet()
    elif args.model == "knn_eff":
        model = knn_eff()
    elif args.model == "knn_vit":
        model = knn_vit()

    # use gpu
    model = model.to(device)

    if cfg.load_path is not None:
        model = load_checkpoint(
            model=model, ckpt_path=cfg.load_path, device=device)

    # Initialize lists to store predictions and actual values
    all_preds = []
    all_actuals = []
    distances = []
    model.eval()
    with torch.no_grad():
        for images, gps_coords in test_dataloader:
            images, gps_coords = images.to(device), gps_coords.to(device)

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