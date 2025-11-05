import torch
import os
import matplotlib.pyplot as plt
from torchvision import transforms
from torchvision.utils import save_image
from Unet import UNet
from Dataset import MNISTDataset
import torch.nn as nn
from torch.utils.data import DataLoader, SubsetRandomSampler
from Train import TRAIN_SPLIT, VALIDATION_SPLIT, TEST_SPLIT
import numpy as np
import time
import cv2

IMG_SIZE_X = 50
IMG_SIZE_Y = 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MASK_PATH = ""
mask = cv2.imread(MASK_PATH, cv2.IMREAD_GRAYSCALE)
if mask is None:
    raise ValueError(f"无法加载遮罩图像: {MASK_PATH}")
mask = mask / 255.0
mask_tensor = torch.from_numpy(mask).float().unsqueeze(0)

def apply_mask(images, mask):
    mask = mask.to(images.device)
    mask = mask.unsqueeze(0)
    return images * mask

def load_model(model_path):
    model = UNet(in_channels=1, num_classes=1, base_c=32)
    model.to(DEVICE)
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    print("模型加载完成")
    return model

def dice_coefficient(pred, target, threshold=0.5, smooth=1):
    pred = (pred > threshold).float()
    target = (target > threshold).float()

    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)

def global_correct(pred, target, threshold=0.5):
    pred = (pred > threshold).float()
    target = (target > threshold).float()
    correct = (pred == target).float().sum()
    total = pred.numel()
    return correct / total

def test_model(model, test_loader):
    criterion = nn.MSELoss()

    total_loss = 0.0
    total_dice = 0.0
    total_correct = 0.0
    total_time = 0.0
    num_samples = len(test_loader)

    for i, (images, targets) in enumerate(test_loader):
        images = images.to(DEVICE, dtype=torch.float32)
        targets = targets.to(DEVICE, dtype=torch.float32)

        images_masked = apply_mask(images, mask_tensor)
        targets_masked = apply_mask(targets, mask_tensor)

        start_time = time.time()

        with torch.no_grad():
            outputs = model(images_masked)["out"]

        end_time = time.time()
        inference_time = end_time - start_time
        total_time += inference_time

        loss = criterion(outputs, targets_masked)
        total_loss += loss.item()

        dice = dice_coefficient(outputs, targets_masked)
        total_dice += dice.item()

        correct = global_correct(outputs, targets_masked)
        total_correct += correct.item()

        if i < 3:
            output_img = outputs.cpu().squeeze().numpy()
            target_img = targets_masked.cpu().squeeze().numpy()
            input_img = images_masked.cpu().squeeze().numpy()

            diff_img = output_img - target_img
            diff_img_abs = np.abs(diff_img)

            fig, axs = plt.subplots(1, 4, figsize=(16, 4))
            axs[0].imshow(input_img, cmap="viridis")
            axs[0].set_title("Input Image (Masked)")
            axs[1].imshow(target_img, cmap="viridis")
            axs[1].set_title("Target (Ground Truth, Masked)")
            axs[2].imshow(output_img, cmap="viridis")
            axs[2].set_title("Predicted Output (Masked)")
            axs[3].imshow(diff_img_abs, cmap="viridis")
            axs[3].set_title("Difference (Abs: Predicted - Target)")
            plt.show()

    avg_loss = total_loss / num_samples
    avg_dice = total_dice / num_samples
    avg_correct = total_correct / num_samples
    avg_time_per_image = total_time / num_samples

    print(f"测试集平均 MSE Loss: {avg_loss:.6f}")
    print(f"测试集平均 Dice Coefficient: {avg_dice:.6f}")
    print(f"测试集平均 Global Correct: {avg_correct:.6f}")
    print(f"每张图像平均运算时间: {avg_time_per_image:.6f} 秒 (测试集共 {num_samples} 张图片)")


def main():

    image_dir = ""
    mnist_img_dir = ""
    model_path = ""

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    full_dataset = MNISTDataset(image_dir=image_dir, mnist_img_dir=mnist_img_dir, transform=transform,
                                target_transform=transform)
    dataset_size = len(full_dataset)
    indices = list(range(dataset_size))

    train_split = int(np.floor(TRAIN_SPLIT * dataset_size))
    val_split = int(np.floor(VALIDATION_SPLIT * dataset_size))
    test_split = dataset_size - train_split - val_split

    np.random.seed(42)
    np.random.shuffle(indices)
    test_indices = indices[train_split + val_split:]

    test_sampler = SubsetRandomSampler(test_indices)

    test_loader = torch.utils.data.DataLoader(
        full_dataset,
        batch_size=1,
        sampler=test_sampler,
        num_workers=2,
        pin_memory=True
    )

    print(f"测试集大小: {len(test_indices)}")

    model = load_model(model_path)

    test_model(model, test_loader)

if __name__ == "__main__":
    main()
