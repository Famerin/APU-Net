import torch
import matplotlib.pyplot as plt
from torchvision import transforms
from Unet import UNet
from Dataset import MNISTDataset
import torch.nn as nn
from torch.utils.data import DataLoader, SubsetRandomSampler
from Train import TRAIN_SPLIT, VALIDATION_SPLIT, TEST_SPLIT
import numpy as np
import time
from LossFunction import AHRLoss

IMG_SIZE_X = 50
IMG_SIZE_Y = 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    from skimage.metrics import structural_similarity as compare_ssim

    criterion = nn.MSELoss().to(DEVICE)

    total_loss = 0.0
    total_dice = 0.0
    total_correct = 0.0
    total_ssim = 0.0
    total_time = 0.0
    num_samples = len(test_loader)

    for i, (images, targets) in enumerate(test_loader):
        images = images.to(DEVICE, dtype=torch.float32)
        targets = targets.to(DEVICE, dtype=torch.float32)

        start_time = time.time()

        with torch.no_grad():
            outputs = model(images)["out"]

        end_time = time.time()
        inference_time = end_time - start_time
        total_time += inference_time

        loss = criterion(outputs, targets)
        total_loss += loss.item()

        dice = dice_coefficient(outputs, targets)
        total_dice += dice.item()

        correct = global_correct(outputs, targets)
        total_correct += correct.item()

        output_img = outputs.cpu().squeeze().numpy()
        target_img = targets.cpu().squeeze().numpy()

        ssim_val = compare_ssim(output_img, target_img, data_range=1.0)
        total_ssim += ssim_val

        if i < 3:
            input_img = images.cpu().squeeze().numpy()

            fig, axs = plt.subplots(1, 3, figsize=(12, 4))
            axs[0].imshow(input_img, cmap="viridis")
            axs[0].set_title("Input Image")
            axs[1].imshow(target_img, cmap="viridis")
            axs[1].set_title("Target (Ground Truth)")
            axs[2].imshow(output_img, cmap="viridis")
            axs[2].set_title("Predicted Output")
            plt.show()

    avg_loss = total_loss / num_samples
    avg_dice = total_dice / num_samples
    avg_correct = total_correct / num_samples
    avg_ssim = total_ssim / num_samples
    avg_time_per_image = total_time / num_samples

    print(f"测试集平均 MSE Loss: {avg_loss:.6f}")
    print(f"测试集平均 Dice Coefficient: {avg_dice:.6f}")
    print(f"测试集平均 Global Correct: {avg_correct:.6f}")
    print(f"测试集平均 SSIM: {avg_ssim:.6f}")
    print(f"每张图像平均运算时间: {avg_time_per_image:.6f} 秒")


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
        num_workers=4,
        pin_memory=True
    )

    print(f"测试集大小: {len(test_indices)}")

    model = load_model(model_path)

    test_model(model, test_loader)


if __name__ == "__main__":
    main()
