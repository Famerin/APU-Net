import os
import time
import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, SubsetRandomSampler
from torchvision import transforms
from Dataset import MNISTDataset
from Unet import UNet
import matplotlib.pyplot as plt
import numpy as np
import cv2

IMG_SIZE_X = 50
IMG_SIZE_Y = 50
BATCH_SIZE = 8
EPOCHS = 50
LEARNING_RATE = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4
PRINT_FREQ = 10
NUM_WORKERS = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_SPLIT = 0.7
VALIDATION_SPLIT = 0.15
TEST_SPLIT = 0.15


MASK_PATH = ""
mask = cv2.imread(MASK_PATH, cv2.IMREAD_GRAYSCALE)
if mask is None:
    raise ValueError(f"无法加载遮罩图像: {MASK_PATH}")
mask = mask / 255.0
mask = torch.from_numpy(mask).float().unsqueeze(0)


def apply_mask(images, mask):

    mask = mask.to(images.device)
    mask = mask.unsqueeze(0)
    return images * mask


def train_one_epoch(model, optimizer, data_loader, device, epoch, print_freq):
    model.train()
    running_loss = 0.0
    criterion = nn.MSELoss().to(device)
    for i, (images, targets) in enumerate(data_loader):
        images = images.to(device, dtype=torch.float32)
        targets = targets.to(device, dtype=torch.float32)

        images_masked = apply_mask(images, mask)
        targets_masked = apply_mask(targets, mask)

        optimizer.zero_grad()
        outputs = model(images_masked)["out"]
        loss = criterion(outputs, targets_masked)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        if i % print_freq == 0:
            print(f"Epoch {epoch}, Step {i}, Train Loss: {loss.item():.7f}")

    return running_loss / len(data_loader)


def validate(model, data_loader, device):
    model.eval()
    running_loss = 0.0
    criterion = nn.MSELoss().to(device)
    with torch.no_grad():
        for images, targets in data_loader:
            images = images.to(device, dtype=torch.float32)
            targets = targets.to(device, dtype=torch.float32)

            images_masked = apply_mask(images, mask)
            targets_masked = apply_mask(targets, mask)

            outputs = model(images_masked)["out"]
            loss = criterion(outputs, targets_masked)
            running_loss += loss.item()

    return running_loss / len(data_loader)

def main():
    image_dir = ""
    mnist_img_dir = ""
    output_dir = ""
    output_info_dir = ""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(output_info_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    target_transform = transforms.Compose([
        transforms.ToTensor()
    ])

    full_dataset = MNISTDataset(image_dir, mnist_img_dir, transform, target_transform)
    dataset_size = len(full_dataset)
    indices = list(range(dataset_size))

    train_split = int(np.floor(TRAIN_SPLIT * dataset_size))
    val_split = int(np.floor(VALIDATION_SPLIT * dataset_size))
    test_split = dataset_size - train_split - val_split

    np.random.shuffle(indices)
    train_indices = indices[:train_split]
    val_indices = indices[train_split:train_split + val_split]
    test_indices = indices[train_split + val_split:]

    train_sampler = SubsetRandomSampler(train_indices)
    val_sampler = SubsetRandomSampler(val_indices)
    test_sampler = SubsetRandomSampler(test_indices)

    train_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, sampler=train_sampler,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, sampler=val_sampler,
                            num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, sampler=test_sampler,
                             num_workers=NUM_WORKERS, pin_memory=True)

    print(f"训练集大小: {len(train_indices)}, 验证集大小: {len(val_indices)}, 测试集大小: {len(test_indices)}")

    model = UNet(in_channels=1, num_classes=1, base_c=32).to(DEVICE)
    optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)

    current_date = datetime.datetime.now().strftime("%Y-%m-%d")
    output_file = os.path.join(output_info_dir, f"{current_date}.txt")

    params = {
        "IMG_SIZE_X": IMG_SIZE_X,
        "IMG_SIZE_Y": IMG_SIZE_Y,
        "BATCH_SIZE": BATCH_SIZE,
        "EPOCHS": EPOCHS,
        "LEARNING_RATE": LEARNING_RATE,
        "MOMENTUM": MOMENTUM,
        "WEIGHT_DECAY": WEIGHT_DECAY,
        "PRINT_FREQ": PRINT_FREQ,
        "NUM_WORKERS": NUM_WORKERS,
        "DEVICE": str(DEVICE),
        "TRAIN_SPLIT": TRAIN_SPLIT,
        "VALIDATION_SPLIT": VALIDATION_SPLIT,
        "TEST_SPLIT": TEST_SPLIT,
        "MASK_PATH": MASK_PATH
    }

    print("开始训练")
    start_time = time.time()

    with open(output_file, 'w') as f:
        f.write("Training Parameters:\n")
        for key, value in params.items():
            f.write(f"{key}: {value}\n")
        f.write("\nTraining Results:\n")

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, optimizer, train_loader, DEVICE, epoch, PRINT_FREQ)
        val_loss = validate(model, val_loader, DEVICE)
        print(f"Epoch {epoch} 结束, 训练损失: {train_loss:.7f}, 验证损失: {val_loss:.7f}")

        with open(output_file, 'a') as f:
            f.write(f"Epoch {epoch}: Train Loss = {train_loss:.7f}, Validation Loss = {val_loss:.7f}\n")

        if epoch % 25 == 0:
            torch.save({
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch
            }, os.path.join(output_dir, f'model_{epoch}.pth'))

    total_time = time.time() - start_time
    print(f"训练完成，总耗时: {datetime.timedelta(seconds=int(total_time))}")



if __name__ == "__main__":
    main()
