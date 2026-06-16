import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from models import ResNet18
from data import CIFAR10Dataset

def parse_args():
    parser = argparse.ArgumentParser(description='Train ResNet-18 on CIFAR-10')
    
    # 数据相关参数
    parser.add_argument('--data_dir', type=str, default='/mnt/kyranhsiao/workspace/datasets/cifar-10-batches-py', help='Path to CIFAR-10 raw data directory')
    parser.add_argument('--log_dir', type=str, default='./logs', help='Directory for TensorBoard logs')
    parser.add_argument('--ckpt_dir', type=str, default='./checkpoints', help='Directory to save model checkpoints')
    parser.add_argument('--resume', type=str, default='', help='Path to the latest checkpoint')
    # 训练超参数
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training and testing')
    parser.add_argument('--num_epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=0.1, help='Learning rate for optimizer')
    parser.add_argument('--momentum', type=float, default=0.9, help='Momentum')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='Weight decay')
    parser.add_argument('--seed', type=int, default=42, help='Seed for deterministic training')
    # 消融实验参数
    parser.add_argument('--use_residual', action='store_true', help='Whether to use residual connections in the model')

    return parser.parse_args()

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
    epoch,
    writer
):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    pbar = tqdm(dataloader, desc=f'Epoch {epoch + 1} [Train]')
    for batch_idx, (images, labels) in enumerate(pbar):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0) # 避免最后一个批次数量不足导致损失偏低
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'Acc': f'{100 * correct / total:.2f}%'
        })
    epoch_loss = running_loss / total
    epoch_acc = 100 * correct / total
    
    writer.add_scalar('Loss/Train', epoch_loss, epoch)
    writer.add_scalar('Accuracy/Train', epoch_acc, epoch)

    return epoch_loss, epoch_acc

def test(
    model,
    dataloader,
    criterion,
    device,
    epoch,
    writer
):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1} [Test]")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}', 
                'Acc': f'{100.0 * correct / total:.2f}%'
            })
            
    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    
    writer.add_scalar('Loss/Test', epoch_loss, epoch)
    writer.add_scalar('Accuracy/Test', epoch_acc, epoch)
    
    return epoch_loss, epoch_acc

def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载 CIFAR-10 数据集
    train_dataset = CIFAR10Dataset(args.data_dir, is_train_set=True)
    test_dataset = CIFAR10Dataset(args.data_dir, is_train_set=False)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=8)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=8)

    # 初始化模型、损失函数和优化器
    resnet18 = ResNet18(num_classes=10, use_residual=args.use_residual).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(resnet18.parameters(), lr=args.learning_rate, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=1e-6)
    if args.resume:
        ckpt = torch.load(args.resume)
        resnet18.load_state_dict(ckpt['state_dict'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        best_acc = ckpt['best_acc']
    else:
        start_epoch = 0
        best_acc = 0.0
    
    writer = SummaryWriter(log_dir=args.log_dir)

    for epoch in range(start_epoch, args.num_epochs):
        train_loss, train_acc = train_one_epoch(resnet18, train_loader, criterion, optimizer, device, epoch, writer)
        test_loss, test_acc = test(resnet18, test_loader, criterion, device, epoch, writer)
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('Learning Rate', current_lr, epoch)
        print(f'Epoch [{epoch + 1}/{args.num_epochs}] | Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | Test Loss: {test_loss:.4f} Acc: {test_acc:.2f}%')

        is_best = test_acc > best_acc
        best_acc = test_acc if test_acc > best_acc else best_acc

        ckpt_state = {
            'epoch': epoch,
            'state_dict': resnet18.state_dict(),
            'best_acc': best_acc,
            'optimizer': optimizer.state_dict(),
        }

        ckpt_path = os.path.join(args.ckpt_dir, 'latest.ckpt')
        torch.save(ckpt_state, ckpt_path)
        if is_best:
            best_path = os.path.join(args.ckpt_dir, 'best.ckpt')
            torch.save(ckpt_state, best_path)
            print(f'Save the best checkpoint with accuracy: {best_acc:.2f}%')
    writer.close()


if __name__ == '__main__':
    main()