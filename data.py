import pickle
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
class CIFAR10Dataset(Dataset):
    def __init__(self, raw_data_dir, is_train_set, transform=None):
        self.raw_data_dir = raw_data_dir
        self.is_train_set = is_train_set
        self.data = []
        self.labels = []
        
        if self.is_train_set:
            file_list = [f'data_batch_{i}' for i in range(1, 6)] # CIFAR-10 只有 5 个训练批次
        else:
            file_list = ['test_batch']
        
        for file_name in file_list:
            file_path = os.path.join(self.raw_data_dir, file_name)
            with open(file_path, 'rb') as f:
                batch = pickle.load(f, encoding='bytes')
                self.data.append(batch[b'data'])
                self.labels.extend(batch[b'labels'])
                
        self.data = np.concatenate(self.data, axis=0)
        self.data = self.data.reshape(-1, 3, 32, 32) # reshape 为 (N, C, H, W)
        
        if transform is not  None:
            self.transform = transform
        else:
            if is_train_set:
                self.transform = transforms.Compose([
                    transforms.ToPILImage(),
                    transforms.RandomCrop(32, padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=CIFAR10_MEAN,  std=CIFAR10_STD)
                ])
            else:
                self.transform = transforms.Compose([
                    transforms.ToPILImage(),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD)
                ])
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image = self.data[idx]
        label = self.labels[idx]
        image = np.transpose(image, (1, 2, 0))
        image = self.transform(image)
        label = torch.tensor(label, dtype=torch.long)
        return image, label
    
if __name__ == '__main__':
    raw_data_dir = '/mnt/kyranhsiao/workspace/datasets/cifar-10-batches-py'
    batch_size = 64
    train_dataset = CIFAR10Dataset(raw_data_dir, is_train_set=True)
    test_dataset = CIFAR10Dataset(raw_data_dir, is_train_set=False)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f'Train dataset size: {len(train_dataset)}')
    print(f'Test dataset size: {len(test_dataset)}')
    for images, labels in train_loader:
        print(f'{"Batch of images shape":<22}: {images.shape}')
        print(f'{"Batch of labels shape":<22}: {labels.shape}')
        print(f'{"Image pixel range":<22}: [{images.min().item()}, {images.max().item()}]')
        break