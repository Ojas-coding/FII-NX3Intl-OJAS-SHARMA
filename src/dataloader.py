from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

def dataloaders():
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    train_set = ImageFolder(root='data/raw/water_images/train', transform=transform)
    
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)

    return train_loader