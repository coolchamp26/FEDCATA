import argparse
import sys
import os
import torch
from torch.utils.data import DataLoader, random_split

# Add parent directory to path to import ml module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ml.parquet_dataset import CataractDataset
from ml.augmentations import get_transforms
from ml.model import get_model
from ml.train import train_model
from ml.utils import set_seed, get_device

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_parquet", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--output_model", type=str, default="model.pth")
    args = parser.parse_args()
    
    set_seed(42)
    device = get_device()
    
    # Dataset
    print(f"Loading data from {args.train_parquet}...")
    # Loading full dataset without transforms first
    full_dataset = CataractDataset(args.train_parquet)
    
    # Split
    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])
    
    # Apply transforms using wrapper datasets or by modifying the underlying dataset logic?
    # PyTorch's random_split returns Subsets which don't support custom transforms easily if the original dataset doesn't split logic.
    # To do this correctly, we wrap Subsets.
    
    class TransformedSubset(torch.utils.data.Dataset):
        def __init__(self, subset, transform=None):
            self.subset = subset
            self.transform = transform
            
        def __getitem__(self, index):
            # Get underlying item (tensor, label) from CataractDataset which already handles some logic
            # convert raw loaded data to PIL first if needed? 
            # Actually CataractDataset.__getitem__ applies self.transform.
            # But here full_dataset has transform=None.
            # So CataractDataset returns tensor (via to_tensor) which is fine but we want augmentation on PIL.
            # We should modify CataractDataset to return PIL/numpy if transform is None, OR 
            # We can rely on ML transforms operating on Tensors (which torchvision supports now).
            
            # Re-implementing logic:
            # Let's access the underlying data directly from indices
            original_idx = self.subset.indices[index]
            row = self.subset.dataset.df.iloc[original_idx]
            
            # Access internal methods of parent dataset
            img_arr = self.subset.dataset._parse_image(row[self.subset.dataset.image_col])
            label = self.subset.dataset._parse_label(row[self.subset.dataset.label_col])
            
            if self.transform:
                img_t = self.transform(img_arr)
            else:
                img_t = torch.tensor(img_arr).permute(2,0,1).float() / 255.0
                
            return img_t, torch.tensor([label], dtype=torch.float32)

        def __len__(self):
            return len(self.subset)
            
    train_dataset = TransformedSubset(train_ds, transform=get_transforms('train'))
    val_dataset = TransformedSubset(val_ds, transform=get_transforms('val'))
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    model = get_model(device)
    
    print("Starting training...")
    train_model(model, train_loader, val_loader, epochs=args.epochs, save_path=args.output_model)

if __name__ == "__main__":
    main()
