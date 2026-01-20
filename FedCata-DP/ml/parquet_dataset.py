import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import io
import base64

class CataractDataset(Dataset):
    def __init__(self, parquet_file, transform=None):
        """
        Robust dataset that loads from parquet.
        Handles flat string 'image_vector'.
        """
        self.df = pd.read_parquet(parquet_file)
        self.transform = transform
        
        # Detect columns
        self.image_col = self._detect_image_col()
        self.label_col = self._detect_label_col()
        
        print(f"Loaded {len(self.df)} samples from {parquet_file}")
        print(f"Using image column: {self.image_col}")
        print(f"Using label column: {self.label_col}")

    def _detect_image_col(self):
        possibilities = ['image_vector', 'image', 'img', 'bytes']
        for c in possibilities:
            if c in self.df.columns:
                return c
        raise ValueError(f"No image column found. Columns: {self.df.columns}")

    def _detect_label_col(self):
        possibilities = ['label', 'target', 'class']
        for c in possibilities:
            if c in self.df.columns:
                return c
        raise ValueError("No label column found.")

    def __len__(self):
        return len(self.df)

    def _parse_image(self, val):
        # Case 1: Comma-separated string (flattened)
        if isinstance(val, str) and ',' in val:
            try:
                # Fast parsing
                # Assuming 512x512x3 based on analysis
                arr = np.fromstring(val, sep=',', dtype=np.uint8)
                
                # Dynamic reshape if valid
                if arr.size == 512*512*3:
                    return arr.reshape(512, 512, 3)
                else:
                    # Fallback guess: (Sqrt(L/3), Sqrt(L/3), 3)
                    side = int(np.sqrt(arr.size / 3))
                    if side * side * 3 == arr.size:
                        return arr.reshape(side, side, 3)
                    
                    # Fallback guess: grayscale
                    side = int(np.sqrt(arr.size))
                    if side * side == arr.size:
                        return np.expand_dims(arr.reshape(side, side), axis=-1).repeat(3, axis=-1)
                    
                    raise ValueError(f"Cannot reshape array of size {arr.size}")
            except Exception as e:
                # Fallback -> return black image
                print(f"Error parsing CSV image: {e}")
                return np.zeros((224, 224, 3), dtype=np.uint8)

        # Case 2: Base64
        elif isinstance(val, str):
            try:
                img_bytes = base64.b64decode(val)
                img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
                return np.array(img)
            except:
                pass
        
        # Case 3: Bytes
        elif isinstance(val, bytes):
             img = Image.open(io.BytesIO(val)).convert('RGB')
             return np.array(img)

        return np.zeros((224, 224, 3), dtype=np.uint8)

    def _parse_label(self, val):
        # 1 = Cataract, 0 = Normal
        s = str(val).lower()
        if 'no cataract' in s or 'normal' in s:
            return 0.0
        if 'mature' in s or 'immature' in s or 'cataract' in s:
            return 1.0
        # Edge case: IOL -> 0 (Treated/Normal)
        if 'iol' in s:
            return 0.0
        return 0.0 # Default safe

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Image
        img_arr = self._parse_image(row[self.image_col])
        
        # Label
        label = self._parse_label(row[self.label_col])
        
        if self.transform:
            img_tensor = self.transform(img_arr)
        else:
            img_tensor = torch.tensor(img_arr).permute(2,0,1).float() / 255.0

        return img_tensor, torch.tensor([label], dtype=torch.float32)
