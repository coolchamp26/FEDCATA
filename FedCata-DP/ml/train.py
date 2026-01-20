import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import copy
from .utils import get_device, save_model

def train_model(model, train_loader, val_loader, epochs=10, patience=3, save_path="best_model.pth"):
    device = get_device()
    model = model.to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2)
    
    best_loss = float('inf')
    counter = 0
    best_weights = copy.deepcopy(model.state_dict())
    
    print(f"Starting training on {device} for {epochs} epochs.")
    
    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        train_batches = 0
        
        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_batches += 1
            
        avg_train_loss = train_loss / max(1, train_batches)
        

        # Val
        model.eval()
        val_loss = 0.0
        val_batches = 0
        
        all_labels = []
        all_preds = []
        
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                val_batches += 1
                
                probs = torch.sigmoid(outputs)
                all_labels.append(labels)
                all_preds.append(probs)
                
        avg_val_loss = val_loss / max(1, val_batches)
        
        # Concat
        all_labels = torch.cat(all_labels)
        all_preds = torch.cat(all_preds)
        
        from .metrics import compute_metrics
        metrics = compute_metrics(all_labels, all_preds)
        acc = metrics['accuracy']
        f1 = metrics['f1']
        rec = metrics['recall']
        
        print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}")
        print(f"Metrics: Acc={acc:.4f}, F1={f1:.4f}, Recall={rec:.4f}")
        
        print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}, Val Acc={acc:.4f}")
        
        scheduler.step(avg_val_loss)
        
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            best_weights = copy.deepcopy(model.state_dict())
            counter = 0
            save_model(model, save_path)
            print("Found new best model!")
        else:
            counter += 1
            print(f"EarlyStopping counter: {counter}/{patience}")
            if counter >= patience:
                print("Early stopping triggered.")
                break
                
    model.load_state_dict(best_weights)
    return model
