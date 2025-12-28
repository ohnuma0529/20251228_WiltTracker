import os
import argparse
import sys
import yaml
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from wilt_tracker.data.dataset import LeafTrackingDataset
from wilt_tracker.models.temporal_net import TemporalKeypointModel
from wilt_tracker.models.loss import MaskedKeypointLoss

def train(config_path):
    # Load Config
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    
    print(f"Loaded config from {config_path}")
    print(cfg)
    
    device = torch.device(cfg['training']['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Dataset & Dataloader
    print("Loading datasets...")
    train_set = LeafTrackingDataset(
        csv_dir=cfg['data']['csv_dir'],
        image_root=cfg['data']['image_root'],
        past_frames=cfg['data']['past_frames'],
        mode='train',
        crop_size=(cfg['data']['img_size'], cfg['data']['img_size']),
        scale_factor=cfg['data']['scale_factor']
    )
    val_set = LeafTrackingDataset(
        csv_dir=cfg['data']['csv_dir'],
        image_root=cfg['data']['image_root'],
        past_frames=cfg['data']['past_frames'],
        mode='val',
        crop_size=(cfg['data']['img_size'], cfg['data']['img_size']),
        scale_factor=cfg['data']['scale_factor']
    )
    
    train_loader = DataLoader(
        train_set, 
        batch_size=cfg['training']['batch_size'], 
        shuffle=True, 
        num_workers=cfg['training']['num_workers']
    )
    val_loader = DataLoader(
        val_set, 
        batch_size=cfg['training']['batch_size'], 
        shuffle=False, 
        num_workers=cfg['training']['num_workers']
    )
    
    print(f"Train samples: {len(train_set)}")
    print(f"Val samples: {len(val_set)}")
    
    # 2. Model
    model = TemporalKeypointModel(
        past_frames=cfg['data']['past_frames'], 
        backbone=cfg['model']['backbone']
    )
    
    # Optional: Load pretrained if defined in config? 
    # Current implementation loads imagenet pretrained by default inside class.
    
    model = model.to(device)
    
    # 3. Optimizer & Loss
    criterion = MaskedKeypointLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg['training']['learning_rate'])
    
    # 4. Training Loop
    epochs = cfg['training']['epochs']
    best_val_loss = float('inf')
    save_dir = cfg['experiment']['save_dir']
    os.makedirs(save_dir, exist_ok=True)
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in pbar:
            curr_img = batch['current_img'].to(device)
            past_frames = batch['past_frames'].to(device)
            mask_pad = batch['padding_mask'].to(device)
            target_reg = batch['target_reg'].to(device)
            
            optimizer.zero_grad()
            pred_reg, pred_conf = model(curr_img, past_frames, mask_pad)
            
            loss = criterion(pred_reg, pred_conf, target_reg)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                curr_img = batch['current_img'].to(device)
                past_frames = batch['past_frames'].to(device)
                mask_pad = batch['padding_mask'].to(device)
                target_reg = batch['target_reg'].to(device)
                
                pred_reg, pred_conf = model(curr_img, past_frames, mask_pad)
                loss = criterion(pred_reg, pred_conf, target_reg)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = os.path.join(save_dir, 'best_model.pth')
            torch.save(model.state_dict(), save_path)
            print(f"Saved best model to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/default_config.yaml', help='Path to config file')
    args = parser.parse_args()
    
    if not os.path.exists(args.config):
        print(f"Config file not found: {args.config}")
        sys.exit(1)
        
    train(args.config)
