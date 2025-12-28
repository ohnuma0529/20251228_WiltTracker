import os
import glob
import csv
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import re
from datetime import datetime, timedelta
from collections import defaultdict

class LeafTrackingDataset(Dataset):
    def __init__(self, csv_dir, image_root, past_frames=5, mode='train', crop_size=(256, 256), scale_factor=3.0):
        """
        Args:
            csv_dir: Directory containing annotation CSVs.
            image_root: Root directory of images.
            past_frames (N): Number of past frames to retrieve.
            mode: 'train', 'val', or 'test'.
            crop_size: Target size for model input (H, W).
            scale_factor: Context crop factor (default 3.0).
        """
        self.image_root = image_root
        self.past_frames = past_frames
        self.mode = mode
        self.crop_size = crop_size
        self.scale_factor = scale_factor
        
        # 1. Load and Split Data
        self.data_map = self._load_data(csv_dir)
        
        # 2. Augmentation (Jittering) for Train
        self.transform = transforms.Compose([
            transforms.ToTensor(), # [0, 1]
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _load_data(self, csv_dir):
        """
        Loads all CSVs, sorts by date, and splits into train/val/test using standard libraries.
        Returns a list of samples.
        """
        csv_files = sorted(glob.glob(os.path.join(csv_dir, "*.csv")))
        all_data = []
        
        # Collect all rows
        for csv_path in csv_files:
            try:
                # Parse filename for date (Area_Date.csv)
                filename_base = os.path.basename(csv_path)
                match = re.match(r'(\d+)_(\d+)\.csv', filename_base)
                if not match:
                    continue
                area_id, date_str = match.groups()
                
                with open(csv_path, 'r', newline='') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        img_name = row['filename']
                        # Parse full timestamp from filename: {Area}_{Cam}_HDR_{Date}-{HHMM}.jpg
                        ts_match = re.search(r'-(\d{4})\.jpg$', img_name)
                        if not ts_match:
                            continue
                        hhmm = ts_match.group(1)
                        full_ts_str = f"{date_str}-{hhmm}"
                        try:
                            dt = datetime.strptime(full_ts_str, "%Y%m%d-%H%M")
                        except ValueError:
                            continue
                        
                        all_data.append({
                            'filename': img_name,
                            'area_id': area_id,
                            'date': date_str,
                            'timestamp': dt,
                            'leaf_id': row['leaf_id'],
                            'bbox': [float(row['bbox_xmin']), float(row['bbox_ymin']), float(row['bbox_xmax']), float(row['bbox_ymax'])],
                            'base': [float(row['base_x']), float(row['base_y'])],
                            'tip': [float(row['tip_x']), float(row['tip_y'])],
                            'width': int(row['image_width']),
                            'height': int(row['image_height'])
                        })
            except Exception as e:
                print(f"Skipping {csv_path}: {e}")

        if not all_data:
            return []

        # Get unique dates for splitting
        unique_dates = sorted(list(set(d['date'] for d in all_data)))
        num_days = len(unique_dates)
        
        # Split Strategy:
        if num_days >= 44:
            train_dates = unique_dates[:35]
            val_dates = unique_dates[35:40]
            test_dates = unique_dates[40:]
        elif num_days > 10:
            # Fallback for implementation phase with partial data
            test_dates = unique_dates[-3:]
            val_dates = unique_dates[-7:-3]
            train_dates = unique_dates[:-7]
        else:
            # Minimal fallback
            test_dates = unique_dates[-1:]
            val_dates = unique_dates[-2:-1]
            train_dates = unique_dates[:-2]
        
        target_dates = set()
        if self.mode == 'train':
            target_dates = set(train_dates)
        elif self.mode == 'val':
            target_dates = set(val_dates)
        else:
            target_dates = set(test_dates)
        
        # Filter by date
        filtered_data = [d for d in all_data if d['date'] in target_dates]
        
        # Group by Track ID (Area_LeafID)
        grouped = defaultdict(list)
        for d in filtered_data:
            track_uid = f"{d['area_id']}_{d['leaf_id']}"
            d['track_uid'] = track_uid
            grouped[track_uid].append(d)
        
        samples = []
        
        for track_uid, records in grouped.items():
            # Sort by timestamp
            records.sort(key=lambda x: x['timestamp'])
            
            for i in range(len(records)):
                current = records[i]
                
                # Check existance of image file
                img_rel_path = os.path.join(current['area_id'], current['date'], current['filename'])
                img_full_path = os.path.join(self.image_root, img_rel_path)
                
                if not os.path.exists(img_full_path):
                    continue
                
                past_list = []
                for p in range(1, self.past_frames + 1):
                    prev_idx = i - p
                    if prev_idx >= 0:
                        past_rec = records[prev_idx]
                        time_diff = current['timestamp'] - past_rec['timestamp']
                        if time_diff < timedelta(minutes=60):
                            p_img_rel = os.path.join(past_rec['area_id'], past_rec['date'], past_rec['filename'])
                            p_full = os.path.join(self.image_root, p_img_rel)
                            if os.path.exists(p_full):
                                past_list.append(past_rec)
                            else:
                                past_list.append(None)
                        else:
                            past_list.append(None)
                    else:
                        past_list.append(None)
                
                samples.append({
                    'current': current,
                    'past': past_list,
                    'img_path': img_full_path
                })
                
        return samples

    def __len__(self):
        return len(self.data_map)

    def _get_crop_params(self, sample_info):
        """
        Calculates crop coordinates (normalized) and scale.
        Applies Jittering if Training.
        """
        bbox = sample_info['bbox'] # [x1, y1, x2, y2] normalized
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        
        # Base size (max dimension)
        base_size = max(w, h)
        
        # Scale Factor
        s = self.scale_factor
        
        # Jittering (Shift & Scale) for Train
        if self.mode == 'train':
            # Random shift center (up to 10% of size)
            cx += np.random.uniform(-0.1, 0.1) * w
            cy += np.random.uniform(-0.1, 0.1) * h
            # Random scale (e.g., 2.5 to 3.5)
            s = self.scale_factor * np.random.uniform(0.9, 1.1)
            
        crop_w = base_size * s
        crop_h = base_size * s # Square crop logic generally easier
        
        # Calculate ROI in normalized coords
        x1 = cx - crop_w / 2
        y1 = cy - crop_h / 2
        x2 = cx + crop_w / 2
        y2 = cy + crop_h / 2
        
        return [x1, y1, x2, y2]

    def _crop_and_resize(self, img, crop_coords):
        """
        Crops image using normalized coordinates (can go outside [0,1], meaning padding).
        Resizes to self.crop_size.
        """
        w, h = img.size
        x1, y1, x2, y2 = crop_coords
        
        # Convert to pixels
        px1 = int(x1 * w)
        py1 = int(y1 * h)
        px2 = int(x2 * w)
        py2 = int(y2 * h)
        
        # Calculate output size needed before resize
        cw = px2 - px1
        ch = py2 - py1
        
        # Safe Crop Method:
        # 1. Intersect crop rect with image rect
        ix1 = max(0, px1)
        iy1 = max(0, py1)
        ix2 = min(w, px2)
        iy2 = min(h, py2)
        
        if ix2 > ix1 and iy2 > iy1:
            patch = img.crop((ix1, iy1, ix2, iy2))
        else:
            # Completely out of view
            patch = Image.new('RGB', (1, 1)) # dummy
            
        # Create canvas of desired crop size (Black padding)
        canvas = Image.new('RGB', (cw, ch), (0, 0, 0))
        
        # Paste patch at offset
        ox = ix1 - px1
        oy = iy1 - py1
        canvas.paste(patch, (ox, oy))
        
        # Resize to fixed input size
        return canvas.resize(self.crop_size, Image.BILINEAR)

    def _generate_heatmap(self, W, H, centers, σ=3):
        """
        Generates Gaussian heatmaps.
        centers: list of (x, y) normalized in the CROP system.
        """
        # Create meshgrid
        xs = torch.arange(0, W, 1).float().view(1, W).repeat(H, 1)
        ys = torch.arange(0, H, 1).float().view(H, 1).repeat(1, W)
        
        heatmap = torch.zeros(H, W)
        
        for (cx, cy) in centers:
            # Convert crop-relative normalized coords to heatmap pixel coords
            cpx = cx * W
            cpy = cy * H
            
            # Gaussian info
            dist = (xs - cpx)**2 + (ys - cpy)**2
            heatmap += torch.exp(-dist / (2 * σ**2))
            
        return heatmap

    def _transform_coords_to_crop(self, global_coords, crop_coords):
        """
        Transforms global normalized coords (e.g. bbox) to crop-relative normalized coords.
        global_coords: [x1, y1]
        crop_coords: [cx1, cy1, cx2, cy2]
        """
        cx1, cy1, cx2, cy2 = crop_coords
        cw = cx2 - cx1
        ch = cy2 - cy1
        
        gx, gy = global_coords
        
        rx = (gx - cx1) / cw
        ry = (gy - cy1) / ch
        
        return rx, ry

    def __getitem__(self, idx):
        sample = self.data_map[idx]
        current_rec = sample['current']
        past_recs = sample['past']
        
        # 1. Determine Crop Region (based on CURRENT Frame BBox)
        crop_coords = self._get_crop_params(current_rec) # [x1, y1, x2, y2] normalized
        
        # 2. Load & Process Current Frame
        try:
            curr_img = Image.open(sample['img_path']).convert('RGB')
            curr_crop = self._crop_and_resize(curr_img, crop_coords)
            curr_tensor = self.transform(curr_crop)
        except Exception:
            # Fallback for corrupted image
            curr_tensor = torch.zeros(3, self.crop_size[0], self.crop_size[1])

        # 3. Load & Process Past Frames
        past_tensors = []
        mask_padding = [] # 1 if valid, 0 if padding
        
        for prec in past_recs:
            if prec is None:
                # Padding: Zero image + Zero heatmap
                # Tensor shape: RGB(3) + Heatmaps(3: Center, Base, Tip) = 6 channels
                p_tensor = torch.zeros(6, self.crop_size[0], self.crop_size[1])
                mask_padding.append(0.0)
            else:
                # Construct path
                p_rel = os.path.join(prec['area_id'], prec['date'], prec['filename'])
                p_path = os.path.join(self.image_root, p_rel)
                
                try:
                    p_img = Image.open(p_path).convert('RGB')
                    p_crop = self._crop_and_resize(p_img, crop_coords) # Use same crop frame as current! (Aligned)
                    p_rgb = self.transform(p_crop)
                    
                    # Generate Heatmaps for Past Frame Track info
                    # Past BBox Center
                    pbx_c = (prec['bbox'][0] + prec['bbox'][2]) / 2
                    pby_c = (prec['bbox'][1] + prec['bbox'][3]) / 2
                    
                    # Transform to Crop System
                    rx_c, ry_c = self._transform_coords_to_crop([pbx_c, pby_c], crop_coords)
                    rx_b, ry_b = self._transform_coords_to_crop(prec['base'], crop_coords)
                    rx_t, ry_t = self._transform_coords_to_crop(prec['tip'], crop_coords)
                    
                    # Generate 3 heatmaps
                    hm_center = self._generate_heatmap(self.crop_size[1], self.crop_size[0], [(rx_c, ry_c)])
                    hm_base = self._generate_heatmap(self.crop_size[1], self.crop_size[0], [(rx_b, ry_b)])
                    hm_tip = self._generate_heatmap(self.crop_size[1], self.crop_size[0], [(rx_t, ry_t)])
                    
                    bg_hm = torch.stack([hm_center, hm_base, hm_tip], dim=0) # [3, H, W]
                    
                    # Concat RGB + HM
                    p_tensor = torch.cat([p_rgb, bg_hm], dim=0) # [6, H, W]
                    mask_padding.append(1.0)
                    
                except Exception:
                    p_tensor = torch.zeros(6, self.crop_size[0], self.crop_size[1])
                    mask_padding.append(0.0)
            
            past_tensors.append(p_tensor)

        # Stack Past Frames
        past_stack = torch.stack(past_tensors) # [N, 6, H, W]
        mask_padding_t = torch.tensor(mask_padding, dtype=torch.float32) # [N]

        # 4. Generate Targets (Regression & Mask)
        curr_bbox = current_rec['bbox']
        gcx = (curr_bbox[0] + curr_bbox[2]) / 2
        gcy = (curr_bbox[1] + curr_bbox[3]) / 2
        gw = curr_bbox[2] - curr_bbox[0]
        gh = curr_bbox[3] - curr_bbox[1]
        
        crop_w = crop_coords[2] - crop_coords[0]
        crop_h = crop_coords[3] - crop_coords[1]
        
        # Target: Center relative to crop
        tcx, tcy = self._transform_coords_to_crop([gcx, gcy], crop_coords)
        # Target: Size normalized by crop size
        tw = gw / crop_w
        th = gh / crop_h
        
        # Keypoints
        tbx, tby = self._transform_coords_to_crop(current_rec['base'], crop_coords)
        ttx, tty = self._transform_coords_to_crop(current_rec['tip'], crop_coords)
        
        target_reg = torch.tensor([tcx, tcy, tw, th, tbx, tby, ttx, tty], dtype=torch.float32)
        
        return {
            'current_img': curr_tensor,      # [3, H, W]
            'past_frames': past_stack,       # [N, 6, H, W]
            'padding_mask': mask_padding_t,  # [N]
            'target_reg': target_reg,        # [8] (cx, cy, w, h, bx, by, tx, ty)
            'leaf_id': sample['current']['track_uid']
        }
