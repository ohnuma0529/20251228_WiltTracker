import os
import argparse
import re
import csv
import torch
import numpy as np
import cv2
import sys
from PIL import Image
from torchvision import transforms
from collections import defaultdict, deque
from datetime import datetime, timedelta

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from wilt_tracker.models.temporal_net import TemporalKeypointModel

def get_crop_params(bbox, scale_factor=3.0, jitter=False):
    """
    Computes crop coordinates (normalized) from a bbox [x1, y1, x2, y2].
    """
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    
    base_size = max(w, h)
    s = scale_factor
    
    crop_w = base_size * s
    crop_h = base_size * s
    
    x1 = cx - crop_w / 2
    y1 = cy - crop_h / 2
    x2 = cx + crop_w / 2
    y2 = cy + crop_h / 2
    
    return [x1, y1, x2, y2]

def crop_and_resize(img_pil, crop_coords, output_size=(256, 256)):
    w, h = img_pil.size
    x1, y1, x2, y2 = crop_coords
    
    px1, py1 = int(x1 * w), int(y1 * h)
    px2, py2 = int(x2 * w), int(y2 * h)
    
    cw, ch = px2 - px1, py2 - py1
    
    # Safe Crop
    ix1, iy1 = max(0, px1), max(0, py1)
    ix2, iy2 = min(w, px2), min(h, py2)
    
    if ix2 > ix1 and iy2 > iy1:
        patch = img_pil.crop((ix1, iy1, ix2, iy2))
    else:
        patch = Image.new('RGB', (1, 1))
        
    canvas = Image.new('RGB', (cw, ch), (0, 0, 0))
    ox, oy = ix1 - px1, iy1 - py1
    canvas.paste(patch, (ox, oy))
    
    return canvas.resize(output_size, Image.BILINEAR)

def generate_heatmap(W, H, centers, σ=3):
    xs = torch.arange(0, W, 1).float().view(1, W).repeat(H, 1)
    ys = torch.arange(0, H, 1).float().view(H, 1).repeat(1, W)
    heatmap = torch.zeros(H, W)
    for (cx, cy) in centers:
        # cx, cy are normalized [0,1] relative to crop
        cpx, cpy = cx * W, cy * H
        dist = (xs - cpx)**2 + (ys - cpy)**2
        heatmap += torch.exp(-dist / (2 * σ**2))
    return heatmap

def transform_global_to_crop(gx, gy, crop_coords):
    cx1, cy1, cx2, cy2 = crop_coords
    cw = cx2 - cx1
    ch = cy2 - cy1
    rx = (gx - cx1) / cw
    ry = (gy - cy1) / ch
    return rx, ry

def transform_crop_to_global(rx, ry, crop_coords):
    cx1, cy1, cx2, cy2 = crop_coords
    cw = cx2 - cx1
    ch = cy2 - cy1
    gx = rx * cw + cx1
    gy = ry * ch + cy1
    return gx, gy

class TrackerEvaluator:
    def __init__(self, model_path, image_root, device='cuda'):
        self.device = device
        self.image_root = image_root
        
        # Load Model
        self.model = TemporalKeypointModel(past_frames=5, backbone='resnet18')
        checkpoint = torch.load(model_path, map_location=device)
        self.model.load_state_dict(checkpoint)
        self.model.to(device)
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def load_test_data(self, csv_dir):
        # Load all data similar to Dataset
        print(f"Loading test data from {csv_dir}...")
        try:
            csv_files = sorted(os.listdir(csv_dir))
        except FileNotFoundError:
            print(f"Error: {csv_dir} not found.")
            return {}

        all_data = []
        for f in csv_files:
            if not f.endswith('.csv'): continue
            path = os.path.join(csv_dir, f)
            match = re.match(r'(\d+)_(\d+)\.csv', f)
            if not match: continue
            area_id, date_str = match.groups()
            
            with open(path, 'r') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    img_name = row['filename']
                    # Timestamp
                    ts_match = re.search(r'-(\d{4})\.jpg$', img_name)
                    if not ts_match: continue
                    hhmm = ts_match.group(1)
                    full_ts_str = f"{date_str}-{hhmm}"
                    try:
                        dt = datetime.strptime(full_ts_str, "%Y%m%d-%H%M")
                    except: continue

                    all_data.append({
                        'filename': img_name,
                        'area_id': area_id,
                        'date': date_str,
                        'timestamp': dt,
                        'leaf_id': row['leaf_id'],
                        'bbox': [float(row['bbox_xmin']), float(row['bbox_ymin']), float(row['bbox_xmax']), float(row['bbox_ymax'])],
                        'base': [float(row['base_x']), float(row['base_y'])],
                        'tip': [float(row['tip_x']), float(row['tip_y'])],
                        'track_uid': f"{area_id}_{row['leaf_id']}"
                    })
        
        # Filter for "Test Set" logic (last 4 days or all if explicit)
        if not all_data:
            return {}

        unique_dates = sorted(list(set(d['date'] for d in all_data)))
        if len(unique_dates) >= 44:
            target_dates = set(unique_dates[40:])
        else:
            target_dates = set(unique_dates[-3:]) # fallback
            
        test_data = [d for d in all_data if d['date'] in target_dates]
        
        # Group by Track
        grouped = defaultdict(list)
        for d in test_data:
            grouped[d['track_uid']].append(d)
        
        # Sort each track
        for k in grouped:
            grouped[k].sort(key=lambda x: x['timestamp'])
            
        print(f"Loaded {len(test_data)} test samples in {len(grouped)} tracks.")
        return grouped

    def run_tracking(self, track_data, mode='recursive', visualize=False, output_dir='vis_results'):
        """
        mode: 'oracle' (use GT for past), 'recursive' (use pred for past), 'none' (zero past)
        """
        past_buffer = deque(maxlen=5) # Stores dictionaries of {bbox, base, tip, filename, timestamp, area_id, date}
        results = []
        
        for i, current_gt in enumerate(track_data):
            img_rel = os.path.join(current_gt['area_id'], current_gt['date'], current_gt['filename'])
            img_path = os.path.join(self.image_root, img_rel)
            
            if not os.path.exists(img_path):
                continue

            # 1. Determine Input Crop
            prev_info = None
            if i > 0:
                prev_gt = track_data[i-1]
                if mode == 'recursive':
                   # Get last prediction from results
                   if results:
                       prev_info = results[-1] # This is the PREDICTION
                   else:
                       prev_info = prev_gt # Fallback (shouldn't happen if i>0)
                else:
                    prev_info = prev_gt # ORACLE / NONE uses GT
            else:
                prev_info = current_gt # Start with GT
            
            # Crop based on prev_info BBox
            crop_coords = get_crop_params(prev_info['bbox'])
            
            # Load Current Image
            try:
                curr_img_pil = Image.open(img_path).convert('RGB')
                curr_crop = crop_and_resize(curr_img_pil, crop_coords)
                curr_tensor = self.transform(curr_crop).unsqueeze(0).to(self.device)
            except:
                continue

            # 2. Construct Past Stream
            past_tensors = []
            mask_padding = []
            
            # We need 5 past frames. Check buffer or GT list.
            for p in range(1, 6):
                
                # If mode is 'none', we explicitly force empty/padding
                if mode == 'none':
                    past_tensors.append(torch.zeros(6, 256, 256))
                    mask_padding.append(0.0)
                    continue

                # We need t-p.
                target_idx = i - p
                p_data = None
                
                if mode == 'oracle':
                    if target_idx >= 0:
                        p_data = track_data[target_idx] # GT
                else:
                    # Recursive
                    if len(past_buffer) >= p:
                        p_data = past_buffer[-p] # PREDICTION
                
                # Process p_data
                if p_data:
                    # Check time gap?
                    time_diff = current_gt['timestamp'] - p_data['timestamp']
                    if time_diff < timedelta(minutes=60):
                        # Load Past Image
                        p_img_rel = os.path.join(p_data['area_id'], p_data['date'], p_data['filename'])
                        p_img_full = os.path.join(self.image_root, p_img_rel)
                        if os.path.exists(p_img_full):
                            try:
                                p_pil = Image.open(p_img_full).convert('RGB')
                                p_crop = crop_and_resize(p_pil, crop_coords) # SAME CROP as Current
                                p_rgb = self.transform(p_crop)
                                
                                # Generate Heatmaps (Project p_data keypoints to Current Crop)
                                # Center
                                pbx_c = (p_data['bbox'][0] + p_data['bbox'][2]) / 2
                                pby_c = (p_data['bbox'][1] + p_data['bbox'][3]) / 2
                                rx_c, ry_c = transform_global_to_crop(pbx_c, pby_c, crop_coords)
                                
                                # Base/Tip
                                rx_b, ry_b = transform_global_to_crop(p_data['base'][0], p_data['base'][1], crop_coords)
                                rx_t, ry_t = transform_global_to_crop(p_data['tip'][0], p_data['tip'][1], crop_coords)
                                
                                hm_c = generate_heatmap(256, 256, [(rx_c, ry_c)])
                                hm_b = generate_heatmap(256, 256, [(rx_b, ry_b)])
                                hm_t = generate_heatmap(256, 256, [(rx_t, ry_t)])
                                
                                bg_hm = torch.stack([hm_c, hm_b, hm_t], dim=0)
                                p_tensor = torch.cat([p_rgb, bg_hm], dim=0)
                                past_tensors.append(p_tensor)
                                mask_padding.append(1.0)
                            except:
                                past_tensors.append(torch.zeros(6, 256, 256))
                                mask_padding.append(0.0)
                        else:
                            past_tensors.append(torch.zeros(6, 256, 256))
                            mask_padding.append(0.0)
                    else:
                        past_tensors.append(torch.zeros(6, 256, 256))
                        mask_padding.append(0.0)
                else:
                    past_tensors.append(torch.zeros(6, 256, 256))
                    mask_padding.append(0.0)

            # Stack
            past_stack = torch.stack(past_tensors).unsqueeze(0).to(self.device) # [1, N, 6, H, W]
            mask_t = torch.tensor(mask_padding).unsqueeze(0).to(self.device)
            
            # Inference
            with torch.no_grad():
                pred_reg, pred_conf = self.model(curr_tensor, past_stack, mask_t)
                
            # Parse Output (Relative to Crop)
            reg = pred_reg[0].cpu().numpy() # [cx, cy, w, h, bx, by, tx, ty]
            
            # Convert to Global
            gcx, gcy = transform_crop_to_global(reg[0], reg[1], crop_coords)
            gw = reg[2] * (crop_coords[2] - crop_coords[0])
            gh = reg[3] * (crop_coords[3] - crop_coords[1])
            
            gx1 = gcx - gw/2
            gy1 = gcy - gh/2
            gx2 = gcx + gw/2
            gy2 = gcy + gh/2
            
            gbx, gby = transform_crop_to_global(reg[4], reg[5], crop_coords)
            gtx, gty = transform_crop_to_global(reg[6], reg[7], crop_coords)
            
            # Prepare Result Dict
            pred_dict = {
                'filename': current_gt['filename'],
                'timestamp': current_gt['timestamp'],
                'area_id': current_gt['area_id'],
                'date': current_gt['date'],
                'bbox': [gx1, gy1, gx2, gy2],
                'base': [gbx, gby],
                'tip': [gtx, gty],
                'gt_bbox': current_gt['bbox'], # For vis/metric
                'gt_base': current_gt['base'],
                'gt_tip': current_gt['tip']
            }
            results.append(pred_dict)
            
            # Update Buffer (Recursive)
            past_buffer.append(pred_dict)

            # Visualize?
            if visualize and i % 10 == 0: # Save every 10th frame
                self.visualize_sample(img_path, pred_dict, output_dir, mode)
                
        return results

    def visualize_sample(self, img_path, res, output_dir, mode):
        img = cv2.imread(img_path)
        if img is None: return
        h, w = img.shape[:2]
        
        # GT (Green)
        gt_bbox = res['gt_bbox']
        cv2.rectangle(img, (int(gt_bbox[0]*w), int(gt_bbox[1]*h)), (int(gt_bbox[2]*w), int(gt_bbox[3]*h)), (0, 255, 0), 2)
        cv2.circle(img, (int(res['gt_base'][0]*w), int(res['gt_base'][1]*h)), 5, (0, 200, 0), -1)
        cv2.circle(img, (int(res['gt_tip'][0]*w), int(res['gt_tip'][1]*h)), 5, (0, 200, 0), -1)
        
        # Pred (Red)
        p_bbox = res['bbox']
        cv2.rectangle(img, (int(p_bbox[0]*w), int(p_bbox[1]*h)), (int(p_bbox[2]*w), int(p_bbox[3]*h)), (0, 0, 255), 2)
        cv2.circle(img, (int(res['base'][0]*w), int(res['base'][1]*h)), 5, (0, 0, 255), -1)
        cv2.circle(img, (int(res['tip'][0]*w), int(res['tip'][1]*h)), 5, (0, 0, 255), -1)
        
        cv2.putText(img, f"Mode: {mode}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        fname = os.path.basename(res['filename'])
        out_path = os.path.join(output_dir, f"{mode}_{fname}")
        cv2.imwrite(out_path, img)

    def compute_metrics(self, results):
        # IoU for BBox, L2 for Keypoints
        ious = []
        kpt_errs = []
        
        for r in results:
            # IoU
            g = r['gt_bbox']
            p = r['bbox']
            
            xA = max(g[0], p[0])
            yA = max(g[1], p[1])
            xB = min(g[2], p[2])
            yB = min(g[3], p[3])
            
            interArea = max(0, xB - xA) * max(0, yB - yA)
            boxAArea = (g[2] - g[0]) * (g[3] - g[1])
            boxBArea = (p[2] - p[0]) * (p[3] - p[1])
            iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
            ious.append(iou)
            
            # Kpt Distance (Normalized)
            d_base = np.sqrt((r['base'][0]-r['gt_base'][0])**2 + (r['base'][1]-r['gt_base'][1])**2)
            d_tip = np.sqrt((r['tip'][0]-r['gt_tip'][0])**2 + (r['tip'][1]-r['gt_tip'][1])**2)
            kpt_errs.append((d_base + d_tip) / 2)
            
        return np.mean(ious), np.mean(kpt_errs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv_dir', type=str, default='annotations')
    parser.add_argument('--image_root', type=str, default='images')
    parser.add_argument('--model_path', type=str, default='checkpoints/best_model.pth')
    parser.add_argument('--output_dir', type=str, default='vis_results')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    evaluator = TrackerEvaluator(args.model_path, args.image_root)
    tracks = evaluator.load_test_data(args.csv_dir)
    
    if not tracks:
        print("No test data found.")
        sys.exit(0)
        
    track_items = list(tracks.items())[:1] # Truncated for demo
    print(f"Processing {len(track_items)} tracks (truncated) for verification...")
    
    print("Running Zero-Context Verification (Past=None)...")
    all_none_res = []
    
    for uid, track in track_items:
        track = track[:50]
        res = evaluator.run_tracking(track, mode='none', visualize=True, output_dir=args.output_dir)
        all_none_res.extend(res)
        
    iou_n, err_n = evaluator.compute_metrics(all_none_res)
    print(f"[None] mIoU: {iou_n:.4f}, Keypoint Error: {err_n:.4f}")
