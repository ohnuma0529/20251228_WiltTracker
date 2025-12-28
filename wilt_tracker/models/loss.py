import torch
import torch.nn as nn

class MaskedKeypointLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss(reduction='none') # Don't average yet
        self.bce = nn.BCELoss(reduction='none')

    def forward(self, pred_reg, pred_conf, target_reg, target_mask=None):
        """
        pred_reg: [B, 8] (cx, cy, w, h, bx, by, tx, ty)
        pred_conf: [B, 1] 
        target_reg: [B, 8]
        target_mask: [B] (1 if valid target, 0 if ignore/background) - Optional if we only sample Positives
        """
        # Regression Loss (MSE)
        # We only really care about regression if it IS a leaf.
        # In our SOT cropping setup, the crop IS centered on a target leaf. 
        # So target_mask is effectively always 1 for the Sampled Leaf.
        
        loss_reg = self.mse(pred_reg, target_reg) # [B, 8]
        loss_reg = loss_reg.mean(dim=1) # [B]
        
        # Confidence Loss
        # We want the model to output 1.0 for this crop.
        target_conf = torch.ones_like(pred_conf)
        loss_conf = self.bce(pred_conf, target_conf) # [B, 1]
        loss_conf = loss_conf.squeeze(1) # [B]
        
        # Total Loss
        # Weighted sum?
        # Typically reg loss is small (since coords are 0-1).
        loss = loss_reg * 10.0 + loss_conf
        
        return loss.mean()
