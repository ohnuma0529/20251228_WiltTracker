import torch
import torch.nn as nn
import torchvision.models as models

class TemporalGating(nn.Module):
    def __init__(self, feature_dim):
        """
        Computes a gating score (0-1) for past features based on their relevance/reliability.
        """
        super().__init__()
        self.gate_fc = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim // 2),
            nn.ReLU(),
            nn.Linear(feature_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, curr_feat, past_feat, padding_mask=None):
        """
        curr_feat: [B, C]
        past_feat: [B, C]
        padding_mask: [B, 1] (1 if valid, 0 if padding)
        Returns: Fused feature [B, C]
        """
        # Concatenate features to judge relation
        concat = torch.cat([curr_feat, past_feat], dim=1) # [B, 2C]
        gate_score = self.gate_fc(concat) # [B, 1]
        
        # Apply padding mask (force 0 if padding)
        if padding_mask is not None:
            gate_score = gate_score * padding_mask
            
        # Fusion: Current + Gate * Past
        fused = curr_feat + gate_score * past_feat
        return fused, gate_score

class TemporalKeypointModel(nn.Module):
    def __init__(self, past_frames=5, backbone='resnet18'):
        super().__init__()
        self.past_frames = past_frames
        
        # Backbone (Pretrained ResNet)
        if backbone == 'resnet18':
            base = models.resnet18(pretrained=True)
            self.feature_dim = 512
        else:
            base = models.resnet34(pretrained=True)
            self.feature_dim = 512
            
        # Remove FC layers, keep feature extractor
        self.backbone = nn.Sequential(*list(base.children())[:-1]) # Output: [B, 512, 1, 1]
        
        # Past Stream Encoder (Accepts 6 channels: 3 RGB + 3 Heatmap)
        # We can reuse the same backbone structure but modify first layer
        self.past_backbone = models.resnet18(pretrained=False) # No pretrained for 6ch input
        # Modify conv1: 6 input channels
        self.past_backbone.conv1 = nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.past_backbone = nn.Sequential(*list(self.past_backbone.children())[:-1])
        
        # Gating Mechanism
        self.gating = TemporalGating(self.feature_dim)
        
        # Detection Heads
        # Input: Fused Feature [B, 512]
        # Output: 8 values (cx, cy, w, h, bx, by, tx, ty)
        self.reg_head = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 8),
            nn.Sigmoid() # Normalized coordinates [0, 1]
        )
        
        # Objectness/Confidence Head (Is there a leaf?) generally always 1 in this setup
        # But maybe useful for "Ignore" regions if we had background samples.
        self.conf_head = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, current_img, past_frames, padding_mask):
        """
        current_img: [B, 3, H, W]
        past_frames: [B, N, 6, H, W]
        padding_mask: [B, N]
        """
        batch_size = current_img.size(0)
        
        # 1. Extract Current Features
        curr_feat = self.backbone(current_img) # [B, 512, 1, 1]
        curr_feat = curr_feat.view(batch_size, -1) # [B, 512]
        
        # 2. Extract Past Features (Iteratively or Parallel)
        # Flatten batch and time dimensions for efficiency?
        # Shape: [B*N, 6, H, W]
        past_flat = past_frames.view(-1, 6, past_frames.size(3), past_frames.size(4))
        past_feat_flat = self.past_backbone(past_flat) # [B*N, 512, 1, 1]
        past_feat = past_feat_flat.view(batch_size, self.past_frames, -1) # [B, N, 512]
        
        # 3. Temporal Fusion (Recurrent/Iterative Gating)
        # We aggregate past features into the current state.
        # Simple approach: Average pooling weighted by gate? Or LSTM?
        # Requirement: "Gating Mechanism... integrate past info".
        # Let's iterate: updating current feature with each past frame
        
        fused_feat = curr_feat
        
        for t in range(self.past_frames):
            p_feat = past_feat[:, t, :] # [B, 512]
            p_mask = padding_mask[:, t].unsqueeze(1) # [B, 1]
            
            # Gating fusion
            # Note: The order matters. Should we go t-N to t-1?
            # Or just aggregate them all?
            # Let's start with oldest (t-N) and update towards newest?
            # Actually, standard logic is just aggregating context.
            fused_feat, _ = self.gating(fused_feat, p_feat, p_mask)
            
        # 4. Heads
        reg_out = self.reg_head(fused_feat) # [B, 8]
        conf_out = self.conf_head(fused_feat) # [B, 1]
        
        return reg_out, conf_out
