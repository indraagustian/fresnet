import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class NonBottleneck1D(nn.Module):
    def __init__(self, channels, drop_prob=0.0, dilation=1):
        super().__init__()
        self.conv3x1 = nn.Conv2d(channels, channels, (3, 1), stride=1, padding=(1, 0), bias=True)
        self.conv1x3 = nn.Conv2d(channels, channels, (1, 3), stride=1, padding=(0, 1), bias=True)
        self.bn1 = nn.BatchNorm2d(channels)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(p=drop_prob)
        if dilation > 1:
            self.conv1x3 = nn.Conv2d(channels, channels, (1, 3), stride=1, padding=(0, dilation), bias=True, dilation=dilation)

    def forward(self, x):
        out = self.dropout(self.relu(self.bn2(self.conv1x3(self.relu(self.bn1(self.conv3x1(x)))))))
        return out + x

class LearningToDownsample(nn.Module):
    def __init__(self, in_c, dw1, dw2, out_c):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(in_c, dw1, 3, 2, 1, bias=False), nn.BatchNorm2d(dw1), nn.ReLU(True))
        self.ds1 = nn.Sequential(nn.Conv2d(dw1, dw1, 3, 2, 1, groups=dw1, bias=False), nn.Conv2d(dw1, dw2, 1, bias=False), nn.BatchNorm2d(dw2), nn.ReLU(True))
        self.ds2 = nn.Sequential(nn.Conv2d(dw2, dw2, 3, 2, 1, groups=dw2, bias=False), nn.Conv2d(dw2, out_c, 1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(True))
    def forward(self, x): 
        return self.ds2(self.ds1(self.conv1(x)))

class GlobalFeatureExtractor(nn.Module):
    def __init__(self, in_c, block_c, num_blocks, dilations):
        super().__init__()
        self.transition = nn.Sequential(nn.Conv2d(in_c, block_c, 1, bias=False), nn.BatchNorm2d(block_c), nn.ReLU(True))
        self.blocks = nn.Sequential()
        for i in range(num_blocks):
            d = dilations[i] if i < len(dilations) else 1
            self.blocks.add_module(f'fres_block_{i}', NonBottleneck1D(block_c, 0.1, d))
    def forward(self, x): 
        return self.blocks(self.transition(x))

class ECALayer(nn.Module):
    def __init__(self, channel, gamma=2, b=1):
        super(ECALayer, self).__init__()
        t = int(abs((math.log(channel, 2) + b) / gamma))
        k = t if t % 2 else t + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        return x * self.sigmoid(y)

class FeatureFusionModule(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(in_c, out_c, 1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(True))
        self.conv2 = nn.Sequential(nn.Conv2d(out_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(True))
        self.eca = ECALayer(out_c)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.attn = nn.Sequential(nn.Conv2d(out_c, out_c, 1, bias=False), nn.Sigmoid())
    def forward(self, high_res, low_res):
        low_res_up = F.interpolate(low_res, size=high_res.shape[2:], mode='bilinear', align_corners=True)
        out = self.conv2(self.conv1(torch.cat([high_res, low_res_up], dim=1)))
        out = self.eca(out)
        return out * self.attn(self.pool(out))

class UpsamplerBlock(nn.Module):
    def __init__(self, ninput, noutput):
        super().__init__()
        self.conv = nn.ConvTranspose2d(ninput, noutput, 3, stride=2, padding=1, output_padding=1, bias=True)
        self.bn = nn.BatchNorm2d(noutput, eps=1e-3)
    def forward(self, input): 
        return F.relu(self.bn(self.conv(input)))

class DecoderNBB(nn.Module):
    def __init__(self, chann, dropprob=0.0):
        super().__init__()
        self.conv3x1_1 = nn.Conv2d(chann, chann, (3, 1), stride=1, padding=(1, 0), bias=True)
        self.conv1x3_1 = nn.Conv2d(chann, chann, (1, 3), stride=1, padding=(0, 1), bias=True)
        self.bn1 = nn.BatchNorm2d(chann, eps=1e-03)
        self.conv3x1_2 = nn.Conv2d(chann, chann, (3, 1), stride=1, padding=(1, 0), bias=True)
        self.conv1x3_2 = nn.Conv2d(chann, chann, (1, 3), stride=1, padding=(0, 1), bias=True)
        self.bn2 = nn.BatchNorm2d(chann, eps=1e-03)
        self.dropout = nn.Dropout2d(dropprob)
    def forward(self, input):
        out = F.relu(self.bn1(self.conv1x3_1(F.relu(self.conv3x1_1(input)))))
        out = self.bn2(self.conv1x3_2(F.relu(self.conv3x1_2(out))))
        if self.dropout.p != 0: 
            out = self.dropout(out)
        return F.relu(out + input)

class ERFNetStyleDecoder(nn.Module):
    def __init__(self, in_channels=128, num_classes=3):
        super().__init__()
        self.up1 = UpsamplerBlock(in_channels, 64)
        self.nbb1 = DecoderNBB(64, 0.0)
        self.nbb2 = DecoderNBB(64, 0.0)
        self.up2 = UpsamplerBlock(64, 16)
        self.nbb3 = DecoderNBB(16, 0.0)
        self.nbb4 = DecoderNBB(16, 0.0)
        self.seg_head = nn.ConvTranspose2d(16, num_classes, 2, stride=2, padding=0, output_padding=0, bias=True)
    def forward(self, x):
        return self.seg_head(self.nbb4(self.nbb3(self.up2(self.nbb2(self.nbb1(self.up1(x)))))))

class FRESNet_PCL_ECA_ERFNetDec(nn.Module):
    def __init__(self, num_classes=3, in_channels=3):
        super().__init__()
        self.ltd = LearningToDownsample(in_channels, 32, 48, 64)
        self.gfe = GlobalFeatureExtractor(64, 96, 3, dilations=[1, 2, 4])
        self.ffm = FeatureFusionModule(64 + 96, 128)
        self.decoder = ERFNetStyleDecoder(in_channels=128, num_classes=num_classes)

    def forward(self, x, return_features=False, return_kd=False):
        low = self.ltd(x)
        glob = self.gfe(low)
        fused = self.ffm(low, glob)
        out = self.decoder(fused)
        if return_kd:
            features_up = F.interpolate(fused, size=x.shape[2:], mode='bilinear', align_corners=True)
            return out, features_up, fused
        if return_features:
            features_up = F.interpolate(fused, size=x.shape[2:], mode='bilinear', align_corners=True)
            return out, features_up
        return out

class PixelContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.1, max_samples=128):
        super().__init__()
        self.temperature = temperature
        self.max_samples = max_samples
    def forward(self, features, masks):
        B, C, H, W = features.shape
        features = features.permute(0, 2, 3, 1).reshape(-1, C)
        masks = masks.reshape(-1)
        loss = 0.0
        classes = [0, 1, 2]
        sampled_features = {}
        for cls in classes:
            idx = (masks == cls).nonzero(as_tuple=True)[0]
            if len(idx) > self.max_samples:
                idx = idx[torch.randperm(len(idx), device=features.device)[:self.max_samples]]
            if len(idx) > 0:
                sampled_features[cls] = F.normalize(features[idx], p=2, dim=1)
            else:
                sampled_features[cls] = torch.empty((0, C), device=features.device)
        valid_classes = 0
        for cls in [1, 2]:
            anchors = sampled_features[cls]
            if anchors.size(0) < 2: continue
            sim_pos = torch.matmul(anchors, anchors.T) / self.temperature
            sim_pos.masked_fill_(torch.eye(anchors.size(0), device=features.device).bool(), -1e9)
            negatives = [sampled_features[c] for c in classes if c != cls and sampled_features[c].size(0) > 0]
            if not negatives: continue
            negatives = torch.cat(negatives, dim=0)
            sim_neg = torch.matmul(anchors, negatives.T) / self.temperature
            sim_all = torch.cat([sim_pos, sim_neg], dim=1)
            loss += - (torch.logsumexp(sim_pos, dim=1) - torch.logsumexp(sim_all, dim=1)).mean()
            valid_classes += 1
        if valid_classes == 0:
            return torch.tensor(0.0, device=features.device, requires_grad=True)
        return loss / valid_classes