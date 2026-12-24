import sys,hashlib,os
from pathlib import Path
import torch
from torchvision.transforms._presets import ImageClassification
from torchvision.transforms import InterpolationMode
from concurrent.futures import ThreadPoolExecutor
import native_backbones as bb
sys.path.insert(0,'private/dinov2')
from dinov2.hub.backbones import dinov2_vitb14
class Weights:
    url='dinov2_vitb14_pretrain.pth'
bb.weights['dinov2']=Weights
bb.models.dinov2=lambda weights: dinov2_vitb14(pretrained=False)
bb.mode=sys.argv[1]
bb.preset=ImageClassification(crop_size=224,resize_size=256,interpolation=InterpolationMode.BICUBIC)
with ThreadPoolExecutor(6) as bb.pool:bb.run('dinov2',bb.mode)
