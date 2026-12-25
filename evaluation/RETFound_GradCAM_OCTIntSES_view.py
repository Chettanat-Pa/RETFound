"""Load selected OCT B-scans and visualize the model prediction with Grad-CAM.
Based on: https://github.com/ComputationalOpticsGroup/pix2pix-DOPU/blob/main/classifier/evaluation/classifier_GradCAM_OCTIntSES_view.py
"""
import math
import os
import sys
sys.path.insert(0, os.path.abspath(''))
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torchvision.transforms import v2
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from tqdm import tqdm

import models_vit


"""Configs"""
model_path = Path(r"D:\git\RETFound\output_dir\RETFound_mae_PDOCT_OCTIntSES_view_dataset_finetune\checkpoint-best.pth")
input_folder_path = Path(r"D:\git\RETFound\datasets\PDOCT_OCTIntSES_view_dataset\test")

# XXX Sample1: neovascular AMD
# PID = "PID: 00585372__004 (nAMD)"
# input_name = "00585372__20260812_004_OCTIntSES_view"
# bscans = [40,80,240, 120,140,160]

# XXX Sample2: focal choroidal excavation
# PID = "PID: 01476845__003 (Focal choroidal excavation)"
# input_name = "01476845__20260813_003_OCTIntSES_view"
# bscans = [50,100,250, 120,140,150]

# XXX Sample3: macular hole (MH)
# PID = "PID: 03083060__015 (Macular hole)"
# input_name = "03083060_T.O_20260717_015_OCTIntSES_view"
# bscans = [50,100,200, 154,157,160]

# XXX Sample4: pathological myopia
# PID = "PID: 04104246__007 (iAMD + iRORA (incomplete RPE and outer retinal atrophy))"
# input_name = "04104246_HO_20260730_007_OCTIntSES_view"
# bscans = [208,232,256, 83,103,163]

# XXX Sample5: pathological myopia
PID = "PID: 04287579__010 (Pathological myopia)"
input_name = "04287579_K.H_20260717_010_OCTIntSES_view"
bscans = [30,60,90, 114,206,214]

# Hyperparameters
INPUT_SIZE = 224


"""Load the model, set data augmentation, and load Grad-CAM"""
# Load the model
device = torch.device("cuda:0")
checkpoint = torch.load(model_path, map_location=device, weights_only=False)
checkpoint_args = checkpoint["args"]
if checkpoint_args.model != "RETFound_mae":
    raise ValueError(f"Expected a RETFound_mae checkpoint, got {checkpoint_args.model!r}.")
model = models_vit.RETFound_mae(
    img_size=checkpoint_args.input_size,
    num_classes=checkpoint_args.nb_classes,
    global_pool=checkpoint_args.global_pool,
    drop_path_rate=checkpoint_args.drop_path,
)
model.load_state_dict(checkpoint["model"], strict=True)
model.to(device)
model.eval()
# print(model)

# Data augmentation
input_transform = v2.Compose([
    v2.Resize((224,224), interpolation=v2.InterpolationMode.BICUBIC),
    # v2.CenterCrop(INPUT_SIZE),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# Load Grad-CAM
grid_size = checkpoint_args.input_size // 16    # divide without remainder
def reshape_transform(tokens):
    return (
        tokens[:, 1:, :]
        .reshape(tokens.shape[0], grid_size, grid_size, tokens.shape[2])
        .permute(0, 3, 1, 2)
    )
# GradCAM on the last block
print(model)
cam = GradCAM(model=model, target_layers=[model.blocks[-1].norm1], reshape_transform=reshape_transform)


"""Helper functions"""
def load_bscan(input_folder_path, input_name, bscan):
    filename = input_name + f"_{bscan}.png"     # "00585372__20260812_004_OCTIntSES_view_1.png"
    bscan_image = None
    found = False
    for root, _, filenames in os.walk(input_folder_path):
        if filename in filenames:
            input_path = Path(root) / filename
            # print(input_path)
            bscan_image = Image.open(input_path)
            bscan_image = bscan_image.convert("RGB")
            found = True
            break
        if found: break
    
    if bscan_image is None:
        raise FileNotFoundError("No OCTIntSES_view_XXX.png found for {}".format(input_name))
    if bscan < 1 or bscan > 256:
        raise ValueError("Invalid B-scan range: {}".format(bscan))
    
    return bscan_image
                

def load_bscan_tensor(bscan_image):
    bscan_tensor = input_transform(bscan_image)
    bscan_tensor = bscan_tensor.unsqueeze(0)

    return bscan_tensor

def get_prediction(x):
    # with torch.inference_mode():
    x = x.to(device)
    output=model(x)
    prob = torch.softmax(output, dim=1)[0]  # XXX ???
    pred_class = int(prob.argmax().item())  # XXX ???
    prob_pathological = float(prob[1].item())
    
    return pred_class, prob_pathological


def display_overlay(bscan_image, b, bscan_tensor, pred_class, prob_pathological, ax):
    ax.imshow(bscan_image)
    
    heatmap = cam(input_tensor=bscan_tensor, targets=[ClassifierOutputTarget(pred_class)])    # https://jacobgil.github.io/pytorch-gradcam-book/Pixel%20Attribution%20for%20embeddings.html
    w, h = bscan_image.size
    heatmap = torch.nn.functional.interpolate(torch.from_numpy(heatmap).unsqueeze(0), size=(h,w), mode='bilinear')
    heatmap = heatmap.squeeze(0).numpy()    # XXX ???

    heatmap_image = ax.imshow(heatmap[0], cmap='jet', alpha=0.5, vmin=0, vmax=1)
    ax.set_title(f"Bscan: {b}\n{prob_pathological*100:.2f} % of being abnormal")
    
    return heatmap_image

def display_input_and_overlay(bscan_image, b, bscan_tensor, pred_class, prob_pathological, ax):
    """Show input image and overlay Grad-CAM side by side"""
    # Split this subplot into adjacent DOPU and OCT panels.
    input_ax = ax.inset_axes([0.0, 0.0, 0.65, 1.0])   # https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.inset_axes.html
    heatmap_ax = ax.inset_axes([0.65, 0.0, 0.65, 1.0])    # [x0, y0, width, height]

    input_ax.imshow(bscan_image)
    heatmap = cam(input_tensor=bscan_tensor, targets=[ClassifierOutputTarget(pred_class)]) 
    w, h = bscan_image.size
    heatmap = torch.nn.functional.interpolate(torch.from_numpy(heatmap).unsqueeze(0), size=(h,w), mode='bilinear')
    heatmap = heatmap.squeeze(0).numpy()
    input_ax.set_title(f"Bscan: {b} ({prob_pathological*100:.2f} % of being abnormal)", loc='left')
    
    heatmap_ax.imshow(bscan_image)
    heatmap_image = heatmap_ax.imshow(heatmap[0], cmap="jet", alpha=0.5, vmin=0, vmax=1)
    heatmap_ax.set_yticks([])

    ax.set_axis_off()

    return heatmap_image    

def main():
    n_row = 2
    n_col = len(bscans)//n_row
    fig, axs = plt.subplots(n_row, n_col, figsize=(14,7))
    axs = np.asarray(axs).reshape(-1)
    
    heatmap = None

    for i, b in enumerate(tqdm(bscans)):
        bscan_image = load_bscan(input_folder_path, input_name, b)
        bscan_tensor = load_bscan_tensor(bscan_image)
        pred_class, prob_pathological = get_prediction(bscan_tensor)
        
        # heatmap_image = display_overlay(bscan_image, b, bscan_tensor, pred_class, prob_pathological, axs[i])
        
        heatmap_image = display_input_and_overlay(bscan_image, b, bscan_tensor, pred_class, prob_pathological, axs[i])
        
    # fig.suptitle(PID, fontsize=20)
    # plt.subplots_adjust(hspace=0.1)
    plt.tight_layout()
    # fig.colorbar(heatmap_image, ax=axs[:], label="Grad-CAM")
    plt.show()


if __name__ == "__main__":
    main()