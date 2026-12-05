import os
import torch
import cv2
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from pycocotools.coco import COCO
from pycocotools import mask
from pycocotools.cocoeval import COCOeval
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
from torchao.quantization import quantize_, Int8WeightOnlyConfig

def show_anns(anns):
    #if empty return
    if len(anns) == 0:
        return

    #sort annotations
    sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
    ax = plt.gca()
    ax.set_autoscale_on(False)

    #get image dimensions
    height, width = sorted_anns[0]['segmentation'].shape

    img = np.ones((height, width, 4))
    img[:, :, 3] = 0

    #color annotations
    for ann in sorted_anns:
        m = ann['segmentation']
        color_mask = np.concatenate([np.random.random(3), [0.35]])
        img[m] = color_mask

    ax.imshow(img)


#set directory path
directory = os.path.dirname(__file__)
parent_directory = os.path.dirname(directory)

#load torch
t = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

#set model directory
sam_checkpoint = os.path.join(directory, "Compressed_Models/bce_dice_coco_500_100_best.pth")

#load updated checkpoint weights
checkpoint = torch.load(
    sam_checkpoint,
    map_location="cpu",
    weights_only=True
)

#reconstruct SAM wih original checkpoint
sam = sam_model_registry["vit_b"](
    checkpoint=os.path.join(parent_directory, "models/sam_vit_b_01ec64.pth")
)

#apply quantization after retraining
quantize_(
    sam.image_encoder,
    Int8WeightOnlyConfig()
)

#load updated weights
sam.load_state_dict(
    checkpoint["state_dict"],
    strict=True
)

#move model to device
sam.to(t)
sam.eval()

#load COCO dataset
#load images
coco = COCO(os.path.join(directory, f'COCO/annotations_trainval2017/annotations/instances_val2017.json'))
img_ids = coco.getImgIds()[:50]
img_cat = coco.getCatIds()
results = []
bin_masks = []

#convert ground-truth categories to one category
for ann in coco.dataset['annotations']:
    ann['category_id'] = 1

coco.dataset['categories'] = [{
    'id': 1,
    'name': 'object',
    'supercategory': 'object'
}]

coco.createIndex()

#display first image
#read img
img_info = coco.loadImgs(img_ids[:1])[0]
first_image = cv2.imread(os.path.join(directory, f"COCO/val2017/{img_info['file_name']}"))
first_image = cv2.cvtColor(first_image, cv2.COLOR_BGR2RGB)

#generate masks
mask_gen = SamAutomaticMaskGenerator(
    model=sam,
    points_per_side=32,
    pred_iou_thresh=0.70,
    stability_score_thresh=0.85,
    min_mask_region_area=50
)
bin_masks = mask_gen.generate(first_image)
plt.figure(figsize=(20,20))
plt.imshow(first_image)
plt.axis('off')
plt.show()

#show annotations
plt.imshow(first_image)
show_anns(bin_masks)
plt.axis('off')
plt.show()

#change to rle format
mask_gen = SamAutomaticMaskGenerator(sam, output_mode="coco_rle")

for img_id in img_ids:
    #read img
    img_info = coco.loadImgs(img_id)[0]
    image = cv2.imread(os.path.join(directory, f"COCO/val2017/{img_info['file_name']}"))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    #generate masks
    masks = mask_gen.generate(image)

    for m in masks:
        #store masks in results
        results.append({
            "image_id": int(img_id),
            "category_id": 1,
            "segmentation": m["segmentation"],
            "score": float(m["predicted_iou"])
        })

#define evaluator
coco_dt = coco.loadRes(results)
coco_eval = COCOeval(
    coco,
    coco_dt,
    iouType="segm"
)

coco_eval.params.imgIds = img_ids

#Make classes agnostic
coco_eval.params.catIds = [1]

#evaluate
coco_eval.evaluate()
coco_eval.accumulate()
coco_eval.summarize()
