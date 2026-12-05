
install:
	unzip COCO/annotations_trainval2017.zip -d ./COCO/
	unzip COCO/val2017.zip -d ./COCO/
	unzip COCO/train2017.zip -d ./COCO/
	python3 -m venv .venv
	./.venv/bin/pip install torch
	./.venv/bin/pip install opencv-python
	./.venv/bin/pip install pycocotools
	./.venv/bin/pip install torchvision
	./.venv/bin/pip install matplotlib
	./.venv/bin/pip install segment_anything
	./.venv/bin/pip install torchao
	./.venv/bin/pip install torch-pruning
	./.venv/bin/pip install pandas
	./.venv/bin/pip install tqdm
