import os
import shutil
import random

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

source_dir = os.path.join(project_root, "data_classification")
output_dir = os.path.join(project_root, "dataset")


train_ratio = 0.8

classes = os.listdir(source_dir)

for cls in classes:
    cls_path = os.path.join(source_dir, cls)
    images = os.listdir(cls_path)
    random.shuffle(images)

    split_index = int(len(images) * train_ratio)

    train_images = images[:split_index]
    val_images = images[split_index:]

    for split, split_images in [("train", train_images), ("val", val_images)]:
        split_dir = os.path.join(output_dir, split, cls)
        os.makedirs(split_dir, exist_ok=True)

        for img in split_images:
            src = os.path.join(cls_path, img)
            dst = os.path.join(split_dir, img)
            shutil.copy(src, dst)

print("Dataset split completed.")
