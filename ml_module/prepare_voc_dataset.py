import os
import xml.etree.ElementTree as ET
from PIL import Image

# Mapping VOC classes to warehouse categories
mapping = {
    "bottle": "fragile",
    "train": "heavy",
    "bus": "heavy",
    "tvmonitor": "hazardous"
}

# Define the root path to VOC dataset
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
voc_root = os.path.join(project_root, "data", "VOCdevkit", "VOC2012_train_val")


# Paths for annotations and images
annotations_dir = os.path.join(voc_root, "Annotations")
images_dir = os.path.join(voc_root, "JPEGImages")

# Ensure output folders exist
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
output_dir = os.path.join(project_root, "data_classification")

os.makedirs(output_dir, exist_ok=True)
for label in set(mapping.values()):
    os.makedirs(os.path.join(output_dir, label), exist_ok=True)

# Check folders exist
if not os.path.exists(annotations_dir):
    raise FileNotFoundError(f"Annotations folder not found: {annotations_dir}")

if not os.path.exists(images_dir):
    raise FileNotFoundError(f"Images folder not found: {images_dir}")

# Loop through each annotation file
for xml_file in os.listdir(annotations_dir):
    tree = ET.parse(os.path.join(annotations_dir, xml_file))
    root = tree.getroot()

    image_name = root.find("filename").text
    image_path = os.path.join(images_dir, image_name)

    if not os.path.exists(image_path):
        continue

    image = Image.open(image_path)

    for obj in root.findall("object"):
        class_name = obj.find("name").text

        if class_name in mapping:
            label = mapping[class_name]

            bbox = obj.find("bndbox")
            xmin = int(bbox.find("xmin").text)
            ymin = int(bbox.find("ymin").text)
            xmax = int(bbox.find("xmax").text)
            ymax = int(bbox.find("ymax").text)

            cropped = image.crop((xmin, ymin, xmax, ymax))

            save_path = os.path.join(output_dir, label)
            file_name = f"{class_name}_{xmin}_{ymin}.jpg"
            cropped.save(os.path.join(save_path, file_name))

print("Dataset prepared successfully.")
