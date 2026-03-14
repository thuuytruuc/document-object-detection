# Document Object Detection with YOLOv8

This repository contains a Google Colab pipeline for training a custom **YOLOv8** model to perform Document Layout Analysis (Document Object Detection). The model is trained to identify and draw bounding boxes around structural elements within document images, such as PDFs, research papers, and scanned forms.

Based on the **DocLayNet** dataset structure, the model is configured to detect **11 distinct classes**:
`Caption`, `Footnote`, `Formula`, `List-item`, `Page-footer`, `Page-header`, `Picture`, `Section-header`, `Table`, `Text`, and `Title`.

## 🛠️ Technologies Used
* **Python 3**
* **Ultralytics YOLOv8** (Object Detection Framework)
* **PyTorch** (Deep Learning Backend)
* **Google Colab** (GPU Training - Tesla T4)
* **Google Drive Integration** (Dataset storage and weights checkpointing)

## 📊 Project Structure & Training Phases

The notebook is divided into multiple experimental training subsets to test different hyperparameters, image sizes, and data augmentations:

* **Subset 1 (Small-object focus):**
  * `train2` & `train3`: Uses `yolov8n-p2.yaml` optimized for smaller objects. Tests `imgsz=960` with AdamW optimizer vs. `imgsz=640` with SGD. Incorporates mild augmentations (mosaic, HSV shifts).
  * Includes code to safely resume training from the last saved checkpoint (`last.pt`).
* **Subset 2 (Heavy Augmentation):**
  * Tests robust augmentations including aggressive scaling (`scale=0.5`), translations (`translate=0.1`), and horizontal flipping (`fliplr=0.5`) to prevent overfitting.
* **Full Dataset Training (`dataset_15k`):**
  * Scales up the training to a larger dataset of 15,000 images using the best hyperparameters discovered in the subset trials.

## 🚀 How to Run

1. **Open in Google Colab:** Upload the `document_object_detection.ipynb` file to Google Colab.
2. **Enable GPU:** Go to `Runtime` > `Change runtime type` > Select `T4 GPU`.
3. **Mount Google Drive:** Run the initialization cells to mount your Google Drive. 
   *(Note: You will need to ensure your dataset and `doclaynet.yaml` configuration file are stored in your Google Drive under `/content/drive/MyDrive/Colab Notebooks/`)*.
4. **Install Dependencies:**
   ```bash
   pip install ultralytics
