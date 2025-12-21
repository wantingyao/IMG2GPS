# Image2GPS

### Overview

Predicting GPS coordinates from images is useful in GPS-denied scenarios such as indoor navigation or urban environments. In this project, we explore two practical approaches for image-based GPS localization:

- **Regression-based method**: an EfficientNet-B0 backbone with a linear regression head that directly predicts latitude and longitude from an input image.
-  **Retrieval-based method**: a more interpretable approach that performs *k*-nearest-neighbor (k-NN) image retrieval using learned visual feature embeddings.

Both approaches achieve comparable performance. The retrieval-based method adopts a two-stage training strategy that incorporates contrastive loss for representation learning, explicitly aligning the learned feature space with geographic distance. This design improves interpretability by allowing predictions to be explained through retrieved reference images.

------

### Methods Introduction

- ##### Regression-based method overview

<img src="assets/EfficientNet.png" style="zoom:12%;" />

- ##### Retrieval-based method overview


<img src="assets/knn_feature_shapping.png" style="zoom:12%;" /><img src="assets/knn_retrieval.png" style="zoom:12%;" />

----

### Installation

1. Create and activate conda environment

   ```
   conda create -n image2gps python=3.10
   conda activate image2gps
   ```

2. Clone the repository

   ```
   git clone https://github.com/wantingyao/Image2GPS.git
   ```

3. Install dependency packages

   ```
   cd Image2GPS
   pip install -r requirements.txt
   ```

4. The project files are organized as follows:

```
.
├── Image2GPS/
│   ├── checkpoints/
│   ├── scripts/
```

### Dataset

We collected a dataset containing approximately 3,200 GPS-tagged images across a rectangular region of the University of Pennsylvania campus bounded by 33rd Street and Walnut Street, and by 34th Street and Spruce Street. The dataset is released at [this link](https://huggingface.co/datasets/rwxyzgao/IMG2GPS_ALL), and you are also welcome to collect your own dataset.

### Training

1. Train the regression-based method using [EfficientNet](https://arxiv.org/abs/1905.11946) as the backbone:

   ```
   python scripts/train.py -m efficientnet -r <model_name> -d <path_to_training_dataset>
   ```

2. Incorporate features extracted from a zero-shot [DINO](https://arxiv.org/abs/2104.14294) Vision Transformer into the pre-trained model weights:

   ```
   python scripts/encode_vit_feats.py -m knn_vit -r <model_name> -d <path_to_training_dataset>
   ```

3. Train the retrieval-based method with feature shaping as the feature extraction module:

   ```
   python scripts/train_knn.py -m knn_eff -r <model_name> -d <path_to_training_dataset>
   ```

**Note:** For submission purposes, we encode the visual feature embeddings directly into the model weights. Therefore, please make sure to update the dataset- and feature-embedding–related parameters in `model.py` and `model_knn_eff.py` or `model_knn_vit.py` accordingly:

```
M = 3219 # Number of training samples
D = 256  # Dimension of the feature embeddings
```

### Evaluation

We provide two ways to evaluate the trained model. You can either run:

```
python scripts/test.py -m <model_type> -r <model_name> -d <path_to_testing_dataset>
```

Or use the provided local evaluator from the course staff:

```
python eval_project_a.py \
    --model <path_to_model.py> \        # e.g., scripts/model_knn_eff.py
    --preprocess <path_to_preprocess.py> \
    --weights <path_to_checkpoint> \    # e.g., checkpoints/model.pth
    --csv <path_to_metadata.csv> \
    --batch-size 32
```

e.g.

```
python eval_project_a.py \
    --model scripts/model_knn_eff.py \
    --preprocess scripts/preprocess.py \
    --weights checkpoints/knn_eff.pth \
    --csv scripts/eval_ref/reference/metadata.csv \
    --batch-size 32
```

