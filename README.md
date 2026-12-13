# CIFAR-10 Image Classification with CNNs

A TensorFlow/Keras image-classification project comparing a fully connected baseline with convolutional neural networks (CNNs), then testing two data-augmentation strengths on CIFAR-10.

## Project overview

The project explores how convolutional layers preserve and learn local image patterns, and whether on-the-fly augmentation improves generalization on small colour images.

**Main experiments**

- Fully connected baseline (10 epochs)
- CNN without data augmentation (20 epochs)
- CNN with stronger augmentation (20 epochs)
- CNN with lighter augmentation (20 epochs)
- Model selection using validation accuracy, followed by test evaluation and class-wise error analysis

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) contains 60,000 colour images across 10 classes. Each image has shape `32 × 32 × 3`.

- Training set: 50,000 images
- Test set: 10,000 images
- Classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
- Pixel values are normalized from `[0, 255]` to `[0, 1]`.

### Sample images

![CIFAR-10 sample images](assets/cifar10_sample_images.png)

## Models and training setup

### Fully connected baseline

The input image is flattened from `32 × 32 × 3` into 3,072 features, followed by Dense layers of 512 and 256 units, and a 10-unit softmax output layer.

### CNN architecture

The CNN variants share the following architecture:

1. `Conv2D(32, 3×3, padding="same", activation="relu")`
2. `MaxPooling2D(2×2)`
3. `Conv2D(64, 3×3, padding="same", activation="relu")`
4. `MaxPooling2D(2×2)`
5. `Flatten`
6. `Dense(128, activation="relu")`
7. `Dropout(0.3)`
8. `Dense(10, activation="softmax")`

The CNN contains 545,098 trainable parameters. The fully connected baseline contains 1,707,274 trainable parameters.

### Training configuration

- Optimizer: Adam
- Loss: sparse categorical cross-entropy
- Batch size: 64
- Validation split: 10% of the training data
- Random seed: 42
- CNN training duration: 20 epochs per variant
- Baseline training duration: 10 epochs

The notebook was executed with TensorFlow 2.21.0 and a GPU was detected in the Colab runtime.

## Data augmentation experiments

Both augmentation pipelines apply random horizontal flips. They differ in rotation strength:

| Experiment | Rotation factor | Approximate rotation range |
|---|---:|---:|
| Stronger augmentation | `0.1` | ±36° |
| Lighter augmentation | `0.05` | ±18° |

Augmentation is applied on the fly during training. The augmentation layers are inactive during validation and inference.

### Stronger augmentation examples

![Examples of stronger augmentation](assets/strong_augmentation_examples.png)

### Lighter augmentation examples

![Examples of lighter augmentation](assets/light_augmentation_examples.png)

## Results

The following values are taken from the saved outputs of the uploaded, completed notebook run (seed 42). Models are compared after all training runs have finished. The selected model is chosen using validation accuracy, not test accuracy.

| Model | Epochs | Final validation accuracy | Best validation accuracy | Test accuracy | Test loss |
|---|---:|---:|---:|---:|---:|
| Fully connected baseline | 10 | 46.22% | 46.22% | 46.04% | 1.4992 |
| CNN without augmentation | 20 | 71.40% | 71.48% | 69.87% | 1.1095 |
| CNN + stronger augmentation | 20 | 71.62% | 71.62% | 70.37% | 0.8603 |
| **CNN + lighter augmentation** | **20** | **73.88%** | **73.94%** | **72.97%** | **0.7948** |

The lighter-augmentation CNN was selected because it had the highest final validation accuracy (73.88%). On the held-out test set, it achieved **72.97% accuracy** and a test loss of **0.7948** in this run.

### Validation accuracy across experiments

![Validation accuracy comparison](assets/validation_accuracy_comparison.png)

### Selected model learning curves

**Accuracy**

![Selected model accuracy curves](assets/selected_model_accuracy.png)

**Loss**

![Selected model loss curves](assets/selected_model_loss.png)

## Class-wise evaluation

For the selected lighter-augmentation CNN, the classification report on the 10,000-image test set was:

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Airplane | 0.747 | 0.738 | 0.742 |
| Automobile | 0.870 | 0.789 | 0.827 |
| Bird | 0.758 | 0.528 | 0.622 |
| Cat | 0.617 | 0.496 | 0.550 |
| Deer | 0.636 | 0.738 | 0.683 |
| Dog | 0.632 | 0.657 | 0.644 |
| Frog | 0.834 | 0.783 | 0.808 |
| Horse | 0.761 | 0.791 | 0.775 |
| Ship | 0.755 | 0.902 | 0.822 |
| Truck | 0.711 | 0.875 | 0.784 |

- Overall test accuracy: **0.730** (72.97% before rounding)
- Macro F1-score: **0.726**
- Weighted F1-score: **0.726**
- Misclassified test images: **2,703** out of 10,000

### Confusion matrix

![Confusion matrix for selected model](assets/selected_model_confusion_matrix.png)

### Misclassified examples

The notebook also visualizes 25 incorrectly classified test images, showing the true class, predicted class, and the model's top-class score.

![Misclassified examples](assets/misclassified_examples.png)

## How to run

1. Open `CIFAR10_CNN_Classification_Final.ipynb` in [Google Colab](https://colab.research.google.com/).
2. In **Runtime → Change runtime type**, select a GPU accelerator when available.
3. Run the notebook from top to bottom.
4. The CIFAR-10 dataset is downloaded automatically by `tf.keras.datasets.cifar10.load_data()`.
5. The selected model is saved as `cifar10_selected_model.keras` in the Colab runtime. Download it from the Colab Files panel before disconnecting if you want to keep the model file.

## Repository contents

```text
.
├── CIFAR10_CNN_Classification_Final.ipynb
├── README.md
└── assets/
    ├── cifar10_sample_images.png
    ├── strong_augmentation_examples.png
    ├── light_augmentation_examples.png
    ├── validation_accuracy_comparison.png
    ├── selected_model_accuracy.png
    ├── selected_model_loss.png
    ├── selected_model_confusion_matrix.png
    └── misclassified_examples.png
```

## Limitations and next steps

- CIFAR-10 images are small (32 × 32), which limits fine-grained visual information.
- Results are from one run with a fixed seed. A stronger experimental study would repeat each configuration with multiple seeds and report mean and standard deviation.
- The test set is used only after the training runs are complete and is not used by the notebook's model-selection rule. Validation accuracy is used to select the model.
- Softmax outputs are model scores; they should not automatically be interpreted as calibrated probabilities of correctness.
- Potential next steps include early stopping/checkpointing, batch normalization, deeper CNN architectures, and a multi-seed comparison.

## Technologies

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Pandas
- scikit-learn
- Google Colab
