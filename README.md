# Stop Sign Image Classifier
### Transfer Learning with ResNet-18

---

## Overview

This project builds a binary image classifier using transfer learning with a pretrained **ResNet-18** convolutional neural network. The model is trained to classify images as either **`stop`** or **`not_stop`**.

Rather than training a deep neural network from scratch, this project leverages a model pretrained on ImageNet and fine-tunes it for a specific task — reducing training time and improving performance even with a smaller dataset.

---

## Objectives

- Apply transfer learning using a pretrained CNN
- Build an end-to-end image classification pipeline
- Train and evaluate a model on a custom dataset
- Perform inference on new, unseen images

---

## Approach

### Model Architecture

| Component | Detail |
|---|---|
| Base model | ResNet-18 (pretrained on ImageNet) |
| Strategy | Freeze pretrained layers; replace final `fc` layer |
| Output classes | 2 (`stop`, `not_stop`) |

### Preprocessing

- Resize images to **224 × 224**
- Convert to tensors
- Normalize using ImageNet mean and standard deviation:
  - Mean: `[0.485, 0.456, 0.406]`
  - Std: `[0.229, 0.224, 0.225]`

### Training

| Setting | Value |
|---|---|
| Loss function | `CrossEntropyLoss` |
| Optimizer | SGD with momentum |
| LR Scheduler | `CyclicLR` (optional) |
| Evaluation metric | Validation accuracy |

### Inference

1. Load saved model weights
2. Preprocess the input image
3. Run a forward pass
4. Generate prediction using `argmax`

---

## Results

- Achieved validation accuracy of **~90–100%**
- Successfully classified unseen test images
- Demonstrated strong generalization within the dataset scope

---

## Example Prediction

```python
from torchvision import transforms
from PIL import Image
import torch

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

image = Image.open("test_image.jpg")
input_tensor = transform(image).unsqueeze(0)

model.eval()
with torch.no_grad():
    output = model(input_tensor)
    prediction = output.argmax(dim=1).item()

classes = ["not_stop", "stop"]
print(f"Prediction: {classes[prediction]}")
```

---

## Project Structure

```
├── data/
│   ├── train/
│   │   ├── stop/
│   │   └── not_stop/
│   └── val/
│       ├── stop/
│       └── not_stop/
├── model/
│   └── resnet18_finetuned.pth
├── train.py
├── inference.py
└── README.md
```

---

## Requirements

```
torch
torchvision
Pillow
```

Install with:

```bash
pip install torch torchvision Pillow
```

---

## References

- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) — He et al., 2015
- [PyTorch Transfer Learning Tutorial](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
