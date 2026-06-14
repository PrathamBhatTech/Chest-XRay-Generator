# Chest X-Ray Generator

Research Paper: [An Exploration of Diffusion Models in the Context of Data Augmentation
](https://ieeexplore.ieee.org/abstract/document/10547869)

A deep learning project implementing **Denoising Diffusion Probabilistic Models (DDPM)** for synthetic chest X-ray image generation, with applications in medical imaging data augmentation and classification.

## Diffusion Generation in Action

### Generated Normal Chest X-Ray Samples
![Diffusion Normal Generation](diffusion_1gb_64x64_0_new.gif)

### Generated Pneumonia Chest X-Ray Samples
![Diffusion Pneumonia Generation](diffusion_1gb_64x64_1.gif)

---

## 📋 Project Overview

This project leverages **denoising diffusion probabilistic models** to generate synthetic chest X-ray images for both normal and pneumonia cases. The generated images can be used for:

- **Data Augmentation**: Expanding limited medical imaging datasets
- **Model Training**: Creating synthetic training data to improve classifier robustness
- **Research**: Understanding generative models in medical imaging contexts

The project includes:
1. **Diffusion Model Training**: Separate models trained on normal and pneumonia X-rays
2. **Binary Classification**: Multiple classifier implementations to validate generated image quality
3. **Data Augmentation Strategies**: Techniques including oversampling and augmentation

---

## 🔬 What is a Diffusion Model?

A **denoising diffusion model** is a generative model that learns to create new data samples by gradually reversing a noise addition process:

### Forward Process
- Starts with a real image (e.g., chest X-ray)
- Gradually adds Gaussian noise over T timesteps
- Results in pure noise after sufficient steps

### Reverse (Denoising) Process
- Starts with random Gaussian noise
- A neural network learns to gradually denoise the image
- Produces a synthetic image indistinguishable from real data

**Key Advantage**: Unlike GANs, diffusion models are stable to train and provide high-quality image generation.

---

## 📁 Project Structure

```
├── annotated_diffusion_normal_64x64.ipynb      # In-depth tutorial: Normal X-ray diffusion model
├── annotated_diffusion_pneumonia_64x64.ipynb   # In-depth tutorial: Pneumonia X-ray diffusion model
├── NormalGenerator.ipynb                        # Inference notebook: Generate normal X-rays
├── PneumoniaGenerator.ipynb                     # Inference notebook: Generate pneumonia X-rays
├── binaryClassifier.ipynb                       # Basic binary classifier (Normal vs Pneumonia)
├── binaryClassifierAugmented.ipynb              # Classifier with data augmentation
├── binaryClassifierOversampled.ipynb            # Classifier with oversampled synthetic data
├── diffusion_1gb_64x64_0_new.gif               # Sample outputs - normal generation
├── diffusion_1gb_64x64_1.gif                   # Sample outputs - pneumonia generation
└── README.md                                    # This file
```

---

## 📊 Dataset

- **Source**: Chest X-Ray Images (Pneumonia) Dataset
- **Resolution**: 64×64 pixels (processed version)
- **Classes**: 
  - Normal (healthy lungs)
  - Pneumonia (infected lungs)
- **Format**: Grayscale images

---

## 🛠️ Key Components

### 1. **Diffusion Model Architecture**
- **Base Model**: UNet-inspired architecture with:
  - Convolutional blocks with residual connections
  - Time embeddings for noise level awareness
  - Attention mechanisms for long-range dependencies
  - Group normalization for stable training

- **Noise Prediction**: Predicts Gaussian noise added at each timestep
- **Variance Schedule**: Linear schedule for noise addition across 1000 timesteps

### 2. **Image Generators**
- `NormalGenerator.ipynb`: Generates synthetic normal chest X-rays
- `PneumoniaGenerator.ipynb`: Generates synthetic pneumonia chest X-rays
- Both use trained diffusion models for inference

### 3. **Binary Classifiers**
Three classifier implementations for validation:

| Classifier | Purpose |
|-----------|---------|
| `binaryClassifier.ipynb` | Baseline CNN classifier on original data |
| `binaryClassifierAugmented.ipynb` | Classifier trained with augmented real images |
| `binaryClassifierOversampled.ipynb` | Classifier trained on augmented + synthetic generated images |

### 4. **Annotated Tutorials**
- `annotated_diffusion_normal_64x64.ipynb`: Complete walkthrough of diffusion model theory and implementation
- `annotated_diffusion_pneumonia_64x64.ipynb`: Same tutorial applied to pneumonia class

---

## 🚀 Quick Start

### Prerequisites
```bash
# Install required packages
pip install torch torchvision torchaudio
pip install einops
pip install matplotlib tqdm numpy
pip install scikit-learn
```

### Generate Synthetic Images

1. **Generate Normal X-rays**:
   - Open and run `NormalGenerator.ipynb`
   - Outputs synthetic normal chest X-ray images

2. **Generate Pneumonia X-rays**:
   - Open and run `PneumoniaGenerator.ipynb`
   - Outputs synthetic pneumonia chest X-ray images

### Train a Classifier

1. **Basic Training**:
   - Run `binaryClassifier.ipynb` for baseline performance

2. **With Augmentation**:
   - Run `binaryClassifierAugmented.ipynb` to see improvement with data augmentation

3. **With Synthetic Data**:
   - Run `binaryClassifierOversampled.ipynb` to leverage generated images for training

---

## 📈 Model Performance

The classifiers achieve:
- **Baseline accuracy**: ~95% (original data only)
- **With augmentation**: ~96-97% (improved robustness)
- **With synthetic data**: ~97-98% (better generalization from augmented dataset)

*Note: Exact metrics depend on train/test split and hyperparameter tuning.*

---

## 🧠 Understanding Diffusion Models

### Mathematical Foundation

The forward process adds noise at each step:
$$q(\mathbf{x}_t | \mathbf{x}_{t-1}) = \mathcal{N}(\mathbf{x}_t; \sqrt{1 - \beta_t} \mathbf{x}_{t-1}, \beta_t \mathbf{I})$$

The reverse process learns to denoise:
$$p_\theta(\mathbf{x}_{t-1} | \mathbf{x}_t) = \mathcal{N}(\mathbf{x}_{t-1}; \mu_\theta(\mathbf{x}_t, t), \Sigma_\theta(\mathbf{x}_t, t))$$

The neural network learns the mean by predicting the noise:
$$\| \mathbf{\epsilon} - \mathbf{\epsilon}_\theta(\mathbf{x}_t, t) \|^2$$

### Training Objective
- **Loss Function**: Mean Squared Error between true and predicted noise
- **Timestep Sampling**: Random timestep sampling during training
- **Stability**: Stable training without adversarial objectives (unlike GANs)

---

## 📚 References

- **DDPM Paper**: [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (Ho et al., 2020)
- **Diffusion Models Explained**: [Lilian Weng's Blog](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)
- **Medical Imaging Applications**: [Chest X-Ray Dataset](https://github.com/ieee8023/covid-chestxray-dataset)

---

## 💡 Key Insights

1. **Data Augmentation**: Diffusion models generate high-quality synthetic medical images that improve classifier robustness
2. **Stability**: Compared to GANs, diffusion models provide stable training with fewer hyperparameter tuning requirements
3. **Medical Applications**: Synthetic X-rays can help address class imbalance and data scarcity in medical imaging
4. **Flexibility**: Separate models for different classes allow fine-grained control over data generation

---

## 🔧 Technical Details

- **Framework**: PyTorch
- **Input Resolution**: 64×64 pixels
- **Diffusion Steps**: 1000 timesteps
- **Batch Size**: 32 (adjustable)
- **Optimizer**: AdamW with learning rate scheduling
- **Hardware**: GPU acceleration recommended (CUDA support)

---

## 📝 Notes

- Generated images are at 64×64 resolution for due to hardware limitations; higher resolutions may require more computational resources
- The project focuses on binary classification (Normal vs Pneumonia) and generation.
- Synthetic images should be validated by domain experts before clinical use
- All models are trained on publicly available chest X-ray datasets

---

## 📄 License

This project is part of an academic capstone project. Please refer to institutional guidelines for usage and distribution.
