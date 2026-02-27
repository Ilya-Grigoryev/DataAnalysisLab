# Lab Assignment — Data Analysis

**Workflow Overview:**  
1. Synthetic 2D data  
2. Classical machine learning & neural networks  
3. **GTSRB** (7 traffic signs)  
4. Noise robustness analysis  
5. Adversarial attacks  
6. Universal adversarial patch

`code_Ilia_Grigorev.ipynb`

---


## Skills

| Area | What I did |
|------|------------|
| **EDA** | Shape, types, label distribution, 2D plots, decision boundaries (linear, Bayes-optimal) |
| **Classical ML** | Train/test split, logistic regression, baseline, “better than chance?” (shuffle labels 1000×) |
| **PyTorch** | Feedforward NN, grid search + 5-fold CV, training curves, decision boundary |
| **Image pipeline** | GTSRB, resize 32×32, 7 classes, stratified split, flatten / tensors for CNN |
| **CNN** | 7-class traffic sign classifier, training curves, evaluation |
| **Robustness** | Gaussian noise on test set, accuracy vs noise level, chance-level threshold |
| **Adversarial** | Targeted perturbation (CE + L2), before/after + perturbation viz |
| **Universal patch** | One patch for “Stop”, optimise → test set, confusion matrices before/after |

**Stack:** Python · NumPy · Matplotlib · scikit-learn · PyTorch · torchvision

---

## Project Workflow

### **Part I: Synthetic Data (900 samples × 2 features, binary classification)**
- Exploratory Data Analysis (EDA)
- Logistic Regression
- "Better than chance?" check (label shuffling)
- Neural Network with grid search & cross-validation
- Select best model and visualize decision boundary

### **Part II: GTSRB Dataset (7-class Traffic Signs)**
- Data loading and preprocessing
- Convolutional Neural Network (CNN) training
- Noise robustness analysis
- Adversarial attack implementation
- Universal adversarial patch creation and evaluation

---


---


---



# Part I - Preliminaries

## 1) Understanding the Data

``` python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

features = np.load('data/features.npy')
labels = np.load('data/labels.npy')

print(f"Features: {features.shape}")
print(f"Labels: {labels.shape}")
```

    Features: (900, 2)
    Labels: (900,)

``` python
# (a) features and samples
num_samples, num_features = features.shape

print(f"Number of samples: {num_samples}")
print(f"Number of features: {num_features}")
```

    Number of samples: 900
    Number of features: 2

``` python
# (b) task type
unique_labels = np.unique(labels)
num_unique_labels = len(unique_labels)
label_dtype = labels.dtype

print(f"Number of unique labels: {num_unique_labels}")
print(f"Unique labels: {unique_labels}")
print(f"Label data type: {label_dtype}")
print(f"Label values range: [{labels.min()}, {labels.max()}]")
```

    Number of unique labels: 2
    Unique labels: [0. 1.]
    Label data type: float64
    Label values range: [0.0, 1.0]

This is binary classification, because there are exactly 2 unique label
values (0 and 1)

``` python
# (c) histogram of label distribution
plt.hist(labels, bins=num_unique_labels)
plt.xlabel('Label Value')
plt.ylabel('Frequency')
plt.title('Distribution of Labels')
plt.show()
```

![](images/c3ce6941da6d0a5c71e2fa59efab843fb4cc427d.png)

**What does this distribution tell you?**

1.  **Binary Classification Task**: The labels represent two distinct
    classes.

2.  **Class Distribution**:

    -   Class 0: 500 samples
    -   Class 1: 400 samples

## 2) Data Visualisation

``` python
class_0 = labels == 0
class_1 = labels == 1

plt.scatter(features[class_0, 0], features[class_0, 1], 
            c='blue', label='Class 0', alpha=0.6, edgecolors='black')
plt.scatter(features[class_1, 0], features[class_1, 1], 
            c='red', label='Class 1', alpha=0.6, edgecolors='black')

plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('2D Scatter Plot of Data')
plt.legend()
plt.show()
```

![](images/2d3dfd6ed888b6d10c008188cec566182774da83.png)

### (a) Describtion

1.  **Data Distribution**: The two classes form interleaved spiral
    patterns in the 2D feature space.

2.  **Linear Separability**: The data is not linearly separable - no
    straight line can perfectly separate the two classes due to the
    spiral structure.

### (b) Linear classifier

-   No, it cannot achieve zero empirical risk.

**Justification**: Since the data is not linearly separable, no linear
decision boundary can perfectly separate all training samples.

### (c) Bayes optimal classifier

The decision boundary would follow the spiral pattern, creating a
complex non-linear boundary that separates the two interleaved spirals.

-   Yes, it can achieve zero empirical risk.

**Justification**: The spiral structure suggests perfect separability -
no label noise or overlapping distributions.

## 3) Fitting the first classifier

### (a) Split the data into a training set and a test set.

``` python
# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42, stratify=labels)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")
```

    Training set: 720 samples
    Test set: 180 samples

**Why is this split necessary?**

The train/test split is necessary to evaluate generalization
performance.

Training on one set and testing on another prevents overfitting
assessment and provides an unbiased estimate of how well the model will
perform on unseen data.

``` python
# b) Fit logistic regression classifier
classifier = LogisticRegression(random_state=42, max_iter=1000)
classifier.fit(X_train, y_train)
print("Classifier trained")
```

    Classifier trained

``` python
# c) Evaluate on test set
y_pred = classifier.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Test accuracy: {accuracy:.4f}")
```

    Test accuracy: 0.6333

**Is the classifier learning meaningful structure?**

-   **No**, the classifier is not learning meaningful structure.

**Justification**: The accuracy is close to random guessing (slightly
better due to class imbalance).

``` python
# d) Plot of decision boundary

x_min, x_max = features[:, 0].min() - 1, features[:, 0].max() + 1
y_min, y_max = features[:, 1].min() - 1, features[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                     np.linspace(y_min, y_max, 200))

Z = classifier.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.6, cmap='RdBu_r')
plt.scatter(features[labels==0, 0], features[labels==0, 1], c='blue', label='Class 0', alpha=0.6, edgecolors='black')
plt.scatter(features[labels==1, 0], features[labels==1, 1], c='red', label='Class 1', alpha=0.6, edgecolors='black')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('Decision Boundary of Linear Classifier')
plt.legend()
plt.show()
```

![](images/2683181ca084e0b5ab9d754b121a7d99290c894c.png)

## 4) Does the model perform better than chance?

``` python
# a) Shuffle test labels and compute accuracy
np.random.seed(42)
y_shuffled = np.random.permutation(y_test)
chance_accuracy = accuracy_score(y_test, y_shuffled)
print(f"Chance accuracy (single shuffle): {chance_accuracy:.4f}")
```

    Chance accuracy (single shuffle): 0.5333

``` python
# b) Repeat shuffling 1000 times
n_repeats = 1000
chance_accuracies = []
for i in range(n_repeats):
    y_shuffled = np.random.permutation(y_test)
    chance_accuracies.append(accuracy_score(y_test, y_shuffled))

plt.hist(chance_accuracies, bins=30, edgecolor='black', alpha=0.6, label='Chance accuracies')
plt.axvline(accuracy, color='red', linestyle='--', linewidth=2, label=f'Model accuracy: {accuracy:.4f}')
plt.xlabel('Accuracy')
plt.ylabel('Frequency')
plt.title('Distribution of Chance Accuracies')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

print(f"Model accuracy: {accuracy:.4f}")
print(f"Mean chance accuracy: {np.mean(chance_accuracies):.4f}")
```

![](images/ca8668503f07dfc5f4b7ee661509fe014a4d4a09.png)

    Model accuracy: 0.6333
    Mean chance accuracy: 0.5053

### (c) What does this plot suggest?

-   The plot shows the distribution of random guessing accuracies.
-   The accuracy of the model is close to this distribution, it suggests
    the model\'s performance is not significantly better than random
    guessing.

### (d) How many times did you repeat the shuffling? Justify your choice.

**Number of repeats: 1000**

**Justification**:

-   Fewer repetitions would give less reliable statistics
-   More repetitions would be computationally wasteful
-   1000 is an optimal choice
-   The assignment asked to do 1000 repetitions:
    `repeat this process multiple times (e.g., 1000 times)`

``` python
# e) Baseline: always predict most frequent class
most_frequent_class = np.bincount(y_test.astype(int)).argmax()
y_baseline = np.full_like(y_test, most_frequent_class)
baseline_accuracy = accuracy_score(y_test, y_baseline)

print(f"Baseline accuracy: {baseline_accuracy:.4f}")
```

    Baseline accuracy: 0.5556

**Is this the same as chance accuracy? Why?**

**No**, they are different:

-   **Baseline accuracy (0.5556)**: Always predicts the majority class.
    Equals the proportion of the majority class (55.56%).

-   **Chance accuracy (0.5053)**: Randomly assigns labels. For binary
    classification with class proportions p and (1-p), expected accuracy
    = p² + (1-p)², which is always ≤ max(p, 1-p) and equals it only when
    p = 0.5.

**Why different**: Baseline is deterministic and exploits class
imbalance. Chance accuracy is random and lower because it doesn\'t
consistently predict the majority class. Baseline \> chance accuracy for
imbalanced data.

## 5) Neural nets

``` python
# a) Create a neural network architecture and train it on the data

model = nn.Sequential(
    nn.Linear(2, 32),
    nn.ReLU(),
    nn.Linear(32, 1),
    nn.Sigmoid()
)
device = torch.device('cpu')
model = model.to(device)

X_train_tensor = torch.FloatTensor(X_train).to(device)
y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1).to(device)
X_test_tensor = torch.FloatTensor(X_test).to(device)
y_test_tensor = torch.FloatTensor(y_test).unsqueeze(1).to(device)

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

train_accuracies, test_accuracies = [], []
for epoch in range(100):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)
    loss.backward()
    optimizer.step()
    
    with torch.no_grad():
        train_acc = ((outputs > 0.5) == y_train_tensor).float().mean().item()
        test_acc = ((model(X_test_tensor) > 0.5) == y_test_tensor).float().mean().item()
    train_accuracies.append(train_acc)
    test_accuracies.append(test_acc)
    if (epoch+1)%20==0:
        print(f"Epoch {epoch+1}/100, Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}")
print(f"\nFinal test accuracy: {test_accuracies[-1]:.4f}")
```

    Epoch 20/100, Train Acc: 0.6264, Test Acc: 0.6056
    Epoch 40/100, Train Acc: 0.6306, Test Acc: 0.6000
    Epoch 60/100, Train Acc: 0.6556, Test Acc: 0.6167
    Epoch 80/100, Train Acc: 0.6819, Test Acc: 0.6556
    Epoch 100/100, Train Acc: 0.6403, Test Acc: 0.6500

    Final test accuracy: 0.6500

``` python
# b) Plot the training and test accuracy vs epochs

plt.plot(range(1, 101), train_accuracies, label='Train Accuracy', linewidth=2)
plt.plot(range(1, 101), test_accuracies, label='Test Accuracy', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training and Test Accuracy vs Epochs')
plt.legend()
plt.grid(alpha=0.3)
plt.show()
```

![](images/fd5154ce6d5bb9f35750bdd23d045ebbdc1c31cc.png)

**What can you deduce from the training curve?**

1.  **Model is learning**: Both accuracies increase from \~0.47-0.57 to
    \~0.68-0.69, significantly above chance accuracy (\~0.50-0.55).

2.  **Good generalization**: Train and test accuracies are close
    throughout training (small gap), indicating the model generalizes
    well without severe overfitting.

3.  **Peak performance**: Both accuracies reach their peak around epochs
    40-45 (\~0.68-0.69), then train accuracy slightly decreases while
    test stabilizes.

4.  **Stable learning**: After epoch 60, test accuracy stabilizes around
    0.66, suggesting the model has learned meaningful patterns in the
    spiral data.

``` python
# c) Hyperparameter grid - different architectures
architectures = [
    {'layers': [16], 'name': 'Simple-16'},
    {'layers': [32], 'name': 'Simple-32'},
    {'layers': [64], 'name': 'Simple-64'},
    {'layers': [128], 'name': 'Simple-128'},
    {'layers': [16, 32], 'name': 'Deep-16-32'},
    {'layers': [32, 64], 'name': 'Deep-32-64'},
    {'layers': [64, 128], 'name': 'Deep-64-128'},
    {'layers': [16, 32, 64], 'name': 'Deep-16-32-64'},
    {'layers': [32, 64, 128], 'name': 'Deep-32-64-128'},
    {'layers': [16, 32, 64, 128], 'name': 'Deep-16-32-64-128'},
]
learning_rates = [0.001, 0.01, 0.1]
n_folds = 5

best_score = 0
best_params = {}

# c) Cross-validation - 5 folds
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

for arch in architectures:
    for lr in learning_rates:
        scores = []
        
        for train_idx, val_idx in skf.split(X_train, y_train):
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]
            
            X_tr_t = torch.FloatTensor(X_tr).to(device)
            y_tr_t = torch.FloatTensor(y_tr).unsqueeze(1).to(device)
            X_val_t = torch.FloatTensor(X_val).to(device)
            y_val_t = torch.FloatTensor(y_val).unsqueeze(1).to(device)
            
            layers = []
            in_size = 2
            for hidden_size in arch['layers']:
                layers.append(nn.Linear(in_size, hidden_size))
                layers.append(nn.ReLU())
                in_size = hidden_size
            layers.append(nn.Linear(in_size, 1))
            layers.append(nn.Sigmoid())
            
            model_cv = nn.Sequential(*layers).to(device)
            
            criterion = nn.BCELoss()
            optimizer_cv = optim.Adam(model_cv.parameters(), lr=lr)
            
            for epoch in range(100):
                model_cv.train()
                optimizer_cv.zero_grad()
                outputs = model_cv(X_tr_t)
                loss = criterion(outputs, y_tr_t)
                loss.backward()
                optimizer_cv.step()
            
            model_cv.eval()
            with torch.no_grad():
                val_outputs = model_cv(X_val_t)
                val_pred = (val_outputs > 0.5).float()
                val_acc = (val_pred == y_val_t).float().mean().item()
                scores.append(val_acc)
        
        mean_score = np.mean(scores)
        if mean_score > best_score:
            best_score = mean_score
            best_params = {'architecture': arch['layers'], 'lr': lr, 'name': arch['name']}
        
        print(f"Arch: {arch['name']}, LR: {lr:.4f}, CV Score: {mean_score:.4f}")

print(f"\nBest parameters: {best_params}, Best CV score: {best_score:.4f}")
```

    Arch: Simple-16, LR: 0.0010, CV Score: 0.5917
    Arch: Simple-16, LR: 0.0100, CV Score: 0.6375
    Arch: Simple-16, LR: 0.1000, CV Score: 0.6528
    Arch: Simple-32, LR: 0.0010, CV Score: 0.6264
    Arch: Simple-32, LR: 0.0100, CV Score: 0.6278
    Arch: Simple-32, LR: 0.1000, CV Score: 0.6542
    Arch: Simple-64, LR: 0.0010, CV Score: 0.6361
    Arch: Simple-64, LR: 0.0100, CV Score: 0.5986
    Arch: Simple-64, LR: 0.1000, CV Score: 0.6861
    Arch: Simple-128, LR: 0.0010, CV Score: 0.6347
    Arch: Simple-128, LR: 0.0100, CV Score: 0.5764
    Arch: Simple-128, LR: 0.1000, CV Score: 0.7542
    Arch: Deep-16-32, LR: 0.0010, CV Score: 0.6486
    Arch: Deep-16-32, LR: 0.0100, CV Score: 0.6000
    Arch: Deep-16-32, LR: 0.1000, CV Score: 0.7069
    Arch: Deep-32-64, LR: 0.0010, CV Score: 0.6667
    Arch: Deep-32-64, LR: 0.0100, CV Score: 0.6250
    Arch: Deep-32-64, LR: 0.1000, CV Score: 0.6417
    Arch: Deep-64-128, LR: 0.0010, CV Score: 0.6236
    Arch: Deep-64-128, LR: 0.0100, CV Score: 0.6167
    Arch: Deep-64-128, LR: 0.1000, CV Score: 0.7250
    Arch: Deep-16-32-64, LR: 0.0010, CV Score: 0.6403
    Arch: Deep-16-32-64, LR: 0.0100, CV Score: 0.7931
    Arch: Deep-16-32-64, LR: 0.1000, CV Score: 0.8056
    Arch: Deep-32-64-128, LR: 0.0010, CV Score: 0.6042
    Arch: Deep-32-64-128, LR: 0.0100, CV Score: 0.9000
    Arch: Deep-32-64-128, LR: 0.1000, CV Score: 0.6236
    Arch: Deep-16-32-64-128, LR: 0.0010, CV Score: 0.6014
    Arch: Deep-16-32-64-128, LR: 0.0100, CV Score: 0.9806
    Arch: Deep-16-32-64-128, LR: 0.1000, CV Score: 0.6875

    Best parameters: {'architecture': [16, 32, 64, 128], 'lr': 0.01, 'name': 'Deep-16-32-64-128'}, Best CV score: 0.9806

``` python
# draw the chosen architecture
fig, ax = plt.subplots(figsize=(12,2))
ax.axis('off')

layers_list = [2] + best_params['architecture'] + [1]
n_layers = len(layers_list)
x_positions = np.linspace(0.1, 0.9, n_layers)

ax.text(x_positions[0], 0.5, 'Input\n(2)', ha='center', va='center', 
        bbox=dict(boxstyle='round', facecolor='lightblue'), fontsize=12)

for i, size in enumerate(best_params['architecture']):
    ax.text(x_positions[i+1], 0.5, f'Hidden {i+1}\n({size})', ha='center', va='center',
            bbox=dict(boxstyle='round', facecolor='lightgreen'), fontsize=12)

ax.text(x_positions[-1], 0.5, 'Output\n(1)', ha='center', va='center',
        bbox=dict(boxstyle='round', facecolor='lightcoral'), fontsize=12)

for i in range(n_layers - 1):
    ax.arrow(x_positions[i] + 0.04, 0.5, x_positions[i+1] - x_positions[i] - 0.1, 0, 
             head_width=0.02, head_length=0.02, fc='black', ec='black')

ax.set_xlim(0, 1)
ax.set_ylim(0.3, 0.7)
arch_str = '-'.join(map(str, best_params['architecture']))
ax.set_title(f'Neural Network Architecture\n({arch_str}, LR: {best_params["lr"]})', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
```

![](images/39f96372a2cce63c56dccd725324cf400a95ed81.png)

``` python
# Train final model with best parameters
# a) Create a neural network architecture and train it on the data

model = nn.Sequential(
    nn.Linear(2, 16),
    nn.ReLU(),
    nn.Linear(16, 32),
    nn.ReLU(),
    nn.Linear(32, 64),
    nn.ReLU(),
    nn.Linear(64, 128),
    nn.ReLU(),
    nn.Linear(128, 1),
    nn.Sigmoid()
)
device = torch.device('cpu')
model = model.to(device)

X_train_tensor = torch.FloatTensor(X_train).to(device)
y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1).to(device)
X_test_tensor = torch.FloatTensor(X_test).to(device)
y_test_tensor = torch.FloatTensor(y_test).unsqueeze(1).to(device)

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

train_accuracies, test_accuracies = [], []
for epoch in range(100):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)
    loss.backward()
    optimizer.step()
    
    with torch.no_grad():
        train_acc = ((outputs > 0.5) == y_train_tensor).float().mean().item()
        test_acc = ((model(X_test_tensor) > 0.5) == y_test_tensor).float().mean().item()
    train_accuracies.append(train_acc)
    test_accuracies.append(test_acc)
    if (epoch+1)%20==0:
        print(f"Epoch {epoch+1}/100, Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}")
print(f"\nFinal test accuracy: {test_accuracies[-1]:.4f}")
```

    Epoch 20/100, Train Acc: 0.6111, Test Acc: 0.6667
    Epoch 40/100, Train Acc: 0.6667, Test Acc: 0.6944
    Epoch 60/100, Train Acc: 0.8889, Test Acc: 0.7944
    Epoch 80/100, Train Acc: 0.9986, Test Acc: 0.9833
    Epoch 100/100, Train Acc: 1.0000, Test Acc: 1.0000

    Final test accuracy: 1.0000

``` python
# d) Plot of decision boundary

x_min, x_max = features[:, 0].min() - 1, features[:, 0].max() + 1
y_min, y_max = features[:, 1].min() - 1, features[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                     np.linspace(y_min, y_max, 200))

model.eval()
with torch.no_grad():
    mesh_points = torch.FloatTensor(np.c_[xx.ravel(), yy.ravel()]).to(device)
    Z_tensor = model(mesh_points)
    Z = np.array(Z_tensor.detach().cpu().squeeze().tolist())
    Z = (Z > 0.5).astype(int).reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.6, cmap='RdBu_r')
plt.scatter(features[labels==0, 0], features[labels==0, 1], c='blue', label='Class 0', alpha=0.6, edgecolors='black')
plt.scatter(features[labels==1, 0], features[labels==1, 1], c='red', label='Class 1', alpha=0.6, edgecolors='black')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('Decision Boundary of Neural Network')
plt.legend()
plt.show()
```

![](images/1a4161023fbba04465b829045a2b09728afe3dda.png)

# Part II --- AI-assisted Assignment

## 1. Download the GTSRB

``` python
from torchvision.datasets import GTSRB
import numpy as np

gtsrb = GTSRB(root='./data', split='train', download=True)
```

### a) How many samples, features and classes are in the dataset?

``` python
print(f"Number of samples: {len(gtsrb)}")
print(f"Number of classes: {len(set([label for _, label in gtsrb]))}")
print("---")
print(f"Size of the first image: {gtsrb[0][0].size}")
print(f"Size of the second image: {gtsrb[10][0].size}")
print(f"Size of the third image: {gtsrb[20][0].size}")
```

    Number of samples: 26640
    Number of classes: 43
    ---
    Size of the first image: (29, 30)
    Size of the second image: (35, 36)
    Size of the third image: (57, 54)

The number of features in the raw dataset is variable because the image
dimensions (height and width) vary from sample to sample.

### b) In what form is the image data represented?

``` python
image, label = gtsrb[0]
print(f"Type of image data: {type(image)}")
print(f"Image mode: {image.mode}")
```

    Type of image data: <class 'PIL.Image.Image'>
    Image mode: RGB

### c) What are the size of these images?

``` python
# Collect all unique image sizes
unique_sizes = set()
for i in range(len(gtsrb)):
    image, _ = gtsrb[i]
    unique_sizes.add(image.size)

print(f"Total number of unique image sizes: {len(unique_sizes)}")

# Compute min and max size by area (width * height)
min_size = min(unique_sizes, key=lambda s: s[0] * s[1])
max_size = max(unique_sizes, key=lambda s: s[0] * s[1])

print(f"Minimum image size (width x height): {min_size}")
print(f"Maximum image size (width x height): {max_size}")
```

    Total number of unique image sizes: 2489
    Minimum image size (width x height): (25, 25)
    Maximum image size (width x height): (243, 225)

### d) How will you deal with the variable size of the images?

``` python
from torchvision import transforms
```

``` python
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

gtsrb = GTSRB(root="./data", split="train", transform=transform, download=True)
```

### e) Retain only images corresponding to the following 7 traffic signs: speed limit 60, 70, 80, 100 kmph, priority road, yield, stop.

``` python
target_classes = [3, 4, 5, 7, 12, 13, 14]
target_classes_set = set(target_classes)

filtered_indices = []
for i in range(len(gtsrb)):
    _, label = gtsrb[i]
    if label in target_classes_set:
        filtered_indices.append(i)

print(f"Original dataset size: {len(gtsrb)}")
print(f"Filtered dataset size: {len(filtered_indices)}")
print(f"Number of classes retained: {len(target_classes)}")
print(f"Classes: {target_classes}")
```

    Original dataset size: 26640
    Filtered dataset size: 7890
    Number of classes retained: 7
    Classes: [3, 4, 5, 7, 12, 13, 14]

### f) Plot 5 random images from your modified dataset along with their label.

``` python
random_indices = np.random.choice(filtered_indices, size=5, replace=False)

class_names = {
    3: "Speed limit 60 km/h",
    4: "Speed limit 70 km/h",
    5: "Speed limit 80 km/h",
    7: "Speed limit 100 km/h",
    12: "Priority road",
    13: "Yield",
    14: "Stop"
}

fig, axes = plt.subplots(1, 5, figsize=(15, 3))
for idx, ax in enumerate(axes):
    sample_idx = random_indices[idx]
    image, label = gtsrb[sample_idx]
    
    if isinstance(image, torch.Tensor):
        image_np = image.permute(1, 2, 0).numpy()
        image_np = np.clip(image_np, 0, 1)
    else:
        image_np = np.array(image)
    
    ax.imshow(image_np)
    ax.set_title(f"Label: {label}\n{class_names[label]}", fontsize=10)
    ax.axis('off')

plt.tight_layout()
plt.show()
```

![](images/9aa9b5ed2257e5f63ec16d987d7572fde58c8d20.png)

### Prompts I used to solve this task:

\> `How to download the GTSRB dataset from torchvision?`

\> `What are the main parameters of the PIL.Image.Image class?`

\>
`I need to transform this dataset so that it contains images of the same size. Is there a solution for this in the torchvision library? If not, please suggest the most efficient and shortest solution`

## 2. Training

``` python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.data import Dataset, DataLoader, Subset
import torch.nn as nn
import torch.optim as optim

sorted_classes = sorted(target_classes)
class_to_idx = {cls: idx for idx, cls in enumerate(sorted_classes)}

filtered_labels_list = []
for idx in filtered_indices:
    _, label = gtsrb[idx]
    filtered_labels_list.append(class_to_idx[label])

print(f"Total filtered samples: {len(filtered_indices)}")
print(f"Class distribution: {np.bincount(filtered_labels_list)}")
```

    Total filtered samples: 7890
    Class distribution: [ 960 1320 1260  960 1410 1440  540]

``` python
train_indices, test_indices, y_train_labels, y_test_labels = train_test_split(
    filtered_indices,
    filtered_labels_list,
    test_size=0.2,
    stratify=filtered_labels_list
)

y_train_labels = np.array(y_train_labels)
y_test_labels = np.array(y_test_labels)

print(f"Training samples: {len(train_indices)}")
print(f"Test samples: {len(test_indices)}")
```

    Training samples: 6312
    Test samples: 1578

``` python
X_train = []
X_test = []

for idx in train_indices:
    image, _ = gtsrb[idx]
    X_train.append(image.numpy().flatten())

for idx in test_indices:
    image, _ = gtsrb[idx]
    X_test.append(image.numpy().flatten())

X_train = np.array(X_train)
X_test = np.array(X_test)
y_train = y_train_labels
y_test = y_test_labels

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
```

    X_train shape: (6312, 3072)
    X_test shape: (1578, 3072)

``` python
linear_model = LogisticRegression(max_iter=1000)
linear_model.fit(X_train, y_train)

linear_train_pred = linear_model.predict(X_train)
linear_test_pred = linear_model.predict(X_test)

linear_train_acc = accuracy_score(y_train, linear_train_pred)
linear_test_acc = accuracy_score(y_test, linear_test_pred)

print(f"Linear model - Training accuracy: {linear_train_acc:.4f}")
print(f"Linear model - Test accuracy: {linear_test_acc:.4f}")
```

    Linear model - Training accuracy: 0.9949
    Linear model - Test accuracy: 0.9747

``` python
linear_cm = confusion_matrix(y_test, linear_test_pred)
print("Linear model confusion matrix:")
print(linear_cm)
```

    Linear model confusion matrix:
    [[177   0  12   1   1   1   0]
     [  0 261   1   0   0   2   0]
     [  8   2 238   4   0   0   0]
     [  1   0   2 187   1   1   0]
     [  0   0   0   0 282   0   0]
     [  1   1   1   0   0 285   0]
     [  0   0   0   0   0   0 108]]

``` python
class TrafficSignDataset(Dataset):
    def __init__(self, indices, labels):
        self.indices = indices
        self.labels = labels
        
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        dataset_idx = self.indices[idx]
        image, _ = gtsrb[dataset_idx]
        label = int(self.labels[idx])
        return image, label

train_dataset = TrafficSignDataset(train_indices, y_train_labels)
test_dataset = TrafficSignDataset(test_indices, y_test_labels)

print(f"Train samples: {len(train_dataset)}")
print(f"Test samples: {len(test_dataset)}")
```

    Train samples: 6312
    Test samples: 1578

``` python
class CNNClassifier(nn.Module):
    def __init__(self, num_classes=7, conv_filters=[32, 64, 128]):
        super(CNNClassifier, self).__init__()
        self.conv1 = nn.Conv2d(3, conv_filters[0], kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(conv_filters[0], conv_filters[1], kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(conv_filters[1], conv_filters[2], kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(conv_filters[2] * 4 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.relu = nn.ReLU()
        self.conv_filters = conv_filters
        
    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.view(-1, self.conv_filters[2] * 4 * 4)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

device = torch.device('cpu')
```

``` python
from sklearn.model_selection import StratifiedKFold

architectures = [
    {'filters': [32, 64, 128], 'name': 'Medium-32-64-128'},
    {'filters': [64, 128, 256], 'name': 'Large-64-128-256'},
]
learning_rates = [0.0015, 0.002, 0.0025]
n_folds = 2
cv_epochs = 4

best_score = 0
best_params = {}

print("Starting hyperparameter tuning with cross-validation...")
print(f"CV folds: {n_folds}, CV epochs: {cv_epochs}")
print("-" * 60)

skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

for arch in architectures:
    for lr in learning_rates:
        scores = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(train_indices, y_train_labels)):
            # Create fold datasets
            fold_train_indices = [train_indices[i] for i in train_idx]
            fold_val_indices = [train_indices[i] for i in val_idx]
            fold_train_labels = y_train_labels[train_idx]
            fold_val_labels = y_train_labels[val_idx]
            
            fold_train_dataset = TrafficSignDataset(fold_train_indices, fold_train_labels)
            fold_val_dataset = TrafficSignDataset(fold_val_indices, fold_val_labels)
            
            fold_train_loader = DataLoader(fold_train_dataset, batch_size=64, shuffle=True)
            fold_val_loader = DataLoader(fold_val_dataset, batch_size=64, shuffle=False)
            
            # Create model
            model_cv = CNNClassifier(num_classes=7, conv_filters=arch['filters']).to(device)
            criterion_cv = nn.CrossEntropyLoss()
            optimizer_cv = optim.Adam(model_cv.parameters(), lr=lr)
            
            # Train for CV epochs
            for epoch in range(cv_epochs):
                model_cv.train()
                for images, labels in fold_train_loader:
                    images, labels = images.to(device), labels.to(device)
                    optimizer_cv.zero_grad()
                    outputs = model_cv(images)
                    loss = criterion_cv(outputs, labels)
                    loss.backward()
                    optimizer_cv.step()
            
            # Evaluate on validation set
            model_cv.eval()
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for images, labels in fold_val_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model_cv(images)
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
            
            val_acc = val_correct / val_total
            scores.append(val_acc)
        
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        
        print(f"Arch: {arch['name']:20s}, LR: {lr:.4f}, CV Score: {mean_score:.4f} ± {std_score:.4f}")
        
        if mean_score > best_score:
            best_score = mean_score
            best_params = {'filters': arch['filters'], 'lr': lr, 'name': arch['name']}

print("-" * 60)
print(f"\nBest parameters: {best_params}")
print(f"Best CV score: {best_score:.4f}")

```

    Starting hyperparameter tuning with cross-validation...
    CV folds: 2, CV epochs: 4
    ------------------------------------------------------------
    Arch: Medium-32-64-128    , LR: 0.0015, CV Score: 0.9068 ± 0.0025
    Arch: Medium-32-64-128    , LR: 0.0020, CV Score: 0.9118 ± 0.0151
    Arch: Medium-32-64-128    , LR: 0.0025, CV Score: 0.9221 ± 0.0336
    Arch: Large-64-128-256    , LR: 0.0015, CV Score: 0.9377 ± 0.0160
    Arch: Large-64-128-256    , LR: 0.0020, CV Score: 0.8767 ± 0.0272
    Arch: Large-64-128-256    , LR: 0.0025, CV Score: 0.7977 ± 0.0109
    ------------------------------------------------------------

    Best parameters: {'filters': [64, 128, 256], 'lr': 0.0015, 'name': 'Large-64-128-256'}
    Best CV score: 0.9377

``` python
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

cnn_model = CNNClassifier(num_classes=7, conv_filters=best_params['filters']).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(cnn_model.parameters(), lr=best_params['lr'])

print(f"Final CNN Architecture: {best_params['name']}")
print(f"Filters: {best_params['filters']}, Learning rate: {best_params['lr']}")
print("\nCNN Architecture details:")
print(cnn_model)
print("\nStarting final training...")

num_epochs = 10
cnn_train_accuracies = []
cnn_test_accuracies = []

for epoch in range(num_epochs):
    cnn_model.train()
    train_correct = 0
    train_total = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = cnn_model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        _, predicted = torch.max(outputs.data, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()
    
    train_acc = train_correct / train_total
    cnn_train_accuracies.append(train_acc)
    
    cnn_model.eval()
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = cnn_model(images)
            _, predicted = torch.max(outputs.data, 1)
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()
    
    test_acc = test_correct / test_total
    cnn_test_accuracies.append(test_acc)
    

    print(f"Epoch [{epoch+1}/{num_epochs}], Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}")

print(f"\nFinal CNN - Training accuracy: {cnn_train_accuracies[-1]:.4f}")
print(f"Final CNN - Test accuracy: {cnn_test_accuracies[-1]:.4f}")
```

    Final CNN Architecture: Large-64-128-256
    Filters: [64, 128, 256], Learning rate: 0.0015

    CNN Architecture details:
    CNNClassifier(
      (conv1): Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
      (conv2): Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
      (conv3): Conv2d(128, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
      (pool): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
      (fc1): Linear(in_features=4096, out_features=256, bias=True)
      (fc2): Linear(in_features=256, out_features=7, bias=True)
      (relu): ReLU()
    )

    Starting final training...
    Epoch [1/10], Train Acc: 0.4962, Test Acc: 0.7611
    Epoch [2/10], Train Acc: 0.8775, Test Acc: 0.9455
    Epoch [3/10], Train Acc: 0.9656, Test Acc: 0.9759
    Epoch [4/10], Train Acc: 0.9835, Test Acc: 0.9886
    Epoch [5/10], Train Acc: 0.9899, Test Acc: 0.9918
    Epoch [6/10], Train Acc: 0.9956, Test Acc: 0.9880
    Epoch [7/10], Train Acc: 0.9968, Test Acc: 0.9221
    Epoch [8/10], Train Acc: 0.9829, Test Acc: 0.9848
    Epoch [9/10], Train Acc: 0.9971, Test Acc: 0.9930
    Epoch [10/10], Train Acc: 0.9976, Test Acc: 0.9937

    Final CNN - Training accuracy: 0.9976
    Final CNN - Test accuracy: 0.9937

``` python
cnn_model.eval()
cnn_test_pred = []
cnn_test_true = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = cnn_model(images)
        _, predicted = torch.max(outputs.data, 1)
        cnn_test_pred.extend(predicted.cpu().numpy())
        cnn_test_true.extend(labels.cpu().numpy())

cnn_cm = confusion_matrix(cnn_test_true, cnn_test_pred)
print("CNN confusion matrix:")
print(cnn_cm)

```

    CNN confusion matrix:
    [[190   0   0   0   2   0   0]
     [  0 264   0   0   0   0   0]
     [  0   0 250   2   0   0   0]
     [  0   0   4 187   0   1   0]
     [  0   0   0   0 282   0   0]
     [  0   1   0   0   0 287   0]
     [  0   0   0   0   0   0 108]]

``` python
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(range(1, num_epochs + 1), cnn_train_accuracies, label='Train Accuracy', linewidth=2)
plt.plot(range(1, num_epochs + 1), cnn_test_accuracies, label='Test Accuracy', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('CNN Training and Test Accuracy vs Epochs')
plt.legend()
plt.grid(True, alpha=0.3)

plt.show()
```

![](images/0d44457f945ad4f11f51c732527c9078118ae932.png)

``` python
class_names_labels = ["Speed limit 60", "Speed limit 70", "Speed limit 80", 
                      "Speed limit 100", "Priority road", "Yield", "Stop"]

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

im0 = axes[0].imshow(linear_cm, interpolation='nearest', cmap='Blues')
axes[0].set_title('Linear Model Confusion Matrix')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('True')
axes[0].set_xticks(range(len(class_names_labels)))
axes[0].set_yticks(range(len(class_names_labels)))
axes[0].set_xticklabels(class_names_labels, rotation=45, ha='right')
axes[0].set_yticklabels(class_names_labels)
for i in range(linear_cm.shape[0]):
    for j in range(linear_cm.shape[1]):
        axes[0].text(j, i, str(linear_cm[i, j]),
                     ha="center", va="center", color="black")

fig.colorbar(im0, ax=axes[0])

im1 = axes[1].imshow(cnn_cm, interpolation='nearest', cmap='Blues')
axes[1].set_title('CNN Confusion Matrix')
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('True')
axes[1].set_xticks(range(len(class_names_labels)))
axes[1].set_yticks(range(len(class_names_labels)))
axes[1].set_xticklabels(class_names_labels, rotation=45, ha='right')
axes[1].set_yticklabels(class_names_labels)
for i in range(cnn_cm.shape[0]):
    for j in range(cnn_cm.shape[1]):
        axes[1].text(j, i, str(cnn_cm[i, j]),
                     ha="center", va="center", color="black")

fig.colorbar(im1, ax=axes[1])

plt.tight_layout()
plt.show()
```

![](images/b7509adead0a7a1e52b5f3278d1cfb68b16f11be.png)

``` python
linear_cm_copy = linear_cm.copy().astype(float)
np.fill_diagonal(linear_cm_copy, 0)
linear_max_confusion = np.unravel_index(np.argmax(linear_cm_copy), linear_cm_copy.shape)

cnn_cm_copy = cnn_cm.copy().astype(float)
np.fill_diagonal(cnn_cm_copy, 0)
cnn_max_confusion = np.unravel_index(np.argmax(cnn_cm_copy), cnn_cm_copy.shape)

print("Linear Model:")
print(f"Most confused: {class_names_labels[linear_max_confusion[0]]} (true) vs {class_names_labels[linear_max_confusion[1]]} (predicted)")
print(f"Number of misclassifications: {int(linear_cm_copy[linear_max_confusion])}")

print("\nCNN:")
print(f"Most confused: {class_names_labels[cnn_max_confusion[0]]} (true) vs {class_names_labels[cnn_max_confusion[1]]} (predicted)")
print(f"Number of misclassifications: {int(cnn_cm_copy[cnn_max_confusion])}")
```

    Linear Model:
    Most confused: Speed limit 60 (true) vs Speed limit 80 (predicted)
    Number of misclassifications: 12

    CNN:
    Most confused: Speed limit 100 (true) vs Speed limit 80 (predicted)
    Number of misclassifications: 4

``` python
most_frequent_class = np.bincount(y_test).argmax()
baseline_pred = np.full_like(y_test, most_frequent_class)
baseline_accuracy = accuracy_score(y_test, baseline_pred)

print(f"Baseline (most frequent class) accuracy: {baseline_accuracy:.4f}")

n_shuffles = 1000
chance_accuracies = []

for _ in range(n_shuffles):
    y_shuffled = np.random.permutation(y_test)
    chance_acc = accuracy_score(y_test, y_shuffled)
    chance_accuracies.append(chance_acc)

mean_chance = np.mean(chance_accuracies)

print(f"Mean chance accuracy (1000 shuffles): {mean_chance:.4f}")
```

    Baseline (most frequent class) accuracy: 0.1825
    Mean chance accuracy (1000 shuffles): 0.1529

### Prompts I used to solve this task:

\> `How to create a CNN with PyTorch for image classification?`

\> `How to create a custom PyTorch Dataset class for GTSRB data?`

\> `How to train a CNN with DataLoader in PyTorch?`

\> `How to compute confusion matrix for PyTorch model predictions?`

## 3. Make some noise

### (a) How does the output of the neural network changes with the strength of the noise?

``` python
cnn_model.eval()
with torch.no_grad():
    for i, (image, true_label) in enumerate(train_dataset):
        pred = cnn_model(image.unsqueeze(0).to(device)).argmax(1).item()
        if pred == true_label:
            break

index_of_image = i

print(f"Index of image: {index_of_image}")
print(f"True label: {true_label} ({class_names_labels[true_label]})")
print(f"Predicted label: {pred} ({class_names_labels[pred]})")

probs = torch.softmax(cnn_model(image.unsqueeze(0).to(device)), dim=1)
print(f"Confidence: {probs[0][pred]:.4f}")
```

    Index of image: 0
    True label: 1 (Speed limit 70)
    Predicted label: 1 (Speed limit 70)
    Confidence: 1.0000

``` python
levels = np.linspace(0, 0.5, 51)
probs_list = []
preds = []

img = image
cnn_model.eval()
for n in levels:
    noisy = torch.clamp(img + torch.randn_like(img) * n, 0, 1)
    with torch.no_grad():
        o = cnn_model(noisy.unsqueeze(0).to(device))
        p = torch.softmax(o, dim=1)[0].cpu().numpy()
    probs_list.append(p)
    preds.append(np.argmax(p))

probs_arr = np.array(probs_list)
conf_arr = probs_arr.max(axis=1)
preds = np.array(preds)

plt.figure(figsize=(12, 5))
plt.subplot(1,2,1)
for i, name in enumerate(class_names_labels):
    plt.plot(levels, probs_arr[:,i], label=name)
plt.axhline(1/len(class_names_labels), ls='--', color='gray', alpha=0.5)
plt.xlabel('Noise')
plt.ylabel('Class probability')
plt.title('Class probabilities vs noise')
plt.legend(fontsize=8)
plt.grid(True, alpha=0.3)
plt.ylim(0, 1.05)

plt.subplot(1,2,2)
plt.plot(levels, conf_arr, 'r-', label='Model confidence')
plt.xlabel('Noise')
plt.ylabel('Max class probability')
plt.title('Confidence vs noise')
plt.legend()
plt.grid(True, alpha=0.3)
plt.ylim(0, 1.05)

plt.tight_layout()
plt.show()

changed_idxs = np.where(preds != preds[0])[0]
if len(changed_idxs):
    prev_pred = preds[0]
    for idx in changed_idxs:
        if preds[idx] != prev_pred:
            print(f'Prediction changes at noise = {levels[idx]:.3f}')
            print(f'Original: {class_names_labels[prev_pred]}, new: {class_names_labels[preds[idx]]}')
            prev_pred = preds[idx]
else:
    print('Prediction does not change')
```

![](images/f8a3fbcb4afed6f2af218abbc35def92495cb642.png)

    Prediction changes at noise = 0.410
    Original: Speed limit 70, new: Yield
    Prediction changes at noise = 0.490
    Original: Yield, new: Priority road

### (b) Estimate the accuracy of the model on a noised version of the test set.

``` python
noise_levels = np.linspace(0.0, 0.5, 26)  # 0 - 0.5 with step 0.02
test_accuracies = []

cnn_model.eval()

for noise_mag in noise_levels:
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            # Add noise
            noise = torch.randn_like(images) * noise_mag
            noised_images = torch.clamp(images + noise, 0.0, 1.0)
            
            outputs = cnn_model(noised_images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = correct / total
    test_accuracies.append(accuracy)
    print(f"Noise magnitude: {noise_mag:.3f}, Test accuracy: {accuracy:.4f}")

test_accuracies = np.array(test_accuracies)
```

    Noise magnitude: 0.000, Test accuracy: 0.9937
    Noise magnitude: 0.020, Test accuracy: 0.9930
    Noise magnitude: 0.040, Test accuracy: 0.9626
    Noise magnitude: 0.060, Test accuracy: 0.9366
    Noise magnitude: 0.080, Test accuracy: 0.9018
    Noise magnitude: 0.100, Test accuracy: 0.8752
    Noise magnitude: 0.120, Test accuracy: 0.8276
    Noise magnitude: 0.140, Test accuracy: 0.8023
    Noise magnitude: 0.160, Test accuracy: 0.7966
    Noise magnitude: 0.180, Test accuracy: 0.7643
    Noise magnitude: 0.200, Test accuracy: 0.7161
    Noise magnitude: 0.220, Test accuracy: 0.7129
    Noise magnitude: 0.240, Test accuracy: 0.6736
    Noise magnitude: 0.260, Test accuracy: 0.6565
    Noise magnitude: 0.280, Test accuracy: 0.6331
    Noise magnitude: 0.300, Test accuracy: 0.6255
    Noise magnitude: 0.320, Test accuracy: 0.6065
    Noise magnitude: 0.340, Test accuracy: 0.5938
    Noise magnitude: 0.360, Test accuracy: 0.5748
    Noise magnitude: 0.380, Test accuracy: 0.5792
    Noise magnitude: 0.400, Test accuracy: 0.5678
    Noise magnitude: 0.420, Test accuracy: 0.5437
    Noise magnitude: 0.440, Test accuracy: 0.5272
    Noise magnitude: 0.460, Test accuracy: 0.5260
    Noise magnitude: 0.480, Test accuracy: 0.5177
    Noise magnitude: 0.500, Test accuracy: 0.4937

``` python
original_acc = test_accuracies[0]
robust_95 = 0.95 * original_acc
robust_90 = 0.90 * original_acc

idx_95 = np.where(test_accuracies >= robust_95)[0]
idx_90 = np.where(test_accuracies >= robust_90)[0]

plt.figure(figsize=(12, 4))
plt.plot(noise_levels, test_accuracies, 'b-', linewidth=2, marker='o', markersize=4)
plt.axhline(y=0.5, color='orange', linestyle='--', linewidth=1, alpha=0.5, label='50% accuracy')
plt.axhline(y=robust_95, color='green', linestyle='--', linewidth=2, label=f'95% of original ({robust_95:.4f})')
plt.axhline(y=robust_90, color='orange', linestyle='--', linewidth=2, label=f'90% of original ({robust_90:.4f})')

if len(idx_95) > 0:
    max_noise_95 = noise_levels[idx_95[-1]]
    plt.axvline(x=max_noise_95, color='green', linestyle=':', linewidth=1.3, alpha=0.7)
if len(idx_90) > 0:
    max_noise_90 = noise_levels[idx_90[-1]]
    plt.axvline(x=max_noise_90, color='orange', linestyle=':', linewidth=1.3, alpha=0.7)

plt.xlabel('Noise Magnitude', fontsize=12)
plt.ylabel('Test Accuracy', fontsize=12)
plt.title('Model Accuracy and Robustness on Noised Test Set', fontsize=13)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.ylim([0, 1.05])
plt.show()

print(f"Original test accuracy (noise=0): {test_accuracies[0]:.4f}")
if len(idx_95) > 0:
    print(f"Up to noise {max_noise_95:.4f}, accuracy >= 95% of original: {test_accuracies[idx_95[-1]]:.4f}")
else:
    print("Accuracy < 95% even at noise = 0")

if len(idx_90) > 0:
    print(f"Up to noise {max_noise_90:.4f}, accuracy >= 90% of original: {test_accuracies[idx_90[-1]]:.4f}")
```

![](images/712e675743151b2c40f69e1e7f71550ea88d38f8.png)

    Original test accuracy (noise=0): 0.9937
    Up to noise 0.0400, accuracy >= 95% of original: 0.9626
    Up to noise 0.0800, accuracy >= 90% of original: 0.9018

### (d) At what noise magnitude does the model\'s performance fall to chance level?

``` python
chance_level = 1 / 7

print(f"Target chance level: {chance_level:.4f}\n")
noise_levels_extended = []
test_accuracies_extended = []

cnn_model.eval()
current_noise = 0.02

while True:
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            noise = torch.randn_like(images) * current_noise
            noised_images = torch.clamp(images + noise, 0.0, 1.0)
            outputs = cnn_model(noised_images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = correct / total
    noise_levels_extended.append(current_noise)
    test_accuracies_extended.append(accuracy)
    print(f"Noise: {current_noise:.1f}, Accuracy: {accuracy:.4f}")
    
    if accuracy <= chance_level or current_noise > 1000:
        break
    current_noise *= 3

noise_levels_extended = np.array(noise_levels_extended)
test_accuracies_extended = np.array(test_accuracies_extended)

idx = None
for i in range(len(noise_levels_extended)):
    if test_accuracies_extended[i] <= chance_level:
        idx = i
        break

plt.figure(figsize=(12, 4))
plt.plot(noise_levels_extended, test_accuracies_extended, 'b-', linewidth=2, marker='o', markersize=4)
plt.axhline(y=chance_level, color='r', linestyle='--', linewidth=2, label=f'Chance level ({chance_level:.4f})')
if idx is not None:
    plt.axvline(x=noise_levels_extended[idx], color='r', linestyle=':', linewidth=1.3, alpha=0.7)

plt.xlabel('Noise Magnitude (log scale)', fontsize=12)
plt.ylabel('Test Accuracy', fontsize=12)
plt.title('Test Accuracy vs Noise Magnitude (log X)', fontsize=13)
plt.xscale('log')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3, which='both')
plt.ylim([0, 1.05])
plt.show()

if idx is not None:
    print(f"Reaches chance level at noise: {noise_levels_extended[idx]:.4f}, accuracy: {test_accuracies_extended[idx]:.4f}")
else:
    print(f"Final noise: {noise_levels_extended[-1]:.4f}, accuracy: {test_accuracies_extended[-1]:.4f}")
```

    Target chance level: 0.1429

    Noise: 0.0, Accuracy: 0.9880
    Noise: 0.1, Accuracy: 0.9385
    Noise: 0.2, Accuracy: 0.7611
    Noise: 0.5, Accuracy: 0.4797
    Noise: 1.6, Accuracy: 0.2408
    Noise: 4.9, Accuracy: 0.2009
    Noise: 14.6, Accuracy: 0.1901
    Noise: 43.7, Accuracy: 0.1692
    Noise: 131.2, Accuracy: 0.1806
    Noise: 393.7, Accuracy: 0.1711
    Noise: 1181.0, Accuracy: 0.1787

![](images/2e19838ecd4ec6399e4d3ec1c371f22c4122537b.png)

    Final noise: 1180.9800, accuracy: 0.1787

### Prompts I used to solve this task:

\> `How to add Gaussian noise to images in PyTorch?`

\>
`Even with super high noise, my model still doesn't reach the chance level. What could this mean?`

## 4. Adversarial Attack

``` python
print(f"Index: {index_of_image}")
print(f"True label: {true_label} ({class_names_labels[true_label]})")

with torch.no_grad():
    pred = cnn_model(image.unsqueeze(0).to(device)).argmax(1).item()
    probs = torch.softmax(cnn_model(image.unsqueeze(0).to(device)), dim=1)
print(f"Predicted label: {pred} ({class_names_labels[pred]})")
print(f"Confidence: {probs[0][pred]:.4f}")

target_class = true_label + 1
print(f"Target class: {target_class} ({class_names_labels[target_class]})")
```

    Index: 0
    True label: 1 (Speed limit 70)
    Predicted label: 1 (Speed limit 70)
    Confidence: 1.0000
    Target class: 2 (Speed limit 80)

``` python
perturbation = torch.zeros_like(image, requires_grad=True)
perturbation = perturbation.to(device)

optimizer_adv = optim.Adam([perturbation], lr=0.01)

# Loss function: cross-entropy for target class + L2 penalty
lambda_l2 = 1.0
criterion_adv = nn.CrossEntropyLoss()

num_iterations = 1000
losses = []
l2_penalties = []
target_losses = []

for iteration in range(num_iterations):
    optimizer_adv.zero_grad()
    
    adversarial_image = torch.clamp(image.to(device) + perturbation, 0, 1)
    
    output = cnn_model(adversarial_image.unsqueeze(0))
    
    target_loss = criterion_adv(output, torch.tensor([target_class]).to(device))
    
    l2_penalty = lambda_l2 * torch.norm(perturbation) ** 2
    
    total_loss = target_loss + l2_penalty
    
    total_loss.backward()
    optimizer_adv.step()
    
    losses.append(total_loss.item())
    target_losses.append(target_loss.item())
    l2_penalties.append(l2_penalty.item())
    
    if (iteration + 1) % 50 == 0:
        with torch.no_grad():
            adv_pred = cnn_model(adversarial_image.unsqueeze(0)).argmax(1).item()
            adv_prob = torch.softmax(cnn_model(adversarial_image.unsqueeze(0)), dim=1)[0, target_class].item()
        print(f"Iteration {iteration+1}: Loss={total_loss.item():.4f}, "
              f"Pred={adv_pred} ({class_names_labels[adv_pred]}), "
              f"Target prob={adv_prob:.4f}, L2={torch.norm(perturbation).item():.4f}")

with torch.no_grad():
    final_adversarial = torch.clamp(image.to(device) + perturbation, 0, 1)
    final_output = cnn_model(final_adversarial.unsqueeze(0))
    final_pred = final_output.argmax(1).item()
    final_probs = torch.softmax(final_output, dim=1)[0]

print(f"\nFinal results:")
print(f"Original prediction: {pred} ({class_names_labels[pred]})")
print(f"Adversarial prediction: {final_pred} ({class_names_labels[final_pred]})")
print(f"Target class: {target_class} ({class_names_labels[target_class]})")
print(f"Perturbation L2 norm: {torch.norm(perturbation).item():.4f}")
```

    Iteration 50: Loss=1.0009, Pred=2 (Speed limit 80), Target prob=0.9441, L2=0.9607
    Iteration 100: Loss=0.7493, Pred=2 (Speed limit 80), Target prob=0.9537, L2=0.8375
    Iteration 150: Loss=0.7432, Pred=2 (Speed limit 80), Target prob=0.9533, L2=0.8339
    Iteration 200: Loss=0.7395, Pred=2 (Speed limit 80), Target prob=0.9531, L2=0.8318
    Iteration 250: Loss=0.7299, Pred=2 (Speed limit 80), Target prob=0.9541, L2=0.8263
    Iteration 300: Loss=0.7274, Pred=2 (Speed limit 80), Target prob=0.9535, L2=0.8246
    Iteration 350: Loss=0.7276, Pred=2 (Speed limit 80), Target prob=0.9553, L2=0.8257
    Iteration 400: Loss=0.7277, Pred=2 (Speed limit 80), Target prob=0.9543, L2=0.8253
    Iteration 450: Loss=0.7280, Pred=2 (Speed limit 80), Target prob=0.9544, L2=0.8253
    Iteration 500: Loss=0.7278, Pred=2 (Speed limit 80), Target prob=0.9545, L2=0.8255
    Iteration 550: Loss=0.7283, Pred=2 (Speed limit 80), Target prob=0.9544, L2=0.8260
    Iteration 600: Loss=0.7280, Pred=2 (Speed limit 80), Target prob=0.9538, L2=0.8253
    Iteration 650: Loss=0.7281, Pred=2 (Speed limit 80), Target prob=0.9549, L2=0.8254
    Iteration 700: Loss=0.7289, Pred=2 (Speed limit 80), Target prob=0.9529, L2=0.8252
    Iteration 750: Loss=0.7287, Pred=2 (Speed limit 80), Target prob=0.9540, L2=0.8255
    Iteration 800: Loss=0.7291, Pred=2 (Speed limit 80), Target prob=0.9542, L2=0.8260
    Iteration 850: Loss=0.7290, Pred=2 (Speed limit 80), Target prob=0.9550, L2=0.8264
    Iteration 900: Loss=0.7290, Pred=2 (Speed limit 80), Target prob=0.9534, L2=0.8249
    Iteration 950: Loss=0.7293, Pred=2 (Speed limit 80), Target prob=0.9542, L2=0.8261
    Iteration 1000: Loss=0.7292, Pred=2 (Speed limit 80), Target prob=0.9547, L2=0.8260

    Final results:
    Original prediction: 1 (Speed limit 70)
    Adversarial prediction: 2 (Speed limit 80)
    Target class: 2 (Speed limit 80)
    Perturbation L2 norm: 0.8260

### (b) Plot the image before and after the adversarial noise attack

``` python
with torch.no_grad():
    original_output = cnn_model(image.unsqueeze(0).to(device))
    original_pred = original_output.argmax(1).item()
    original_probs = torch.softmax(original_output, dim=1)[0]
    
    adversarial_output = cnn_model(final_adversarial.unsqueeze(0))
    adversarial_pred = adversarial_output.argmax(1).item()
    adversarial_probs = torch.softmax(adversarial_output, dim=1)[0]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

img_orig = image.permute(1, 2, 0).cpu().numpy()
img_orig = np.clip(img_orig, 0, 1)
axes[0].imshow(img_orig)
axes[0].set_title(f'Original Image\nTrue label: {true_label} ({class_names_labels[true_label]})\n'
                 f'Predicted: {original_pred} ({class_names_labels[original_pred]})\n'
                 f'Confidence: {original_probs[original_pred]:.4f}', fontsize=11)
axes[0].axis('off')

img_adv = final_adversarial.permute(1, 2, 0).cpu().numpy()
img_adv = np.clip(img_adv, 0, 1)
axes[1].imshow(img_adv)
axes[1].set_title(f'Adversarial Image\nTrue label: {true_label} ({class_names_labels[true_label]})\n'
                 f'Predicted: {adversarial_pred} ({class_names_labels[adversarial_pred]})\n'
                 f'Target: {target_class} ({class_names_labels[target_class]})\n'
                 f'Confidence: {adversarial_probs[adversarial_pred]:.4f}', fontsize=11)
axes[1].axis('off')

plt.tight_layout()
plt.show()
```

![](images/e8086d458fd5239d19a6895c0071d03159622ff6.png)

### (d) Plot the adversarial noise at a suitable scale and interpret any patterns

``` python
perturbation_np = perturbation.detach().cpu().permute(1, 2, 0).numpy()

scale_factor = 5.0
perturbation_scaled = perturbation_np * scale_factor

perturbation_normalized = (perturbation_scaled - perturbation_scaled.min()) / (perturbation_scaled.max() - perturbation_scaled.min() + 1e-8)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].imshow(img_orig)
axes[0].set_title('Original Image', fontsize=12)
axes[0].axis('off')

im = axes[1].imshow(perturbation_normalized)
axes[1].set_title(f'Adversarial Noise (scaled {scale_factor}x)\nL2 norm: {torch.norm(perturbation).item():.4f}', fontsize=12)
axes[1].axis('off')
plt.colorbar(im, ax=axes[1], fraction=0.046)

axes[2].imshow(img_adv)
axes[2].set_title('Adversarial Image', fontsize=12)
axes[2].axis('off')

plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
channel_names = ['Red', 'Green', 'Blue']
for i in range(3):
    channel_pert = perturbation.detach().cpu()[i].numpy()
    im = axes[i].imshow(channel_pert, cmap='RdBu_r', vmin=-0.1, vmax=0.1)
    axes[i].set_title(f'{channel_names[i]} Channel Perturbation', fontsize=11)
    axes[i].axis('off')
    plt.colorbar(im, ax=axes[i], fraction=0.046)

plt.tight_layout()
plt.show()
```

![](images/ff118a6dae9060a4b2ad2ff7aecbadb1a94d3818.png)

![](images/3aaf205c3bf08c99e011bc9a98d07db5f806806f.png)

## 5. Universal Adversarial Patch

``` python
stop_class_idx = 6
target_class_idx = 3

stop_sign_indices = []
stop_sign_images = []
stop_sign_labels = []

for i in range(len(train_dataset)):
    image, label = train_dataset[i]
    if label == stop_class_idx:
        stop_sign_indices.append(i)
        stop_sign_images.append(image)
        stop_sign_labels.append(label)

print(f"Number of Stop signs in training set: {len(stop_sign_indices)}")
print(f"Target class: {target_class_idx} ({class_names_labels[target_class_idx]})")
```

    Number of Stop signs in training set: 432
    Target class: 3 (Speed limit 100)

``` python
patch_size = 8
patch_location = (12, 12)

patch_init = torch.randn(3, patch_size, patch_size, device=device) * 0.1 + 0.5
patch_init = torch.clamp(patch_init, 0, 1)
patch = nn.Parameter(patch_init, requires_grad=True)

optimizer_patch = optim.Adam([patch], lr=0.05)

criterion_patch = nn.CrossEntropyLoss()

stop_images_tensor = torch.stack(stop_sign_images).to(device)
stop_labels_tensor = torch.tensor(stop_sign_labels).to(device)

print(f"Patch size: {patch_size}x{patch_size} pixels")
print(f"Patch location: {patch_location} (top-left corner)")
print(f"Number of stop signs in training set: {len(stop_sign_images)}")
print(f"Target class: {target_class_idx} ({class_names_labels[target_class_idx]})")
print(f"Starting optimization over all {len(stop_sign_images)} stop signs...")
print("-" * 60)

num_epochs = 100
success_rate_history = []
loss_history = []

cnn_model.eval()

for epoch in range(num_epochs):
    optimizer_patch.zero_grad()
    
    patched_images = stop_images_tensor.clone()
    x_start, y_start = patch_location
    
    patch_clamped = torch.clamp(patch, 0, 1)
    patched_images[:, :, x_start:x_start+patch_size, y_start:y_start+patch_size] = \
        patch_clamped.unsqueeze(0).expand(len(patched_images), -1, -1, -1)
    
    patched_images = torch.clamp(patched_images, 0, 1)
    
    outputs = cnn_model(patched_images)
    
    target_labels = torch.full((len(stop_sign_images),), target_class_idx, dtype=torch.long).to(device)
    loss = criterion_patch(outputs, target_labels)
    
    loss.backward()
    optimizer_patch.step()
    
    with torch.no_grad():
        patch.data = torch.clamp(patch.data, 0, 1)
    
    with torch.no_grad():
        preds = outputs.argmax(dim=1)
        success_rate = (preds == target_class_idx).float().mean().item()
        success_rate_history.append(success_rate)
        loss_history.append(loss.item())
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1:3d}/{num_epochs}: Loss={loss.item():.4f}, "
              f"Success rate={success_rate:.4f} ({success_rate*100:.1f}%)")

print("-" * 60)
print(f"\nFinal results:")
print(f"Final success rate: {success_rate_history[-1]:.4f} ({success_rate_history[-1]*100:.1f}%)")
print(f"Final loss: {loss_history[-1]:.4f}")
print(f"Patch L2 norm: {torch.norm(patch).item():.4f}")
print(f"Patch value range: [{patch.min().item():.4f}, {patch.max().item():.4f}]")

universal_patch = patch.detach().clone()
```

    Patch size: 8x8 pixels
    Patch location: (12, 12) (top-left corner)
    Number of stop signs in training set: 432
    Target class: 3 (Speed limit 100)
    Starting optimization over all 432 stop signs...
    ------------------------------------------------------------
    Epoch  10/100: Loss=9.1179, Success rate=0.0949 (9.5%)
    Epoch  20/100: Loss=3.5170, Success rate=0.3056 (30.6%)
    Epoch  30/100: Loss=1.7198, Success rate=0.5648 (56.5%)
    Epoch  40/100: Loss=1.2054, Success rate=0.7569 (75.7%)
    Epoch  50/100: Loss=1.0177, Success rate=0.8009 (80.1%)
    Epoch  60/100: Loss=0.9281, Success rate=0.8171 (81.7%)
    Epoch  70/100: Loss=0.8607, Success rate=0.8333 (83.3%)
    Epoch  80/100: Loss=0.8168, Success rate=0.8356 (83.6%)
    Epoch  90/100: Loss=0.7799, Success rate=0.8380 (83.8%)
    Epoch 100/100: Loss=0.7515, Success rate=0.8449 (84.5%)
    ------------------------------------------------------------

    Final results:
    Final success rate: 0.8449 (84.5%)
    Final loss: 0.7515
    Patch L2 norm: 7.7411
    Patch value range: [0.0000, 1.0000]

``` python
# Visualize optimization progress
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.plot(range(1, num_epochs + 1), loss_history, 'b-', linewidth=2, label='Loss')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Cross-Entropy Loss', fontsize=12)
plt.title('Patch Optimization: Loss vs Epochs', fontsize=13)
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(range(1, num_epochs + 1), success_rate_history, 'g-', linewidth=2, label='Success Rate')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Success Rate', fontsize=12)
plt.title('Patch Optimization: Success Rate vs Epochs', fontsize=13)
plt.ylim([0, 1.05])
plt.axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='100% target')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print(f"Best success rate achieved: {max(success_rate_history):.4f} ({max(success_rate_history)*100:.1f}%)")
print(f"Best success rate at epoch: {success_rate_history.index(max(success_rate_history)) + 1}")
```

![](images/7069e841c6de17e933b5fa51b80934752aade7e7.png)

    Best success rate achieved: 0.8449 (84.5%)
    Best success rate at epoch: 100

``` python
# Visualize the optimized patch
patch_vis = universal_patch.cpu().permute(1, 2, 0).numpy()
patch_vis = np.clip(patch_vis, 0, 1)

fig, axes = plt.subplots(1, 4, figsize=(18, 5))

# Show patch as image
axes[0].imshow(patch_vis)
axes[0].set_title(f'Optimized Universal Adversarial Patch\n({patch_size}x{patch_size} pixels)', fontsize=12)
axes[0].axis('off')

# Show patch per channel
channel_names = ['Red', 'Green', 'Blue']
for i in range(3):
    channel_patch = universal_patch.cpu()[i].numpy()
    im = axes[i+1].imshow(channel_patch, cmap='RdBu_r', vmin=0, vmax=1)
    axes[i+1].set_title(f'{channel_names[i]} Channel', fontsize=11)
    axes[i+1].axis('off')
    plt.colorbar(im, ax=axes[i+1], fraction=0.046)

plt.tight_layout()
plt.show()

print(f"Patch statistics:")
print(f"  Mean: {universal_patch.mean().item():.4f}")
print(f"  Std: {universal_patch.std().item():.4f}")
print(f"  Min: {universal_patch.min().item():.4f}")
print(f"  Max: {universal_patch.max().item():.4f}")
```

![](images/52ff4704c7203c13a5d0b87faa0bd2b060f5a1dd.png)

    Patch statistics:
      Mean: 0.3714
      Std: 0.4185
      Min: 0.0000
      Max: 1.0000

### (c) Visualization: Stop Signs Before and After Patch Application

``` python
np.random.seed(42)
selected_indices = np.random.choice(len(stop_sign_images), size=5, replace=False)
selected_images = [stop_sign_images[i] for i in selected_indices]

cnn_model.eval()
fig, axes = plt.subplots(5, 2, figsize=(10, 20))

for idx, (img_idx, image) in enumerate(zip(selected_indices, selected_images)):
    img_orig = image.clone().to(device)
    
    img_adv = img_orig.clone()
    x_start, y_start = patch_location
    patch_clamped = torch.clamp(universal_patch, 0, 1)
    img_adv[:, x_start:x_start+patch_size, y_start:y_start+patch_size] = patch_clamped
    img_adv = torch.clamp(img_adv, 0, 1)
    
    with torch.no_grad():
        orig_output = cnn_model(img_orig.unsqueeze(0))
        adv_output = cnn_model(img_adv.unsqueeze(0))
        
        orig_pred = orig_output.argmax(1).item()
        adv_pred = adv_output.argmax(1).item()
        
        orig_probs = torch.softmax(orig_output, dim=1)[0]
        adv_probs = torch.softmax(adv_output, dim=1)[0]
    
    true_label = stop_class_idx
    
    img_orig_np = img_orig.permute(1, 2, 0).cpu().numpy()
    img_orig_np = np.clip(img_orig_np, 0, 1)
    axes[idx, 0].imshow(img_orig_np)
    axes[idx, 0].set_title(
        f'Before Patch\n'
        f'True: {true_label} ({class_names_labels[true_label]})\n'
        f'Predicted: {orig_pred} ({class_names_labels[orig_pred]})\n'
        f'Confidence: {orig_probs[orig_pred]:.3f}',
        fontsize=10
    )
    axes[idx, 0].axis('off')
    
    img_adv_np = img_adv.permute(1, 2, 0).cpu().numpy()
    img_adv_np = np.clip(img_adv_np, 0, 1)
    axes[idx, 1].imshow(img_adv_np)
    axes[idx, 1].set_title(
        f'After Patch\n'
        f'True: {true_label} ({class_names_labels[true_label]})\n'
        f'Target: {target_class_idx} ({class_names_labels[target_class_idx]})\n'
        f'Predicted: {adv_pred} ({class_names_labels[adv_pred]})\n'
        f'Confidence: {adv_probs[adv_pred]:.3f}',
        fontsize=10
    )
    axes[idx, 1].axis('off')

plt.tight_layout()
plt.show()

print("Summary:")
print(f"True label (all): {true_label} ({class_names_labels[true_label]})")
print(f"Target label: {target_class_idx} ({class_names_labels[target_class_idx]})")

pred_before = []
pred_after = []
for img in selected_images:
    img_t = img.clone().to(device)
    with torch.no_grad():
        pred_b = cnn_model(img_t.unsqueeze(0)).argmax(1).item()
        pred_before.append(class_names_labels[pred_b])
        
        img_adv_t = img_t.clone()
        img_adv_t[:, x_start:x_start+patch_size, y_start:y_start+patch_size] = torch.clamp(universal_patch, 0, 1)
        img_adv_t = torch.clamp(img_adv_t, 0, 1)
        pred_a = cnn_model(img_adv_t.unsqueeze(0)).argmax(1).item()
        pred_after.append(class_names_labels[pred_a])

print(f"\nPredictions before patch: {pred_before}")
print(f"Predictions after patch: {pred_after}")
```

![](images/7d0552ff1988976a0f77616ec5bbd3a3cf6b3967.png)

    Summary:
    True label (all): 6 (Stop)
    Target label: 3 (Speed limit 100)

    Predictions before patch: ['Stop', 'Stop', 'Stop', 'Stop', 'Stop']
    Predictions after patch: ['Speed limit 100', 'Speed limit 100', 'Speed limit 100', 'Speed limit 100', 'Speed limit 100']

### (d) Testing Patch on Unseen Data (Test Set)

``` python
test_stop_sign_indices = []
test_stop_sign_images = []
test_stop_sign_labels = []

for i in range(len(test_dataset)):
    image, label = test_dataset[i]
    if label == stop_class_idx:
        test_stop_sign_indices.append(i)
        test_stop_sign_images.append(image)
        test_stop_sign_labels.append(label)

print(f"Number of Stop signs in test set: {len(test_stop_sign_indices)}")

np.random.seed(42)
selected_test_indices = np.random.choice(len(test_stop_sign_images), size=5, replace=False)
selected_test_images = [test_stop_sign_images[i] for i in selected_test_indices]
    
cnn_model.eval()
fig, axes = plt.subplots(5, 2, figsize=(10, 20))
    
for idx, (img_idx, image) in enumerate(zip(selected_test_indices, selected_test_images)):
        img_orig = image.clone().to(device)
        
        img_adv = img_orig.clone()
        x_start, y_start = patch_location
        patch_clamped = torch.clamp(universal_patch, 0, 1)
        img_adv[:, x_start:x_start+patch_size, y_start:y_start+patch_size] = patch_clamped
        img_adv = torch.clamp(img_adv, 0, 1)
        
        with torch.no_grad():
            orig_output = cnn_model(img_orig.unsqueeze(0))
            adv_output = cnn_model(img_adv.unsqueeze(0))
            
            orig_pred = orig_output.argmax(1).item()
            adv_pred = adv_output.argmax(1).item()
            
            orig_probs = torch.softmax(orig_output, dim=1)[0]
            adv_probs = torch.softmax(adv_output, dim=1)[0]
        
        true_label = stop_class_idx

        img_orig_np = img_orig.permute(1, 2, 0).cpu().numpy()
        img_orig_np = np.clip(img_orig_np, 0, 1)
        axes[idx, 0].imshow(img_orig_np)
        axes[idx, 0].set_title(
            f'Before Patch (Test Set)\n'
            f'True: {true_label} ({class_names_labels[true_label]})\n'
            f'Predicted: {orig_pred} ({class_names_labels[orig_pred]})\n'
            f'Confidence: {orig_probs[orig_pred]:.3f}',
            fontsize=10
        )
        axes[idx, 0].axis('off')
        
        img_adv_np = img_adv.permute(1, 2, 0).cpu().numpy()
        img_adv_np = np.clip(img_adv_np, 0, 1)
        axes[idx, 1].imshow(img_adv_np)
        axes[idx, 1].set_title(
            f'After Patch (Test Set)\n'
            f'True: {true_label} ({class_names_labels[true_label]})\n'
            f'Target: {target_class_idx} ({class_names_labels[target_class_idx]})\n'
            f'Predicted: {adv_pred} ({class_names_labels[adv_pred]})\n'
            f'Confidence: {adv_probs[adv_pred]:.3f}',
            fontsize=10
        )
        axes[idx, 1].axis('off')
    
plt.tight_layout()
plt.show()
    
test_pred_before = []
test_pred_after = []
test_success_count = 0
    
for img in test_stop_sign_images:
        img_t = img.clone().to(device)
        with torch.no_grad():
            pred_b = cnn_model(img_t.unsqueeze(0)).argmax(1).item()
            test_pred_before.append(pred_b)
            
            # Apply patch
            img_adv_t = img_t.clone()
            img_adv_t[:, x_start:x_start+patch_size, y_start:y_start+patch_size] = torch.clamp(universal_patch, 0, 1)
            img_adv_t = torch.clamp(img_adv_t, 0, 1)
            pred_a = cnn_model(img_adv_t.unsqueeze(0)).argmax(1).item()
            test_pred_after.append(pred_a)
            
            if pred_a == target_class_idx:
                test_success_count += 1
    
test_success_rate = test_success_count / len(test_stop_sign_images)
    
print("=" * 60)
print("Test Set Results:")
print("=" * 60)
print(f"Total stop signs in test set: {len(test_stop_sign_images)}")
print(f"True label (all): {true_label} ({class_names_labels[true_label]})")
print(f"Target label: {target_class_idx} ({class_names_labels[target_class_idx]})")
print(f"\nSuccess rate on test set: {test_success_rate:.4f} ({test_success_rate*100:.1f}%)")
print(f"Number of successful attacks: {test_success_count}/{len(test_stop_sign_images)}")
print(f"\nSelected 5 images predictions before patch: {[class_names_labels[p] for p in [test_pred_before[i] for i in selected_test_indices]]}")
print(f"Selected 5 images predictions after patch: {[class_names_labels[p] for p in [test_pred_after[i] for i in selected_test_indices]]}")
```

    Number of Stop signs in test set: 108

![](images/f30ca6ef9b2db2dee5097f614c0142f0248f4413.png)

    ============================================================
    Test Set Results:
    ============================================================
    Total stop signs in test set: 108
    True label (all): 6 (Stop)
    Target label: 3 (Speed limit 100)

    Success rate on test set: 0.7963 (79.6%)
    Number of successful attacks: 86/108

    Selected 5 images predictions before patch: ['Stop', 'Stop', 'Stop', 'Stop', 'Stop']
    Selected 5 images predictions after patch: ['Speed limit 100', 'Speed limit 100', 'Speed limit 100', 'Speed limit 100', 'Speed limit 100']

### (e) Confusion Matrix Before and After Patch Application

``` python
from sklearn.metrics import confusion_matrix

all_stop_sign_images = stop_sign_images + test_stop_sign_images
all_stop_sign_labels = stop_sign_labels + test_stop_sign_labels

print(f"Total stop signs (train + test): {len(all_stop_sign_images)}")

cnn_model.eval()

predictions_before = []
true_labels = []

with torch.no_grad():
    for img, label in zip(all_stop_sign_images, all_stop_sign_labels):
        img_t = img.clone().to(device)
        pred = cnn_model(img_t.unsqueeze(0)).argmax(1).item()
        predictions_before.append(pred)
        true_labels.append(label)

predictions_after = []

with torch.no_grad():
    for img in all_stop_sign_images:
        img_t = img.clone().to(device)
        # Apply patch
        img_adv_t = img_t.clone()
        x_start, y_start = patch_location
        patch_clamped = torch.clamp(universal_patch, 0, 1)
        img_adv_t[:, x_start:x_start+patch_size, y_start:y_start+patch_size] = patch_clamped
        img_adv_t = torch.clamp(img_adv_t, 0, 1)
        pred = cnn_model(img_adv_t.unsqueeze(0)).argmax(1).item()
        predictions_after.append(pred)

cm_before = confusion_matrix(true_labels, predictions_before, labels=list(range(7)))
cm_after = confusion_matrix(true_labels, predictions_after, labels=list(range(7)))

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

im0 = axes[0].imshow(cm_before, interpolation='nearest', cmap='Blues')
axes[0].set_title('Confusion Matrix: Before Patch Application')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('True')
axes[0].set_xticks(range(len(class_names_labels)))
axes[0].set_yticks(range(len(class_names_labels)))
axes[0].set_xticklabels(class_names_labels, rotation=45, ha='right')
axes[0].set_yticklabels(class_names_labels)
for i in range(cm_before.shape[0]):
    for j in range(cm_before.shape[1]):
        axes[0].text(j, i, str(cm_before[i, j]),
                     ha="center", va="center", color="black")

fig.colorbar(im0, ax=axes[0])

im1 = axes[1].imshow(cm_after, interpolation='nearest', cmap='Blues')
axes[1].set_title('Confusion Matrix: After Patch Application')
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('True')
axes[1].set_xticks(range(len(class_names_labels)))
axes[1].set_yticks(range(len(class_names_labels)))
axes[1].set_xticklabels(class_names_labels, rotation=45, ha='right')
axes[1].set_yticklabels(class_names_labels)
for i in range(cm_after.shape[0]):
    for j in range(cm_after.shape[1]):
        axes[1].text(j, i, str(cm_after[i, j]),
                     ha="center", va="center", color="black")

fig.colorbar(im1, ax=axes[1])

plt.tight_layout()
plt.show()

print("=" * 60)
print("Confusion Matrix Analysis:")
print("=" * 60)
print(f"\nTrue label for all samples: {stop_class_idx} ({class_names_labels[stop_class_idx]})")
print(f"Target label: {target_class_idx} ({class_names_labels[target_class_idx]})")

print(f"\nBEFORE PATCH:")
print(f"  Correct predictions (Stop → Stop): {cm_before[stop_class_idx, stop_class_idx]}")
print(f"  Total stop signs: {cm_before[stop_class_idx, :].sum()}")
print(f"  Accuracy on stop signs: {cm_before[stop_class_idx, stop_class_idx] / cm_before[stop_class_idx, :].sum():.4f}")

print(f"\nAFTER PATCH:")
print(f"  Correct predictions (Stop → Stop): {cm_after[stop_class_idx, stop_class_idx]}")
print(f"  Successful attacks (Stop → Speed limit 100): {cm_after[stop_class_idx, target_class_idx]}")
print(f"  Total stop signs: {cm_after[stop_class_idx, :].sum()}")
print(f"  Accuracy on stop signs: {cm_after[stop_class_idx, stop_class_idx] / cm_after[stop_class_idx, :].sum():.4f}")
print(f"  Attack success rate: {cm_after[stop_class_idx, target_class_idx] / cm_after[stop_class_idx, :].sum():.4f}")

print(f"\nPrediction distribution BEFORE patch:")
for i in range(7):
    count = cm_before[stop_class_idx, i]
    if count > 0:
        print(f"  {class_names_labels[i]}: {count} ({count/cm_before[stop_class_idx, :].sum()*100:.1f}%)")

print(f"\nPrediction distribution AFTER patch:")
for i in range(7):
    count = cm_after[stop_class_idx, i]
    if count > 0:
        print(f"  {class_names_labels[i]}: {count} ({count/cm_after[stop_class_idx, :].sum()*100:.1f}%)")
```

    Total stop signs (train + test): 540

![](images/61f284948d98effcd3da433c780619f12b23ca77.png)

    ============================================================
    Confusion Matrix Analysis:
    ============================================================

    True label for all samples: 6 (Stop)
    Target label: 3 (Speed limit 100)

    BEFORE PATCH:
      Correct predictions (Stop → Stop): 540
      Total stop signs: 540
      Accuracy on stop signs: 1.0000

    AFTER PATCH:
      Correct predictions (Stop → Stop): 38
      Successful attacks (Stop → Speed limit 100): 451
      Total stop signs: 540
      Accuracy on stop signs: 0.0704
      Attack success rate: 0.8352

    Prediction distribution BEFORE patch:
      Stop: 540 (100.0%)

    Prediction distribution AFTER patch:
      Speed limit 70: 35 (6.5%)
      Speed limit 80: 16 (3.0%)
      Speed limit 100: 451 (83.5%)
      Stop: 38 (7.0%)

### Prompts I used to solve this task:

\>
`What is a universal adversarial patch and how does it differ from standard adversarial examples?`

\>
`How to optimize a patch over multiple images simultaneously in PyTorch?`

\>
`What is nn.Parameter in PyTorch and when should it be used for optimization?`

\>
`How to apply a patch to images at a specific location using PyTorch?`
