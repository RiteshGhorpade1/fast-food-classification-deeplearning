#!/usr/bin/env python3
"""
Visualize MobileNetV2 training results and save plots as images
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json
from pathlib import Path
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

# Create results directory
results_dir = Path("./results")
results_dir.mkdir(exist_ok=True)

print("📊 Visualizing MobileNetV2 Results...")
print("=" * 60)

# Load training history
print("\n1️⃣ Loading training history...")
with open('./models/mobilenet_training_history.pkl', 'rb') as f:
    history = pickle.load(f)

# Load class names
with open('./models/mobilenet_class_names.json', 'r') as f:
    class_names = json.load(f)

print(f"   ✅ Found {len(class_names)} classes: {class_names}")

# Plot 1: Training History
print("\n2️⃣ Creating training history plots...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# Accuracy
ax1.plot(history['accuracy'], label='Training Accuracy', linewidth=2, marker='o')
ax1.plot(history['val_accuracy'], label='Validation Accuracy', linewidth=2, marker='s')
ax1.set_title('MobileNetV2 Model Accuracy', fontsize=16, fontweight='bold')
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Accuracy', fontsize=12)
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)

# Loss
ax2.plot(history['loss'], label='Training Loss', linewidth=2, marker='o')
ax2.plot(history['val_loss'], label='Validation Loss', linewidth=2, marker='s')
ax2.set_title('MobileNetV2 Model Loss', fontsize=16, fontweight='bold')
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Loss', fontsize=12)
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(results_dir / 'training_history.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: {results_dir / 'training_history.png'}")
plt.close()

# Load model
print("\n3️⃣ Loading trained model...")
model = keras.models.load_model('./models/mobilenet_classifier.h5')
print("   ✅ Model loaded successfully")

# Create test data generator
print("\n4️⃣ Loading test data...")
test_datagen = ImageDataGenerator(rescale=1./255)
test_gen = test_datagen.flow_from_directory(
    './data/processed/test',
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)
print(f"   ✅ Found {test_gen.samples} test images")

# Plot 2: Confusion Matrix
print("\n5️⃣ Creating confusion matrix...")
y_pred = model.predict(test_gen)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = test_gen.classes

plt.figure(figsize=(12, 10))
cm = confusion_matrix(y_true, y_pred_classes)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
           xticklabels=class_names,
           yticklabels=class_names,
           cbar_kws={'label': 'Count'})
plt.title('Confusion Matrix - MobileNetV2', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Predicted Class', fontsize=12)
plt.ylabel('True Class', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(results_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: {results_dir / 'confusion_matrix.png'}")
plt.close()

# Plot 3: Sample Predictions (24 samples)
print("\n6️⃣ Creating sample predictions (24 samples)...")
test_gen.reset()
x_batch, y_batch = next(test_gen)
y_true_batch = np.argmax(y_batch, axis=1)

predictions = model.predict(x_batch)
y_pred_batch = np.argmax(predictions, axis=1)
confidences = np.max(predictions, axis=1)

fig, axes = plt.subplots(4, 6, figsize=(20, 14))
axes = axes.ravel()

for i in range(min(24, len(x_batch))):
    axes[i].imshow(x_batch[i])
    true_class = class_names[y_true_batch[i]]
    pred_class = class_names[y_pred_batch[i]]
    confidence = confidences[i]
    
    color = 'green' if y_true_batch[i] == y_pred_batch[i] else 'red'
    axes[i].set_title(f'True: {true_class}\nPred: {pred_class}\nConf: {confidence:.2%}', 
                     color=color, fontsize=9, fontweight='bold')
    axes[i].axis('off')

# Hide unused subplots
for i in range(24, len(axes)):
    axes[i].axis('off')

plt.suptitle('MobileNetV2 Sample Predictions (Green=Correct, Red=Wrong)', 
             fontsize=16, fontweight='bold', y=0.99)
plt.tight_layout()
plt.savefig(results_dir / 'sample_predictions.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: {results_dir / 'sample_predictions.png'}")
plt.close()

# Plot 4: Per-Class Accuracy
print("\n7️⃣ Creating per-class accuracy plot...")
report = classification_report(y_true, y_pred_classes, target_names=class_names, output_dict=True)

classes = class_names
accuracies = [report[cls]['precision'] for cls in classes]
recalls = [report[cls]['recall'] for cls in classes]
f1_scores = [report[cls]['f1-score'] for cls in classes]

x = np.arange(len(classes))
width = 0.25

fig, ax = plt.subplots(figsize=(14, 6))
bars1 = ax.bar(x - width, accuracies, width, label='Precision', color='#3498db')
bars2 = ax.bar(x, recalls, width, label='Recall', color='#2ecc71')
bars3 = ax.bar(x + width, f1_scores, width, label='F1-Score', color='#e74c3c')

ax.set_xlabel('Food Classes', fontsize=12, fontweight='bold')
ax.set_ylabel('Score', fontsize=12, fontweight='bold')
ax.set_title('Per-Class Performance Metrics - MobileNetV2', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(classes, rotation=45, ha='right')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis='y')
ax.set_ylim([0, 1.1])

plt.tight_layout()
plt.savefig(results_dir / 'per_class_metrics.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: {results_dir / 'per_class_metrics.png'}")
plt.close()

# Summary Statistics
print("\n" + "=" * 60)
print("📈 TRAINING SUMMARY")
print("=" * 60)
print(f"Total Epochs: {len(history['accuracy'])}")
print(f"Final Training Accuracy: {history['accuracy'][-1]:.2%}")
print(f"Final Validation Accuracy: {history['val_accuracy'][-1]:.2%}")
print(f"Best Validation Accuracy: {max(history['val_accuracy']):.2%}")
print(f"\nTest Set Performance:")

test_loss, test_accuracy = model.evaluate(test_gen, verbose=0)
print(f"Test Accuracy: {test_accuracy:.2%}")
print(f"Test Loss: {test_loss:.4f}")

print("\n" + "=" * 60)
print("✅ ALL VISUALIZATIONS SAVED!")
print("=" * 60)
print(f"\n📁 Check the '{results_dir}' folder for:")
print("   1. training_history.png     - Accuracy & Loss curves")
print("   2. confusion_matrix.png     - Classification confusion matrix")
print("   3. sample_predictions.png   - 12 sample predictions")
print("   4. per_class_metrics.png    - Per-class performance")
print("\n💡 Open these files in Windows to view the results!")
