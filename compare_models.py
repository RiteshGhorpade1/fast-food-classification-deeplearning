#!/usr/bin/env python3
"""
Compare CNN and MobileNetV2 models side-by-side
Creates visualization comparing both models' performance
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json
from pathlib import Path
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

print("📊 Comparing CNN vs MobileNetV2 Models...")
print("=" * 60)

# Create results directory
results_dir = Path("./results")
results_dir.mkdir(exist_ok=True)

# Check which models exist
cnn_exists = Path('./models/fast_food_classifier.h5').exists()
mobilenet_exists = Path('./models/mobilenet_classifier.h5').exists()

if not cnn_exists and not mobilenet_exists:
    print("❌ No trained models found!")
    exit(1)

models_info = {}

# Load CNN model if exists
if cnn_exists:
    print("\n1️⃣ Loading CNN model...")
    try:
        models_info['CNN'] = {
            'model': keras.models.load_model('./models/fast_food_classifier.h5'),
            'history': pickle.load(open('./models/training_history.pkl', 'rb')),
            'classes': json.load(open('./models/class_names.json', 'r')),
            'img_size': 224
        }
        print("   ✅ CNN model loaded")
    except Exception as e:
        print(f"   ⚠️ CNN model not available: {e}")

# Load MobileNetV2 model if exists
if mobilenet_exists:
    print("\n2️⃣ Loading MobileNetV2 model...")
    try:
        models_info['MobileNetV2'] = {
            'model': keras.models.load_model('./models/mobilenet_classifier.h5'),
            'history': pickle.load(open('./models/mobilenet_training_history.pkl', 'rb')),
            'classes': json.load(open('./models/mobilenet_class_names.json', 'r')),
            'img_size': 128
        }
        print("   ✅ MobileNetV2 model loaded")
    except Exception as e:
        print(f"   ⚠️ MobileNetV2 model not available: {e}")

if not models_info:
    print("❌ No models could be loaded!")
    exit(1)

# Plot 1: Training History Comparison
print("\n3️⃣ Creating training history comparison...")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

colors = {'CNN': '#3498db', 'MobileNetV2': '#e74c3c'}
markers = {'CNN': 'o', 'MobileNetV2': 's'}

# Accuracy comparison
for name, info in models_info.items():
    history = info['history']
    epochs = range(1, len(history['accuracy']) + 1)
    axes[0].plot(epochs, history['accuracy'], 
                label=f'{name} Train', 
                color=colors[name], 
                linestyle='-', 
                marker=markers[name],
                linewidth=2,
                markersize=6,
                alpha=0.7)
    axes[0].plot(epochs, history['val_accuracy'], 
                label=f'{name} Val', 
                color=colors[name], 
                linestyle='--', 
                marker=markers[name],
                linewidth=2,
                markersize=6)

axes[0].set_title('Model Accuracy Comparison', fontsize=16, fontweight='bold')
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Accuracy', fontsize=12)
axes[0].legend(fontsize=10, loc='lower right')
axes[0].grid(True, alpha=0.3)

# Loss comparison
for name, info in models_info.items():
    history = info['history']
    epochs = range(1, len(history['loss']) + 1)
    axes[1].plot(epochs, history['loss'], 
                label=f'{name} Train', 
                color=colors[name], 
                linestyle='-', 
                marker=markers[name],
                linewidth=2,
                markersize=6,
                alpha=0.7)
    axes[1].plot(epochs, history['val_loss'], 
                label=f'{name} Val', 
                color=colors[name], 
                linestyle='--', 
                marker=markers[name],
                linewidth=2,
                markersize=6)

axes[1].set_title('Model Loss Comparison', fontsize=16, fontweight='bold')
axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('Loss', fontsize=12)
axes[1].legend(fontsize=10, loc='upper right')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(results_dir / 'model_comparison_training.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: {results_dir / 'model_comparison_training.png'}")
plt.close()

# Plot 2: Test Accuracy Comparison
print("\n4️⃣ Evaluating models on test set...")
test_results = {}

for name, info in models_info.items():
    test_datagen = ImageDataGenerator(rescale=1./255)
    test_gen = test_datagen.flow_from_directory(
        './data/processed/test',
        target_size=(info['img_size'], info['img_size']),
        batch_size=32,
        class_mode='categorical',
        shuffle=False
    )
    
    loss, accuracy = info['model'].evaluate(test_gen, verbose=0)
    y_pred = info['model'].predict(test_gen, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = test_gen.classes
    
    test_results[name] = {
        'accuracy': accuracy,
        'loss': loss,
        'y_true': y_true,
        'y_pred': y_pred_classes,
        'classes': info['classes']
    }
    
    print(f"   {name}: {accuracy:.2%} accuracy")

# Plot 3: Side-by-side Metrics
print("\n5️⃣ Creating metrics comparison...")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Bar chart - Test Accuracy
names = list(test_results.keys())
accuracies = [test_results[name]['accuracy'] for name in names]
bar_colors = [colors[name] for name in names]

axes[0].bar(names, accuracies, color=bar_colors, alpha=0.7, edgecolor='black', linewidth=2)
axes[0].set_title('Test Accuracy Comparison', fontsize=16, fontweight='bold')
axes[0].set_ylabel('Accuracy', fontsize=12)
axes[0].set_ylim([0, 1])
axes[0].grid(True, alpha=0.3, axis='y')

for i, (name, acc) in enumerate(zip(names, accuracies)):
    axes[0].text(i, acc + 0.02, f'{acc:.2%}', 
                ha='center', fontsize=14, fontweight='bold')

# Summary metrics table
summary_data = []
for name in names:
    history = models_info[name]['history']
    test_acc = test_results[name]['accuracy']
    summary_data.append([
        name,
        f"{len(history['accuracy'])} epochs",
        f"{max(history['val_accuracy']):.2%}",
        f"{test_acc:.2%}",
        f"{models_info[name]['img_size']}x{models_info[name]['img_size']}"
    ])

axes[1].axis('tight')
axes[1].axis('off')
table = axes[1].table(cellText=summary_data,
                     colLabels=['Model', 'Epochs', 'Best Val Acc', 'Test Acc', 'Input Size'],
                     cellLoc='center',
                     loc='center',
                     colWidths=[0.25, 0.15, 0.2, 0.2, 0.2])
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.5)

# Style header
for i in range(5):
    table[(0, i)].set_facecolor('#3498db')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Style rows
for i in range(1, len(summary_data) + 1):
    for j in range(5):
        if i % 2 == 0:
            table[(i, j)].set_facecolor('#ecf0f1')
        table[(i, j)].set_edgecolor('gray')

axes[1].set_title('Model Summary', fontsize=16, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig(results_dir / 'model_comparison_metrics.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: {results_dir / 'model_comparison_metrics.png'}")
plt.close()

# Plot 4: Per-Class Accuracy Comparison
print("\n6️⃣ Creating per-class comparison...")
fig, ax = plt.subplots(figsize=(14, 8))

class_names = test_results[list(test_results.keys())[0]]['classes']
x = np.arange(len(class_names))
width = 0.35 if len(test_results) == 2 else 0.25

for i, (name, result) in enumerate(test_results.items()):
    report = classification_report(result['y_true'], result['y_pred'], 
                                   target_names=result['classes'], 
                                   output_dict=True)
    
    class_accuracies = [report[cls]['precision'] for cls in result['classes']]
    
    offset = width * (i - len(test_results)/2 + 0.5)
    bars = ax.bar(x + offset, class_accuracies, width, 
                  label=name, color=colors[name], alpha=0.7, edgecolor='black')

ax.set_xlabel('Food Classes', fontsize=12, fontweight='bold')
ax.set_ylabel('Precision', fontsize=12, fontweight='bold')
ax.set_title('Per-Class Precision Comparison', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(class_names, rotation=45, ha='right')
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3, axis='y')
ax.set_ylim([0, 1.1])

plt.tight_layout()
plt.savefig(results_dir / 'model_comparison_per_class.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: {results_dir / 'model_comparison_per_class.png'}")
plt.close()

# Print summary
print("\n" + "=" * 60)
print("📊 COMPARISON SUMMARY")
print("=" * 60)

for name, result in test_results.items():
    history = models_info[name]['history']
    print(f"\n{name}:")
    print(f"  Epochs Trained: {len(history['accuracy'])}")
    print(f"  Best Val Accuracy: {max(history['val_accuracy']):.2%}")
    print(f"  Final Val Accuracy: {history['val_accuracy'][-1]:.2%}")
    print(f"  Test Accuracy: {result['accuracy']:.2%}")
    print(f"  Input Size: {models_info[name]['img_size']}x{models_info[name]['img_size']}")

# Determine winner
best_model = max(test_results.items(), key=lambda x: x[1]['accuracy'])
print(f"\n🏆 Best Model: {best_model[0]} with {best_model[1]['accuracy']:.2%} test accuracy")

print("\n" + "=" * 60)
print("✅ ALL COMPARISON VISUALIZATIONS SAVED!")
print("=" * 60)
print(f"\n📁 Check the '{results_dir}' folder for:")
print("   1. model_comparison_training.png  - Training curves comparison")
print("   2. model_comparison_metrics.png   - Overall metrics & summary")
print("   3. model_comparison_per_class.png - Per-class performance")
print("\n💡 Open these files in Windows to view the comparisons!")
