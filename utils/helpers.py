import json
import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def save_training_history(history, filepath):
    """Save training history to file"""
    with open(filepath, 'wb') as f:
        pickle.dump(history.history, f)

def load_training_history(filepath):
    """Load training history from file"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def save_class_names(class_names, filepath):
    """Save class names to JSON file"""
    with open(filepath, 'w') as f:
        json.dump(class_names, f)

def load_class_names(filepath):
    """Load class names from JSON file"""
    with open(filepath, 'r') as f:
        return json.load(f)

def plot_sample_predictions(model, test_generator, class_names, num_samples=12):
    """Plot sample predictions with true vs predicted labels"""
    # Get a batch of test data
    x_batch, y_batch = next(test_generator)
    y_true = np.argmax(y_batch, axis=1)
    
    # Make predictions
    predictions = model.predict(x_batch)
    y_pred = np.argmax(predictions, axis=1)
    confidences = np.max(predictions, axis=1)
    
    # Plot
    fig, axes = plt.subplots(3, 4, figsize=(15, 12))
    axes = axes.ravel()
    
    for i in range(min(num_samples, len(x_batch))):
        axes[i].imshow(x_batch[i])
        true_class = class_names[y_true[i]]
        pred_class = class_names[y_pred[i]]
        confidence = confidences[i]
        
        color = 'green' if y_true[i] == y_pred[i] else 'red'
        axes[i].set_title(f'True: {true_class}\nPred: {pred_class}\nConf: {confidence:.2f}', 
                         color=color, fontsize=10)
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()