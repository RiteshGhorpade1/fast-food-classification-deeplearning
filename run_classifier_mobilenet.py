#!/usr/bin/env python3
"""
Automated script to run the Fast Food Classifier with MobileNetV2
No user input required - uses optimal defaults
"""

from fast_food_classifier_mobilenet import FastFoodClassifierMobileNet

def main():
    print("🍔 FAST FOOD CLASSIFICATION - MOBILENETV2 (AUTOMATED) 🍟")
    print("=" * 60)
    print("Configuration:")
    print("  - Dataset: ./data/fast-food-classification-dataset")
    print("  - Model: MobileNetV2 (transfer learning)")
    print("  - Input Size: 128x128 (optimized for speed)")
    print("  - Epochs: 25 (improved training)")
    print("  - Expected Training Time: ~50-200 minutes")
    print("=" * 60)
    print()
    
    # Initialize classifier with smaller input size
    classifier = FastFoodClassifierMobileNet(
        data_path="./data/fast-food-classification-dataset",
        img_size=128  # Smaller input for faster training
    )
    
    # Run the complete pipeline
    classifier.run_complete_pipeline(epochs=25)
    
    print("\n" + "=" * 60)
    print("🎉 TRAINING COMPLETE!")
    print("=" * 60)
    print("Model saved to: ./models/mobilenet_classifier.h5")
    print("Class names: ./models/mobilenet_class_names.json")
    print("Training history: ./models/mobilenet_training_history.pkl")
    print()
    print("💡 Benefits of MobileNetV2:")
    print("  ✅ Faster training (3x speed improvement)")
    print("  ✅ Lower memory usage (4x reduction)")
    print("  ✅ Mobile-ready deployment")
    print("  ✅ Pre-trained on ImageNet (transfer learning)")

if __name__ == "__main__":
    main()
