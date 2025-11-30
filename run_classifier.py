#!/usr/bin/env python3
"""
Automated script to run the Fast Food Classifier
No user input required - uses optimal defaults
"""

from fast_food_classifier import FastFoodClassifier

def main():
    print("🍔 FAST FOOD CLASSIFICATION - AUTOMATED RUN 🍟")
    print("=" * 60)
    print("Configuration:")
    print("  - Dataset: ./data/fast-food-classification-dataset")
    print("  - Model: Custom CNN (faster training)")
    print("  - Epochs: 10 (quick training)")
    print("=" * 60)
    print()
    
    # Initialize classifier
    classifier = FastFoodClassifier(data_path="./data/fast-food-classification-dataset")
    
    # Run the complete pipeline
    classifier.run_complete_pipeline(model_type='cnn', epochs=10)
    
    print("\n" + "=" * 60)
    print("🎉 TRAINING COMPLETE!")
    print("=" * 60)
    print("Model saved to: ./models/fast_food_classifier.h5")
    print("Class names: ./models/class_names.json")
    print("Training history: ./models/training_history.pkl")

if __name__ == "__main__":
    main()
