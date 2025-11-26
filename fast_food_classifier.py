# fast_food_classifier.py
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import shutil
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout, 
    BatchNormalization, GlobalAveragePooling2D
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import EfficientNetB0

from utils.helpers import save_training_history, save_class_names, plot_sample_predictions

print("✅ All imports successful!")
print(f"✅ TensorFlow version: {tf.__version__}")

class FastFoodClassifier:
    def __init__(self, data_path="./data/fast-food-classification-dataset"):
        self.data_path = Path(data_path)
        self.data_dir = None
        self.class_names = []
        self.model = None
        self.history = None
        self.train_gen = None
        self.val_gen = None
        self.test_gen = None
        
        # Create directories
        Path("./models").mkdir(exist_ok=True)
        Path("./data/processed").mkdir(parents=True, exist_ok=True)
        
    def explore_dataset(self):
        """Step 1: Explore and understand the dataset"""
        print("=" * 60)
        print("STEP 1: DATASET EXPLORATION")
        print("=" * 60)
        
        if not self.data_path.exists():
            raise FileNotFoundError(f"❌ Dataset not found at: {self.data_path}")
        
        # Find the main data directory
        for item in self.data_path.iterdir():
            if item.is_dir():
                subdirs = [sub for sub in item.iterdir() if sub.is_dir()]
                if subdirs:
                    self.data_dir = item
                    break
        
        if self.data_dir is None:
            self.data_dir = self.data_path
        
        print(f"📁 Data directory: {self.data_dir}")
        
        # Get class names
        self.class_names = sorted([
            d.name for d in self.data_dir.iterdir() 
            if d.is_dir() and not d.name.startswith('.')
        ])
        
        print(f"🎯 Found {len(self.class_names)} classes: {self.class_names}")
        
        # Count images per class
        print("\n📊 Image count per class:")
        self.class_counts = {}
        for class_name in self.class_names:
            class_path = self.data_dir / class_name
            images = [
                f for f in class_path.iterdir() 
                if f.suffix.lower() in ['.png', '.jpg', '.jpeg']
            ]
            self.class_counts[class_name] = len(images)
            print(f"   {class_name}: {len(images)} images")
        
        total_images = sum(self.class_counts.values())
        print(f"\n📈 Total images: {total_images}")
        
        return self.data_dir, self.class_names
    
    def visualize_samples(self, num_samples=5):
        """Step 2: Visualize sample images from each class"""
        print("\n" + "=" * 60)
        print("STEP 2: DATA VISUALIZATION")
        print("=" * 60)
        
        fig, axes = plt.subplots(
            len(self.class_names), num_samples, 
            figsize=(15, 3 * len(self.class_names))
        )
        
        if len(self.class_names) == 1:
            axes = [axes]
        
        for i, class_name in enumerate(self.class_names):
            class_path = self.data_dir / class_name
            images = [
                f for f in class_path.iterdir() 
                if f.suffix.lower() in ['.png', '.jpg', '.jpeg']
            ][:num_samples]
            
            for j, img_path in enumerate(images):
                img = cv2.imread(str(img_path))
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    if len(self.class_names) > 1:
                        axes[i, j].imshow(img)
                        axes[i, j].set_title(f'{class_name}', fontsize=12)
                        axes[i, j].axis('off')
                    else:
                        axes[j].imshow(img)
                        axes[j].set_title(f'{class_name}', fontsize=12)
                        axes[j].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def create_data_split(self, test_size=0.15, val_size=0.15):
        """Step 3: Create train/validation/test split"""
        print("\n" + "=" * 60)
        print("STEP 3: DATA SPLITTING")
        print("=" * 60)
        
        # Create directories
        self.train_dir = Path("./data/processed/train")
        self.val_dir = Path("./data/processed/val")
        self.test_dir = Path("./data/processed/test")
        
        # Clean existing
        for dir_path in [self.train_dir, self.val_dir, self.test_dir]:
            if dir_path.exists():
                shutil.rmtree(dir_path)
            for class_name in self.class_names:
                (dir_path / class_name).mkdir(parents=True, exist_ok=True)
        
        print("📂 Splitting data...")
        for class_name in self.class_names:
            class_path = self.data_dir / class_name
            images = [
                f for f in class_path.iterdir() 
                if f.suffix.lower() in ['.png', '.jpg', '.jpeg']
            ]
            
            # Train/Val/Test split
            train_imgs, temp_imgs = train_test_split(
                images, test_size=(val_size + test_size), random_state=42
            )
            val_imgs, test_imgs = train_test_split(
                temp_imgs, 
                test_size=test_size/(val_size + test_size), 
                random_state=42
            )
            
            # Copy images
            for img in train_imgs:
                shutil.copy2(img, self.train_dir / class_name / img.name)
            for img in val_imgs:
                shutil.copy2(img, self.val_dir / class_name / img.name)
            for img in test_imgs:
                shutil.copy2(img, self.test_dir / class_name / img.name)
            
            print(f"   {class_name}: {len(train_imgs)} train, {len(val_imgs)} val, {len(test_imgs)} test")
    
    def create_data_generators(self, img_size=(224, 224), batch_size=32):
        """Step 4: Create data generators with augmentation"""
        print("\n" + "=" * 60)
        print("STEP 4: DATA GENERATORS")
        print("=" * 60)
        
        # Training data with augmentation
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            brightness_range=[0.8, 1.2],
            shear_range=0.1,
            fill_mode='nearest'
        )
        
        # Validation/Test data (only rescaling)
        test_datagen = ImageDataGenerator(rescale=1./255)
        
        # Create generators
        self.train_gen = train_datagen.flow_from_directory(
            self.train_dir,
            target_size=img_size,
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=True,
            seed=42
        )
        
        self.val_gen = test_datagen.flow_from_directory(
            self.val_dir,
            target_size=img_size,
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        self.test_gen = test_datagen.flow_from_directory(
            self.test_dir,
            target_size=img_size,
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        print(f"✅ Training samples: {self.train_gen.samples}")
        print(f"✅ Validation samples: {self.val_gen.samples}")
        print(f"✅ Test samples: {self.test_gen.samples}")
        print(f"✅ Classes: {list(self.train_gen.class_indices.keys())}")
        
        return self.train_gen, self.val_gen, self.test_gen
    
    def build_cnn_model(self, input_shape=(224, 224, 3)):
        """Build a custom CNN model"""
        print("\n🏗️ Building Custom CNN Model...")
        
        self.model = Sequential([
            # Block 1
            Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
            BatchNormalization(),
            Conv2D(32, (3, 3), activation='relu', padding='same'),
            MaxPooling2D(2, 2),
            Dropout(0.25),
            
            # Block 2
            Conv2D(64, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            Conv2D(64, (3, 3), activation='relu', padding='same'),
            MaxPooling2D(2, 2),
            Dropout(0.25),
            
            # Block 3
            Conv2D(128, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            Conv2D(128, (3, 3), activation='relu', padding='same'),
            MaxPooling2D(2, 2),
            Dropout(0.25),
            
            # Block 4
            Conv2D(256, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling2D(2, 2),
            Dropout(0.25),
            
            # Classifier
            Flatten(),
            Dense(512, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(len(self.class_names), activation='softmax')
        ])
        
        return self.model
    
    def build_efficientnet_model(self, input_shape=(224, 224, 3)):
        """Build EfficientNet model with transfer learning"""
        print("\n🏗️ Building EfficientNet Model...")
        
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )
        
        # Freeze base model
        base_model.trainable = False
        
        self.model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dense(512, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(len(self.class_names), activation='softmax')
        ])
        
        return self.model
    
    def compile_model(self, model_type='cnn', learning_rate=0.001):
        """Compile the model"""
        print(f"\n🔧 Compiling {model_type.upper()} model...")
        
        if model_type.lower() == 'efficientnet':
            learning_rate = 0.0001  # Lower LR for transfer learning
        
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("✅ Model compiled successfully!")
        print(f"📝 Model summary:")
        self.model.summary()
    
    def train_model(self, epochs=30):
        """Step 5: Train the model"""
        print("\n" + "=" * 60)
        print("STEP 5: MODEL TRAINING")
        print("=" * 60)
        
        # Callbacks
        callbacks = [
            ReduceLROnPlateau(
                monitor='val_accuracy',
                factor=0.2,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            EarlyStopping(
                monitor='val_accuracy',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                './models/best_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        print("🚀 Starting training...")
        self.history = self.model.fit(
            self.train_gen,
            epochs=epochs,
            validation_data=self.val_gen,
            callbacks=callbacks,
            verbose=1
        )
        
        print("✅ Training completed!")
        return self.history
    
    def evaluate_model(self):
        """Step 6: Evaluate the model"""
        print("\n" + "=" * 60)
        print("STEP 6: MODEL EVALUATION")
        print("=" * 60)
        
        # Evaluate on test set
        test_loss, test_accuracy = self.model.evaluate(self.test_gen, verbose=0)
        print(f"📊 Test Accuracy: {test_accuracy:.4f}")
        print(f"📊 Test Loss: {test_loss:.4f}")
        
        # Predictions
        y_pred = self.model.predict(self.test_gen)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true = self.test_gen.classes
        
        # Classification report
        print("\n📈 Classification Report:")
        target_names = list(self.test_gen.class_indices.keys())
        print(classification_report(y_true, y_pred_classes, target_names=target_names))
        
        # Confusion matrix
        self.plot_confusion_matrix(y_true, y_pred_classes, target_names)
        
        return test_accuracy
    
    def plot_confusion_matrix(self, y_true, y_pred, class_names):
        """Plot confusion matrix"""
        plt.figure(figsize=(10, 8))
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names,
                   yticklabels=class_names)
        plt.title('Confusion Matrix', fontsize=16)
        plt.xlabel('Predicted', fontsize=12)
        plt.ylabel('Actual', fontsize=12)
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available!")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy', linewidth=2)
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        ax1.set_title('Model Accuracy', fontsize=14)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Loss
        ax2.plot(self.history.history['loss'], label='Training Loss', linewidth=2)
        ax2.plot(self.history.history['val_loss'], label='Validation Loss', linewidth=2)
        ax2.set_title('Model Loss', fontsize=14)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def predict_image(self, image_path):
        """Predict class for a single image"""
        if self.model is None:
            print("❌ Model not trained yet!")
            return
        
        # Load and preprocess image
        img = keras.preprocessing.image.load_img(image_path, target_size=(224, 224))
        img_array = keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0
        
        # Make prediction
        predictions = self.model.predict(img_array)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        predicted_class = self.class_names[predicted_class_idx]
        
        # Display results
        plt.figure(figsize=(8, 6))
        plt.imshow(img)
        plt.title(f'Predicted: {predicted_class}\nConfidence: {confidence:.4f}', fontsize=14)
        plt.axis('off')
        plt.show()
        
        # Print probabilities
        print("🎯 Prediction Probabilities:")
        for i, class_name in enumerate(self.class_names):
            print(f"   {class_name}: {predictions[0][i]:.4f}")
        
        return predicted_class, confidence
    
    def save_model(self, filepath='./models/fast_food_classifier.h5'):
        """Save the trained model and metadata"""
        self.model.save(filepath)
        save_class_names(self.class_names, './models/class_names.json')
        
        if self.history:
            save_training_history(self.history, './models/training_history.pkl')
        
        print(f"✅ Model saved as {filepath}")
        print("✅ Class names saved as class_names.json")
        print("✅ Training history saved")
    
    def run_complete_pipeline(self, model_type='cnn', epochs=30):
        """Run the complete pipeline from start to end"""
        try:
            # Step 1: Explore dataset
            self.explore_dataset()
            
            # Step 2: Visualize samples
            self.visualize_samples()
            
            # Step 3: Create data split
            self.create_data_split()
            
            # Step 4: Create data generators
            self.create_data_generators()
            
            # Step 5: Build and compile model
            if model_type.lower() == 'efficientnet':
                self.build_efficientnet_model()
            else:
                self.build_cnn_model()
            
            self.compile_model(model_type)
            
            # Step 6: Train model
            self.train_model(epochs=epochs)
            
            # Step 7: Evaluate model
            accuracy = self.evaluate_model()
            
            # Step 8: Plot training history
            self.plot_training_history()
            
            # Step 9: Save model
            self.save_model()
            
            # Step 10: Show sample predictions
            print("\n" + "=" * 60)
            print("SAMPLE PREDICTIONS")
            print("=" * 60)
            plot_sample_predictions(self.model, self.test_gen, self.class_names)
            
            print(f"\n🎉 PIPELINE COMPLETED! Final Test Accuracy: {accuracy:.4f}")
            
        except Exception as e:
            print(f"❌ Error in pipeline: {e}")
            raise

def main():
    """Main function"""
    print("🍔 FAST FOOD CLASSIFICATION PIPELINE 🍟")
    print("=" * 50)
    
    # Get user input
    data_path = input("Enter dataset path [default: ./data/fast-food-classification-dataset]: ").strip()
    if not data_path:
        data_path = "./data/fast-food-classification-dataset"
    
    print("\nChoose model architecture:")
    print("1. Custom CNN (Faster training)")
    print("2. EfficientNet (Better accuracy, transfer learning)")
    model_choice = input("Enter choice (1 or 2) [default: 1]: ").strip()
    
    if model_choice == "2":
        model_type = "efficientnet"
    else:
        model_type = "cnn"
    
    epochs = input("Enter number of epochs [default: 30]: ").strip()
    epochs = int(epochs) if epochs else 30
    
    # Initialize and run pipeline
    classifier = FastFoodClassifier(data_path)
    classifier.run_complete_pipeline(model_type=model_type, epochs=epochs)
    
    # Option to test with custom image
    test_image = input("\nEnter path to test image (or press Enter to skip): ").strip()
    if test_image and os.path.exists(test_image):
        classifier.predict_image(test_image)

if __name__ == "__main__":
    main()