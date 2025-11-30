# Fast Food Classification - Setup Instructions

## Folder Structure:
 
```
fast-food-classification/
│
├── data/
│   └── fast-food-classification-dataset/  # Your dataset here
├── models/                                 # Saved models
├── results/                                # Training results and visualizations
├── utils/
│   └── helpers.py
├── requirements.txt
├── fast_food_classifier.py
├── fast_food_classifier_mobilenet.py
├── run_classifier_mobilenet.py
├── visualize_results.py
└── compare_models.py
```

## Setup Instructions

### NOTES

1) **Extract and place the fast food dataset** under "data" folder inside of main project folder (my main project folder's name is fast-food-classification)

2) **Download helpers.py** from github repo and place it under utils folder

3) **Download requirements.txt** from github repo and place it inside the main project folder.

4) **Download fast_food_classifier.py** from github repo and place it inside the main project folder.

5) **Download fast_food_classifier_mobilenet.py** from github repo and place it inside the main project folder.

6) **Download run_classifier_mobilenet.py** from github repo and place it inside the main project folder.

7) **Download visualize_results.py** from github repo and place it inside the main project folder.

8) **Download compare_models.py** from github repo and place it inside the main project folder.

9) **Open the main project folder** in VSCode once all the files & datasets are downloaded and placed in proper location as mentioned above.

10) **Create and activate virtual environment**. Below is the code:

```bash
python -m venv fastfood_env
fastfood_env\Scripts\activate  # On Windows
```

11) **Install the requirements** from requirements text file. Below is the code:

```bash
pip install -r requirements.txt
```

## Running the Models

### Option 1: Train CNN Model (Original)

Once the virtual env is activated, run the fast_food_classifier.py code using below code:

```bash
python fast_food_classifier.py
```

**Training Time:** ~10-15 minutes for 10 epochs  
**Input Size:** 224×224 pixels  
**Model Type:** Custom CNN from scratch

---

### Option 2: Train MobileNetV2 Model (Transfer Learning - Recommended)

Run the MobileNetV2 classifier with optimized settings:

```bash
python run_classifier_mobilenet.py
```

**Training Time:** ~20-30 minutes for 25 epochs  
**Input Size:** 128×128 pixels (optimized for speed)  
**Model Type:** MobileNetV2 with transfer learning  
**Benefits:**
- 3× faster training
- 4× lower memory usage
- Mobile-ready deployment
- Pre-trained on ImageNet

---

### Option 3: Visualize Training Results

After training any model, generate visualization charts:

```bash
python visualize_results.py
```

**Generates 4 PNG files in results/ folder:**
- `training_history.png` - Training/validation curves
- `confusion_matrix.png` - Model confusion matrix
- `sample_predictions.png` - 24 sample predictions with labels
- `per_class_metrics.png` - Per-class performance metrics

---

### Option 4: Compare CNN vs MobileNetV2 Models

After training both models, compare their performance:

```bash
python compare_models.py
```

**Generates 3 comparison PNG files in results/ folder:**
- `model_comparison_training.png` - Side-by-side training curves
- `model_comparison_metrics.png` - Overall metrics & summary table
- `model_comparison_per_class.png` - Per-class precision comparison

**Note:** Both models must be trained before running comparison.

---

## WSL (Windows Subsystem for Linux) Alternative

If Python is not available on Windows, use WSL:

```bash
# Create virtual environment in WSL
wsl bash -c 'cd /mnt/c/Users/hp/fast-food-classification && python3 -m venv fastfood_env'

# Activate and install packages
wsl bash -c 'cd /mnt/c/Users/hp/fast-food-classification && source fastfood_env/bin/activate && pip install -r requirements.txt'

# Run MobileNetV2 training
wsl bash -c 'cd /mnt/c/Users/hp/fast-food-classification && source fastfood_env/bin/activate && python run_classifier_mobilenet.py'

# Generate visualizations
wsl bash -c 'cd /mnt/c/Users/hp/fast-food-classification && source fastfood_env/bin/activate && python visualize_results.py'

# Compare models
wsl bash -c 'cd /mnt/c/Users/hp/fast-food-classification && source fastfood_env/bin/activate && python compare_models.py'
```

---

## Dataset Information

**Classes (10 total):**
- Baked Potato
- Burger
- Crispy Chicken
- Donut
- Fries
- Hot Dog
- Pizza
- Sandwich
- Taco
- Taquito

**Split:**
- Training: 1050 images (70%)
- Validation: 225 images (15%)
- Test: 225 images (15%)

---

## Expected Results

### MobileNetV2 (25 epochs):
- Test Accuracy: ~73-75%
- Best Validation Accuracy: ~81-83%
- Training Time: ~20-30 minutes

### CNN Model (10 epochs):
- Test Accuracy: ~65-70% (estimated)
- Training Time: ~10-15 minutes

---

## Troubleshooting

1. **Python not found on Windows:** Use WSL commands above
2. **GPU not detected:** Models will run on CPU (slower but functional)
3. **Memory errors:** Reduce batch size in the classifier files
4. **Import errors:** Ensure all packages installed via requirements.txt
5. **Dataset not found:** Verify dataset path in data/fast-food-classification-dataset/

---

## File Descriptions

- **fast_food_classifier.py** - Original CNN and EfficientNetB0 implementations
- **fast_food_classifier_mobilenet.py** - MobileNetV2 transfer learning (524 lines)
- **run_classifier_mobilenet.py** - Automated runner for MobileNetV2 training
- **visualize_results.py** - Generate PNG charts from trained models
- **compare_models.py** - Side-by-side model comparison tool
- **utils/helpers.py** - Helper functions for saving/loading data
- **requirements.txt** - All Python dependencies

---

## Output Files

After training, check these folders:

- **models/** - Saved model files (.h5), training history, class names
- **results/** - Visualization PNG files and comparison charts
- **data/processed/** - Train/validation/test split (auto-generated)
