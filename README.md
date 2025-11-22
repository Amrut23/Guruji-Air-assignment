# MMWave Radar AI - Metal Detection System

A complete end-to-end solution for metal vs non-metal classification using synthetic mmWave radar data, featuring CNN and SVM classifiers, signal processing, and hidden object detection capabilities.

## 📋 Project Overview

This project implements a full pipeline for:
- **Synthetic Radar Signal Generation**: 1D range signals and 2D Range-Doppler heatmaps
- **Metal vs Non-Metal Classification**: CNN and SVM models trained on 2000+ synthetic heatmaps (1000 per class)
- **Hidden Object Detection**: Testing models on challenging scenarios with clutter and noise
- **Real-time Deployment Design**: Complete pipeline architecture for production deployment

## 🗂️ Project Structure

```
MMWave-Radar-AI/
├── radar_simulation.ipynb          # Synthetic radar signal processing
├── classification_model.ipynb      # CNN and SVM training
├── hidden_object_detection.ipynb   # Challenging scenario testing
├── deployment_design.txt           # Deployment architecture (PDF text)
├── demo_video_script.txt           # 2-minute demo script
├── PROJECT_STRUCTURE.txt           # Complete folder structure documentation
├── requirements.txt                # Python package dependencies
├── .gitignore                      # Git ignore file
├── venv/                           # Virtual environment (created after setup)
├── models/                         # Trained models (generated after training)
│   ├── cnn_model.h5               # Trained CNN model
│   ├── svm_model.pkl              # Trained SVM model
│   └── svm_scaler.pkl             # SVM feature scaler
├── dataset/                        # Generated heatmap dataset
│   ├── metal/                     # Metal heatmap samples (.npy files)
│   └── non_metal/                 # Non-metal heatmap samples (.npy files)
└── outputs/                        # Generated outputs
    ├── heatmaps/                  # Heatmap visualizations (.png)
    └── predictions/               # Model evaluation results (.png)
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- Jupyter Notebook
- Required Python packages (see below)

### Setup

1. **Clone or download this repository**

2. **Create and activate a virtual environment (Recommended):**

   **On Windows (PowerShell):**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

   **On Windows (Command Prompt):**
   ```cmd
   python -m venv venv
   venv\Scripts\activate
   ```

   **On Linux/Mac:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install required packages:**
```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install numpy matplotlib seaborn scipy scikit-learn tensorflow jupyter
```

4. **Verify installation:**
```python
import numpy as np
import tensorflow as tf
import sklearn
print("All packages installed successfully!")
```

5. **To deactivate the virtual environment when done:**
```bash
deactivate
```

## 📖 Usage

### Step 1: Generate Synthetic Radar Data

Run `radar_simulation.ipynb` to:
- Initialize `RadarSimulator` class with mmWave radar parameters (77 GHz, 4 GHz bandwidth)
- Generate synthetic radar signals for different scenarios:
  - **Empty Room**: Background noise only
  - **Metal Object**: Strong reflection at specified range (2.5m example)
  - **Cluttered Scene**: Multiple non-metal objects with weaker reflections
- Create 2000 heatmap samples (1000 metal + 1000 non-metal) for training
- Visualize 1D Range FFT and 2D Range-Doppler heatmaps
- Compare metal vs non-metal characteristics

**Expected output:**
- Dataset saved in `dataset/metal/` and `dataset/non_metal/` as `.npy` files
- Visualization plots in `outputs/heatmaps/`:
  - `empty_room.png`
  - `metal_object.png`
  - `cluttered_scene.png`
  - `metal_vs_nonmetal_comparison.png`
  - `dataset_samples.png`

### Step 2: Train Classification Models

Run `classification_model.ipynb` to:
- Load the generated dataset from `dataset/` directory
- Normalize heatmaps to [0, 1] range
- Split dataset into train/test (80/20 split, stratified)
- **Train CNN Classifier**:
  - Architecture: 3 Conv2D blocks (32, 64, 128 filters) with BatchNorm, MaxPooling, Dropout
  - Dense layers: 128 → 64 → 1 (sigmoid output)
  - Optimizer: Adam (lr=0.001)
  - Training: 50 epochs with early stopping and learning rate reduction
- **Train SVM Classifier**:
  - Flattened heatmap features (32768 dimensions)
  - RBF kernel with C=1.0, gamma='scale'
  - StandardScaler for feature normalization
- Evaluate both models with comprehensive metrics (accuracy, precision, recall, F1)
- Generate confusion matrices and classification reports

**Expected output:**
- Trained models in `models/` directory:
  - `cnn_model.h5` (TensorFlow/Keras format)
  - `svm_model.pkl` (pickle format)
  - `svm_scaler.pkl` (StandardScaler for preprocessing)
- Evaluation plots in `outputs/predictions/`:
  - `cnn_training_history.png`
  - `confusion_matrices.png`
  - `example_predictions.png`

### Step 3: Test Hidden Object Detection

Run `hidden_object_detection.ipynb` to:
- Load trained CNN and SVM models from `models/` directory
- Generate challenging test scenarios:
  - **Hidden Metal Scenarios**: Metal objects behind clutter (easy/medium/hard difficulty)
  - **Non-Metal Clutter**: Multiple clutter objects without metal
  - Total: 120 test scenarios (90 with metal, 30 without)
- Apply preprocessing techniques:
  - Background subtraction (median-based)
  - Median filtering (3x3 kernel)
  - Gaussian smoothing (sigma=0.5)
  - Adaptive thresholding
  - Combined preprocessing pipeline
- Test models on challenging scenarios with and without preprocessing
- Analyze success and failure cases with visualizations
- Generate performance recommendations

**Expected output:**
- Performance comparison tables (with/without preprocessing)
- Error analysis visualizations in `outputs/predictions/`:
  - `preprocessing_comparison.png`
  - `cnn_error_analysis.png`
  - `svm_error_analysis.png`
  - `challenging_scenarios_confusion.png`
- Detailed recommendations and conclusions printed in notebook

## 🔧 Pipeline Overview

### Signal Processing Pipeline

```
Raw ADC → Range FFT → Doppler FFT → Heatmap → Preprocessing → Model → Decision
```

**Detailed Steps:**

1. **FMCW Chirp Generation**: Generate linear frequency-modulated continuous wave signal
   - Carrier frequency: 77 GHz
   - Bandwidth: 4 GHz
   - Chirp duration: 50 microseconds
   - 256 samples per chirp, 128 chirps per frame

2. **Range FFT**: 1D FFT along range dimension
   - Apply Hann/Hamming windowing to reduce spectral leakage
   - Compute FFT for each chirp
   - Output: Range spectrum (256 range bins)

3. **Doppler FFT**: 2D FFT along Doppler dimension
   - Apply Doppler windowing across chirps
   - Compute FFT along chirp dimension
   - FFT shift to center zero velocity
   - Output: 2D Range-Doppler map (128 x 256)

4. **Heatmap Generation**: 
   - Compute magnitude: |Range-Doppler FFT|
   - Normalize to [0, 1] range
   - Output: Normalized heatmap ready for ML model

5. **Preprocessing** (for challenging scenarios):
   - Background subtraction (remove static clutter)
   - Median filtering (reduce impulse noise)
   - Gaussian smoothing (improve signal continuity)
   - Adaptive thresholding (highlight strong reflections)

6. **Model Inference**: 
   - CNN: Direct heatmap input (128, 256, 1)
   - SVM: Flattened and standardized features (32768 dims)
   - Output: Binary classification probability [0, 1]

7. **Decision**: 
   - Threshold at 0.5 for binary classification
   - Output: Metal (1) or Non-Metal (0) with confidence score

### Model Architectures

**CNN Model (TensorFlow/Keras):**
- **Input Shape**: (128, 256, 1) - Range-Doppler heatmap
- **Architecture**:
  - Reshape layer to add channel dimension
  - Conv Block 1: Conv2D(32, 3x3) → BatchNorm → MaxPool(2x2) → Dropout(0.25)
  - Conv Block 2: Conv2D(64, 3x3) → BatchNorm → MaxPool(2x2) → Dropout(0.25)
  - Conv Block 3: Conv2D(128, 3x3) → BatchNorm → MaxPool(2x2) → Dropout(0.25)
  - Flatten → Dense(128) → BatchNorm → Dropout(0.5)
  - Dense(64) → Dropout(0.5) → Dense(1, sigmoid)
- **Optimizer**: Adam (learning_rate=0.001)
- **Loss**: Binary crossentropy
- **Training**: 50 epochs with early stopping (patience=10) and LR reduction
- **Output**: Binary classification probability [0, 1]
- **Accuracy**: >85% on test set

**SVM Model (scikit-learn):**
- **Input**: Flattened heatmap (32768 features = 128 × 256)
- **Preprocessing**: StandardScaler (mean=0, std=1)
- **Kernel**: RBF (Radial Basis Function)
- **Parameters**: C=1.0, gamma='scale', probability=True
- **Output**: Binary class (0/1) + probability estimates
- **Accuracy**: >85% on test set

## 📊 Key Features

### Radar Simulation
- **FMCW Chirp Generation**: Linear frequency-modulated continuous wave signals
- **AWGN Noise Modeling**: Additive white Gaussian noise with configurable power
- **Multipath Interference**: Simplified single-bounce multipath simulation
- **Multiple Scenarios**: 
  - Empty room (noise only)
  - Metal object (strong reflection, amplitude 0.6-1.0)
  - Cluttered scene (multiple non-metal objects, amplitude 0.15-0.4)
- **Windowing**: Hann/Hamming windows for range and Doppler dimensions
- **Automated Dataset Generation**: 2000 synthetic heatmaps (1000 per class) with random parameters

### Classification
- **Dual Model Approach**: CNN (deep learning) + SVM (traditional ML) for comparison
- **Comprehensive Evaluation Metrics**: 
  - Accuracy, Precision, Recall, F1-score
  - Confusion matrices
  - Classification reports
- **Model Comparison**: Side-by-side performance analysis
- **Example Predictions**: Visualizations showing correct and incorrect classifications
- **Model Persistence**: Saved models for inference and deployment

### Hidden Object Detection
- **Challenging Scenarios**: 
  - Hidden metal behind clutter (easy/medium/hard difficulty levels)
  - Heavy Gaussian noise (up to 5% noise power)
  - Multipath interference enabled
  - Random clutter points (5-15 points per scenario)
- **Preprocessing Pipeline**: 
  - Background subtraction (median-based)
  - Median filtering (3x3 kernel)
  - Gaussian smoothing (sigma=0.5-1.0)
  - Adaptive thresholding (percentile-based)
  - Combined preprocessing method
- **Performance Analysis**: 
  - Comparison with/without preprocessing
  - Accuracy metrics on challenging scenarios
  - Success and failure case visualizations
- **Error Analysis**: Detailed breakdown of model failures with heatmap examples

## 📈 Performance Metrics

On synthetic test dataset:
- **CNN Accuracy**: >85%
- **SVM Accuracy**: >85%
- **Precision/Recall**: Balanced for both classes
- **Challenging Scenarios**: >80% with preprocessing

## 🎯 Example Results

### Scenario 1: Empty Room
- Low noise floor
- No significant reflections
- Correctly classified as non-metal

### Scenario 2: Metal Object
- Strong reflection peak at target range
- High confidence metal detection
- Clear distinction from clutter

### Scenario 3: Cluttered Scene
- Multiple weak reflections
- Correctly identified as non-metal
- Preprocessing improves performance

## 🔬 Technical Details

### Radar Parameters
- Carrier Frequency: 77 GHz
- Bandwidth: 4 GHz
- Range Resolution: ~3.75 cm
- Samples per Chirp: 256
- Chirps per Frame: 128

### Preprocessing Methods
- **Background Subtraction**: Removes static clutter
- **Median Filtering**: Reduces impulse noise
- **Gaussian Smoothing**: Improves signal continuity
- **Adaptive Thresholding**: Highlights strong reflections

## 🚧 Limitations

1. **Synthetic Dataset**: Trained on simulated data, may not generalize perfectly to real radar
2. **Domain Gap**: Real hardware may have different characteristics
3. **Clutter Sensitivity**: Performance degrades with heavy clutter
4. **Material Ambiguity**: Some non-metals reflect strongly (water, wet surfaces)

## 🔮 Future Improvements

- Real-world calibration with actual mmWave radar hardware
- Domain adaptation techniques
- CFAR (Constant False Alarm Rate) integration
- Multi-frame temporal filtering
- Ensemble model improvements
- Edge deployment optimization

## 📝 Deployment

See `deployment_design.txt` for complete real-time deployment architecture, including:
- Pipeline stages and timing
- Preprocessing details
- Model inference optimization
- System limitations and improvements

## 🎥 Demo

See `demo_video_script.txt` for a 2-minute demonstration script covering:
- Introduction and overview
- Radar simulation explanation
- Model predictions
- Hidden object detection
- Conclusions

## 📚 Key Files Reference

- **`radar_simulation.ipynb`**: Complete synthetic radar signal processing implementation
- **`classification_model.ipynb`**: CNN and SVM training with evaluation
- **`hidden_object_detection.ipynb`**: Challenging scenario testing and analysis
- **`deployment_design.txt`**: Real-time deployment architecture documentation
- **`demo_video_script.txt`**: 2-minute demonstration script (280 words)
- **`PROJECT_STRUCTURE.txt`**: Detailed folder structure and execution order
- **`requirements.txt`**: Python package dependencies with versions

## 📚 Technical References

- FMCW Radar Signal Processing
- Range-Doppler Processing
- CNN for Image Classification (TensorFlow/Keras)
- SVM for Binary Classification (scikit-learn)
- Radar Clutter Modeling
- Constant False Alarm Rate (CFAR) Detection

## 👤 Author

MMWave Radar AI Project - Full Pipeline Automation

## 📄 License

This project is created for educational and research purposes.

## ⚠️ Important Notes

1. **Virtual Environment**: Always activate the virtual environment before running notebooks:
   ```powershell
   .\venv\Scripts\Activate.ps1  # Windows PowerShell
   ```

2. **Execution Order**: Run notebooks in sequence:
   1. `radar_simulation.ipynb` (generates dataset)
   2. `classification_model.ipynb` (trains models)
   3. `hidden_object_detection.ipynb` (tests on challenging scenarios)

3. **Dataset Generation**: The dataset is generated automatically when running `radar_simulation.ipynb`. Ensure you have write permissions in the `dataset/` directory.

4. **Model Files**: Trained models are saved after running `classification_model.ipynb`. The `hidden_object_detection.ipynb` notebook requires these model files to be present.

5. **Synthetic Data**: This system is designed for synthetic data. For production deployment with real mmWave radar hardware, additional calibration and domain adaptation are required.

---

**Project Status**: ✅ Complete - All notebooks are executable and ready to run

This is the github repo link - https://github.com/Amrut23/Guruji-Air-assignment 
This is the demo video link - https://drive.google.com/file/d/1koN7hgza-wL4z5vIcoCYujEaMYgqQIa5/view?usp=sharing 

