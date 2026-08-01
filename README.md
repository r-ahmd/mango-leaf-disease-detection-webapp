# Mango Leaf Disease Detection

A web application for detecting diseases in mango leaves using deep learning.

## Features

- Upload mango leaf images for disease detection
- Identifies 8 different diseases/conditions:
  - Anthracnose
  - Bacterial Canker
  - Cutting Weevil
  - Die Back
  - Gall Midge
  - Healthy
  - Powdery Mildew
  - Sooty Mould
- Severity analysis (Mild, Moderate, Severe)
- Treatment recommendations
- Sample images for quick testing

## Quick Start

### Prerequisites

- Python 3.12 or higher
- pip package manager

### Installation

1. Clone or download this project

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Ensure you have the trained model in `model/mango_model.keras`

### Running the App

```bash
python app.py
```
Or try
```
run.sh
```

Open your browser and go to: http://localhost:5000
You can just run the run.sh file as a program to deploy the project

## How It Works

1. **Image Upload**: Upload a mango leaf image via drag-drop or file selector
2. **AI Analysis**: The EfficientNetB0 model analyzes the image
3. **Disease Detection**: Identifies the disease class with confidence score
4. **Severity Assessment**: Calculates infection percentage using color analysis
5. **Recommendations**: Provides treatment options based on disease and severity

## Project Structure

```
mango-disease-detection/
├── app.py              # Flask web server
├── prediction.py       # ML model and prediction logic
├── model/
│   └── mango_model.keras   # Trained model
├── static/
│   ├── style.css       # Styling
│   └── samples/        # Sample images
├── templates/
│   └── index.html      # Web interface
├── samples/            # Sample images (backup)
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

## Testing

Run the test suite:
```bash
python -m pytest -v
```

## Model Training

The model was trained using TensorFlow/Keras with EfficientNetB0 architecture on a mango leaf disease dataset. Training was performed on Kaggle with GPU acceleration.

## License

This project is for educational purposes.
