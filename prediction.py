import tensorflow as tf
import numpy as np
import cv2
import os

# Disease recommendations dictionary
RECOMMENDATIONS = {
    "Anthracnose": {
        "Mild": {"recovery": "Very High", "medicine": ["Copper Fungicide", "Neem Oil"]},
        "Moderate": {"recovery": "High", "medicine": ["Mancozeb", "Copper Oxychloride"]},
        "Severe": {"recovery": "Medium", "medicine": ["Propiconazole", "Remove infected leaves", "Destroy infected plant debris"]}
    },
    "Bacterial Canker": {
        "Mild": {"recovery": "High", "medicine": ["Copper Hydroxide Spray", "Neem Oil"]},
        "Moderate": {"recovery": "Medium", "medicine": ["Streptocycline", "Copper Oxychloride"]},
        "Severe": {"recovery": "Low", "medicine": ["Prune infected branches", "Apply Bordeaux Mixture", "Avoid overhead irrigation"]}
    },
    "Cutting Weevil": {
        "Mild": {"recovery": "Very High", "medicine": ["Neem Oil Spray", "Manual insect removal"]},
        "Moderate": {"recovery": "High", "medicine": ["Imidacloprid", "Lambda-Cyhalothrin"]},
        "Severe": {"recovery": "Medium", "medicine": ["Systemic Insecticide", "Destroy infected leaves", "Field sanitation"]}
    },
    "Die Back": {
        "Mild": {"recovery": "High", "medicine": ["Copper Oxychloride", "Prune affected twigs"]},
        "Moderate": {"recovery": "Medium", "medicine": ["Carbendazim", "Thiophanate Methyl"]},
        "Severe": {"recovery": "Low", "medicine": ["Remove severely infected branches", "Apply systemic fungicide", "Improve drainage"]}
    },
    "Gall Midge": {
        "Mild": {"recovery": "Very High", "medicine": ["Neem Extract Spray", "Yellow sticky traps"]},
        "Moderate": {"recovery": "High", "medicine": ["Dimethoate", "Malathion"]},
        "Severe": {"recovery": "Medium", "medicine": ["Systemic insecticide", "Destroy affected leaves", "Regular field monitoring"]}
    },
    "Healthy": {
        "Healthy": {"recovery": "Healthy Plant", "medicine": ["No treatment needed", "Maintain regular watering", "Use balanced fertilizer"]}
    },
    "Powdery Mildew": {
        "Mild": {"recovery": "Very High", "medicine": ["Sulfur Spray", "Neem Oil"]},
        "Moderate": {"recovery": "High", "medicine": ["Myclobutanil", "Wettable Sulfur"]},
        "Severe": {"recovery": "Medium", "medicine": ["Systemic Fungicide", "Remove infected leaves", "Improve air circulation"]}
    },
    "Sooty Mould": {
        "Mild": {"recovery": "Very High", "medicine": ["Wash leaves with water", "Neem Oil Spray"]},
        "Moderate": {"recovery": "High", "medicine": ["Copper Fungicide", "Control aphids and mealybugs"]},
        "Severe": {"recovery": "Medium", "medicine": ["Systemic insecticide", "Prune heavily affected leaves", "Use horticultural oil"]}
    }
}

# Default class names (used if class_names.txt not found)
DEFAULT_CLASS_NAMES = ['Anthracnose', 'Bacterial Canker', 'Cutting Weevil', 'Die Back',
               'Gall Midge', 'Healthy', 'Powdery Mildew', 'Sooty Mould']

def load_class_names():
    """Load class names from class_names.txt file"""
    class_names_path = os.path.join(os.path.dirname(__file__), "model", "class_names.txt")

    if os.path.exists(class_names_path):
        with open(class_names_path, 'r') as f:
            class_names = [line.strip() for line in f.readlines() if line.strip()]
        print(f"Loaded class names from file: {class_names}")
        return class_names
    else:
        print(f"Warning: class_names.txt not found, using default class names")
        return DEFAULT_CLASS_NAMES

# Load class names at module level
CLASS_NAMES = load_class_names()

def load_model():
    """Load the trained Keras model"""
    model_path = os.path.join(os.path.dirname(__file__), "model", "mango_model.keras")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found at {model_path}. "
            "Please download the trained model from Kaggle or train it locally."
        )
    return tf.keras.models.load_model(model_path)

def get_severity(percent):
    """Determine severity level based on infection percentage"""
    if percent == 0:
        return "Healthy"
    elif percent <= 20:
        return "Mild"
    elif percent <= 50:
        return "Moderate"
    else:
        return "Severe"

def analyze_infection(image_path):
    """Analyze infection percentage using OpenCV HSV color detection"""
    image_cv = cv2.imread(image_path)
    if image_cv is None:
        return 0
    image_cv = cv2.resize(image_cv, (300, 300))
    hsv = cv2.cvtColor(image_cv, cv2.COLOR_BGR2HSV)

    # Green leaf detection
    lower_green = np.array([25, 40, 40])
    upper_green = np.array([90, 255, 255])
    leaf_mask = cv2.inRange(hsv, lower_green, upper_green)

    # Disease detection (brown/yellow areas)
    lower = np.array([5, 50, 20])
    upper = np.array([35, 255, 255])
    disease_mask = cv2.inRange(hsv, lower, upper)

    leaf_pixels = np.sum(leaf_mask > 0)
    disease_pixels = np.sum(disease_mask > 0)

    infection_percentage = round(
        min((disease_pixels / leaf_pixels) * 100, 100), 2
    ) if leaf_pixels != 0 else 0

    return infection_percentage

def predict_disease(image_path, model=None):
    """Predict disease from image and return full results"""
    if model is None:
        model = load_model()

    # Load and preprocess image
    image = tf.keras.preprocessing.image.load_img(
        image_path, target_size=(300, 300)
    )
    image_array = tf.keras.preprocessing.image.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)

    # Get prediction
    prediction = model.predict(image_array, verbose=0)

    # Debug output
    print(f"Prediction scores: {dict(zip(CLASS_NAMES, prediction[0].tolist()))}")

    predicted_index = np.argmax(prediction)
    confidence = float(np.max(prediction))
    disease = CLASS_NAMES[predicted_index]

    print(f"Predicted: {disease} ({confidence*100:.2f}%)")

    # Analyze infection
    infection_percentage = analyze_infection(image_path)
    severity = get_severity(infection_percentage)

    # Get recommendations
    if disease == "Healthy":
        rec = RECOMMENDATIONS["Healthy"]["Healthy"]
    elif disease in RECOMMENDATIONS and severity in RECOMMENDATIONS[disease]:
        rec = RECOMMENDATIONS[disease][severity]
    else:
        rec = {"recovery": "Unknown", "medicine": []}

    return {
        "disease": disease,
        "confidence": round(confidence * 100, 2),
        "infection_percentage": infection_percentage,
        "severity": severity,
        "recovery": rec["recovery"],
        "medicine": rec["medicine"]
    }
