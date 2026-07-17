#!/bin/bash

echo "=== Mango Leaf Disease Detection ==="
echo ""

# Check if model exists
if [ ! -f "model/mango_model.keras" ]; then
    echo "ERROR: Model file not found!"
    echo ""
    echo "Please download mango_model.keras from your Kaggle notebook"
    echo "and place it in: model/mango_model.keras"
    echo ""
    exit 1
fi

# Create virtual environment if not exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate and install dependencies
echo "Installing dependencies..."
source venv/bin/activate
pip install -r requirements.txt -q

# Run the app
echo ""
echo "Starting server..."
echo "Open browser to: http://localhost:5000"
echo ""
python app.py
