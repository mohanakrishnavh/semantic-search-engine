#!/bin/bash
# Setup script for Semantic Search Engine
# This script creates a Python virtual environment and installs all dependencies

set -e  # Exit on error

echo "=========================================="
echo "Semantic Search Engine - Environment Setup"
echo "=========================================="
echo ""

# Check if Python 3 is installed
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed. Please install Python 3.8 or higher."
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)
echo "✓ Found Python $PYTHON_VERSION"

# Create virtual environment
VENV_DIR="venv"
if [ -d "$VENV_DIR" ]; then
    echo ""
    read -p "Virtual environment '$VENV_DIR' already exists. Recreate it? (y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Removing existing virtual environment..."
        rm -rf "$VENV_DIR"
    else
        echo "Using existing virtual environment."
    fi
fi

if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment in '$VENV_DIR'..."
    python3 -m venv "$VENV_DIR"
    echo "✓ Virtual environment created"
fi

# Activate virtual environment
echo "Activating virtual environment..."
source "$VENV_DIR/bin/activate"

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo "Installing Python dependencies..."
pip install -r requirements.txt

# Download NLTK data
echo ""
echo "Downloading NLTK data packages..."
python3 << EOF
import nltk
import ssl

# Handle SSL certificate issues
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download required NLTK data
print("Downloading punkt...")
nltk.download('punkt')
print("Downloading wordnet...")
nltk.download('wordnet')
print("Downloading averaged_perceptron_tagger...")
nltk.download('averaged_perceptron_tagger')
print("Downloading omw-1.4...")
nltk.download('omw-1.4')
print("✓ NLTK data packages downloaded")
EOF

echo ""
echo "=========================================="
echo "✓ Setup Complete!"
echo "=========================================="
echo ""
echo "To activate the virtual environment, run:"
echo "  source venv/bin/activate"
echo ""
echo "To run the indexing process:"
echo "  python pkg/IndexCreation.py"
echo ""
echo "To run the search engine:"
echo "  python pkg/SemanticSearchEngine.py"
echo ""
echo "Important: Before running, make sure:"
echo "  1. Apache SOLR is running on localhost:8983"
echo "  2. Stanford CoreNLP server is running on localhost:9000 (for Tasks 3 & 4)"
echo ""
echo "To deactivate the virtual environment:"
echo "  deactivate"
echo ""
