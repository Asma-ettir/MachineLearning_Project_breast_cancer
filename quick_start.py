"""
Quick Start Script
Test the feature extraction and model prediction pipeline
"""

import numpy as np
from feature_extractor import BreastCancerFeatureExtractor
import os

def test_feature_extraction():
    """Test feature extraction with a sample image."""
    print("="*80)
    print("Testing Feature Extraction")
    print("="*80)
    
    extractor = BreastCancerFeatureExtractor()
    
    # Create a sample test image (synthetic)
    # In real usage, you would load an actual medical image
    print("\nCreating a sample test image...")
    test_image = np.random.randint(0, 255, (512, 512), dtype=np.uint8)
    
    # Add some structure to make it more realistic
    center = (256, 256)
    cv2 = __import__('cv2')
    cv2.circle(test_image, center, 100, 200, -1)
    cv2.circle(test_image, center, 50, 100, -1)
    
    print("Extracting features...")
    try:
        features = extractor.extract_features(test_image)
        
        print(f"\n✓ Successfully extracted {len(features)} features")
        print(f"\nFeature values:")
        for i, (name, value) in enumerate(zip(extractor.get_feature_names(), features)):
            print(f"  {i+1:2d}. {name:30s}: {value:10.4f}")
        
        return True
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        return False


def check_models():
    """Check if models are trained and available."""
    print("\n" + "="*80)
    print("Checking Models")
    print("="*80)
    
    required_files = [
        "models/xgboost_model.json",
        "models/ann_model.h5",
        "models/scaler.pkl",
        "models/feature_names.json"
    ]
    
    all_present = True
    for file in required_files:
        if os.path.exists(file):
            print(f"✓ {file}")
        else:
            print(f"✗ {file} - NOT FOUND")
            all_present = False
    
    if not all_present:
        print("\n⚠️  Models not found. Please run 'train_models.py' first.")
        print("   Command: python train_models.py")
    else:
        print("\n✓ All models are available!")
    
    return all_present


def main():
    """Main function."""
    print("\n" + "="*80)
    print("Breast Cancer Detection - Quick Start Test")
    print("="*80)
    
    # Test feature extraction
    feature_test = test_feature_extraction()
    
    # Check models
    models_available = check_models()
    
    # Summary
    print("\n" + "="*80)
    print("Summary")
    print("="*80)
    print(f"Feature Extraction: {'✓ Working' if feature_test else '✗ Failed'}")
    print(f"Models Available: {'✓ Yes' if models_available else '✗ No - Run train_models.py'}")
    
    if feature_test and models_available:
        print("\n✓ Everything is ready! You can now run the chatbot:")
        print("   Command: streamlit run chatbot_app.py")
    elif feature_test:
        print("\n⚠️  Feature extraction works, but models need to be trained first.")
    else:
        print("\n⚠️  Please check the errors above.")


if __name__ == "__main__":
    main()

