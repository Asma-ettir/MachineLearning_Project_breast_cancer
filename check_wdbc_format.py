"""
Script to check and convert WDBC data format to match our data.csv format
"""

import pandas as pd
import os

def check_wdbc_format():
    """Check if WDBC data can be used with our system."""
    
    wdbc_path = r"c:\Users\Dell\Desktop\breast+cancer+wisconsin+diagnostic\wdbc.data"
    
    if not os.path.exists(wdbc_path):
        print(f"❌ File not found: {wdbc_path}")
        return
    
    print("="*80)
    print("WDBC Dataset Analysis")
    print("="*80)
    
    # Read WDBC data (comma-separated, no header)
    print("\n📊 Reading WDBC data...")
    try:
        # WDBC format: ID,Diagnosis,30 features (comma-separated)
        df_wdbc = pd.read_csv(wdbc_path, header=None)
        
        print(f"✓ Shape: {df_wdbc.shape}")
        print(f"✓ Columns: {df_wdbc.shape[1]} (expected: 32 = ID + Diagnosis + 30 features)")
        
        # Check first few rows
        print("\n📋 First 3 rows:")
        print(df_wdbc.head(3))
        
        # Check if it matches our format
        print("\n" + "="*80)
        print("⚠️  IMPORTANT: What These Files Contain")
        print("="*80)
        print("""
📊 WDBC Dataset Contains:
  ✓ 30 extracted features (same format as data.csv)
  ✓ Diagnosis labels (M = Malignant, B = Benign)
  ✓ 569 samples
  ✗ NO IMAGES - only pre-extracted numerical features

🔍 What This Means:
  - These are FEATURES already calculated from images
  - The ORIGINAL IMAGES are NOT included
  - Features come from histopathology (microscope), NOT MRI
  
❌ For Your Chatbot, You Need:
  - ACTUAL MRI IMAGES (PNG, JPG, DICOM)
  - NOT pre-extracted features
  
✅ What You Can Do With These Files:
  1. Use them to train models (same as data.csv - you already have this)
  2. Verify your feature extraction is correct
  3. Compare your extracted features with these reference values
  
❌ What You CANNOT Do:
  - Use these files directly in the chatbot
  - Extract features from these files (they ARE the features)
  - Get MRI images from these files
        """)
        
        # Check if format matches
        if df_wdbc.shape[1] == 32:
            print("\n✓ Format matches expected structure (32 columns)")
            print("  Column 0: ID")
            print("  Column 1: Diagnosis (M/B)")
            print("  Columns 2-31: 30 features")
        else:
            print(f"\n⚠️  Unexpected number of columns: {df_wdbc.shape[1]}")
        
    except Exception as e:
        print(f"❌ Error reading file: {str(e)}")
    
    print("\n" + "="*80)
    print("Where to find MRI images:")
    print("="*80)
    print("""
1. TCIA (The Cancer Imaging Archive)
   - https://www.cancerimagingarchive.net/
   - Search for "breast" or "breast MRI"
   - Free registration required

2. Kaggle
   - Search for "breast MRI" or "breast cancer MRI"
   - Many public datasets available

3. BreakHis Dataset
   - Contains histopathology images (not MRI)
   - https://www.kaggle.com/datasets/ambarish/breakhis

4. Medical Image Databases
   - Check IMAGE_SOURCES.md for more options
    """)

if __name__ == "__main__":
    check_wdbc_format()

