"""
Feature Extraction Module for Breast Cancer Detection
Extracts 30 features from medical images similar to Wisconsin Diagnostic Dataset
"""

import numpy as np
import cv2
from scipy import ndimage
from skimage import measure, morphology, segmentation
from skimage.feature import graycomatrix, graycoprops
import warnings
warnings.filterwarnings('ignore')


class BreastCancerFeatureExtractor:
    """
    Extracts morphological features from breast cancer medical images.
    These features match the Wisconsin Diagnostic Dataset format.
    """
    
    def __init__(self):
        self.feature_names = [
            'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean',
            'smoothness_mean', 'compactness_mean', 'concavity_mean', 
            'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean',
            'radius_se', 'texture_se', 'perimeter_se', 'area_se',
            'smoothness_se', 'compactness_se', 'concavity_se',
            'concave points_se', 'symmetry_se', 'fractal_dimension_se',
            'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst',
            'smoothness_worst', 'compactness_worst', 'concavity_worst',
            'concave points_worst', 'symmetry_worst', 'fractal_dimension_worst'
        ]
    
    def preprocess_image(self, image):
        """
        Preprocess the medical image for feature extraction.
        
        Args:
            image: Input image (numpy array or path)
            
        Returns:
            Processed grayscale image
        """
        # If image is a path, load it
        if isinstance(image, str):
            img = cv2.imread(image)
        else:
            img = image.copy()
        
        # Convert to grayscale if needed
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Resize if too large (for efficiency)
        if img.shape[0] > 1000 or img.shape[1] > 1000:
            scale = min(1000 / img.shape[0], 1000 / img.shape[1])
            new_size = (int(img.shape[1] * scale), int(img.shape[0] * scale))
            img = cv2.resize(img, new_size)
        
        return img
    
    def segment_nuclei(self, image):
        """
        Segment cell nuclei from the medical image.
        Uses multiple methods: Otsu thresholding, adaptive thresholding for MRI.
        
        Args:
            image: Preprocessed grayscale image
            
        Returns:
            Binary mask of segmented nuclei
        """
        # Method 1: Standard Otsu thresholding (for histopathology)
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        _, binary_otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Morphological operations to clean up
        kernel = np.ones((3, 3), np.uint8)
        binary_otsu = cv2.morphologyEx(binary_otsu, cv2.MORPH_CLOSE, kernel, iterations=2)
        binary_otsu = cv2.morphologyEx(binary_otsu, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Remove small objects
        binary_otsu = morphology.remove_small_objects(binary_otsu.astype(bool), min_size=50)
        binary_otsu = binary_otsu.astype(np.uint8) * 255
        
        # Method 2: Adaptive thresholding (better for MRI with varying contrast)
        binary_adaptive = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                               cv2.THRESH_BINARY_INV, 11, 2)
        binary_adaptive = cv2.morphologyEx(binary_adaptive, cv2.MORPH_CLOSE, kernel, iterations=2)
        binary_adaptive = cv2.morphologyEx(binary_adaptive, cv2.MORPH_OPEN, kernel, iterations=1)
        binary_adaptive = morphology.remove_small_objects(binary_adaptive.astype(bool), min_size=50)
        binary_adaptive = binary_adaptive.astype(np.uint8) * 255
        
        # Combine both methods (union) to catch more structures
        binary = cv2.bitwise_or(binary_otsu, binary_adaptive)
        
        return binary
    
    def extract_contour_features(self, contour, image=None):
        """
        Extract features from a single contour.
        
        Args:
            contour: Contour points
            image: Optional grayscale image for texture extraction
            
        Returns:
            Dictionary of features
        """
        # Area
        area = cv2.contourArea(contour)
        if area == 0:
            return None
        
        # Perimeter
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            return None
        
        # Radius (equivalent to radius of circle with same area)
        radius = np.sqrt(area / np.pi)
        
        # Bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)
        rect_area = w * h
        
        # Compactness (4π * area / perimeter^2)
        compactness = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0
        
        # Convex hull
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        hull_perimeter = cv2.arcLength(hull, True)
        
        # Concavity (difference between hull and contour)
        concavity = (hull_area - area) / hull_area if hull_area > 0 else 0
        
        # Concave points (number of points on contour not on convex hull)
        # Approximated as the difference in perimeter
        concave_points = (hull_perimeter - perimeter) / hull_perimeter if hull_perimeter > 0 else 0
        
        # Symmetry (ratio of minor to major axis)
        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
            a, b = ellipse[1]
            if a > 0:
                symmetry = min(b / a, a / b) if a > 0 and b > 0 else 0
            else:
                symmetry = 0
        else:
            symmetry = 0
        
        # Fractal dimension (approximation using box counting)
        # Simplified version
        fractal_dimension = 1 + (np.log(perimeter) - np.log(2 * np.pi * radius)) / np.log(radius) if radius > 0 else 0
        
        # Smoothness (local variation)
        # Approximated as inverse of coefficient of variation of distances from center
        M = cv2.moments(contour)
        if M['m00'] != 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
            distances = [np.sqrt((p[0][0] - cx)**2 + (p[0][1] - cy)**2) for p in contour]
            if len(distances) > 0 and np.mean(distances) > 0:
                smoothness = 1 / (1 + np.std(distances) / np.mean(distances))
            else:
                smoothness = 0
        else:
            smoothness = 0
        
        # Texture (extract from image region if available, otherwise use approximation)
        if image is not None and len(contour) > 0:
            # Create mask for this contour
            mask = np.zeros(image.shape, dtype=np.uint8)
            cv2.fillPoly(mask, [contour], 255)
            # Extract pixel values inside contour
            roi = image[mask > 0]
            if len(roi) > 0:
                texture = np.std(roi)
            else:
                texture = 0
        elif len(contour) > 0:
            # Fallback: use standard deviation of contour points
            contour_points = contour.reshape(-1, 2).astype(float)
            texture = np.std(contour_points) if len(contour_points) > 0 else 0
        else:
            texture = 0
        
        return {
            'radius': radius,
            'texture': texture,
            'perimeter': perimeter,
            'area': area,
            'smoothness': smoothness,
            'compactness': compactness,
            'concavity': concavity,
            'concave_points': concave_points,
            'symmetry': symmetry,
            'fractal_dimension': fractal_dimension
        }
    
    def extract_texture_features(self, image, mask):
        """
        Extract texture features using GLCM.
        
        Args:
            image: Grayscale image
            mask: Binary mask of region of interest
            
        Returns:
            Texture value
        """
        # Extract region of interest
        roi = image[mask > 0]
        if len(roi) == 0:
            return 0
        
        # Calculate standard deviation as texture measure
        texture = np.std(roi)
        
        return texture
    
    def is_valid_medical_image(self, image, contours):
        """
        Validate if the image appears to be a valid medical image (MRI, histopathology, etc.)
        Rejects simple shapes like circles, squares, etc.
        
        Args:
            image: Preprocessed grayscale image
            contours: Detected contours
            
        Returns:
            is_valid: Boolean indicating if image is valid
            reason: String explaining why image is invalid (if applicable)
        """
        if len(contours) == 0:
            return False, "No structures detected in the image"
        
        # Check if image has sufficient complexity
        # Simple shapes (circles, squares) will have very few contours or very regular shapes
        
        # Calculate complexity metrics
        total_area = 0
        contour_areas = []
        contour_perimeters = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            if area > 0 and perimeter > 0:
                contour_areas.append(area)
                contour_perimeters.append(perimeter)
                total_area += area
        
        if len(contour_areas) == 0:
            return False, "No valid structures detected"
        
        # Check 1: Too few structures (likely a simple shape)
        if len(contour_areas) < 3:
            # Check if it's a single large simple shape
            if len(contour_areas) == 1:
                # Check circularity - perfect circle has circularity = 1
                area = contour_areas[0]
                perimeter = contour_perimeters[0]
                circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
                
                if circularity > 0.85:  # Very circular (like a simple circle)
                    return False, "Image appears to be a simple geometric shape (circle), not a medical image"
            
            return False, f"Too few structures detected ({len(contour_areas)}). Medical images typically contain multiple structures."
        
        # Check 2: Structures are too uniform (likely geometric shapes)
        area_std = np.std(contour_areas)
        area_mean = np.mean(contour_areas)
        if area_mean > 0:
            area_cv = area_std / area_mean  # Coefficient of variation
            if area_cv < 0.1:  # Very uniform sizes (like multiple identical circles)
                return False, "Structures are too uniform. This appears to be geometric shapes, not a medical image"
        
        # Check 3: Image complexity - medical images have texture and variation
        # Calculate image entropy (measure of complexity)
        hist = cv2.calcHist([image], [0], None, [256], [0, 256])
        hist = hist / hist.sum()  # Normalize
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        
        if entropy < 3.0:  # Very low entropy = simple image
            return False, "Image lacks sufficient complexity. Medical images have rich texture and detail"
        
        # Check 4: Ratio of detected structures to image size
        image_area = image.shape[0] * image.shape[1]
        coverage_ratio = total_area / image_area if image_area > 0 else 0
        
        if coverage_ratio < 0.01:  # Less than 1% of image has structures
            return False, "Very few structures detected relative to image size"
        
        return True, "Valid medical image"
    
    def extract_features(self, image):
        """
        Extract all 30 features from a medical image (optimized for MRI).
        
        Args:
            image: Input image (numpy array or file path)
            
        Returns:
            numpy array of 30 features, or None if image is invalid
        """
        # Preprocess image
        processed_img = self.preprocess_image(image)
        
        # Segment structures (optimized for MRI)
        binary_mask = self.segment_nuclei(processed_img)
        
        # Find contours
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Validate if this is a valid medical image
        is_valid, reason = self.is_valid_medical_image(processed_img, contours)
        if not is_valid:
            print(f"Invalid medical image: {reason}")
            # Try alternative segmentation for MRI
            print("Trying alternative MRI segmentation...")
            
            blurred = cv2.GaussianBlur(processed_img, (9, 9), 0)
            
            # Canny edge detection for MRI
            edges = cv2.Canny(blurred, 30, 100)
            
            # Dilate edges to form regions
            kernel = np.ones((5, 5), np.uint8)
            edges_dilated = cv2.dilate(edges, kernel, iterations=2)
            
            # Combine with adaptive threshold (better for MRI)
            binary_adaptive = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                                   cv2.THRESH_BINARY_INV, 11, 2)
            binary_combined = cv2.bitwise_or(edges_dilated, binary_adaptive)
            
            # Morphological operations
            binary_combined = cv2.morphologyEx(binary_combined, cv2.MORPH_CLOSE, kernel, iterations=3)
            binary_combined = cv2.morphologyEx(binary_combined, cv2.MORPH_OPEN, kernel, iterations=1)
            
            # Remove small objects (more lenient for MRI)
            binary_combined = morphology.remove_small_objects(binary_combined.astype(bool), min_size=30)
            binary_combined = binary_combined.astype(np.uint8) * 255
            
            # Try finding contours again
            contours, _ = cv2.findContours(binary_combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Validate again
            is_valid, reason = self.is_valid_medical_image(processed_img, contours)
            if not is_valid:
                print(f"Image validation failed: {reason}")
                return None
        
        # Extract features from all contours
        all_features = []
        for contour in contours:
            if len(contour) >= 5:  # Need at least 5 points for ellipse fitting
                features = self.extract_contour_features(contour, processed_img)
                if features is not None:
                    all_features.append(features)
        
        if len(all_features) == 0:
            print("Warning: No valid contours found. Image may not be suitable for analysis.")
            return None
        
        # Convert to numpy array
        feature_array = np.array([[f['radius'], f['texture'], f['perimeter'], f['area'],
                                  f['smoothness'], f['compactness'], f['concavity'],
                                  f['concave_points'], f['symmetry'], f['fractal_dimension']]
                                 for f in all_features])
        
        # Validate basic feature values
        if np.any(np.isnan(feature_array)) or np.any(np.isinf(feature_array)):
            print("Warning: Invalid feature values (NaN or Inf) detected.")
            return None
        
        # Calculate mean, standard error (se), and worst (max) for each feature
        features_mean = np.mean(feature_array, axis=0)
        features_se = np.std(feature_array, axis=0) / np.sqrt(len(feature_array)) if len(feature_array) > 1 else np.zeros(10)
        features_worst = np.max(feature_array, axis=0)
        
        # Validate calculated features
        if np.any(np.isnan(features_mean)) or np.any(np.isnan(features_se)) or np.any(np.isnan(features_worst)):
            print("Warning: Calculated features contain NaN values.")
            return None
        
        # Combine all features
        all_30_features = np.concatenate([features_mean, features_se, features_worst])
        
        # Final validation
        if np.any(np.isnan(all_30_features)) or np.any(np.isinf(all_30_features)):
            print("Warning: Final features contain invalid values.")
            return None
        
        return all_30_features
    
    def get_feature_names(self):
        """Return list of feature names."""
        return self.feature_names.copy()


if __name__ == "__main__":
    # Test the feature extractor
    extractor = BreastCancerFeatureExtractor()
    print("Feature extractor initialized successfully!")
    print(f"Features to extract: {len(extractor.feature_names)}")
    print(f"Feature names: {extractor.feature_names}")

