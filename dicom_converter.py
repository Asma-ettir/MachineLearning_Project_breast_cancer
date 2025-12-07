"""
Script utilitaire pour convertir des fichiers DICOM (IRM) en PNG/JPG
pour utilisation avec le chatbot
"""

import os
import numpy as np
from PIL import Image
import argparse

try:
    import pydicom
    PYDICOM_AVAILABLE = True
except ImportError:
    PYDICOM_AVAILABLE = False
    print("⚠️  pydicom n'est pas installé. Installez avec: pip install pydicom")


def dicom_to_png(dicom_path, output_path, normalize=True):
    """
    Convertit un fichier DICOM en PNG.
    
    Args:
        dicom_path: Chemin vers le fichier DICOM
        output_path: Chemin de sortie pour le PNG
        normalize: Si True, normalise les valeurs de pixels
    """
    if not PYDICOM_AVAILABLE:
        raise ImportError("pydicom n'est pas installé. Installez avec: pip install pydicom")
    
    try:
        # Lire le fichier DICOM
        ds = pydicom.dcmread(dicom_path)
        pixel_array = ds.pixel_array
        
        # Normaliser les valeurs si nécessaire
        if normalize:
            # Convertir en float pour éviter les problèmes de débordement
            pixel_array = pixel_array.astype(np.float32)
            
            # Normaliser entre 0 et 255
            min_val = pixel_array.min()
            max_val = pixel_array.max()
            
            if max_val > min_val:
                pixel_array = (pixel_array - min_val) / (max_val - min_val) * 255
            else:
                pixel_array = np.zeros_like(pixel_array)
            
            pixel_array = pixel_array.astype(np.uint8)
        else:
            # Ajuster la plage dynamique
            if pixel_array.max() > 255:
                pixel_array = (pixel_array / pixel_array.max() * 255).astype(np.uint8)
            else:
                pixel_array = pixel_array.astype(np.uint8)
        
        # Créer et sauvegarder l'image
        img = Image.fromarray(pixel_array)
        img.save(output_path)
        
        print(f"✓ Converti: {dicom_path} → {output_path}")
        return True
        
    except Exception as e:
        print(f"✗ Erreur lors de la conversion de {dicom_path}: {str(e)}")
        return False


def convert_directory(input_dir, output_dir, extension='.png'):
    """
    Convertit tous les fichiers DICOM d'un répertoire.
    
    Args:
        input_dir: Répertoire contenant les fichiers DICOM
        output_dir: Répertoire de sortie pour les PNG
        extension: Extension de sortie (.png ou .jpg)
    """
    # Créer le répertoire de sortie
    os.makedirs(output_dir, exist_ok=True)
    
    # Trouver tous les fichiers DICOM
    dicom_files = []
    for ext in ['.dcm', '.dicom', '.DCM', '.DICOM']:
        dicom_files.extend([f for f in os.listdir(input_dir) if f.endswith(ext)])
    
    if not dicom_files:
        print(f"⚠️  Aucun fichier DICOM trouvé dans {input_dir}")
        return
    
    print(f"📁 Trouvé {len(dicom_files)} fichier(s) DICOM")
    
    # Convertir chaque fichier
    success_count = 0
    for dicom_file in dicom_files:
        input_path = os.path.join(input_dir, dicom_file)
        output_file = os.path.splitext(dicom_file)[0] + extension
        output_path = os.path.join(output_dir, output_file)
        
        if dicom_to_png(input_path, output_path):
            success_count += 1
    
    print(f"\n✓ Conversion terminée: {success_count}/{len(dicom_files)} fichiers convertis")


def main():
    """Fonction principale avec interface en ligne de commande."""
    parser = argparse.ArgumentParser(
        description='Convertit des fichiers DICOM (IRM) en PNG/JPG pour le chatbot'
    )
    parser.add_argument(
        'input',
        help='Fichier DICOM ou répertoire contenant des fichiers DICOM'
    )
    parser.add_argument(
        '-o', '--output',
        help='Fichier de sortie ou répertoire de sortie (par défaut: même nom avec .png)',
        default=None
    )
    parser.add_argument(
        '-d', '--directory',
        action='store_true',
        help='Traiter un répertoire entier'
    )
    parser.add_argument(
        '--format',
        choices=['png', 'jpg'],
        default='png',
        help='Format de sortie (par défaut: png)'
    )
    
    args = parser.parse_args()
    
    if not PYDICOM_AVAILABLE:
        print("\n❌ pydicom n'est pas installé.")
        print("   Installez avec: pip install pydicom")
        return
    
    extension = f'.{args.format}'
    
    if args.directory or os.path.isdir(args.input):
        # Mode répertoire
        input_dir = args.input
        output_dir = args.output if args.output else os.path.join(input_dir, 'converted')
        convert_directory(input_dir, output_dir, extension)
    else:
        # Mode fichier unique
        input_path = args.input
        if not os.path.exists(input_path):
            print(f"❌ Fichier non trouvé: {input_path}")
            return
        
        if args.output:
            output_path = args.output
        else:
            output_path = os.path.splitext(input_path)[0] + extension
        
        dicom_to_png(input_path, output_path)


if __name__ == "__main__":
    print("="*80)
    print("DICOM to PNG Converter")
    print("="*80)
    print("Convertit des fichiers DICOM (IRM) en PNG/JPG pour le chatbot\n")
    
    main()

