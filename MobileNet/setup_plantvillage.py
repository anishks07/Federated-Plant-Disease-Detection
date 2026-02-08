#!/usr/bin/env python3
"""
Setup PlantVillage Dataset for MobileNetV2 Federated Learning

This script copies data from the parent plantvillage dataset to populate
the MobileNet experiment with the same Non-IID split as the ResNet50 experiment.

Directory Structure Created:
    MobileNet/
    ├── Server_Pretraining/dataset/ (Remaining Crops - Global Training)
    ├── Client_1/dataset/           (Apple - Healthy/Diseased)
    ├── Client_2/dataset/           (Pepper - Healthy/Diseased)
    ├── Client_3/dataset/           (Strawberry - Healthy/Diseased)
    ├── Client_4/dataset/           (Tomato - Healthy/Diseased)
    ├── Client_5/dataset/           (Grape - Healthy/Diseased)
    └── Server_Aggregation/dataset/ (Global Validation Set)
"""

import os
import shutil
from pathlib import Path

# --- CONFIGURATION ---
SCRIPT_DIR = Path(__file__).parent.resolve()
PARENT_DIR = SCRIPT_DIR.parent  # Federated_learning_research_paper_implementation
PLANTVILLAGE_DIR = PARENT_DIR / "plantvillage dataset" / "color"

# Client Crop Assignments (Non-IID Split)
CLIENT_CROPS = {
    "Client_1": ["Apple"],
    "Client_2": ["Pepper,_bell"],
    "Client_3": ["Strawberry"],
    "Client_4": ["Tomato"],
    "Client_5": ["Grape"],
}

# Crops for Server Pre-training (Remaining Crops)
SERVER_CROPS = ["Blueberry", "Cherry", "Corn", "Orange", "Peach", 
                "Potato", "Raspberry", "Soybean", "Squash"]

# Validation Split (Percentage of each client's data)
VAL_SPLIT = 0.25


def copy_crop_data(crop_name: str, dest_dir: Path, limit: int = None):
    """Copy healthy and diseased images for a crop to destination."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    healthy_dir = dest_dir / "Healthy"
    diseased_dir = dest_dir / "Diseased"
    healthy_dir.mkdir(exist_ok=True)
    diseased_dir.mkdir(exist_ok=True)
    
    healthy_count = 0
    diseased_count = 0
    
    for folder in PLANTVILLAGE_DIR.iterdir():
        if not folder.is_dir():
            continue
        folder_name = folder.name
        
        # Check if this folder belongs to the crop
        if crop_name.lower() in folder_name.lower():
            is_healthy = "healthy" in folder_name.lower()
            target_dir = healthy_dir if is_healthy else diseased_dir
            
            for img_file in folder.iterdir():
                if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    dest_path = target_dir / img_file.name
                    if not dest_path.exists():
                        shutil.copy2(img_file, dest_path)
                        if is_healthy:
                            healthy_count += 1
                        else:
                            diseased_count += 1
                        
                        if limit and (healthy_count + diseased_count) >= limit:
                            return healthy_count, diseased_count
    
    return healthy_count, diseased_count


def setup_clients():
    """Setup client directories with their assigned crops."""
    print("📦 Setting up Client Directories...")
    
    for client_name, crops in CLIENT_CROPS.items():
        client_dir = SCRIPT_DIR / client_name / "dataset"
        print(f"\n  📁 {client_name}:")
        
        for crop in crops:
            healthy, diseased = copy_crop_data(crop, client_dir)
            print(f"     {crop}: {healthy} healthy, {diseased} diseased")


def setup_server_pretraining():
    """Setup server pre-training directory with remaining crops."""
    print("\n📦 Setting up Server Pre-training Data...")
    
    server_dir = SCRIPT_DIR / "Server_Pretraining" / "dataset"
    total_healthy = 0
    total_diseased = 0
    
    for crop in SERVER_CROPS:
        healthy, diseased = copy_crop_data(crop, server_dir)
        total_healthy += healthy
        total_diseased += diseased
        print(f"   {crop}: {healthy} healthy, {diseased} diseased")
    
    print(f"\n  ✅ Total: {total_healthy} healthy, {total_diseased} diseased")


def setup_validation():
    """Setup validation directory by sampling from all client data."""
    print("\n📦 Setting up Global Validation Data...")
    
    val_dir = SCRIPT_DIR / "Server_Aggregation" / "dataset"
    val_dir.mkdir(parents=True, exist_ok=True)
    
    healthy_dir = val_dir / "Healthy"
    diseased_dir = val_dir / "Diseased"
    healthy_dir.mkdir(exist_ok=True)
    diseased_dir.mkdir(exist_ok=True)
    
    # Copy a portion of each client's data to validation
    for client_name, crops in CLIENT_CROPS.items():
        for crop in crops:
            # Sample some images from this crop for validation
            for folder in PLANTVILLAGE_DIR.iterdir():
                if not folder.is_dir():
                    continue
                folder_name = folder.name
                
                if crop.lower() in folder_name.lower():
                    is_healthy = "healthy" in folder_name.lower()
                    target_dir = healthy_dir if is_healthy else diseased_dir
                    
                    images = list(folder.glob("*.jpg")) + list(folder.glob("*.JPG"))
                    val_count = int(len(images) * VAL_SPLIT)
                    
                    for img_file in images[:val_count]:
                        dest_path = target_dir / f"{crop}_{img_file.name}"
                        if not dest_path.exists():
                            shutil.copy2(img_file, dest_path)
    
    healthy_count = len(list(healthy_dir.iterdir()))
    diseased_count = len(list(diseased_dir.iterdir()))
    print(f"  ✅ Validation Set: {healthy_count} healthy, {diseased_count} diseased")


def main():
    """Main entry point."""
    print("=" * 60)
    print("🌱 PlantVillage Dataset Setup for MobileNetV2 FL Experiment")
    print("=" * 60)
    
    if not PLANTVILLAGE_DIR.exists():
        print(f"❌ ERROR: PlantVillage dataset not found at {PLANTVILLAGE_DIR}")
        print("   Please ensure the dataset is available in the parent directory.")
        return
    
    setup_clients()
    setup_server_pretraining()
    setup_validation()
    
    print("\n" + "=" * 60)
    print("✅ Setup Complete! You can now run the notebooks.")
    print("=" * 60)


if __name__ == "__main__":
    main()
