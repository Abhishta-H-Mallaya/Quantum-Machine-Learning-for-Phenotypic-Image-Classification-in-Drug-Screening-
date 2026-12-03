import os
import zipfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
#import seaborn as sns
from PIL import Image
import warnings
import gc
import glob
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader
from torchvision.models.vision_transformer import vit_b_16
import torch.nn.functional as F

# Set device and random seeds
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)

print(f"Using device: {device}")
print("=" * 70)
print("    PHENOTYPIC IMAGE CLASSIFICATION IN DRUG SCREENING")
print("         Using Vision Transformer with Transfer Learning")
print("=" * 70)

# Configuration
class Config:
    EPOCHS = 12
    BATCH_SIZE = 16  # Reduced for memory efficiency with large TIFF files
    IMG_SIZE = 224
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    DROPOUT_RATE = 0.3
    MODEL_SAVE_PATH = "vit_phenotype_best.pt"
    PATIENCE = 4
    
    # Week 10 ZIP files
    ZIP_FILES = [
        'C:/Users/abhis/OneDrive/Desktop/sem5/QPC_MATH/week10_40111.zip',
        'C:/Users/abhis/OneDrive/Desktop/sem5/QPC_MATH/week10_40115.zip', 
        'C:/Users/abhis/OneDrive/Desktop/sem5/QPC_MATH/week10_40119.zip'
    ]
    
    # Metadata files
    IMAGE_CSV = 'C:/Users/abhis/OneDrive/Desktop/sem5/QPC_MATH/BBBC021_v1_image.csv'
    MOA_CSV = 'C:/Users/abhis/OneDrive/Desktop/sem5/QPC_MATH/BBBC021_v1_moa.csv'

config = Config()

# Data Extraction and Preprocessing
class DataProcessor:
    def __init__(self, base_path='/content'):
        self.base_path = base_path
        self.extracted_dirs = []
        
    def extract_zip_files(self):
        """Extract Week 10 ZIP files containing TIFF images"""
        print(" Extracting ZIP files...")
        
        for zip_file in config.ZIP_FILES:
            zip_path = os.path.join(self.base_path, zip_file)
            if not os.path.exists(zip_path):
                print(f" ZIP file not found: {zip_path}")
                continue
                
            # Create extraction directory
            extract_dir = zip_path.replace('.zip', '_extracted')
            
            if not os.path.exists(extract_dir):
                print(f"   Extracting: {zip_file}")
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(extract_dir)
                print(f"    Extracted to: {extract_dir}")
            else:
                print(f"    Already extracted: {extract_dir}")
                
            self.extracted_dirs.append(extract_dir)
        
        return self.extracted_dirs
    
    def load_and_merge_metadata(self):
        """Load and merge image and MOA metadata"""
        print("\nLoading and merging metadata...")
        
        
        # Load CSV files
        image_df = pd.read_csv(os.path.join(self.base_path, config.IMAGE_CSV))
        moa_df = pd.read_csv(os.path.join(self.base_path, config.MOA_CSV))
        
        print(f"   Image metadata: {len(image_df)} rows")
        print(f"   MOA metadata: {len(moa_df)} rows")
        
        # Rename columns for merging
        image_df = image_df.rename(columns={
            "Image_Metadata_Compound": "compound",
            "Image_Metadata_Concentration": "concentration"
        })
        
        # Ensure proper data types
        image_df['concentration'] = pd.to_numeric(image_df['concentration'], errors='coerce')
        moa_df['concentration'] = pd.to_numeric(moa_df['concentration'], errors='coerce')
        
        # Merge on compound and concentration
        merged_df = pd.merge(image_df, moa_df, on=["compound", "concentration"], how='inner')
        # Debug: print columns and a sample row
        print("Merged columns:", merged_df.columns.tolist())
        print("Sample merged row:\n", merged_df.head(1))
        # Filter for Week 10 plates only
        week10_plates = ['40111', '40115', '40119']
        plate_col = merged_df['Image_Metadata_Plate_DAPI'].astype(str)
        print("First 20 unique values in 'Image_Metadata_Plate_DAPI':", plate_col.unique()[:20])
        week10_df = merged_df[
            plate_col.str.startswith('Week10_') & plate_col.str.split('_').str[-1].isin(week10_plates)
        ].copy()
        print(f"   After merging: {len(merged_df)} rows")
        print(f"   Week 10 data: {len(week10_df)} rows")
        
        # Display MOA distribution
        print("\n Mechanism of Action Distribution:")
        moa_counts = week10_df['moa'].value_counts()
        for moa, count in moa_counts.items():
            print(f"   {moa}: {count} samples")
        
        return week10_df

# Enhanced Dataset with TIFF Processing
class PhenotypeDataset(Dataset):
    def __init__(self, dataframe, extracted_dirs, transform=None, is_training=True):
        self.dataframe = dataframe.reset_index(drop=True)
        self.extracted_dirs = extracted_dirs
        self.transform = transform
        self.is_training = is_training
        
        # Create label mappings
        self.labels = sorted(self.dataframe['moa'].unique())
        self.label2idx = {label: idx for idx, label in enumerate(self.labels)}
        self.idx2label = {idx: label for label, idx in self.label2idx.items()}
        
        print(f"\n Dataset Configuration:")
        print(f"   Total samples: {len(self.dataframe)}")
        print(f"   Number of classes: {len(self.labels)}")
        print(f"   Classes: {', '.join(self.labels)}")
        
        # Pre-validate image existence
        self.valid_indices = self._validate_images()
        print(f"   Valid samples after checking: {len(self.valid_indices)}")
        
    def _validate_images(self):
        """Pre-validate which images exist to avoid runtime errors"""
        valid_indices = []
        print("   Validating image files...")
        
        for idx in range(len(self.dataframe)):
            if idx % 100 == 0:  # Progress indicator every 100 images
                print(f"     Checked {idx}/{len(self.dataframe)} images...")
            row = self.dataframe.iloc[idx]
            if self._check_image_files_exist(row):
                valid_indices.append(idx)
        
        return valid_indices
    
    def _find_tiff_file(self, filename):
        """Find TIFF file in extracted directories"""
        if pd.isna(filename) or filename == '':
            return None
            
        for extract_dir in self.extracted_dirs:
            # Search recursively in extracted directory
            pattern = os.path.join(extract_dir, '**', filename)
            matches = glob.glob(pattern, recursive=True)
            if matches:
                return matches[0]
        return None
    
    def _check_image_files_exist(self, row):
        """Check if all three channel files exist"""
        dapi_path = self._find_tiff_file(row['Image_FileName_DAPI'])
        tubulin_path = self._find_tiff_file(row['Image_FileName_Tubulin'])
        actin_path = self._find_tiff_file(row['Image_FileName_Actin'])
        
        return all([dapi_path, tubulin_path, actin_path])
    
    def _load_and_combine_channels(self, row):
        """Load TIFF files and combine into RGB image"""
        try:
            # Get file paths
            dapi_path = self._find_tiff_file(row['Image_FileName_DAPI'])
            tubulin_path = self._find_tiff_file(row['Image_FileName_Tubulin'])
            actin_path = self._find_tiff_file(row['Image_FileName_Actin'])
            
            if not all([dapi_path, tubulin_path, actin_path]):
                return None
            
            # Load TIFF images
            dapi = np.array(Image.open(dapi_path))
            tubulin = np.array(Image.open(tubulin_path))
            actin = np.array(Image.open(actin_path))
            
            # Normalize each channel to 0-255
            def normalize_channel(channel):
                if channel.max() == channel.min():
                    return np.zeros_like(channel, dtype=np.uint8)
                normalized = (channel - channel.min()) / (channel.max() - channel.min())
                return (normalized * 255).astype(np.uint8)
            
            dapi_norm = normalize_channel(dapi)
            tubulin_norm = normalize_channel(tubulin)
            actin_norm = normalize_channel(actin)
            
            # Combine channels: Actin->Red, Tubulin->Green, DAPI->Blue
            rgb_image = np.stack([actin_norm, tubulin_norm, dapi_norm], axis=2)
            
            return Image.fromarray(rgb_image)
            
        except Exception as e:
            print(f"Error loading image: {e}")
            return None
    
    def __len__(self):
        return len(self.valid_indices)
    
    def __getitem__(self, idx):
        # Use valid index
        actual_idx = self.valid_indices[idx]
        row = self.dataframe.iloc[actual_idx]
        
        # Load and combine channels
        image = self._load_and_combine_channels(row)
        
        if image is None:
            # Create a black image as fallback
            image = Image.new('RGB', (config.IMG_SIZE, config.IMG_SIZE), (0, 0, 0))
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Get label
        label = self.label2idx[row['moa']]
        
        return image, label

# Enhanced Vision Transformer with Proper Transfer Learning
class TransferLearningViT(nn.Module):
    def __init__(self, num_classes, freeze_backbone=True, dropout_rate=0.3):
        super(TransferLearningViT, self).__init__()
        
        print(f" Initializing Vision Transformer...")
        print(f"   Freeze backbone: {freeze_backbone}")
        print(f"   Dropout rate: {dropout_rate}")
        
        # Load pretrained ViT-B/16
        self.backbone = vit_b_16(pretrained=True)
        
        # Freeze backbone if specified (true transfer learning)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print("   Backbone frozen - only training classifier")
        else:
            print("   Full model training - fine-tuning entire network")
        
        # Get feature dimension
        feature_dim = self.backbone.heads.head.in_features
        
        # Remove original classifier
        self.backbone.heads.head = nn.Identity()
        
        # Create enhanced classifier for phenotypic classification
        self.classifier = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, feature_dim // 2),
            nn.GELU(),
            nn.BatchNorm1d(feature_dim // 2),
            nn.Dropout(dropout_rate // 2),
            nn.Linear(feature_dim // 2, feature_dim // 4),
            nn.GELU(),
            nn.Dropout(dropout_rate // 4),
            nn.Linear(feature_dim // 4, num_classes)
        )
        
        print(f"    Architecture: {feature_dim} -> {feature_dim//2} -> {feature_dim//4} -> {num_classes}")
        
        # Store features for analysis
        self.features = None
        
    def forward(self, x):
        # Extract features from ViT backbone
        features = self.backbone(x)
        self.features = features.detach()
        
        # Apply enhanced classifier
        output = self.classifier(features)
        return output
    
    def unfreeze_backbone(self):
        """Unfreeze backbone for fine-tuning"""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print(" Backbone unfrozen for fine-tuning")

# Data Transforms with Biological Image Considerations
def get_transforms(is_training=True):
    """Get transforms optimized for fluorescent microscopy images"""
    
    if is_training:
        return transforms.Compose([
            transforms.Resize((config.IMG_SIZE + 32, config.IMG_SIZE + 32)),
            transforms.RandomCrop((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),  # Reduced for biological images
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            # ImageNet normalization works well for transfer learning
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

# Training Function with Two-Stage Transfer Learning
def train_model_two_stage(model, train_loader, val_loader):
    """Two-stage transfer learning: frozen backbone -> fine-tuning"""
    
    print("\n Starting Two-Stage Transfer Learning...")
    
    # Stage 1: Train only classifier with frozen backbone
    print("\n STAGE 1: Training classifier (frozen backbone)")
    criterion = nn.CrossEntropyLoss()
    optimizer_stage1 = optim.AdamW(model.classifier.parameters(), 
                                  lr=config.LEARNING_RATE * 2, 
                                  weight_decay=config.WEIGHT_DECAY)
    scheduler_stage1 = optim.lr_scheduler.ReduceLROnPlateau(optimizer_stage1, 
                                                           mode='min', factor=0.5, 
                                                           patience=2)
    
    best_val_acc_stage1 = train_stage(model, train_loader, val_loader, criterion, 
                                     optimizer_stage1, scheduler_stage1, 
                                     epochs=config.EPOCHS//2, stage="Stage1")
    
    # Stage 2: Unfreeze and fine-tune entire model
    print("\n STAGE 2: Fine-tuning entire model")
    model.unfreeze_backbone()
    
    optimizer_stage2 = optim.AdamW(model.parameters(), 
                                  lr=config.LEARNING_RATE / 5,  # Lower LR for fine-tuning
                                  weight_decay=config.WEIGHT_DECAY)
    scheduler_stage2 = optim.lr_scheduler.ReduceLROnPlateau(optimizer_stage2, 
                                                           mode='min', factor=0.7, 
                                                           patience=3)
    
    best_val_acc_stage2 = train_stage(model, train_loader, val_loader, criterion, 
                                     optimizer_stage2, scheduler_stage2, 
                                     epochs=config.EPOCHS//2, stage="Stage2")
    
    return max(best_val_acc_stage1, best_val_acc_stage2)

def train_stage(model, train_loader, val_loader, criterion, optimizer, scheduler, epochs, stage):
    """Train a single stage"""
    
    best_val_acc = 0.0
    patience_counter = 0
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        print(f"   {stage} Epoch {epoch+1}/{epochs} - Training...")
        for batch_idx, (images, labels) in enumerate(train_loader):
            if batch_idx % 10 == 0:  # Progress every 10 batches
                print(f"     Batch {batch_idx+1}/{len(train_loader)}")
                
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            if batch_idx % 10 == 0:
                print(f"       Current Loss: {loss.item():.4f}")
        
        train_acc = train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        print(f"   {stage} Epoch {epoch+1}/{epochs} - Validation...")
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(val_loader):
                if batch_idx % 5 == 0:  # Progress every 5 batches
                    print(f"     Val Batch {batch_idx+1}/{len(val_loader)}")
                    
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)
        
        scheduler.step(avg_val_loss)
        
        print(f"{stage} Epoch {epoch+1}/{epochs}:")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), f"{config.MODEL_SAVE_PATH}_{stage.lower()}")
            print(f"   Best {stage} model saved! Val Acc: {val_acc:.4f}")
        else:
            patience_counter += 1
        
        if patience_counter >= config.PATIENCE:
            print(f"  Early stopping triggered in {stage}")
            break
        
        # Clear cache
        torch.cuda.empty_cache()
        gc.collect()
    
    return best_val_acc

# Evaluation Functions
def evaluate_model(model, test_loader, dataset):
    """Comprehensive evaluation"""
    model.eval()
    all_preds = []
    all_labels = []
    
    print("\n Evaluating model...")
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            if batch_idx % 5 == 0:  # Progress every 5 batches
                print(f"   Evaluation batch {batch_idx+1}/{len(test_loader)}")
                
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    # Calculate accuracy
    accuracy = accuracy_score(all_labels, all_preds)
    
    print(f"\n Test Results:")
    print(f"Overall Accuracy: {accuracy:.4f}")
    print("\nDetailed Classification Report:")
    print(classification_report(all_labels, all_preds, 
                              target_names=dataset.labels, zero_division=0))
    
    # Plot confusion matrix
    '''cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
                xticklabels=dataset.labels, yticklabels=dataset.labels)
    plt.title('Confusion Matrix - Drug Mechanism of Action Classification\n(Vision Transformer with Transfer Learning)', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Predicted MOA', fontsize=12)
    plt.ylabel('True MOA', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()'''
    
    return accuracy

# Main Execution Pipeline
def main():
    print(" PHENOTYPIC IMAGE CLASSIFICATION IN DRUG SCREENING")
    print("   Using Vision Transformer with Two-Stage Transfer Learning")
    print("=" * 70)
    
    # Initialize data processor
    processor = DataProcessor()
    
    # Extract ZIP files
    extracted_dirs = processor.extract_zip_files()
    if not extracted_dirs:
        print(" No ZIP files extracted. Please check file paths.")
        return
    
    # Load and merge metadata
    week10_df = processor.load_and_merge_metadata()
    if len(week10_df) == 0:
        print(" No data found after merging. Please check metadata files.")
        return
    
    # Split data strategically (by compound to avoid leakage)
    print(f"\n Splitting data for evaluation...")
    
    # Group by compound for proper splitting
    compounds = week10_df['compound'].unique()
    train_compounds, temp_compounds = train_test_split(
        compounds, test_size=0.4, random_state=42
    )
    val_compounds, test_compounds = train_test_split(
        temp_compounds, test_size=0.5, random_state=42
    )
    
    train_df = week10_df[week10_df['compound'].isin(train_compounds)]
    val_df = week10_df[week10_df['compound'].isin(val_compounds)]
    test_df = week10_df[week10_df['compound'].isin(test_compounds)]
    
    print(f"   Training: {len(train_df)} samples ({len(train_compounds)} compounds)")
    print(f"   Validation: {len(val_df)} samples ({len(val_compounds)} compounds)")
    print(f"   Test: {len(test_df)} samples ({len(test_compounds)} compounds)")
    
    # Create datasets
    print(f"\n Creating datasets...")
    train_dataset = PhenotypeDataset(train_df, extracted_dirs, get_transforms(True), True)
    val_dataset = PhenotypeDataset(val_df, extracted_dirs, get_transforms(False), False)
    test_dataset = PhenotypeDataset(test_df, extracted_dirs, get_transforms(False), False)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, 
                             shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, 
                           shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, 
                            shuffle=False, num_workers=2, pin_memory=True)
    
    # Initialize model with transfer learning
    num_classes = len(train_dataset.labels)
    model = TransferLearningViT(num_classes, freeze_backbone=True, 
                               dropout_rate=config.DROPOUT_RATE).to(device)
    
    print(f"\n Model Summary:")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    # Two-stage transfer learning
    best_val_acc = train_model_two_stage(model, train_loader, val_loader)
    
    # Load best model and evaluate
    best_model_path = f"{config.MODEL_SAVE_PATH}_stage2"
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path))
    
    test_accuracy = evaluate_model(model, test_loader, test_dataset)
    
    # Final results
    print(f"\n FINAL RESULTS:")
    print(f"   Best Validation Accuracy: {best_val_acc:.4f}")
    print(f"   Test Accuracy: {test_accuracy:.4f}")
    print(f"   Model Architecture: Vision Transformer (ViT-B/16)")
    print(f"   Transfer Learning: Two-stage (frozen → fine-tuning)")
    print(f"   Dataset: BBBC021 Week 10 (MCF7 Drug Screening)")
    
    return model, test_accuracy

# Execute the pipeline
if __name__ == "__main__":
    model, accuracy = main()