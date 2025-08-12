import os
import zipfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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
import torch.nn.functional as F

# Set device and random seeds
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)


print(f"Using device: {device}")
print("=" * 70)

# Config class for hyperparameters and file paths
class Config:
    IMG_SIZE = 224
    BATCH_SIZE = 32
    EPOCHS = 15
    LEARNING_RATE = 1e-4  # Lower learning rate for transfer learning
    WEIGHT_DECAY = 1e-4
    DROPOUT_RATE = 0.5
    MODEL_SAVE_PATH = "resnet_phenotype_best.pt"
    PATIENCE = 7
    # Freeze early layers for initial epochs
    FREEZE_EPOCHS = 3
    UNFREEZE_LR = 5e-5  # Even lower LR when unfreezing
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

# Data Extraction and Preprocessing (Same as before)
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
                print(f" Extracted to: {extract_dir}")
            else:
                print(f" Already extracted: {extract_dir}")
                
            self.extracted_dirs.append(extract_dir)
        
        return self.extracted_dirs
    
    def load_and_merge_metadata(self):
        """Load and merge image and MOA metadata"""
        print("\n Loading and merging metadata...")
        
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
        
        # Filter for Week 10 plates only
        week10_plates = ['40111', '40115', '40119']
        plate_col = merged_df['Image_Metadata_Plate_DAPI'].astype(str)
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
            if idx % 100 == 0:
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

# ResNet Transfer Learning Models
class ResNetTransferLearning(nn.Module):
    def __init__(self, num_classes, model_name='resnet50', pretrained=True, dropout_rate=0.5):
        super(ResNetTransferLearning, self).__init__()
        
        print(f" Initializing {model_name.upper()} Transfer Learning...")
        print(f"   Pretrained: {pretrained}")
        print(f"   Dropout rate: {dropout_rate}")
        
        # Load pretrained ResNet model
        if model_name == 'resnet18':
            self.backbone = models.resnet18(pretrained=pretrained)
            feature_dim = 512
        elif model_name == 'resnet34':
            self.backbone = models.resnet34(pretrained=pretrained)
            feature_dim = 512
        elif model_name == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            feature_dim = 2048
        elif model_name == 'resnet101':
            self.backbone = models.resnet101(pretrained=pretrained)
            feature_dim = 2048
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        self.model_name = model_name
        self.feature_dim = feature_dim
        
        # Freeze backbone initially for transfer learning
        self.freeze_backbone()
        
        # Replace the final fully connected layer
        self.backbone.fc = self._create_classifier(feature_dim, num_classes, dropout_rate)
        
        print(f"   Architecture: {model_name.upper()} -> {feature_dim} -> {num_classes}")
        
    def _create_classifier(self, feature_dim, num_classes, dropout_rate):
        """Create a sophisticated classifier head"""
        return nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, feature_dim // 2),
            nn.BatchNorm1d(feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(feature_dim // 2, feature_dim // 4),
            nn.BatchNorm1d(feature_dim // 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 4),
            nn.Linear(feature_dim // 4, num_classes)
        )
    
    def freeze_backbone(self):
        """Freeze backbone parameters for transfer learning"""
        print(" Freezing backbone parameters...")
        for name, param in self.backbone.named_parameters():
            if 'fc' not in name:  # Don't freeze the classifier
                param.requires_grad = False
        
        # Count frozen vs trainable parameters
        frozen_params = sum(p.numel() for p in self.backbone.parameters() if not p.requires_grad)
        trainable_params = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        print(f"   Frozen parameters: {frozen_params:,}")
        print(f"   Trainable parameters: {trainable_params:,}")
    
    def unfreeze_backbone(self, unfreeze_from_layer=None):
        """Unfreeze backbone parameters for fine-tuning"""
        print(" Unfreezing backbone parameters...")
        
        if unfreeze_from_layer:
            # Unfreeze from specific layer onwards
            unfreeze = False
            for name, param in self.backbone.named_parameters():
                if unfreeze_from_layer in name:
                    unfreeze = True
                if unfreeze:
                    param.requires_grad = True
        else:
            # Unfreeze all parameters
            for param in self.backbone.parameters():
                param.requires_grad = True
        
        # Count parameters
        frozen_params = sum(p.numel() for p in self.backbone.parameters() if not p.requires_grad)
        trainable_params = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        print(f"   Frozen parameters: {frozen_params:,}")
        print(f"   Trainable parameters: {trainable_params:,}")
    
    def forward(self, x):
        return self.backbone(x)

# Enhanced Data Transforms for Transfer Learning
def get_transforms(is_training=True, use_advanced_augmentation=True):
    """Get transforms optimized for transfer learning"""
    
    if is_training and use_advanced_augmentation:
        return transforms.Compose([
            transforms.Resize((config.IMG_SIZE + 32, config.IMG_SIZE + 32)),
            transforms.RandomCrop((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.33), ratio=(0.3, 3.3))
        ])
    elif is_training:
        return transforms.Compose([
            transforms.Resize((config.IMG_SIZE + 16, config.IMG_SIZE + 16)),
            transforms.RandomCrop((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

# Advanced Training Function with Transfer Learning Strategy
def train_model_transfer_learning(model, train_loader, val_loader):
    """Train model using transfer learning strategy"""
    
    print("\n Starting Transfer Learning Training...")
    
    criterion = nn.CrossEntropyLoss()
    
    # Phase 1: Train only classifier (frozen backbone)
    print(f"\n Phase 1: Training classifier only (epochs 1-{config.FREEZE_EPOCHS})")
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), 
                          lr=config.LEARNING_RATE, 
                          weight_decay=config.WEIGHT_DECAY)
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 
                                                   mode='min', 
                                                   factor=0.5, 
                                                   patience=2)
    
    best_val_acc = 0.0
    patience_counter = 0
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    # Phase 1: Frozen backbone training
    for epoch in range(config.FREEZE_EPOCHS):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, epoch, config.FREEZE_EPOCHS)
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, epoch, config.FREEZE_EPOCHS)
        
        scheduler.step(val_loss)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
            print(f"  Best model saved! Val Acc: {val_acc:.4f}")
        else:
            patience_counter += 1
    
    # Phase 2: Fine-tune entire network (unfrozen backbone)
    print(f"\n Phase 2: Fine-tuning entire network (epochs {config.FREEZE_EPOCHS+1}-{config.EPOCHS})")
    model.unfreeze_backbone(unfreeze_from_layer='layer3')  # Unfreeze from layer3 onwards
    
    # Use lower learning rate for fine-tuning
    optimizer = optim.Adam(model.parameters(), 
                          lr=config.UNFREEZE_LR, 
                          weight_decay=config.WEIGHT_DECAY)
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, 
                                                   T_max=config.EPOCHS - config.FREEZE_EPOCHS)
    
    for epoch in range(config.FREEZE_EPOCHS, config.EPOCHS):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, epoch, config.EPOCHS)
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, epoch, config.EPOCHS)
        
        scheduler.step()
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
            print(f"  Best model saved! Val Acc: {val_acc:.4f}")
        else:
            patience_counter += 1
        
        if patience_counter >= config.PATIENCE:
            print(f"   Early stopping triggered")
            break
    
    # Plot training history
    plot_training_history(train_losses, val_losses, train_accs, val_accs, config.FREEZE_EPOCHS)
    
    return best_val_acc

def train_epoch(model, train_loader, criterion, optimizer, epoch, total_epochs):
    """Train for one epoch"""
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    print(f"\n Epoch {epoch+1}/{total_epochs} - Training...")
    for batch_idx, (images, labels) in enumerate(train_loader):
        if batch_idx % 20 == 0:
            print(f"   Batch {batch_idx+1}/{len(train_loader)}")
            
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
        
        if batch_idx % 20 == 0:
            print(f"     Current Loss: {loss.item():.4f}")
    
    train_acc = train_correct / train_total
    avg_train_loss = train_loss / len(train_loader)
    
    return avg_train_loss, train_acc

def validate_epoch(model, val_loader, criterion, epoch, total_epochs):
    """Validate for one epoch"""
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    
    print(f" Epoch {epoch+1}/{total_epochs} - Validation...")
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(val_loader):
            if batch_idx % 10 == 0:
                print(f"   Val Batch {batch_idx+1}/{len(val_loader)}")
                
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
    
    val_acc = val_correct / val_total
    avg_val_loss = val_loss / len(val_loader)
    
    print(f"Epoch {epoch+1}/{total_epochs}:")
    print(f"  Train Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}")
    
    torch.cuda.empty_cache()
    gc.collect()
    
    return avg_val_loss, val_acc

def plot_training_history(train_losses, val_losses, train_accs, val_accs, freeze_epochs):
    """Plot training and validation metrics with phase separation"""
    epochs = range(1, len(train_losses) + 1)
    
    plt.figure(figsize=(15, 5))
    
    # Plot losses
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, 'bo-', label='Training Loss')
    plt.plot(epochs, val_losses, 'ro-', label='Validation Loss')
    plt.axvline(x=freeze_epochs, color='gray', linestyle='--', alpha=0.7, label='Unfreeze Point')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Plot accuracies
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accs, 'bo-', label='Training Accuracy')
    plt.plot(epochs, val_accs, 'ro-', label='Validation Accuracy')
    plt.axvline(x=freeze_epochs, color='gray', linestyle='--', alpha=0.7, label='Unfreeze Point')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

# Evaluation Functions
def evaluate_model(model, test_loader, dataset):
    """Comprehensive evaluation"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    print("\n Evaluating model...")
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            if batch_idx % 10 == 0:
                print(f"   Evaluation batch {batch_idx+1}/{len(test_loader)}")
                
            images = images.to(device)
            outputs = model(images)
            probabilities = F.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probabilities.cpu().numpy())
    
    # Calculate accuracy
    accuracy = accuracy_score(all_labels, all_preds)
    
    print(f"\n Test Results:")
    print(f"Overall Accuracy: {accuracy:.4f}")
    print("\nDetailed Classification Report:")
    print(classification_report(all_labels, all_preds, 
                              target_names=dataset.labels, zero_division=0))
    
    # Plot confusion matrix
    plot_confusion_matrix(all_labels, all_preds, dataset.labels)
    
    return accuracy, all_probs

def plot_confusion_matrix(y_true, y_pred, class_names):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black")
    
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()

# Main Execution Pipeline
def main():

    print("RESNET TRANSFER LEARNING FOR DRUG SCREENING")
    print("   Using Pretrained ResNet Architecture")
    print("=" * 70)

    # Data loading and preprocessing
    processor = DataProcessor()
    extracted_dirs = processor.extract_zip_files()
    if not extracted_dirs:
        print("No ZIP files extracted. Please check file paths.")
        return
    week10_df = processor.load_and_merge_metadata()
    if len(week10_df) == 0:
        print("No data found after merging. Please check metadata files.")
        return

    # Split data strategically (by compound to avoid leakage)
    print(f"\nSplitting data for evaluation...")
    compounds = week10_df['compound'].unique()
    train_compounds, temp_compounds = train_test_split(compounds, test_size=0.4, random_state=42)
    val_compounds, test_compounds = train_test_split(temp_compounds, test_size=0.5, random_state=42)
    train_df = week10_df[week10_df['compound'].isin(train_compounds)]
    val_df = week10_df[week10_df['compound'].isin(val_compounds)]
    test_df = week10_df[week10_df['compound'].isin(test_compounds)]
    print(f"   Training: {len(train_df)} samples ({len(train_compounds)} compounds)")
    print(f"   Validation: {len(val_df)} samples ({len(val_compounds)} compounds)")
    print(f"   Test: {len(test_df)} samples ({len(test_compounds)} compounds)")

    # Create datasets with advanced augmentation
    print(f"\nCreating datasets...")
    train_dataset = PhenotypeDataset(train_df, extracted_dirs, get_transforms(True, use_advanced_augmentation=True), True)
    val_dataset = PhenotypeDataset(val_df, extracted_dirs, get_transforms(False), False)
    test_dataset = PhenotypeDataset(test_df, extracted_dirs, get_transforms(False), False)

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    print(f"   Data loaders created with batch size {config.BATCH_SIZE}")
    print(f"   Training samples per batch: {len(train_loader.dataset) // config.BATCH_SIZE}")
    print(f"   Validation samples per batch: {len(val_loader.dataset) // config.BATCH_SIZE}")

    # Initialize model
    print(f"\nInitializing ResNet model...")
    model = ResNetTransferLearning(num_classes=len(train_dataset.labels), model_name='resnet50', pretrained=True, dropout_rate=config.DROPOUT_RATE).to(device)
    print(f"   Model architecture: {model.model_name.upper()}")

    # Train model with transfer learning strategy
    best_val_acc = train_model_transfer_learning(model, train_loader, val_loader)
    print(f"\nBest Validation Accuracy: {best_val_acc:.4f} (saved to {config.MODEL_SAVE_PATH})")
    print(f"   Model training completed.")
    print("   Evaluating on test set...")

    # Evaluate model on test set
    test_accuracy, test_probs = evaluate_model(model, test_loader, test_dataset)
    print(f"   Test Accuracy: {test_accuracy:.4f}")

    print("   Training and evaluation completed successfully!")

    # Save final model state
    torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
    print(f"   Final model saved to {config.MODEL_SAVE_PATH}")

    print("   Thank you for using the ResNet Transfer Learning Pipeline!")

if __name__ == "__main__":
    main()
