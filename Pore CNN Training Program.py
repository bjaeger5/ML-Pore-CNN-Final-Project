"""
Pore Detection - Semi-Supervised with Pseudo-Labels (OPTIMIZED)
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt

def get_device():
    try:
        import torch_directml
        if torch_directml.is_available():
            return torch_directml.device()
    except:
        pass
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

CONFIG = {
    'image_dir': 'C:/Users/.../Pore Images',
    'mask_dir': 'C:/Users/.../Masks',
    'output_dir': 'C:/Users/.../Pore CNN',
    'model_path': 'C:/Users/.../Pore CNN/pore_cnn.pth',
    'num_epochs': 50,
    'learning_rate': 0.001,
    'batch_size': 32,
    'patch_size': 32,
    'device': get_device(),
}

print(f"Device: {CONFIG['device']}\n")

def crop_image_center(image, crop_fraction=0.5):
    h, w = image.shape[:2]
    new_h, new_w = int(h * crop_fraction), int(w * crop_fraction)
    start_y, start_x = (h - new_h) // 2, (w - new_w) // 2
    return image[start_y:start_y + new_h, start_x:start_x + new_w]

def fuzzy_match_image_to_mask(mask_stem, image_dir):
    """Find image that matches mask by extracting base sample ID"""
    base_id = mask_stem.split()[0]
    image_extensions = {'.tiff', '.tif', '.jpeg', '.jpg', '.png'}

    for img_file in Path(image_dir).rglob('*'):
        if img_file.suffix.lower() in image_extensions:
            if base_id in img_file.stem:
                return img_file
    return None

def get_progressive_confidence_threshold(epoch, num_epochs, start=0.3, end=0.7):
    """Progressive threshold: starts loose (0.3), gets stricter (0.7)"""
    progress = epoch / max(num_epochs, 1)
    threshold = start + (end - start) * progress
    return threshold

class SimplePoreCNN(nn.Module):
    """Ultra-simple CNN for patch classification"""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

class SemiSupervisedDataset(Dataset):
    """Mixed dataset with ground truth + pseudo-labeled patches (OPTIMIZED)"""

    def __init__(self, image_dir, mask_dir, patch_size=32, num_neg_per_mask=200):
        self.patches = []
        self.labels = []
        self.label_sources = []
        self.label_weights = []

        image_extensions = {'.tiff', '.tif', '.jpeg', '.jpg', '.png'}

        # ============================================
        # PHASE 1: LOAD GROUND TRUTH PATCHES (3 masks)
        # ============================================
        print("=" * 70)
        print("PHASE 1: EXTRACTING GROUND TRUTH PATCHES")
        print("=" * 70 + "\n")

        mask_files = list(Path(mask_dir).rglob('*'))
        mask_files = [m for m in mask_files if m.suffix.lower() in image_extensions]

        gt_image_paths = set()

        for mask_path in mask_files:
            print(f"Processing mask: {mask_path.name}")

            image_path = fuzzy_match_image_to_mask(mask_path.stem, image_dir)
            if not image_path:
                print(f"  Warning: No matching image found")
                continue

            gt_image_paths.add(str(image_path))
            print(f"  OK: Matched to image: {image_path.name}")

            image = cv2.imread(str(image_path))
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            if image is None or mask is None:
                print(f"  Warning: Failed to load")
                continue

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = crop_image_center(image)
            mask = crop_image_center(mask)

            h, w = image.shape[:2]

            # Extract POSITIVE patches (pores)
            pore_pixels = np.where(mask > 127)

            if len(pore_pixels[0]) == 0:
                print(f"  Warning: No pores in mask!")
                continue

            num_pore_patches = 0
            for _ in range(100):
                try:
                    idx = np.random.randint(0, len(pore_pixels[0]))
                    py, px = pore_pixels[0][idx], pore_pixels[1][idx]

                    y1 = max(0, py - patch_size // 2)
                    x1 = max(0, px - patch_size // 2)
                    y2 = min(h, y1 + patch_size)
                    x2 = min(w, x1 + patch_size)

                    if (y2 - y1) == patch_size and (x2 - x1) == patch_size:
                        patch = image[y1:y2, x1:x2]
                        patch_mask = mask[y1:y2, x1:x2]

                        pore_ratio = np.sum(patch_mask > 127) / (patch_size * patch_size)
                        if pore_ratio > 0.5:
                            self.patches.append(patch)
                            self.labels.append(1)
                            self.label_sources.append('ground_truth')
                            self.label_weights.append(1.0)
                            num_pore_patches += 1
                except:
                    pass

            print(f"  OK: Added {num_pore_patches} pore patches (GT)")

            # Extract NEGATIVE patches (background)
            bg_pixels = np.where(mask < 127)
            num_bg_patches = 0

            for _ in range(num_neg_per_mask):
                try:
                    if len(bg_pixels[0]) == 0:
                        break

                    idx = np.random.randint(0, len(bg_pixels[0]))
                    by, bx = bg_pixels[0][idx], bg_pixels[1][idx]

                    y1 = max(0, by - patch_size // 2)
                    x1 = max(0, bx - patch_size // 2)
                    y2 = min(h, y1 + patch_size)
                    x2 = min(w, x1 + patch_size)

                    if (y2 - y1) == patch_size and (x2 - x1) == patch_size:
                        patch = image[y1:y2, x1:x2]
                        patch_mask = mask[y1:y2, x1:x2]

                        pore_ratio = np.sum(patch_mask > 127) / (patch_size * patch_size)
                        if pore_ratio < 0.1:
                            self.patches.append(patch)
                            self.labels.append(0)
                            self.label_sources.append('ground_truth')
                            self.label_weights.append(1.0)
                            num_bg_patches += 1
                except:
                    pass

            print(f"  OK: Added {num_bg_patches} background patches (GT)\n")

        self.gt_patch_count = len(self.patches)

        # ============================================
        # PHASE 2: PREPARE FOR PSEUDO-LABELS
        # ============================================
        print("=" * 70)
        print("PHASE 2: PREPARING FOR PSEUDO-LABELS")
        print("=" * 70 + "\n")

        self.unlabeled_image_paths = []

        all_images = list(Path(image_dir).rglob('*'))
        all_images = [p for p in all_images if p.suffix.lower() in image_extensions]

        for img_path in all_images:
            if str(img_path) not in gt_image_paths:
                self.unlabeled_image_paths.append(img_path)

        print(f"Found {len(self.unlabeled_image_paths)} unlabeled images for pseudo-labeling\n")

        print("=" * 70)
        print("DATASET SUMMARY:")
        print(f"  Ground truth patches: {self.gt_patch_count}")
        print(f"  Unlabeled images: {len(self.unlabeled_image_paths)}")
        print("=" * 70 + "\n")

    def add_pseudo_labels(self, model, device, epoch, num_epochs, patch_size=32):
        """
        Generate pseudo-labels from unlabeled images using current model
        OPTIMIZED: Larger stride, limited patches per image
        """
        model.eval()
        threshold = get_progressive_confidence_threshold(epoch, num_epochs)

        num_pseudo_pores = 0
        num_pseudo_bg = 0
        num_images_processed = 0

        print(f"\n  Generating pseudo-labels (epoch {epoch + 1}, threshold={threshold:.3f})...")
        print(f"  Using stride=64 (larger = fewer patches)\n")

        for img_idx, img_path in enumerate(self.unlabeled_image_paths):
            if img_idx % 20 == 0:
                print(f"    Processing image {img_idx + 1}/{len(self.unlabeled_image_paths)}...")

            image = cv2.imread(str(img_path))
            if image is None:
                continue

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = crop_image_center(image)

            h, w = image.shape[:2]
            patches_this_image = 0

            # Slide window with LARGER stride (64 instead of 16 = 16x fewer patches)
            with torch.no_grad():
                for y in range(0, h - patch_size, 64):
                    for x in range(0, w - patch_size, 64):
                        patch = image[y:y+patch_size, x:x+patch_size]
                        patch_t = torch.from_numpy(patch).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0

                        logits = model(patch_t)
                        prob = torch.softmax(logits, dim=1)[0, 1].item()

                        # Pseudo-label if confident
                        if prob > threshold:
                            # Pore
                            self.patches.append(patch)
                            self.labels.append(1)
                            self.label_sources.append('pseudo_label')
                            self.label_weights.append(0.5)
                            num_pseudo_pores += 1
                            patches_this_image += 1
                        elif prob < (1 - threshold):
                            # Background
                            self.patches.append(patch)
                            self.labels.append(0)
                            self.label_sources.append('pseudo_label')
                            self.label_weights.append(0.5)
                            num_pseudo_bg += 1
                            patches_this_image += 1

            if patches_this_image > 0:
                num_images_processed += 1

        print(f"\n  OK: Generated {num_pseudo_pores} pseudo-pore patches")
        print(f"  OK: Generated {num_pseudo_bg} pseudo-background patches")
        print(f"  OK: Processed {num_images_processed} images")
        print(f"  Total dataset size: {len(self.patches)}")

        gt_count = self.gt_patch_count
        pseudo_count = len(self.patches) - self.gt_patch_count
        print(f"  Ratio GT:Pseudo = {gt_count}:{pseudo_count}\n")

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        patch = torch.from_numpy(self.patches[idx]).permute(2, 0, 1).float() / 255.0
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        weight = torch.tensor(self.label_weights[idx], dtype=torch.float32)
        return patch, label, weight

def save_epoch_visualization(model, dataset, epoch, output_dir, device, patch_size=32):
    """Save a visual check after each epoch"""
    model.eval()

    # Sample from GT and pseudo separately
    gt_indices = [i for i, src in enumerate(dataset.label_sources) if src == 'ground_truth']
    pseudo_indices = [i for i, src in enumerate(dataset.label_sources) if src == 'pseudo_label']

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Row 1: Ground truth samples
    for col in range(3):
        if gt_indices:
            idx = np.random.choice(gt_indices)
            patch, label, weight = dataset[idx]
            patch_np = (patch.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)

            with torch.no_grad():
                logits = model(patch.unsqueeze(0).to(device))
                prob = torch.softmax(logits, dim=1)[0, 1].item()

            true_label = "Pore" if label == 1 else "BG"
            pred_label = "Pore" if prob > 0.5 else "BG"

            axes[0, col].imshow(patch_np)
            axes[0, col].set_title(f"GT: {true_label}\nPred: {pred_label} ({prob:.2f})")
            axes[0, col].axis('off')

    # Row 2: Pseudo-label samples
    for col in range(3):
        if pseudo_indices:
            idx = np.random.choice(pseudo_indices)
            patch, label, weight = dataset[idx]
            patch_np = (patch.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)

            with torch.no_grad():
                logits = model(patch.unsqueeze(0).to(device))
                prob = torch.softmax(logits, dim=1)[0, 1].item()

            pseudo_label = "Pore" if label == 1 else "BG"
            pred_label = "Pore" if prob > 0.5 else "BG"

            axes[1, col].imshow(patch_np)
            axes[1, col].set_title(f"Pseudo: {pseudo_label}\nPred: {pred_label} ({prob:.2f})")
            axes[1, col].axis('off')

    fig.suptitle(f'Epoch {epoch + 1} - Ground Truth (top) vs Pseudo-Labels (bottom)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    monitor_dir = Path(output_dir) / 'epoch_monitoring'
    monitor_dir.mkdir(parents=True, exist_ok=True)

    save_path = monitor_dir / f'epoch_{epoch + 1:03d}.png'
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()

    print(f"  SAVED: epoch {epoch + 1} visualization")

def train():
    """Semi-supervised training with pseudo-labels (OPTIMIZED)"""

    Path(CONFIG['output_dir']).mkdir(parents=True, exist_ok=True)

    # Create dataset (GT only initially)
    print("=" * 70)
    print("SEMI-SUPERVISED LEARNING WITH PSEUDO-LABELS")
    print("=" * 70 + "\n")

    dataset = SemiSupervisedDataset(
        CONFIG['image_dir'],
        CONFIG['mask_dir'],
        patch_size=CONFIG['patch_size']
    )

    if dataset.gt_patch_count < 50:
        print("ERROR: NOT ENOUGH GROUND TRUTH PATCHES! Need at least 50")
        return

    # Create model
    model = SimplePoreCNN().to(CONFIG['device'])
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])
    criterion = nn.CrossEntropyLoss(reduction='none')

    print("=" * 70)
    print("TRAINING START")
    print("=" * 70 + "\n")

    for epoch in range(CONFIG['num_epochs']):
        # Generate pseudo-labels every 5 epochs (not every epoch!)
        if epoch > 0 and epoch % 5 == 0:
            dataset.add_pseudo_labels(model, CONFIG['device'], epoch, CONFIG['num_epochs'])

        # Create new loader
        loader = DataLoader(
            dataset,
            batch_size=CONFIG['batch_size'],
            shuffle=True,
            drop_last=False
        )

        # Train
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for images, labels, weights in loader:
            images, labels, weights = images.to(CONFIG['device']), labels.to(CONFIG['device']), weights.to(CONFIG['device'])

            optimizer.zero_grad()
            outputs = model(images)

            # Apply per-sample weights
            losses = criterion(outputs, labels)
            weighted_losses = losses * weights
            loss = weighted_losses.mean()

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            with torch.no_grad():
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

        accuracy = 100 * correct / total
        avg_loss = total_loss / len(loader)

        gt_count = dataset.gt_patch_count
        pseudo_count = len(dataset.patches) - dataset.gt_patch_count

        print(f"Epoch {epoch + 1}/{CONFIG['num_epochs']}")
        print(f"  Loss: {avg_loss:.4f}, Accuracy: {accuracy:.1f}%")
        print(f"  Dataset: {gt_count} GT patches, {pseudo_count} pseudo patches")

        # Save visualization every 5 epochs
        if (epoch + 1) % 5 == 0:
            save_epoch_visualization(model, dataset, epoch, CONFIG['output_dir'], CONFIG['device'])

    torch.save(model.state_dict(), CONFIG['model_path'])
    print(f"\nOK: Model saved to {CONFIG['model_path']}")

    # Test on sliding window
    print("\n" + "=" * 70)
    print("TESTING ON FULL IMAGES")
    print("=" * 70 + "\n")

    model.eval()
    image_extensions = {'.tiff', '.tif', '.jpeg', '.jpg', '.png'}
    image_paths = sorted([
        p for p in Path(CONFIG['image_dir']).rglob('*')
        if p.suffix.lower() in image_extensions
    ])

    for img_path in image_paths[:10]:
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = crop_image_center(image)

        h, w = image.shape[:2]
        patch_size = CONFIG['patch_size']
        stride = 64

        pred_map = np.zeros((h, w), dtype=np.float32)

        with torch.no_grad():
            for y in range(0, h - patch_size, stride):
                for x in range(0, w - patch_size, stride):
                    patch = image[y:y+patch_size, x:x+patch_size]
                    patch_t = torch.from_numpy(patch).permute(2, 0, 1).float().unsqueeze(0).to(CONFIG['device']) / 255.0

                    logits = model(patch_t)
                    prob = torch.softmax(logits, dim=1)[0, 1].item()
                    pred_map[y:y+patch_size, x:x+patch_size] = max(pred_map[y:y+patch_size, x:x+patch_size], prob)

        threshold = 0.5
        binary_pred = (pred_map > threshold).astype(np.uint8)
        num_pores, _ = cv2.connectedComponents(binary_pred)

        print(f"{img_path.name}:")
        print(f"  Detected {num_pores - 1} pores")
        if np.any(pred_map > 0):
            print(f"  Mean confidence: {pred_map[pred_map > 0].mean():.3f}\n")

if __name__ == '__main__':
    train()