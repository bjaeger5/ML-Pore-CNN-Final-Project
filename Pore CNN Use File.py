"""
Pore Analysis - Inference & Morphological Properties
Uses trained model to detect pores and extract:
- Number of pores per area
- Average area of pores
- Average feret diameter of pores
- Percentage surface coverage

WITH AUTOMATIC SCALE BAR DETECTION
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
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
    'model_path': 'C:/Users/.../Pore CNN/pore_cnn.pth',
    'output_dir': 'C:/Users/.../Pore CNN',
    'patch_size': 32,
    'inference_stride': 16,  # Finer stride for inference
    'confidence_threshold': 0.5,
    'min_pore_area_pixels': 10,  # Noise filter
    'scale_bar_default_um': 100,  # Fallback if detection fails
    'device': get_device(),
}

print(f"Device: {CONFIG['device']}\n")


class ScaleBarDetector:
    """Detect scale bar in SEM images (3-location priority search)"""

    def __init__(self, scale_bar_default_um=100):
        self.scale_bar_default_um = scale_bar_default_um
        self.locations = ['bottom_right', 'top_right', 'bottom_left']

    def detect(self, image, margin_percent=15, debug=False):
        """
        Detect scale bar in image
        Returns: (scale_bar_pixels, scale_bar_um, detection_success, location_found)
        """
        h, w = image.shape[:2]
        margin = max(h, w) // (100 // margin_percent)

        for location in self.locations:
            result = self._detect_in_region(image, location, margin, debug)
            if result[0] > 0:
                return result

        # Fallback
        return 0, self.scale_bar_default_um, False, 'none'

    def _detect_in_region(self, image, location, margin, debug):
        """Detect scale bar in a specific region"""
        h, w = image.shape[:2]

        # Define search region
        if location == 'bottom_right':
            roi = image[h - margin:h, w - margin:w]
            roi_coords = (w - margin, h - margin)
        elif location == 'top_right':
            roi = image[0:margin, w - margin:w]
            roi_coords = (w - margin, 0)
        elif location == 'bottom_left':
            roi = image[h - margin:h, 0:margin]
            roi_coords = (0, h - margin)
        else:
            return 0, self.scale_bar_default_um, False, location

        if roi.size == 0:
            return 0, self.scale_bar_default_um, False, location

        # Convert to grayscale
        if len(roi.shape) == 3:
            gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        else:
            gray = roi

        # Detect white regions (scale bars are typically white)
        _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

        # Morphological operations to enhance
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return 0, self.scale_bar_default_um, False, location

        # Find largest rectangular contour (scale bar)
        best_contour = None
        best_score = 0

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 50:  # Minimum size
                continue

            bbox = cv2.boundingRect(contour)
            x, y, bw, bh = bbox

            # Scale bar is typically long and thin
            aspect_ratio = max(bw, bh) / (min(bw, bh) + 1)
            if aspect_ratio < 2:  # Too square-like
                continue

            # Approximate with line (scale bar should be mostly straight)
            line_length = max(bw, bh)
            score = line_length / (area + 1)  # Higher score = more line-like

            if score > best_score:
                best_score = score
                best_contour = bbox

        if best_contour is None:
            return 0, self.scale_bar_default_um, False, location

        x, y, bw, bh = best_contour
        scale_bar_pixels = max(bw, bh)

        # Assume scale bar is typically 100 µm
        scale_bar_um = self.scale_bar_default_um

        if debug:
            print(f"  Scale bar detected in {location}: {scale_bar_pixels} pixels = {scale_bar_um} µm")

        return scale_bar_pixels, scale_bar_um, True, location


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


def crop_image_center(image, crop_fraction=0.5):
    h, w = image.shape[:2]
    new_h, new_w = int(h * crop_fraction), int(w * crop_fraction)
    start_y, start_x = (h - new_h) // 2, (w - new_w) // 2
    return image[start_y:start_y + new_h, start_x:start_x + new_w]


def get_feret_diameter(contour):
    """Calculate maximum Feret diameter (longest distance across object)"""
    if len(contour) < 2:
        return 0

    max_dist = 0
    for i in range(len(contour)):
        for j in range(i + 1, len(contour)):
            dist = np.linalg.norm(contour[i][0] - contour[j][0])
            max_dist = max(max_dist, dist)

    return max_dist


def detect_pores_in_image(image, model, device, patch_size=32, stride=16, threshold=0.5):
    """
    Sliding window inference to generate confidence map
    Returns: confidence_map, num_pores, pore_contours
    """
    h, w = image.shape[:2]

    # Create confidence map
    confidence_map = np.zeros((h, w), dtype=np.float32)
    count_map = np.zeros((h, w), dtype=np.float32)

    model.eval()
    with torch.no_grad():
        for y in range(0, h - patch_size, stride):
            for x in range(0, w - patch_size, stride):
                patch = image[y:y + patch_size, x:x + patch_size]
                patch_t = torch.from_numpy(patch).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0

                logits = model(patch_t)
                prob = torch.softmax(logits, dim=1)[0, 1].item()

                confidence_map[y:y + patch_size, x:x + patch_size] += prob
                count_map[y:y + patch_size, x:x + patch_size] += 1

    # Average overlapping regions
    confidence_map = np.divide(confidence_map, count_map, where=count_map > 0, out=confidence_map)

    # Convert to binary
    binary_map = (confidence_map > threshold).astype(np.uint8)

    # Remove noise with morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary_map = cv2.morphologyEx(binary_map, cv2.MORPH_CLOSE, kernel, iterations=1)
    binary_map = cv2.morphologyEx(binary_map, cv2.MORPH_OPEN, kernel, iterations=1)

    # Find connected components (pores)
    num_pores, labeled_map = cv2.connectedComponents(binary_map)
    num_pores -= 1  # Subtract background label

    # Find contours
    contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    return confidence_map, binary_map, num_pores, contours, labeled_map


def analyze_pore_properties(contours, um_per_pixel, image_shape):
    """
    Calculate morphological properties of detected pores
    Returns: list of pore dictionaries with properties
    """
    h_pix, w_pix = image_shape[:2]

    pores = []
    total_pore_area_pixels = 0

    for contour in contours:
        area_pixels = cv2.contourArea(contour)

        # Skip noise
        if area_pixels < CONFIG['min_pore_area_pixels']:
            continue

        # Area in µm²
        area_um2 = area_pixels * (um_per_pixel ** 2)

        # Feret diameter in µm
        feret_pixels = get_feret_diameter(contour)
        feret_um = feret_pixels * um_per_pixel

        # Equivalent circular diameter in µm
        equiv_diameter_um = 2 * np.sqrt(area_um2 / np.pi)

        pores.append({
            'area_pixels': area_pixels,
            'area_um2': area_um2,
            'feret_um': feret_um,
            'equiv_diameter_um': equiv_diameter_um,
        })

        total_pore_area_pixels += area_pixels

    return pores, total_pore_area_pixels


def infer_all_images(model, image_dir, output_dir, device):
    """
    Process all images and generate analysis report
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    scale_bar_detector = ScaleBarDetector(CONFIG['scale_bar_default_um'])

    image_extensions = {'.tiff', '.tif', '.jpeg', '.jpg', '.png'}
    image_paths = sorted([
        p for p in Path(image_dir).rglob('*')
        if p.suffix.lower() in image_extensions
    ])

    results = []
    scale_bar_log = []

    print("=" * 80)
    print("PORE ANALYSIS - INFERENCE & MORPHOLOGY WITH SCALE BAR DETECTION")
    print("=" * 80 + "\n")

    for img_idx, img_path in enumerate(image_paths):
        print(f"[{img_idx + 1}/{len(image_paths)}] Processing: {img_path.name}")

        # Load image
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  ERROR: Failed to load\n")
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_original = image.copy()
        image = crop_image_center(image)

        h, w = image.shape[:2]
        image_area_pixels = h * w

        # DETECT SCALE BAR
        scale_bar_pixels, scale_bar_um, detection_success, location = scale_bar_detector.detect(image, debug=True)

        if detection_success and scale_bar_pixels > 0:
            um_per_pixel = scale_bar_um / scale_bar_pixels
            print(f"  Scale bar: {scale_bar_pixels} pixels = {scale_bar_um} µm (location: {location})")
            print(f"  Resolution: {um_per_pixel:.4f} µm/pixel")
            scale_bar_log.append({
                'sample': img_path.stem,
                'detected': 'YES',
                'location': location,
                'scale_bar_pixels': scale_bar_pixels,
                'scale_bar_um': scale_bar_um,
                'um_per_pixel': um_per_pixel,
            })
        else:
            # Fallback to default
            um_per_pixel = CONFIG['scale_bar_default_um'] / 100  # Assume 100 pixels = 100 µm
            print(f"  Scale bar: NOT DETECTED - using default ({CONFIG['scale_bar_default_um']} µm)")
            print(f"  Resolution: {um_per_pixel:.4f} µm/pixel (DEFAULT)")
            scale_bar_log.append({
                'sample': img_path.stem,
                'detected': 'NO',
                'location': 'none',
                'scale_bar_pixels': 0,
                'scale_bar_um': CONFIG['scale_bar_default_um'],
                'um_per_pixel': um_per_pixel,
            })

        # Detect pores
        confidence_map, binary_map, num_pores, contours, labeled_map = detect_pores_in_image(
            image, model, device,
            patch_size=CONFIG['patch_size'],
            stride=CONFIG['inference_stride'],
            threshold=CONFIG['confidence_threshold']
        )

        # Analyze properties
        pores, total_pore_area_pixels = analyze_pore_properties(
            contours, um_per_pixel, image.shape
        )

        # Filter pores by size range (1.5-50 µm)
        pores_filtered = [p for p in pores if 1.5 <= p['equiv_diameter_um'] <= 50]

        num_pores_valid = len(pores_filtered)
        total_pore_area_valid = sum(p['area_pixels'] for p in pores_filtered)

        # Calculate statistics
        image_width_um = w * um_per_pixel
        image_height_um = h * um_per_pixel
        image_area_um2 = image_width_um * image_height_um

        pores_per_mm2 = (num_pores_valid / image_area_um2) * 1e6  # Convert µm² to mm²

        avg_pore_area = np.mean([p['area_um2'] for p in pores_filtered]) if pores_filtered else 0
        avg_feret = np.mean([p['feret_um'] for p in pores_filtered]) if pores_filtered else 0
        avg_equiv_diameter = np.mean([p['equiv_diameter_um'] for p in pores_filtered]) if pores_filtered else 0

        surface_coverage_percent = (total_pore_area_valid / image_area_pixels) * 100

        print(f"  Pores detected (all): {num_pores}")
        print(f"  Pores detected (1.5-50 µm): {num_pores_valid}")
        print(f"  Pores per mm²: {pores_per_mm2:.1f}")
        print(f"  Average pore area: {avg_pore_area:.2f} µm²")
        print(f"  Average feret diameter: {avg_feret:.2f} µm")
        print(f"  Average equivalent diameter: {avg_equiv_diameter:.2f} µm")
        print(f"  Surface coverage: {surface_coverage_percent:.2f}%\n")

        results.append({
            'sample_name': img_path.stem,
            'num_pores': num_pores_valid,
            'pores_per_mm2': pores_per_mm2,
            'avg_area_um2': avg_pore_area,
            'avg_feret_um': avg_feret,
            'avg_equiv_diameter_um': avg_equiv_diameter,
            'surface_coverage_percent': surface_coverage_percent,
            'total_pores_all': num_pores,
            'image_area_um2': image_area_um2,
            'um_per_pixel': um_per_pixel,
        })

        # Save annotated image
        annotated = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.drawContours(annotated, [c for c, p in zip(contours, pores) if 1.5 <= p['equiv_diameter_um'] <= 50], -1,
                         (0, 255, 0), 1)

        output_path = Path(output_dir) / 'annotated_images' / f"{img_path.stem}_annotated.jpg"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), annotated)

        # Save confidence map
        conf_path = Path(output_dir) / 'confidence_maps' / f"{img_path.stem}_confidence.png"
        conf_path.parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(10, 8))
        plt.imshow(confidence_map, cmap='hot')
        plt.colorbar(label='Confidence')
        plt.title(f"{img_path.stem} - Pore Confidence Map")
        plt.tight_layout()
        plt.savefig(conf_path, dpi=100, bbox_inches='tight')
        plt.close()

    # Save results to Excel
    save_results_to_excel(results, scale_bar_log, output_dir)


def save_results_to_excel(results, scale_bar_log, output_dir):
    """Save analysis results to Excel workbook"""
    wb = Workbook()

    # ==================== RESULTS SHEET ====================
    ws_results = wb.active
    ws_results.title = 'Pore Analysis'

    # Header
    headers = [
        'Sample Name',
        'Number of Pores',
        'Pores per mm²',
        'Avg Area (µm²)',
        'Avg Feret Diameter (µm)',
        'Avg Equivalent Diameter (µm)',
        'Surface Coverage (%)',
        'Total Pores (All Sizes)',
        'Image Area (µm²)',
        'Resolution (µm/pixel)',
    ]

    for col, header in enumerate(headers, 1):
        cell = ws_results.cell(row=1, column=col)
        cell.value = header
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        cell.alignment = Alignment(horizontal='center', vertical='center')

    # Data rows
    for row_idx, result in enumerate(results, 2):
        ws_results.cell(row=row_idx, column=1).value = result['sample_name']
        ws_results.cell(row=row_idx, column=2).value = result['num_pores']
        ws_results.cell(row=row_idx, column=3).value = round(result['pores_per_mm2'], 2)
        ws_results.cell(row=row_idx, column=4).value = round(result['avg_area_um2'], 2)
        ws_results.cell(row=row_idx, column=5).value = round(result['avg_feret_um'], 2)
        ws_results.cell(row=row_idx, column=6).value = round(result['avg_equiv_diameter_um'], 2)
        ws_results.cell(row=row_idx, column=7).value = round(result['surface_coverage_percent'], 2)
        ws_results.cell(row=row_idx, column=8).value = result['total_pores_all']
        ws_results.cell(row=row_idx, column=9).value = round(result['image_area_um2'], 2)
        ws_results.cell(row=row_idx, column=10).value = round(result['um_per_pixel'], 6)

    # Adjust column widths
    ws_results.column_dimensions['A'].width = 20
    for col in range(2, len(headers) + 1):
        ws_results.column_dimensions[chr(64 + col)].width = 18

    # Summary statistics
    if results:
        summary_row = len(results) + 3
        ws_results.cell(row=summary_row, column=1).value = "SUMMARY STATISTICS"
        ws_results.cell(row=summary_row, column=1).font = Font(bold=True, size=12)

        summary_data = [
            ('Mean Pores per mm²', np.mean([r['pores_per_mm2'] for r in results])),
            ('Std Dev Pores per mm²', np.std([r['pores_per_mm2'] for r in results])),
            ('Mean Pore Area (µm²)', np.mean([r['avg_area_um2'] for r in results])),
            ('Std Dev Pore Area (µm²)', np.std([r['avg_area_um2'] for r in results])),
            ('Mean Feret Diameter (µm)', np.mean([r['avg_feret_um'] for r in results])),
            ('Std Dev Feret (µm)', np.std([r['avg_feret_um'] for r in results])),
            ('Mean Equiv. Diameter (µm)', np.mean([r['avg_equiv_diameter_um'] for r in results])),
            ('Std Dev Equiv. Diameter (µm)', np.std([r['avg_equiv_diameter_um'] for r in results])),
            ('Mean Surface Coverage (%)', np.mean([r['surface_coverage_percent'] for r in results])),
            ('Std Dev Surface Coverage (%)', np.std([r['surface_coverage_percent'] for r in results])),
        ]

        for idx, (label, value) in enumerate(summary_data, 1):
            ws_results.cell(row=summary_row + idx, column=1).value = label
            ws_results.cell(row=summary_row + idx, column=2).value = round(value, 2)
            ws_results.cell(row=summary_row + idx, column=1).font = Font(italic=True)

    # ==================== SCALE BAR LOG SHEET ====================
    ws_scale = wb.create_sheet('Scale Bar Detection Log')

    scale_headers = ['Sample Name', 'Detected', 'Location', 'Scale Bar (pixels)', 'Scale Bar (µm)',
                     'Resolution (µm/pixel)']

    for col, header in enumerate(scale_headers, 1):
        cell = ws_scale.cell(row=1, column=col)
        cell.value = header
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill(start_color="70AD47", end_color="70AD47", fill_type="solid")
        cell.alignment = Alignment(horizontal='center', vertical='center')

    for row_idx, log_entry in enumerate(scale_bar_log, 2):
        ws_scale.cell(row=row_idx, column=1).value = log_entry['sample']
        ws_scale.cell(row=row_idx, column=2).value = log_entry['detected']
        ws_scale.cell(row=row_idx, column=3).value = log_entry['location']
        ws_scale.cell(row=row_idx, column=4).value = log_entry['scale_bar_pixels']
        ws_scale.cell(row=row_idx, column=5).value = log_entry['scale_bar_um']
        ws_scale.cell(row=row_idx, column=6).value = round(log_entry['um_per_pixel'], 6)

    ws_scale.column_dimensions['A'].width = 20
    for col in range(2, len(scale_headers) + 1):
        ws_scale.column_dimensions[chr(64 + col)].width = 18

    output_path = Path(output_dir) / 'pore_analysis_results.xlsx'
    wb.save(output_path)
    print("=" * 80)
    print(f"RESULTS SAVED: {output_path}")
    print("=" * 80)


if __name__ == '__main__':
    # Load model
    print("Loading trained model...\n")
    model = SimplePoreCNN().to(CONFIG['device'])
    model.load_state_dict(torch.load(CONFIG['model_path'], map_location=CONFIG['device']))

    # Run inference
    infer_all_images(
        model,
        CONFIG['image_dir'],
        CONFIG['output_dir'],
        CONFIG['device']
    )