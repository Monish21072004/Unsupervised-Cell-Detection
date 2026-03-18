from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import base64
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    file_bytes = np.fromfile(file, np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({'error': 'Invalid image format'}), 400

    # Retrieve parameters from the new UI
    is_auto = request.form.get('auto_tune') == 'true'
    blur_size = int(request.form.get('blur_size', 5))
    edge_sens = int(request.form.get('edge_sens', 30))
    close_size = int(request.form.get('close_size', 15))
    min_area = int(request.form.get('min_area', 200))
    num_varieties = int(request.form.get('num_varieties', 2))

    # Auto-Tune Baseline overrides for Phase-Contrast
    if is_auto:
        blur_size = 5
        close_size = 21  # Larger bridge for these specific cells
        min_area = 250

    if blur_size % 2 == 0: blur_size += 1

    h, w = img.shape[:2]
    target_h = 700
    ratio = target_h / h
    img_small = cv2.resize(img, (int(w * ratio), target_h))
    output_img = img_small.copy()

    # 1. Grayscale & Denoise
    gray = cv2.cvtColor(img_small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)

    # ==========================================
    # PHASE 1: GRADIENT-BASED SEGMENTATION
    # ==========================================

    # 2. Sobel Edge Detection (Find the cell membranes/halos)
    sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(sobelx, sobely)
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    # Auto-Tune Edge Sensitivity based on mean gradient of the image
    if is_auto:
        mean_mag = np.mean(magnitude)
        edge_sens = int(mean_mag + 15)  # Dynamically set threshold above the noise floor

    # 3. Threshold the Edges
    _, edge_mask = cv2.threshold(magnitude, edge_sens, 255, cv2.THRESH_BINARY)

    # 4. Morphological Bridging (Connect the broken dashed lines of the cell walls)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    closed_edges = cv2.morphologyEx(edge_mask, cv2.MORPH_CLOSE, kernel)

    # 5. Flood Fill the Cells (Find contours of the closed edges and fill them)
    contours_raw, _ = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    filled_mask = np.zeros_like(gray)
    valid_contours = []

    count = 0
    total_pixels = 0
    cell_features = []

    # ==========================================
    # PHASE 2: MORPHOLOGICAL GMM CLASSIFICATION
    # ==========================================

    for cnt in contours_raw:
        area = cv2.contourArea(cnt)
        if area > min_area:
            count += 1
            total_pixels += area
            valid_contours.append(cnt)

            # Fill the mask to create a solid cell
            cv2.drawContours(filled_mask, [cnt], -1, 255, -1)

            # Feature Extraction (Since color is uniform, we use shape logic)
            # 1. Circularity
            perimeter = cv2.arcLength(cnt, True)
            circularity = 4 * np.pi * (area / (perimeter * perimeter)) if perimeter > 0 else 0

            # 2. Aspect Ratio (Elongation)
            x, y, w_box, h_box = cv2.boundingRect(cnt)
            aspect_ratio = float(w_box) / h_box if h_box > 0 else 0

            # 3. Membrane Density (How sharp was the halo around this specific cell)
            cell_specific_mask = np.zeros_like(gray)
            cv2.drawContours(cell_specific_mask, [cnt], -1, 255, -1)
            mean_edge_intensity = cv2.mean(magnitude, mask=cell_specific_mask)[0]

            # 4D Tensor for GMM
            cell_features.append([area, circularity, aspect_ratio, mean_edge_intensity])

    # Execute GMM Clustering
    type_counts = {}
    if count > 0:
        if num_varieties > 1 and count >= num_varieties:
            scaler = StandardScaler()
            normalized_features = scaler.fit_transform(cell_features)
            gmm = GaussianMixture(n_components=num_varieties, covariance_type='full', random_state=42)
            labels = gmm.fit_predict(normalized_features)
        else:
            labels = [0] * count

        # Render Colors
        draw_colors = [(20, 184, 166), (244, 63, 94), (234, 179, 8), (6, 182, 212), (168, 85, 247)]
        hex_colors = ["#14b8a6", "#f43f5e", "#eab308", "#06b6d4", "#a855f7"]

        for i, cnt in enumerate(valid_contours):
            cluster_id = labels[i]
            color = draw_colors[cluster_id % len(draw_colors)]

            if cluster_id not in type_counts:
                type_counts[cluster_id] = {'count': 0, 'hex': hex_colors[cluster_id % len(hex_colors)]}
            type_counts[cluster_id]['count'] += 1

            # Draw Contour and Center
            cv2.drawContours(output_img, [cnt], -1, color, 2)
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                cv2.circle(output_img, (cX, cY), 3, (255, 255, 255), -1)

    sorted_types = sorted(type_counts.items(), key=lambda item: item[1]['count'], reverse=True)
    breakdown_list = [{"name": f"Morphotype {idx + 1}", "count": v['count'], "color": v['hex']} for idx, (k, v) in
                      enumerate(sorted_types)]

    # New Histogram: Show Gradient Edge Distribution instead of plain color density
    hist = cv2.calcHist([magnitude], [0], None, [256], [0, 256])
    hist_data = [int(val[0]) for val in hist]

    _, buffer = cv2.imencode('.jpg', output_img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    avg_size = int(total_pixels / count) if count > 0 else 0

    return jsonify({
        'image': img_base64,
        'count': count,
        'area': int(total_pixels),
        'avg_size': avg_size,
        'histogram': hist_data,
        'breakdown': breakdown_list,
        'params': {
            'blur_size': blur_size,
            'edge_sens': edge_sens,
            'close_size': close_size,
            'min_area': min_area
        }
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)