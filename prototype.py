import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import os
import glob


class BioAnalysisApp:
    def __init__(self, root):
        self.root = root
        self.root.title("BourbonAI v4 - Pro Segmentation")
        self.root.geometry("1400x900")

        self.image_files = []
        self.current_idx = 0
        self.original_image = None
        self.processed_image = None

        # Set Default Path
        default_path = r"C:\Users\Monish V\OneDrive\Documents\RANDOM_PROJECTS\NFU_Lab_Pro\Sample"
        if os.path.exists(default_path):
            self.load_images_from_folder(default_path)

        # --- GUI LAYOUT ---
        self.panel = tk.Frame(root, width=350, bg="#e8ecef", relief=tk.RAISED, bd=2)
        self.panel.pack(side=tk.LEFT, fill=tk.Y)

        tk.Label(self.panel, text="🔬 Bio-Lab v4 (Watershed)", font=("Arial", 16, "bold"), bg="#e8ecef",
                 fg="#2c3e50").pack(pady=15)

        tk.Button(self.panel, text="📂 Load Folder", command=self.browse_folder, bg="#bdc3c7").pack(fill=tk.X, padx=10,
                                                                                                   pady=5)

        # --- PARAMETERS ---
        param_frame = tk.LabelFrame(self.panel, text="Segmentation Parameters", bg="#e8ecef",
                                    font=("Arial", 10, "bold"))
        param_frame.pack(fill=tk.X, padx=10, pady=10)

        # 1. Block Size for Adaptive Threshold
        self.create_slider(param_frame, "Adaptive Block Size (Odd)", 11, 151, 51)
        self.block_slider = self.last_slider

        # 2. Distance Transform Threshold (Controls cell splitting)
        self.create_slider(param_frame, "Distance Peak % (Splitting)", 1, 99, 40)
        self.dist_slider = self.last_slider

        # 3. Min Area Filter
        self.create_slider(param_frame, "Min Cell Area", 10, 2000, 200)
        self.area_slider = self.last_slider

        # 4. Filter Options
        filter_frame = tk.LabelFrame(self.panel, text="Analysis Target", bg="#e8ecef", font=("Arial", 10, "bold"))
        filter_frame.pack(fill=tk.X, padx=10, pady=10)

        self.target_mode = tk.StringVar(value="All Cells")
        tk.Radiobutton(filter_frame, text="All Cells (RBCs & WBCs)", variable=self.target_mode, value="All Cells",
                       command=self.process_image, bg="#e8ecef").pack(anchor="w")
        tk.Radiobutton(filter_frame, text="Only Purple WBCs", variable=self.target_mode, value="WBC Only",
                       command=self.process_image, bg="#e8ecef").pack(anchor="w")

        # Navigation
        nav_frame = tk.Frame(self.panel, bg="#e8ecef")
        nav_frame.pack(fill=tk.X, pady=20)
        tk.Button(nav_frame, text="◀ Prev", command=self.prev_image, width=12).pack(side=tk.LEFT, padx=10)
        tk.Button(nav_frame, text="Next ▶", command=self.next_image, width=12).pack(side=tk.RIGHT, padx=10)

        # Stats
        self.stats_label = tk.Label(self.panel, text="Ready", font=("Consolas", 11), justify=tk.LEFT, bg="white",
                                    relief=tk.SUNKEN, bd=2)
        self.stats_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Display
        self.canvas_frame = tk.Frame(root, bg="#1e1e1e")
        self.canvas_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.image_label = tk.Label(self.canvas_frame, bg="#1e1e1e")
        self.image_label.pack(expand=True)

        if self.image_files: self.process_image()

    def create_slider(self, parent, label, min_val, max_val, default):
        tk.Label(parent, text=label, bg="#e8ecef", font=("Arial", 9)).pack(anchor="w", padx=5)
        slider = tk.Scale(parent, from_=min_val, to=max_val, orient=tk.HORIZONTAL,
                          command=lambda x: self.process_image())
        slider.set(default)
        slider.pack(fill=tk.X, padx=5)
        self.last_slider = slider

    def browse_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.load_images_from_folder(folder)
            self.current_idx = 0
            self.process_image()

    def load_images_from_folder(self, folder):
        extensions = ['*.png', '*.jpg', '*.jpeg', '*.tif', '*.bmp']
        self.image_files = []
        for ext in extensions:
            self.image_files.extend(glob.glob(os.path.join(folder, ext)))
        self.image_files.sort()
        print(f"Loaded {len(self.image_files)} images.")

    def next_image(self):
        if not self.image_files: return
        self.current_idx = (self.current_idx + 1) % len(self.image_files)
        self.process_image()

    def prev_image(self):
        if not self.image_files: return
        self.current_idx = (self.current_idx - 1 + len(self.image_files)) % len(self.image_files)
        self.process_image()

    def process_image(self):
        if not self.image_files: return
        path = self.image_files[self.current_idx]
        img = cv2.imread(path)
        if img is None: return
        self.original_image = img.copy()

        # Resize for display and consistent processing
        h, w = img.shape[:2]
        target_h = 700
        ratio = target_h / h
        img_small = cv2.resize(img, (int(w * ratio), target_h))
        output_img = img_small.copy()

        # --- NEW LOGIC PIPELINE ---

        # 1. Convert to Grayscale
        gray = cv2.cvtColor(img_small, cv2.COLOR_BGR2GRAY)

        # 2. Noise Removal
        blurred = cv2.medianBlur(gray, 5)

        # 3. Adaptive Thresholding (Crucial for uneven lighting)
        block_size = self.block_slider.get()
        if block_size % 2 == 0: block_size += 1  # Must be odd

        # Binarize image. Cells become white, background black.
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size,
                                       2)

        # 4. Morphological Operations (Clean up the binary image)
        kernel = np.ones((3, 3), np.uint8)
        # Remove small noise
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        # Close small holes inside cells
        closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel, iterations=2)

        # 5. Watershed Preparation
        # Sure background
        sure_bg = cv2.dilate(closing, kernel, iterations=3)

        # Distance Transform to find sure foreground (cell centers)
        dist_transform = cv2.distanceTransform(closing, cv2.DIST_L2, 5)

        dist_percent = self.dist_slider.get() / 100.0
        ret, sure_fg = cv2.threshold(dist_transform, dist_percent * dist_transform.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)

        # Unknown region
        unknown = cv2.subtract(sure_bg, sure_fg)

        # 6. Apply Watershed
        ret, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1  # Background is 1
        markers[unknown == 255] = 0  # Unknown is 0

        markers = cv2.watershed(img_small, markers)

        # --- ANALYSIS AND DRAWING ---
        count = 0
        total_pixels = 0
        min_area = self.area_slider.get()

        target = self.target_mode.get()

        # If targeting WBCs, create an HSV mask to find purple
        if target == "WBC Only":
            hsv = cv2.cvtColor(img_small, cv2.COLOR_BGR2HSV)
            # Define range for purple/blue stains
            lower_purple = np.array([110, 50, 50])
            upper_purple = np.array([170, 255, 255])
            purple_mask = cv2.inRange(hsv, lower_purple, upper_purple)

        unique_markers = np.unique(markers)
        for mark in unique_markers:
            if mark <= 1: continue  # Skip background and borders

            # Isolate specific cell
            cell_mask = np.uint8(markers == mark) * 255

            # Find contour of the isolated cell
            contours, _ = cv2.findContours(cell_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > min_area:

                    # Target Filtering Logic
                    if target == "WBC Only":
                        # Check if this contour contains purple
                        mask_wbc = np.zeros_like(gray)
                        cv2.drawContours(mask_wbc, [cnt], -1, 255, -1)
                        overlap = cv2.bitwise_and(purple_mask, purple_mask, mask=mask_wbc)
                        # If very little purple inside, skip it
                        if cv2.countNonZero(overlap) < (area * 0.2):
                            continue

                    count += 1
                    total_pixels += area

                    # Draw solid outline
                    color = (0, 255, 0) if target == "All Cells" else (255, 0, 255)  # Green or Magenta
                    cv2.drawContours(output_img, [cnt], -1, color, 2)

                    # Draw center point
                    M = cv2.moments(cnt)
                    if M["m00"] != 0:
                        cX = int(M["m10"] / M["m00"])
                        cY = int(M["m01"] / M["m00"])
                        cv2.circle(output_img, (cX, cY), 2, (0, 0, 255), -1)

        # Update Display
        img_rgb = cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB)
        im_pil = Image.fromarray(img_rgb)
        imgtk = ImageTk.PhotoImage(image=im_pil)
        self.image_label.configure(image=imgtk)
        self.image_label.image = imgtk

        stats_text = (
            f"File: {os.path.basename(path)}\n"
            f"----------------------\n"
            f"Target: {target}\n"
            f"Adaptive Block: {block_size}\n"
            f"Split %: {self.dist_slider.get()}%\n"
            f"Min Area: {min_area}\n"
            f"----------------------\n"
            f"CELL COUNT: {count}\n"
            f"TOTAL AREA: {int(total_pixels)} px\n"
            f"AVG SIZE: {int(total_pixels / count) if count > 0 else 0} px"
        )
        self.stats_label.config(text=stats_text)


if __name__ == "__main__":
    root = tk.Tk()
    app = BioAnalysisApp(root)
    root.mainloop()