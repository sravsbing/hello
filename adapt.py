#!/usr/bin/env python3
"""
Vertical Line Profile Analyzer  (step-by-step, with visual output)
--------------------------------------------------------------------
WHAT THIS DOES (in order):
  1. Load the ORIGINAL image.
  2. Run Hough Line Detection to find the vertical line (your tuned params).
     -> If no line is found, it prints "No vertical line detected" and stops.
     -> If found, the line is drawn on a SEPARATE copy of the image, only
        for you to visually confirm it. It never touches the real pixels
        used for the math below.
  3. Crop the ROI strip: center_x - 10  to  center_x + 10  (21 px wide),
     taken from the ORIGINAL grayscale image (untouched pixels).
  4. Print how many rows (height) are in that strip.
  5. Sum pixel values across the strip, for every row -> one signal.
  6. Compute 1st and 2nd order differences of that signal.
  7. Save an image + a plot for every remaining step, so you can inspect each stage.

All output files are saved into the folder set by OUTPUT_DIR below.
"""

import os
import csv
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

# ============================================================
# SETTINGS  (your tuned Hough parameters)
# ============================================================
IMAGE_PATH   = "img7.png"     # <-- change this to your real image file
OUTPUT_DIR   = "output_steps"       # all step images/plots get saved here

CANNY_LOW    = 76
CANNY_HIGH   = 17                   # note: normally low < high; yours is reversed
RHO          = 1
THETA_DEG    = 1
HOUGH_THRESH = 50
MIN_LINE_LEN = 50
MAX_LINE_GAP = 10

STRIP_HALF_WIDTH = 10               # -10 to +10 pixels around center

# Savitzky-Golay smoothing (used both for visualization AND the residual algorithm)
SG_WINDOW    = 50                   # window length (auto-adjusted to odd/valid internally)
SG_POLYORDER = 3                    # polynomial order

# ------------------------------------------------------------
# NEW: Dark-region detection settings (based on Residual = |RowSum - SavGol|)
# ------------------------------------------------------------
DIFF_THRESHOLD       = 15           # <-- user-changeable fixed threshold on residual
MIN_CONSECUTIVE_ONES = 3            # minimum run length (rows) to keep a region
MERGE_GAP            = 5            # merge two detected regions if the gap between
                                     # them is <= this many rows (prevents one real
                                     # dark band from being reported as many tiny ones)

# ------------------------------------------------------------
# NEW: Batch processing settings
# ------------------------------------------------------------
# Folder layout expected when BATCH_MODE = True:
#   BATCH_ROOT_DIR/
#       exp1/
#           image1.png
#           image2.png
#       exp2/
#           image1.png
#           ...
# Every image inside every experiment sub-folder is run through the
# EXACT SAME pipeline as a single image (nothing in the algorithm
# changes) — only the input/output paths differ per image.
BATCH_MODE       = False            # <-- set True to process a whole folder of experiments
BATCH_ROOT_DIR   = "batch_input"    # folder containing exp1/, exp2/, ... sub-folders
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


# ============================================================
# STEP 1: Load original image
# ============================================================
def load_image(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Image not found: {path}")

    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"OpenCV could not read image (bad format?): {path}")

    # Match the GUI's working resolution (max 700x500) so the tuned
    # Hough params (thresholds, min line len, max gap) behave the same
    # way they did when you tuned them in the GUI.
    max_w, max_h = 700, 500
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h)
    if scale < 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        print(f"[Step 1] Resized image to match GUI scale: {new_w}x{new_h} (scale={scale:.4f})")

    print(f"[Step 1] Loaded image: {path}")
    print(f"          Size (H x W x Channels): {img.shape}")
    return img


# ============================================================
# STEP 2: Grayscale + Canny edges (internal only, nothing saved)
# ============================================================
def to_edges(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    return gray, edges


# ============================================================
# STEP 3: Hough line detection -> find the vertical line
#         (used ONLY for display of the detected line;
#          does not alter the real pixel data)
# ============================================================
def find_vertical_line(edges, img_shape):
    h, w = img_shape[:2]
    theta = THETA_DEG * np.pi / 180.0
    print("\n----- Hough Parameters -----")
    print("RHO =", RHO)
    print("THETA =", THETA_DEG)
    print("THRESHOLD =", HOUGH_THRESH)
    print("MIN_LINE_LEN =", MIN_LINE_LEN)
    print("MAX_LINE_GAP =", MAX_LINE_GAP)

    lines = cv2.HoughLinesP(edges, RHO, theta, HOUGH_THRESH,
                             minLineLength=MIN_LINE_LEN,
                             maxLineGap=MAX_LINE_GAP)

    if lines is None:
        print("[Step 3] No Hough lines found.")
        return None, None

    print("Total Hough lines detected:", len(lines))
    # Draw all detected Hough lines on ONE image
    all_lines_img = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    for line in lines:
        x1, y1, x2, y2 = line[0]
        cv2.line(all_lines_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    save_image(os.path.join(OUTPUT_DIR, "03_all_hough_lines.png"), all_lines_img)

    best_line = None
    best_verticality = -1
    for i, line in enumerate(lines):
        x1, y1, x2, y2 = line[0]
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)

        print(f"Line {i+1}: ({x1},{y1}) -> ({x2},{y2}) dx={dx} dy={dy}")

        if dy < dx:
            continue

        verticality = dy / (dx + 1)
        if verticality > best_verticality:
            best_verticality = verticality
            best_line = (x1, y1, x2, y2)

    if best_line is None:
        print("No sufficiently vertical line found.")
        return None, None

    x1, y1, x2, y2 = best_line
    center_x = int(round((x1 + x2) / 2))
    # Keep center_x safely inside the image bounds
    center_x = max(0, min(w - 1, center_x))

    print(f"[Step 3] Detected vertical line: ({x1},{y1}) -> ({x2},{y2})")
    print(f"          Using center_x = {center_x}")
    return center_x, best_line


# ============================================================
# STEP 4: Crop the ROI strip from the ORIGINAL grayscale image
# ============================================================
def crop_strip(gray, center_x, half_width=STRIP_HALF_WIDTH):
    h, w = gray.shape[:2]
    x_start = max(0, center_x - half_width)
    x_end   = min(w, center_x + half_width + 1)   # +1 so +10 column is included

    strip = gray[:, x_start:x_end].copy()          # untouched real pixels
    print(f"[Step 4] Cropped ROI strip: columns [{x_start}:{x_end}] "
          f"(width = {strip.shape[1]} px)")
    print(f"ROI Width : {strip.shape[1]} pixels")
    print(f"ROI Height: {strip.shape[0]} rows")
    print(f"Rows analysed: 0 to {strip.shape[0]-1}")
    return strip, x_start, x_end


# ============================================================
# STEP 5: Sum pixels across the strip, per row
# ============================================================
def row_sums_of_strip(strip):
    # Cast to signed 64-bit BEFORE summing. Without this, pixel values (uint8)
    # sum into an unsigned type, and np.diff() on unsigned numbers wraps
    # around to huge numbers (e.g. 18446744073709551605) instead of showing
    # a normal negative difference. This bug was caught during testing.
    row_sums = strip.astype(np.int64).sum(axis=1)
    print(f"[Step 5] Computed row sums. Total rows summed: {len(row_sums)}")
    
    return row_sums


# ============================================================
# STEP 6: 1st and 2nd order differences
# ============================================================
def order_differences(row_sums):
    diff1 = np.diff(row_sums, n=1)
    diff2 = np.diff(row_sums, n=2)
    print(f"[Step 6] Computed 1st order difference (length {len(diff1)}) "
          f"and 2nd order difference (length {len(diff2)}).")
   
    return diff1, diff2


# ============================================================
# NEW STEP: Compute Residual = |RowSum - Savitzky-Golay|
# ============================================================
def compute_residual(row_sums):
    """
    Computes the Savitzky-Golay smoothed version of the row-sum signal,
    and the RESIDUAL between the raw signal and the smoothed trend:
        Residual = abs(RowSum - SavitzkyGolay)

    A wide SG_WINDOW (see settings) makes the smoothed curve follow only
    the slow/overall trend, so any local dark band shows up as a clear
    residual spike instead of being absorbed into the smoothing.

    Returns (smoothed, residual). If smoothing is not possible (signal
    too short), smoothed is None and residual is an array of zeros.
    """
    row_sums = np.asarray(row_sums, dtype=np.float64)
    smoothed = apply_savgol(row_sums)

    if smoothed is None:
        print("[Residual] Savitzky-Golay smoothing unavailable "
              "(signal too short) — residual set to zeros.")
        residual = np.zeros_like(row_sums)
    else:
        residual = smoothed - row_sums
        residual[residual < 0] = 0

    print(f"[Residual] Computed residual signal (length {len(residual)}).")
    return smoothed, residual

def adaptive_threshold(residual, k=3):

    residual = np.asarray(residual)

    median = np.median(residual)

    mad = np.median(np.abs(residual - median))

    sigma = 1.4826 * mad

    threshold = median + k * sigma

    threshold = max(threshold, 15)

    print(f"Adaptive Threshold = {threshold:.2f}")

    return threshold
# ============================================================
# NEW STEP: Binarize the residual signal using DIFF_THRESHOLD
# ============================================================
def binarize_residual(residual, threshold=DIFF_THRESHOLD):
    """
    Converts the residual signal into a binary (0/1) signal:
        Binary = 1  if Residual >= threshold
        Binary = 0  otherwise
    Vectorized with NumPy.
    """
    binary = (np.asarray(residual) >= threshold).astype(int)
    print(f"[Residual] Binarized residual signal using threshold = {threshold}")
    return binary


# ============================================================
# NEW STEP: Detect consecutive runs of 1's in the binary signal
# ============================================================
def detect_raw_runs(binary):
    """
    Finds ALL consecutive runs of 1's in `binary` (no length filtering
    yet) and returns a list of (start_row, end_row) tuples (inclusive).
    """
    binary = np.asarray(binary)
    if binary.size == 0:
        return []

    # Pad with zeros on both ends so run boundaries are always found by diff
    padded = np.concatenate(([0], binary, [0]))
    diffs = np.diff(padded)

    run_starts = np.where(diffs == 1)[0]        # 0 -> 1 transitions
    run_ends   = np.where(diffs == -1)[0] - 1    # 1 -> 0 transitions (inclusive end)

    return [(int(s), int(e)) for s, e in zip(run_starts, run_ends)]


def merge_close_regions(regions, max_gap=MERGE_GAP):
    """
    Merges regions that are separated by a gap of <= max_gap rows.
    This is what makes detection ROBUST: a single real dark band often
    produces several short/broken runs (edges catching the threshold,
    a dip in the middle as the smoothed curve "catches up"). Without
    merging, one real region gets reported as many fragmented ones.
    """
    if not regions:
        return []

    regions = sorted(regions, key=lambda r: r[0])
    merged = [regions[0]]

    for start, end in regions[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end - 1 <= max_gap:
            # Close enough to the previous region -> merge them
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))

    return merged


def filter_regions_by_length(regions, min_len=MIN_CONSECUTIVE_ONES):
    """Keeps only regions whose length (rows) is >= min_len."""
    return [(s, e) for (s, e) in regions if (e - s + 1) >= min_len]


def detect_consecutive_regions(binary, min_len=MIN_CONSECUTIVE_ONES,
                                max_gap=MERGE_GAP):
    """
    Full robust region-detection pipeline:
        1. Find every raw run of 1's.
        2. Merge runs that are close together (gap <= max_gap).
        3. Drop anything still shorter than min_len.
    Returns a list of (start_row, end_row) inclusive tuples.
    """
    raw_runs = detect_raw_runs(binary)
    merged   = merge_close_regions(raw_runs, max_gap)
    regions  = filter_regions_by_length(merged, min_len)
    return regions


# ============================================================
# NEW STEP: Segment (tint) detected regions on the ORIGINAL image
#           -- NO bounding boxes, a soft color overlay only --
# ============================================================
def segment_detected_regions(img, x_start, x_end, regions,
                              color=(0, 0, 255), alpha=0.45):
    """
    Produces a copy of the ORIGINAL image with the pixels belonging to
    each detected region tinted (semi-transparent color overlay) —
    i.e. a segmentation mask, not an outlined rectangle.
    Only the ROI strip columns (x_start:x_end) are tinted, since that
    is the exact region the signal was computed from.
    """
    output_img = img.copy()
    overlay = img.copy()

    for start_row, end_row in regions:
        overlay[start_row:end_row + 1, x_start:x_end] = color

    cv2.addWeighted(overlay, alpha, output_img, 1 - alpha, 0, output_img)
    return output_img


# ============================================================
# NEW STEP: Individual plots (kept for step-by-step inspection)
# ============================================================
def save_rowsum_vs_savgol_plot(path, row_sums, smoothed):
    """Plot A: Original Row Sum + Savitzky-Golay curve."""
    plt.figure(figsize=(8, 3))
    plt.plot(row_sums, label="Row Sum (raw)", color="tab:blue", linewidth=1.2)
    if smoothed is not None:
        plt.plot(smoothed, label="Savitzky-Golay (smoothed)",
                  color="tab:red", linewidth=1.8, linestyle="--")
    plt.title("Row Sum vs Savitzky-Golay")
    plt.xlabel("Row index (top to bottom)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f" Saved: {path}")


def save_residual_signal_plot(path, residual, regions, threshold):
    """
    Plot B: Residual signal = |RowSum - SavGol|, with the threshold line,
    and a CIRCLE marking the peak residual value inside every detected
    (dark) region.
    """
    plt.figure(figsize=(8, 3))
    plt.plot(residual, label="Residual = SavGol - RowSum (negative values set to 0)",
              color="tab:purple", linewidth=1.2)
    plt.axhline(y=threshold, color="black", linewidth=1.0, linestyle=":",
                label=f"Threshold = {threshold}")

    for i, (start_row, end_row) in enumerate(regions):
        segment = residual[start_row:end_row + 1]
        peak_offset = int(np.argmax(segment))
        peak_row = start_row + peak_offset
        peak_val = residual[peak_row]
        plt.scatter([peak_row], [peak_val], s=110, facecolors="none",
                    edgecolors="red", linewidths=2, zorder=5,
                    label="Detected dark region (peak)" if i == 0 else None)

    plt.title("Residual Signal (peaks circled = detected dark regions)")
    plt.xlabel("Row index (top to bottom)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f" Saved: {path}")


def save_binary_signal_plot(path, binary, regions):
    """Plot C: Binary signal (0/1), with every detected region highlighted."""
    plt.figure(figsize=(8, 3))
    plt.plot(binary, label="Binary Signal", color="tab:green",
              linewidth=1.2, drawstyle="steps-mid")

    for i, (start_row, end_row) in enumerate(regions):
        plt.axvspan(start_row, end_row, color="red", alpha=0.3,
                    label="Detected Region" if i == 0 else None)

    plt.title("Binary Signal (Residual >= Threshold, merged & filtered)")
    plt.xlabel("Row index (top to bottom)")
    plt.ylim(-0.2, 1.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f" Saved: {path}")


# ============================================================
# NEW STEP: Combined 3-panel figure (RowSum+SavGol / Residual / Binary)
#           -- the single "at a glance" summary figure --
# ============================================================
def save_combined_analysis_plot(path, row_sums, smoothed, residual, binary,
                                 regions, threshold):
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)

    # Panel A: Row Sum + Savitzky-Golay
    ax = axes[0]
    ax.plot(row_sums, label="Row Sum (raw)", color="tab:blue", linewidth=1.2)
    if smoothed is not None:
        ax.plot(smoothed, label="Savitzky-Golay", color="tab:red",
                linewidth=1.8, linestyle="--")
    for start_row, end_row in regions:
        ax.axvspan(start_row, end_row, color="red", alpha=0.15)
    ax.set_title("A) Row Sum vs Savitzky-Golay")
    ax.legend(loc="upper right")

    # Panel B: Residual with circled peaks
    ax = axes[1]
    ax.plot(residual, label="Residual", color="tab:purple", linewidth=1.2)
    ax.axhline(y=threshold, color="black", linewidth=1.0, linestyle=":",
               label=f"Threshold = {threshold}")
    for i, (start_row, end_row) in enumerate(regions):
        segment = residual[start_row:end_row + 1]
        peak_offset = int(np.argmax(segment))
        peak_row = start_row + peak_offset
        peak_val = residual[peak_row]
        ax.scatter([peak_row], [peak_val], s=110, facecolors="none",
                   edgecolors="red", linewidths=2, zorder=5,
                   label="Dark region peak" if i == 0 else None)
        ax.axvspan(start_row, end_row, color="red", alpha=0.15)
    ax.set_title("B) Residual (|RowSum - SavGol|) — peaks circled")
    ax.legend(loc="upper right")

    # Panel C: Binary / consecutive-ones signal
    ax = axes[2]
    ax.plot(binary, label="Binary Signal", color="tab:green",
            linewidth=1.2, drawstyle="steps-mid")
    for i, (start_row, end_row) in enumerate(regions):
        ax.axvspan(start_row, end_row, color="red", alpha=0.3,
                   label="Detected region" if i == 0 else None)
    ax.set_title("C) Binary Signal (merged consecutive-ones regions)")
    ax.set_xlabel("Row index (top to bottom)")
    ax.set_ylim(-0.2, 1.2)
    ax.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f" Saved: {path}")


# ============================================================
# NEW STEP: Save a CSV table of Row / RowSum / SavGol / Residual / Binary
# ============================================================
def save_values_table_csv(path, row_sums, smoothed, residual, binary):
    """
    Writes a CSV file with one row per image row, containing:
        Row, RowSum, SavitzkyGolay, Residual, Binary
    so the raw numbers behind every plot can be inspected directly.

    `smoothed` may be None (if Savitzky-Golay smoothing was unavailable
    for a signal this short) — in that case the SavGol column is left
    blank for every row instead of raising an error.
    """
    n = len(row_sums)

    with open(path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Row", "RowSum", "SavitzkyGolay", "Residual", "Binary"])

        for i in range(n):
            row_sum_val = row_sums[i]
            savgol_val  = "" if smoothed is None else smoothed[i]
            residual_val = residual[i]
            binary_val  = binary[i]
            writer.writerow([i, row_sum_val, savgol_val, residual_val, binary_val])

    print(f"          Saved: {path}")


# ============================================================
# SAVITZKY-GOLAY SMOOTHING HELPER (visualization only)
# ============================================================
def apply_savgol(data, window=SG_WINDOW, polyorder=SG_POLYORDER):
    """
    Returns a Savitzky-Golay smoothed copy of `data`, or None if the
    signal is too short / degenerate to smooth safely. Never raises,
    and never modifies the original data (used only for plotting).
    """
    data = np.asarray(data, dtype=np.float64)
    n = len(data)

    if n == 0:
        return None

    win = int(window)
    poly = int(polyorder)

    # window must be odd and <= n
    if win > n:
        win = n if n % 2 == 1 else n - 1
    if win % 2 == 0:
        win -= 1
    if win < 3:
        return None  # not enough points to smooth meaningfully

    # polyorder must be strictly less than window length
    if poly >= win:
        poly = win - 1
    if poly < 1:
        return None

    try:
        return savgol_filter(data, window_length=win, polyorder=poly)
    except Exception as e:
        print(f"          [Savitzky-Golay] Skipped smoothing ({e})")
        return None


# ============================================================
# SAVE HELPERS (for visual inspection of every step)
# ============================================================
def save_image(path, arr):
    cv2.imwrite(path, arr)
    print(f"          Saved: {path}")


def save_plot(path, data, title, xlabel="Row index (top to bottom)", smoothed=None):
    plt.figure(figsize=(8, 3))
    plt.plot(data, label="Original", color="tab:blue", linewidth=1.2)

    if smoothed is None:
        smoothed = apply_savgol(data)

    if smoothed is not None:
        plt.plot(smoothed, label="Savitzky-Golay (smoothed)",
                  color="tab:red", linewidth=1.8, linestyle="--")

    plt.title(title)
    plt.xlabel(xlabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f" Saved: {path}")


# ============================================================
# SINGLE-IMAGE PIPELINE
# (identical to the original algorithm — only parameterized by
#  image_path / output_dir instead of the global IMAGE_PATH / OUTPUT_DIR,
#  so the exact same code can run once OR be called per-image in a batch)
# ============================================================
def process_single_image(image_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # Step 1: load
    img = load_image(image_path)
    save_image(os.path.join(output_dir, "01_original.png"), img)

    # Step 2: grayscale + edges (internal, not saved)
    gray, edges = to_edges(img)
    save_image(os.path.join(output_dir, "01_gray.png"), gray)

    save_image(os.path.join(output_dir, "02_edges.png"), edges)
    print("Edge pixels:", np.count_nonzero(edges))

    # Step 3: detect vertical line (display only)
    center_x, best_line = find_vertical_line(edges, img.shape)
    if center_x is None:
        print("\nNo vertical line detected. Stopping here — "
              "try adjusting the Hough parameters and re-run.")
        return {"status": "no_line", "regions": 0}

    display_img = img.copy()
    if best_line is None:
        print("No sufficiently vertical line found.")
        return {"status": "no_line", "regions": 0}

    x1, y1, x2, y2 = best_line
    cv2.line(display_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
    save_image(os.path.join(output_dir, "02_detected_line_display_only.png"), display_img)

    # Step 4: crop ROI strip from the REAL (untouched) grayscale image
    strip, x_start, x_end = crop_strip(gray, center_x)
    save_image(os.path.join(output_dir, "03_roi_strip.png"), strip)

    # Step 5: row sums
    row_sums = row_sums_of_strip(strip)
    save_plot(os.path.join(output_dir, "04_row_sums.png"), row_sums,
              "Row sums (raw signal)")

    # Step 6: order differences
    diff1, diff2 = order_differences(row_sums)
    save_plot(os.path.join(output_dir, "05_diff1.png"), diff1, "1st order difference")
    save_plot(os.path.join(output_dir, "06_diff2.png"), diff2, "2nd order difference")

    # ============================================================
    # NEW ALGORITHM: Robust dark-region detection via Residual
    # = |RowSum - SavGol|  (independent of the 1st/2nd order diff above)
    # ============================================================
    smoothed, residual = compute_residual(row_sums)
    threshold = adaptive_threshold(residual)
    binary = binarize_residual(residual, threshold)
    regions = detect_consecutive_regions(binary, MIN_CONSECUTIVE_ONES, MERGE_GAP)

    # Save a CSV table of RowSum / SavGol / Residual / Binary values
    save_values_table_csv(os.path.join(output_dir, "12_values_table.csv"),
                           row_sums, smoothed, residual, binary)

    # Individual step plots
    save_rowsum_vs_savgol_plot(os.path.join(output_dir, "07_rowsum_vs_savgol.png"),
                                row_sums, smoothed)
    save_residual_signal_plot(os.path.join(output_dir, "08_residual_signal.png"),
                               residual, regions, DIFF_THRESHOLD)
    save_binary_signal_plot(os.path.join(output_dir, "09_binary_signal.png"),
                             binary, regions)

    # Combined "at a glance" 3-panel figure
    save_combined_analysis_plot(os.path.join(output_dir, "10_combined_analysis.png"),
                                 row_sums, smoothed, residual, binary,
                                 regions, DIFF_THRESHOLD)

    # Segment (tint) detected regions on the ORIGINAL image — NO bounding boxes
    segmented_img = segment_detected_regions(img, x_start, x_end, regions)
    save_image(os.path.join(output_dir, "11_segmented_regions.png"), segmented_img)

    # Console output for detected regions
    print(f"\n[Residual] Threshold = {DIFF_THRESHOLD} | "
          f"SG Window = {SG_WINDOW} | Min Consecutive Ones = {MIN_CONSECUTIVE_ONES} | "
          f"Merge Gap = {MERGE_GAP}")
    print("[Residual] Detected Regions:")
    if regions:
        for i, (start_row, end_row) in enumerate(regions, start=1):
            length = end_row - start_row + 1
            print(f"  Region {i}:")
            print(f"    Rows   : {start_row} - {end_row}")
            print(f"    Length : {length}")
    else:
        print("  (none)")
    print(f"[Residual] Total Regions = {len(regions)}")

    # Console preview of numbers
    # ============================================================
    # FINAL RESULTS TABLE
    # ============================================================

    print("\n" + "=" * 62)
    print("| {:^6} | {:^12} | {:^12} | {:^12} |".format(
        "Row", "Row Sum", "1st Diff", "2nd Diff"))
    print("=" * 62)

    for i in range(len(row_sums)):
        row_sum = row_sums[i]

        d1 = "-" if i == 0 else diff1[i - 1]
        d2 = "-" if i < 2 else diff2[i - 2]

        print("| {:>6} | {:>12} | {:>12} | {:>12} |".format(
            i, row_sum, str(d1), str(d2)))

    print("=" * 62)
    print(f"\nAll step images and plots saved inside: {os.path.abspath(output_dir)}")

    return {"status": "ok", "regions": len(regions)}


# ============================================================
# NEW: BATCH PROCESSING
# ------------------------------------------------------------
# Walks BATCH_ROOT_DIR / <experiment_folder> / <image files>,
# and runs process_single_image() on every image, unchanged.
# Each image's full set of outputs goes into its own sub-folder:
#   OUTPUT_DIR / <experiment_folder> / <image_name_without_ext> /
# Robust: if one image fails (bad file, no line detected, corrupt
# data, etc.) it is logged and the batch continues with the next
# image instead of crashing the whole run.
# ============================================================
def find_experiment_folders(root_dir):
    """Returns sorted list of immediate sub-folders of root_dir (e.g. exp1, exp2)."""
    if not os.path.isdir(root_dir):
        return []
    return sorted([
        os.path.join(root_dir, name)
        for name in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, name))
    ])


def find_images_in_folder(folder):
    """Returns sorted list of image file paths directly inside `folder`."""
    return sorted([
        os.path.join(folder, name)
        for name in os.listdir(folder)
        if name.lower().endswith(IMAGE_EXTENSIONS)
    ])


def batch_process(root_dir, base_output_dir):
    """
    Processes every image in every experiment sub-folder under root_dir,
    saving each image's full output set under:
        base_output_dir / <experiment_name> / <image_name> /
    Prints a per-image status line and a final summary table.
    Never lets a single bad image stop the whole batch.
    """
    experiment_folders = find_experiment_folders(root_dir)

    if not experiment_folders:
        print(f"[Batch] No experiment sub-folders found inside: "
              f"{os.path.abspath(root_dir)}")
        return

    print(f"[Batch] Found {len(experiment_folders)} experiment folder(s) "
          f"in {os.path.abspath(root_dir)}")

    summary = []   # list of dicts: experiment, image, status, regions

    for exp_folder in experiment_folders:
        exp_name = os.path.basename(exp_folder.rstrip(os.sep))
        images = find_images_in_folder(exp_folder)

        print(f"\n{'#' * 62}")
        print(f"[Batch] Experiment: {exp_name}  ({len(images)} image(s))")
        print(f"{'#' * 62}")

        if not images:
            print(f"[Batch] No images found in: {exp_folder}")
            continue

        for image_path in images:
            image_name = os.path.splitext(os.path.basename(image_path))[0]
            image_output_dir = os.path.join(base_output_dir, exp_name, image_name)

            print(f"\n--- [Batch] Processing: {exp_name}/{os.path.basename(image_path)} ---")

            try:
                result = process_single_image(image_path, image_output_dir)
                summary.append({
                    "experiment": exp_name,
                    "image": os.path.basename(image_path),
                    "status": result["status"],
                    "regions": result["regions"],
                })
            except Exception as e:
                # Robust: log the failure and keep going with the next image
                print(f"[Batch] ERROR processing {image_path}: {e}")
                summary.append({
                    "experiment": exp_name,
                    "image": os.path.basename(image_path),
                    "status": f"error: {e}",
                    "regions": 0,
                })

    # ------------------------------------------------------------
    # Final batch summary
    # ------------------------------------------------------------
    print(f"\n{'=' * 62}")
    print("BATCH SUMMARY")
    print(f"{'=' * 62}")
    print("| {:^15} | {:^20} | {:^12} | {:^7} |".format(
        "Experiment", "Image", "Status", "Regions"))
    print("-" * 62)
    for row in summary:
        print("| {:^15} | {:^20} | {:^12} | {:^7} |".format(
            row["experiment"], row["image"][:20], row["status"][:12], row["regions"]))
    print("=" * 62)

    total = len(summary)
    ok = sum(1 for r in summary if r["status"] == "ok")
    no_line = sum(1 for r in summary if r["status"] == "no_line")
    failed = total - ok - no_line
    print(f"Total images     : {total}")
    print(f"Processed OK     : {ok}")
    print(f"No line detected : {no_line}")
    print(f"Failed / errors  : {failed}")
    print(f"\nAll batch outputs saved inside: {os.path.abspath(base_output_dir)}")


# ============================================================
# MAIN
# ============================================================
def main():
    if BATCH_MODE:
        # Process every image inside every experiment folder under BATCH_ROOT_DIR
        batch_process(BATCH_ROOT_DIR, OUTPUT_DIR)
    else:
        # Original single-image behavior — unchanged
        process_single_image(IMAGE_PATH, OUTPUT_DIR)


if __name__ == "__main__":
    main()