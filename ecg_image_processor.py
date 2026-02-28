import cv2
import numpy as np
from PIL import Image
from scipy.signal import find_peaks, savgol_filter
import matplotlib.pyplot as plt

def extract_ecg_signal_from_image(image_input):
    """
    Properly extracts ECG signal from a hospital report image.
    Works by:
    1. Converting to grayscale
    2. Finding the ECG grid area
    3. Isolating the signal line (darkest continuous line)
    4. Extracting Y positions column by column
    """
    # Load image
    if isinstance(image_input, str):
        img = cv2.imread(image_input)
    else:
        img_pil = Image.open(image_input).convert('RGB')
        img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    original = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ── Step 1: Remove grid lines (they're usually light red/pink) ──
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Mask out red/pink grid
    lower_red1 = np.array([0,  20, 100])
    upper_red1 = np.array([15, 255, 255])
    lower_red2 = np.array([160, 20, 100])
    upper_red2 = np.array([180, 255, 255])
    mask_red = cv2.inRange(hsv, lower_red1, upper_red1) | \
               cv2.inRange(hsv, lower_red2, upper_red2)

    # Replace grid with white
    clean = gray.copy()
    clean[mask_red > 0] = 255

    # ── Step 2: Find the ECG signal (dark line on light background) ──
    # Invert so signal is bright
    inverted = cv2.bitwise_not(clean)

    # Threshold to isolate dark signal
    _, binary = cv2.threshold(clean, 100, 255, cv2.THRESH_BINARY_INV)

    # ── Step 3: Extract signal by finding darkest point per column ──
    h, w = binary.shape
    signal = []

    for col in range(w):
        column = binary[:, col]
        dark_pixels = np.where(column > 128)[0]
        if len(dark_pixels) > 0:
            # Take the midpoint of dark pixels in this column
            signal.append(float(np.mean(dark_pixels)))
        else:
            # No signal found — use previous value
            signal.append(signal[-1] if signal else h / 2)

    signal = np.array(signal)

    # ── Step 4: Flip (higher pixel = lower amplitude, need to invert) ──
    signal = h - signal

    # ── Step 5: Smooth the signal ──
    if len(signal) > 11:
        signal = savgol_filter(signal, window_length=11, polyorder=3)

    # ── Step 6: Normalize to 0-1 ──
    if signal.max() != signal.min():
        signal = (signal - signal.min()) / (signal.max() - signal.min())

    # ── Step 7: Resample to exactly 187 points ──
    indices = np.linspace(0, len(signal) - 1, 187)
    signal_resampled = np.interp(indices, np.arange(len(signal)), signal)

    return signal_resampled, binary

def validate_ecg_image(image_input):
    """
    Checks if image is likely an ECG.
    Returns (is_valid, reason)
    """
    if isinstance(image_input, str):
        img = cv2.imread(image_input)
    else:
        img_pil = Image.open(image_input).convert('RGB')
        img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    if img is None:
        return False, "Could not read image file."

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Check 1: ECG images are typically wider than tall (landscape)
    aspect_ratio = w / h
    if aspect_ratio < 0.8:
        return False, f"Image looks like a portrait photo (ratio {aspect_ratio:.1f}). ECG strips are usually landscape/horizontal."

    # Check 2: ECG images have mostly light background
    light_pixels = np.sum(gray > 200) / gray.size
    if light_pixels < 0.3:
        return False, "Image is too dark. ECG strips have a light/white background."

    # Check 3: ECG images must have dark signal lines
    dark_pixels = np.sum(gray < 80) / gray.size
    if dark_pixels < 0.005:
        return False, "No signal lines detected. Please use a clear ECG printout."

    # Check 4: Signal must vary (flat line = not ECG or bad scan)
    col_means = [np.mean(gray[:, c]) for c in range(0, w, w//20)]
    variance = np.var(col_means)
    if variance < 5:
        return False, "No variation detected in image. Please use a proper ECG strip."

    return True, "Image appears to be a valid ECG strip."

def analyze_ecg_features(signal):
    """
    Extracts clinical features from ECG signal.
    Returns dict of features.
    """
    # Find R peaks (the tall spikes)
    peaks, properties = find_peaks(signal,
                                   height=0.5,
                                   distance=10,
                                   prominence=0.2)

    features = {}

    # Heart rate estimate
    if len(peaks) >= 2:
        avg_rr = np.mean(np.diff(peaks))
        # 187 samples ≈ 1 heartbeat at standard ECG speed
        # Approximate: 500ms per 187 samples
        features['heart_rate'] = int(60 / (avg_rr / 187 * 0.5))
        features['heart_rate'] = max(30, min(250, features['heart_rate']))
        features['rr_intervals'] = np.diff(peaks).tolist()
        features['rr_variability'] = float(np.std(np.diff(peaks)))
    else:
        features['heart_rate'] = 0
        features['rr_intervals'] = []
        features['rr_variability'] = 0

    # QRS width (width of R peaks)
    if len(peaks) > 0:
        widths = []
        for p in peaks:
            left  = max(0, p - 5)
            right = min(len(signal) - 1, p + 5)
            above = np.where(signal[left:right] > 0.3)[0]
            widths.append(len(above))
        features['avg_qrs_width'] = float(np.mean(widths)) if widths else 0
    else:
        features['avg_qrs_width'] = 0

    # Signal amplitude stats
    features['max_amplitude']  = float(signal.max())
    features['min_amplitude']  = float(signal.min())
    features['mean_amplitude'] = float(signal.mean())
    features['num_peaks']      = len(peaks)
    features['peak_positions'] = peaks.tolist()

    return features