import numpy as np
import math
import colorsys
from PIL import Image
import random
import joblib

USE_SCIPY_CONVOLVE = True # Keep this flag here, potentially overridden by config
try:
    from scipy.signal import convolve2d
except ImportError:
    USE_SCIPY_CONVOLVE = False

# Import configuration for constants like GRAD_BINS, HOG_PATCH_SIZE, etc.
import config

# Sync SciPy flag from config
USE_SCIPY_CONVOLVE = config.USE_SCIPY_CONVOLVE
if USE_SCIPY_CONVOLVE:
    try:
        from scipy.signal import convolve2d
    except ImportError:
        print("Warning: SciPy not found. Using slower NumPy convolution for gradients.")
        USE_SCIPY_CONVOLVE = False


# --- Fundamental CV Implementations ---

def np_convolve(image, kernel):
    """Basic 2D convolution using NumPy (slow). Handles 'same' padding."""
    kh, kw = kernel.shape
    ih, iw = image.shape
    pad_h, pad_w = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded_image = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='symmetric')
    ih_pad, iw_pad = padded_image.shape
    oh, ow = ih_pad - kh + 1, iw_pad - kw + 1
    output = np.zeros((oh, ow), dtype=image.dtype)
    kernel_flipped = np.flipud(np.fliplr(kernel))
    for r in range(oh):
        for c in range(ow):
            output[r, c] = np.sum(padded_image[r:r+kh, c:c+kw] * kernel_flipped)
    return output[:ih, :iw]

def compute_gradients_scratch(image_gray_float):
    """Computes image gradients using Sobel operators from scratch."""
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

    if USE_SCIPY_CONVOLVE:
        try:
             grad_x = convolve2d(image_gray_float, sobel_x, mode='same', boundary='symm')
             grad_y = convolve2d(image_gray_float, sobel_y, mode='same', boundary='symm')
        except NameError:
             # print("SciPy convolve2d not available. Falling back to NumPy.")
             grad_x = np_convolve(image_gray_float, sobel_x)
             grad_y = np_convolve(image_gray_float, sobel_y)
    else:
        grad_x = np_convolve(image_gray_float, sobel_x)
        grad_y = np_convolve(image_gray_float, sobel_y)

    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    orientation = np.rad2deg(np.arctan2(grad_y, grad_x)) % 180
    return magnitude, orientation

def get_pixel_safe(img, r, c):
    """Safely gets pixel value using clamping."""
    clamped_r = max(0, min(r, img.shape[0] - 1))
    clamped_c = max(0, min(c, img.shape[1] - 1))
    return img[clamped_r, clamped_c]

def compute_lbp_pixel(img_gray, r, c):
    """Computes LBP code for a single pixel (using clamping for safety)."""
    center = get_pixel_safe(img_gray, r, c)
    binary_code = 0
    offsets = [(-1,-1), (-1,0), (-1,1), (0,1), (1,1), (1,0), (1,-1), (0,-1)]
    for i, (dr, dc) in enumerate(offsets):
        neighbor_val = get_pixel_safe(img_gray, r + dr, c + dc)
        if neighbor_val >= center:
            binary_code |= (1 << i)
    return binary_code


def compute_color_histogram(img_color, bins_per_channel, color_space='HSV'):
    """Computes a flattened 3-channel color histogram for an image/region."""
    if img_color.dtype != np.uint8:
         img_color = img_color.astype(np.uint8)

    if color_space.upper() == 'HSV':
        try:
            import cv2
            img_converted = cv2.cvtColor(img_color, cv2.COLOR_RGB2HSV)
            ranges = [[0, 181], [0, 256], [0, 256]]
        except ImportError:
             img_hsv = np.zeros_like(img_color, dtype=np.float32)
             img_float = img_color.astype(np.float32) / 255.0
             for r in range(img_color.shape[0]):
                 for c in range(img_color.shape[1]):
                     img_hsv[r,c,:] = colorsys.rgb_to_hsv(img_float[r,c,0], img_float[r,c,1], img_float[r,c,2])
             img_converted = img_hsv
             ranges = [[0.0, 1.0 + 1e-6], [0.0, 1.0 + 1e-6], [0.0, 1.0 + 1e-6]]

        img_to_hist = img_converted.reshape(-1, 3)
    else: # Assume RGB
        ranges = [[0, 256], [0, 256], [0, 256]]
        img_to_hist = img_color.reshape(-1, 3)

    try:
        if img_to_hist.dtype == np.uint8 and ranges[0][1] <= 256: pass
        elif img_to_hist.dtype != np.float32 and img_to_hist.dtype != np.float64:
             img_to_hist = img_to_hist.astype(np.float32)

        hist_3d, edges = np.histogramdd(
            img_to_hist,
            bins=(bins_per_channel, bins_per_channel, bins_per_channel),
            range=ranges,
            density=False
        )
    except ValueError as e:
        # print(f"Error in histogramdd for region: {e}")
        return np.zeros(bins_per_channel ** 3, dtype=np.float32)


    hist_flat = hist_3d.flatten()
    norm = np.sum(hist_flat)
    if norm > 0: hist_flat = hist_flat / norm
    return hist_flat.astype(np.float32)


class KMeansScratch:
    """Basic K-Means implementation from scratch."""
    def __init__(self, n_clusters, max_iter=config.KMEANS_MAX_ITER, tolerance=config.KMEANS_TOLERANCE, random_seed=42):
        self.n_clusters = int(n_clusters)
        self.max_iter = int(max_iter)
        self.tolerance = tolerance
        self.centroids = None
        self.random_state = np.random.RandomState(random_seed)
        if self.n_clusters <= 0: raise ValueError("Number of clusters must be positive.")

    def _initialize_centroids(self, data):
        if data.shape[0] < self.n_clusters:
            print(f"Warning: Fewer data points ({data.shape[0]}) than requested clusters ({self.n_clusters}). Reducing K to {data.shape[0]}.")
            self.n_clusters = data.shape[0]
            indices = self.random_state.permutation(data.shape[0])
            self.centroids = data[indices].astype(np.float64)
        else:
            indices = self.random_state.choice(data.shape[0], self.n_clusters, replace=False)
            self.centroids = data[indices].astype(np.float64)

    def _assign_clusters(self, data):
        data_norm_sq = np.sum(data**2, axis=1, keepdims=True)
        cent_norm_sq = np.sum(self.centroids**2, axis=1)
        dot_prod = np.dot(data, self.centroids.T)
        distances_sq = data_norm_sq + cent_norm_sq - 2 * dot_prod
        distances_sq[distances_sq < 0] = 0
        return np.argmin(distances_sq, axis=1)

    def _update_centroids(self, data, labels):
        new_centroids = np.zeros_like(self.centroids, dtype=np.float64)
        counts = np.zeros(self.n_clusters, dtype=int)
        for i in range(data.shape[0]):
             new_centroids[labels[i]] += data[i]
             counts[labels[i]] += 1
        for i in range(self.n_clusters):
            if counts[i] > 0: new_centroids[i] /= counts[i]
            else:
                # print(f"Warning: Cluster {i} became empty.")
                if data.shape[0] > 0: new_centroids[i] = data[self.random_state.choice(data.shape[0])].astype(np.float64)
                else: new_centroids[i] = np.zeros(data.shape[1], dtype=np.float64)
        return new_centroids

    def fit(self, data):
        if not isinstance(data, np.ndarray): data = np.array(data)
        if data.ndim != 2: raise ValueError("Data must be a 2D array.")
        if data.shape[0] == 0: print("Warning: No data points to fit K-Means."); self.centroids = np.zeros((self.n_clusters, data.shape[1] if data.shape[0] > 0 else 0), dtype=np.float32); return
        print(f"Starting K-Means fit ({data.shape[0]} points, {data.shape[1]} dims, K={self.n_clusters})...")
        data_float = data.astype(np.float64)
        self._initialize_centroids(data_float)
        for i in range(self.max_iter):
            old_centroids = np.copy(self.centroids)
            labels = self._assign_clusters(data_float)
            self.centroids = self._update_centroids(data_float, labels)
            centroid_shift_sq = np.sum((self.centroids - old_centroids)**2)
            if centroid_shift_sq < self.tolerance**2: print(f"\nConverged after {i+1} iterations."); break
        else: print(f"\nReached max iterations ({self.max_iter}) without full convergence.")
        print("K-Means fit finished.")
        self.centroids = self.centroids.astype(np.float32)

    def predict(self, data):
        if self.centroids is None: raise Exception("K-Means model not fitted yet.")
        if not isinstance(data, np.ndarray): data = np.array(data)
        if data.ndim != 2: raise ValueError("Data must be a 2D array.")
        if data.shape[0] == 0: return np.array([], dtype=int)
        if data.shape[1] != self.centroids.shape[1]: raise ValueError(f"Data dim {data.shape[1]} != Centroid dim {self.centroids.shape[1]}. Centroid dim: {self.centroids.shape[1]}")
        return self._assign_clusters(data.astype(np.float64))

    @property
    def cluster_centers_(self): return self.centroids
    @property
    def n_clusters_(self): return self.n_clusters

# --- VLAD Aggregation (From Scratch) ---
def compute_vlad_vector(descriptors, kmeans_model):
    """Computes the VLAD vector for a set of descriptors given K-Means centroids."""
    if descriptors is None or len(descriptors) == 0 or kmeans_model is None or kmeans_model.centroids is None:
        descriptor_dim = kmeans_model.cluster_centers_.shape[1] if (kmeans_model and kmeans_model.centroids is not None) else 0
        expected_vlad_dim = (kmeans_model.n_clusters_ * descriptor_dim) if (kmeans_model and kmeans_model.n_clusters_ > 0) else 0
        if expected_vlad_dim == 0 and descriptor_dim == 0 and kmeans_model is not None: expected_vlad_dim = kmeans_model.n_clusters_ * kmeans_model.cluster_centers_.shape[1]
        return np.zeros(expected_vlad_dim, dtype=np.float32)

    labels = kmeans_model.predict(descriptors)
    if labels.shape[0] == 0:
        descriptor_dim = kmeans_model.cluster_centers_.shape[1]
        expected_vlad_dim = kmeans_model.n_clusters_ * descriptor_dim
        return np.zeros(expected_vlad_dim, dtype=np.float32)

    centroids = kmeans_model.cluster_centers_
    k = kmeans_model.n_clusters_
    descriptor_dim = centroids.shape[1]

    vlad_vector = np.zeros((k, descriptor_dim), dtype=np.float64)
    for i in range(k):
        cluster_descriptors = descriptors[labels == i]
        if cluster_descriptors.shape[0] > 0:
            vlad_vector[i] = np.sum(cluster_descriptors.astype(np.float64) - centroids[i].astype(np.float64), axis=0)

    vlad_vector = vlad_vector.flatten()
    norm = np.sqrt(np.sum(vlad_vector**2) + 1e-9)
    if norm > 0: vlad_vector /= norm
    return vlad_vector.astype(np.float32)


# --- Descriptor Extraction Functions ---

def extract_hog_like_descriptors(magnitude, orientation, patch_size, patch_stride, bins):
    """Extracts simple HOG-like descriptors from precomputed gradients."""
    img_h, img_w = magnitude.shape
    descriptors = []
    bin_width = 180.0 / bins
    if img_h < patch_size or img_w < patch_size: return None
    for r in range(0, img_h - patch_size + 1, patch_stride):
        for c in range(0, img_w - patch_size + 1, patch_stride):
            mag_patch = magnitude[r:r+patch_size, c:c+patch_size]
            ori_patch = orientation[r:r+patch_size, c:c+patch_size]
            hist = np.zeros(bins, dtype=np.float32)
            if mag_patch.shape[0] != patch_size or mag_patch.shape[1] != patch_size: continue
            for i in range(patch_size):
                for j in range(patch_size):
                    mag, ori = mag_patch[i, j], ori_patch[i, j]
                    bin_index = int(ori // bin_width)
                    hist[bin_index % bins] += mag
            norm = np.sqrt(np.sum(hist**2) + 1e-6)
            if norm > 0:
                hist = hist / norm
            descriptors.append(hist)
    if not descriptors: return None
    return np.array(descriptors)

def extract_lbp_descriptors_dense(img_gray, cell_size, dense_stride):
    """Extracts dense LBP histograms."""
    img_h, img_w = img_gray.shape
    descriptors = []
    max_lbp_val = 256
    if img_h < cell_size or img_w < cell_size: return None
    for r_start in range(0, img_h - cell_size + 1, dense_stride):
        for c_start in range(0, img_w - cell_size + 1, dense_stride):
            cell_hist = np.zeros(max_lbp_val, dtype=np.float32)
            cell_r_end = min(r_start + cell_size, img_h)
            cell_c_end = min(c_start + cell_size, img_w)
            if cell_r_end - r_start != cell_size or cell_c_end - c_start != cell_size: continue
            for r in range(r_start, cell_r_end):
                for c in range(c_start, cell_c_end):
                    lbp_val = compute_lbp_pixel(img_gray, r, c)
                    cell_hist[lbp_val] += 1
            norm = np.sqrt(np.sum(cell_hist**2) + 1e-6)
            if norm > 0:
                cell_hist = cell_hist / norm
            descriptors.append(cell_hist)
    if not descriptors: return None
    return np.array(descriptors)