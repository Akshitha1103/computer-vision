import numpy as np
import os
import gc
from tqdm import tqdm
from PIL import Image
import random
import joblib
import functools
import traceback
from multiprocessing import Pool, cpu_count

# Import necessary modules from other files
import config
import scratch_cv_primitives as cv_primitives
import data_utils


# --- Raw Descriptor Extraction for Codebook Building ---
def extract_descriptors_for_codebook(image_ids, image_dir, descriptor_type='hog'):
    """Extracts raw HOG or LBP descriptors from sampled images for K-Means."""
    print(f"--- Extracting raw {descriptor_type.upper()} descriptors for Codebook ---")
    descriptors_list = []
    images_processed = 0
    print(f"Processing up to {len(image_ids)} images...")

    random.seed(42)
    image_ids_shuffled = list(image_ids)
    random.shuffle(image_ids_shuffled)


    for img_id in tqdm(image_ids_shuffled, desc=f"Extracting {descriptor_type.upper()} Descriptors"):
        img_filename = f"COCO_{os.path.basename(image_dir)}_{img_id:012d}.jpg"
        img_path = os.path.join(image_dir, img_filename)
        try:
            img_pil = Image.open(img_path)
            if descriptor_type == 'hog':
                img_pil_gray = img_pil.convert('L').resize((config.IMG_RESIZE_DIM, config.IMG_RESIZE_DIM))
                img_gray_np = np.array(img_pil_gray).astype(np.float32) / 255.0
                magnitude, orientation = cv_primitives.compute_gradients_scratch(img_gray_np)
                descriptors = cv_primitives.extract_hog_like_descriptors(
                    magnitude, orientation, config.HOG_PATCH_SIZE, config.HOG_PATCH_STRIDE, config.HOG_GRAD_BINS
                )
            elif descriptor_type == 'lbp':
                img_pil_gray = img_pil.convert('L').resize((config.IMG_RESIZE_DIM, config.IMG_RESIZE_DIM))
                img_gray_np = np.array(img_pil_gray)
                descriptors = cv_primitives.extract_lbp_descriptors_dense(img_gray_np, config.LBP_CELL_SIZE, config.LBP_DENSE_STRIDE)
            else: raise ValueError(f"Unknown descriptor type: {descriptor_type}")
            if descriptors is not None and len(descriptors) > 0: descriptors_list.append(descriptors)
            images_processed += 1
        except FileNotFoundError: continue
        except Exception as e:
             print(f"\n {descriptor_type.upper()} extract error {img_id}: {type(e).__name__} - {e}")
             # traceback.print_exc() # Uncomment for full trace
             continue

    if not descriptors_list: print(f"ERROR: No {descriptor_type.upper()} descriptors extracted across all processed images."); return None
    all_descriptors = np.vstack(descriptors_list)
    print(f"\nCollected {all_descriptors.shape[0]:,} raw {descriptor_type.upper()} descriptors from {images_processed} images.")
    return all_descriptors.astype(np.float32)


# --- Codebook Building ---
def build_codebook_scratch(descriptors, k_words, output_file, descriptor_name='descriptor'):
    """Builds BoVW codebook using scratch OR sklearn K-Means."""
    if descriptors is None or descriptors.shape[0] == 0: print(f"ERROR: No {descriptor_name} descriptors provided."); return None
    if descriptors.shape[0] < k_words: print(f"ERROR: Not enough {descriptor_name} descriptors ({descriptors.shape[0]}) for {k_words}."); return None
    print(f"Clustering {descriptors.shape[0]} {descriptor_name} descriptors into {k_words} words...")

    kmeans = None
    # Example of using sklearn if enabled in config
    # if hasattr(config, 'USE_SKLEARN_KMEANS') and config.USE_SKLEARN_KMEANS:
    #     try:
    #         from sklearn.cluster import MiniBatchKMeans
    #         print(f"Using sklearn MiniBatchKMeans (K={k_words}, max_iter={config.KMEANS_MAX_ITER})...")
    #         kmeans = MiniBatchKMeans(n_clusters=k_words, max_iter=config.KMEANS_MAX_ITER, batch_size=1024, n_init=3, random_state=42, verbose=1)
    #         kmeans.fit(descriptors)
    #         print("Sklearn K-Means fit finished.")
    #     except ImportError:
    #          print("Warning: scikit-learn not found. Falling back to scratch K-Means.")
    #     except Exception as e:
    #          print(f"Error during sklearn K-Means fit: {e}. Falling back to scratch K-Means.")

    # Always include scratch fallback
    if kmeans is None:
        print(f"Using SCRATCH K-Means (K={k_words}, max_iter={config.KMEANS_MAX_ITER})...")
        kmeans = cv_primitives.KMeansScratch(n_clusters=k_words, max_iter=config.KMEANS_MAX_ITER, tolerance=config.KMEANS_TOLERANCE)
        kmeans.fit(descriptors)
        print("SCRATCH K-Means fit finished.")

    if kmeans is None:
        print(f"ERROR: K-Means clustering failed for {descriptor_name}.")
        return None

    joblib.dump(kmeans, output_file)
    print(f"K-Means model for {descriptor_name} saved to {output_file}")
    return kmeans


# --- Precompute Combined SPM Features (VLAD + Color) ---
def create_spm_feature_vector(image_path, kmeans_hog_path, kmeans_lbp_path, k_hog, k_lbp, color_bins, color_space, spm_levels):
    """Creates the final concatenated SPM feature vector for one image."""
    kmeans_hog = None
    kmeans_lbp = None
    try:
        kmeans_hog = joblib.load(kmeans_hog_path)
        kmeans_lbp = joblib.load(kmeans_lbp_path)

        if kmeans_hog.n_clusters_ != k_hog: print(f"Warning: Loaded HOG K ({kmeans_hog.n_clusters_}) != Param K ({k_hog}) in worker for {os.path.basename(image_path)}. Using loaded K for dim calc.")
        if kmeans_lbp.n_clusters_ != k_lbp: print(f"Warning: Loaded LBP K ({kmeans_lbp.n_clusters_}) != Param K ({k_lbp}) in worker for {os.path.basename(image_path)}. Using loaded K for dim calc.")

    except Exception as e:
        print(f"Error loading K-Means models in worker for {os.path.basename(image_path)}: {e}")
        import traceback; traceback.print_exc()
        return np.zeros(config.FINAL_SPM_FEATURE_DIM, dtype=np.float32)


    # Recalculate expected dim based on *actual* loaded K and passed parameters
    vlad_hog_dim = kmeans_hog.n_clusters_ * config.HOG_GRAD_BINS # Use K from loaded model
    vlad_lbp_dim = kmeans_lbp.n_clusters_ * 256                  # Use K from loaded model
    color_hist_dim = color_bins ** 3

    feature_dim_per_region = vlad_hog_dim + vlad_lbp_dim + color_hist_dim
    num_spm_regions = sum([level**2 for level in spm_levels])
    expected_final_dim = num_spm_regions * feature_dim_per_region

    if expected_final_dim != config.FINAL_SPM_FEATURE_DIM:
        print(f"Error: Worker calculated expected dim {expected_final_dim} != config.FINAL_SPM_FEATURE_DIM {config.FINAL_SPM_FEATURE_DIM}. Check loaded K values vs config or calculation logic. Returning zeros.")
        return np.zeros(config.FINAL_SPM_FEATURE_DIM, dtype=np.float32)

    try:
        img_pil = Image.open(image_path)
        img_pil_gray = img_pil.convert('L').resize((config.IMG_RESIZE_DIM, config.IMG_RESIZE_DIM))
        img_pil_color = img_pil.convert('RGB').resize((config.IMG_RESIZE_DIM, config.IMG_RESIZE_DIM))
        img_gray_np = np.array(img_pil_gray)
        img_color_np = np.array(img_pil_color)

        final_feature_vector_parts = []

        img_gray_float_resized = img_gray_np.astype(np.float32) / 255.0
        global_magnitude, global_orientation = cv_primitives.compute_gradients_scratch(img_gray_float_resized)

        for level_idx, grid_dim in enumerate(spm_levels):
            weight = 2**(level_idx - max(len(spm_levels)-1, 0))
            cell_h = config.IMG_RESIZE_DIM // grid_dim
            cell_w = config.IMG_RESIZE_DIM // grid_dim

            for r_grid in range(grid_dim):
                for c_grid in range(grid_dim):
                    r_start, c_start = r_grid * cell_h, c_grid * cell_w
                    r_end = min(r_start + cell_h, config.IMG_RESIZE_DIM)
                    c_end = min(c_start + cell_w, config.IMG_RESIZE_DIM)
                    if r_start >= r_end or c_start >= c_end: continue

                    region_mag = global_magnitude[r_start:r_end, c_start:c_end]
                    region_ori = global_orientation[r_start:r_end, c_start:c_end]
                    region_gray = img_gray_np[r_start:r_end, c_start:c_end]
                    region_color = img_color_np[r_start:r_end, c_start:c_end]

                    # --- Compute HOG VLAD for region ---
                    region_hog_descs = cv_primitives.extract_hog_like_descriptors(region_mag, region_ori, config.HOG_PATCH_SIZE, config.HOG_PATCH_STRIDE, config.HOG_GRAD_BINS)
                    vlad_hog = cv_primitives.compute_vlad_vector(region_hog_descs, kmeans_hog)

                    # --- 2. Compute LBP VLAD for region ---
                    region_lbp_descs = cv_primitives.extract_lbp_descriptors_dense(region_gray, config.LBP_CELL_SIZE, config.LBP_DENSE_STRIDE)
                    vlad_lbp = cv_primitives.compute_vlad_vector(region_lbp_descs, kmeans_lbp)

                    # --- 3. Compute Color Histogram for region ---
                    if region_color.size > 0:
                         hist_color = cv_primitives.compute_color_histogram(region_color, color_bins, color_space)
                    else: hist_color = np.zeros(color_hist_dim, dtype=np.float32)

                    expected_vlad_hog_dim_check = vlad_hog_dim
                    expected_vlad_lbp_dim_check = vlad_lbp_dim
                    expected_color_hist_dim_check = color_hist_dim

                    if not (vlad_hog.shape[0] == expected_vlad_hog_dim_check and
                            vlad_lbp.shape[0] == expected_vlad_lbp_dim_check and
                            hist_color.shape[0] == expected_color_hist_dim_check):
                         print(f"Warning: Dimension mismatch in regional features at {os.path.basename(image_path)} grid ({r_grid},{c_grid}) level {grid_dim}. HOG:{vlad_hog.shape[0]}/{expected_vlad_hog_dim_check}, LBP:{vlad_lbp.shape[0]}/{expected_vlad_lbp_dim_check}, Color:{hist_color.shape[0]}/{expected_color_hist_dim_check}. Skipping region.")
                         continue

                    combined_regional = np.concatenate((vlad_hog, vlad_lbp, hist_color))
                    final_feature_vector_parts.append(combined_regional * weight)

        if not final_feature_vector_parts:
             return np.zeros(config.FINAL_SPM_FEATURE_DIM, dtype=np.float32)

        final_vec = np.concatenate(final_feature_vector_parts)

        if final_vec.shape[0] != config.FINAL_SPM_FEATURE_DIM:
             padded_vec = np.zeros(config.FINAL_SPM_FEATURE_DIM, dtype=np.float32)
             copy_len = min(final_vec.shape[0], config.FINAL_SPM_FEATURE_DIM)
             padded_vec[:copy_len] = final_vec[:copy_len]
             final_vec = padded_vec

        final_norm = np.sqrt(np.sum(final_vec**2) + 1e-9)
        if final_norm > 0: final_vec /= final_norm

        return final_vec.astype(np.float32)

    except FileNotFoundError: return np.zeros(config.FINAL_SPM_FEATURE_DIM, dtype=np.float32)
    except Exception as e:
        print(f"Error creating SPM feature for {os.path.basename(image_path)}: {e}")
        import traceback; traceback.print_exc()
        return np.zeros(config.FINAL_SPM_FEATURE_DIM, dtype=np.float32)


# Orchestrates precomputation for a dataset split
def precompute_spm_features_dataset(image_ids, image_dir, kmeans_hog, kmeans_lbp):
    """Precomputes the final complex SPM features for a list of image IDs."""
    k_hog = kmeans_hog.n_clusters_
    k_lbp = kmeans_lbp.n_clusters_
    color_bins = config.COLOR_BINS_PER_CHANNEL
    color_space = config.COLOR_SPACE
    spm_levels = config.SPM_LEVELS

    output_file = config.TRAIN_SPM_FEATURES_FILE if image_dir == config.TRAIN_IMAGE_DIR else config.VAL_SPM_FEATURES_FILE

    print(f"--- Precomputing SPM Features ({os.path.basename(image_dir)}) ---")
    print(f"Processing {len(image_ids)} images.")

    from multiprocessing import Pool, cpu_count
    kmeans_hog_path = config.KMEANS_HOG_MODEL_FILE
    kmeans_lbp_path = config.KMEANS_LBP_MODEL_FILE
    num_processes = max(1, cpu_count() - 1)
    print(f"Using {num_processes} processes for feature extraction.")
    pool = Pool(processes=num_processes)

    args = [(os.path.join(image_dir, f"COCO_{os.path.basename(image_dir)}_{img_id:012d}.jpg"),
             kmeans_hog_path, kmeans_lbp_path,
             k_hog, k_lbp, color_bins, color_space, spm_levels)
            for img_id in image_ids]

    results = []
    try:
        chunksize = max(1, len(args) // (num_processes * 10))
        results = pool.starmap(create_spm_feature_vector, tqdm(args, desc=f"Creating SPM Features ({os.path.basename(image_dir)})"), chunksize=chunksize)
    except Exception as e:
         print(f"\nError during multiprocessing starmap: {e}")
         import traceback; traceback.print_exc()
         print("\nFalling back to serial processing...")
         pool.terminate()
         pool.join()
         results = []
         for img_id in tqdm(image_ids, desc=f"Creating SPM Features ({os.path.basename(image_dir)}) [SERIAL]"):
             img_filename = f"COCO_{os.path.basename(image_dir)}_{img_id:012d}.jpg"
             img_path = os.path.join(image_dir, img_filename)
             hist = create_spm_feature_vector(img_path, kmeans_hog_path, kmeans_lbp_path, k_hog, k_lbp, color_bins, color_space, spm_levels)
             results.append(hist)

    pool.close()
    pool.join()

    spm_features = {}
    error_count = 0
    for i, img_id in enumerate(image_ids):
        hist = results[i]
        spm_features[str(img_id)] = hist
        img_path = os.path.join(image_dir, f"COCO_{os.path.basename(image_dir)}_{img_id:012d}.jpg")
        if np.sum(hist) == 0 and os.path.exists(img_path):
             error_count += 1

    print(f"Created SPM features for {len(spm_features)} images ({error_count} problematic/zero vectors).")
    data_utils.save_features_npz(spm_features, output_file)
    print("--- SPM Feature Precomputation Finished ---")
    return spm_features