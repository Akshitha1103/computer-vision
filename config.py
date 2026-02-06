import os
import numpy as np # Needed for calculating derived dimensions
import torch
# --- General Configuration ---
DATA_DIR = '../vqa_data' # Base directory for dataset
ANNOTATIONS_DIR = os.path.join(DATA_DIR, 'annotations') # Directory containing JSONs
IMAGES_DIR = os.path.join(DATA_DIR, 'images') # Directory containing image folders
# Use a specific directory for this project's features/models output
FEATURES_DIR = 'features_vqa_scratch_multi_spm_transformer' # Updated directory name

# Data Source Files
# Paths to the specific questions, annotations, and image directories
TRAIN_QUESTIONS_FILE = os.path.join(ANNOTATIONS_DIR, 'v2_OpenEnded_mscoco_train2014_questions.json')
TRAIN_ANNOTATIONS_FILE = os.path.join(ANNOTATIONS_DIR, 'v2_mscoco_train2014_annotations.json')
TRAIN_IMAGE_DIR = os.path.join(IMAGES_DIR, 'train2014')

VAL_QUESTIONS_FILE = os.path.join(ANNOTATIONS_DIR, 'v2_OpenEnded_mscoco_val2014_questions.json')
VAL_ANNOTATIONS_FILE = os.path.join(ANNOTATIONS_DIR, 'v2_mscoco_val2014_annotations.json')
VAL_IMAGE_DIR = os.path.join(IMAGES_DIR, 'val2014')

TEST_DEV_QUESTIONS_FILE = os.path.join(ANNOTATIONS_DIR, 'v2_OpenEnded_mscoco_test-dev2015_questions.json')
TEST_ANNOTATIONS_FILE = os.path.join(ANNOTATIONS_DIR, 'v2_OpenEnded_mscoco_test2015_questions.json')
TEST_IMAGE_DIR = os.path.join(IMAGES_DIR, 'test2015')
USE_SCIPY_CONVOLVE = True
# Intermediate/Output Files
# File for processed VQA data (sampled QA pairs, answer vocab)
# Word vocab will be handled by Transformer tokenizer now
PROCESSED_DATA_INFO_FILE = os.path.join(FEATURES_DIR, 'vqa_processed_data_info.json')

# Raw Descriptor Files for Codebook Building
HOG_DESCRIPTORS_FILE = os.path.join(FEATURES_DIR, 'hog_descriptors_for_kmeans.npy')
LBP_DESCRIPTORS_FILE = os.path.join(FEATURES_DIR, 'lbp_descriptors_for_kmeans.npy')

# Files to save the trained K-Means models (visual vocabularies)
KMEANS_HOG_MODEL_FILE = os.path.join(FEATURES_DIR, 'scratch_kmeans_hog_model.joblib')
KMEANS_LBP_MODEL_FILE = os.path.join(FEATURES_DIR, 'scratch_kmeans_lbp_model.joblib')

# Files to save the final, precomputed SPM features for the datasets used in VQA training/validation
TRAIN_SPM_FEATURES_FILE = os.path.join(FEATURES_DIR, 'train_spm_features.npz')
VAL_SPM_FEATURES_FILE = os.path.join(FEATURES_DIR, 'val_spm_features.npz')
TEST_SPM_FEATURES_FILE = os.path.join(FEATURES_DIR, 'test_spm_features.npz')

# File to save the weights of the trained VQA model
TRAINED_MODEL_FILE = os.path.join(FEATURES_DIR, 'vqa_scratch_best_model.pth')


# --- VQA Dataset & Sampling Parameters ---
# Parameters controlling the size of the dataset subset used for VQA training/validation
# ADJUST THESE CAREFULLY based on available compute resources and desired dataset size.
# Setting large to use all filtered data.
MAX_TRAIN_SAMPLES = 45000
MAX_VAL_SAMPLES = 25000

# Images for codebook building might still need sampling if the full list is too big for memory/time
MAX_IMAGES_FOR_CODEBOOK = 7000
MAX_DESCRIPTORS_PER_TYPE_CODEBOOK = 100000

# Answer Processing: Only predict answers from the top N most frequent in the training set.
NUM_TOP_ANSWERS = 10000

# Question Processing (for Transformer): Parameters for handling text data.
# Note: Max length is for the Transformer tokenizer, includes special tokens ([CLS], [SEP]).
MAX_QUESTION_LENGTH = 25 # BERT input sequence length


# --- Custom Feature Extractor Parameters ---
# Parameters defining how the image features are computed.
IMG_RESIZE_DIM = 96
HOG_PATCH_SIZE = 12
HOG_PATCH_STRIDE = 6
HOG_GRAD_BINS = 9

LBP_CELL_SIZE = 8
LBP_DENSE_STRIDE = 4

COLOR_SPACE = 'HSV'
COLOR_BINS_PER_CHANNEL = 8


# --- BoVW & VLAD Parameters (Used internally by feature_pipeline) ---
# Number of clusters (visual words) for K-Means codebooks.
K_HOG_WORDS = 128
K_LBP_WORDS = 64

# VLAD dimensionality (Calculated based on K and descriptor dimension).
# VLAD dim = K * Descriptor_Dim. HOG descriptor has GRAD_BINS (9) dimensions after normalization.
# LBP descriptor has 256 dimensions (histogram of LBP codes 0-255).
VLAD_HOG_DIM_CALC = K_HOG_WORDS * HOG_GRAD_BINS
VLAD_LBP_DIM_CALC = K_LBP_WORDS * 256


# --- SPM Parameters ---
# Grid dimensions for Spatial Pyramid Matching levels. Features are computed for each region in each grid.
SPM_LEVELS = [1, 2]
NUM_SPM_REGIONS_CALC = sum([level**2 for level in SPM_LEVELS])


# --- Derived Parameters (Calculated, do not change directly) ---
# These will be calculated based on the K values determined from the *loaded or built* K-Means models
# The variables starting with ACTUAL will be updated in run_vqa_scratch.py after loading models.
# Initial values based on config K are for placeholder calculations.
K_HOG_WORDS_ACTUAL = K_HOG_WORDS # Placeholder, updated by loaded model
K_LBP_WORDS_ACTUAL = K_LBP_WORDS # Placeholder, updated by loaded model

COLOR_HIST_DIM_ACTUAL = COLOR_BINS_PER_CHANNEL ** 3 # Calculated correctly

VLAD_HOG_DIM_ACTUAL = VLAD_HOG_DIM_CALC # Placeholder, depends on ACTUAL K
VLAD_LBP_DIM_ACTUAL = VLAD_LBP_DIM_CALC # Placeholder, depends on ACTUAL K

FEATURE_DIM_PER_REGION_ACTUAL = VLAD_HOG_DIM_ACTUAL + VLAD_LBP_DIM_ACTUAL + COLOR_HIST_DIM_ACTUAL # Placeholder
NUM_SPM_REGIONS_ACTUAL = NUM_SPM_REGIONS_CALC # This is based on SPM_LEVELS, should be consistent
WARMUP_RATIO = 0.05 
FUSION_DIM = 512
LR_SCHEDULER_TYPE = 'cosine_with_warmup'
# The final dimension of the SPM feature vector for one image.
# This will be updated in run_vqa_scratch.py after loading/building K-Means.
FINAL_SPM_FEATURE_DIM = NUM_SPM_REGIONS_ACTUAL * FEATURE_DIM_PER_REGION_ACTUAL

K_HOG_WORDS_ACTUAL = K_HOG_WORDS # Placeholder, updated by loaded model
K_LBP_WORDS_ACTUAL = K_LBP_WORDS # Placeholder, updated by loaded model

COLOR_HIST_DIM_CALC = COLOR_BINS_PER_CHANNEL ** 3 # Calculated correctly <<< THIS LINE MUST BE PRESENT

VLAD_HOG_DIM_CALC = K_HOG_WORDS * HOG_GRAD_BINS # Placeholder, depends on ACTUAL K
VLAD_LBP_DIM_CALC = K_LBP_WORDS * 256 # Placeholder, depends on ACTUAL K

FEATURE_DIM_PER_REGION_CALC = VLAD_HOG_DIM_CALC + VLAD_LBP_DIM_CALC + COLOR_HIST_DIM_CALC # Placeholder
NUM_SPM_REGIONS_CALC = sum([level**2 for level in SPM_LEVELS]) # Calculated correctly

FINAL_SPM_FEATURE_DIM_CALC = NUM_SPM_REGIONS_CALC * FEATURE_DIM_PER_REGION_CALC # Placeholder

# The actual FINAL_SPM_FEATURE_DIM and feature dimensions per region
# will be determined after K-Means models are loaded or built.
# Store these placeholder values here, but the code should recalculate/verify.
FINAL_SPM_FEATURE_DIM = FINAL_SPM_FEATURE_DIM_CALC
# Add actual dimension variables which will be updated in run_vqa_scratch.py
K_HOG_WORDS_ACTUAL = K_HOG_WORDS
K_LBP_WORDS_ACTUAL = K_LBP_WORDS
VLAD_HOG_DIM_ACTUAL = VLAD_HOG_DIM_CALC
VLAD_LBP_DIM_ACTUAL = VLAD_LBP_DIM_CALC
COLOR_HIST_DIM_ACTUAL = COLOR_HIST_DIM_CALC
FEATURE_DIM_PER_REGION_ACTUAL = FEATURE_DIM_PER_REGION_CALC
NUM_SPM_REGIONS_ACTUAL = NUM_SPM_REGIONS_CALC
# --- VQA Model Parameters ---
# Parameters defining the neural network architecture.
# Word Embedding is now handled by the Transformer
# GRU is replaced by Transformer
# The output dimension of the Transformer is its hidden size (e.g., 768 for bert-base-uncased)
TRANSFORMER_LANGUAGE_MODEL = 'bert-base-uncased' # Specify the pre-trained BERT model
# BERT_OUTPUT_DIM = 768 # Hardcode BERT hidden size if needed, or get it dynamically


CLASSIFIER_HIDDEN_DIM = 128 # Number of units in the hidden layer(s) of the final classifier MLP.


# --- Training Parameters ---
# Parameters controlling the training process.
BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 25
WEIGHT_DECAY = 1e-3


# --- K-Means from Scratch Parameters ---
# Parameters for  custom K-Means implementation.
KMEANS_MAX_ITER = 30
KMEANS_TOLERANCE = 1e-3


# --- Global Flags / Options ---
# Flags to control optional behavior.
USE_SCIPY_CONVOLVE = True # Set to False to use pure NumPy convolution for gradients (slower).
# USE_SKLEARN_KMEANS = True # (Optional flag if  add sklearn K-Means as an option)
COLOR_HIST_DIM_CALC = COLOR_BINS_PER_CHANNEL ** 3

# --- Device ---
# Automatically set device to GPU if available, otherwise CPU.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Create the features output directory if it doesn't exist when config is first loaded
os.makedirs(FEATURES_DIR, exist_ok=True)

print("\n--- Configuration Loaded ---")
print(f"Feature Output Dir: {FEATURES_DIR}")
print(f"Train Samples (max): {MAX_TRAIN_SAMPLES}, Val Samples (max): {MAX_VAL_SAMPLES}")
print(f"Codebook Images (max): {MAX_IMAGES_FOR_CODEBOOK}, Codebook Descriptors (max per type): {MAX_DESCRIPTORS_PER_TYPE_CODEBOOK}")
print(f"Image Resize: {IMG_RESIZE_DIM}x{IMG_RESIZE_DIM}")
print(f"HOG K (config): {K_HOG_WORDS}, LBP K (config): {K_LBP_WORDS}")
print(f"Color Bins ({COLOR_SPACE}): {COLOR_BINS_PER_CHANNEL}, Color Dim (calc): {COLOR_HIST_DIM_CALC}")
print(f"SPM Levels: {SPM_LEVELS}, Total Regions (calc): {NUM_SPM_REGIONS_CALC}")
print(f"VLAD HOG Dim (calc): {VLAD_HOG_DIM_CALC}, VLAD LBP Dim (calc): {VLAD_LBP_DIM_CALC}")
print(f"Feature Dim Per Region (calc): {FEATURE_DIM_PER_REGION_CALC}")
print(f"Final SPM Feature Dimension (calc): {FINAL_SPM_FEATURE_DIM_CALC}")
print(f"Transformer Language Model: {TRANSFORMER_LANGUAGE_MODEL}")
print(f"Max Question Length: {MAX_QUESTION_LENGTH}")
print(f"Classifier Hidden Dim: {CLASSIFIER_HIDDEN_DIM}, Num Top Answers (max): {NUM_TOP_ANSWERS}")
print(f"Batch Size: {BATCH_SIZE}, Learning Rate: {LEARNING_RATE}, Epochs: {NUM_EPOCHS}, Weight Decay: {WEIGHT_DECAY}")
print(f"Using SciPy Convolve: {USE_SCIPY_CONVOLVE}")
print(f"Device: {DEVICE}")
print("-------------------------\n")
