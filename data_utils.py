import os
import json
import numpy as np
from tqdm import tqdm
import joblib # Needed for saving/loading KMeans (although used less here directly)
import gc
import random
import re
from collections import Counter
import nltk # Still needed for basic tokenization before Transformer tokenizer
import sys

# Import configuration
import config
# Import Transformer tokenizer to use its cleaning/tokenization
from transformers import BertTokenizer


# --- VQA Data Processing Helpers ---

def clean_text(text):
    """Basic text cleaning for questions and answers."""
    text = text.lower()
    text = re.sub(r'[^\w\s\?]', '', text) # Keep ?
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_vqa_data_raw(questions_file, annotations_file):
    """Loads raw questions and annotations and merges them into QA pairs."""
    print(f"Loading raw questions from {questions_file}")
    try:
        with open(questions_file, 'r') as f: raw_questions = json.load(f)['questions']
    except FileNotFoundError: print(f"ERROR: Questions file not found: {questions_file}"); return []
    print(f"Loading raw annotations from {annotations_file}")
    try:
        with open(annotations_file, 'r') as f: raw_annotations = json.load(f)['annotations']
    except FileNotFoundError: print(f"ERROR: Annotations file not found: {annotations_file}"); return []

    ques_map = {q['question_id']: q for q in raw_questions}

    qa_pairs = []
    print("Processing raw annotations to create QA pairs...")
    for ann in tqdm(raw_annotations):
        qid = ann['question_id']
        img_id = ann['image_id']

        if qid not in ques_map: continue

        question_info = ques_map[qid]
        question_text_raw = question_info['question']

        if not ann['answers']: continue
        answer_counts = Counter(a['answer'] for a in ann['answers'])
        most_common_answer_raw = answer_counts.most_common(1)[0][0]

        # Clean text *after* getting the raw answer/question
        question_text = clean_text(question_text_raw)
        answer_text = clean_text(most_common_answer_raw)

        if question_text and answer_text:
             qa_pairs.append({
                 'question_id': qid,
                 'image_id': img_id,
                 'question': question_text, # Store cleaned text
                 'answer': answer_text      # Store cleaned text
             })
    print(f"Loaded {len(qa_pairs)} raw QA pairs.")
    return qa_pairs


def get_image_ids_from_questions_file(questions_file):
    """Loads unique image IDs from a VQA questions file."""
    print(f"Loading unique image IDs from {questions_file}")
    try:
        with open(questions_file, 'r') as f:
            questions_data = json.load(f)['questions']
        image_ids = list(sorted(list(set(q['image_id'] for q in questions_data))))
        print(f"Found {len(image_ids)} unique image IDs.")
        return image_ids
    except FileNotFoundError:
        print(f"ERROR: Questions file not found: {questions_file}"); return []
    except Exception as e:
        print(f"ERROR loading image IDs from {questions_file}: {e}"); return []


# --- Modified build_vocab_from_qa ---
# Only builds ANSWER vocabulary now, word vocab is handled by Transformer tokenizer
def build_answer_vocab_from_qa(qa_pairs, num_top_answers=None):
    """Builds only the answer vocabulary from QA pairs."""
    print("Building answer vocabulary from provided QA pairs...")

    all_answers = [qa['answer'] for qa in qa_pairs]
    answer_counts = Counter(all_answers)

    if not answer_counts:
        print("Warning: No answers found in provided QA pairs. Answer vocabulary will be empty.")
        return {}, {}

    if num_top_answers is not None:
        num_answers_to_select = min(num_top_answers, len(answer_counts))
        print(f"Selecting top {num_answers_to_select} answers...")
        top_answers = [item[0] for item in answer_counts.most_common(num_answers_to_select)]
    else:
        top_answers = list(answer_counts.keys())
        print(f"Using all {len(top_answers)} unique answers...")

    answer_to_idx = {ans: i for i, ans in enumerate(top_answers)}
    idx_to_answer = {i: ans for ans, i in answer_to_idx.items()}
    print(f"Built answer vocabulary with {len(answer_to_idx)} entries.")

    return answer_to_idx, idx_to_answer


# --- Modified preprocess_vqa_data ---
# Does not build word vocabulary, uses MAX_TRAIN/VAL_SAMPLES for filtering/sampling
def preprocess_vqa_data(max_train_samples, max_val_samples, num_top_answers):
    """Loads, preprocesses VQA data, builds answer vocab, samples, and saves."""
    print("--- Starting VQA Data Preprocessing ---")

    # 1. Load raw data for train and val
    train_qa_raw = load_vqa_data_raw(config.TRAIN_QUESTIONS_FILE, config.TRAIN_ANNOTATIONS_FILE)
    val_qa_raw = load_vqa_data_raw(config.VAL_QUESTIONS_FILE, config.VAL_ANNOTATIONS_FILE)

    if not train_qa_raw: print("ERROR: No training QA pairs loaded raw."); sys.exit(1)
    if not val_qa_raw: print("Warning: No validation QA pairs loaded raw.");


    # 2. Build Answer Vocabulary (based on the *full raw* training data)
    # This gives us the mapping to filter the data
    answer_to_idx, idx_to_answer = build_answer_vocab_from_qa(train_qa_raw, num_top_answers=num_top_answers)

    if not answer_to_idx: print("ERROR: Answer vocabulary is empty after building from raw data."); sys.exit(1)


    # 3. Filter raw data based on the final answer vocabulary
    print("Filtering raw data based on top answers...")
    train_qa_filtered = [qa for qa in train_qa_raw if qa['answer'] in answer_to_idx]
    val_qa_filtered = [qa for qa in val_qa_raw if qa['answer'] in answer_to_idx]
    print(f"Train pairs after filtering: {len(train_qa_filtered)}")
    print(f"Val pairs after filtering: {len(val_qa_filtered)}")

    if not train_qa_filtered: print("ERROR: No training QA pairs left after answer filtering."); sys.exit(1)
    if not val_qa_filtered: print("Warning: No validation QA pairs left after answer filtering. Evaluation will be skipped.");


    # 4. Sample filtered data to get the final train/val sets used for the project
    print("Sampling filtered data...")
    random.seed(42)

    train_data = train_qa_filtered
    if len(train_data) > max_train_samples:
        random.shuffle(train_data)
        train_data = train_data[:max_train_samples]
    print(f"Final training set size: {len(train_data)}")

    val_data = val_qa_filtered
    if len(val_data) > max_val_samples:
        random.shuffle(val_data)
        val_data = val_data[:max_val_samples]
    print(f"Final validation set size: {len(val_data)}")

    if not train_data: print("ERROR: Final training set is empty after sampling."); sys.exit(1)


    # 5. Collect unique image IDs from final datasets for feature extraction
    train_image_ids = sorted(list(set(qa['image_id'] for qa in train_data)))
    val_image_ids = sorted(list(set(qa['image_id'] for qa in val_data)))


    # 6. Save processed data info
    print("Saving processed data info...")
    processed_data_info = {
        'train_data': train_data,
        'val_data': val_data, # Save even if empty
        'train_image_ids': train_image_ids, # Unique IDs from final train set
        'val_image_ids': val_image_ids,     # Unique IDs from final val set
        # Word vocab is NOT saved here, handled by Transformer tokenizer
        'answer_to_idx': answer_to_idx,
        'idx_to_answer': {str(i): ans for i, ans in idx_to_answer.items()}, # JSON needs string keys
        'num_top_answers_actual': len(answer_to_idx),
        # Word vocab size is not fixed, handled by tokenizer
        'config_params': { # Save important config params for consistency
            'MAX_TRAIN_SAMPLES': max_train_samples,
            'MAX_VAL_SAMPLES': max_val_samples,
            'NUM_TOP_ANSWERS': num_top_answers,
            # MIN_WORD_FREQ is not used for Transformer vocab
            'MAX_QUESTION_LENGTH': config.MAX_QUESTION_LENGTH,
            # Add CV config parameters here if needed for verification/prediction script
            # 'IMG_RESIZE_DIM': config.IMG_RESIZE_DIM,
            # 'K_HOG_WORDS': config.K_HOG_WORDS,
            # 'K_LBP_WORDS': config.K_LBP_WORDS,
            # 'COLOR_BINS_PER_CHANNEL': config.COLOR_BINS_PER_CHANNEL,
            # 'COLOR_SPACE': config.COLOR_SPACE,
            # 'SPM_LEVELS': config.SPM_LEVELS,
            # 'TRANSFORMER_LANGUAGE_MODEL': config.TRANSFORMER_LANGUAGE_MODEL,
        }
    }

    try:
        with open(config.PROCESSED_DATA_INFO_FILE, 'w') as f:
            json.dump(processed_data_info, f, indent=4)
        print(f"Processed data info saved to {config.PROCESSED_DATA_INFO_FILE}")
    except Exception as e:
        print(f"ERROR saving processed data info: {e}"); sys.exit(1)

    print("--- VQA Data Preprocessing Finished ---")
    # Return necessary info for the next steps
    return train_data, val_data, train_image_ids, val_image_ids, answer_to_idx # Note: word_to_idx is not returned


def load_processed_data_info():
    """Loads processed QA data, image IDs, and answer vocabulary."""
    if os.path.exists(config.PROCESSED_DATA_INFO_FILE):
        print(f"Loading processed data info from {config.PROCESSED_DATA_INFO_FILE}")
        try:
            with open(config.PROCESSED_DATA_INFO_FILE, 'r') as f:
                processed_data_info = json.load(f)

            train_data = processed_data_info.get('train_data', [])
            val_data = processed_data_info.get('val_data', [])
            train_image_ids = processed_data_info.get('train_image_ids', [])
            val_image_ids = processed_data_info.get('val_image_ids', [])
            # Word vocab is NOT loaded, as it's not saved
            answer_to_idx = processed_data_info.get('answer_to_idx', {})
            idx_to_answer_str = processed_data_info.get('idx_to_answer', {})

            # Convert string keys back to integers for idx_to_answer
            idx_to_answer = {int(k): v for k, v in idx_to_answer_str.items()}

            print(f"Loaded {len(train_data)} train QA pairs, {len(val_data)} val QA pairs.")
            print(f"Loaded {len(train_image_ids)} train image IDs, {len(val_image_ids)} val image IDs.")
            print(f"Loaded answer vocab size: {len(answer_to_idx)}.")

            if not answer_to_idx:
                 print("ERROR: Loaded answer vocabulary is empty.")
                 return [], [], [], [], {} # Return empty answer_to_idx

            # Return necessary info (no word_to_idx)
            return train_data, val_data, train_image_ids, val_image_ids, answer_to_idx

        except Exception as e:
            print(f"Error loading processed data info from {config.PROCESSED_DATA_INFO_FILE}: {e}")
            return [], [], [], [], {} # Return empty lists/dicts to signal failure
    else:
        print(f"Processed data info file not found: {config.PROCESSED_DATA_INFO_FILE}")
        return [], [], [], [], {} # Return empty lists/dicts to signal file not found


# --- Feature File Handling ---
# ... (load_features_npz, save_features_npz, load_kmeans_model functions remain the same) ...
def load_features_npz(filepath):
    if os.path.exists(filepath):
        try:
            features = np.load(filepath, allow_pickle=True)
            features_dict = {k: features[k] for k in features.files}
            features.close()
            return features_dict
        except Exception as e:
            print(f"Error loading features from {filepath}: {e}")
            return {}
    else: return {}
def save_features_npz(features_dict, filepath):
    try: np.savez_compressed(filepath, **features_dict)
    except Exception as e: print(f"Error saving features to {filepath}: {e}")
def load_kmeans_model(filepath):
    if os.path.exists(filepath):
        try: model = joblib.load(filepath)
        except Exception as e: print(f"Error loading K-Means model from {filepath}: {e}"); return None
        else: return model
    else: return None