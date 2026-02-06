import torch
import torch.nn as nn
from torch.utils.data import Dataset
import numpy as np
import os
from transformers import BertModel, BertTokenizer, BertConfig
import warnings


import config


class VQADataset(Dataset):
    """
    PyTorch Dataset for VQA using precomputed SPM image features
    and processing questions on the fly with a Transformer tokenizer.
    Loads answer labels for training/validation.
    """
    def __init__(self, qa_data, spm_features_dict, answer_to_idx, max_q_len):
        self.qa_data = qa_data
        self.spm_features = spm_features_dict
        self.answer_to_idx = answer_to_idx
        self.max_q_len = max_q_len

        self.tokenizer = BertTokenizer.from_pretrained(config.TRANSFORMER_LANGUAGE_MODEL)
        self.pad_token_id = self.tokenizer.pad_token_id
        self.unk_token_id = self.tokenizer.unk_token_id
        if self.unk_token_id is None: warnings.warn("Transformer tokenizer does not define unk_token_id. Using 100 as fallback."); self.unk_token_id = 100


        if self.spm_features:
            spm_keys = list(self.spm_features.keys())
            if spm_keys:
                sample_feature = self.spm_features[spm_keys[0]]
                if sample_feature.shape[0] != config.FINAL_SPM_FEATURE_DIM:
                    warnings.warn(f"Loaded SPM feature dimension ({sample_feature.shape[0]}) does not match config ({config.FINAL_SPM_FEATURE_DIM}). Check precomputation output.")


    def __len__(self):
        return len(self.qa_data)

    def __getitem__(self, idx):
        item = self.qa_data[idx]
        img_id = item['image_id']
        question = item['question']
        answer = item['answer']

        img_id_str = str(img_id)
        img_feat = self.spm_features.get(img_id_str)
        if img_feat is None or img_feat.shape[0] != config.FINAL_SPM_FEATURE_DIM:
            img_feat = np.zeros(config.FINAL_SPM_FEATURE_DIM, dtype=np.float32)
        img_feat_tensor = torch.from_numpy(img_feat)

        encoding = self.tokenizer(
            question, add_special_tokens=True, max_length=self.max_q_len, truncation=True, padding='max_length', return_tensors='pt'
        )
        q_input_ids = encoding['input_ids'].squeeze(0)
        q_attention_mask = encoding['attention_mask'].squeeze(0)

        answer_idx = self.answer_to_idx.get(answer)
        if answer_idx is None:
             raise ValueError(f"Answer '{answer}' for question_id {item['question_id']} not found in answer_to_idx map during dataset creation!")
        answer_label = torch.tensor(answer_idx, dtype=torch.long)

        return img_feat_tensor, q_input_ids, q_attention_mask, answer_label


class VQATestDataset(Dataset):
    """
    PyTorch Dataset for VQA Test data using precomputed SPM image features
    and processing questions on the fly with a Transformer tokenizer.
    Does NOT load answer labels.
    """
    def __init__(self, test_qa_data, spm_features_dict, max_q_len):
        self.test_qa_data = test_qa_data
        self.spm_features = spm_features_dict
        self.max_q_len = max_q_len

        self.tokenizer = BertTokenizer.from_pretrained(config.TRANSFORMER_LANGUAGE_MODEL)
        self.pad_token_id = self.tokenizer.pad_token_id
        self.unk_token_id = self.tokenizer.unk_token_id
        if self.unk_token_id is None: warnings.warn("Transformer tokenizer does not define unk_token_id. Using 100 as fallback."); self.unk_token_id = 100


        if self.spm_features:
            spm_keys = list(self.spm_features.keys())
            if spm_keys:
                sample_feature = self.spm_features[spm_keys[0]]
                if sample_feature.shape[0] != config.FINAL_SPM_FEATURE_DIM:
                    warnings.warn(f"Loaded SPM feature dimension ({sample_feature.shape[0]}) does not match config ({config.FINAL_SPM_FEATURE_DIM}). Check precomputation output.")


    def __len__(self):
        return len(self.test_qa_data)

    def __getitem__(self, idx):
        item = self.test_qa_data[idx]
        img_id = item['image_id']
        question = item['question']
        q_id = item['question_id']

        img_id_str = str(img_id)
        img_feat = self.spm_features.get(img_id_str)
        if img_feat is None or img_feat.shape[0] != config.FINAL_SPM_FEATURE_DIM:
            img_feat = np.zeros(config.FINAL_SPM_FEATURE_DIM, dtype=np.float32)
        img_feat_tensor = torch.from_numpy(img_feat)

        cleaned_q = question
        encoding = self.tokenizer(
            cleaned_q, add_special_tokens=True, max_length=self.max_q_len, truncation=True, padding='max_length', return_tensors='pt'
        )
        q_input_ids = encoding['input_ids'].squeeze(0)
        q_attention_mask = encoding['attention_mask'].squeeze(0)

        return img_feat_tensor, q_input_ids, q_attention_mask, q_id


# --- Modified VqaScratchSPM_Transformer for Element-wise Fusion ---
class VqaScratchSPM_Transformer(nn.Module):
    """
    VQA Model using Scratch SPM features and a Pre-trained Language Transformer
    with Element-wise Multiplication Fusion.
    """
    def __init__(self, spm_feature_dim, fusion_dim, num_answer_classes): # Modified __init__ to accept fusion_dim
        super(VqaScratchSPM_Transformer, self).__init__()

        # --- Language Model (Pre-trained Transformer) ---
        self.bert = BertModel.from_pretrained(config.TRANSFORMER_LANGUAGE_MODEL)
        # Freeze BERT weights
        for param in self.bert.parameters():
             param.requires_grad = False
        print(f"Pre-trained {config.TRANSFORMER_LANGUAGE_MODEL} model loaded and frozen.")

        # Get BERT output dimension
        bert_output_dim = self.bert.config.hidden_size


        # --- Image Feature Processing (MLP on SPM vector) ---
        # Project SPM features to the fusion dimension
        self.image_processor = nn.Sequential(
             nn.Linear(spm_feature_dim, fusion_dim), # Project to fusion_dim
             nn.BatchNorm1d(fusion_dim),
             nn.ReLU(),
             nn.Dropout(0.5)
         )
        # Output dimension of image_processor is fusion_dim


        # --- Question Feature Processing (MLP on BERT output) ---
        # Project BERT [CLS] token output to the fusion dimension
        self.question_processor = nn.Sequential(
             nn.Linear(bert_output_dim, fusion_dim), # Project to fusion_dim
             nn.BatchNorm1d(fusion_dim), # BatchNorm often helpful before fusion
             nn.ReLU(),
             nn.Dropout(0.5)
        )
        # Output dimension of question_processor is fusion_dim


        # --- Fusion ---
        # Fusion is now Element-wise Multiplication. The input dimension to the classifier
        # is the dimension of the result of the multiplication, which is fusion_dim.
        fusion_input_dim = fusion_dim # Result of element-wise multiplication

        # --- Classifier ---
        # Input dimension matches the fusion dimension
        self.classifier = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_dim), # First classifier layer operates on fusion_dim
            nn.BatchNorm1d(fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(fusion_dim, num_answer_classes) # Output logits
        )

    # Forward pass takes image_features, input_ids, and attention_mask
    def forward(self, image_features, q_input_ids, q_attention_mask):
        batch_size = image_features.size(0)

        # --- Image Feature Processing ---
        processed_img_features = self.image_processor(image_features) # (batch_size, fusion_dim)


        # --- Question Processing (via BERT) ---
        outputs = self.bert(input_ids=q_input_ids, attention_mask=q_attention_mask)
        q_representation = outputs.pooler_output # (batch_size, bert_output_dim)

        # Process BERT output through the question processor MLP
        processed_q_features = self.question_processor(q_representation) # (batch_size, fusion_dim)


        # --- Fusion ---
        # Element-wise Multiplication Fusion
        fused_features = processed_img_features * processed_q_features # (batch_size, fusion_dim)


        # --- Classification ---
        logits = self.classifier(fused_features) # (batch_size, num_answer_classes)

        return logits