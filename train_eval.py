# train_eval.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import gc
import warnings

import config
# Import the necessary scheduler function from transformers
from transformers import get_cosine_schedule_with_warmup

# --- Training and Evaluation Functions ---

# Modified function signature to accept the scheduler
def train_epoch(model, dataloader, optimizer, criterion, device, scheduler=None):
    """Trains the model for one epoch."""
    model.train()
    total_loss = 0
    correct_predictions = 0
    total_samples = 0

    progress_bar = tqdm(dataloader, desc="Training", leave=False)
    for i, (img_feat, q_input_ids, q_attention_mask, labels) in enumerate(progress_bar):
        img_feat = img_feat.to(device)
        q_input_ids = q_input_ids.to(device)
        q_attention_mask = q_attention_mask.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        # Pass inputs to the model
        outputs = model(image_features=img_feat, q_input_ids=q_input_ids, q_attention_mask=q_attention_mask)

        loss = criterion(outputs, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # Adjust max_norm if needed

        optimizer.step()

        # !!! Step the scheduler AFTER optimizer.step() !!!
        if scheduler is not None:
             scheduler.step()

        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        correct = (predicted == labels).sum().item()
        correct_predictions += correct
        total_samples += labels.size(0)
        batch_acc = correct / labels.size(0)

        progress_bar.set_postfix(loss=loss.item(), acc=f"{batch_acc:.3f}", lr=optimizer.param_groups[0]['lr']) # Show LR in progress bar

        # if i % 50 == 0:
        #    gc.collect(); torch.cuda.empty_cache()


    avg_loss = total_loss / len(dataloader)
    accuracy = correct_predictions / total_samples
    return avg_loss, accuracy


# Evaluate function remains the same, as scheduler is only for training
def evaluate(model, dataloader, criterion, device):
    """Evaluates the model on the validation set."""
    model.eval()
    total_loss = 0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():
        progress_bar = tqdm(dataloader, desc="Evaluating", leave=False)
        for img_feat, q_input_ids, q_attention_mask, labels in progress_bar:
            img_feat = img_feat.to(device)
            q_input_ids = q_input_ids.to(device)
            q_attention_mask = q_attention_mask.to(device)
            labels = labels.to(device)

            outputs = model(image_features=img_feat, q_input_ids=q_input_ids, q_attention_mask=q_attention_mask)

            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            correct = (predicted == labels).sum().item()
            correct_predictions += correct
            total_samples += labels.size(0)
            batch_acc = correct / labels.size(0)

            progress_bar.set_postfix(loss=loss.item(), acc=f"{batch_acc:.3f}")


    avg_loss = total_loss / len(dataloader)
    accuracy = correct_predictions / total_samples
    return avg_loss, accuracy