File Structure 

vqa-project/ 
├── vqa_data/                            # VQA dataset (managed by dataset.sh) 
│   ├── Annontations/                   # JSON files for questions & annotations 
│   └── images/                         # Image folders (train2014, val2014, test2015) 
├── features_vqa_scratch_multi_spm_transformer/  # Generated features, models, outputs 
├── config.py                           # All parameters and file paths 
├── scratch_cv_primitives.py            # Implemented CV algorithms from scratch 
├── data_utils.py                       # VQA data loading and preprocessing 
├── feature_pipeline.py                 # Orchestrates classical CV feature extraction 
├── vqa_model.py                        # PyTorch Dataset and VQA model architecture 
├── train_eval.py                       # Training and evaluation loops 
├── run_vqa_scratch.py                  # Main script for training and evaluation 
├── VQA.ipynb                           # Main Jupyter Notebook containing custom prediction & CV pipeline visualization 
├── dataset.sh                          # Script to download and set up the VQA dataset 
├── requirements.txt                    # Python package dependencies 
└── README.txt                           # This file 
  

Setup Instructions 

Download the computervision-project zip file
Extract files from it.

Step 2: Create a Virtual Environment (Recommended) 

python3 -m venv venv 
source venv/bin/activate  # On Linux/macOS 
# venv\Scripts\activate    # On Windows 
We have used OCR cluster 

Step 3: Install Dependencies 

pip install -r requirements.txt 
  

Step 4: Download NLTK Data 

import nltk 
nltk.download('punkt') 
  

Step 5: Download and Set Up the VQA Dataset 

chmod +x dataset.sh 
./dataset.sh 
  

If this script fails, you may need to manually download files from the VQA Website and COCO Dataset Website. 

Step 6: Review Configuration (Optional) 

Edit config.py as needed: 

FEATURES_DIR: Where generated features are saved 
MAX_TRAIN_SAMPLES, MAX_VAL_SAMPLES: Use small values initially (e.g., 1000 and 200) 
DEVICE: Automatically uses 'cuda' if available 
Running the Project 

Open vqa.ipynb in jupyter notebook:
1. Run the "Training and Evaluating the VQA Model" cell  

This script performs: 

Data preprocessing 
Raw descriptor extraction 
Codebook building (K-Means)
Feature vector generation (SPM) 
Model training and evaluation 
It skips steps if outputs already exist. To rerun from scratch, delete the features_vqa_scratch_multi_spm_transformer/ directory. 

2. Visualizing the CV Feature Pipeline & Custom Predictions (VQA.ipynb) 


CV Feature Pipeline section: visualize feature steps using an image path input 
Custom Prediction section: test model using your image and question 
Ensure that training has completed and saved the model file (vqa_scratch_best_model.pth). 

Expected Outcome 

Quantitative: Validation accuracy (likely 28%) 
Qualitative: Visualizations and predictions in VQA.ipynb 
This project emphasizes classical CV integration with modern language models in a VQA context. 

Troubleshooting 

Import errors: Check Python path, restart Jupyter kernel 
Slow execution: Use smaller data subsets 
Missing files: Ensure dataset.sh ran successfully and config paths are correct 
Low accuracy: Expected due to classical methods focus 