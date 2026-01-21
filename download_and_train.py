"""
Download the Kaggle Fake and Real News Dataset using kagglehub
and train the model with the full dataset.
"""

import os
import shutil

# Download dataset using kagglehub
print("Downloading dataset from Kaggle...")
import kagglehub

# Download latest version
path = kagglehub.dataset_download("clmentbisaillon/fake-and-real-news-dataset")
print(f"Dataset downloaded to: {path}")

# Copy files to data/raw directory
raw_data_dir = os.path.join(os.path.dirname(__file__), 'data', 'raw')
os.makedirs(raw_data_dir, exist_ok=True)

# Find and copy the CSV files
for file in os.listdir(path):
    if file.endswith('.csv'):
        src = os.path.join(path, file)
        dst = os.path.join(raw_data_dir, file)
        print(f"Copying {file} to {raw_data_dir}...")
        shutil.copy2(src, dst)

print("\nDataset files copied successfully!")
print(f"Files in {raw_data_dir}:")
for f in os.listdir(raw_data_dir):
    if f.endswith('.csv'):
        print(f"  - {f}")

# Now train the model
print("\n" + "="*60)
print("Starting training with full dataset...")
print("="*60 + "\n")

# Import and run training
from src.train import TrainingPipeline

fake_path = os.path.join(raw_data_dir, 'Fake.csv')
true_path = os.path.join(raw_data_dir, 'True.csv')

pipeline = TrainingPipeline(output_dir='models')
pipeline.run(fake_path=fake_path, real_path=true_path, tune_hyperparameters=False)
