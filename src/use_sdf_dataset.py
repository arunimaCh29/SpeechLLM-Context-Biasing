#!/usr/bin/env python3
"""
Script to load and use the SDF dataset from Hugging Face
Dataset: https://huggingface.co/datasets/minghanw/sdf_dataset_en
"""

import os
from huggingface_login import huggingface_login
from datasets import load_dataset
import pandas as pd

def load_sdf_dataset():
    """
    Load the SDF dataset from Hugging Face
    
    Returns:
        Dataset: The loaded dataset object
    """
    try:
               
        # Load the dataset
        print("Loading SDF dataset...")
        dataset = load_dataset("minghanw/sdf_dataset_en")
        
        print("Dataset loaded successfully!")
        return dataset
        
    except Exception as e:
        print(f"Error loading dataset: {str(e)}")
        return None

def explore_dataset(dataset):
    """
    Explore the dataset structure and content
    
    Args:
        dataset: The loaded dataset object
    """
    if dataset is None:
        print("Cannot explore dataset - dataset is None")
        return
    
    try:
        print("\n=== Dataset Information ===")
        print(f"Dataset type: {type(dataset)}")
        print(f"Dataset keys: {list(dataset.keys())}")
        
        # Display dataset splits
        print("\n=== Dataset Splits ===")
        for split_name in dataset.keys():
            print(f"- {split_name}: {len(dataset[split_name])} samples")
        
        # Display first few examples from train split (if available)
        if 'train' in dataset:
            print("\n=== Sample Data (Train Split) ===")
            train_data = dataset['train']
            for i in range(min(1, len(train_data))):
                print(f"\nSample {i+1}:")
                for key, value in train_data[i].items():
                    if isinstance(value, str) and len(value) > 100:
                        print(f"  {key}: {value[:100]}...")
                    else:
                        print(f"  {key}: {value}")
        
        # Display dataset features
        if 'train' in dataset:
            print("\n=== Dataset Features ===")
            print(dataset['train'].features)
            
    except Exception as e:
        print(f"Error exploring dataset: {str(e)}")


def main():
    """
    Main function to demonstrate usage of the SDF dataset
    """
    print("=== SDF Dataset Usage Example ===")
    
    huggingface_login('secrets.txt')
    # Load the dataset
    dataset = load_sdf_dataset()
    
    # Explore the dataset
    explore_dataset(dataset)
    
    
    print("\n=== Script completed ===")

if __name__ == "__main__":
    main()