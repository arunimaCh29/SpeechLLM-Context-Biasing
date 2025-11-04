#!/usr/bin/env python3

import os
from huggingface_hub import login

def read_token_from_file(file_path):
    """
    Read Hugging Face token from a file
    
    Args:
        file_path (str): Path to the file containing the token
        
    Returns:
        str: The Hugging Face token
    """
    try:
        with open(file_path, 'r') as file:
            token = file.read().strip()
        return token
    except FileNotFoundError:
        raise FileNotFoundError(f"Token file not found at {file_path}")
    except Exception as e:
        raise Exception(f"Error reading token from file: {str(e)}")

def huggingface_login(token_file_path):
    """
    Perform Hugging Face login using token from file
    
    Args:
        token_file_path (str): Path to the file containing the token
    """
    try:
        # Read token from file
        token = read_token_from_file(token_file_path)
        
        # Perform login
        login(token=token)
        
        print("Successfully logged into Hugging Face!")
        
    except Exception as e:
        print(f"Error during Hugging Face login: {str(e)}")
