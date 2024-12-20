import pandas as pd
import os
import numpy as np
import ast
from tqdm import tqdm

# Function to load CSV file
def load_csv(csv_path):
    # print("Loading CSV file...")
    df_vel_cam = pd.read_csv(csv_path)
    print(f"Loaded {len(df_vel_cam)} rows from CSV.")
    return df_vel_cam

# Function to convert image strings to arrays
def string_to_array(image_str, height, width):
    image_list = ast.literal_eval(image_str)
    image_array = np.array(image_list, dtype=np.uint8)
    image_array = image_array.reshape((height, width, 3))
    return image_array

# Function to convert image strings to arrays in the dataframe
def convert_images(df, height=200, width=200):
    # print("Converting images to arrays...")
    converted_images = []
    with tqdm(total=len(df), desc="Converting images", unit="image") as pbar:
        for _, row in df.iterrows():
            converted_image = string_to_array(row['Image_Array'], height, width)
            converted_images.append(converted_image)
            pbar.update(1)
    df['Image_Array_Converted'] = converted_images
    return df

# Function to prepare training and validation data
def prepare_data(df, height=200, width=200, split_ratio=0.8):
    # print("Preparing data for training...")
    
    images = np.stack(df['Image_Array_Converted'].values)
    linear_velocities = df['Linear_Velocity'].astype(np.float32).values
    angular_velocities = df['Angular_Velocity'].astype(np.float32).values
    
    velocities = np.array(list(zip(linear_velocities, angular_velocities)), dtype=np.float32)

    np.random.seed(42)
    indices = np.random.permutation(len(images))
    split_idx = int(split_ratio * len(images))
    
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    X_train, y_train = images[train_indices], velocities[train_indices]
    X_val, y_val = images[val_indices], velocities[val_indices]
    
    print(f"Training set size: {len(X_train)}")
    print(f"Validation set size: {len(X_val)}")
    
    return (X_train, y_train), (X_val, y_val)