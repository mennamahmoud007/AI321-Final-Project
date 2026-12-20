import os
import pandas as pd
import numpy as np

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
NUM_CLASSES = 10
IMG_SIZE = 28
SEED = 42

def load_data(path):
    train_df = pd.read_csv(os.path.join(path, "fashion-mnist_train.csv"))   
    test_df = pd.read_csv(os.path.join(path, "fashion-mnist_test.csv"))     
    df = pd.concat([train_df, test_df], ignore_index=True)                 
    y = df.iloc[:, 0].values.astype(int)                                   
    X = df.iloc[:, 1:].values.astype(np.float32).reshape(-1, IMG_SIZE, IMG_SIZE)
    print("Loaded X:", X.shape, " y:", y.shape)
    return X, y

def inspect_data(X, y):
    print("Image shape:", X.shape[1:])
    print("Missing values:", int(np.isnan(X).sum()))
    print("Pixel range:", X.min(), "to", X.max())
    print("Labels found:", np.unique(y))
    print("Images per class:", np.bincount(y))

def clean_data(X, y):
    flat = X.reshape(len(X), -1)                      
    valid = (~np.isnan(flat).any(axis=1)             
             & (flat >= 0).all(axis=1) & (flat <= 255).all(axis=1)
             & (y >= 0) & (y <= 9))
    X, flat, y = X[valid], flat[valid], y[valid]     
    print("Removed invalid rows:", (~valid).sum())
    _, keep = np.unique(flat, axis=0, return_index=True)  
    keep = np.sort(keep)
    print("Removed duplicate images:", len(X) - len(keep))
    return X[keep], y[keep]

def preprocess_data(X, y):
    # scale pixel from 0 to 1
    X_scaled = (X / 255.0).astype(np.float32)
    # one-hot encode labels
    Y_onehot = np.zeros((len(y), NUM_CLASSES), dtype=np.float32)
    Y_onehot[np.arange(len(y)), y] = 1.0
    return X_scaled, Y_onehot

def split_data(X, y, train_frac=0.70, val_frac=0.15, seed=SEED):
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(X))          
    X, y = X[order], y[order]
    a = int(train_frac * len(X))
    b = int((train_frac + val_frac) * len(X))
    return X[:a], y[:a], X[a:b], y[a:b], X[b:], y[b:]

def dataset_summary(X_train, y_train, X_val, y_val, X_test, y_test):
    total = len(X_train) + len(X_val) + len(X_test)
    print("Total samples:", total)
    print("Image dimensions:", X_train.shape[1:])
    print("Number of classes:", NUM_CLASSES)
    print("Train size:", len(X_train), "- per class:", np.bincount(y_train))
    print("Validation size:", len(X_val), "- per class:", np.bincount(y_val))
    print("Test size:", len(X_test), "- per class:", np.bincount(y_test))






