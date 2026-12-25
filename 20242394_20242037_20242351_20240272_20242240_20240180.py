import os
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.metrics import(
accuracy_score , 
precision_score , 
recall_score , 
f1_score,
classification_report,
confusion_matrix
) 
import seaborn as sns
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
    return X_scaled, y,Y_onehot

def split_data(X, y, Y_onehot,  train_frac=0.70, val_frac=0.15, seed=SEED):
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(X))          
    X, y, Y_onehot = X[order], y[order], Y_onehot[order]
    a = int(train_frac * len(X))
    b = int((train_frac + val_frac) * len(X))
    return X[:a], y[:a], Y_onehot[:a], X[a:b], y[a:b], Y_onehot[a:b], X[b:], y[b:], Y_onehot[b:]

def dataset_summary(X_train, y_train, X_val, y_val, X_test, y_test):
    total = len(X_train) + len(X_val) + len(X_test)
    print("Total samples:", total)
    print("Image dimensions:", X_train.shape[1:])
    print("Number of classes:", NUM_CLASSES)
    print("Train size:", len(X_train), "- per class:", np.bincount(y_train))
    print("Validation size:", len(X_val), "- per class:", np.bincount(y_val))
    print("Test size:", len(X_test), "- per class:", np.bincount(y_test))
    
#person 2
def prepare_images(X): #already scaled to 0 to 1
    X = np.repeat(X[..., np.newaxis], 3, axis=-1)
    X = tf.image.resize(X, (224, 224))
    X = (X * 2.0) - 1.0
    return X

def get_features(X, base_model, batch_size=32):
    features_list = []

    for i in range(0, len(X), batch_size):
        batch = X[i:i + batch_size]
        batch = prepare_images(batch)
        batch_features = base_model.predict(batch, verbose=0) #(32, 7, 7, 1280)
        batch_features = tf.reduce_mean( batch_features,axis=(1, 2)) #(32, 1280)
        features_list.append(batch_features)
    return np.concatenate(features_list, axis=0).astype(np.float32)

def  extract_features(X_train, X_val, X_test):
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_model.trainable = False
    
    X_train_features = get_features(X_train, base_model)
    X_val_features = get_features(X_val, base_model)
    X_test_features = get_features(X_test, base_model)
    return X_train_features, X_val_features, X_test_features

def feature_scaling(X_train, X_val, X_test):
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    std[std == 0] = 1
    X_train_scaled = ((X_train - mean) / std).astype(np.float32)
    X_val_scaled = ((X_val - mean) / std).astype(np.float32)
    X_test_scaled = ((X_test - mean) / std).astype(np.float32)
    return X_train_scaled, X_val_scaled, X_test_scaled

#person 3

def _ask_int(message, minimum=1):
    while True:
        text = input(message).strip()
        try:
            value = int(text)
        except ValueError:
            print("Please enter a whole number.")
            continue
        if value < minimum:
            print("The number must be at least", minimum)
            continue
        return value

def get_user_config():
    num_hidden = _ask_int("Number of hidden layers: ")
    hidden_sizes = []

    for i in range(num_hidden):
        hidden_sizes.append(_ask_int("Neurons in hidden layer {}: ".format(i + 1)))

    while True:
        activation = input("Hidden activation (sigmoid / relu): ").strip().lower()
        if activation in ("sigmoid", "relu"):
            break
        print("Please type exactly 'sigmoid' or 'relu'.")

    return hidden_sizes, activation

def sigmoid(Z):
    Z = np.clip(Z, -500, 500)            #overflow prevention
    return 1.0 / (1.0 + np.exp(-Z))

def relu(Z):
    return np.maximum(0, Z)

def softmax(Z):  # score -> probability
    Z = Z - np.max(Z, axis=1, keepdims=True)  
    exp_Z = np.exp(Z)
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

def apply_activation(Z, activation):
    if activation == "relu":
        return relu(Z)
    if activation == "sigmoid":
        return sigmoid(Z)
    raise ValueError("activation must be 'relu' or 'sigmoid'")

def init_params(layer_sizes, activation, seed=0):
    rng = np.random.RandomState(seed) #random number generator for weights and biases
    params = {}
    num_layers = len(layer_sizes) - 1 #no. of transitions between layers

    for l in range(1, num_layers + 1):
        n_in, n_out = layer_sizes[l - 1], layer_sizes[l]
        is_output = (l == num_layers) 
        if activation == "relu" and not is_output:
            scale = np.sqrt(2.0 / n_in)          
        else:
            scale = np.sqrt(1.0 / n_in)          
        params["W" + str(l)] = rng.randn(n_in, n_out) * scale
        params["b" + str(l)] = np.zeros((1, n_out))

    return params

def forward(X, params, activation):
    num_layers = len(params) // 2
    cache = {"A0": X}
    A = X
    for l in range(1, num_layers):              
        Z = A @ params["W" + str(l)] + params["b" + str(l)]
        A = apply_activation(Z, activation)
        cache["Z" + str(l)] = Z
        cache["A" + str(l)] = A

    L = num_layers                               
    Z = A @ params["W" + str(L)] + params["b" + str(L)]
    probs = softmax(Z)
    cache["Z" + str(L)] = Z
    cache["A" + str(L)] = probs

    return probs, cache

def compute_loss(probs, Y):
    epsilon = 1e-12 #to avoid log(0)=-00
    probs = np.clip(probs, epsilon, 1.0)
    loss = -np.sum(Y * np.log(probs)) / len(Y) 
    return loss

def backward(Y, params, cache, activation):
    num_layers = len(params) // 2 # w,b
    grads = {}
    m = Y.shape[0] 
    probs = cache["A" + str(num_layers)] 
    dZ = probs - Y #o/p error

    for l in range(num_layers,0,-1): #calc w and b gradients
        A_prev = cache["A" + str(l - 1)]
        grads["dW" + str(l)] = (A_prev.T @ dZ) / m
        grads["db" + str(l)] = np.sum(dZ, axis=0, keepdims=True) / m

        # move to previous hidden layer
        if l > 1:
            W = params["W" + str(l)]
            dA_prev = dZ @ W.T


            Z_prev = cache["Z" + str(l - 1)]
            A_prev = cache["A" + str(l - 1)]

            #calc activation derivative & previous layer error
            if activation == "relu":
                dZ = dA_prev * (Z_prev > 0)
            elif activation == "sigmoid":
                dZ = dA_prev * A_prev * (1 - A_prev)
            else:
                raise ValueError("activation must be 'relu' or 'sigmoid'")
    return grads

def update_params(params, grads, learning_rate):
    num_layers = len(params) // 2
    for l in range(1, num_layers + 1):
        params["W" + str(l)] -= learning_rate * grads["dW" + str(l)]
        params["b" + str(l)] -= learning_rate * grads["db" + str(l)]
    return params

def train(X_train, y_train,Y_train_onehot, X_val, y_val, Y_val_onehot, params, activation, epochs=20, batch_size=64 ,learning_rate=0.01):
    history = {"train_loss": [], "val_loss": [] , "train_acc": [], "val_acc": []}
    m = X_train.shape[0]

    for epoch in range(epochs):
        indices = np.random.permutation(m) #shuffle for best training

        for start in range(0, m, batch_size):
            end = min(start + batch_size, m)
            batch_indices = indices[start:end]
            X_batch, Y_batch = X_train[batch_indices], Y_train_onehot[batch_indices]
            
            probs, cache = forward(X_batch, params, activation)
            grads = backward(Y_batch, params, cache, activation)
            params = update_params(params, grads, learning_rate)

        train_probs, _ = forward(X_train, params, activation)
        train_loss= compute_loss(train_probs, Y_train_onehot)
        train_acc = np.mean(np.argmax(train_probs, axis=1) == y_train)

        val_probs, _ = forward(X_val, params, activation)
        val_loss = compute_loss(val_probs, Y_val_onehot)
        val_acc = np.mean(np.argmax(val_probs, axis=1) == y_val)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

    return params, history

def predict(sample, params, activation ):
    sample = sample.reshape(1, -1)  # reshape to (1,1280)
    probs, _ = forward(sample , params, activation)
    class_index = np.argmax(probs ,axis=1)[0]
    print("Predicted class:" , CLASS_NAMES[class_index])
    return class_index

# person 4 (using tensorflow)
def build_model(input_size, hidden_sizes, activation, learning_rate=0.01, seed=0):
    if activation not in ("relu", "sigmoid"):
        raise ValueError("activation must be 'relu' or 'sigmoid'")

    tf.keras.utils.set_random_seed(seed) #init_params
    hidden_init = "he_normal" if activation == "relu" else "lecun_normal"

    model = tf.keras.Sequential([tf.keras.Input(shape=(input_size,))]) #A=X starting from input layer
    for size in hidden_sizes:
        model.add(tf.keras.layers.Dense(size, activation=activation,
                                        kernel_initializer=hidden_init)) #apply activation on hidden layers
    model.add(tf.keras.layers.Dense(NUM_CLASSES, activation="softmax",
                                    kernel_initializer="lecun_normal")) #apply softmax on output layer

    model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=learning_rate),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"]) #updateparameters using SGD, loss function and accuracy metric
    return model


def train_tf(model, X_train, Y_train_onehot, X_val, Y_val_onehot,
             epochs=20, batch_size=64):
    result = model.fit(X_train, Y_train_onehot,
                       validation_data=(X_val, Y_val_onehot),
                       epochs=epochs, batch_size=batch_size,
                       shuffle=True, verbose=2) #fit model to train data
    h = result.history
   
    return {"train_loss": h["loss"], "val_loss": h["val_loss"],
            "train_acc": h["accuracy"], "val_acc": h["val_accuracy"]}

def predict_tf(sample, model):
    sample = np.asarray(sample, dtype=np.float32).reshape(1, -1)
    probs = model(sample, training=False).numpy()
    class_index = int(np.argmax(probs, axis=1)[0])
    print("Predicted class:", CLASS_NAMES[class_index])
    return class_index

#person 5
def plot_results(history, model_name, save_path="results"):
    train_loss = (history["train_loss"])
    val_loss = history["val_loss"]

    train_acc = (history["train_acc"])

    val_acc = (history["val_acc"])

    if not train_loss:
        raise ValueError("History is empty.")

    epochs = range(1, len(train_loss) + 1)

    os.makedirs(save_path, exist_ok=True)

    plt.figure(figsize=(9, 5))

    plt.plot(epochs, train_loss, label="Training Loss")
    plt.plot(epochs, val_loss, label="Validation Loss")

    plt.title(model_name + " - Training vs Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(os.path.join(save_path, model_name + "_loss.png"))

    plt.show()
    plt.close()

    plt.figure(figsize=(9, 5))

    plt.plot(epochs, train_acc, label="Training Accuracy")
    plt.plot(epochs, val_acc, label="Validation Accuracy")

    plt.title(model_name + " - Training vs Validation Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(save_path, model_name + "_accuracy.png")
    )

    plt.show()
    plt.close()
    
def select_subset(X, y, samples_per_class=500, seed=SEED):

    rng = np.random.RandomState(seed)

    selected_indices = []

    for class_id in range(NUM_CLASSES):

        class_indices = np.where(y == class_id)[0]

        chosen = rng.choice(
            class_indices,
            size=min(samples_per_class, len(class_indices)),
            replace=False
        )

        selected_indices.extend(chosen)

    selected_indices = np.array(selected_indices)
    rng.shuffle(selected_indices)

    X = X[selected_indices]
    y = y[selected_indices]

    return X, y

    
def main():

    dataset_path = input("Enter folder path containing CSV files: ").strip().strip('"')

    X, y = load_data(dataset_path)
    inspect_data(X, y)

    X, y = clean_data(X, y)
    X, y = select_subset(X, y,samples_per_class=100)
    X, y, Y_onehot = preprocess_data(X, y)

    (X_train, y_train, Y_train,X_val, y_val, Y_val,X_test, y_test, Y_test) = split_data(X, y, Y_onehot)

    dataset_summary(X_train, y_train,X_val, y_val,X_test, y_test)

    print("\nExtracting Features using MobileNetV2...")

    X_train_features, X_val_features, X_test_features = extract_features(X_train,X_val,X_test)

    print("\nScaling Features...")

    X_train_scaled, X_val_scaled, X_test_scaled = (
        feature_scaling(
            X_train_features,
            X_val_features,
            X_test_features
        )
    )

    hidden_sizes, activation = get_user_config()

    layer_sizes = (
        [X_train_scaled.shape[1]]
        + hidden_sizes
        + [NUM_CLASSES]
    )

    params = init_params(layer_sizes, activation)

    print("\nTraining Manual Neural Network...")

    params, history = train(
        X_train_scaled,
        y_train,
        Y_train,
        X_val_scaled,
        y_val,
        Y_val,
        params,
        activation,
        epochs=20,
        batch_size=64,
        learning_rate=0.01
    )

    print("\nGenerating Training Plots...")

    plot_results(history, "Manual_NN")

    print("\nTraining Built-in TensorFlow Neural Network...")

    tf_model = build_model(
        input_size=X_train_scaled.shape[1],
        hidden_sizes=hidden_sizes,
        activation=activation,
        learning_rate=0.01
    )

    tf_history = train_tf(
        tf_model,
        X_train_scaled,
        Y_train,
        X_val_scaled,
        Y_val,
        epochs=20,
        batch_size=32
    )

    plot_results(tf_history,"Built_in_NN")

    print("\nAll four figures have been generated and saved!")


    print("\nEvaluating on Test Dataset...")

    test_probs, _ = forward(
        X_test_scaled, params, activation
    )

    test_loss = compute_loss(test_probs, Y_test)

    test_predictions = np.argmax(test_probs, axis=1)

    test_accuracy = np.mean(
        test_predictions == y_test
    )

    print("Test Loss:", test_loss)
    print("Test Accuracy:", test_accuracy)

    print("\nTesting One Sample...")

    prediction = predict(
        X_test_scaled[0],
        params,
        activation
    )
    print("Actual label:", CLASS_NAMES[y_test[0]])
    print("Predicted label:", CLASS_NAMES[prediction])

    # person 6 

    tf_probs = tf_model.predict(X_test_scaled, verbose=0)
    tf_predictions = np.argmax(tf_probs, axis=1)
    # manual model
    manual_accuracy = accuracy_score(y_test , test_predictions)
    manual_precision = precision_score(y_test , test_predictions , average = "weighted")
    manual_recall = recall_score(y_test , test_predictions , average = "weighted")
    manual_f1 = f1_score(y_test , test_predictions , average = "weighted")
    # tensorflow
    tf_accuracy = accuracy_score(y_test,tf_predictions)
    tf_precision = precision_score(y_test,tf_predictions,average = "weighted")
    tf_recall = recall_score(y_test,tf_predictions,average = "weighted")
    tf_f1 = f1_score(y_test,tf_predictions,average = "weighted")
    tf_test_loss = tf_model.evaluate(
        X_test_scaled,
        Y_test,
        verbose=0
    )[0]
    print(" Manual Model:")
    print("Precision:", manual_precision)
    print("Recall:", manual_recall)
    print("F1-score:", manual_f1)
    print("Manual test loss: ", test_loss)

    print(" TensorFlow Model: ")
    print("Precision:", tf_precision)
    print("Recall:", tf_recall)
    print("F1-score:", tf_f1)
    print("Tensorflow test loss: ", tf_test_loss)
    # manual model classification report
    print("  Manual model classification report:  ")
    print(classification_report(
        y_test,
        test_predictions,
        target_names=CLASS_NAMES
    ))
    print("-------------------------------------------------")
    # Tensorflow model classification report
    print("  Tensorflow model classification report: ")
    print(classification_report(
        y_test,
        tf_predictions,
        target_names=CLASS_NAMES
    ))

    # manual model confusion matrix
    manual_cm = confusion_matrix(y_test , test_predictions)

    # Tensorflow model confusion matrix
    tf_cm = confusion_matrix(y_test,tf_predictions)

    print(" Manual Mode Confusion Matrix :")
    print(manual_cm)
    print("-----------------------------------------")
    print(" Tensorflow Mode Confusion Matrix :")
    print(tf_cm)

    # manual model heatmap
    plt.figure(figsize=(10,8))
    sns.heatmap(
        manual_cm,
        annot=True, # annotate write number in each box
        fmt="d",   # format integer
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )
    plt.title("Manual Neural Netwok - Confusion Matrix")
    plt.xlabel("Predicted Labels")
    plt.ylabel("Actual Labels")
    plt.tight_layout()
    plt.show()
        # tensorfloe model heatmap
    plt.figure(figsize=(10,8))
    sns.heatmap(
        tf_cm,
        annot=True, # annotate write number in each box
        fmt="d",   # format integer
        cmap="Greens",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )
    plt.title("Tanserflow Neural Netwok - Confusion Matrix")
    plt.xlabel("Predicted Labels")
    plt.ylabel("Actual Labels")
    plt.tight_layout()
    plt.show()

    comparison_df = pd.DataFrame({
        "Metric": ["Accuracy" , "Precision" , "Recall" , "F1-score" , "Test_Loss"],
        "Manual Model" : [
            manual_accuracy,
            manual_precision,
            manual_recall,
            manual_f1,
            test_loss
        ],
        "TensorFlow Model" : [
            tf_accuracy,
            tf_precision,
            tf_recall,
            tf_f1,
            tf_test_loss
        ]

    })
    print(" Model Comparison:")
    print(comparison_df)

main()
