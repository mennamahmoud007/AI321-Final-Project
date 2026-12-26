# Fashion MNIST Classification

This project compares two neural-network implementations on the Fashion MNIST dataset:

- A neural network implemented manually with NumPy
- A TensorFlow/Keras neural network

Both models use MobileNetV2 to extract 1280-dimensional features from the images. The project includes data validation and cleaning, feature scaling, interactive model configuration, training curves, test metrics, classification reports, confusion matrices, and a side-by-side model comparison.

## Dataset

The project uses:

- `fashion-mnist_train.csv`
- `fashion-mnist_test.csv`

Each CSV contains a label in the first column followed by 784 pixel values. The script combines both files, removes invalid and duplicate images, and randomly selects 100 images per class for a total subset of up to 1000 samples.

The subset is split into:

- 70% training
- 15% validation
- 15% test

The split and subset selection use seed `42` for reproducible results.

## Classes

| ID | Class |
|---:|---|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

## Requirements

- Python 3.10 or newer
- NumPy
- pandas
- TensorFlow
- Matplotlib
- scikit-learn
- seaborn

Install the Python dependencies with:

```powershell
python -m pip install numpy pandas tensorflow matplotlib scikit-learn seaborn
```

An internet connection is required the first time the script downloads the ImageNet-pretrained MobileNetV2 weights.

## Run the Project

From the project directory, run:

```powershell
python "20242394_20242037_20242351_20240272_20242240_20240180.py"
```

When prompted:

1. Enter the folder containing `fashion-mnist_train.csv` and `fashion-mnist_test.csv`.
2. Enter the number of hidden layers.
3. Enter the number of neurons in each hidden layer.
4. Choose `relu` or `sigmoid` as the hidden-layer activation.

Example model configuration:

```text
Number of hidden layers: 2
Neurons in hidden layer 1: 128
Neurons in hidden layer 2: 64
Hidden activation (sigmoid / relu): relu
```

## Model Details

### Manual NumPy Neural Network

- Forward propagation
- Softmax output
- Cross-entropy loss
- Backpropagation
- Mini-batch gradient descent
- ReLU or sigmoid hidden activations

### TensorFlow Neural Network

- Dense hidden layers
- ReLU or sigmoid hidden activations
- Softmax output
- Categorical cross-entropy loss
- SGD optimizer

Both implementations train for 20 epochs with a learning rate of `0.01`.

## Output

The script prints:

- Dataset shape and validation information
- Train, validation, and test split sizes
- Training and validation loss and accuracy by epoch
- Test loss and accuracy
- Precision, recall, and F1-score
- Classification reports
- Confusion matrices
- A metric comparison table

Training and validation plots are saved in the `results/` directory:

- `Manual_NN_loss.png`
- `Manual_NN_accuracy.png`
- `Built_in_NN_loss.png`
- `Built_in_NN_accuracy.png`

The script also displays the two confusion-matrix heatmaps.

## Project Files

- `20242394_20242037_20242351_20240272_20242240_20240180.py` - data processing, feature extraction, model training, evaluation, and visualization
- `fashion-mnist_train.csv` - training CSV
- `fashion-mnist_test.csv` - test CSV
- `archive/` - original MNIST binary image and label files
- `Fashion MNIST Classification Report.pdf` - project report
