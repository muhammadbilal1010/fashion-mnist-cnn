# Fashion-MNIST Classification with a CNN

Build and train a convolutional neural network (CNN) in Keras to classify Fashion-MNIST clothing images.

Part of a bachelor-level machine learning projects collection by **Muhammad Bilal**.

## Dataset

Fashion-MNIST dataset (loaded with `tensorflow.keras.datasets.fashion_mnist`): 60,000 training and 10,000 test images of 28x28 greyscale clothing items in 10 classes (T-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot).

## Models

- CNN (Keras Conv2D + MaxPooling + Dense)

## Approach

- Train/test split (80/20) with a fixed random seed, so results are reproducible.
- Feature scaling (`StandardScaler`) for linear models and neural networks, which need it; tree-based models (Random Forest, XGBoost) use the original features.
- All models are evaluated on the same held-out test set for a fair comparison.

## How to run

```bash
pip install -r requirements.txt
python main.py
```

## Results

Run `python main.py` to generate the results. If a `results.md` file is present in this repository, it contains the real output from an actual run of `main.py`.

## Project structure

```
.
├── main.py            # training and evaluation code
├── requirements.txt   # Python dependencies
├── results.md         # real run output (where included)
└── README.md
```

## Author

Muhammad Bilal ([@muhammadbilal1010](https://github.com/muhammadbilal1010))
