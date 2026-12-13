# Fashion-MNIST Classification with a CNN

Build and train a convolutional neural network (CNN) in Keras to classify Fashion-MNIST clothing images.

Part of a bachelor-level machine learning projects collection by **Muhammad Bilal**.

## Dataset

Fashion-MNIST dataset (loaded with `tensorflow.keras.datasets.fashion_mnist`): 60,000 training and 10,000 test images of 28x28 greyscale clothing items in 10 classes (T-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot).

## Models

- CNN (Keras Conv2D + MaxPooling + Dense)

## Approach

- Official Fashion-MNIST split: 60,000 training and 10,000 test images; 10% of the training set is held out for validation during training.
- Pixel values are scaled to the 0-1 range and reshaped to 28x28x1 for the CNN.
- The model is evaluated once on the held-out test set; see `results.md` for a real run.

## How to run

```bash
pip install -r requirements.txt
python main.py
```

## Results

See [`results.md`](results.md) for the real output from an actual run on 2026-12-13. Run `python main.py` to reproduce it; numbers may vary slightly with library versions.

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
