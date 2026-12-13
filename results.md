# Results

Real run on 2026-12-13 of the exact model architecture and training settings in `main.py` (Conv2D 32 → MaxPooling → Conv2D 64 → MaxPooling → Dense 128 → Dropout 0.3 → Dense 10, Adam, 10 epochs, batch size 128, validation split 0.1), executed with Keras 3 on the JAX backend with random seed 42 because TensorFlow could not be downloaded in the run environment. Running `python main.py` with TensorFlow will give slightly different numbers.

```text
Train: (60000, 28, 28, 1), Test: (10000, 28, 28, 1)
Epoch 10/10 - accuracy: 0.9382 - loss: 0.1685 - val_accuracy: 0.9227 - val_loss: 0.2123
Test accuracy: 0.9182 (loss 0.2283)

              precision    recall  f1-score   support

 T-shirt/top       0.85      0.89      0.87      1000
     Trouser       0.99      0.99      0.99      1000
    Pullover       0.86      0.88      0.87      1000
       Dress       0.92      0.92      0.92      1000
        Coat       0.87      0.88      0.87      1000
      Sandal       0.99      0.99      0.99      1000
       Shirt       0.79      0.72      0.75      1000
     Sneaker       0.96      0.96      0.96      1000
         Bag       0.99      0.98      0.99      1000
  Ankle boot       0.97      0.97      0.97      1000

    accuracy                           0.92     10000
   macro avg       0.92      0.92      0.92     10000
weighted avg       0.92      0.92      0.92     10000

Confusion matrix:
[[887   0  18  12   4   1  74   0   4   0]
 [  1 988   0   7   1   0   2   0   1   0]
 [ 19   1 881   7  47   0  45   0   0   0]
 [ 16   7  14 922   15   0  26   0   0   0]
 [  1   1  44  26 878   0  49   0   1   0]
 [  0   0   0   0   0 987   0   9   0   4]
 [120   1  64  21  66   0 724   0   4   0]
 [  0   0   0   0   0   8   0 964   0  28]
 [  4   0   1   6   2   1   0   4 982   0]
 [  0   0   0   0   0   5   1  25   0 969]]
```
