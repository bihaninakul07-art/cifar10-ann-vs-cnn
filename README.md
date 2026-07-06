# CIFAR-10: ANN vs CNN

Comparing a fully connected neural network (ANN) against a convolutional neural network (CNN) on the CIFAR-10 dataset, built with TensorFlow and Keras.

## What's in here

CIFAR-10 is loaded straight from the pickled batch files (five training batches plus one test batch), reshaped into proper image tensors, and split into 50,000 training images and 10,000 test images across 10 classes.

Before building anything, I looked at the class distribution and pulled sample images from each class to get a feel for how hard this dataset actually is at 32x32 resolution. I also checked the RGB channel statistics to confirm normalization was needed before training.

Two models were built on identical preprocessed data:

**ANN** - a fully connected network with two hidden layers (1024 and 512 neurons), Dropout after each, trained on flattened 3072-length vectors.

**CNN** - two convolutional blocks, each with two Conv2D layers, BatchNormalization, MaxPooling, and Dropout, followed by a dense layer before the output. Trained on the original 32x32x3 image shape.

Both models were trained for 30 epochs, same batch size, same optimizer, same validation split. Nothing about the training setup was tuned differently between the two, the only thing that changes is the architecture itself.

## Evaluation

After training, both models were evaluated on the test set and compared across several angles, not just final accuracy:

- Training and validation curves for both models
- Overfitting gap (train accuracy minus validation accuracy) across epochs
- Confusion matrices for both models
- Full classification reports (precision, recall, F1 per class)
- Per-class accuracy and F1 comparison
- Prediction confidence analysis, checking if each model is less confident on wrong predictions
- The most confidently wrong predictions for each model, to see what kind of mistakes each one makes
- A side-by-side prediction grid on the same set of test images
- A final table pulling every metric together

## Files

- `ml_final.ipynb` - the full notebook, code, outputs, and write-up all included

## Running it

Needs TensorFlow, NumPy, Matplotlib, Seaborn, and scikit-learn. Open the notebook and run all cells top to bottom, training both models takes a while depending on your machine.
