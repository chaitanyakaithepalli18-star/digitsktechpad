"""Prepare cleaned MNIST arrays for CNN training."""
from sklearn.model_selection import train_test_split
from data_cleaning import clean_images, clean_labels

def prepare_data(x_train, y_train, x_test, y_test, validation_size=0.1, random_state=42):
    x_train = clean_images(x_train).reshape(-1, 28, 28, 1)
    x_test = clean_images(x_test).reshape(-1, 28, 28, 1)
    y_train = clean_labels(y_train)
    y_test = clean_labels(y_test)

    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, test_size=validation_size,
        random_state=random_state, stratify=y_train
    )
    return x_train, y_train, x_val, y_val, x_test, y_test