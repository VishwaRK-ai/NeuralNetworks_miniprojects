#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jun 18 21:02:46 2025

@author: vishwesh
"""

#Load Fashion MNIST dataset
from tensorflow.keras.datasets import fashion_mnist

# Load the data
# x- images
# y- labels
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()


print("Training dataset:",x_train.shape)
print("Test dataset:", x_test.shape,"\n")


# Normalize pixel values to the range [0, 1]
x_train = x_train/255.0
x_test = x_test/ 255.0



# Reshape 28x28 images into rank-1 tensors
x_train = x_train.reshape((x_train.shape[0], 784))
x_test = x_test.reshape((x_test.shape[0], 784))


#Build aNeural Network using Keras Sequential function
from tensorflow import keras
from tensorflow.keras import layers

# Create a neural network
model = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(784,)),  # hidden layer (128 neurons)
    layers.Dense(10, activation='softmax')                     # output layer (10 classes)
])

#Optimiser and Loss function
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


#Train the model
model.fit(
    x_train, y_train,   #Training data
    epochs=5,            
    batch_size=32,        
    validation_split=0.1  # Reservee 10% of training data for validation
)


#Calculate Accuracy (on Test data)
test_loss, test_accuracy = model.evaluate(x_test, y_test)
print(f"\nTest Accuracy: {test_accuracy * 100:.2f}%")
