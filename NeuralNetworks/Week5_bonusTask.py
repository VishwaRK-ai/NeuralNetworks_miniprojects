#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jun 19 21:57:50 2025
@author: vishwesh
"""


import numpy as np
from tensorflow.keras.datasets import fashion_mnist

# Load the dataset
# x- images
# y- labels
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

# Normalize pixel values to range [0, 1]
x_train = x_train / 255.0
x_test = x_test / 255.0

# Reshape 28x28 images into rank-1 tensors
x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

# Encode labels 
y_train_encoded = np.eye(10)[y_train]
y_test_encoded = np.eye(10)[y_test]


print("x_train shape:", x_train.shape)
print("y_train_encoded shape:", y_train_encoded.shape,"\n")



# Network architecture
input_size = 784      # 28x28 input 
hidden_size = 128   # neurons in the hidden layer
output_size = 10      # 10 classes(output)

# Initialize random weights and biases
W1 = np.random.randn(input_size, hidden_size) * 0.01
b1 = np.zeros((1, hidden_size))

W2 = np.random.randn(hidden_size, output_size) * 0.01
b2 = np.zeros((1, output_size))

# Activation functions

# relu function
def relu(x):
    return np.maximum(0, x)

# relu derivative
def relu_derivative(x):
    return np.where(x > 0, 1.0, 0.0)

# softmax function
def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))  
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


# Cross-entropy loss function
def cross_entropy_loss(y_pred, y_true):
    epsilon = 1e-12 # preven error due to log(0) by adding small value,epsilon
    y_pred = np.clip(y_pred, epsilon, 1. - epsilon)
    loss = -np.sum(y_true * np.log(y_pred)) / y_true.shape[0]
    return loss

# forward pass
def forward(X):
    z1 = np.dot(X, W1) + b1        # Input to Hidden
    a1 = relu(z1)
    z2 = np.dot(a1, W2) + b2       # Hiddento Output
    a2 = softmax(z2)
    return z1, a1, z2, a2




# Backward pass 
def backward(X, y_true, z1, a1, z2, a2, learning_rate):
    global W1, b1, W2, b2
    m = X.shape[0]  # number of samples

    # Output layer errors
    dz2 = (a2 - y_true) / m
    dW2 = np.dot(a1.T, dz2)
    db2 = np.sum(dz2, axis=0, keepdims=True)

    # Hidden layer errors
    da1 = np.dot(dz2, W2.T)
    dz1 = da1 * relu_derivative(z1)
    dW1 = np.dot(X.T, dz1)
    db1 = np.sum(dz1, axis=0, keepdims=True)

    # Update weights and biases
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2



# Training
epochs = 10
learning_rate = 0.1
losses=[]

for epoch in range(epochs):
    # Forward pass
    z1, a1, z2, a2 = forward(x_train)

    # Loss calc
    loss = cross_entropy_loss(a2, y_train_encoded)

    # Accuracy calc
    predictions = np.argmax(a2, axis=1)
    labels = np.argmax(y_train_encoded, axis=1)
    accuracy = np.mean(predictions == labels)

    # Backward pass
    backward(x_train, y_train_encoded, z1, a1, z2, a2, learning_rate)
    losses.append(loss)  # Add this line
    print(f"Epoch {epoch+1}/{epochs} - Loss: {loss:.4f} - Accuracy: {accuracy*100:.2f}%")





# Evaluate on test data
_, _, _, a2_test = forward(x_test)
test_predictions = np.argmax(a2_test, axis=1)
test_labels = np.argmax(y_test_encoded, axis=1)
test_accuracy = np.mean(test_predictions == test_labels)
print(f"\nTest Accuracy: {test_accuracy * 100:.2f}%")



import matplotlib.pyplot as plt

plt.plot(losses)
plt.title("Training Losses")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()

