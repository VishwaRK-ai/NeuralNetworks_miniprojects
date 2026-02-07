#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jun 17 23:02:42 2025

@author: vishwesh
"""

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler





# Load theIris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split into train and test data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Normalize input
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create the  tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)




#Create the neural network
model = nn.Sequential(
    nn.Linear(4, 16),  # Input to Hidden layer
    nn.ReLU(),         # Activation function (relu)
    nn.Linear(16, 3)   # Hidden to Output layer
)


# Loss function
loss_criterion = nn.CrossEntropyLoss()

# Optimizer(Adam's Algorithm)
optimizer = optim.Adam(model.parameters(), lr=0.01)






# Train the model

epochs = 100

for epoch in range(epochs):
    optimizer.zero_grad()                  # Clear previous gradients
    outputs = model(X_train)               # Forward pass
    loss = loss_criterion(outputs, y_train)# Calculate loss
    loss.backward()                        # Backpward pass
    optimizer.step()                       # Update weights

    # Print loss every 5 epochs
    if (epoch + 1) % 5 == 0:
        print(f'Epoch {epoch+1}/{epochs} || Loss: {loss.item():.4f}')







# Calc Accuracy
with torch.no_grad(): 
    outputs = model(X_test)
    predicted = torch.argmax(outputs, dim=1)  
    accuracy = (predicted == y_test).float().mean()  
    print(f"Test Accuracy: {accuracy.item() * 100:.2f}%")
