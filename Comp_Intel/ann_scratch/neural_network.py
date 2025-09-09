import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import random

from ann_scratch.config import *

class NeuralNetwork:
    
    def __init__(self, input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZES[0], 
                 output_size=OUTPUT_SIZE, learning_rate=LEARNING_RATE):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        
        self.W1 = np.random.randn(self.input_size, self.hidden_size) * np.sqrt(2 / self.input_size)
        self.b1 = np.zeros((1, self.hidden_size))
        self.W2 = np.random.randn(self.hidden_size, self.output_size) * np.sqrt(2 / self.hidden_size)
        self.b2 = np.zeros((1, self.output_size))
        
        self.z1 = None
        self.a1 = None
        self.z2 = None
        self.a2 = None
        
        self.loss_history = []
    
    def sigmoid(self, x):
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x))
    
    def sigmoid_derivative(self, x):
        return x * (1 - x)
    
    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)
        
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.sigmoid(self.z2)
        
        return self.a2
    
    def backward(self, X, y, output):
        m = X.shape[0]
        
        delta2 = (output - y) * self.sigmoid_derivative(output)
        
        delta1 = np.dot(delta2, self.W2.T) * self.sigmoid_derivative(self.a1)
        
        dW2 = np.dot(self.a1.T, delta2) / m
        db2 = np.sum(delta2, axis=0, keepdims=True) / m
        dW1 = np.dot(X.T, delta1) / m
        db1 = np.sum(delta1, axis=0, keepdims=True) / m
        
        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2
        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1
    
    def compute_loss(self, y_true, y_pred):
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        
        return loss
    
    def train(self, X, y, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=True):
        if len(y.shape) == 1:
            y = y.reshape(-1, 1)
        
        n_samples = X.shape[0]
        self.loss_history = []
        
        for epoch in range(epochs):
            if batch_size is not None:
                indices = np.random.permutation(n_samples)
                X_shuffled = X[indices]
                y_shuffled = y[indices]
                
                for i in range(0, n_samples, batch_size):
                    X_batch = X_shuffled[i:i+batch_size]
                    y_batch = y_shuffled[i:i+batch_size]
                    
                    output = self.forward(X_batch)
                    
                    self.backward(X_batch, y_batch, output)
            else:
                output = self.forward(X)
                self.backward(X, y, output)
            
            output_full = self.forward(X)
            loss = self.compute_loss(y, output_full)
            self.loss_history.append(loss)
            
            if verbose and (epoch % 100 == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch}/{epochs}, Loss: {loss:.6f}")
    
    def predict(self, X, threshold=0.5):
        output = self.forward(X)
        
        predictions = (output >= threshold).astype(int)
        
        return predictions
    
    def evaluate(self, X, y):
        if len(y.shape) == 1:
            y = y.reshape(-1, 1)
        
        y_pred = self.predict(X)
        
        y_true_flat = y.flatten()
        y_pred_flat = y_pred.flatten()
        
        tp = np.sum((y_true_flat == 1) & (y_pred_flat == 1))
        fp = np.sum((y_true_flat == 0) & (y_pred_flat == 1))
        tn = np.sum((y_true_flat == 0) & (y_pred_flat == 0))
        fn = np.sum((y_true_flat == 1) & (y_pred_flat == 0))
        
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        cm = np.array([[tn, fp], [fn, tp]])
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm
        }
        
        return metrics
    
    def plot_loss_history(self, save_path=None):
        plt.figure(figsize=FIGURE_SIZE)
        plt.plot(self.loss_history)
        plt.title(f'Training Loss History ({self.hidden_size} hidden neurons)')
        plt.xlabel('Epoch')
        plt.ylabel('Binary Cross-Entropy Loss')
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()


def load_and_preprocess_data(filepath):
    columns = [
        'party',
        'handicapped-infants', 'water-project-cost-sharing', 'adoption-of-the-budget-resolution',
        'physician-fee-freeze', 'el-salvador-aid', 'religious-groups-in-schools',
        'anti-satellite-test-ban', 'aid-to-nicaraguan-contras', 'mx-missile',
        'immigration', 'synfuels-corporation-cutback', 'education-spending',
        'superfund-right-to-sue', 'crime', 'duty-free-exports', 'export-administration-act-south-africa'
    ]
    
    data = pd.read_csv(filepath, names=columns)
    
    data['party'] = data['party'].map({'democrat': 0, 'republican': 1})
    
    for col in columns[1:]:
        data[col] = data[col].map({'y': 1, 'n': 0, '?': 0.5})
    
    X = data.iloc[:, 1:].values
    y = data.iloc[:, 0].values
    
    return X, y


def split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    random.seed(random_state)
    np.random.seed(random_state)
    
    n_samples = X.shape[0]
    
    n_test = int(n_samples * test_size)
    
    indices = list(range(n_samples))
    random.shuffle(indices)
    
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    
    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]
    
    return X_train, X_test, y_train, y_test
