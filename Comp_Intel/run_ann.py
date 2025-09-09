import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import urllib.request
from ann_scratch.neural_network import NeuralNetwork, load_and_preprocess_data, split_data
from ann_scratch.config import *

def download_dataset():
    dataset_file = os.path.join(DATASET_DIR, DATASET_FILENAME)
    
    if not os.path.exists(DATASET_DIR):
        os.makedirs(DATASET_DIR)
    
    if not os.path.exists(dataset_file):
        url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/voting-records/house-votes-84.data'
        urllib.request.urlretrieve(url, dataset_file)
    
    return dataset_file

def main():
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
    
    if not os.path.exists(ANN_RESULTS_DIR):
        os.makedirs(ANN_RESULTS_DIR)
    
    dataset_file = download_dataset()
    
    X, y = load_and_preprocess_data(dataset_file)
    
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Testing set: {X_test.shape[0]} samples")
    
    results = {}
    
    for hidden_size in HIDDEN_SIZES:
        print(f"\nTraining neural network with {hidden_size} hidden neurons...")
        
        nn = NeuralNetwork(hidden_size=hidden_size)
        nn.train(X_train, y_train, verbose=True)
        
        loss_plot_path = os.path.join(ANN_RESULTS_DIR, f'loss_history_{hidden_size}.png')
        nn.plot_loss_history(save_path=loss_plot_path)
        print(f"Loss history plot saved to {loss_plot_path}")
        
        metrics = nn.evaluate(X_test, y_test)
        results[hidden_size] = metrics
        
        print(f"\nEvaluation Metrics for {hidden_size} hidden neurons:")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1 Score: {metrics['f1_score']:.4f}")
        print("\nConfusion Matrix:")
        print(metrics['confusion_matrix'])
    
    print("\nComparison of Different Hidden Layer Sizes:")
    print("=" * 60)
    print(f"{'Hidden Neurons':<15} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1 Score':<10}")
    print("-" * 60)
    
    for hidden_size, metrics in results.items():
        print(f"{hidden_size:<15} {metrics['accuracy']:<10.4f} {metrics['precision']:<10.4f} "
              f"{metrics['recall']:<10.4f} {metrics['f1_score']:<10.4f}")

if __name__ == "__main__":
    main()
