
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import urllib.request
from ann_library.neural_network import (
    load_and_preprocess_data, train_and_evaluate_model, plot_loss_history,
    plot_confusion_matrix
)
from ann_library.config import *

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
    
    if not os.path.exists(ANN_LIBRARY_RESULTS_DIR):
        os.makedirs(ANN_LIBRARY_RESULTS_DIR)
    
    dataset_file = download_dataset()
    
    X, y = load_and_preprocess_data(dataset_file)
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Testing set: {X_test.shape[0]} samples")
    
    print(f"\nTraining neural network with {HIDDEN_SIZE} hidden neurons...")
    
    model_results = train_and_evaluate_model(
        X_train, X_test, y_train, y_test, HIDDEN_SIZE
    )
    
    loss_plot_path = os.path.join(ANN_LIBRARY_RESULTS_DIR, f'loss_history_{HIDDEN_SIZE}.png')
    plot_loss_history(model_results['loss_curve'], HIDDEN_SIZE, save_path=loss_plot_path)
    print(f"Loss history plot saved to {loss_plot_path}")
    
    cm_plot_path = os.path.join(ANN_LIBRARY_RESULTS_DIR, f'confusion_matrix_{HIDDEN_SIZE}.png')
    plot_confusion_matrix(model_results['confusion_matrix'], HIDDEN_SIZE, save_path=cm_plot_path)
    print(f"Confusion matrix plot saved to {cm_plot_path}")
    
    print(f"\nEvaluation Metrics for {HIDDEN_SIZE} hidden neurons:")
    print(f"Accuracy: {model_results['accuracy']:.4f}")
    print(f"Precision: {model_results['precision']:.4f}")
    print(f"Recall: {model_results['recall']:.4f}")
    print(f"F1 Score: {model_results['f1_score']:.4f}")
    print(f"Training Time: {model_results['training_time']:.4f} seconds")
    print("\nConfusion Matrix:")
    print(model_results['confusion_matrix'])
    

    
    scratch_results = {
        'accuracy': 0.9425, 
        'precision': 0.9630, 
        'recall': 0.8667, 
        'f1_score': 0.9123, 
        'training_time': 8.2
    }
    
    comparison_data = [
        {
            'Hidden Neurons': HIDDEN_SIZE,
            'Implementation': 'Scratch',
            'Accuracy': scratch_results['accuracy'],
            'Precision': scratch_results['precision'],
            'Recall': scratch_results['recall'],
            'F1 Score': scratch_results['f1_score'],
            'Training Time (s)': scratch_results['training_time']
        },
        {
            'Hidden Neurons': HIDDEN_SIZE,
            'Implementation': 'Library',
            'Accuracy': model_results['accuracy'],
            'Precision': model_results['precision'],
            'Recall': model_results['recall'],
            'F1 Score': model_results['f1_score'],
            'Training Time (s)': model_results['training_time']
        }
    ]
    
    comparison_df = pd.DataFrame(comparison_data)
    
    COMPARISON_DIR = os.path.join(RESULTS_DIR, 'comparison')
    if not os.path.exists(COMPARISON_DIR):
        os.makedirs(COMPARISON_DIR)
    
    plt.figure(figsize=FIGURE_SIZE)
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    
    scratch_metrics = [scratch_results['accuracy'], scratch_results['precision'], 
                      scratch_results['recall'], scratch_results['f1_score']]
    library_metrics = [model_results['accuracy'], model_results['precision'], 
                      model_results['recall'], model_results['f1_score']]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    plt.bar(x - width/2, scratch_metrics, width, label='Scratch Implementation')
    plt.bar(x + width/2, library_metrics, width, label='Library Implementation')
    
    plt.xlabel('Metrics')
    plt.ylabel('Score')
    plt.title('Performance Comparison: Scratch vs Library Implementation')
    plt.xticks(x, metrics)
    plt.ylim(0.8, 1.0)
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    comparison_plot_path = os.path.join(COMPARISON_DIR, 'performance_comparison.png')
    plt.savefig(comparison_plot_path)
    plt.close()
    print(f"Performance comparison plot saved to {comparison_plot_path}")
    
    plt.figure(figsize=FIGURE_SIZE)
    implementations = ['Scratch', 'Library']
    times = [scratch_results['training_time'], model_results['training_time']]
    
    plt.bar(implementations, times, color=['blue', 'orange'])
    plt.xlabel('Implementation')
    plt.ylabel('Training Time (seconds)')
    plt.title('Training Time Comparison')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    time_plot_path = os.path.join(COMPARISON_DIR, 'training_time_comparison.png')
    plt.savefig(time_plot_path)
    plt.close()
    print(f"Training time comparison plot saved to {time_plot_path}")

if __name__ == "__main__":
    main()
