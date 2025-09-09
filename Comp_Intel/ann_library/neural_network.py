import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import time
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
import seaborn as sns

from ann_library.config import *

def load_and_preprocess_data(dataset_file):
    column_names = ['party', 'handicapped-infants', 'water-project-cost-sharing',
                    'adoption-of-the-budget-resolution', 'physician-fee-freeze',
                    'el-salvador-aid', 'religious-groups-in-schools',
                    'anti-satellite-test-ban', 'aid-to-nicaraguan-contras',
                    'mx-missile', 'immigration', 'synfuels-corporation-cutback',
                    'education-spending', 'superfund-right-to-sue', 'crime',
                    'duty-free-exports', 'export-administration-act-south-africa']
    
    df = pd.read_csv(dataset_file, names=column_names, na_values=['?'])
    
    df['party'] = df['party'].map({'democrat': 0, 'republican': 1})
    
    vote_mapping = {'y': 1, 'n': 0, '?': 0.5}
    for col in df.columns[1:]:
        df[col] = df[col].map(vote_mapping)
    
    df = df.fillna(df.mean())
    
    X = df.iloc[:, 1:].values
    y = df['party'].values
    
    return X, y

def train_and_evaluate_model(X_train, X_test, y_train, y_test, hidden_size):
    model = MLPClassifier(
        hidden_layer_sizes=(hidden_size,),
        activation=ACTIVATION,
        solver=SOLVER,
        alpha=0.0001,
        batch_size=BATCH_SIZE,
        learning_rate_init=LEARNING_RATE_INIT,
        max_iter=MAX_ITER,
        random_state=RANDOM_STATE,
        verbose=False
    )
    
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    return {
        'model': model,
        'training_time': training_time,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm,
        'loss_curve': model.loss_curve_
    }

def plot_loss_history(loss_history, hidden_size, save_path=None):
    plt.figure(figsize=FIGURE_SIZE)
    plt.plot(loss_history)
    plt.title(f'Training Loss History ({hidden_size} hidden neurons)')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def plot_confusion_matrix(cm, hidden_size, save_path=None):
    plt.figure(figsize=FIGURE_SIZE)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Predicted Democrat', 'Predicted Republican'],
                yticklabels=['Actual Democrat', 'Actual Republican'])
    plt.title(f'Confusion Matrix ({hidden_size} Hidden Neurons)')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()






