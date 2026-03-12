import numpy as np
import random
import time
import psutil
import pandas as pd
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
import os


# Load the dataset
file_path = 'ckd_dataset.csv'
data = pd.read_csv(file_path)

# Separate columns by type
numeric_cols = data.select_dtypes(include=[np.number]).columns
categorical_cols = data.select_dtypes(exclude=[np.number]).columns

# Fill missing values
data[numeric_cols] = data[numeric_cols].fillna(data[numeric_cols].median())  # Fill numeric columns with median
data[categorical_cols] = data[categorical_cols].fillna(data[categorical_cols].mode().iloc[0])  # Fill categorical columns with mode

# Encode categorical variables (e.g., 'class ', 'dm', 'cad', etc.)
label_encoder = LabelEncoder()
data['class'] = label_encoder.fit_transform(data['class'])

# Encode other categorical columns
categorical_cols = ['pc', 'htn', 'dm', 'cad', 'pe', 'ane']
for col in categorical_cols:
    data[col] = label_encoder.fit_transform(data[col])

# Separate features (X) and target (y)
X = data.drop('class', axis=1)
y = data['class']

# Display first few rows to verify changes
print(data.head())

# --- Cuckoo Search Algorithm for Hyperparameter Optimization and Feature Selection ---
def cuckoo_search_dynamic(num_nests, num_iterations, alpha=0.01, lambda_=0.1, feedback_factor=0.5):
    best_solution = None
    best_cost = float('inf')
    best_accuracy = 0
    optimal_nest = None
    optimal_cost = float('inf')

    # Store all nests and their metrics for final selection
    all_nests = []
    
    # Initialize nests (models) with random hyperparameters and features
    nests = []
    for _ in range(num_nests):
        nest = {
            'num_layers': random.randint(1, 5),  # Number of layers (search space)
            'neurons': random.choice([32, 64, 128, 256]),  # Neurons per layer (search space)
            'learning_rate': random.uniform(0.0001, 0.01),  # Learning rate (search space)
            'batch_size': random.choice([16, 32, 64]),  # Batch size (search space)
            'activation': random.choice(['relu', 'tanh', 'sigmoid']),  # Activation function
            'features': random.sample(range(X.shape[1]), 8)  # Feature selection based on importances
        }
        nests.append(nest)
    
    # Track best solution (fitness)
    best_solution = nests[0]
    best_cost = float('inf')
    
    for iteration in range(num_iterations):
        for nest in nests:
            # Build and evaluate the model for this nest
            model, latency, memory, energy, accuracy = build_and_evaluate_model(nest, X, y)
            # Fitness function that combines accuracy and hardware cost
            cost = accuracy - (lambda_ * latency + 0.5 * memory + 0.1 * energy)
            # Adapt the penalty based on feedback (how the model is performing)
            if latency > 0.2:
                lambda_ *= 1.1
            if memory > 300:
                lambda_ *= 1.1
            if accuracy < 0.8:
                feedback_factor = 0.8
            # Store nest and its metrics
            all_nests.append({'nest': nest, 'accuracy': accuracy, 'cost': cost})
            # Update the best cost solution
            if cost < best_cost:
                best_cost = cost
                best_solution = nest
            # Track optimal nest with accuracy above 80%
            if accuracy >= 0.8 and (optimal_nest is None or cost < optimal_cost):
                optimal_nest = nest
                optimal_cost = cost
        # --- Levy Flight for Exploration ---
        for nest in nests:
            new_nest = levy_flight_exploration(nest, best_solution, alpha)
            new_model, new_latency, new_memory, new_energy, new_accuracy = build_and_evaluate_model(new_nest, X, y)
            new_cost = new_accuracy - (lambda_ * new_latency + 0.5 * new_memory + 0.1 * new_energy)
            all_nests.append({'nest': new_nest, 'accuracy': new_accuracy, 'cost': new_cost})
            if new_cost < best_cost:
                best_cost = new_cost
                best_solution = new_nest
            if new_accuracy >= 0.8 and (optimal_nest is None or new_cost < optimal_cost):
                optimal_nest = new_nest
                optimal_cost = new_cost
    # Always return the most optimal nest with accuracy >= 80%
    if optimal_nest is not None:
        return optimal_nest
    else:
        return best_solution


# --- Helper functions for Cuckoo Search ---

def build_and_evaluate_model(nest, X, y):
    # Select the features based on the nest configuration
    X_selected = X.iloc[:, nest['features']]

    neurons = int(nest['neurons'])  # Ensure number of neurons is int
    
    # Build a neural network model based on hyperparameters from the nest
    model = Sequential()
    model.add(Dense(neurons, input_dim=X_selected.shape[1], activation=nest['activation']))  # Example with selected features
    for _ in range(int(nest['num_layers']) - 1):
        model.add(Dense(neurons, activation=nest['activation']))
    model.add(Dense(1, activation='sigmoid'))  # For binary classification (modify for other tasks)
    
    model.compile(loss='binary_crossentropy', optimizer=keras.optimizers.Adam(learning_rate=nest['learning_rate']), metrics=['accuracy'])
    
    # Split data into train and test
    X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42)
    
    # Train the model
    model.fit(X_train, y_train, batch_size=int(nest['batch_size']), epochs=5, verbose=0)
    
    # Evaluate the model (this is where latency, memory, and energy consumption are measured)
    latency, memory, energy = evaluate_hardware_metrics(model, X_selected)
    
    # Evaluate accuracy (on a test set)
    predictions = (model.predict(X_test) > 0.5).astype(int)
    accuracy = accuracy_score(y_test, predictions)
    
    return model, latency, memory, energy, accuracy


def evaluate_hardware_metrics(model, X_selected):
    # Detect if we are on a CPU or GPU
    device = "GPU" if tf.config.list_physical_devices('GPU') else "CPU"
    print(f"Running on {device}")

    # Measure latency (inference time)
    start_time = time.time()
    model.predict(np.random.rand(1, X_selected.shape[1]))  # dummy to test the model for latency with random input
    latency = time.time() - start_time

    # Measure memory usage (for CPU and GPU)
    if device == "GPU":
        memory_bytes = psutil.virtual_memory().used  
    else:
        before_memory = psutil.virtual_memory().available
        model.predict(np.random.rand(1, X_selected.shape[1]))
        after_memory = psutil.virtual_memory().available
        memory_bytes = abs(before_memory - after_memory) 
    memory_mb = memory_bytes / (1024 * 1024)  # bytes to megabytes
    memory = memory_mb  

    # Estimate energy consumption (CPU usage as a proxy)
    cpu_usage_before = psutil.cpu_percent(interval=1)
    model.predict(np.random.rand(1, X_selected.shape[1]))
    cpu_usage_after = psutil.cpu_percent(interval=1)
    energy = abs(cpu_usage_after - cpu_usage_before)  # Simplified energy proxy
    
    return latency, memory, energy


def levy_flight_exploration(current_nest, best_solution, alpha):
    # Perform Levy Flight for hyperparameter optimization
    new_nest = current_nest.copy()
    
    for key in current_nest:
        if key == 'features':
            continue 
        
        if isinstance(current_nest[key], (int, float)) and isinstance(best_solution[key], (int, float)):
            step_size = alpha * (best_solution[key] - current_nest[key])
            new_nest[key] += np.random.randn() * step_size
    
    return new_nest


# --- Running the Cuckoo Search Algorithm ---
best_model = cuckoo_search_dynamic(num_nests=5, num_iterations=3, alpha=0.01, lambda_=0.1, feedback_factor=0.5)

print("Best Model Hyperparameters:")
print(best_model)

# Train and evaluate the final optimal model
final_model, latency, memory, energy, final_accuracy = build_and_evaluate_model(best_model, X, y)

print("\nFinal Model Performance:")
print(f"Accuracy: {final_accuracy:.4f}")
print(f"Latency: {latency:.6f} seconds")
print(f"Memory Usage: {memory}")
print(f"Energy Proxy: {energy}")


selected_features = X.iloc[:, best_model['features']]
print("Selected Features:", selected_features.columns.tolist())
