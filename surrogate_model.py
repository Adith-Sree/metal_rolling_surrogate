import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os

# -----------------------------------------------------------------------------
# Deep Feedforward Neural Network Architecture
# -----------------------------------------------------------------------------
class PhysicsSurrogateModel(nn.Module):
    """
    Multi-Layer Perceptron acting as a Surrogate Model for the FEM software.
    Maps 5 IoT sensor inputs to 3 stress/damage tensor outputs.
    """
    def __init__(self):
        super(PhysicsSurrogateModel, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(5, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3)
        )
        
    def forward(self, x):
        return self.network(x)

# -----------------------------------------------------------------------------
# Global State for Model and Scalers (used for inference)
# -----------------------------------------------------------------------------
model = PhysicsSurrogateModel()
scaler_X = StandardScaler()
scaler_Y = StandardScaler()
is_trained = False

def train_model(data_path="rolling_data.csv", epochs=200, batch_size=128, lr=0.001):
    """
    Train the PyTorch Surrogate Model on the generated synthetic dataset.
    Outputs a graph showing the training loss decreasing over epochs.
    """
    global scaler_X, scaler_Y, model, is_trained
    
    if not os.path.exists(data_path):
        print(f"Dataset '{data_path}' not found. Please run data_gen.py first.")
        return
        
    print(f"Loading dataset from '{data_path}'...")
    df = pd.read_csv(data_path)
    
    # Extract Inputs (X) and Outputs (Y)
    X = df[['Edge_Temp_C', 'Back_Tension_MPa', 'Roll_Force_kN', 'Active_Bending_Pct', 'Friction_Coeff']].values
    Y = df[['Max_Principal_Stress_MPa', 'Von_Mises_Stress_MPa', 'Damage_Integral']].values
    
    # Standardize the data to help gradient descent convergence
    X_scaled = scaler_X.fit_transform(X)
    Y_scaled = scaler_Y.fit_transform(Y)
    
    # Train-test split
    X_train, X_val, Y_train, Y_val = train_test_split(X_scaled, Y_scaled, test_size=0.2, random_state=42)
    
    # Convert numpy arrays to PyTorch tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    Y_train_t = torch.tensor(Y_train, dtype=torch.float32)
    
    # Define Loss (MSE) and Optimizer (Adam)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    train_losses = []
    
    print("Training PyTorch Surrogate Model...")
    for epoch in range(epochs):
        model.train()
        
        # Zero the parameter gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(X_train_t)
        loss = criterion(outputs, Y_train_t)
        
        # Backward pass and optimize
        loss.backward()
        optimizer.step()
        
        train_losses.append(loss.item())
        
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss (MSE): {loss.item():.4f}")
            
    # Save the trained model weights
    torch.save(model.state_dict(), "surrogate_model.pth")
    is_trained = True
    print("Model training complete. Weights saved to 'surrogate_model.pth'.")
    
    # Plot and save the training loss graph
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label='Training Loss (MSE)', color='blue', linewidth=2)
    plt.title('Surrogate Model Training Loss Over Epochs', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Mean Squared Error Loss', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig('training_loss.png')
    print("Training loss graph saved to 'training_loss.png'.")

def predict_tensor(sensor_inputs):
    """
    Fast inference function predicting real-time stress tensors.
    
    Args:
        sensor_inputs (numpy.array): 1D array of length 5 containing:
            [Edge_Temp_C, Back_Tension_MPa, Roll_Force_kN, Active_Bending_Pct, Friction_Coeff]
            
    Returns:
        tuple: (Max_Principal_Stress, Von_Mises_Stress, Damage_Integral)
    """
    if not is_trained:
        # For seamless integration, if the model isn't in memory, attempt to train it
        print("Model not trained in memory. Initiating training cycle...")
        train_model()

    model.eval()
    with torch.no_grad():
        # Scale inputs using the fitted standard scaler
        x_scaled = scaler_X.transform(sensor_inputs.reshape(1, -1))
        x_t = torch.tensor(x_scaled, dtype=torch.float32)
        
        # Forward pass prediction (in milliseconds)
        y_pred_scaled = model(x_t).numpy()
        
        # Inverse transform to get true physical units
        y_pred = scaler_Y.inverse_transform(y_pred_scaled)
        
    return y_pred[0][0], y_pred[0][1], y_pred[0][2]

if __name__ == "__main__":
    # If run standalone, train the model
    train_model()
