# Physics-Informed Autonomous Metal Rolling Agent

This project implements an autonomous control agent and a PyTorch-based surrogate model for a metal rolling process. The system is designed to replace slow Finite Element Method (FEM) software with a fast AI inference engine, allowing for real-time monitoring and control to prevent manufacturing defects such as edge cracks.

## Overview

The system consists of two primary components:
1. **Surrogate Model (`surrogate_model.py`)**: A deep Feedforward Neural Network (Multi-Layer Perceptron) that maps 5 IoT sensor inputs (Edge Temperature, Back Tension, Roll Force, Active Bending, Friction Coefficient) to 3 stress/damage tensor outputs (Max Principal Stress, Von Mises Stress, Cockcroft-Latham Damage Integral).
2. **Control Agent (`control_agent.py`)**: A closed-loop optimizer that monitors the damage integral in real-time. If the predicted damage exceeds a critical threshold, it triggers an autonomous optimization loop (using Scipy's Differential Evolution) to find safe machine parameters for Back Tension and Active Bending.

## Features

- **Fast Inference**: Neural network predictions take <5ms compared to slow FEM simulations, enabling real-time control.
- **Autonomous Optimization**: Automatically adjusts controllable machine parameters (back tension and active bending) to stay within safe operating limits.
- **Physics-Informed**: Built to predict physical stress and damage metrics directly from operational telemetry.

## File Structure

- `control_agent.py`: Main execution script that initializes the system, simulates incoming telemetry, and runs the optimization loop when danger is detected.
- `surrogate_model.py`: Defines the PyTorch model architecture, the training loop, and the fast inference pipeline.
- `rolling_data.csv`: The dataset used for training the surrogate model.
- `surrogate_model.pth`: Saved weights of the trained PyTorch model.
- `training_loss.png`: Graph visualizing the Mean Squared Error (MSE) loss during model training.

## Requirements

- Python 3.x
- PyTorch
- NumPy
- SciPy
- Pandas
- Scikit-learn
- Matplotlib

## Usage

To run the autonomous control agent and simulate a rolling scenario:
```bash
python control_agent.py
```

To retrain the surrogate model independently on the dataset:
```bash
python surrogate_model.py
```
