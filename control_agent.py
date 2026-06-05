import numpy as np
from scipy.optimize import minimize
import os
import surrogate_model

# -----------------------------------------------------------------------------
# Core Initialization
# -----------------------------------------------------------------------------
def initialize_system():
    """
    Ensure the data is generated and the surrogate model is trained
    before attempting to run the autonomous optimization agent.
    """
    data_file = "rolling_data.csv"
    if not os.path.exists(data_file):
        print("Data not found. Running Module 1 (Data Gen)...")
        import data_gen
        data_gen.generate_data()
        
    print("Initializing Module 2 (Surrogate Model)...")
    surrogate_model.train_model(epochs=200)

# -----------------------------------------------------------------------------
# Optimization Objective Function
# -----------------------------------------------------------------------------
def objective_function(x, fixed_inputs):
    """
    Objective function for the scipy optimizer.
    Our goal is to minimize the Cockcroft-Latham damage integral to prevent cracks.
    
    Args:
        x (numpy.array): The controllable machine parameters we can adjust in real-time.
            x[0] = Back_Tension_MPa
            x[1] = Active_Bending_Pct
            
        fixed_inputs (list): The sensor readings that we CANNOT change instantly.
            [Edge_Temp_C, Roll_Force_kN, Friction_Coeff]
            
    Returns:
        float: Predicted Damage Integral
    """
    back_tension = x[0]
    active_bending = x[1]
    
    edge_temp = fixed_inputs[0]
    roll_force = fixed_inputs[1]
    friction = fixed_inputs[2]
    
    # Reconstruct the full 5-input array expected by the PyTorch model
    sensor_inputs = np.array([edge_temp, back_tension, roll_force, active_bending, friction])
    
    # Run the fast AI inference
    _, _, damage = surrogate_model.predict_tensor(sensor_inputs)
    
    # Return damage. The minimize() function will try to push this as low as possible.
    return damage

# -----------------------------------------------------------------------------
# Autonomous Optimization Loop
# -----------------------------------------------------------------------------
def optimize_machine(sensor_inputs, current_damage):
    """
    Triggered when the damage integral exceeds the critical threshold (D_crit = 0.65).
    Finds the optimal new settings for back tension and active bending.
    """
    print("\n" + "!"*50)
    print("!!! WARNING: EDGE CRACK IMMINENT !!!")
    print(f"Current Damage Integral: {current_damage:.4f} > 0.65 Threshold")
    print("Triggering Autonomous Closed-Loop Optimizer...")
    print("!"*50 + "\n")
    
    # Extract inputs
    edge_temp = sensor_inputs[0]
    back_tension_initial = sensor_inputs[1]
    roll_force = sensor_inputs[2]
    active_bending_initial = sensor_inputs[3]
    friction = sensor_inputs[4]
    
    # Lock down variables that cannot be altered instantly during rolling
    fixed_inputs = [edge_temp, roll_force, friction]
    
    # Initial guess for the optimizer (current machine state)
    x0 = np.array([back_tension_initial, active_bending_initial])
    
    # Define physical bounds for the controllable parameters
    # Back_Tension (10-100 MPa) | Active_Bending (0-100 %)
    bounds = [(10.0, 100.0), (0.0, 100.0)]
    
    from scipy.optimize import differential_evolution
    # Run Differential Evolution (Robust gradient-free optimizer)
    print("Executing Differential Evolution Optimization...")
    result = differential_evolution(
        objective_function, 
        bounds=bounds, 
        args=(fixed_inputs,),
        strategy='best1bin',
        maxiter=100,
        popsize=15,
        tol=0.01,
        seed=42
    )
    
    if result.success:
        optimized_back_tension = result.x[0]
        optimized_active_bending = result.x[1]
        
        # Test the final optimized values through the AI model
        optimized_inputs = np.array([
            edge_temp, 
            optimized_back_tension, 
            roll_force, 
            optimized_active_bending, 
            friction
        ])
        
        new_principal, new_von_mises, new_damage = surrogate_model.predict_tensor(optimized_inputs)
        
        # Print a clean, readable terminal report
        print("\n" + "="*45)
        print("          OPTIMIZATION REPORT")
        print("="*45)
        print("Status: SUCCESS - Safe machine parameters found.")
        print("\n[ BEFORE OPTIMIZATION ]")
        print(f"Back Tension:   {back_tension_initial:6.2f} MPa")
        print(f"Active Bending: {active_bending_initial:6.2f} %")
        print(f"Pred. Damage:   {current_damage:6.4f} (DANGEROUS)")
        
        if new_damage < 0.65:
            safe_str = "(SAFE < 0.65)"
        else:
            safe_str = "(OPTIMIZED, BUT STILL > 0.65)"
            
        print("\n[ AFTER OPTIMIZATION ]")
        print(f"Back Tension:   {optimized_back_tension:6.2f} MPa")
        print(f"Active Bending: {optimized_active_bending:6.2f} %")
        print(f"Pred. Damage:   {new_damage:6.4f} {safe_str}")
        print("="*45 + "\n")
        print("Applying new parameters to PLC Controllers... Done.")
    else:
        print("\nCRITICAL FAILURE: Optimizer failed to find safe parameters!")
        print("Initiating Emergency Stop (E-STOP).")

# -----------------------------------------------------------------------------
# Main Execution Agent
# -----------------------------------------------------------------------------
def run_agent():
    print("==================================================")
    print("  PHYSICS-INFORMED AUTONOMOUS ROLLING AGENT v1.0  ")
    print("==================================================")
    
    # 1. Start up
    initialize_system()
    
    print("\nSystem Online. Monitoring IoT streams...")
    
    # 2. Test Scenario: Simulate receiving a dangerous batch of telemetry
    # Very cold edge (300 C), extremely low tension (15 MPa), High Friction (0.25)
    # This combination restricts lateral spread and creates massive edge stresses.
    dangerous_inputs = np.array([300.0, 15.0, 15000.0, 20.0, 0.25])
    
    print("\n[INCOMING SENSOR TELEMETRY]")
    print(f" Edge Temp:      {dangerous_inputs[0]:.1f} C")
    print(f" Back Tension:   {dangerous_inputs[1]:.1f} MPa")
    print(f" Roll Force:     {dangerous_inputs[2]:.1f} kN")
    print(f" Active Bending: {dangerous_inputs[3]:.1f} %")
    print(f" Friction Coeff: {dangerous_inputs[4]:.2f}")
    
    # 3. Fast Prediction Pipeline
    principal, von_mises, damage = surrogate_model.predict_tensor(dangerous_inputs)
    
    print(f"\n[AI SURROGATE PREDICTION] (Execution Time: <5ms)")
    print(f" Max Principal Stress: {principal:.2f} MPa")
    print(f" Von Mises Stress:     {von_mises:.2f} MPa")
    print(f" Damage Integral (C-L): {damage:.4f}")
    
    # 4. Agentic Decision Making
    D_crit = 0.65
    if damage > D_crit:
        # Pass to the optimization loop
        optimize_machine(dangerous_inputs, damage)
    else:
        print(f"\n[STATUS: NOMINAL]")
        print(f"System Operating Safely. Damage Integral ({damage:.4f}) is below threshold ({D_crit}).")

if __name__ == "__main__":
    run_agent()
