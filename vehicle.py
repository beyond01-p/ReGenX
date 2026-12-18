

import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# 1. VEHICLE SIMULATION FUNCTION
# ==========================================

def simulate_vehicle(
    initial_speed_kmh=60,
    deceleration=3,
    duration=6,
    num_points=100
):

    # Validate input parameters
    if initial_speed_kmh < 0:
        raise ValueError("Initial speed cannot be negative.")

    if deceleration < 0:
        raise ValueError("Deceleration cannot be negative.")

    if duration <= 0:
        raise ValueError("Duration must be greater than zero.")

    if num_points < 2:
        raise ValueError("At least 2 time points are required.")

    # Convert speed from km/h to m/s
    initial_speed_mps = initial_speed_kmh / 3.6

    # Generate simulation time
    time = np.linspace(0, duration, num_points)

    # Calculate vehicle velocity
    velocity = initial_speed_mps - deceleration * time

    # Vehicle cannot have negative velocity
    velocity = np.maximum(velocity, 0)

    # Convert velocity back to km/h
    velocity_kmh = velocity * 3.6

    # Return simulation results
    return time, velocity, velocity_kmh


# ==========================================
# 2. VEHICLE SPEED PLOTTING FUNCTION
# ==========================================

def plot_vehicle_speed(time, velocity_kmh):

    plt.figure(figsize=(9, 5))

    plt.plot(time, velocity_kmh, label="Vehicle Speed")

    plt.xlabel("Time (seconds)")
    plt.ylabel("Vehicle Speed (km/h)")
    plt.title("EV Braking Simulation")

    plt.legend()
    plt.grid()

    plt.show()


# ==========================================
# 3. TEST THE MODULE
# ==========================================

if __name__ == "__main__":

    time, velocity, velocity_kmh = simulate_vehicle(
        initial_speed_kmh=60,
        deceleration=3,
        duration=6
    )

    plot_vehicle_speed(time, velocity_kmh)

    print("VEHICLE SIMULATION RESULTS")
    print("--------------------------")

    print(f"Initial speed: {velocity_kmh[0]:.2f} km/h")
    print(f"Final speed: {velocity_kmh[-1]:.2f} km/h")
