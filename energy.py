

import numpy as np
import matplotlib.pyplot as plt

from vehicle import simulate_vehicle


# ==========================================
# 1. KINETIC ENERGY CALCULATION
# ==========================================

def calculate_kinetic_energy(mass, velocity):

    # Validate vehicle mass
    if mass <= 0:
        raise ValueError("Vehicle mass must be greater than zero.")

    # Calculate kinetic energy
    kinetic_energy = 0.5 * mass * np.asarray(velocity) ** 2

    return kinetic_energy


# ==========================================
# 2. COMPLETE ENERGY SIMULATION
# ==========================================

def simulate_energy(
    mass=1500,
    initial_speed_kmh=60,
    deceleration=3,
    duration=6,
    num_points=100
):

    # Get vehicle speed data from vehicle.py
    time, velocity, velocity_kmh = simulate_vehicle(
        initial_speed_kmh=initial_speed_kmh,
        deceleration=deceleration,
        duration=duration,
        num_points=num_points
    )

    # Calculate kinetic energy
    kinetic_energy = calculate_kinetic_energy(
        mass,
        velocity
    )

    # Return all simulation results
    return time, velocity, velocity_kmh, kinetic_energy


# ==========================================
# 3. ENERGY PLOTTING FUNCTION
# ==========================================

def plot_kinetic_energy(time, kinetic_energy):

    plt.figure(figsize=(9, 5))

    plt.plot(
        time,
        kinetic_energy / 1000,
        label="Kinetic Energy"
    )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Kinetic Energy (kJ)")
    plt.title("Kinetic Energy During EV Braking")

    plt.legend()
    plt.grid()

    plt.show()


# ==========================================
# 4. TEST THE MODULE
# ==========================================

if __name__ == "__main__":

    time, velocity, velocity_kmh, kinetic_energy = simulate_energy(
        mass=1500,
        initial_speed_kmh=60,
        deceleration=3,
        duration=6
    )

    # Display initial and final energy
    print("\nVEHICLE ENERGY SIMULATION")
    print("-----------------------------")

    print(
        f"Initial kinetic energy: "
        f"{kinetic_energy[0]:.2f} J"
    )

    print(
        f"Final kinetic energy: "
        f"{kinetic_energy[-1]:.2f} J"
    )

    print(
        f"Energy lost during braking: "
        f"{kinetic_energy[0] - kinetic_energy[-1]:.2f} J"
    )

    # Plot energy
    plot_kinetic_energy(time, kinetic_energy)
