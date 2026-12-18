

import numpy as np
import matplotlib.pyplot as plt

from vehicle import simulate_vehicle


# ==========================================
# 1. MOTOR-GENERATOR CALCULATION
# ==========================================

def calculate_motor_generator(
    time,
    velocity,
    wheel_radius=0.3,
    gear_ratio=8,
    motor_torque=80,
    motor_efficiency=0.85,
    drivetrain_efficiency=0.90
):

    # Validate parameters
    if wheel_radius <= 0:
        raise ValueError("Wheel radius must be greater than zero.")

    if gear_ratio <= 0:
        raise ValueError("Gear ratio must be greater than zero.")

    if motor_torque < 0:
        raise ValueError("Motor torque cannot be negative.")

    if not 0 < motor_efficiency <= 1:
        raise ValueError("Motor efficiency must be between 0 and 1.")

    if not 0 < drivetrain_efficiency <= 1:
        raise ValueError("Drivetrain efficiency must be between 0 and 1.")

    time = np.asarray(time)
    velocity = np.asarray(velocity)

    if time.ndim != 1 or velocity.ndim != 1:
        raise ValueError("Time and velocity must be one-dimensional arrays.")

    if len(time) != len(velocity) or len(time) < 2:
        raise ValueError("Time and velocity must have equal lengths of at least 2.")

    if np.any(np.diff(time) <= 0):
        raise ValueError("Time values must be strictly increasing.")

    if np.any(velocity < 0):
        raise ValueError("Velocity cannot be negative.")

    # --------------------------------------
    # A. WHEEL ANGULAR VELOCITY
    # --------------------------------------

    wheel_omega = velocity / wheel_radius

    # --------------------------------------
    # B. MOTOR ANGULAR VELOCITY
    # --------------------------------------

    motor_omega = gear_ratio * wheel_omega

    # --------------------------------------
    # C. MOTOR RPM
    # --------------------------------------

    motor_rpm = motor_omega * 60 / (2 * np.pi)

    # --------------------------------------
    # D. MECHANICAL POWER
    # --------------------------------------

    mechanical_power = motor_torque * motor_omega

    # --------------------------------------
    # E. ELECTRICAL POWER
    # --------------------------------------

    electrical_power = (
        mechanical_power
        * drivetrain_efficiency
        * motor_efficiency
    )

    # --------------------------------------
    # F. TOTAL RECOVERED ENERGY
    # --------------------------------------

    recovered_energy = np.trapezoid(
        electrical_power,
        time
    )

    # Return all calculated results
    return {
        "wheel_omega": wheel_omega,
        "motor_omega": motor_omega,
        "motor_rpm": motor_rpm,
        "mechanical_power": mechanical_power,
        "electrical_power": electrical_power,
        "recovered_energy": recovered_energy
    }


# ==========================================
# 2. COMPLETE MOTOR SIMULATION
# ==========================================

def simulate_motor_generator(
    initial_speed_kmh=60,
    deceleration=3,
    duration=6,
    num_points=100,
    wheel_radius=0.3,
    gear_ratio=8,
    motor_torque=80,
    motor_efficiency=0.85,
    drivetrain_efficiency=0.90
):

    # Get vehicle velocity from vehicle.py
    time, velocity, velocity_kmh = simulate_vehicle(
        initial_speed_kmh=initial_speed_kmh,
        deceleration=deceleration,
        duration=duration,
        num_points=num_points
    )

    # Calculate motor-generator performance
    motor_results = calculate_motor_generator(
        time=time,
        velocity=velocity,
        wheel_radius=wheel_radius,
        gear_ratio=gear_ratio,
        motor_torque=motor_torque,
        motor_efficiency=motor_efficiency,
        drivetrain_efficiency=drivetrain_efficiency
    )

    return time, velocity, velocity_kmh, motor_results


# ==========================================
# 3. ELECTRICAL POWER PLOTTING
# ==========================================

def plot_electrical_power(time, electrical_power):

    plt.figure(figsize=(9, 5))

    plt.plot(
        time,
        electrical_power / 1000,
        label="Electrical Power"
    )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Electrical Power (kW)")
    plt.title("Motor Generator Power During Braking")

    plt.legend()
    plt.grid()

    plt.show()


# ==========================================
# 4. TEST THE MODULE
# ==========================================

if __name__ == "__main__":

    time, velocity, velocity_kmh, results = (
        simulate_motor_generator(
            initial_speed_kmh=60,
            deceleration=3,
            duration=6,
            wheel_radius=0.3,
            gear_ratio=8,
            motor_torque=80,
            motor_efficiency=0.85,
            drivetrain_efficiency=0.90
        )
    )

    print("\nMOTOR GENERATOR SIMULATION")
    print("--------------------------------")

    print(
        f"Initial motor RPM: "
        f"{results['motor_rpm'][0]:.2f}"
    )

    print(
        f"Maximum electrical power: "
        f"{np.max(results['electrical_power']):.2f} W"
    )

    print(
        f"Recovered electrical energy: "
        f"{results['recovered_energy'] / 1000:.2f} kJ"
    )

    # Plot electrical power
    plot_electrical_power(
        time,
        results["electrical_power"]
    )
