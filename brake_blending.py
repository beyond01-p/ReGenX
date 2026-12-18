

import numpy as np
import matplotlib.pyplot as plt


def simulate_brake_blending(
    mass=1500,
    initial_speed_kmh=60,
    wheel_radius=0.3,
    gear_ratio=8,
    motor_torque=80,
    drivetrain_efficiency=0.90,
    motor_efficiency=0.85,
    battery_capacity=60,
    initial_soc=60,
    max_charge_power=20000,
    charging_efficiency=0.95,
    max_deceleration=3,
    duration=6,
    num_points=301,
    ramp_up_duration=1,
    hold_end=5.5555556
):
    # ==========================================
    # 1. INPUT VALIDATION
    # ==========================================

    if mass <= 0:
        raise ValueError("Mass must be greater than zero.")

    if initial_speed_kmh < 0:
        raise ValueError("Initial speed cannot be negative.")

    if wheel_radius <= 0 or gear_ratio <= 0 or motor_torque < 0:
        raise ValueError("Wheel radius and gear ratio must be positive; motor torque cannot be negative.")

    if battery_capacity <= 0:
        raise ValueError("Battery capacity must be greater than zero.")

    if not 0 <= initial_soc <= 100:
        raise ValueError("Initial SOC must be between 0 and 100.")

    if max_charge_power < 0:
        raise ValueError("Maximum charge power cannot be negative.")

    if not 0 < drivetrain_efficiency <= 1:
        raise ValueError("Drivetrain efficiency must be between 0 and 1.")

    if not 0 < motor_efficiency <= 1:
        raise ValueError("Motor efficiency must be between 0 and 1.")

    if not 0 < charging_efficiency <= 1:
        raise ValueError("Charging efficiency must be between 0 and 1.")

    if max_deceleration <= 0 or duration <= 0:
        raise ValueError("Deceleration and duration must be greater than zero.")

    if num_points < 2:
        raise ValueError("At least 2 time points are required.")

    if not 0 < ramp_up_duration < hold_end < duration:
        raise ValueError("Require 0 < ramp_up_duration < hold_end < duration.")

    # ==========================================
    # 2. INITIALISE SIMULATION
    # ==========================================

    initial_speed = initial_speed_kmh / 3.6

    time = np.linspace(0, duration, num_points)
    dt = time[1] - time[0]

    # ==========================================
    # 3. VARIABLE DECELERATION PROFILE
    # ==========================================

    deceleration_profile = np.zeros(len(time))

    for i, t in enumerate(time):

        if t < ramp_up_duration:
            deceleration_profile[i] = (
                max_deceleration * t / ramp_up_duration
            )

        elif t < hold_end:
            deceleration_profile[i] = max_deceleration

        elif t < duration:
            deceleration_profile[i] = (
                max_deceleration * (duration - t) /
                (duration - hold_end)
            )

    # ==========================================
    # 4. VEHICLE VELOCITY
    # ==========================================

    velocity = np.zeros(len(time))
    velocity[0] = initial_speed

    for i in range(1, len(time)):
        velocity[i] = max(
            0,
            velocity[i - 1] -
            deceleration_profile[i - 1] * dt
        )

    required_force = mass * deceleration_profile

    # ==========================================
    # 5. MOTOR SPEED AND REGEN LIMIT
    # ==========================================

    wheel_omega = velocity / wheel_radius
    motor_omega = gear_ratio * wheel_omega

    motor_rpm = motor_omega * 60 / (2 * np.pi)

    max_regen_force = (
        motor_torque * gear_ratio *
        drivetrain_efficiency / wheel_radius
    )

    # ==========================================
    # 6. INITIALISE RESULT ARRAYS
    # ==========================================

    soc = np.zeros(len(time))
    soc[0] = initial_soc

    regen_force = np.zeros(len(time))
    friction_force = np.zeros(len(time))
    regen_power = np.zeros(len(time))

    # ==========================================
    # 7. INTELLIGENT BRAKE BLENDING
    # ==========================================

    for i in range(len(time)):

        # Determine how much power the battery can accept
        if soc[i] >= 100:
            battery_limit = 0

        elif soc[i] > 80:
            battery_limit = (
                max_charge_power * (100 - soc[i]) / 20
            )

        else:
            battery_limit = max_charge_power

        # Electrical power available from the motor
        motor_electrical_power = (
            motor_torque * motor_omega[i] *
            drivetrain_efficiency * motor_efficiency
        )

        available_power = min(
            motor_electrical_power,
            battery_limit
        )

        # Calculate regenerative braking force
        if velocity[i] > 0.01:

            battery_limited_force = (
                available_power /
                (motor_efficiency *
                 drivetrain_efficiency *
                 velocity[i])
            )

            regen_force[i] = min(
                required_force[i],
                max_regen_force,
                battery_limited_force
            )

        else:
            regen_force[i] = 0

        # Electrical power actually recovered
        regen_power[i] = (
            regen_force[i] * velocity[i] *
            drivetrain_efficiency * motor_efficiency
        )

        # Friction brakes provide the remaining force
        friction_force[i] = max(
            0,
            required_force[i] - regen_force[i]
        )

        # Update battery SOC for the next time step
        if i < len(time) - 1:

            stored_energy_kwh = (
                regen_power[i] * dt *
                charging_efficiency / 3600000
            )

            soc[i + 1] = min(
                100,
                soc[i] +
                stored_energy_kwh / battery_capacity * 100
            )

    # ==========================================
    # 8. CALCULATE RESULTS
    # ==========================================

    recovered_energy_kj = (
        np.sum(regen_power[:-1]) * dt / 1000
    )

    results = {
        "time": time,
        "velocity": velocity,
        "velocity_kmh": velocity * 3.6,
        "deceleration": deceleration_profile,
        "required_force": required_force,
        "regen_force": regen_force,
        "friction_force": friction_force,
        "regen_power": regen_power,
        "motor_rpm": motor_rpm,
        "soc": soc,
        "max_regen_force": max_regen_force,
        "recovered_energy_kj": recovered_energy_kj,
        "initial_soc": initial_soc,
        "final_soc": soc[-1]
    }

    return results


# ==========================================
# 9. PLOT SIMULATION RESULTS
# ==========================================

def plot_brake_blending(results):

    time = results["time"]

    plt.figure(figsize=(10, 6))

    plt.plot(
        time, results["regen_force"],
        label="Regenerative Braking"
    )

    plt.plot(
        time, results["friction_force"],
        label="Friction Braking"
    )

    plt.plot(
        time, results["required_force"],
        label="Required Braking Force",
        linestyle="--"
    )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Braking Force (N)")
    plt.title("ReGenX - Intelligent Brake Blending")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))

    plt.plot(time, results["velocity_kmh"])

    plt.xlabel("Time (seconds)")
    plt.ylabel("Vehicle Speed (km/h)")
    plt.title("EV Speed During Variable Deceleration")
    plt.grid()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))

    plt.plot(time, results["soc"])

    plt.xlabel("Time (seconds)")
    plt.ylabel("Battery SOC (%)")
    plt.title("Battery State of Charge During Braking")
    plt.grid()
    plt.tight_layout()
    plt.show()


# ==========================================
# 10. RUN DEFAULT SIMULATION
# ==========================================

if __name__ == "__main__":

    results = simulate_brake_blending()

    print("\n===== ReGenX Simulation Results =====")

    print(
        "Initial vehicle speed:",
        round(results["velocity_kmh"][0], 2), "km/h"
    )

    print(
        "Final vehicle speed:",
        round(results["velocity_kmh"][-1], 2), "km/h"
    )

    print(
        "Maximum braking demand:",
        round(np.max(results["required_force"]), 2), "N"
    )

    print(
        "Maximum regenerative force:",
        round(np.max(results["regen_force"]), 2), "N"
    )

    print(
        "Initial battery SOC:",
        results["initial_soc"], "%"
    )

    print(
        "Final battery SOC:",
        round(results["final_soc"], 6), "%"
    )

    print(
        "Recovered electrical energy:",
        round(results["recovered_energy_kj"], 3), "kJ"
    )

    plot_brake_blending(results)
