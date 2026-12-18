
import numpy as np
import matplotlib.pyplot as plt


def simulate_integrated(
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
    max_friction_force=10000,
    max_deceleration=3,
    duration=8,
    num_points=801,
    ramp_up_duration=1,
    hold_end=6.5,
    ramp_down_end=7.5,
    auto_stop=True
):
    # ==========================================
    # 1. INPUT VALIDATION
    # ==========================================

    if mass <= 0:
        raise ValueError("Mass must be greater than zero.")

    if initial_speed_kmh < 0:
        raise ValueError("Initial speed cannot be negative.")

    if wheel_radius <= 0 or gear_ratio <= 0:
        raise ValueError("Wheel radius and gear ratio must be positive.")

    if motor_torque < 0 or max_friction_force < 0:
        raise ValueError("Motor torque and friction force cannot be negative.")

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

    if max_deceleration < 0 or duration <= 0:
        raise ValueError("Deceleration cannot be negative and duration must be positive.")

    if num_points < 2:
        raise ValueError("At least 2 time points are required.")

    if ramp_up_duration <= 0:
        raise ValueError("Ramp-up duration must be positive.")

    if hold_end < ramp_up_duration:
        raise ValueError("Hold end must be at or after ramp-up duration.")

    if ramp_down_end <= hold_end:
        raise ValueError("Ramp-down end must be after hold end.")

    # ==========================================
    # 2. INITIALISE SIMULATION
    # ==========================================

    initial_speed = initial_speed_kmh / 3.6
    ramp_down_duration = ramp_down_end - hold_end

    # ==========================================
    # 3. CALCULATE BRAKING PROFILE
    # ==========================================

    if auto_stop and initial_speed > 0 and max_deceleration > 0:

        # Area under the two deceleration ramps.
        ramp_area_factor = 0.5 * (
            ramp_up_duration + ramp_down_duration
        )

        # Check whether the profile needs a constant
        # deceleration section or only two ramps.
        peak_deceleration = min(
            max_deceleration,
            initial_speed / ramp_area_factor
        )

        if peak_deceleration < max_deceleration:
            actual_hold_duration = 0
        else:
            actual_hold_duration = (
                initial_speed / peak_deceleration
                - ramp_area_factor
            )

        actual_hold_duration = max(0, actual_hold_duration)

        actual_hold_end = (
            ramp_up_duration + actual_hold_duration
        )

        actual_ramp_down_end = (
            actual_hold_end + ramp_down_duration
        )

        profile_end = actual_ramp_down_end

        # Extend the simulation if the stopping profile
        # requires more time than the requested duration.
        actual_duration = max(duration, profile_end)

    else:
        peak_deceleration = max_deceleration
        actual_hold_end = hold_end
        actual_ramp_down_end = ramp_down_end
        profile_end = ramp_down_end
        actual_duration = max(duration, profile_end)

    time = np.linspace(0, actual_duration, num_points)
    dt = time[1] - time[0]
    n = len(time)

    # ==========================================
    # 4. DRIVER BRAKING REQUEST
    # ==========================================

    requested_deceleration = np.zeros(n)

    for i, t in enumerate(time):

        if t < ramp_up_duration:
            requested_deceleration[i] = (
                peak_deceleration * t / ramp_up_duration
            )

        elif t < actual_hold_end:
            requested_deceleration[i] = peak_deceleration

        elif t < actual_ramp_down_end:
            requested_deceleration[i] = (
                peak_deceleration
                * (actual_ramp_down_end - t)
                / (actual_ramp_down_end - actual_hold_end)
            )

    # Normalise the sampled profile so its numerical
    # integral equals the initial speed. This avoids a
    # small residual speed caused by time-step rounding.
    if auto_stop and initial_speed > 0 and max_deceleration > 0:

        profile_area = np.trapezoid(
            requested_deceleration,
            time
        )

        if profile_area > 0:
            requested_deceleration *= (
                initial_speed / profile_area
            )

        peak_deceleration = float(
            np.max(requested_deceleration)
        )

    # ==========================================
    # 5. INITIALISE RESULT ARRAYS
    # ==========================================

    velocity = np.zeros(n)
    velocity[0] = initial_speed

    acceleration = np.zeros(n)
    actual_deceleration = np.zeros(n)

    regen_force = np.zeros(n)
    friction_force = np.zeros(n)
    required_force = np.zeros(n)
    unmet_braking_force = np.zeros(n)

    regen_power = np.zeros(n)
    motor_rpm = np.zeros(n)

    soc = np.zeros(n)
    soc[0] = initial_soc

    stopping_time = 0.0 if initial_speed == 0 else None

    # ==========================================
    # 6. MOTOR REGENERATIVE FORCE LIMIT
    # ==========================================

    max_regen_force = (
        motor_torque
        * gear_ratio
        * drivetrain_efficiency
        / wheel_radius
    )

    # ==========================================
    # 7. INTEGRATED VEHICLE SIMULATION
    # ==========================================

    for i in range(n - 1):

        if velocity[i] <= 0.000001:

            velocity[i] = 0
            velocity[i + 1] = 0
            soc[i + 1] = soc[i]

            if stopping_time is None:
                stopping_time = time[i]

            continue

        # Average requested deceleration over this step.
        step_deceleration = (
            requested_deceleration[i]
            + requested_deceleration[i + 1]
        ) / 2

        required_force[i] = mass * step_deceleration

        # Motor speed.
        wheel_omega = velocity[i] / wheel_radius
        motor_omega = gear_ratio * wheel_omega

        motor_rpm[i] = (
            motor_omega * 60 / (2 * np.pi)
        )

        # ======================================
        # BATTERY CHARGE ACCEPTANCE
        # ======================================

        if soc[i] >= 100:
            battery_limit = 0

        elif soc[i] > 80:
            battery_limit = (
                max_charge_power * (100 - soc[i]) / 20
            )

        else:
            battery_limit = max_charge_power

        # ======================================
        # MOTOR-GENERATOR POWER
        # ======================================

        motor_electrical_power = (
            max_regen_force
            * velocity[i]
            * motor_efficiency
        )

        available_power = min(
            motor_electrical_power,
            battery_limit
        )

        # ======================================
        # REGENERATIVE BRAKING
        # ======================================

        battery_limited_force = (
            available_power
            / (motor_efficiency * velocity[i])
        )

        regen_force[i] = min(
            required_force[i],
            max_regen_force,
            battery_limited_force
        )

        # ======================================
        # FRICTION BRAKING
        # ======================================

        remaining_force = max(
            0,
            required_force[i] - regen_force[i]
        )

        friction_force[i] = min(
            remaining_force,
            max_friction_force
        )

        # ======================================
        # UNMET BRAKING FORCE
        # ======================================

        unmet_braking_force[i] = max(
            0,
            remaining_force - friction_force[i]
        )

        # ======================================
        # VEHICLE DYNAMICS
        # ======================================

        total_braking_force = (
            regen_force[i] + friction_force[i]
        )

        actual_deceleration[i] = (
            total_braking_force / mass
        )

        acceleration[i] = -actual_deceleration[i]

        next_velocity = (
            velocity[i] - actual_deceleration[i] * dt
        )

        if next_velocity <= 0:

            # Calculate the stopping instant within
            # this time step rather than rounding it
            # to the next sample.
            if actual_deceleration[i] > 0:
                stopping_time = (
                    time[i]
                    + velocity[i] / actual_deceleration[i]
                )

            velocity[i + 1] = 0

        else:
            velocity[i + 1] = next_velocity

        # ======================================
        # BATTERY ENERGY RECOVERY
        # ======================================

        regen_power[i] = (
            regen_force[i]
            * velocity[i]
            * motor_efficiency
        )

        stored_energy_kwh = (
            regen_power[i]
            * dt
            * charging_efficiency
            / 3600000
        )

        soc[i + 1] = min(
            100,
            soc[i]
            + stored_energy_kwh / battery_capacity * 100
        )

    # ==========================================
    # 8. FINAL SAMPLE VALUES
    # ==========================================

    if velocity[-1] <= 0.000001:
        velocity[-1] = 0

        if stopping_time is None:
            stopping_time = time[-1]

    else:
        wheel_omega = velocity[-1] / wheel_radius
        motor_omega = gear_ratio * wheel_omega

        motor_rpm[-1] = (
            motor_omega * 60 / (2 * np.pi)
        )

    # ==========================================
    # 9. CALCULATE SIMULATION RESULTS
    # ==========================================

    total_recovered_energy = (
        np.sum(regen_power[:-1]) * dt / 1000
    )

    results = {
        "time": time,
        "velocity": velocity,
        "velocity_kmh": velocity * 3.6,
        "acceleration": acceleration,
        "actual_deceleration": actual_deceleration,
        "requested_deceleration": requested_deceleration,
        "required_force": required_force,
        "regen_force": regen_force,
        "friction_force": friction_force,
        "unmet_braking_force": unmet_braking_force,
        "regen_power": regen_power,
        "motor_rpm": motor_rpm,
        "soc": soc,
        "max_regen_force": max_regen_force,
        "total_recovered_energy_kj": total_recovered_energy,
        "initial_soc": initial_soc,
        "final_soc": soc[-1],
        "mass": mass,
        "battery_capacity": battery_capacity,
        "charging_efficiency": charging_efficiency,
        "drivetrain_efficiency": drivetrain_efficiency,
        "motor_efficiency": motor_efficiency,
        "stopping_time": stopping_time,
        "simulation_duration": actual_duration,
        "peak_deceleration": peak_deceleration
    }

    return results


# ==========================================
# 10. SAVE SIMULATION DATA
# ==========================================

def save_simulation_data(
    results,
    filename="regenx_results.npz"
):

    np.savez(
        filename,
        time=results["time"],
        velocity=results["velocity"],
        regen_force=results["regen_force"],
        friction_force=results["friction_force"],
        required_force=results["required_force"],
        regen_power=results["regen_power"],
        soc=results["soc"],
        mass=results["mass"],
        battery_capacity=results["battery_capacity"],
        charging_efficiency=results["charging_efficiency"],
        drivetrain_efficiency=results["drivetrain_efficiency"],
        motor_efficiency=results["motor_efficiency"]
    )

    print("\nSimulation data saved successfully!")
    print("File created:", filename)


# ==========================================
# 11. PLOT SIMULATION RESULTS
# ==========================================

def plot_integrated_simulation(results):

    time = results["time"]

    plt.figure(figsize=(10, 6))
    plt.plot(time, results["regen_force"], label="Regenerative Braking")
    plt.plot(time, results["friction_force"], label="Friction Braking")
    plt.plot(time, results["required_force"], "--", label="Required Braking Force")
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
    plt.title("EV Vehicle Speed During Braking")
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

    plt.figure(figsize=(10, 5))
    plt.plot(time, results["requested_deceleration"], "--", label="Requested Deceleration")
    plt.plot(time, results["actual_deceleration"], label="Actual Deceleration")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Deceleration (m/s²)")
    plt.title("Requested vs Actual Deceleration")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


# ==========================================
# 12. RUN DEFAULT SIMULATION
# ==========================================

if __name__ == "__main__":

    results = simulate_integrated()

    print("\n========== ReGenX RESULTS ==========")

    print(
        "Initial speed:",
        round(results["velocity_kmh"][0], 2), "km/h"
    )

    print(
        "Final speed:",
        round(results["velocity_kmh"][-1], 4), "km/h"
    )

    print(
        "Maximum regenerative force:",
        round(np.max(results["regen_force"]), 2), "N"
    )

    print(
        "Maximum friction force:",
        round(np.max(results["friction_force"]), 2), "N"
    )

    print(
        "Maximum unmet braking force:",
        round(np.max(results["unmet_braking_force"]), 2), "N"
    )

    print(
        "Recovered electrical energy:",
        round(results["total_recovered_energy_kj"], 3), "kJ"
    )

    print("Initial battery SOC:", results["initial_soc"], "%")

    print(
        "Final battery SOC:",
        round(results["final_soc"], 6), "%"
    )

    if results["stopping_time"] is not None:
        print(
            "Stopping time:",
            round(results["stopping_time"], 3), "seconds"
        )
    else:
        print("Vehicle did not stop during this simulation.")

    print(
        "Simulation duration:",
        round(results["simulation_duration"], 3), "seconds"
    )

    save_simulation_data(results)

    plot_integrated_simulation(results)

