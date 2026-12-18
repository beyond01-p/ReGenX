


import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# 1. PID-BASED REGENX SIMULATION
# ==========================================

def simulate_regenx_pid(
    mass=1500,
    initial_speed_kmh=60,
    wheel_radius=0.3,
    gear_ratio=8,
    motor_torque=80,
    drivetrain_efficiency=0.90,
    motor_efficiency=0.85,
    max_friction_force=10000,
    battery_capacity_kwh=60,
    initial_soc=60,
    max_battery_charge_power=20000,
    charging_efficiency=0.95,
    desired_deceleration=3.0,
    dt=0.01,
    simulation_time=10,
    actuator_time_constant=0.25,
    Kp=1200,
    Ki=800,
    Kd=100
):

    # ==========================================
    # 2. INPUT VALIDATION
    # ==========================================

    if mass <= 0:
        raise ValueError("Vehicle mass must be positive.")

    if initial_speed_kmh < 0:
        raise ValueError("Initial speed cannot be negative.")

    if wheel_radius <= 0 or gear_ratio <= 0:
        raise ValueError("Wheel radius and gear ratio must be positive.")

    if motor_torque < 0 or max_friction_force < 0:
        raise ValueError("Motor torque and friction force cannot be negative.")

    if battery_capacity_kwh <= 0:
        raise ValueError("Battery capacity must be positive.")

    if not 0 <= initial_soc <= 100:
        raise ValueError("Initial SOC must be between 0 and 100.")

    if max_battery_charge_power < 0:
        raise ValueError("Maximum battery charge power cannot be negative.")

    if not 0 < drivetrain_efficiency <= 1:
        raise ValueError("Drivetrain efficiency must be between 0 and 1.")

    if not 0 < motor_efficiency <= 1:
        raise ValueError("Motor efficiency must be between 0 and 1.")

    if not 0 < charging_efficiency <= 1:
        raise ValueError("Charging efficiency must be between 0 and 1.")

    if desired_deceleration < 0:
        raise ValueError("Desired deceleration cannot be negative.")

    if dt <= 0 or simulation_time <= 0:
        raise ValueError("Time step and simulation time must be positive.")

    if actuator_time_constant <= 0:
        raise ValueError("Actuator time constant must be positive.")

    if Kp < 0 or Ki < 0 or Kd < 0:
        raise ValueError("PID gains cannot be negative.")

    # ==========================================
    # 3. INITIALISE SIMULATION
    # ==========================================

    initial_speed = initial_speed_kmh / 3.6

    battery_capacity_joules = battery_capacity_kwh * 3.6e6

    time = np.arange(0, simulation_time, dt)
    n = len(time)

    velocity = initial_speed
    actual_total_braking_force = 0.0

    soc = initial_soc

    integral_error = 0.0
    previous_actual_deceleration = 0.0

    feedforward_force = mass * desired_deceleration
    max_total_force = mass * desired_deceleration

    max_regen_force = (
        motor_torque * gear_ratio *
        drivetrain_efficiency / wheel_radius
    )

    conversion_efficiency = (
        drivetrain_efficiency * motor_efficiency
    )

    # ==========================================
    # 4. INITIALISE RESULT ARRAYS
    # ==========================================

    speed_history = []
    desired_history = []
    deceleration_history = []
    error_history = []

    command_history = []
    actual_force_history = []

    regen_history = []
    friction_history = []
    unmet_force_history = []

    soc_history = []
    power_history = []

    stopping_time = None

    # ==========================================
    # 5. MAIN PID SIMULATION LOOP
    # ==========================================

    for t in time:

        # Stop when vehicle reaches zero speed
        if velocity <= 0:

            velocity = 0
            actual_total_braking_force = 0

            speed_history.append(0)
            desired_history.append(0)
            deceleration_history.append(0)
            error_history.append(0)

            command_history.append(0)
            actual_force_history.append(0)

            regen_history.append(0)
            friction_history.append(0)
            unmet_force_history.append(0)

            soc_history.append(soc)
            power_history.append(0)

            if stopping_time is None:
                stopping_time = t

            continue

        # ======================================
        # A. MEASURE ACTUAL DECELERATION
        # ======================================

        actual_deceleration = (
            actual_total_braking_force / mass
        )

        error = (
            desired_deceleration - actual_deceleration
        )

        # ======================================
        # B. PID CALCULATIONS
        # ======================================

        derivative = (
            actual_deceleration -
            previous_actual_deceleration
        ) / dt

        candidate_integral = (
            integral_error + error * dt
        )

        # Feedforward + PID correction
        pid_output = (
            feedforward_force
            + Kp * error
            + Ki * candidate_integral
            - Kd * derivative
        )

        # Anti-windup
        if (
            0 <= pid_output <= max_total_force
            or (pid_output > max_total_force and error < 0)
            or (pid_output < 0 and error > 0)
        ):
            integral_error = candidate_integral

        # Recalculate after integral update
        pid_output = (
            feedforward_force
            + Kp * error
            + Ki * integral_error
            - Kd * derivative
        )

        commanded_force = np.clip(
            pid_output,
            0,
            max_total_force
        )

        # ======================================
        # C. ACTUATOR RESPONSE
        # ======================================

        actual_total_braking_force += (
            commanded_force - actual_total_braking_force
        ) * dt / actuator_time_constant

        actual_total_braking_force = np.clip(
            actual_total_braking_force,
            0,
            max_total_force
        )

        # ======================================
        # D. BATTERY ACCEPTANCE
        # ======================================

        if soc >= 100:
            battery_acceptance_power = 0

        elif soc > 80:
            battery_acceptance_power = (
                max_battery_charge_power *
                (100 - soc) / 20
            )

        else:
            battery_acceptance_power = max_battery_charge_power

        # ======================================
        # E. REGENERATIVE BRAKING
        # ======================================

        power_limited_regen_force = (
            battery_acceptance_power /
            (velocity * conversion_efficiency)
        )

        available_regen_force = min(
            max_regen_force,
            power_limited_regen_force
        )

        regen_force = min(
            actual_total_braking_force,
            available_regen_force
        )

        # ======================================
        # F. FRICTION BRAKING
        # ======================================

        remaining_force = max(
            0,
            actual_total_braking_force - regen_force
        )

        friction_force = min(
            remaining_force,
            max_friction_force
        )

        total_actual_force = (
            regen_force + friction_force
        )

        unmet_braking_force = max(
            0,
            actual_total_braking_force - total_actual_force
        )

        # ======================================
        # G. ENERGY RECOVERY
        # ======================================

        recovered_power = (
            regen_force * velocity *
            conversion_efficiency
        )

        stored_energy = (
            recovered_power * dt *
            charging_efficiency
        )

        soc += (
            stored_energy / battery_capacity_joules
        ) * 100

        soc = min(soc, 100)

        # ======================================
        # H. VEHICLE DYNAMICS
        # ======================================

        actual_deceleration = (
            total_actual_force / mass
        )

        new_velocity = (
            velocity - actual_deceleration * dt
        )

        velocity = max(0, new_velocity)

        if velocity == 0 and stopping_time is None:
            stopping_time = t + dt

        # ======================================
        # I. STORE RESULTS
        # ======================================

        speed_history.append(velocity * 3.6)

        desired_history.append(desired_deceleration)
        deceleration_history.append(actual_deceleration)
        error_history.append(error)

        command_history.append(commanded_force)
        actual_force_history.append(total_actual_force)

        regen_history.append(regen_force)
        friction_history.append(friction_force)
        unmet_force_history.append(unmet_braking_force)

        soc_history.append(soc)
        power_history.append(recovered_power)

        previous_actual_deceleration = actual_deceleration

    # ==========================================
    # 6. CALCULATE FINAL RESULTS
    # ==========================================

    recovered_energy_kj = (
        np.sum(power_history) * dt / 1000
    )

    results = {
        "time": time,
        "speed_kmh": np.array(speed_history),
        "desired_deceleration": np.array(desired_history),
        "actual_deceleration": np.array(deceleration_history),
        "tracking_error": np.array(error_history),
        "commanded_force": np.array(command_history),
        "actual_force": np.array(actual_force_history),
        "regen_force": np.array(regen_history),
        "friction_force": np.array(friction_history),
        "unmet_braking_force": np.array(unmet_force_history),
        "soc": np.array(soc_history),
        "regen_power": np.array(power_history),
        "initial_soc": initial_soc,
        "final_soc": soc,
        "max_regen_force": max_regen_force,
        "max_friction_force": max_friction_force,
        "recovered_energy_kj": recovered_energy_kj,
        "stopping_time": stopping_time,
        "final_speed_kmh": velocity * 3.6,
        "final_deceleration": deceleration_history[-1],
        "max_commanded_force": max(command_history),
        "Kp": Kp,
        "Ki": Ki,
        "Kd": Kd
    }

    return results


# ==========================================
# 7. PLOT DECELERATION TRACKING
# ==========================================

def plot_deceleration_tracking(results):

    plt.figure(figsize=(10, 5))

    plt.plot(
        results["time"],
        results["desired_deceleration"],
        label="Desired Deceleration"
    )

    plt.plot(
        results["time"],
        results["actual_deceleration"],
        label="Actual Deceleration"
    )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Deceleration (m/s²)")
    plt.title("Improved PID Deceleration Tracking")

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


# ==========================================
# 8. PLOT BRAKE BLENDING
# ==========================================

def plot_brake_blending(results):

    plt.figure(figsize=(10, 5))

    plt.plot(
        results["time"],
        results["commanded_force"],
        label="PID Command"
    )

    plt.plot(
        results["time"],
        results["regen_force"],
        label="Regenerative Force"
    )

    plt.plot(
        results["time"],
        results["friction_force"],
        label="Friction Force"
    )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Braking Force (N)")
    plt.title("Improved PID Brake Blending")

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


# ==========================================
# 9. PLOT VEHICLE SPEED
# ==========================================

def plot_vehicle_speed(results):

    plt.figure(figsize=(10, 5))

    plt.plot(
        results["time"],
        results["speed_kmh"]
    )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Speed (km/h)")
    plt.title("Vehicle Speed During Braking")

    plt.grid()
    plt.tight_layout()
    plt.show()


# ==========================================
# 10. PLOT BATTERY SOC
# ==========================================

def plot_battery_soc(results):

    plt.figure(figsize=(10, 5))

    plt.plot(
        results["time"],
        results["soc"]
    )

    plt.xlabel("Time (seconds)")
    plt.ylabel("SOC (%)")
    plt.title("Battery State of Charge")

    plt.grid()
    plt.tight_layout()
    plt.show()


# ==========================================
# 11. PLOT TRACKING ERROR
# ==========================================

def plot_tracking_error(results):

    plt.figure(figsize=(10, 5))

    plt.plot(
        results["time"],
        results["tracking_error"]
    )

    plt.axhline(0, linestyle="--")

    plt.xlabel("Time (seconds)")
    plt.ylabel("Deceleration Error (m/s²)")
    plt.title("PID Tracking Error")

    plt.grid()
    plt.tight_layout()
    plt.show()


# ==========================================
# 12. DISPLAY SIMULATION RESULTS
# ==========================================

def display_pid_integration_results(results):

    print("\nREGENX IMPROVED PID SIMULATION")
    print("-----------------------------------")

    print(f"Final speed: {results['final_speed_kmh']:.2f} km/h")

    print(f"Maximum regen force: {results['max_regen_force']:.2f} N")

    print(f"Maximum friction force: {max(results['friction_force']):.2f} N")

    print(f"Initial SOC: {results['initial_soc']:.4f}%")

    print(f"Final SOC: {results['final_soc']:.4f}%")

    print(f"Recovered energy: {results['recovered_energy_kj']:.2f} kJ")

    if results["stopping_time"] is not None:
        print(f"Stopping time: {results['stopping_time']:.2f} seconds")
    else:
        print("Vehicle did not stop during simulation.")

    print(
        f"Final actual deceleration: "
        f"{results['final_deceleration']:.2f} m/s^2"
    )

    print(
        f"Maximum unmet braking force: "
        f"{max(results['unmet_braking_force']):.2f} N"
    )

    print(
        f"Maximum commanded force: "
        f"{results['max_commanded_force']:.2f} N"
    )


# ==========================================
# 13. RUN DEFAULT SIMULATION
# ==========================================

if __name__ == "__main__":

    results = simulate_regenx_pid()

    display_pid_integration_results(results)

    plot_deceleration_tracking(results)

    plot_brake_blending(results)

    plot_vehicle_speed(results)

    plot_battery_soc(results)

    plot_tracking_error(results)
