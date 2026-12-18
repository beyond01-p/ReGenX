

import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# 1. PID BRAKING SIMULATION FUNCTION
# ==========================================

def simulate_pid_braking(
    mass=1500,
    desired_deceleration=3.0,
    dt=0.01,
    simulation_time=6,
    max_braking_force=10000,
    actuator_time_constant=0.35,
    Kp=2500,
    Ki=1200,
    Kd=100
):

    # ==========================================
    # 2. INPUT VALIDATION
    # ==========================================

    if mass <= 0:
        raise ValueError("Vehicle mass must be positive.")

    if desired_deceleration < 0:
        raise ValueError("Desired deceleration cannot be negative.")

    if dt <= 0 or simulation_time <= 0:
        raise ValueError("Time step and simulation time must be positive.")

    if max_braking_force <= 0:
        raise ValueError("Maximum braking force must be positive.")

    if actuator_time_constant <= 0:
        raise ValueError("Actuator time constant must be positive.")

    if Kp < 0 or Ki < 0 or Kd < 0:
        raise ValueError("PID gains cannot be negative.")

    # ==========================================
    # 3. INITIALISE SIMULATION
    # ==========================================

    time = np.arange(0, simulation_time, dt)

    actual_braking_force = 0.0
    actual_deceleration = 0.0

    integral_error = 0.0
    previous_actual_deceleration = 0.0

    desired_values = []
    actual_values = []

    force_commands = []
    actual_forces = []

    # ==========================================
    # 4. PID CONTROL LOOP
    # ==========================================

    for t in time:

        # Calculate the error
        error = (
            desired_deceleration - actual_deceleration
        )

        # Derivative based on measured deceleration
        derivative = (
            actual_deceleration -
            previous_actual_deceleration
        ) / dt

        # Calculate candidate integral
        candidate_integral = (
            integral_error + error * dt
        )

        # Calculate candidate PID output
        pid_output = (
            Kp * error
            + Ki * candidate_integral
            - Kd * derivative
        )

        # Limit the braking force command
        limited_output = np.clip(
            pid_output,
            0,
            max_braking_force
        )

        # ======================================
        # ANTI-WINDUP
        # ======================================

        if (
            0 <= pid_output <= max_braking_force
            or (
                pid_output > max_braking_force
                and error < 0
            )
            or (
                pid_output < 0
                and error > 0
            )
        ):
            integral_error = candidate_integral

        # Recalculate PID output using accepted integral
        pid_output = (
            Kp * error
            + Ki * integral_error
            - Kd * derivative
        )

        commanded_braking_force = np.clip(
            pid_output,
            0,
            max_braking_force
        )

        # ======================================
        # 5. BRAKING ACTUATOR RESPONSE
        # ======================================

        actual_braking_force += (
            commanded_braking_force -
            actual_braking_force
        ) * dt / actuator_time_constant

        # Calculate actual deceleration
        actual_deceleration = (
            actual_braking_force / mass
        )

        # Store simulation values
        desired_values.append(desired_deceleration)
        actual_values.append(actual_deceleration)

        force_commands.append(commanded_braking_force)
        actual_forces.append(actual_braking_force)

        # Update previous measurement
        previous_actual_deceleration = actual_deceleration

    # ==========================================
    # 6. RETURN SIMULATION RESULTS
    # ==========================================

    results = {
        "time": time,
        "desired_deceleration": np.array(desired_values),
        "actual_deceleration": np.array(actual_values),
        "commanded_force": np.array(force_commands),
        "actual_force": np.array(actual_forces),
        "final_deceleration": actual_deceleration,
        "final_force": actual_braking_force,
        "max_commanded_force": np.max(force_commands),
        "Kp": Kp,
        "Ki": Ki,
        "Kd": Kd
    }

    return results


# ==========================================
# 7. PLOT DECELERATION RESPONSE
# ==========================================

def plot_deceleration_response(results):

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
    plt.title("PID-Based Braking Control")

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


# ==========================================
# 8. PLOT BRAKING FORCE RESPONSE
# ==========================================

def plot_braking_force_response(results):

    plt.figure(figsize=(10, 5))

    plt.plot(
        results["time"],
        results["commanded_force"],
        label="Commanded Braking Force"
    )

    plt.plot(
        results["time"],
        results["actual_force"],
        label="Actual Braking Force"
    )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Braking Force (N)")
    plt.title("PID Braking Force Response")

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


# ==========================================
# 9. DISPLAY PID RESULTS
# ==========================================

def display_pid_results(results):

    print("\nPID BRAKING SIMULATION RESULTS")
    print("--------------------------------")

    print(
        f"Desired deceleration: "
        f"{results['desired_deceleration'][-1]:.2f} m/s^2"
    )

    print(
        f"Final actual deceleration: "
        f"{results['final_deceleration']:.2f} m/s^2"
    )

    print(
        f"Final braking force: "
        f"{results['final_force']:.2f} N"
    )

    print(
        f"Maximum commanded force: "
        f"{results['max_commanded_force']:.2f} N"
    )

    print(
        f"PID gains: Kp={results['Kp']}, "
        f"Ki={results['Ki']}, Kd={results['Kd']}"
    )


# ==========================================
# 10. RUN DEFAULT PID SIMULATION
# ==========================================

if __name__ == "__main__":

    results = simulate_pid_braking()

    display_pid_results(results)

    plot_deceleration_response(results)

    plot_braking_force_response(results)
