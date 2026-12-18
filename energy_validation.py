

import numpy as np


def validate_energy(
    filename="regenx_results.npz",
    battery_capacity_kwh=60
):

    # ==========================================
    # 1. LOAD SIMULATION RESULTS
    # ==========================================

    with np.load(filename) as data:

        time = data["time"]
        velocity = data["velocity"]

        regen_force = data["regen_force"]
        friction_force = data["friction_force"]

        regen_power = data["regen_power"]

        mass = float(data["mass"])
        charging_efficiency = float(data["charging_efficiency"])
        drivetrain_efficiency = float(data["drivetrain_efficiency"])
        motor_efficiency = float(data["motor_efficiency"])

        # SOC may be available for checking battery energy
        soc = data["soc"] if "soc" in data else None

    # ==========================================
    # 2. INPUT VALIDATION
    # ==========================================

    if mass <= 0 or battery_capacity_kwh <= 0:
        raise ValueError("Mass and battery capacity must be positive.")

    if not 0 < charging_efficiency <= 1:
        raise ValueError("Invalid charging efficiency.")

    if not 0 < drivetrain_efficiency <= 1:
        raise ValueError("Invalid drivetrain efficiency.")

    if not 0 < motor_efficiency <= 1:
        raise ValueError("Invalid motor efficiency.")

    if len(time) < 2 or len(time) != len(velocity):
        raise ValueError("Invalid time or velocity data.")

    if not (
        len(time) == len(regen_force)
        == len(friction_force)
        == len(regen_power)
    ):
        raise ValueError("Simulation arrays have different lengths.")

    if np.any(np.diff(time) <= 0):
        raise ValueError("Time values must be strictly increasing.")

    if np.any(velocity < 0):
        raise ValueError("Vehicle velocity cannot be negative.")

    if np.any(regen_force < 0) or np.any(friction_force < 0):
        raise ValueError("Braking forces cannot be negative.")

    if np.any(regen_power < 0):
        raise ValueError("Regenerative power cannot be negative.")

    dt = np.diff(time)

    # ==========================================
    # 3. INITIAL AND FINAL KINETIC ENERGY
    # ==========================================

    initial_ke = 0.5 * mass * velocity[0] ** 2

    final_ke = 0.5 * mass * velocity[-1] ** 2

    energy_lost = initial_ke - final_ke

    # ==========================================
    # 4. MECHANICAL ENERGY FROM BRAKING
    # ==========================================

    average_velocity = (
        velocity[:-1] + velocity[1:]
    ) / 2

    regen_mechanical = np.sum(
        regen_force[:-1] * average_velocity * dt
    )

    friction_mechanical = np.sum(
        friction_force[:-1] * average_velocity * dt
    )

    total_braking_work = (
        regen_mechanical + friction_mechanical
    )

    # ==========================================
    # 5. ELECTRICAL ENERGY RECOVERED
    # ==========================================

    regen_electrical = np.sum(
        regen_power[:-1] * dt
    )

    conversion_losses = (
        regen_mechanical - regen_electrical
    )

    battery_stored = (
        regen_electrical * charging_efficiency
    )

    charging_losses = (
        regen_electrical - battery_stored
    )

    # ==========================================
    # 6. ENERGY BALANCE CHECK
    # ==========================================

    balance_error = (
        energy_lost - total_braking_work
    )

    balance_passed = abs(balance_error) < 100

    # ==========================================
    # 7. BATTERY SOC VALIDATION
    # ==========================================

    if soc is not None:

        actual_battery_increase = (
            (soc[-1] - soc[0]) / 100
            * battery_capacity_kwh
            * 3600
        )

        soc_energy_difference = (
            actual_battery_increase - battery_stored / 1000
        )

    else:
        actual_battery_increase = None
        soc_energy_difference = None

    # ==========================================
    # 8. RETURN VALIDATION RESULTS
    # ==========================================

    results = {
        "initial_ke_kj": initial_ke / 1000,
        "final_ke_kj": final_ke / 1000,
        "energy_lost_kj": energy_lost / 1000,
        "regen_mechanical_kj": regen_mechanical / 1000,
        "friction_mechanical_kj": friction_mechanical / 1000,
        "total_braking_work_kj": total_braking_work / 1000,
        "regen_electrical_kj": regen_electrical / 1000,
        "conversion_losses_kj": conversion_losses / 1000,
        "charging_losses_kj": charging_losses / 1000,
        "battery_stored_kj": battery_stored / 1000,
        "balance_error_j": balance_error,
        "balance_passed": balance_passed,
        "actual_battery_increase_kj": actual_battery_increase,
        "soc_energy_difference_kj": soc_energy_difference
    }

    return results


# ==========================================
# 9. DISPLAY ENERGY AUDIT
# ==========================================

def display_energy_audit(results):

    print("\n========== ReGenX ENERGY AUDIT ==========")

    print("\n--- Kinetic Energy ---")

    print("Initial kinetic energy:",
          round(results["initial_ke_kj"], 3), "kJ")

    print("Final kinetic energy:",
          round(results["final_ke_kj"], 3), "kJ")

    print("Total kinetic energy lost:",
          round(results["energy_lost_kj"], 3), "kJ")

    print("\n--- Mechanical Energy Distribution ---")

    print("Regenerative mechanical energy:",
          round(results["regen_mechanical_kj"], 3), "kJ")

    print("Friction braking energy:",
          round(results["friction_mechanical_kj"], 3), "kJ")

    print("Total braking work:",
          round(results["total_braking_work_kj"], 3), "kJ")

    print("\n--- Electrical Energy Recovery ---")

    print("Electrical energy generated:",
          round(results["regen_electrical_kj"], 3), "kJ")

    print("Motor and drivetrain losses:",
          round(results["conversion_losses_kj"], 3), "kJ")

    print("Battery charging losses:",
          round(results["charging_losses_kj"], 3), "kJ")

    print("Energy stored in battery:",
          round(results["battery_stored_kj"], 3), "kJ")

    print("\n--- Energy Conservation Check ---")

    print("Energy balance error:",
          round(results["balance_error_j"], 6), "J")

    if results["balance_passed"]:
        print("Energy balance: PASSED")
    else:
        print("Energy balance: NEEDS INVESTIGATION")

    if results["actual_battery_increase_kj"] is not None:

        print("\n--- Battery SOC Cross-check ---")

        print(
            "SOC-derived energy increase:",
            round(results["actual_battery_increase_kj"], 6),
            "kJ"
        )

        print(
            "Difference from calculated stored energy:",
            round(results["soc_energy_difference_kj"], 6),
            "kJ"
        )


# ==========================================
# 10. RUN ENERGY VALIDATION
# ==========================================

if __name__ == "__main__":

    results = validate_energy(
        filename="regenx_results.npz",
        battery_capacity_kwh=60
    )

    display_energy_audit(results)
