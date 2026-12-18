

import numpy as np
import matplotlib.pyplot as plt

from integrated_simulation import simulate_integrated


# ==========================================
# 1. SOC ANALYSIS FUNCTION
# ==========================================

def run_soc_analysis(
    battery_levels=None,
    mass=1500,
    initial_speed_kmh=60,
    battery_capacity=60,
    target_deceleration=3.0,
    max_charge_power=20000
):

    if battery_levels is None:
        battery_levels = [20, 60, 80, 95]

    if not battery_levels:
        raise ValueError("At least one battery SOC level is required.")

    results = {}

    # ==========================================
    # 2. RUN SIMULATION FOR EACH SOC LEVEL
    # ==========================================

    for level in battery_levels:

        if not 0 <= level <= 100:
            raise ValueError("Initial SOC must be between 0 and 100.")

        simulation = simulate_integrated(
            mass=mass,
            initial_speed_kmh=initial_speed_kmh,
            initial_soc=level,
            battery_capacity=battery_capacity,
            max_charge_power=max_charge_power,
            max_deceleration=target_deceleration
        )

        # ======================================
        # 3. CALCULATE FRICTION BRAKING ENERGY
        # ======================================

        time = simulation["time"]
        velocity = simulation["velocity"]
        friction_force = simulation["friction_force"]

        dt = np.diff(time)

        average_velocity = (
            velocity[:-1] + velocity[1:]
        ) / 2

        friction_energy = np.sum(
            friction_force[:-1] *
            average_velocity *
            dt
        ) / 1000

        # ======================================
        # 4. STORE RESULTS
        # ======================================

        results[level] = {
            "time": time,
            "velocity": velocity,
            "soc": simulation["soc"],
            "regen_force": simulation["regen_force"],
            "friction_force": friction_force,
            "regen_power": simulation["regen_power"],
            "energy": simulation["total_recovered_energy_kj"],
            "friction_energy": friction_energy,
            "final_soc": simulation["final_soc"]
        }

    return results


# ==========================================
# 5. DISPLAY SOC COMPARISON
# ==========================================

def display_soc_results(results):

    print("\n========== ReGenX SOC ANALYSIS ==========")

    for level, result in results.items():

        print("\nInitial Battery SOC:", level, "%")

        print(
            "Recovered electrical energy:",
            round(result["energy"], 3), "kJ"
        )

        print(
            "Friction braking energy:",
            round(result["friction_energy"], 3), "kJ"
        )

        print(
            "Final battery SOC:",
            round(result["final_soc"], 6), "%"
        )


# ==========================================
# 6. REGENERATIVE FORCE COMPARISON
# ==========================================

def plot_regen_force_comparison(results):

    plt.figure(figsize=(10, 6))

    for level, result in results.items():

        plt.plot(
            result["time"],
            result["regen_force"],
            label=f"Initial SOC: {level}%"
        )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Regenerative Force (N)")
    plt.title("Regenerative Braking at Different Battery SOC Levels")

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


# ==========================================
# 7. ENERGY RECOVERY COMPARISON
# ==========================================

def plot_energy_comparison(results):

    levels = list(results.keys())

    energies = [
        results[level]["energy"]
        for level in levels
    ]

    plt.figure(figsize=(9, 5))

    plt.bar(
        [f"{level}%" for level in levels],
        energies
    )

    plt.xlabel("Initial Battery SOC")
    plt.ylabel("Recovered Electrical Energy (kJ)")
    plt.title("Energy Recovery vs Battery SOC")

    plt.grid(axis="y")
    plt.tight_layout()
    plt.show()


# ==========================================
# 8. FRICTION ENERGY COMPARISON
# ==========================================

def plot_friction_energy_comparison(results):

    levels = list(results.keys())

    friction_energies = [
        results[level]["friction_energy"]
        for level in levels
    ]

    plt.figure(figsize=(9, 5))

    plt.bar(
        [f"{level}%" for level in levels],
        friction_energies
    )

    plt.xlabel("Initial Battery SOC")
    plt.ylabel("Friction Braking Energy (kJ)")
    plt.title("Friction Energy vs Battery SOC")

    plt.grid(axis="y")
    plt.tight_layout()
    plt.show()


# ==========================================
# 9. BATTERY SOC COMPARISON
# ==========================================

def plot_soc_comparison(results):

    plt.figure(figsize=(10, 6))

    for level, result in results.items():

        plt.plot(
            result["time"],
            result["soc"],
            label=f"Initial SOC: {level}%"
        )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Battery SOC (%)")
    plt.title("Battery Charging Under Different Initial SOC Conditions")

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


# ==========================================
# 10. RUN DEFAULT SOC ANALYSIS
# ==========================================

if __name__ == "__main__":

    results = run_soc_analysis()

    display_soc_results(results)

    plot_regen_force_comparison(results)

    plot_energy_comparison(results)

    plot_friction_energy_comparison(results)

    plot_soc_comparison(results)
