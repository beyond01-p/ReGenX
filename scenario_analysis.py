

import numpy as np
import matplotlib.pyplot as plt

from integrated_simulation import simulate_integrated


# ==========================================
# 1. SCENARIO SIMULATION FUNCTION
# ==========================================

def run_scenario_analysis(
    mass=1500,
    initial_speed_kmh=60,
    initial_soc=60,
    battery_capacity=60,
    max_charge_power=20000,
    max_deceleration_values=None
):

    if max_deceleration_values is None:
        max_deceleration_values = {
            "Gentle Braking": 1.5,
            "Normal Braking": 3.0,
            "Emergency Braking": 5.0
        }

    if not max_deceleration_values:
        raise ValueError("At least one braking scenario is required.")

    results = {}

    # ==========================================
    # 2. RUN EACH BRAKING SCENARIO
    # ==========================================

    for name, deceleration in max_deceleration_values.items():

        if deceleration <= 0:
            raise ValueError(
                f"Deceleration for {name} must be positive."
            )

        simulation = simulate_integrated(
            mass=mass,
            initial_speed_kmh=initial_speed_kmh,
            initial_soc=initial_soc,
            battery_capacity=battery_capacity,
            max_charge_power=max_charge_power,
            max_deceleration=deceleration
        )

        # Find when the vehicle comes to a stop
        stopped_indices = np.where(
            simulation["velocity"] <= 0.01
        )[0]

        if len(stopped_indices) > 0:
            stopping_time = simulation["time"][stopped_indices[0]]
        else:
            stopping_time = None

        results[name] = {
            "time": simulation["time"],
            "velocity": simulation["velocity"],
            "velocity_kmh": simulation["velocity_kmh"],
            "regen_force": simulation["regen_force"],
            "friction_force": simulation["friction_force"],
            "regen_power": simulation["regen_power"],
            "soc": simulation["soc"],
            "energy": simulation["total_recovered_energy_kj"],
            "stopping_time": stopping_time,
            "final_soc": simulation["final_soc"],
            "max_regen_force": simulation["max_regen_force"],
            "unmet_braking_force": simulation["unmet_braking_force"]
        }

    return results


# ==========================================
# 3. DISPLAY SCENARIO COMPARISON
# ==========================================

def display_scenario_results(results):

    print("\n========== ReGenX SCENARIO ANALYSIS ==========")

    for name, result in results.items():

        print("\n", name)

        print(
            "Recovered energy:",
            round(result["energy"], 3), "kJ"
        )

        print(
            "Stopping time:",
            round(result["stopping_time"], 2)
            if result["stopping_time"] is not None
            else "Not stopped",
            "seconds"
        )

        print(
            "Final battery SOC:",
            round(result["final_soc"], 6), "%"
        )

        print(
            "Maximum unmet braking force:",
            round(np.max(result["unmet_braking_force"]), 2), "N"
        )


# ==========================================
# 4. PLOT VEHICLE SPEED COMPARISON
# ==========================================

def plot_speed_comparison(results):

    plt.figure(figsize=(10, 6))

    for name, result in results.items():

        plt.plot(
            result["time"],
            result["velocity_kmh"],
            label=name
        )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Vehicle Speed (km/h)")
    plt.title("ReGenX - Braking Scenario Comparison")

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


# ==========================================
# 5. PLOT ENERGY RECOVERY COMPARISON
# ==========================================

def plot_energy_comparison(results):

    names = list(results.keys())

    energies = [
        results[name]["energy"]
        for name in names
    ]

    plt.figure(figsize=(9, 5))

    plt.bar(names, energies)

    plt.xlabel("Braking Scenario")
    plt.ylabel("Recovered Electrical Energy (kJ)")
    plt.title("Energy Recovery Under Different Braking Conditions")

    plt.grid(axis="y")
    plt.tight_layout()
    plt.show()


# ==========================================
# 6. PLOT REGENERATIVE FORCE COMPARISON
# ==========================================

def plot_regen_force_comparison(results):

    plt.figure(figsize=(10, 6))

    for name, result in results.items():

        plt.plot(
            result["time"],
            result["regen_force"],
            label=name
        )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Regenerative Braking Force (N)")
    plt.title("Regenerative Braking Force Comparison")

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()


# ==========================================
# 7. RUN DEFAULT SCENARIO ANALYSIS
# ==========================================

if __name__ == "__main__":

    results = run_scenario_analysis()

    display_scenario_results(results)

    plot_speed_comparison(results)

    plot_energy_comparison(results)

    plot_regen_force_comparison(results)
