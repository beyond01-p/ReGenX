
# ReGenX - Battery Simulation

# Battery parameters

import matplotlib.pyplot as plt


# ==========================================
# 1. BATTERY SOC CALCULATION
# ==========================================

def calculate_battery_soc(
    recovered_energy_kj,
    battery_capacity_kwh=60,
    initial_soc=60,
    charging_efficiency=0.95
):

    # Validate input parameters
    if battery_capacity_kwh <= 0:
        raise ValueError("Battery capacity must be greater than zero.")

    if not 0 <= initial_soc <= 100:
        raise ValueError("Initial SOC must be between 0 and 100.")

    if recovered_energy_kj < 0:
        raise ValueError("Recovered energy cannot be negative.")

    if not 0 < charging_efficiency <= 1:
        raise ValueError("Charging efficiency must be between 0 and 1.")

    # Calculate energy received by the battery
    stored_energy_kj = (
        recovered_energy_kj * charging_efficiency
    )

    # Convert kJ into kWh
    stored_energy_kwh = stored_energy_kj / 3600

    # Calculate available battery capacity
    available_capacity_kwh = (
        battery_capacity_kwh * (100 - initial_soc) / 100
    )

    # Limit energy stored to available battery capacity
    actual_stored_energy_kwh = min(
        stored_energy_kwh,
        available_capacity_kwh
    )

    # Calculate energy that could not be stored
    unaccepted_energy_kwh = (
        stored_energy_kwh - actual_stored_energy_kwh
    )

    # Calculate SOC increase
    soc_increase = (
        actual_stored_energy_kwh / battery_capacity_kwh
    ) * 100

    # Calculate final SOC
    final_soc = initial_soc + soc_increase

    # Return all battery results
    return {
        "stored_energy_kwh": actual_stored_energy_kwh,
        "unaccepted_energy_kwh": unaccepted_energy_kwh,
        "soc_increase": soc_increase,
        "final_soc": final_soc
    }


# ==========================================
# 2. BATTERY SOC PLOTTING FUNCTION
# ==========================================

def plot_battery_soc(initial_soc, final_soc):

    plt.figure(figsize=(7, 5))

    plt.bar(
        ["Initial SOC", "Final SOC"],
        [initial_soc, final_soc]
    )

    plt.ylabel("Battery SOC (%)")
    plt.title("Battery State of Charge")

    plt.ylim(0, 100)
    plt.grid(axis="y")

    plt.show()


# ==========================================
# 3. TEST THE MODULE
# ==========================================

if __name__ == "__main__":

    results = calculate_battery_soc(
        recovered_energy_kj=83.95,
        battery_capacity_kwh=60,
        initial_soc=60,
        charging_efficiency=0.95
    )

    print("\nBATTERY SIMULATION RESULTS")
    print("--------------------------------")

    print("Initial Battery SOC: 60.00 %")

    print("Recovered Energy: 83.95 kJ")

    print(
        f"Energy Stored: "
        f"{results['stored_energy_kwh']:.6f} kWh"
    )

    print(
        f"Unaccepted Energy: "
        f"{results['unaccepted_energy_kwh']:.6f} kWh"
    )

    print(
        f"SOC Increase: "
        f"{results['soc_increase']:.6f} %"
    )

    print(
        f"Final Battery SOC: "
        f"{results['final_soc']:.6f} %"
    )

    plot_battery_soc(
        initial_soc=60,
        final_soc=results["final_soc"]
    )
