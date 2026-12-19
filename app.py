

import io

import io
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from integrated_simulation import simulate_integrated, save_simulation_data
from scenario_analysis import run_scenario_analysis
from soc_analysis import run_soc_analysis
from regenx_pid_integration import simulate_regenx_pid
from energy_validation import validate_energy


# ============================================================
# PAGE SETUP
# ============================================================

st.set_page_config(
    page_title="ReGenX | EV Regenerative Braking",
    page_icon=None,
    layout="wide",
)

st.title("ReGenX")
st.subheader("EV Regenerative Braking Simulation")

st.write(
    "A simulation tool for studying regenerative braking, friction brake blending, "
    "battery charging, braking scenarios, and PID control."
)

st.caption(
    "Engineering demonstration model. Results are simulated, not measured from a physical vehicle."
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def make_chart(x, series, title, x_label, y_label):
    fig, ax = plt.subplots(figsize=(9, 4))

    for y, label, style in series:
        ax.plot(x, y, label=label, linewidth=2, linestyle=style)

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    return fig


def show_chart(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def stopping_distance(time, velocity):
    return float(np.trapezoid(velocity, time))


def build_conventional_reference(results, mass, initial_speed_kmh):
    """Friction only reference using the same requested deceleration profile."""

    t = np.asarray(results["time"])
    requested = np.asarray(results["requested_deceleration"])

    v = np.zeros_like(t, dtype=float)
    v[0] = initial_speed_kmh / 3.6

    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        decel = max(0.0, 0.5 * (requested[i] + requested[i + 1]))
        v[i + 1] = max(0.0, v[i] - decel * dt)

    stopped = np.where(v <= 1e-5)[0]
    stop_time = float(t[stopped[0]]) if len(stopped) else None

    return {
        "time": t,
        "velocity": v,
        "velocity_kmh": v * 3.6,
        "stopping_time": stop_time,
        "stopping_distance": stopping_distance(t, v),
        "kinetic_energy_lost_kj": (
            0.5 * mass *
            ((initial_speed_kmh / 3.6) ** 2 - v[-1] ** 2) / 1000
        ),
    }


def results_to_csv(results):
    frame = pd.DataFrame({
        "time_s": results["time"],
        "velocity_mps": results["velocity"],
        "velocity_kmh": results["velocity_kmh"],
        "requested_deceleration_mps2": results["requested_deceleration"],
        "actual_deceleration_mps2": results["actual_deceleration"],
        "required_braking_force_N": results["required_force"],
        "regenerative_force_N": results["regen_force"],
        "friction_force_N": results["friction_force"],
        "unmet_braking_force_N": results["unmet_braking_force"],
        "regenerative_power_W": results["regen_power"],
        "battery_SOC_percent": results["soc"],
        "motor_speed_rpm": results["motor_rpm"],
    })

    return frame.to_csv(index=False).encode("utf-8")


# ============================================================
# MAIN-PAGE SIMULATION INPUTS
# ============================================================

st.divider()
st.header("Vehicle and Energy System Configuration")
st.write(
    "Adjust the vehicle, motor, and battery parameters below. "
    "All configuration values are displayed on the main dashboard."
)

with st.form("regenx_input_form"):
    vehicle_col, motor_col, battery_col = st.columns(3)

    with vehicle_col:
        st.subheader("Vehicle Parameters")
        mass = st.number_input(
            "Vehicle mass (kg)", min_value=500.0, max_value=5000.0,
            value=1800.0, step=50.0
        )
        initial_speed = st.number_input(
            "Initial speed (km/h)", min_value=1.0, max_value=200.0,
            value=80.0, step=5.0
        )
        deceleration = st.number_input(
            "Desired peak deceleration (m/s²)", min_value=0.1,
            max_value=8.0, value=3.0, step=0.1
        )
        max_friction_force = st.number_input(
            "Maximum friction braking force (N)", min_value=0.0,
            max_value=50000.0, value=10000.0, step=500.0
        )

    with motor_col:
        st.subheader("Motor and Drivetrain")
        wheel_radius = st.number_input(
            "Wheel radius (m)", min_value=0.1, max_value=1.0,
            value=0.30, step=0.01, format="%.2f"
        )
        gear_ratio = st.number_input(
            "Gear ratio", min_value=1.0, max_value=20.0,
            value=8.0, step=0.5
        )
        motor_torque = st.number_input(
            "Motor torque (Nm)", min_value=1.0, max_value=1000.0,
            value=80.0, step=5.0
        )
        drivetrain_efficiency = st.slider(
            "Drivetrain efficiency", min_value=0.50, max_value=1.00,
            value=0.90, step=0.01
        )
        motor_efficiency = st.slider(
            "Motor efficiency", min_value=0.50, max_value=1.00,
            value=0.85, step=0.01
        )

    with battery_col:
        st.subheader("Battery Parameters")
        battery_capacity = st.number_input(
            "Battery capacity (kWh)", min_value=5.0, max_value=200.0,
            value=60.0, step=5.0
        )
        initial_soc = st.number_input(
            "Initial battery SOC (%)", min_value=0.0, max_value=100.0,
            value=60.0, step=1.0
        )
        max_charge_power_kw = st.number_input(
            "Maximum charging power (kW)", min_value=0.0,
            max_value=200.0, value=20.0, step=1.0
        )
        charging_efficiency = st.slider(
            "Battery charging efficiency", min_value=0.50,
            max_value=1.00, value=0.95, step=0.01
        )

    run_main = st.form_submit_button(
        "Run ReGenX Simulation",
        type="primary",
        use_container_width=True
    )


# ============================================================
# MAIN SIMULATION
# ============================================================

if run_main:

    try:

        with st.spinner("Running the integrated vehicle and battery simulation..."):

            main_results = simulate_integrated(
                mass=mass,
                initial_speed_kmh=initial_speed,
                wheel_radius=wheel_radius,
                gear_ratio=gear_ratio,
                motor_torque=motor_torque,
                drivetrain_efficiency=drivetrain_efficiency,
                motor_efficiency=motor_efficiency,
                battery_capacity=battery_capacity,
                initial_soc=initial_soc,
                max_charge_power=max_charge_power_kw * 1000,
                charging_efficiency=charging_efficiency,
                max_friction_force=max_friction_force,
                max_deceleration=deceleration,
            )

            st.session_state["regenx_main_results"] = main_results

            st.session_state["regenx_parameters"] = {
                "mass": mass,
                "initial_speed": initial_speed,
                "deceleration": deceleration,
                "wheel_radius": wheel_radius,
                "gear_ratio": gear_ratio,
                "motor_torque": motor_torque,
                "max_friction_force": max_friction_force,
                "battery_capacity": battery_capacity,
                "initial_soc": initial_soc,
                "max_charge_power_kw": max_charge_power_kw,
                "drivetrain_efficiency": drivetrain_efficiency,
                "motor_efficiency": motor_efficiency,
                "charging_efficiency": charging_efficiency,
            }

    except Exception as exc:
        st.markdown(f"Could not run the main simulation: {exc}")


# ============================================================
# CHECK IF SIMULATION HAS BEEN RUN
# ============================================================

if "regenx_main_results" not in st.session_state:

    st.markdown(
        "Set the parameters above, then select **Run ReGenX Simulation**."
    )

    st.markdown(
        """
        **Dashboard sections**

        - Main regenerative braking simulation
        - Conventional and regenerative braking comparison
        - Gentle, normal, and emergency braking scenarios
        - Battery comparison at different starting charge levels
        - PID braking control analysis
        - Energy balance audit and CSV export
        """
    )

    st.stop()


# ============================================================
# LOAD LAST SIMULATION RESULTS
# ============================================================

r = st.session_state["regenx_main_results"]
p = st.session_state["regenx_parameters"]

t = np.asarray(r["time"])
v = np.asarray(r["velocity"])
v_kmh = np.asarray(r["velocity_kmh"])
soc = np.asarray(r["soc"])

regen_energy_kj = float(r["total_recovered_energy_kj"])

stored_energy_kj = max(
    0.0,
    (float(r["final_soc"]) - p["initial_soc"])
    / 100 * p["battery_capacity"] * 3600
)

charging_loss_kj = max(
    0.0,
    regen_energy_kj - stored_energy_kj
)

stop_time = r.get("stopping_time")
stop_distance = stopping_distance(t, v)

conventional = build_conventional_reference(
    r,
    p["mass"],
    p["initial_speed"]
)


# ============================================================
# TOP-LEVEL METRICS
# ============================================================

st.divider()
st.header("Main Simulation Results")

m1, m2, m3, m4 = st.columns(4)

m1.metric("Initial speed", f"{p['initial_speed']:.1f} km/h")
m2.metric("Final speed", f"{v_kmh[-1]:.2f} km/h")

m3.metric(
    "Stopping time",
    f"{stop_time:.2f} s" if stop_time is not None else "Not reached"
)

m4.metric("Stopping distance", f"{stop_distance:.2f} m")

m5, m6, m7, m8 = st.columns(4)

m5.metric("Recovered electrical energy", f"{regen_energy_kj:.2f} kJ")
m6.metric("Energy stored (SOC estimate)", f"{stored_energy_kj:.2f} kJ")
m7.metric("Final battery SOC", f"{r['final_soc']:.4f}%")
m8.metric("Maximum regenerative force", f"{r['max_regen_force']:.1f} N")


if stop_time is None:
    st.markdown(
        "The vehicle did not reach zero speed within the simulated time."
    )

if np.max(r["unmet_braking_force"]) > 1e-6:

    st.markdown(
        f"Some braking demand could not be supplied. "
        f"Maximum unmet braking force: "
        f"{np.max(r['unmet_braking_force']):.1f} N."
    )

else:
    st.markdown(
        "The model supplied the requested braking force "
        "throughout the simulated braking event."
    )


with st.expander("Energy recovery breakdown"):

    a, b, c = st.columns(3)

    a.metric("Electrical energy recovered", f"{regen_energy_kj:.2f} kJ")
    b.metric("Estimated energy stored", f"{stored_energy_kj:.2f} kJ")
    c.metric("Estimated charging loss", f"{charging_loss_kj:.2f} kJ")

    st.caption(
        "Stored energy is estimated from the change in displayed SOC "
        "multiplied by battery capacity. The model uses a simplified "
        "battery charging limit and does not model individual battery cells."
    )


# ============================================================
# DASHBOARD TABS
# ============================================================

tabs = st.tabs([
    "Main Visualizations",
    "Braking Comparison",
    "Scenario Analysis",
    "Battery SOC Analysis",
    "PID Control",
    "Energy Audit & Export",
    "Model Notes",
])
# ============================================================
# TAB 1  MAIN VISUALIZATIONS
# ============================================================

with tabs[0]:

    st.subheader("Integrated braking behaviour")

    col_a, col_b = st.columns(2)

    with col_a:

        fig = make_chart(
            t,
            [
                (r["regen_force"], "Regenerative braking", "-"),
                (r["friction_force"], "Friction braking", "-"),
                (r["required_force"], "Required braking force", "--"),
            ],
            "Intelligent Brake Blending",
            "Time (s)",
            "Braking force (N)",
        )

        show_chart(fig)

    with col_b:

        fig = make_chart(
            t,
            [(v_kmh, "Vehicle speed", "-")],
            "Vehicle Speed During Braking",
            "Time (s)",
            "Speed (km/h)",
        )

        show_chart(fig)

    col_c, col_d = st.columns(2)

    with col_c:

        fig = make_chart(
            t,
            [(soc, "Battery SOC", "-")],
            "Battery State of Charge",
            "Time (s)",
            "SOC (%)",
        )

        ax = fig.axes[0]
        ax.set_ylim(0, 100)

        show_chart(fig)

    with col_d:

        fig = make_chart(
            t,
            [
                (
                    np.asarray(r["regen_power"]) / 1000,
                    "Regenerative power",
                    "-"
                )
            ],
            "Electrical Power Generated",
            "Time (s)",
            "Power (kW)",
        )

        show_chart(fig)

    col_e, col_f = st.columns(2)

    with col_e:

        fig = make_chart(
            t,
            [
                (
                    r["unmet_braking_force"],
                    "Unmet braking force",
                    "-"
                )
            ],
            "Unmet Braking Demand",
            "Time (s)",
            "Force (N)",
        )

        show_chart(fig)

    with col_f:

        fig = make_chart(
            t,
            [
                (
                    r["actual_deceleration"],
                    "Actual deceleration",
                    "-"
                ),
                (
                    r["requested_deceleration"],
                    "Requested deceleration",
                    "--"
                ),
            ],
            "Requested vs Actual Deceleration",
            "Time (s)",
            "Deceleration (m/s²)",
        )

        show_chart(fig)


# ============================================================
# TAB 2  CONVENTIONAL VS REGENERATIVE BRAKING
# ============================================================

with tabs[1]:

    st.subheader(
        "Conventional braking vs regenerative braking"
    )

    st.write(
        "The conventional reference uses the same requested deceleration profile. "
        "It assumes braking energy is dissipated through friction brakes and that "
        "no electrical energy is recovered. This is a profile comparison, not a "
        "separately validated hydraulic brake model."
    )

    regen_stop_distance = stop_distance

    conventional_stop_distance = conventional["stopping_distance"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Regenerative energy recovered",
        f"{regen_energy_kj:.2f} kJ"
    )

    c2.metric(
        "Conventional energy recovered",
        "0.00 kJ"
    )

    c3.metric(
        "Regenerative final SOC",
        f"{r['final_soc']:.4f}%"
    )

    fig = make_chart(
        t,
        [
            (
                v_kmh,
                "Regenerative braking model",
                "-"
            ),
            (
                conventional["velocity_kmh"],
                "Conventional friction only reference",
                "--"
            ),
        ],
        "Vehicle Speed: Braking Strategy Comparison",
        "Time (s)",
        "Speed (km/h)",
    )

    show_chart(fig)

    comparison = pd.DataFrame([
        {
            "Metric": "Stopping distance",
            "Regenerative model": f"{regen_stop_distance:.2f} m",
            "Conventional reference": (
                f"{conventional_stop_distance:.2f} m"
            ),
        },
        {
            "Metric": "Stopping time",
            "Regenerative model": (
                f"{stop_time:.2f} s"
                if stop_time is not None
                else "Not reached"
            ),
            "Conventional reference": (
                f"{conventional['stopping_time']:.2f} s"
                if conventional["stopping_time"] is not None
                else "Not reached"
            ),
        },
        {
            "Metric": "Electrical energy recovered",
            "Regenerative model": f"{regen_energy_kj:.2f} kJ",
            "Conventional reference": "0.00 kJ",
        },
    ])

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# TAB 3  SCENARIO ANALYSIS
# ============================================================

with tabs[2]:

    st.subheader(
        "Gentle, normal, and emergency braking"
    )

    st.write(
        "Each scenario is evaluated using the project's "
        "run_scenario_analysis() function."
    )

    if st.button(
        "Run braking scenario analysis",
        key="run_scenarios"
    ):

        try:

            with st.spinner(
                "Evaluating braking scenarios..."
            ):

                scenario_results = run_scenario_analysis(
                    mass=p["mass"],
                    initial_speed_kmh=p["initial_speed"],
                    initial_soc=p["initial_soc"],
                    battery_capacity=p["battery_capacity"],
                    max_charge_power=(
                        p["max_charge_power_kw"] * 1000
                    ),
                    max_deceleration_values={
                        "Gentle Braking": 1.5,
                        "Normal Braking": p["deceleration"],
                        "Emergency Braking": 5.0,
                    },
                )

                st.session_state[
                    "regenx_scenarios"
                ] = scenario_results

        except Exception as exc:

            st.markdown(
                f"Scenario analysis failed: {exc}"
            )

    if "regenx_scenarios" in st.session_state:

        sr = st.session_state["regenx_scenarios"]

        rows = []

        for name, item in sr.items():

            rows.append({
                "Scenario": name,

                "Recovered energy (kJ)": round(
                    float(item["energy"]), 3
                ),

                "Stopping time (s)": (
                    round(float(item["stopping_time"]), 3)
                    if item["stopping_time"] is not None
                    else "Not reached"
                ),

                "Final SOC (%)": round(
                    float(item["final_soc"]), 5
                ),

                "Peak unmet force (N)": round(
                    float(
                        np.max(item["unmet_braking_force"])
                    ),
                    2
                ),
            })

        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True
        )

        # Vehicle speed comparison

        fig, ax = plt.subplots(figsize=(9, 4))

        for name, item in sr.items():

            ax.plot(
                item["time"],
                item["velocity_kmh"],
                linewidth=2,
                label=name
            )

        ax.set_title(
            "Vehicle Speed Under Different Braking Scenarios"
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Speed (km/h)")

        ax.grid(True, alpha=0.3)
        ax.legend()

        show_chart(fig)

        # Energy recovery comparison

        fig, ax = plt.subplots(figsize=(9, 4))

        ax.bar(
            list(sr.keys()),
            [
                item["energy"]
                for item in sr.values()
            ]
        )

        ax.set_title(
            "Recovered Electrical Energy by Scenario"
        )

        ax.set_xlabel("Scenario")
        ax.set_ylabel("Recovered energy (kJ)")

        ax.grid(axis="y", alpha=0.3)

        show_chart(fig)

    else:

        st.markdown(
            "Select Run braking scenario analysis "
            "to compare the three braking cases."
        )


# ============================================================
# TAB 4  BATTERY SOC ANALYSIS
# ============================================================

with tabs[3]:

    st.subheader(
        "Effect of initial battery charge on energy recovery"
    )

    st.write(
        "The project's SOC analysis is used to compare "
        "the same braking event at different starting "
        "battery charge levels."
    )

    if st.button(
        "Run battery SOC analysis",
        key="run_soc"
    ):

        try:

            with st.spinner(
                "Evaluating battery SOC conditions..."
            ):

                soc_results = run_soc_analysis(
                    battery_levels=[20, 60, 80, 95],
                    mass=p["mass"],
                    initial_speed_kmh=p["initial_speed"],
                    battery_capacity=p["battery_capacity"],
                    target_deceleration=p["deceleration"],
                    max_charge_power=(
                        p["max_charge_power_kw"] * 1000
                    ),
                )

                st.session_state[
                    "regenx_soc_analysis"
                ] = soc_results

        except Exception as exc:

            st.markdown(
                f"Battery SOC analysis failed: {exc}"
            )

    if "regenx_soc_analysis" in st.session_state:

        sr = st.session_state["regenx_soc_analysis"]

        soc_rows = []

        for level, item in sr.items():

            soc_rows.append({
                "Initial SOC (%)": level,

                "Recovered electrical energy (kJ)": round(
                    float(item["energy"]), 3
                ),

                "Friction braking energy (kJ)": round(
                    float(item["friction_energy"]), 3
                ),

                "Final SOC (%)": round(
                    float(item["final_soc"]), 5
                ),
            })

        st.dataframe(
            pd.DataFrame(soc_rows),
            use_container_width=True,
            hide_index=True
        )

        # SOC curves

        fig, ax = plt.subplots(figsize=(9, 4))

        for level, item in sr.items():

            ax.plot(
                item["time"],
                item["soc"],
                linewidth=2,
                label=f"Initial SOC {level}%"
            )

        ax.set_title(
            "Battery SOC Curves at Different Starting SOC Levels"
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("SOC (%)")

        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3)
        ax.legend()

        show_chart(fig)

        # Energy recovery comparison

        fig, ax = plt.subplots(figsize=(9, 4))

        levels = list(sr.keys())

        ax.bar(
            [f"{level}%" for level in levels],
            [
                sr[level]["energy"]
                for level in levels
            ]
        )

        ax.set_title(
            "Energy Recovery vs Initial Battery SOC"
        )

        ax.set_xlabel("Initial battery SOC")
        ax.set_ylabel("Recovered electrical energy (kJ)")

        ax.grid(axis="y", alpha=0.3)

        show_chart(fig)

    else:

        st.markdown(
            "Select Run battery SOC analysis "
            "to compare different starting charge levels."
        )
        # ============================================================
# TAB 5  PID CONTROL
# ============================================================

with tabs[4]:

    st.subheader(
        "PID braking and regenerative brake blending"
    )

    st.write(
        "This tab uses a separate PID simulation. Its control response is "
        "not part of the main braking simulation."
    )

    with st.form("pid_parameters"):

        pid_col1, pid_col2, pid_col3 = st.columns(3)

        with pid_col1:

            kp = st.number_input(
                "Kp",
                min_value=0.0,
                value=1200.0,
                step=100.0
            )

            ki = st.number_input(
                "Ki",
                min_value=0.0,
                value=800.0,
                step=100.0
            )

        with pid_col2:

            kd = st.number_input(
                "Kd",
                min_value=0.0,
                value=100.0,
                step=10.0
            )

            actuator_tau = st.number_input(
                "Actuator time constant (s)",
                min_value=0.01,
                value=0.25,
                step=0.05
            )

        with pid_col3:

            pid_dt = st.number_input(
                "PID time step (s)",
                min_value=0.001,
                value=0.01,
                step=0.005,
                format="%.3f"
            )

            pid_duration = st.number_input(
                "PID simulation duration (s)",
                min_value=1.0,
                value=10.0,
                step=1.0
            )

        run_pid = st.form_submit_button(
            "Run PID braking simulation",
            type="primary"
        )

    if run_pid:

        try:

            with st.spinner(
                "Running PID controller simulation..."
            ):

                pid_results = simulate_regenx_pid(
                    mass=p["mass"],
                    initial_speed_kmh=p["initial_speed"],
                    wheel_radius=p["wheel_radius"],
                    gear_ratio=p["gear_ratio"],
                    motor_torque=p["motor_torque"],
                    drivetrain_efficiency=p["drivetrain_efficiency"],
                    motor_efficiency=p["motor_efficiency"],
                    max_friction_force=p["max_friction_force"],
                    battery_capacity_kwh=p["battery_capacity"],
                    initial_soc=p["initial_soc"],
                    max_battery_charge_power=(
                        p["max_charge_power_kw"] * 1000
                    ),
                    charging_efficiency=p["charging_efficiency"],
                    desired_deceleration=p["deceleration"],
                    dt=pid_dt,
                    simulation_time=pid_duration,
                    actuator_time_constant=actuator_tau,
                    Kp=kp,
                    Ki=ki,
                    Kd=kd,
                )

                st.session_state[
                    "regenx_pid_results"
                ] = pid_results

        except Exception as exc:

            st.markdown(
                f"PID simulation failed: {exc}"
            )

    if "regenx_pid_results" in st.session_state:

        pr = st.session_state["regenx_pid_results"]

        pc1, pc2, pc3, pc4 = st.columns(4)

        pc1.metric(
            "Final speed",
            f"{pr['final_speed_kmh']:.2f} km/h"
        )

        pc2.metric(
            "Recovered energy",
            f"{pr['recovered_energy_kj']:.2f} kJ"
        )

        pc3.metric(
            "Final SOC",
            f"{pr['final_soc']:.4f}%"
        )

        pc4.metric(
            "Max unmet braking force",
            f"{np.max(pr['unmet_braking_force']):.1f} N"
        )

        # Deceleration tracking

        fig = make_chart(
            pr["time"],
            [
                (
                    pr["desired_deceleration"],
                    "Desired deceleration",
                    "--"
                ),
                (
                    pr["actual_deceleration"],
                    "Actual deceleration",
                    "-"
                ),
            ],
            "PID Deceleration Tracking",
            "Time (s)",
            "Deceleration (m/s²)",
        )

        show_chart(fig)

        # Brake blending

        fig = make_chart(
            pr["time"],
            [
                (
                    pr["commanded_force"],
                    "PID commanded force",
                    "--"
                ),
                (
                    pr["regen_force"],
                    "Regenerative force",
                    "-"
                ),
                (
                    pr["friction_force"],
                    "Friction force",
                    "-"
                ),
            ],
            "PID Brake Blending",
            "Time (s)",
            "Force (N)",
        )

        show_chart(fig)

        # Tracking error

        fig = make_chart(
            pr["time"],
            [
                (
                    pr["tracking_error"],
                    "Tracking error",
                    "-"
                )
            ],
            "PID Tracking Error",
            "Time (s)",
            "Error (m/s²)",
        )

        show_chart(fig)

        # Battery SOC

        fig = make_chart(
            pr["time"],
            [
                (
                    pr["soc"],
                    "Battery SOC",
                    "-"
                )
            ],
            "PID Battery SOC",
            "Time (s)",
            "SOC (%)",
        )

        fig.axes[0].set_ylim(0, 100)

        show_chart(fig)

    else:

        st.markdown(
            "Set the PID parameters and run the controller "
            "simulation to view its response."
        )


# ============================================================
# TAB 6  ENERGY AUDIT AND CSV EXPORT
# ============================================================

with tabs[5]:

    st.subheader("Energy balance validation")

    st.write(
        "The audit compares the change in vehicle kinetic energy with "
        "the calculated regenerative and friction braking work. It also "
        "compares estimated battery energy with the increase in state of charge."
    )

    if st.button(
        "Run energy audit",
        key="run_energy_audit"
    ):

        try:

            with tempfile.TemporaryDirectory() as temp_dir:

                npz_path = str(
                    Path(temp_dir) / "regenx_audit_data.npz"
                )

                np.savez(
                    npz_path,
                    time=r["time"],
                    velocity=r["velocity"],
                    regen_force=r["regen_force"],
                    friction_force=r["friction_force"],
                    regen_power=r["regen_power"],
                    soc=r["soc"],
                    mass=r["mass"],
                    charging_efficiency=r["charging_efficiency"],
                    drivetrain_efficiency=r["drivetrain_efficiency"],
                    motor_efficiency=r["motor_efficiency"],
                )

                audit = validate_energy(
                    filename=npz_path,
                    battery_capacity_kwh=p["battery_capacity"],
                )

                st.session_state[
                    "regenx_energy_audit"
                ] = audit

        except Exception as exc:

            st.markdown(
                f"Energy audit failed: {exc}"
            )

    if "regenx_energy_audit" in st.session_state:

        audit = st.session_state["regenx_energy_audit"]

        e1, e2, e3 = st.columns(3)

        e1.metric(
            "Kinetic energy lost",
            f"{audit['energy_lost_kj']:.2f} kJ"
        )

        e2.metric(
            "Total braking work",
            f"{audit['total_braking_work_kj']:.2f} kJ"
        )

        e3.metric(
            "Energy balance error",
            f"{audit['balance_error_j']:.2f} J"
        )

        if audit["balance_passed"]:

            st.markdown(
                "The energy balance is within the "
                "validation function's 100 J tolerance."
            )

        else:

            st.markdown(
                "The energy balance is outside the validation "
                "function's 100 J tolerance. Review the simplified "
                "model assumptions and numerical energy terms."
            )

        audit_table = pd.DataFrame(
            [
                (
                    "Initial kinetic energy",
                    audit["initial_ke_kj"],
                    "kJ"
                ),
                (
                    "Final kinetic energy",
                    audit["final_ke_kj"],
                    "kJ"
                ),
                (
                    "Kinetic energy lost",
                    audit["energy_lost_kj"],
                    "kJ"
                ),
                (
                    "Regenerative mechanical energy",
                    audit["regen_mechanical_kj"],
                    "kJ"
                ),
                (
                    "Friction braking energy",
                    audit["friction_mechanical_kj"],
                    "kJ"
                ),
                (
                    "Total braking work",
                    audit["total_braking_work_kj"],
                    "kJ"
                ),
                (
                    "Electrical energy recovered",
                    audit["regen_electrical_kj"],
                    "kJ"
                ),
                (
                    "Conversion losses",
                    audit["conversion_losses_kj"],
                    "kJ"
                ),
                (
                    "Charging losses",
                    audit["charging_losses_kj"],
                    "kJ"
                ),
                (
                    "Calculated battery stored energy",
                    audit["battery_stored_kj"],
                    "kJ"
                ),
                (
                    "Battery increase from SOC",
                    audit["actual_battery_increase_kj"],
                    "kJ"
                ),
                (
                    "SOC energy difference",
                    audit["soc_energy_difference_kj"],
                    "kJ"
                ),
            ],
            columns=[
                "Energy quantity",
                "Value",
                "Unit"
            ]
        )

        st.dataframe(
            audit_table,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.markdown(
            "Select Run energy audit to calculate the energy balance."
        )

    st.divider()

    st.subheader("Download simulation data")

    st.write(
        "Export the current main simulation time series as a CSV file."
    )

    st.download_button(
        "Download simulation data (CSV)",
        data=results_to_csv(r),
        file_name="regenx_simulation_results.csv",
        mime="text/csv",
        use_container_width=False,
    )


# ============================================================
# TAB 7  MODEL NOTES
# ============================================================

with tabs[6]:

    st.subheader(
        "Model scope, assumptions, and limitations"
    )

    st.markdown(
        """
        **What the current software model represents**

        - Longitudinal vehicle speed change during a braking event.
        - A requested deceleration profile with gradual increase, steady, and gradual decrease phases.
        - Regenerative braking limited by motor torque, drivetrain settings, and battery charge acceptance.
        - Friction braking supplying the remaining demand, subject to the configured force limit.
        - Battery state of charge increase based on estimated recovered energy and charging efficiency.
        - A separate PID braking control simulation.

        **Simplifications to disclose in a project demonstration**

        - No physical vehicle, motor, inverter, battery pack, or brake hardware is connected.
        - Road slope, aerodynamic drag, rolling resistance, tyre grip, wheel slip, and detailed ABS behaviour are not modelled.
        - Battery charge acceptance uses a simplified power limit that depends on state of charge. It is not an electrochemical battery model.
        - Motor and drivetrain efficiencies are treated as fixed values.
        - Thermal limits, reduced regenerative braking at high temperatures, and real controller delays are not fully modelled.
        - PID results are produced by a separate control simulation
          and should not be interpreted as hardware validation.
        """
    )

    st.caption(
        "Use the outputs as comparative results from a simplified "
        "engineering simulation. A passing energy audit is a numerical "
        "consistency check for the quantities used by the audit; "
        "it is not proof that the model reproduces a real vehicle."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "ReGenX | EV Regenerative Braking Simulation | Python, Streamlit, NumPy, Matplotlib"
)
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from integrated_simulation import simulate_integrated, save_simulation_data
from scenario_analysis import run_scenario_analysis
from soc_analysis import run_soc_analysis
from regenx_pid_integration import simulate_regenx_pid
from energy_validation import validate_energy


# ============================================================
# PAGE SETUP
# ============================================================

st.set_page_config(
    page_title="ReGenX | EV Regenerative Braking",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ ReGenX")
st.subheader("Intelligent EV Regenerative Braking Simulation")

st.write(
    "A software-based electric-vehicle braking simulator that explores "
    "regenerative braking, friction-brake blending, battery charging, "
    "braking scenarios, and PID-based braking control."
)

st.caption(
    "Engineering demonstration model — results are simulations, not "
    "measurements from a physical vehicle."
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def make_chart(x, series, title, x_label, y_label):
    fig, ax = plt.subplots(figsize=(9, 4))

    for y, label, style in series:
        ax.plot(x, y, label=label, linewidth=2, linestyle=style)

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    return fig


def show_chart(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def stopping_distance(time, velocity):
    return float(np.trapezoid(velocity, time))


def build_conventional_reference(results, mass, initial_speed_kmh):
    """Friction-only reference using the same requested deceleration profile."""

    t = np.asarray(results["time"])
    requested = np.asarray(results["requested_deceleration"])

    v = np.zeros_like(t, dtype=float)
    v[0] = initial_speed_kmh / 3.6

    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        decel = max(0.0, 0.5 * (requested[i] + requested[i + 1]))
        v[i + 1] = max(0.0, v[i] - decel * dt)

    stopped = np.where(v <= 1e-5)[0]
    stop_time = float(t[stopped[0]]) if len(stopped) else None

    return {
        "time": t,
        "velocity": v,
        "velocity_kmh": v * 3.6,
        "stopping_time": stop_time,
        "stopping_distance": stopping_distance(t, v),
        "kinetic_energy_lost_kj": (
            0.5 * mass *
            ((initial_speed_kmh / 3.6) ** 2 - v[-1] ** 2) / 1000
        ),
    }


def results_to_csv(results):
    frame = pd.DataFrame({
        "time_s": results["time"],
        "velocity_mps": results["velocity"],
        "velocity_kmh": results["velocity_kmh"],
        "requested_deceleration_mps2": results["requested_deceleration"],
        "actual_deceleration_mps2": results["actual_deceleration"],
        "required_braking_force_N": results["required_force"],
        "regenerative_force_N": results["regen_force"],
        "friction_force_N": results["friction_force"],
        "unmet_braking_force_N": results["unmet_braking_force"],
        "regenerative_power_W": results["regen_power"],
        "battery_SOC_percent": results["soc"],
        "motor_speed_rpm": results["motor_rpm"],
    })

    return frame.to_csv(index=False).encode("utf-8")


# ============================================================
# MAIN-PAGE SIMULATION INPUTS
# ============================================================

st.divider()
st.header("⚙️ Vehicle & Energy-System Configuration")
st.write(
    "Adjust the vehicle, motor, and battery parameters below. "
    "All configuration values are displayed on the main dashboard."
)

with st.form("regenx_input_form"):
    vehicle_col, motor_col, battery_col = st.columns(3)

    with vehicle_col:
        st.subheader("🚗 Vehicle Parameters")
        mass = st.number_input(
            "Vehicle mass (kg)", min_value=500.0, max_value=5000.0,
            value=1800.0, step=50.0
        )
        initial_speed = st.number_input(
            "Initial speed (km/h)", min_value=1.0, max_value=200.0,
            value=80.0, step=5.0
        )
        deceleration = st.number_input(
            "Desired peak deceleration (m/s²)", min_value=0.1,
            max_value=8.0, value=3.0, step=0.1
        )
        max_friction_force = st.number_input(
            "Maximum friction braking force (N)", min_value=0.0,
            max_value=50000.0, value=10000.0, step=500.0
        )

    with motor_col:
        st.subheader("⚡ Motor & Drivetrain")
        wheel_radius = st.number_input(
            "Wheel radius (m)", min_value=0.1, max_value=1.0,
            value=0.30, step=0.01, format="%.2f"
        )
        gear_ratio = st.number_input(
            "Gear ratio", min_value=1.0, max_value=20.0,
            value=8.0, step=0.5
        )
        motor_torque = st.number_input(
            "Motor torque (Nm)", min_value=1.0, max_value=1000.0,
            value=80.0, step=5.0
        )
        drivetrain_efficiency = st.slider(
            "Drivetrain efficiency", min_value=0.50, max_value=1.00,
            value=0.90, step=0.01
        )
        motor_efficiency = st.slider(
            "Motor efficiency", min_value=0.50, max_value=1.00,
            value=0.85, step=0.01
        )

    with battery_col:
        st.subheader("🔋 Battery Parameters")
        battery_capacity = st.number_input(
            "Battery capacity (kWh)", min_value=5.0, max_value=200.0,
            value=60.0, step=5.0
        )
        initial_soc = st.number_input(
            "Initial battery SOC (%)", min_value=0.0, max_value=100.0,
            value=60.0, step=1.0
        )
        max_charge_power_kw = st.number_input(
            "Maximum charging power (kW)", min_value=0.0,
            max_value=200.0, value=20.0, step=1.0
        )
        charging_efficiency = st.slider(
            "Battery charging efficiency", min_value=0.50,
            max_value=1.00, value=0.95, step=0.01
        )

    run_main = st.form_submit_button(
        "⚡ Run ReGenX Simulation",
        type="primary",
        use_container_width=True
    )


# ============================================================
# MAIN SIMULATION
# ============================================================

if run_main:

    try:

        with st.spinner("Running the integrated vehicle and battery simulation..."):

            main_results = simulate_integrated(
                mass=mass,
                initial_speed_kmh=initial_speed,
                wheel_radius=wheel_radius,
                gear_ratio=gear_ratio,
                motor_torque=motor_torque,
                drivetrain_efficiency=drivetrain_efficiency,
                motor_efficiency=motor_efficiency,
                battery_capacity=battery_capacity,
                initial_soc=initial_soc,
                max_charge_power=max_charge_power_kw * 1000,
                charging_efficiency=charging_efficiency,
                max_friction_force=max_friction_force,
                max_deceleration=deceleration,
            )

            st.session_state["regenx_main_results"] = main_results

            st.session_state["regenx_parameters"] = {
                "mass": mass,
                "initial_speed": initial_speed,
                "deceleration": deceleration,
                "wheel_radius": wheel_radius,
                "gear_ratio": gear_ratio,
                "motor_torque": motor_torque,
                "max_friction_force": max_friction_force,
                "battery_capacity": battery_capacity,
                "initial_soc": initial_soc,
                "max_charge_power_kw": max_charge_power_kw,
                "drivetrain_efficiency": drivetrain_efficiency,
                "motor_efficiency": motor_efficiency,
                "charging_efficiency": charging_efficiency,
            }

    except Exception as exc:
        st.error(f"Could not run the main simulation: {exc}")


# ============================================================
# CHECK IF SIMULATION HAS BEEN RUN
# ============================================================

if "regenx_main_results" not in st.session_state:

    st.info(
        "Configure the parameters above and select "
        "**Run ReGenX Simulation** to begin."
    )

    st.markdown(
        """
        **Dashboard sections**

        - Main integrated regenerative-braking simulation
        - Conventional versus regenerative braking reference
        - Gentle, normal, and emergency braking scenarios
        - Battery initial-SOC comparison
        - PID braking-control analysis
        - Energy-balance audit and time-series CSV export
        """
    )

    st.stop()


# ============================================================
# LOAD LAST SIMULATION RESULTS
# ============================================================

r = st.session_state["regenx_main_results"]
p = st.session_state["regenx_parameters"]

t = np.asarray(r["time"])
v = np.asarray(r["velocity"])
v_kmh = np.asarray(r["velocity_kmh"])
soc = np.asarray(r["soc"])

regen_energy_kj = float(r["total_recovered_energy_kj"])

stored_energy_kj = max(
    0.0,
    (float(r["final_soc"]) - p["initial_soc"])
    / 100 * p["battery_capacity"] * 3600
)

charging_loss_kj = max(
    0.0,
    regen_energy_kj - stored_energy_kj
)

stop_time = r.get("stopping_time")
stop_distance = stopping_distance(t, v)

conventional = build_conventional_reference(
    r,
    p["mass"],
    p["initial_speed"]
)


# ============================================================
# TOP-LEVEL METRICS
# ============================================================

st.divider()
st.header("📊 Main Simulation Results")

m1, m2, m3, m4 = st.columns(4)

m1.metric("Initial speed", f"{p['initial_speed']:.1f} km/h")
m2.metric("Final speed", f"{v_kmh[-1]:.2f} km/h")

m3.metric(
    "Stopping time",
    f"{stop_time:.2f} s" if stop_time is not None else "Not reached"
)

m4.metric("Stopping distance", f"{stop_distance:.2f} m")

m5, m6, m7, m8 = st.columns(4)

m5.metric("Recovered electrical energy", f"{regen_energy_kj:.2f} kJ")
m6.metric("Energy stored (SOC estimate)", f"{stored_energy_kj:.2f} kJ")
m7.metric("Final battery SOC", f"{r['final_soc']:.4f}%")
m8.metric("Maximum regenerative force", f"{r['max_regen_force']:.1f} N")


if stop_time is None:
    st.warning(
        "The vehicle did not reach zero speed within the simulated time."
    )

if np.max(r["unmet_braking_force"]) > 1e-6:

    st.warning(
        f"Some braking demand could not be supplied. "
        f"Maximum unmet braking force: "
        f"{np.max(r['unmet_braking_force']):.1f} N."
    )

else:
    st.success(
        "The model supplied the requested braking force "
        "throughout the simulated braking event."
    )


with st.expander("Energy recovery breakdown"):

    a, b, c = st.columns(3)

    a.metric("Electrical energy recovered", f"{regen_energy_kj:.2f} kJ")
    b.metric("Estimated energy stored", f"{stored_energy_kj:.2f} kJ")
    c.metric("Estimated charging loss", f"{charging_loss_kj:.2f} kJ")

    st.caption(
        "Stored energy is estimated from the change in displayed SOC "
        "multiplied by battery capacity. The model uses a simplified "
        "battery-acceptance rule and does not model cell-level electrochemistry."
    )


# ============================================================
# DASHBOARD TABS
# ============================================================

tabs = st.tabs([
    "Main Visualizations",
    "Braking Comparison",
    "Scenario Analysis",
    "Battery SOC Analysis",
    "PID Control",
    "Energy Audit & Export",
    "Model Notes",
])
# ============================================================
# TAB 1 — MAIN VISUALIZATIONS
# ============================================================

with tabs[0]:

    st.subheader("Integrated braking behaviour")

    col_a, col_b = st.columns(2)

    with col_a:

        fig = make_chart(
            t,
            [
                (r["regen_force"], "Regenerative braking", "-"),
                (r["friction_force"], "Friction braking", "-"),
                (r["required_force"], "Required braking force", "--"),
            ],
            "Intelligent Brake Blending",
            "Time (s)",
            "Braking force (N)",
        )

        show_chart(fig)

    with col_b:

        fig = make_chart(
            t,
            [(v_kmh, "Vehicle speed", "-")],
            "Vehicle Speed During Braking",
            "Time (s)",
            "Speed (km/h)",
        )

        show_chart(fig)

    col_c, col_d = st.columns(2)

    with col_c:

        fig = make_chart(
            t,
            [(soc, "Battery SOC", "-")],
            "Battery State of Charge",
            "Time (s)",
            "SOC (%)",
        )

        ax = fig.axes[0]
        ax.set_ylim(0, 100)

        show_chart(fig)

    with col_d:

        fig = make_chart(
            t,
            [
                (
                    np.asarray(r["regen_power"]) / 1000,
                    "Regenerative power",
                    "-"
                )
            ],
            "Electrical Power Generated",
            "Time (s)",
            "Power (kW)",
        )

        show_chart(fig)

    col_e, col_f = st.columns(2)

    with col_e:

        fig = make_chart(
            t,
            [
                (
                    r["unmet_braking_force"],
                    "Unmet braking force",
                    "-"
                )
            ],
            "Unmet Braking Demand",
            "Time (s)",
            "Force (N)",
        )

        show_chart(fig)

    with col_f:

        fig = make_chart(
            t,
            [
                (
                    r["actual_deceleration"],
                    "Actual deceleration",
                    "-"
                ),
                (
                    r["requested_deceleration"],
                    "Requested deceleration",
                    "--"
                ),
            ],
            "Requested vs Actual Deceleration",
            "Time (s)",
            "Deceleration (m/s²)",
        )

        show_chart(fig)


# ============================================================
# TAB 2 — CONVENTIONAL VS REGENERATIVE BRAKING
# ============================================================

with tabs[1]:

    st.subheader(
        "Conventional braking vs regenerative braking"
    )

    st.write(
        "The conventional reference follows the same requested "
        "deceleration profile, but assumes braking energy is "
        "dissipated through friction brakes and no electrical "
        "energy is recovered. This is a profile-based comparison, "
        "not a separate validated hydraulic-brake model."
    )

    regen_stop_distance = stop_distance

    conventional_stop_distance = conventional["stopping_distance"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Regenerative energy recovered",
        f"{regen_energy_kj:.2f} kJ"
    )

    c2.metric(
        "Conventional energy recovered",
        "0.00 kJ"
    )

    c3.metric(
        "Regenerative final SOC",
        f"{r['final_soc']:.4f}%"
    )

    fig = make_chart(
        t,
        [
            (
                v_kmh,
                "Regenerative braking model",
                "-"
            ),
            (
                conventional["velocity_kmh"],
                "Conventional friction-only reference",
                "--"
            ),
        ],
        "Vehicle Speed: Braking Strategy Comparison",
        "Time (s)",
        "Speed (km/h)",
    )

    show_chart(fig)

    comparison = pd.DataFrame([
        {
            "Metric": "Stopping distance",
            "Regenerative model": f"{regen_stop_distance:.2f} m",
            "Conventional reference": (
                f"{conventional_stop_distance:.2f} m"
            ),
        },
        {
            "Metric": "Stopping time",
            "Regenerative model": (
                f"{stop_time:.2f} s"
                if stop_time is not None
                else "Not reached"
            ),
            "Conventional reference": (
                f"{conventional['stopping_time']:.2f} s"
                if conventional["stopping_time"] is not None
                else "Not reached"
            ),
        },
        {
            "Metric": "Electrical energy recovered",
            "Regenerative model": f"{regen_energy_kj:.2f} kJ",
            "Conventional reference": "0.00 kJ",
        },
    ])

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# TAB 3 — SCENARIO ANALYSIS
# ============================================================

with tabs[2]:

    st.subheader(
        "Gentle, normal, and emergency braking"
    )

    st.write(
        "Each scenario is evaluated using the project's "
        "run_scenario_analysis() function."
    )

    if st.button(
        "Run braking scenario analysis",
        key="run_scenarios"
    ):

        try:

            with st.spinner(
                "Evaluating braking scenarios..."
            ):

                scenario_results = run_scenario_analysis(
                    mass=p["mass"],
                    initial_speed_kmh=p["initial_speed"],
                    initial_soc=p["initial_soc"],
                    battery_capacity=p["battery_capacity"],
                    max_charge_power=(
                        p["max_charge_power_kw"] * 1000
                    ),
                    max_deceleration_values={
                        "Gentle Braking": 1.5,
                        "Normal Braking": p["deceleration"],
                        "Emergency Braking": 5.0,
                    },
                )

                st.session_state[
                    "regenx_scenarios"
                ] = scenario_results

        except Exception as exc:

            st.error(
                f"Scenario analysis failed: {exc}"
            )

    if "regenx_scenarios" in st.session_state:

        sr = st.session_state["regenx_scenarios"]

        rows = []

        for name, item in sr.items():

            rows.append({
                "Scenario": name,

                "Recovered energy (kJ)": round(
                    float(item["energy"]), 3
                ),

                "Stopping time (s)": (
                    round(float(item["stopping_time"]), 3)
                    if item["stopping_time"] is not None
                    else "Not reached"
                ),

                "Final SOC (%)": round(
                    float(item["final_soc"]), 5
                ),

                "Peak unmet force (N)": round(
                    float(
                        np.max(item["unmet_braking_force"])
                    ),
                    2
                ),
            })

        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True
        )

        # Vehicle speed comparison

        fig, ax = plt.subplots(figsize=(9, 4))

        for name, item in sr.items():

            ax.plot(
                item["time"],
                item["velocity_kmh"],
                linewidth=2,
                label=name
            )

        ax.set_title(
            "Vehicle Speed Under Different Braking Scenarios"
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Speed (km/h)")

        ax.grid(True, alpha=0.3)
        ax.legend()

        show_chart(fig)

        # Energy recovery comparison

        fig, ax = plt.subplots(figsize=(9, 4))

        ax.bar(
            list(sr.keys()),
            [
                item["energy"]
                for item in sr.values()
            ]
        )

        ax.set_title(
            "Recovered Electrical Energy by Scenario"
        )

        ax.set_xlabel("Scenario")
        ax.set_ylabel("Recovered energy (kJ)")

        ax.grid(axis="y", alpha=0.3)

        show_chart(fig)

    else:

        st.info(
            "Select Run braking scenario analysis "
            "to compare the three braking cases."
        )


# ============================================================
# TAB 4 — BATTERY SOC ANALYSIS
# ============================================================

with tabs[3]:

    st.subheader(
        "Effect of initial battery charge on energy recovery"
    )

    st.write(
        "The project's SOC analysis is used to compare "
        "the same braking event at different starting "
        "battery charge levels."
    )

    if st.button(
        "Run battery SOC analysis",
        key="run_soc"
    ):

        try:

            with st.spinner(
                "Evaluating battery SOC conditions..."
            ):

                soc_results = run_soc_analysis(
                    battery_levels=[20, 60, 80, 95],
                    mass=p["mass"],
                    initial_speed_kmh=p["initial_speed"],
                    battery_capacity=p["battery_capacity"],
                    target_deceleration=p["deceleration"],
                    max_charge_power=(
                        p["max_charge_power_kw"] * 1000
                    ),
                )

                st.session_state[
                    "regenx_soc_analysis"
                ] = soc_results

        except Exception as exc:

            st.error(
                f"Battery SOC analysis failed: {exc}"
            )

    if "regenx_soc_analysis" in st.session_state:

        sr = st.session_state["regenx_soc_analysis"]

        soc_rows = []

        for level, item in sr.items():

            soc_rows.append({
                "Initial SOC (%)": level,

                "Recovered electrical energy (kJ)": round(
                    float(item["energy"]), 3
                ),

                "Friction braking energy (kJ)": round(
                    float(item["friction_energy"]), 3
                ),

                "Final SOC (%)": round(
                    float(item["final_soc"]), 5
                ),
            })

        st.dataframe(
            pd.DataFrame(soc_rows),
            use_container_width=True,
            hide_index=True
        )

        # SOC curves

        fig, ax = plt.subplots(figsize=(9, 4))

        for level, item in sr.items():

            ax.plot(
                item["time"],
                item["soc"],
                linewidth=2,
                label=f"Initial SOC {level}%"
            )

        ax.set_title(
            "Battery SOC Curves at Different Starting SOC Levels"
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("SOC (%)")

        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3)
        ax.legend()

        show_chart(fig)

        # Energy recovery comparison

        fig, ax = plt.subplots(figsize=(9, 4))

        levels = list(sr.keys())

        ax.bar(
            [f"{level}%" for level in levels],
            [
                sr[level]["energy"]
                for level in levels
            ]
        )

        ax.set_title(
            "Energy Recovery vs Initial Battery SOC"
        )

        ax.set_xlabel("Initial battery SOC")
        ax.set_ylabel("Recovered electrical energy (kJ)")

        ax.grid(axis="y", alpha=0.3)

        show_chart(fig)

    else:

        st.info(
            "Select Run battery SOC analysis "
            "to compare different starting charge levels."
        )
        # ============================================================
# TAB 5 — PID CONTROL
# ============================================================

with tabs[4]:

    st.subheader(
        "PID-based braking and regenerative brake blending"
    )

    st.write(
        "This tab uses the project's separate "
        "simulate_regenx_pid() model. Its control response "
        "is separate from the main integrated braking-profile simulation."
    )

    with st.form("pid_parameters"):

        pid_col1, pid_col2, pid_col3 = st.columns(3)

        with pid_col1:

            kp = st.number_input(
                "Kp",
                min_value=0.0,
                value=1200.0,
                step=100.0
            )

            ki = st.number_input(
                "Ki",
                min_value=0.0,
                value=800.0,
                step=100.0
            )

        with pid_col2:

            kd = st.number_input(
                "Kd",
                min_value=0.0,
                value=100.0,
                step=10.0
            )

            actuator_tau = st.number_input(
                "Actuator time constant (s)",
                min_value=0.01,
                value=0.25,
                step=0.05
            )

        with pid_col3:

            pid_dt = st.number_input(
                "PID time step (s)",
                min_value=0.001,
                value=0.01,
                step=0.005,
                format="%.3f"
            )

            pid_duration = st.number_input(
                "PID simulation duration (s)",
                min_value=1.0,
                value=10.0,
                step=1.0
            )

        run_pid = st.form_submit_button(
            "Run PID braking simulation",
            type="primary"
        )

    if run_pid:

        try:

            with st.spinner(
                "Running PID controller simulation..."
            ):

                pid_results = simulate_regenx_pid(
                    mass=p["mass"],
                    initial_speed_kmh=p["initial_speed"],
                    wheel_radius=p["wheel_radius"],
                    gear_ratio=p["gear_ratio"],
                    motor_torque=p["motor_torque"],
                    drivetrain_efficiency=p["drivetrain_efficiency"],
                    motor_efficiency=p["motor_efficiency"],
                    max_friction_force=p["max_friction_force"],
                    battery_capacity_kwh=p["battery_capacity"],
                    initial_soc=p["initial_soc"],
                    max_battery_charge_power=(
                        p["max_charge_power_kw"] * 1000
                    ),
                    charging_efficiency=p["charging_efficiency"],
                    desired_deceleration=p["deceleration"],
                    dt=pid_dt,
                    simulation_time=pid_duration,
                    actuator_time_constant=actuator_tau,
                    Kp=kp,
                    Ki=ki,
                    Kd=kd,
                )

                st.session_state[
                    "regenx_pid_results"
                ] = pid_results

        except Exception as exc:

            st.error(
                f"PID simulation failed: {exc}"
            )

    if "regenx_pid_results" in st.session_state:

        pr = st.session_state["regenx_pid_results"]

        pc1, pc2, pc3, pc4 = st.columns(4)

        pc1.metric(
            "Final speed",
            f"{pr['final_speed_kmh']:.2f} km/h"
        )

        pc2.metric(
            "Recovered energy",
            f"{pr['recovered_energy_kj']:.2f} kJ"
        )

        pc3.metric(
            "Final SOC",
            f"{pr['final_soc']:.4f}%"
        )

        pc4.metric(
            "Max unmet braking force",
            f"{np.max(pr['unmet_braking_force']):.1f} N"
        )

        # Deceleration tracking

        fig = make_chart(
            pr["time"],
            [
                (
                    pr["desired_deceleration"],
                    "Desired deceleration",
                    "--"
                ),
                (
                    pr["actual_deceleration"],
                    "Actual deceleration",
                    "-"
                ),
            ],
            "PID Deceleration Tracking",
            "Time (s)",
            "Deceleration (m/s²)",
        )

        show_chart(fig)

        # Brake blending

        fig = make_chart(
            pr["time"],
            [
                (
                    pr["commanded_force"],
                    "PID commanded force",
                    "--"
                ),
                (
                    pr["regen_force"],
                    "Regenerative force",
                    "-"
                ),
                (
                    pr["friction_force"],
                    "Friction force",
                    "-"
                ),
            ],
            "PID Brake Blending",
            "Time (s)",
            "Force (N)",
        )

        show_chart(fig)

        # Tracking error

        fig = make_chart(
            pr["time"],
            [
                (
                    pr["tracking_error"],
                    "Tracking error",
                    "-"
                )
            ],
            "PID Tracking Error",
            "Time (s)",
            "Error (m/s²)",
        )

        show_chart(fig)

        # Battery SOC

        fig = make_chart(
            pr["time"],
            [
                (
                    pr["soc"],
                    "Battery SOC",
                    "-"
                )
            ],
            "PID Battery SOC",
            "Time (s)",
            "SOC (%)",
        )

        fig.axes[0].set_ylim(0, 100)

        show_chart(fig)

    else:

        st.info(
            "Set the PID parameters and run the controller "
            "simulation to view its response."
        )


# ============================================================
# TAB 6 — ENERGY AUDIT AND CSV EXPORT
# ============================================================

with tabs[5]:

    st.subheader("Energy balance validation")

    st.write(
        "The audit checks the change in vehicle kinetic energy "
        "against calculated regenerative and friction braking work, "
        "and compares calculated battery energy with the SOC-based increase."
    )

    if st.button(
        "Run energy audit",
        key="run_energy_audit"
    ):

        try:

            with tempfile.TemporaryDirectory() as temp_dir:

                npz_path = str(
                    Path(temp_dir) / "regenx_audit_data.npz"
                )

                np.savez(
                    npz_path,
                    time=r["time"],
                    velocity=r["velocity"],
                    regen_force=r["regen_force"],
                    friction_force=r["friction_force"],
                    regen_power=r["regen_power"],
                    soc=r["soc"],
                    mass=r["mass"],
                    charging_efficiency=r["charging_efficiency"],
                    drivetrain_efficiency=r["drivetrain_efficiency"],
                    motor_efficiency=r["motor_efficiency"],
                )

                audit = validate_energy(
                    filename=npz_path,
                    battery_capacity_kwh=p["battery_capacity"],
                )

                st.session_state[
                    "regenx_energy_audit"
                ] = audit

        except Exception as exc:

            st.error(
                f"Energy audit failed: {exc}"
            )

    if "regenx_energy_audit" in st.session_state:

        audit = st.session_state["regenx_energy_audit"]

        e1, e2, e3 = st.columns(3)

        e1.metric(
            "Kinetic energy lost",
            f"{audit['energy_lost_kj']:.2f} kJ"
        )

        e2.metric(
            "Total braking work",
            f"{audit['total_braking_work_kj']:.2f} kJ"
        )

        e3.metric(
            "Energy balance error",
            f"{audit['balance_error_j']:.2f} J"
        )

        if audit["balance_passed"]:

            st.success(
                "The energy balance is within the "
                "validation function's 100 J tolerance."
            )

        else:

            st.warning(
                "The energy balance is outside the validation "
                "function's 100 J tolerance. Review the simplified "
                "model assumptions and numerical energy terms."
            )

        audit_table = pd.DataFrame(
            [
                (
                    "Initial kinetic energy",
                    audit["initial_ke_kj"],
                    "kJ"
                ),
                (
                    "Final kinetic energy",
                    audit["final_ke_kj"],
                    "kJ"
                ),
                (
                    "Kinetic energy lost",
                    audit["energy_lost_kj"],
                    "kJ"
                ),
                (
                    "Regenerative mechanical energy",
                    audit["regen_mechanical_kj"],
                    "kJ"
                ),
                (
                    "Friction braking energy",
                    audit["friction_mechanical_kj"],
                    "kJ"
                ),
                (
                    "Total braking work",
                    audit["total_braking_work_kj"],
                    "kJ"
                ),
                (
                    "Electrical energy recovered",
                    audit["regen_electrical_kj"],
                    "kJ"
                ),
                (
                    "Conversion losses",
                    audit["conversion_losses_kj"],
                    "kJ"
                ),
                (
                    "Charging losses",
                    audit["charging_losses_kj"],
                    "kJ"
                ),
                (
                    "Calculated battery stored energy",
                    audit["battery_stored_kj"],
                    "kJ"
                ),
                (
                    "SOC-derived battery increase",
                    audit["actual_battery_increase_kj"],
                    "kJ"
                ),
                (
                    "SOC energy difference",
                    audit["soc_energy_difference_kj"],
                    "kJ"
                ),
            ],
            columns=[
                "Energy quantity",
                "Value",
                "Unit"
            ]
        )

        st.dataframe(
            audit_table,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Select Run energy audit to calculate the energy balance."
        )

    st.divider()

    st.subheader("Download simulation data")

    st.write(
        "Export the current main simulation time series as a CSV file."
    )

    st.download_button(
        "⬇️ Download main simulation CSV",
        data=results_to_csv(r),
        file_name="regenx_simulation_results.csv",
        mime="text/csv",
        use_container_width=False,
    )


# ============================================================
# TAB 7 — MODEL NOTES
# ============================================================

with tabs[6]:

    st.subheader(
        "Model scope, assumptions, and limitations"
    )

    st.markdown(
        """
        **What the current software model represents**

        - Longitudinal vehicle speed change during a braking event.
        - A requested deceleration profile with ramp-up, hold,
          and ramp-down phases.
        - Regenerative braking limited by motor torque,
          drivetrain parameters, and battery charge acceptance.
        - Friction braking supplying the remaining braking demand,
          subject to the configured maximum friction force.
        - Battery SOC increase from estimated recovered electrical
          energy and charging efficiency.
        - A separate PID-based braking-control simulation.

        **Simplifications to disclose in a project demonstration**

        - No physical EV, motor, inverter, battery pack, or brake
          hardware is connected.
        - No road grade, aerodynamic drag, rolling resistance,
          tire-road friction, wheel slip, or detailed ABS dynamics.
        - Battery charge acceptance is represented by a simplified
          SOC-dependent power limit, not an electrochemical battery model.
        - Motor and drivetrain efficiencies are treated as fixed values.
        - Thermal limits, regenerative-braking fade, and real-world
          controller delays are not comprehensively modeled.
        - PID results are produced by a separate control simulation
          and should not be interpreted as hardware validation.
        """
    )

    st.caption(
        "Use the outputs as comparative results from a simplified "
        "engineering simulation. A passing energy audit is a numerical "
        "consistency check for the quantities used by the audit; "
        "it is not proof that the model reproduces a real vehicle."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "ReGenX | Software-Based EV Regenerative Braking Simulation | "
    "Python • Streamlit • NumPy • Matplotlib"
)
