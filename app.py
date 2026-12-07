import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.title("💉 Симулятор глубины наркоза (BIS)")
st.write("Модель пациента с ПИД-регулятором и защитой от интегрального насыщения.")

Kp = st.sidebar.slider("Kp", 0.1, 5.0, 1.5, 0.1)
Ki = st.sidebar.slider("Ki", 0.01, 0.5, 0.05, 0.01)
Kd = st.sidebar.slider("Kd", 0.0, 20.0, 8.0, 0.5)
D_force = st.sidebar.slider("Сила боли", 0, 80, 40, 10)
aw_mode = st.sidebar.selectbox("Режим anti-windup", ["cond", "back", "none"])

def simulate(anti_windup_type='cond', D_force=40.0):
    tau = 120.0; BIS_base = 90.0; K_prop = 0.8; delay_sec = 15.0
    U_max = 50.0; dt = 1.0; T_end = 600; BIS_target = 50.0
    time = np.arange(0, T_end, dt)
    BIS = np.zeros_like(time); BIS[0] = 90.0
    integral = 0.0; prev_error = 0.0; U_history = np.zeros_like(time)
    U_buffer = [0.0] * int(delay_sec/dt)
    for i in range(1, len(time)):
        t = time[i-1]
        D = D_force if 300 <= t <= 400 else 0.0
        U_delayed = U_buffer.pop(0); U_buffer.append(U_history[i-1])
        error = BIS[i-1] - BIS_target
        P = Kp * error; integral += Ki * error * dt; D_term = Kd * (error - prev_error) / dt
        u = P + integral + D_term; u_sat = np.clip(u, 0, U_max)
        if anti_windup_type == 'cond' and (u - u_sat) * error > 0: integral -= Ki * error * dt
        elif anti_windup_type == 'back': integral += (Ki * error - 0.1 * (u - u_sat)) * dt
        U_history[i] = u_sat; prev_error = error
        dBIS_dt = (BIS_base - BIS[i-1] - K_prop * U_delayed + D) / tau
        BIS[i] = BIS[i-1] + dBIS_dt * dt
    return time, BIS

if st.button("Пересчитать", type="primary"):
    t, BIS = simulate(aw_mode, D_force)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, BIS, label=f"BIS (Режим: {aw_mode})", color="blue", linewidth=2)
    ax.axhline(50, color="black", linestyle="-.", label="Уставка (50)")
    ax.axhspan(40, 60, color="green", alpha=0.1, label="Допуск")
    ax.axvspan(300, 400, color="orange", alpha=0.3, label="Операция")
    ax.set_title("Глубина наркоза BIS(t)"); ax.set_xlabel("Время, с"); ax.set_ylabel("BIS")
    ax.legend(); ax.grid(True); ax.set_ylim(0, 100)
    st.pyplot(fig)