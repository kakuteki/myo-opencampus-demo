#!/usr/bin/env python3
"""
Myo Armband Real-time Sensor Data Viewer
Publication-quality design — white background, clean layout
"""

import asyncio
import threading
from collections import deque

import matplotlib
matplotlib.use("MacOSX")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.gridspec as gridspec
import numpy as np

from bleak import BleakScanner
from myo import MyoClient
from myo.core import Myo
from myo.types import (
    ClassifierEvent, ClassifierEventType, ClassifierMode,
    EMGData, EMGDataSingle, EMGMode,
    FVData, IMUData, IMUMode,
    MotionEvent, VibrationType,
)

# ── 設定 ──────────────────────────────────────────────────────────────────────
MYO_SERVICE_UUID = "d5060001-a904-deb9-4748-2c7f4a124842"
BUF_SIZE   = 300
INTERVAL_MS = 30
EMG_MODE   = EMGMode.SEND_RAW   # SEND_RAW / SEND_EMG / SEND_FILT

# ── カラーパレット（ColorBrewer Set1 ベース、印刷・白黒にも対応） ──────────
C_EMG  = "#2c7bb6"   # 単色（論文EMGの定番：青系）
C_ACC  = ["#d7191c", "#1a9641", "#2c7bb6"]   # R / G / B
C_GYRO = ["#d7191c", "#1a9641", "#2c7bb6"]
C_ORI  = ["#000000", "#d7191c", "#1a9641", "#2c7bb6"]  # w/x/y/z

# ── 共有バッファ ──────────────────────────────────────────────────────────────
emg_buf  = [deque([0.0] * BUF_SIZE, maxlen=BUF_SIZE) for _ in range(8)]
acc_buf  = [deque([0.0] * BUF_SIZE, maxlen=BUF_SIZE) for _ in range(3)]
gyro_buf = [deque([0.0] * BUF_SIZE, maxlen=BUF_SIZE) for _ in range(3)]
ori_buf  = [deque([0.0] * BUF_SIZE, maxlen=BUF_SIZE) for _ in range(4)]
gesture_state = {"text": "—"}
battery_state = {"value": "—"}
status_state  = {"text": "Connecting..."}


# ── Myo コールバック ──────────────────────────────────────────────────────────
class ViewerClient(MyoClient):
    async def on_aggregated_data(self, ad):
        pass

    async def on_emg_data(self, emg: EMGData):
        for sample in (emg.sample1, emg.sample2):
            for ch, val in enumerate(sample):
                emg_buf[ch].append(float(val))

    async def on_emg_data_aggregated(self, eds: EMGDataSingle):
        for ch, val in enumerate(eds.data):
            emg_buf[ch].append(float(val))

    async def on_fv_data(self, fvd: FVData):
        for ch, val in enumerate(fvd.fv):
            emg_buf[ch].append(float(val))

    async def on_imu_data(self, imu: IMUData):
        for i, v in enumerate(imu.accelerometer):
            acc_buf[i].append(v)
        for i, v in enumerate(imu.gyroscope):
            gyro_buf[i].append(v)
        ori_buf[0].append(imu.orientation.w)
        ori_buf[1].append(imu.orientation.x)
        ori_buf[2].append(imu.orientation.y)
        ori_buf[3].append(imu.orientation.z)

    async def on_classifier_event(self, ce: ClassifierEvent):
        if ce.t == ClassifierEventType.POSE:
            gesture_state["text"] = ce.pose.name.replace("_", " ").title()

    async def on_motion_event(self, me: MotionEvent):
        pass


# ── BLE スレッド ──────────────────────────────────────────────────────────────
def ble_thread_main():
    asyncio.run(ble_connect())


async def ble_connect():
    status_state["text"] = "Scanning..."

    def is_myo(device, adv):
        return any(MYO_SERVICE_UUID.lower() in u.lower()
                   for u in (adv.service_uuids or []))

    device = await BleakScanner.find_device_by_filter(is_myo, timeout=20.0)
    if device is None:
        status_state["text"] = "Device not found"
        return

    client = ViewerClient()
    myo = Myo()
    myo._device = device
    client.m = myo

    await client.connect()
    battery_state["value"] = str(await client.battery_level())
    status_state["text"] = "Connected"

    await client.get_services()
    await client.setup(
        classifier_mode=ClassifierMode.ENABLED,
        emg_mode=EMG_MODE,
        imu_mode=IMUMode.SEND_ALL,
    )
    await client.start()

    try:
        while True:
            await asyncio.sleep(1)
    except asyncio.CancelledError:
        pass
    finally:
        await client.stop()
        await client.disconnect()


# ── プロット共通スタイル ──────────────────────────────────────────────────────
def style_axes(ax, ylabel="", ylim=None, hide_xticklabels=True):
    """論文向けクリーンスタイルを適用する"""
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")
    ax.tick_params(axis="both", which="both",
                   direction="out", length=3, width=0.8,
                   labelsize=7, colors="#444444")
    ax.yaxis.set_tick_params(pad=2)
    ax.grid(True, axis="y", linewidth=0.4, linestyle="--", color="#cccccc", zorder=0)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color="#222222", labelpad=4)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(0, BUF_SIZE)
    if hide_xticklabels:
        ax.set_xticklabels([])
    return ax


# ── Figure 構築 ───────────────────────────────────────────────────────────────
def build_figure():
    plt.rcParams.update({
        "font.family":      "sans-serif",
        "font.sans-serif":  ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size":        8,
        "axes.linewidth":   0.8,
        "figure.dpi":       120,
    })

    fig = plt.figure(figsize=(15, 9), facecolor="white")
    fig.canvas.manager.set_window_title("Myo Armband — Sensor Viewer")

    # ── グリッドレイアウト ────────────────────────────────────────────────────
    # 左: EMG 8行、右: ACC(3行) + GYRO(3行) + ORI(2行)
    gs_outer = gridspec.GridSpec(
        1, 2,
        figure=fig,
        left=0.07, right=0.97,
        top=0.91, bottom=0.07,
        wspace=0.32,
        width_ratios=[3, 2],
    )
    gs_left  = gridspec.GridSpecFromSubplotSpec(8, 1, subplot_spec=gs_outer[0], hspace=0.10)
    gs_right = gridspec.GridSpecFromSubplotSpec(
        4, 1, subplot_spec=gs_outer[1], hspace=0.42,
        height_ratios=[3, 3, 2, 1],
    )

    # ── EMG (左) ─────────────────────────────────────────────────────────────
    ax_emg = []
    for i in range(8):
        ax = fig.add_subplot(gs_left[i])
        style_axes(ax, ylabel=f"CH{i+1}", ylim=(-130, 130),
                   hide_xticklabels=(i < 7))
        ax.set_yticks([-100, 0, 100])
        ax_emg.append(ax)

    ax_emg[-1].set_xlabel("Samples", fontsize=8, color="#222222")
    # 列タイトル
    ax_emg[0].set_title("EMG Signal  [a.u.]", fontsize=9,
                         fontweight="bold", color="#111111", loc="left", pad=5)

    # ── 加速度計 ──────────────────────────────────────────────────────────────
    ax_acc = fig.add_subplot(gs_right[0])
    style_axes(ax_acc, ylabel="Acceleration [g]", ylim=(-4, 4))
    ax_acc.set_yticks([-4, -2, 0, 2, 4])
    ax_acc.set_title("Accelerometer", fontsize=9,
                     fontweight="bold", color="#111111", loc="left", pad=5)

    # ── ジャイロスコープ ──────────────────────────────────────────────────────
    ax_gyro = fig.add_subplot(gs_right[1])
    style_axes(ax_gyro, ylabel="Angular Velocity [°/s]", ylim=(-500, 500))
    ax_gyro.set_yticks([-400, -200, 0, 200, 400])
    ax_gyro.set_title("Gyroscope", fontsize=9,
                      fontweight="bold", color="#111111", loc="left", pad=5)

    # ── クォータニオン ────────────────────────────────────────────────────────
    ax_ori = fig.add_subplot(gs_right[2])
    style_axes(ax_ori, ylabel="Quaternion", ylim=(-1.2, 1.2))
    ax_ori.set_yticks([-1, 0, 1])
    ax_ori.set_title("Orientation (Quaternion)", fontsize=9,
                     fontweight="bold", color="#111111", loc="left", pad=5)

    # ── ステータス ────────────────────────────────────────────────────────────
    ax_st = fig.add_subplot(gs_right[3])
    ax_st.set_facecolor("white")
    ax_st.axis("off")

    # ── ライン生成 ────────────────────────────────────────────────────────────
    x = np.arange(BUF_SIZE)

    lines_emg = []
    for i in range(8):
        (ln,) = ax_emg[i].plot(x, list(emg_buf[i]),
                                color=C_EMG, linewidth=0.7, rasterized=True)
        lines_emg.append(ln)

    AXIS_LABELS = ["x", "y", "z"]
    LS = ["-", "--", ":"]    # 白黒印刷でも判別できる線種

    lines_acc = []
    for i in range(3):
        (ln,) = ax_acc.plot(x, list(acc_buf[i]),
                             color=C_ACC[i], linewidth=1.0,
                             linestyle=LS[i], label=AXIS_LABELS[i])
        lines_acc.append(ln)
    ax_acc.legend(loc="upper right", fontsize=7, frameon=True,
                  framealpha=0.8, edgecolor="#cccccc",
                  handlelength=1.8, handletextpad=0.4)

    lines_gyro = []
    for i in range(3):
        (ln,) = ax_gyro.plot(x, list(gyro_buf[i]),
                              color=C_GYRO[i], linewidth=1.0,
                              linestyle=LS[i], label=AXIS_LABELS[i])
        lines_gyro.append(ln)
    ax_gyro.legend(loc="upper right", fontsize=7, frameon=True,
                   framealpha=0.8, edgecolor="#cccccc",
                   handlelength=1.8, handletextpad=0.4)

    ORI_LABELS = ["w", "x", "y", "z"]
    lines_ori = []
    for i in range(4):
        (ln,) = ax_ori.plot(x, list(ori_buf[i]),
                             color=C_ORI[i], linewidth=0.9,
                             linestyle=LS[min(i, 2)], label=ORI_LABELS[i])
        lines_ori.append(ln)
    ax_ori.legend(loc="upper right", fontsize=7, frameon=True,
                  framealpha=0.8, edgecolor="#cccccc",
                  handlelength=1.8, handletextpad=0.4, ncol=4)

    # ── ステータステキスト ────────────────────────────────────────────────────
    txt_gesture = ax_st.text(0.0, 0.85, "Gesture:  —",
                              transform=ax_st.transAxes,
                              fontsize=9, color="#111111", va="top", fontweight="bold")
    txt_battery = ax_st.text(0.0, 0.42, "Battery:  —%",
                              transform=ax_st.transAxes,
                              fontsize=8, color="#555555", va="top")
    txt_status  = ax_st.text(0.0, 0.05, "Status:  Connecting...",
                              transform=ax_st.transAxes,
                              fontsize=7, color="#888888", va="top")

    # ── メインタイトル ────────────────────────────────────────────────────────
    fig.text(0.5, 0.965,
             "Myo Armband — Real-time sEMG / IMU Sensor Monitor",
             ha="center", va="top",
             fontsize=11, fontweight="bold", color="#111111")

    # ── FuncAnimation ────────────────────────────────────────────────────────
    def update(_):
        y = np.array
        for i in range(8):
            lines_emg[i].set_ydata(y(emg_buf[i]))

        # EMG y軸を実データに合わせてオートスケール
        all_vals = [v for buf in emg_buf for v in buf]
        if all_vals:
            peak = max(abs(min(all_vals)), abs(max(all_vals)), 10)
            lim  = peak * 1.15
            for ax in ax_emg:
                ax.set_ylim(-lim, lim)

        for i in range(3):
            lines_acc[i].set_ydata(y(acc_buf[i]))
            lines_gyro[i].set_ydata(y(gyro_buf[i]))
        for i in range(4):
            lines_ori[i].set_ydata(y(ori_buf[i]))

        txt_gesture.set_text(f"Gesture:  {gesture_state['text']}")
        batt = battery_state["value"]
        txt_battery.set_text(f"Battery:  {batt}%")
        txt_status.set_text(f"Status:  {status_state['text']}")

        return (lines_emg + lines_acc + lines_gyro + lines_ori +
                [txt_gesture, txt_battery, txt_status])

    ani = animation.FuncAnimation(
        fig, update,
        interval=INTERVAL_MS,
        blit=True,
        cache_frame_data=False,
    )
    return fig, ani


# ── エントリポイント ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    t = threading.Thread(target=ble_thread_main, daemon=True)
    t.start()

    fig, ani = build_figure()
    plt.show()
