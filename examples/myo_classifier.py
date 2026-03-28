#!/usr/bin/env python3
"""
Myo Armband — 4-class Real-time Gesture Classifier
キャリブレーション → LDA学習 → リアルタイム分類 → ESP32サーボ制御

Poses: 脱力 / グー / パー / チョキ
Pipeline: Raw sEMG (200Hz, 8ch) → RMS (150ms window) → LDA → Serial → ESP32
"""

import asyncio
import threading
import time
from collections import deque

import matplotlib
matplotlib.use("MacOSX")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.gridspec as gridspec
import matplotlib.widgets as mwidgets
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

try:
    import serial
    import serial.tools.list_ports
    SERIAL_OK = True
except ImportError:
    SERIAL_OK = False
    print("[Warning] pyserial not installed. ESP32 control disabled.")
    print("  → pip3 install pyserial")

from bleak import BleakScanner
from myo import MyoClient
from myo.core import Myo
from myo.types import (
    ClassifierEvent, ClassifierMode,
    EMGData, EMGDataSingle, EMGMode, FVData, IMUData, IMUMode, MotionEvent,
)

# ── 設定 ──────────────────────────────────────────────────────────────────────
MYO_SVC     = "d5060001-a904-deb9-4748-2c7f4a124842"
BUF         = 300
WIN         = 30         # 150ms @ 200Hz
INTERVAL    = 50         # ms
T_INSTR     = 2.5        # ポーズ案内時間 [s]
T_COLL      = 3.0        # データ収集時間 [s]
SMOOTH      = 7          # 予測スムージング（多数決）
ESP32_BAUD  = 115200

POSES = [
    {"name": "Rest",   "ja": "脱力",  "color": "#666666", "cmd": None},
    {"name": "グー",   "ja": "グー",  "color": "#c0392b", "cmd": "CLOSE"},
    {"name": "パー",   "ja": "パー",  "color": "#27ae60", "cmd": "OPEN"},
    {"name": "チョキ", "ja": "チョキ","color": "#2980b9", "cmd": None},
]
N = len(POSES)

# ── 共有バッファ ───────────────────────────────────────────────────────────────
emg_buf = [deque([0.0] * BUF, maxlen=BUF) for _ in range(8)]

app = {
    "phase":      "connecting",
    "cal_idx":    0,
    "cal_sub":    "instruction",
    "cal_t0":     None,
    "cal_data":   [[] for _ in range(N)],
    "lda":        None,
    "pred":       -1,
    "pred_prev":  -1,     # ジェスチャー変化検出用
    "hist":       deque(maxlen=SMOOTH),
    "probs":      [1.0 / N] * N,
    "status":     "Scanning...",
    "battery":    "--",
    "esp32":      None,   # serial.Serial オブジェクト
    "esp_status": "Not connected",
}

_ani = None  # FuncAnimation参照（ボタンから参照するため）


# ── ESP32 シリアル接続 ─────────────────────────────────────────────────────────
def connect_esp32():
    if not SERIAL_OK:
        return
    try:
        ports = list(serial.tools.list_ports.comports())
        # CP210x / CH340 / FTDI などのUSB-Serialチップを優先検索
        target = None
        for p in ports:
            desc = (p.description or "").lower()
            if any(k in desc for k in ["cp210", "ch340", "ftdi", "uart", "usb serial"]):
                target = p.device
                break
        if target is None and ports:
            target = ports[0].device  # 見つからなければ先頭を使う

        if target:
            ser = serial.Serial(target, ESP32_BAUD, timeout=0.1)
            time.sleep(2)  # ESP32リセット待ち
            ser.write(b"PING\n")
            resp = ser.readline().decode().strip()
            if resp == "PONG":
                app["esp32"]      = ser
                app["esp_status"] = f"ESP32: {target}"
                print(f"[ESP32] Connected: {target}")
            else:
                ser.close()
                app["esp_status"] = "ESP32: no response"
        else:
            app["esp_status"] = "ESP32: port not found"
    except Exception as e:
        app["esp_status"] = f"ESP32: {e}"
        print(f"[ESP32] Error: {e}")


def send_esp32(cmd: str):
    """ESP32にコマンドを送信（非同期・例外無視）"""
    ser = app.get("esp32")
    if ser and ser.is_open:
        try:
            ser.write(f"{cmd}\n".encode())
        except Exception:
            pass


# ── BLE コールバック ───────────────────────────────────────────────────────────
class GestureClient(MyoClient):
    async def on_aggregated_data(self, ad): pass
    async def on_fv_data(self, fvd: FVData):
        for ch, v in enumerate(fvd.fv):
            emg_buf[ch].append(float(v))
    async def on_emg_data(self, emg: EMGData):
        for s in (emg.sample1, emg.sample2):
            for ch, v in enumerate(s):
                emg_buf[ch].append(float(v))
    async def on_emg_data_aggregated(self, eds: EMGDataSingle):
        for ch, v in enumerate(eds.data):
            emg_buf[ch].append(float(v))
    async def on_imu_data(self, imu: IMUData): pass
    async def on_classifier_event(self, ce: ClassifierEvent): pass
    async def on_motion_event(self, me: MotionEvent): pass


# ── BLE スレッド ───────────────────────────────────────────────────────────────
def ble_thread():
    asyncio.run(_connect())

async def _connect():
    def is_myo(dev, adv):
        return any(MYO_SVC.lower() in u.lower() for u in (adv.service_uuids or []))

    dev = await BleakScanner.find_device_by_filter(is_myo, timeout=20.0)
    if dev is None:
        app["status"] = "Device not found"
        return

    client = GestureClient()
    myo = Myo(); myo._device = dev; client.m = myo
    await client.connect()
    app["battery"] = str(await client.battery_level())
    await client.get_services()
    await client.setup(
        classifier_mode=ClassifierMode.DISABLED,
        emg_mode=EMGMode.SEND_RAW,
        imu_mode=IMUMode.NONE,
    )
    await client.start()
    app["phase"]  = "calibrating"
    app["cal_t0"] = time.time()
    app["status"] = "Connected"

    try:
        while True:
            await asyncio.sleep(1)
    except asyncio.CancelledError:
        pass
    finally:
        await client.stop()
        await client.disconnect()


# ── 特徴量抽出 ─────────────────────────────────────────────────────────────────
def rms_features() -> np.ndarray:
    win = np.array([list(emg_buf[ch])[-WIN:] for ch in range(8)])
    return np.sqrt(np.mean(win ** 2, axis=1))


# ── キャリブレーションリセット ─────────────────────────────────────────────────
def reset_calibration():
    app["phase"]     = "calibrating"
    app["cal_idx"]   = 0
    app["cal_sub"]   = "instruction"
    app["cal_t0"]    = time.time()
    app["cal_data"]  = [[] for _ in range(N)]
    app["lda"]       = None
    app["pred"]      = -1
    app["pred_prev"] = -1
    app["hist"].clear()
    app["probs"] = [1.0 / N] * N


# ── Figure 構築 ────────────────────────────────────────────────────────────────
def build_figure():
    global _ani

    plt.rcParams.update({
        "font.family":     "sans-serif",
        "font.sans-serif": ["Hiragino Sans", "YuGothic", "Arial Unicode MS",
                            "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size":       8,
        "axes.linewidth":  0.8,
        "figure.dpi":      120,
    })

    fig = plt.figure(figsize=(15, 9), facecolor="white")
    fig.canvas.manager.set_window_title("Myo — Gesture Classifier")

    # ── レイアウト (ボタン用に下マージンを確保) ────────────────────────
    gs = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.07, right=0.97, top=0.93, bottom=0.10,
        wspace=0.32, width_ratios=[3, 2],
    )
    gs_l = gridspec.GridSpecFromSubplotSpec(8, 1, subplot_spec=gs[0], hspace=0.10)
    gs_r = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=gs[1], hspace=0.40,
        height_ratios=[4, 3, 1],
    )

    # ── EMG (左列) ─────────────────────────────────────────────────────
    def style(ax, hide_x=True):
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#888888")
        ax.spines["bottom"].set_color("#888888")
        ax.tick_params(colors="#666666", labelsize=6, direction="out", length=2, width=0.7)
        ax.grid(axis="y", lw=0.3, ls="--", color="#e0e0e0")
        ax.set_xlim(0, BUF); ax.set_ylim(-130, 130)
        ax.set_yticks([-100, 0, 100])
        if hide_x:
            ax.set_xticklabels([])

    x = np.arange(BUF)
    ax_emg, lines_emg = [], []
    for i in range(8):
        ax = fig.add_subplot(gs_l[i])
        style(ax, hide_x=(i < 7))
        ax.set_ylabel(f"CH{i+1}", fontsize=7, color="#444444",
                      rotation=0, labelpad=22, va="center")
        if i == 7:
            ax.set_xlabel("Samples", fontsize=7, color="#666666")
        (ln,) = ax.plot(x, list(emg_buf[i]), color="#2c7bb6", lw=0.7, rasterized=True)
        lines_emg.append(ln); ax_emg.append(ax)
    ax_emg[0].set_title("sEMG  [a.u.]", fontsize=9, fontweight="bold",
                         color="#111111", loc="left", pad=5)

    # ── 右上: メイン表示 ───────────────────────────────────────────────
    ax_main = fig.add_subplot(gs_r[0])
    ax_main.set_facecolor("white"); ax_main.axis("off")

    t_cal_step = ax_main.text(0.5, 0.95, "", transform=ax_main.transAxes,
                               ha="center", va="top", fontsize=10, color="#888888")
    t_cal_pose = ax_main.text(0.5, 0.58, "", transform=ax_main.transAxes,
                               ha="center", va="center", fontsize=42,
                               color="#111111", fontweight="bold")
    t_cal_sub  = ax_main.text(0.5, 0.22, "", transform=ax_main.transAxes,
                               ha="center", va="center", fontsize=14, color="#666666")
    t_cal_prog = ax_main.text(0.5, 0.04, "", transform=ax_main.transAxes,
                               ha="center", va="bottom", fontsize=9, color="#aaaaaa")

    t_cls_label = ax_main.text(0.5, 0.90, "Predicted Gesture",
                                transform=ax_main.transAxes,
                                ha="center", va="top", fontsize=10,
                                color="#888888", visible=False)
    t_cls_pose  = ax_main.text(0.5, 0.52, "—", transform=ax_main.transAxes,
                                ha="center", va="center", fontsize=52,
                                color="#111111", fontweight="bold", visible=False)
    t_cls_conf  = ax_main.text(0.5, 0.12, "", transform=ax_main.transAxes,
                                ha="center", va="center", fontsize=11,
                                color="#888888", visible=False)

    # ── 右中: 確率バー ────────────────────────────────────────────────
    ax_bars = fig.add_subplot(gs_r[1])
    ax_bars.set_facecolor("white")
    ax_bars.spines["top"].set_visible(False)
    ax_bars.spines["right"].set_visible(False)
    ax_bars.spines["left"].set_visible(False)
    ax_bars.spines["bottom"].set_color("#888888")
    ax_bars.tick_params(colors="#666666", labelsize=7, direction="out", length=2)
    bar_y      = np.arange(N)
    bar_colors = [p["color"] for p in POSES]
    bar_labels = [p["ja"] for p in POSES]
    bars = ax_bars.barh(bar_y, [1.0 / N] * N, color=bar_colors, height=0.52, alpha=0.80)
    ax_bars.set_xlim(0, 1.0)
    ax_bars.set_yticks(bar_y)
    ax_bars.set_yticklabels(bar_labels, fontsize=10)
    ax_bars.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_bars.set_xticklabels(["0", "", "0.5", "", "1.0"])
    ax_bars.set_xlabel("Probability", fontsize=8, color="#666666")
    ax_bars.set_title("Class Probability", fontsize=9,
                       fontweight="bold", color="#111111", loc="left", pad=5)
    ax_bars.set_visible(False)
    bar_texts = [
        ax_bars.text(0.01, i, "", va="center", ha="left",
                     fontsize=8, color="white", fontweight="bold")
        for i in range(N)
    ]

    # ── 右下: ステータス ──────────────────────────────────────────────
    ax_st = fig.add_subplot(gs_r[2])
    ax_st.set_facecolor("white"); ax_st.axis("off")
    t_status  = ax_st.text(0.0, 0.75, "Status:  Connecting...",
                            transform=ax_st.transAxes, fontsize=8, color="#888888")
    t_battery = ax_st.text(0.0, 0.35, "Battery:  —%",
                            transform=ax_st.transAxes, fontsize=8, color="#888888")
    t_esp     = ax_st.text(0.0, 0.0, f"ESP32:  {app['esp_status']}",
                            transform=ax_st.transAxes, fontsize=7, color="#aaaaaa")

    # ── タイトル ──────────────────────────────────────────────────────
    fig.text(0.5, 0.975,
             "Myo Armband — Real-time Gesture Classifier  (脱力 / グー / パー / チョキ)",
             ha="center", va="top", fontsize=11, fontweight="bold", color="#111111")

    # ── 再キャリブレーションボタン (GridSpec外・絶対位置) ─────────────
    # fig.add_axes([left, bottom, width, height]) — figure座標系
    ax_btn = fig.add_axes([0.61, 0.02, 0.35, 0.05])
    btn = mwidgets.Button(
        ax_btn, "再キャリブレーション  (または  R キー)",
        color="#f5f5f5", hovercolor="#d0e8ff",
    )
    btn.label.set_fontsize(9)
    btn.label.set_color("#333333")
    ax_btn.set_visible(False)

    def do_recalibrate():
        reset_calibration()
        ax_bars.set_visible(False)
        ax_btn.set_visible(False)
        t_cls_label.set_visible(False)
        t_cls_pose.set_visible(False)
        t_cls_conf.set_visible(False)
        t_cal_step.set_visible(True)
        t_cal_pose.set_visible(True)
        t_cal_sub.set_visible(True)
        t_cal_prog.set_visible(True)
        fig.canvas.draw_idle()

    btn.on_clicked(lambda _: do_recalibrate())

    # R キーでも再キャリブレーション
    def on_key(event):
        if event.key == "r" and app["phase"] == "classifying":
            do_recalibrate()

    fig.canvas.mpl_connect("key_press_event", on_key)

    # ── アニメーション更新関数 ─────────────────────────────────────────
    def update(_):
        now = time.time()

        # EMG 更新
        for i in range(8):
            lines_emg[i].set_ydata(np.array(emg_buf[i]))
        flat = [v for buf in emg_buf for v in buf]
        if flat:
            peak = max(abs(min(flat)), abs(max(flat)), 10)
            lim  = peak * 1.15
            for ax in ax_emg:
                ax.set_ylim(-lim, lim)

        t_status.set_text(f"Status:  {app['status']}")
        t_battery.set_text(f"Battery:  {app['battery']}%")
        t_esp.set_text(f"ESP32:  {app['esp_status']}")
        phase = app["phase"]

        # ── CONNECTING ────────────────────────────────────────────────
        if phase == "connecting":
            t_cal_step.set_text("接続中...")
            t_cal_pose.set_text("")
            t_cal_sub.set_text("")
            t_cal_prog.set_text("")

        # ── CALIBRATING ───────────────────────────────────────────────
        elif phase == "calibrating":
            idx  = app["cal_idx"]
            sub  = app["cal_sub"]
            pose = POSES[idx]
            elapsed = now - app["cal_t0"]

            prog = "  ".join(
                "●" if i < idx else ("◐" if i == idx else "○")
                for i in range(N)
            )
            t_cal_prog.set_text(f"{prog}   ({idx+1} / {N})")

            if sub == "instruction":
                t_cal_step.set_text("次のポーズをしてください")
                t_cal_pose.set_text(pose["ja"])
                t_cal_pose.set_color(pose["color"])
                t_cal_sub.set_text(f"準備してください...  {T_INSTR - elapsed:.1f}s")
                if elapsed >= T_INSTR:
                    app["cal_sub"] = "collecting"
                    app["cal_t0"]  = now

            elif sub == "collecting":
                t_cal_step.set_text("計測中 — ポーズを維持してください")
                t_cal_pose.set_text(pose["ja"])
                t_cal_pose.set_color(pose["color"])
                remaining = T_COLL - elapsed
                t_cal_sub.set_text(f"計測中...  {remaining:.1f}s")
                app["cal_data"][idx].append(rms_features())

                if elapsed >= T_COLL:
                    print(f"[Cal] {pose['ja']}: {len(app['cal_data'][idx])} samples")
                    if idx + 1 < N:
                        app["cal_idx"] = idx + 1
                        app["cal_sub"] = "instruction"
                        app["cal_t0"]  = now
                    else:
                        app["phase"]   = "training"
                        app["cal_t0"]  = now

        # ── TRAINING ──────────────────────────────────────────────────
        elif phase == "training":
            t_cal_step.set_text("")
            t_cal_pose.set_text("学習中...")
            t_cal_pose.set_color("#111111")
            t_cal_sub.set_text("")
            t_cal_prog.set_text("")

            if app["lda"] is None:
                X = np.vstack([app["cal_data"][i] for i in range(N)])
                y = np.hstack([[i] * len(app["cal_data"][i]) for i in range(N)])
                lda = LinearDiscriminantAnalysis()
                lda.fit(X, y)
                app["lda"] = lda
                print(f"[LDA] Trained on {len(X)} samples")

            if now - app["cal_t0"] > 1.0:
                app["phase"] = "classifying"
                t_cal_step.set_visible(False)
                t_cal_pose.set_visible(False)
                t_cal_sub.set_visible(False)
                t_cal_prog.set_visible(False)
                t_cls_label.set_visible(True)
                t_cls_pose.set_visible(True)
                t_cls_conf.set_visible(True)
                ax_bars.set_visible(True)
                ax_btn.set_visible(True)

        # ── CLASSIFYING ───────────────────────────────────────────────
        elif phase == "classifying":
            feat  = rms_features().reshape(1, -1)
            pred  = int(app["lda"].predict(feat)[0])
            probs = app["lda"].predict_proba(feat)[0].tolist()

            app["hist"].append(pred)
            smooth = int(np.bincount(list(app["hist"]), minlength=N).argmax())
            app["pred"]  = smooth
            app["probs"] = probs

            pose = POSES[smooth]
            t_cls_pose.set_text(pose["ja"])
            t_cls_pose.set_color(pose["color"])
            t_cls_conf.set_text(f"Confidence:  {probs[smooth]*100:.1f}%")

            for i, (bar, prob) in enumerate(zip(bars.patches, probs)):
                bar.set_width(prob)
                bar.set_alpha(0.90 if i == smooth else 0.40)
                bar_texts[i].set_text(f" {prob*100:.0f}%")
                bar_texts[i].set_x(min(prob + 0.01, 0.98))

            # ── ESP32 制御（ジェスチャーが変化した時のみ送信） ────────
            if smooth != app["pred_prev"]:
                app["pred_prev"] = smooth
                cmd = POSES[smooth]["cmd"]
                if cmd:
                    send_esp32(cmd)
                    print(f"[ESP32] → {cmd}  ({pose['ja']})")

    _ani = animation.FuncAnimation(
        fig, update, interval=INTERVAL, blit=False, cache_frame_data=False
    )
    return fig, _ani


# ── エントリポイント ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    # ESP32 接続（別スレッド）
    threading.Thread(target=connect_esp32, daemon=True).start()
    # BLE 接続（別スレッド）
    threading.Thread(target=ble_thread, daemon=True).start()

    fig, ani = build_figure()
    plt.show()
