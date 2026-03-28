#!/usr/bin/env python3
"""
macOS向けMyo接続スクリプト
BleakScannerでUUID検索してMyoClientに直接渡す
"""
import asyncio
import logging

from bleak import BleakScanner, BleakClient
from myo import MyoClient
from myo.core import Myo
from myo.types import (
    ClassifierEvent,
    ClassifierMode,
    EMGData,
    EMGDataSingle,
    EMGMode,
    FVData,
    IMUData,
    IMUMode,
    MotionEvent,
    VibrationType,
)

MYO_SERVICE_UUID = "d5060001-a904-deb9-4748-2c7f4a124842"
MYO_DEVICE_UUID = "216967CA-5065-D37C-5F2F-1CDD64C82817"  # macOS CoreBluetooth UUID


class TestClient(MyoClient):
    async def on_aggregated_data(self, ad):
        logging.debug(f"[AGG] {ad}")

    async def on_classifier_event(self, ce: ClassifierEvent):
        logging.info(f"[Gesture] {ce.json()}")

    async def on_emg_data(self, emg: EMGData):
        # 8チャンネルのsEMG生データ
        logging.info(f"[EMG] {emg}")

    async def on_emg_data_aggregated(self, eds: EMGDataSingle):
        logging.debug(f"[EMG-AGG] {eds}")

    async def on_fv_data(self, fvd: FVData):
        logging.debug(f"[FV] {fvd.json()}")

    async def on_imu_data(self, imu: IMUData):
        logging.info(f"[IMU] acc={imu.accelerometer} gyro={imu.gyroscope}")

    async def on_motion_event(self, me: MotionEvent):
        logging.info(f"[Motion] {me.json()}")


async def find_myo_device():
    """macOSのCoreBluetoothではデバイスをUUIDで識別する"""
    logging.info("Scanning for Myo device by service UUID...")

    def is_myo(device, adv):
        uuids = adv.service_uuids or []
        return any(MYO_SERVICE_UUID.lower() in u.lower() for u in uuids)

    # use_bdaddr なしでスキャン（macOS標準）
    device = await BleakScanner.find_device_by_filter(is_myo, timeout=15.0)
    if device:
        logging.info(f"Found Myo: {device.name} @ {device.address}")
        return device

    # フォールバック: UUIDで直接検索
    logging.info(f"Trying direct UUID lookup: {MYO_DEVICE_UUID}")
    device = await BleakScanner.find_device_by_address(MYO_DEVICE_UUID, timeout=15.0)
    if device:
        logging.info(f"Found Myo by UUID: {device.name} @ {device.address}")
    return device


async def main():
    device = await find_myo_device()
    if device is None:
        logging.error("Myo not found. Is it powered on?")
        return

    # MyoClientをインスタンス化してdeviceを手動でセット
    client = TestClient()
    myo = Myo()
    myo._device = device
    client.m = myo

    # BLE接続
    logging.info("Connecting...")
    await client.connect()
    logging.info(f"Connected to {device.name}")

    # バッテリーレベル取得
    battery = await client.battery_level()
    logging.info(f"Battery: {battery}%")

    # サービス一覧
    info = await client.get_services()
    logging.info(f"Services retrieved")

    # セットアップ
    await client.setup(
        classifier_mode=ClassifierMode.ENABLED,
        emg_mode=EMGMode.SEND_FILT,
        imu_mode=IMUMode.SEND_ALL,
    )

    logging.info("Starting data collection for 10 seconds...")
    await client.start()
    await asyncio.sleep(10)
    await client.stop()

    logging.info("Done! Vibrating...")
    await client.vibrate(VibrationType.SHORT)
    await client.disconnect()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)-15s %(levelname)s: %(message)s",
    )
    asyncio.run(main())
