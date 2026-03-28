#!/usr/bin/env python3
import argparse
import asyncio
import logging

from myo import MyoClient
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


class TestClient(MyoClient):
    async def on_aggregated_data(self, ad):
        logging.debug(f"[AGG] {ad}")

    async def on_classifier_event(self, ce: ClassifierEvent):
        logging.info(f"[Classifier] {ce.json()}")

    async def on_emg_data(self, emg: EMGData):
        logging.info(f"[EMG] {emg}")

    async def on_emg_data_aggregated(self, eds: EMGDataSingle):
        logging.debug(f"[EMG-AGG] {eds}")

    async def on_fv_data(self, fvd: FVData):
        logging.debug(f"[FV] {fvd.json()}")

    async def on_imu_data(self, imu: IMUData):
        logging.info(f"[IMU] {imu.json()}")

    async def on_motion_event(self, me: MotionEvent):
        logging.info(f"[Motion] {me.json()}")


async def main(args):
    logging.info("Connecting to Myo...")

    sc = await TestClient.with_device(mac=args.mac)

    info = await sc.get_services()
    logging.info(f"Services: {info}")

    await sc.setup(
        classifier_mode=ClassifierMode.ENABLED,
        emg_mode=EMGMode.SEND_FILT,
        imu_mode=IMUMode.SEND_ALL,
    )

    logging.info(f"Starting data collection for {args.seconds} seconds...")
    await sc.start()
    await asyncio.sleep(args.seconds)
    await sc.stop()

    logging.info("Done!")
    await sc.vibrate(VibrationType.SHORT)
    await sc.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mac", default="216967CA-5065-D37C-5F2F-1CDD64C82817")
    parser.add_argument("--seconds", default=5, type=int)
    parser.add_argument("-d", "--debug", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)-15s %(levelname)s: %(message)s",
    )

    asyncio.run(main(args))
