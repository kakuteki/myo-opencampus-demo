/**
 * ESP32 Servo Controller
 * Serial commands: "OPEN\n" → 全サーボ開く / "CLOSE\n" → 全サーボ閉じる
 *
 * Servo pins: D27, D26, D25, D33, D32, D4, D5, D18, D19, D21
 * ※ D35 は入力専用ピンのためサーボ出力不可 → 除外
 */

#include <ESP32Servo.h>

// サーボピン (D35は入力専用のため除外)
const int PINS[]  = {27, 26, 25, 33, 32, 4, 5, 18, 19, 21};
const int N       = sizeof(PINS) / sizeof(PINS[0]);

const int ANGLE_OPEN  = 0;    // パー：サーボ開き角度
const int ANGLE_CLOSE = 180;  // グー：サーボ閉じ角度

Servo servos[10];

void setAll(int angle) {
  for (int i = 0; i < N; i++)
    servos[i].write(angle);
}

void setup() {
  Serial.begin(115200);
  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);

  for (int i = 0; i < N; i++) {
    servos[i].setPeriodHertz(50);
    servos[i].attach(PINS[i], 500, 2400);
  }

  setAll(ANGLE_OPEN);
  Serial.println("READY");
}

void loop() {
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();

    if (cmd == "OPEN") {
      setAll(ANGLE_OPEN);
      Serial.println("OK:OPEN");
    } else if (cmd == "CLOSE") {
      setAll(ANGLE_CLOSE);
      Serial.println("OK:CLOSE");
    } else if (cmd == "PING") {
      Serial.println("PONG");
    }
  }
}
