// Robot eye, Arduino Uno R3. One command per newline at 115200 baud.
// Delete the next line to build without the optional distance sensor.
#define USE_VL53L0X

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <avr/interrupt.h>
#include <util/atomic.h>
#ifdef USE_VL53L0X
#include <Adafruit_VL53L0X.h>
#endif

const int PAN_MIN = 30, PAN_MAX = 150;
const int TILT_MIN = 60, TILT_MAX = 110;
const uint8_t PAN_CHANNEL = 0, TILT_CHANNEL = 2;
const uint8_t OUTPUT_PIN = 7, PCA_ADDRESS = 0x40;
const uint16_t SETTLE_MS = 600, GESTURE_STEP_MS = 180;
const uint16_t LASER_WATCHDOG_MS = 2000;
const uint8_t SERVO_HZ = 50;

Adafruit_PWMServoDriver pwm(PCA_ADDRESS);
bool pwmReady = false;
#ifdef USE_VL53L0X
Adafruit_VL53L0X rangeSensor;
bool rangeReady = false;
#endif

int pan = 90, tilt = 90;
unsigned long poseTime = 0;
bool neutralConfirmed = false, pulseArmed = true;
char gesture = 0;
uint8_t gestureStep = 0;
int basePan, baseTilt;
unsigned long gestureTime = 0;
char line[48];
uint8_t lineLength = 0;
bool discardLine = false;

// Timer1 is dedicated to a one-shot cutoff on the Uno. Repeated commands
// cannot extend a pulse. D7 goes low even if the foreground loop stalls.
ISR(TIMER1_COMPA_vect) {
  digitalWrite(OUTPUT_PIN, LOW);
  TCCR1B = 0;
  TIMSK1 &= ~_BV(OCIE1A);
}

void outputOff() {
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    digitalWrite(OUTPUT_PIN, LOW);
    TCCR1B = 0;
    TIMSK1 &= ~_BV(OCIE1A);
  }
}

void startPulse() {
  const uint32_t ticks = (F_CPU / 1024UL) * LASER_WATCHDOG_MS / 1000UL;
  static_assert(ticks > 0 && ticks <= 65536UL, "Watchdog exceeds Timer1 range");
  pulseArmed = false;
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    TCCR1A = 0;
    TCCR1B = 0;
    TCNT1 = 0;
    OCR1A = ticks - 1;
    TIFR1 = _BV(OCF1A);
    TIMSK1 |= _BV(OCIE1A);
    TCCR1B = _BV(WGM12) | _BV(CS12) | _BV(CS10);
    digitalWrite(OUTPUT_PIN, HIGH);
  }
}

void errorReply(const __FlashStringHelper *reason) {
  outputOff();
  Serial.print(F("ERR "));
  Serial.println(reason);
}

bool devicePresent(uint8_t address) {
  Wire.beginTransmission(address);
  return Wire.endTransmission() == 0;
}

// Nominal 1.0-2.0 ms for 0-180 degrees. Software angle limits further
// restrict travel. Physical angles and settling require bench verification.
uint16_t servoTicks(int degrees) {
  return (1000UL + (uint32_t)degrees * 1000UL / 180UL) * 4096UL * SERVO_HZ / 1000000UL;
}

bool writePose(int requestedPan, int requestedTilt) {
  outputOff();
  const int nextPan = constrain(requestedPan, PAN_MIN, PAN_MAX);
  const int nextTilt = constrain(requestedTilt, TILT_MIN, TILT_MAX);
  if (!pwmReady || pwm.setPWM(PAN_CHANNEL, 0, servoTicks(nextPan)) ||
      pwm.setPWM(TILT_CHANNEL, 0, servoTicks(nextTilt))) {
    pwmReady = false;
    neutralConfirmed = false;
    gesture = 0;
    return false;
  }
  pan = nextPan;
  tilt = nextTilt;
  poseTime = millis();
  return true;
}

bool writeGestureOffset(int offset) {
  return writePose(basePan + (gesture == 'S' ? offset : 0),
                   baseTilt + (gesture == 'N' ? offset : 0));
}

void serviceGesture() {
  if (!gesture || millis() - gestureTime < GESTURE_STEP_MS) return;
  const int offset = gestureStep == 1 ? -8 : 0;
  if (!writeGestureOffset(offset)) return;  // Fault stays latched until reset.
  gestureTime = millis();
  if (++gestureStep == 3) gesture = 0;
}

void reportDistance() {
  outputOff();
#ifdef USE_VL53L0X
  if (!gesture && rangeReady && devicePresent(VL53L0X_I2C_ADDR) &&
      rangeSensor.startRange()) {
    const unsigned long start = millis();
    while (millis() - start < 200) {
      if (rangeSensor.isRangeComplete()) {
        if (rangeSensor.Status != VL53L0X_ERROR_NONE) break;
        const uint16_t mm = rangeSensor.readRangeResult();
        if (rangeSensor.Status == VL53L0X_ERROR_NONE &&
            rangeSensor.readRangeStatus() == 0 && mm != 0 && mm != 0xffff) {
          Serial.print(F("D "));
          Serial.println(mm);
          return;
        }
        break;
      }
      delay(2);
    }
  }
#endif
  Serial.println(F("D NA"));
}

// Saturate while parsing, so long digit strings cannot overflow AVR int.
bool parseAngle(const char *token, int &angle) {
  if (!token) return false;
  const bool negative = *token == '-';
  if (negative || *token == '+') ++token;
  if (!*token) return false;
  int value = 0;
  while (*token) {
    if (*token < '0' || *token > '9') return false;
    const int next = value * 10 + (*token - '0');
    value = min(181, next);
    ++token;
  }
  angle = negative ? -value : value;
  return true;
}

void command(char *text) {
  char *cursor;
  char *name = strtok_r(text, " \t", &cursor);
  if (!name || name[1]) return errorReply(F("command"));
  char *first = strtok_r(NULL, " \t", &cursor);
  char *second = strtok_r(NULL, " \t", &cursor);
  char *extra = strtok_r(NULL, " \t", &cursor);

  if (*name == 'L') {
    if (!first || first[1] || second) return errorReply(F("use L 0 or L 1"));
    if (*first == '0') {
      outputOff();
      pulseArmed = true;
    } else if (*first == '1') {
      if (!pulseArmed) return errorReply(F("send L 0 to rearm"));
      if (!pwmReady || !neutralConfirmed || gesture || millis() - poseTime < SETTLE_MS)
        return errorReply(F("center with C and wait"));
      if (!devicePresent(PCA_ADDRESS)) {
        pwmReady = false;
        return errorReply(F("PCA9685 unavailable"));
      }
      startPulse();
    } else {
      return errorReply(F("use L 0 or L 1"));
    }
    Serial.println(F("OK L"));
    return;
  }

  if (*name == 'A' || *name == 'C') {
    int nextPan = 90, nextTilt = 90;
    if ((*name == 'C' && first) ||
        (*name == 'A' && (extra || !parseAngle(first, nextPan) || !parseAngle(second, nextTilt)))) {
      return errorReply(F("angle arguments"));
    }
    gesture = 0;
    if (!writePose(nextPan, nextTilt)) return errorReply(F("PCA9685 unavailable"));
    neutralConfirmed = *name == 'C';
    Serial.print(F("OK "));
    Serial.print(*name);
    Serial.print(' ');
    Serial.print(pan);
    Serial.print(' ');
    Serial.println(tilt);
    return;
  }

  if (first) return errorReply(F("unexpected arguments"));
  if (*name == 'N' || *name == 'S') {
    if (gesture) return errorReply(F("gesture busy"));
    basePan = pan;
    baseTilt = tilt;
    gesture = *name;
    neutralConfirmed = false;
    if (!writeGestureOffset(8)) return errorReply(F("PCA9685 unavailable"));
    gestureTime = millis();
    gestureStep = 1;
    Serial.print(F("OK "));
    Serial.println(*name);
  } else if (*name == 'D') {
    reportDistance();
  } else if (*name == '?') {
    Serial.print(F("OK C A L N S D ? PCA="));
    Serial.println(pwmReady ? F("ready") : F("fault"));
  } else {
    errorReply(F("command"));
  }
}

void setup() {
  digitalWrite(OUTPUT_PIN, LOW);
  pinMode(OUTPUT_PIN, OUTPUT);
  outputOff();
  Serial.begin(115200);
  Wire.begin();
  Wire.setWireTimeout(5000, true);
  pwmReady = pwm.begin();
  if (pwmReady) {
    pwm.setPWMFreq(SERVO_HZ);
    // At the driver's default 25 MHz reference, 50 Hz needs prescale 121.
    pwmReady = pwm.readPrescale() == 121;
    writePose(90, 90);
  }
#ifdef USE_VL53L0X
  rangeReady = devicePresent(VL53L0X_I2C_ADDR) && rangeSensor.begin();
#endif
  Serial.println(F("OK ready robot_eye"));
}

void loop() {
  serviceGesture();
  // Reserve space for the longest reply before dispatching a command. The
  // Timer1 cutoff runs independently of serial traffic and I2C transactions.
  if (!Serial.available() || Serial.availableForWrite() < 44) return;
  const int byteRead = Serial.read();
  if (byteRead == '\n') {
    if (discardLine) {
      errorReply(F("invalid line"));
    } else {
      if (lineLength && line[lineLength - 1] == '\r') --lineLength;
      line[lineLength] = '\0';
      command(line);
    }
    lineLength = 0;
    discardLine = false;
  } else if (!discardLine) {
    if (lineLength >= sizeof(line) - 1 ||
        (byteRead != '\t' && byteRead != '\r' && (byteRead < 32 || byteRead > 126))) {
      outputOff();
      discardLine = true;
    } else {
      line[lineLength++] = byteRead;
    }
  }
}
