// Scissor-lift stepper controller: Arduino UNO Q, STM32U585 (MCU) side.
//
// Generates STEP/DIR pulses for two BigTreeTech TMC2209 drivers with a trapezoidal
// speed profile. Both motors move together and finish at the same time: the motor
// with the longer move sets the pace, the other is stepped proportionally (DDA).
//
// Timing: stepping runs in its own thread, one priority level below Bridge's thread.
// It busy-waits between steps for accurate timing, and Bridge can still interrupt it
// to answer "status" or "stop" during a move. (Stepping from loop() would be capped
// near 1000 steps/s: the Bridge library sleeps 1 ms every time loop() returns.)
//
// The Linux side (python/main.py) sends text commands with Bridge.call("motor", line):
//   "en <m> <0|1>"                           enable/disable driver m (0 = a, 1 = b)
//   "setpos <m> <steps>"                     redefine position of motor m
//   "inv <m> <0|1>"                          reverse motor m's DIR pin (1 = reversed)
//   "move <ta> <tb> <max_sps> <accel> <lim>" absolute targets (steps), speed (steps/s),
//                                            accel (steps/s^2), lim=1 stops a motor
//                                            moving toward home when its switch closes
//   "stop"                                   decelerate to a stop
//   "halt"                                   stop immediately (may lose steps at speed)
//   "status"                                 -> "ok busy pos_a pos_b lim_a lim_b en_a en_b halted_mask max_late_us"
//                                               lim: -1 = no switch, 0 = open, 1 = pressed
// Replies start with "ok" or "err".

#include <Arduino_RouterBridge.h>

// ---- Pins (UNO Q header, 3.3 V logic). D0/D1 are the serial port; leave them free.
struct Motor {
  uint8_t stepPin, dirPin, enPin;
  int8_t limitPin;          // -1 = no limit switch. Switch: normally open, pin -> GND
  bool invertDir;           // flip if "+" steps retract instead of extend
  // runtime state
  long position = 0;
  bool enabled = false;
  long count = 0, done = 0, accum = 0;  // per-move DDA state
  int dir = 1;
  bool halted = false;
};

Motor motors[2] = {
  // step dir en  limit  invert
  {2, 3, 4, -1, false},    // motor a   (suggested limit pin: 8)
  {5, 6, 7, -1, false},    // motor b   (suggested limit pin: 9)
};

// ---- Move state. Shared by the step thread and Bridge's thread: hold motionLock.
struct k_mutex motionLock;
bool busy = false;
bool stopOnLimit = true;
long masterTotal = 0;       // steps of the longest move (DDA denominator)
long profileEnd = 0;        // master step count where the move ends (shrinks on "stop")
long masterIndex = 0;       // master steps done
float maxSps = 1000, accelSps2 = 4000;
uint32_t nextStepAt = 0;
uint32_t maxLateUs = 0;

static bool atLimit(const Motor &m) {
  return m.limitPin >= 0 && digitalRead(m.limitPin) == LOW;
}

static float speedAt(long i) {
  float v = maxSps;
  float up = sqrtf(2.0f * accelSps2 * (i + 0.5f));
  float down = sqrtf(2.0f * accelSps2 * ((float)(profileEnd - i) - 0.5f));
  if (up < v) v = up;
  if (down < v) v = down;
  return v < 1.0f ? 1.0f : v;
}

static void setEnabled(Motor &m, bool on) {
  digitalWrite(m.enPin, on ? LOW : HIGH);   // TMC2209 EN is active low
  m.enabled = on;
}

static void masterStep() {
  masterIndex++;
  for (Motor &m : motors) {
    if (m.halted || m.done >= m.count) continue;
    m.accum += m.count;
    if (m.accum < masterTotal) continue;
    m.accum -= masterTotal;
    if (stopOnLimit && m.dir < 0 && atLimit(m)) {
      m.halted = true;
      continue;
    }
    digitalWrite(m.stepPin, HIGH);          // TMC2209 needs >100 ns high; digitalWrite is slower than that
    digitalWrite(m.stepPin, LOW);
    m.position += m.dir;
    m.done++;
  }
}

// Take the next step if it is due. Call with motionLock held.
void serviceStep() {
  if (!busy) return;
  uint32_t now = micros();
  if ((int32_t)(now - nextStepAt) < 0) return;
  uint32_t late = now - nextStepAt;
  if (late > maxLateUs) maxLateUs = late;

  masterStep();
  if (masterIndex >= profileEnd) {
    busy = false;
    return;
  }
  uint32_t interval = (uint32_t)(1e6f / speedAt(masterIndex));
  // If we fell behind, slip the schedule rather than bursting catch-up steps (which can stall the motor)
  nextStepAt = (late > 500 ? now : nextStepAt) + interval;
}

static String startMove(long ta, long tb, float sps, float acc, bool lim) {
  if (busy) return "err busy";
  if (sps <= 0 || acc <= 0) return "err speed and accel must be > 0";
  long targets[2] = {ta, tb};
  long longest = 0;
  for (int k = 0; k < 2; k++) {
    Motor &m = motors[k];
    long delta = targets[k] - m.position;
    if (delta != 0 && !m.enabled) return String("err motor ") + (k == 0 ? "a" : "b") + " disabled";
    m.dir = delta >= 0 ? 1 : -1;
    m.count = delta >= 0 ? delta : -delta;
    m.done = 0;
    m.halted = false;
    if (m.count > longest) longest = m.count;
  }
  if (longest == 0) return "ok";
  for (Motor &m : motors) {
    m.accum = longest / 2;
    digitalWrite(m.dirPin, ((m.dir > 0) != m.invertDir) ? HIGH : LOW);
  }
  delayMicroseconds(5);                     // DIR setup time before the first STEP edge
  masterTotal = profileEnd = longest;
  masterIndex = 0;
  maxSps = sps;
  accelSps2 = acc;
  stopOnLimit = lim;
  maxLateUs = 0;
  nextStepAt = micros() + (uint32_t)(1e6f / speedAt(0));
  busy = true;
  return "ok";
}

static void decelerateToStop() {
  if (!busy) return;
  float v = speedAt(masterIndex);
  long stopSteps = (long)(v * v / (2.0f * accelSps2)) + 1;
  if (masterIndex + stopSteps < profileEnd) profileEnd = masterIndex + stopSteps;
}

// ---- Command parsing helpers
static bool nextLong(const char *&p, long &out) {
  char *end;
  out = strtol(p, &end, 10);
  if (end == p) return false;
  p = end;
  return true;
}

static bool nextFloat(const char *&p, float &out) {
  char *end;
  out = (float)strtod(p, &end);
  if (end == p) return false;
  p = end;
  return true;
}

static bool startsWord(const char *&p, const char *word) {
  size_t n = strlen(word);
  if (strncmp(p, word, n) != 0 || (p[n] != '\0' && p[n] != ' ')) return false;
  p += n;
  return true;
}

static String handleCommand(const char *p) {
  while (*p == ' ') p++;
  if (startsWord(p, "status")) {
    String r = "ok ";
    r += busy ? "1 " : "0 ";
    r += String(motors[0].position) + " " + String(motors[1].position) + " ";
    for (Motor &m : motors) r += String(m.limitPin < 0 ? -1 : (atLimit(m) ? 1 : 0)) + " ";
    for (Motor &m : motors) r += m.enabled ? "1 " : "0 ";
    r += String((motors[0].halted ? 1 : 0) | (motors[1].halted ? 2 : 0)) + " ";
    r += String((long)maxLateUs);
    return r;
  }
  if (startsWord(p, "move")) {
    long ta, tb, lim;
    float sps, acc;
    if (!nextLong(p, ta) || !nextLong(p, tb) || !nextFloat(p, sps) || !nextFloat(p, acc) || !nextLong(p, lim))
      return "err usage: move <ta> <tb> <max_sps> <accel> <lim 0|1>";
    return startMove(ta, tb, sps, acc, lim != 0);
  }
  if (startsWord(p, "stop")) { decelerateToStop(); return "ok"; }
  if (startsWord(p, "halt")) { busy = false; return "ok"; }
  if (startsWord(p, "en")) {
    long m, on;
    if (!nextLong(p, m) || !nextLong(p, on) || m < 0 || m > 1) return "err usage: en <0|1> <0|1>";
    setEnabled(motors[m], on != 0);
    return "ok";
  }
  if (startsWord(p, "inv")) {
    long m, on;
    if (!nextLong(p, m) || !nextLong(p, on) || m < 0 || m > 1) return "err usage: inv <0|1> <0|1>";
    if (busy) return "err busy";
    motors[m].invertDir = on != 0;
    return "ok";
  }
  if (startsWord(p, "setpos")) {
    long m, pos;
    if (!nextLong(p, m) || !nextLong(p, pos) || m < 0 || m > 1) return "err usage: setpos <0|1> <steps>";
    if (busy) return "err busy";
    motors[m].position = pos;
    return "ok";
  }
  return String("err unknown command: ") + p;
}

// Bridge handler (runs in Bridge's thread)
String motor_cmd(String line) {
  char buf[128];
  line.toCharArray(buf, sizeof(buf));
  k_mutex_lock(&motionLock, K_FOREVER);
  String reply = handleCommand(buf);
  k_mutex_unlock(&motionLock);
  return reply;
}

// ---- Step thread
#define STEP_THREAD_STACK_SIZE 1024
#ifdef K_FP_REGS
#define STEP_THREAD_OPTIONS K_FP_REGS     // the profile math uses the FPU
#else
#define STEP_THREAD_OPTIONS 0
#endif
struct k_thread stepThreadData;

static void stepThread(void *, void *, void *) {
  while (true) {
    k_mutex_lock(&motionLock, K_FOREVER);
    bool moving = busy;
    uint32_t due = nextStepAt;
    k_mutex_unlock(&motionLock);
    if (!moving) {
      k_msleep(1);
      continue;
    }
    while ((int32_t)(micros() - due) < 0) {
      // busy-wait: Bridge's higher-priority thread still preempts us when it has work
    }
    k_mutex_lock(&motionLock, K_FOREVER);
    serviceStep();
    k_mutex_unlock(&motionLock);
  }
}

void setup() {
  k_mutex_init(&motionLock);
  for (Motor &m : motors) {
    pinMode(m.stepPin, OUTPUT);
    pinMode(m.dirPin, OUTPUT);
    pinMode(m.enPin, OUTPUT);
    digitalWrite(m.stepPin, LOW);
    setEnabled(m, false);
    if (m.limitPin >= 0) pinMode(m.limitPin, INPUT_PULLUP);
  }

  k_thread_stack_t *stack = k_thread_stack_alloc(STEP_THREAD_STACK_SIZE, 0);
  if (stack) {
    k_tid_t tid = k_thread_create(&stepThreadData, stack, STEP_THREAD_STACK_SIZE, stepThread,
                                  NULL, NULL, NULL, UPDATE_THREAD_PRIORITY + 1, STEP_THREAD_OPTIONS, K_NO_WAIT);
    k_thread_name_set(tid, "stepper");
  }

  Bridge.begin();
  Bridge.provide("motor", motor_cmd);
}

void loop() {
  // Nothing to do: stepping has its own thread and Bridge handles commands.
}
