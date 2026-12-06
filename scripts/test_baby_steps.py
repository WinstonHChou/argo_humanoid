import time
import numpy as np
from hiwonder_bus import SerialBus, Servo, move_sync, read_telemetry

bus = SerialBus(
    device="/dev/ttyACM0",
    read_timeout_ms=50,
    write_timeout_ms=100,
)
servos = [Servo(bus, 11), Servo(bus, 12), Servo(bus, 13), Servo(bus, 14), Servo(bus, 15),
          Servo(bus, 21), Servo(bus, 22), Servo(bus, 23), Servo(bus, 24), Servo(bus, 25)]
angles1 = [150.0, 90.0, 70.0, 120.0, 180.0, 150.0, 90.0, 70.0, 120.0, 60.0]
#angles11 = (np.array(angles1) + np.array([0.0, 0.0, -50.0, 0.0, 30.0, 0.0, 0.0, -50.0, 0.0, -30.0])).tolist()
angles0 = [120.0, 120.0, 120.0, 120.0, 120.0, 120.0, 120.0, 120.0, 120.0, 120.0]
perturbation = [-0.0, 0.0, 3.0, 0.0, 5.0, -0.0, 0.0, -0.0, 0.0, 5.0]
move1 = (np.array(angles1) + np.array(perturbation)).tolist()
move2 = (np.array(angles1) - np.array(perturbation)).tolist()

try:
    print("Adapter advisory:", bus.last_hint())

    for servo in servos:
        servo.initialize()

        print(servo.get_commanded_angle())        # cache, no wire traffic
        print(servo.get_physical_angle(poll_hardware=True))
        print("Torque:", servo.is_torque_enabled(True))
        print("Motor mode:", servo.is_motor_mode(True))
        print("Angle limits:", servo.get_angle_limits(True))
        print("Voltage limits:", servo.get_vin_limits(True))
        print("Temperature limit:", servo.get_temp_limit(True))

    move_sync(bus, servos, angles1, time_ms=400, start=True)
    time.sleep(0.4)
    #move_sync(bus, servos, angles11, time_ms=200, start=True)
    #time.sleep(0.2)
    for _ in range(10):
        move_sync(bus, servos, move1, time_ms=50, start=True)
        time.sleep(0.1)
        move_sync(bus, servos, move2, time_ms=50, start=True)
        time.sleep(0.1)

    move_sync(bus, servos, angles0, time_ms=1000, start=True)
    for _ in range(5):
        started = time.monotonic()
        samples = read_telemetry(bus, servos)
        elapsed_ms = (time.monotonic() - started) * 1000
        print(samples, f"{elapsed_ms:.2f} ms")
        time.sleep(0.2)

    print(bus.stats())
finally:
    bus.close()
