from gpiozero import AngularServo
from time import sleep

servo = AngularServo(
    12,
    min_angle=0,
    max_angle=240,
    initial_angle=120,
    min_pulse_width=0.0008,
    max_pulse_width=0.0022,
    frame_width=0.020
)

try:
    for angle in [120, 240, 120, 0, 120, 240, 120]:
        print(f"Servo: {angle} do")

        servo.angle = angle
        sleep(0.1)

        servo.detach()
        print("Da ngat PWM")

        sleep(3)

finally:
    servo.close()