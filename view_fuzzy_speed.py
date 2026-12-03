
from src.reasoning.fuzzy_speed_controller import FuzzySpeedController

controller = FuzzySpeedController()

print("\nCAMPUSBOT AI - FUZZY SPEED CONTROLLER")
print("-------------------------------------")
print(f"{'Distance':<15}{'Speed (%)':<15}{'Decision'}")
print("-" * 45)

for distance in range(0, 11):

    result = controller.calculate_speed(distance)

    speed = result["speed"]

    if speed < 20:
        decision = "STOP / VERY SLOW"
    elif speed < 80:
        decision = "SLOW DOWN"
    else:
        decision = "NORMAL SPEED"

    print(f"{distance:<15}{speed:<15.2f}{decision}")

print("\nEmergency stop demonstration:")

result = controller.calculate_speed(
    10,
    emergency_stop=True
)

print("Speed:", result["speed"], "%")
print("Message:", result["message"])
