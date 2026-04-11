import pickle
import math
import sys
import tkinter as tk
from tkinter import filedialog


def sigmoid(x):
    x = max(-500.0, min(500.0, x))
    return 1 / (1 + math.exp(-x))


# =============================================
# LOAD THE MODEL
# =============================================

print("A window will open. Select your saved model file.")

root = tk.Tk()
root.withdraw()

load_path = filedialog.askopenfilename(
    title="Select your trained model",
    filetypes=[("Model file", "*.pkl")]
)

if load_path == "":
    print("No file selected. Quitting.")
    sys.exit()

with open(load_path, "rb") as f:
    model = pickle.load(f)

print(f"Model loaded from: {load_path}")

hidden_layer  = model["hidden_layer"]
output_neuron = model["output_neuron"]
bias_hidden   = model["bias_hidden"]
bias_output   = model["bias_output"]

print("\nLoaded Weights and Biases:")
for i, neuron_weights in enumerate(hidden_layer):
    print(f"  hidden_layer[{i}] weights = {neuron_weights[0]:.5f}, {neuron_weights[1]:.5f}  |  bias = {bias_hidden[i]:.5f}")
print(f"  output_neuron weights  = {[f'{w:.5f}' for w in output_neuron]}  |  bias = {bias_output:.5f}")


# =============================================
# HELPER — interpret rain probability
# =============================================

def interpret(score):
    if score >= 0.65:
        return "Very likely to rain 🌧️  (confidence: high)"
    elif score >= 0.45:
        return "Possible rain 🌦️  (confidence: low — borderline)"
    elif score >= 0.25:
        return "Unlikely to rain 🌤️  (confidence: low — borderline)"
    else:
        return "Very unlikely to rain ☀️  (confidence: high)"


# =============================================
# TESTING LOOP
# =============================================

while True:
    answer = input("\nDo you want to test the network? [y/n]: ")

    if answer.lower() != "y":
        print("Program ending.")
        break

    # Inputs are already 0.0–1.0, matching training data format
    try:
        humidity    = float(input("Enter humidity    (0.00 – 1.00): "))
        cloud_cover = float(input("Enter cloud cover (0.00 – 1.00): "))
    except ValueError:
        print("Invalid input. Please enter decimal numbers like 0.65")
        continue

    # Clamp to valid range
    humidity    = max(0.0, min(1.0, humidity))
    cloud_cover = max(0.0, min(1.0, cloud_cover))

    inputs = [humidity, cloud_cover]

    # --- Forward pass: hidden layer ---
    hidden_outputs = []
    for i, neuron_weights in enumerate(hidden_layer):
        neuron_sum = sum(inputs[j] * neuron_weights[j] for j in range(2)) + bias_hidden[i]
        hidden_outputs.append(sigmoid(neuron_sum))

    # --- Forward pass: output neuron ---
    output_sum = sum(hidden_outputs[i] * output_neuron[i] for i in range(4)) + bias_output
    output     = sigmoid(output_sum)

    print(f"\n  Humidity    : {humidity:.2f}")
    print(f"  Cloud cover : {cloud_cover:.2f}")
    print(f"  Rain score  : {output:.4f}")
    print(f"  Prediction  : {interpret(output)}")