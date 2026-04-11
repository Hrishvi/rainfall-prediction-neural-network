import pickle       # Used to load the saved model file from disk
import math         # Needed for the sigmoid math (math.exp)
import sys          # Used to quit the program cleanly
import tkinter as tk                  # Creates the file picker window
from tkinter import filedialog        # The part that opens the "choose a file" dialog


# =============================================
# SIGMOID FUNCTION
# =============================================
# After the neuron adds up all its inputs, we pass the result
# through this function. It squashes any number — no matter how
# big or small — into a value between 0.0 and 1.0.
#
# Why? Because we want the output to feel like a probability:
#   close to 0.0 = very unlikely to rain
#   close to 1.0 = very likely to rain
#
# The clamp (max/min) just prevents a math overflow crash
# for extremely large or small numbers.
def sigmoid(x):
    x = max(-500.0, min(500.0, x))
    return 1 / (1 + math.exp(-x))


# =============================================
# LOAD THE MODEL
# =============================================
# A trained model is just the weights and biases the network
# learned during training — saved to a file so we don't have
# to retrain every time.
#
# Here we open a file picker window so the user can select
# their saved model (.pkl file) visually.

print("A window will open. Select your saved model file.")

root = tk.Tk()
root.withdraw()  # Hides the blank Tkinter window — we only want the dialog

load_path = filedialog.askopenfilename(
    title="Select your trained model",
    filetypes=[("Model file", "*.pkl")]
)

# If the user closes the window without choosing a file, quit gracefully
if load_path == "":
    print("No file selected. Quitting.")
    sys.exit()

# Open the file and load the model data back into Python
with open(load_path, "rb") as f:   # "rb" = read in binary mode (required for pickle)
    model = pickle.load(f)

print(f"Model loaded from: {load_path}")

# Pull out each piece of the model from the dictionary that was saved
hidden_layer  = model["hidden_layer"]   # Weights for the 4 hidden neurons
output_neuron = model["output_neuron"]  # Weights connecting hidden layer to the output
bias_hidden   = model["bias_hidden"]    # One bias value per hidden neuron
bias_output   = model["bias_output"]    # One bias value for the output neuron

# Print the loaded weights so the user can see what was inside the file
print("\nLoaded Weights and Biases:")
for i, neuron_weights in enumerate(hidden_layer):
    print(f"  hidden_layer[{i}] weights = {neuron_weights[0]:.5f}, {neuron_weights[1]:.5f}  |  bias = {bias_hidden[i]:.5f}")
print(f"  output_neuron weights  = {[f'{w:.5f}' for w in output_neuron]}  |  bias = {bias_output:.5f}")


# =============================================
# HELPER — INTERPRET THE RAIN SCORE
# =============================================
# The network outputs a raw number between 0.0 and 1.0.
# This function translates that number into something
# a human can actually understand.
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
# This keeps running so the user can test as many
# input combinations as they like without restarting.

while True:

    answer = input("\nDo you want to test the network? [y/n]: ")
    if answer.lower() != "y":
        print("Program ending.")
        break

    # Ask the user to enter the two inputs the model was trained on.
    # Both values must be between 0.0 and 1.0 (just like the training data).
    try:
        humidity    = float(input("Enter humidity    (0.00 – 1.00): "))
        cloud_cover = float(input("Enter cloud cover (0.00 – 1.00): "))
    except ValueError:
        # If the user types "abc" instead of a number, catch it and ask again
        print("Invalid input. Please enter decimal numbers like 0.65")
        continue

    # Safety clamp: if someone enters 1.5 or -0.3, bring it back into range
    humidity    = max(0.0, min(1.0, humidity))
    cloud_cover = max(0.0, min(1.0, cloud_cover))

    inputs = [humidity, cloud_cover]


    # ---- FORWARD PASS: HIDDEN LAYER ----
    # Each of the 4 hidden neurons looks at both inputs,
    # multiplies each one by its learned weight, adds a bias,
    # then passes the result through sigmoid to get its output.
    #
    # Think of each hidden neuron as a specialist asking
    # a slightly different question about the inputs.

    hidden_outputs = []
    for i, neuron_weights in enumerate(hidden_layer):
        # Weighted sum: (humidity × w0) + (cloud_cover × w1) + bias
        neuron_sum = sum(inputs[j] * neuron_weights[j] for j in range(2)) + bias_hidden[i]
        # Pass through sigmoid to squash the result between 0 and 1
        hidden_outputs.append(sigmoid(neuron_sum))


    # ---- FORWARD PASS: OUTPUT NEURON ----
    # The output neuron takes the 4 hidden outputs,
    # multiplies each by its own learned weight, adds a bias,
    # then passes through sigmoid one final time.
    #
    # This final value is the rain probability prediction.

    output_sum = sum(hidden_outputs[i] * output_neuron[i] for i in range(4)) + bias_output
    output     = sigmoid(output_sum)


    # Print the result in a clear, readable format
    print(f"\n  Humidity    : {humidity:.2f}")
    print(f"  Cloud cover : {cloud_cover:.2f}")
    print(f"  Rain score  : {output:.4f}")      # The raw number the network produced
    print(f"  Prediction  : {interpret(output)}")  # The human-readable interpretation
