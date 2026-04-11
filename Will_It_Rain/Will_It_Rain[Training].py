import random
import math
import pickle
import tkinter as tk
from tkinter import filedialog


# =============================================
# TRAINING DATA
# Each row is: [Value1, Value2, Target]
# All values are between 0.0 and 1.0
# =============================================

training_data = [
    [0.45, 0.12, 0.00],
    [0.48, 0.18, 0.02],
    [0.50, 0.25, 0.04],
    [0.52, 0.30, 0.06],
    [0.55, 0.45, 0.14],
    [0.57, 0.50, 0.18],
    [0.60, 0.55, 0.23],
    [0.62, 0.58, 0.27],
    [0.60, 0.68, 0.33],
    [0.62, 0.72, 0.40],
    [0.64, 0.76, 0.48],
    [0.65, 0.80, 0.55],
    [0.66, 0.83, 0.62],
    [0.68, 0.86, 0.68],
    [0.68, 0.72, 0.55],
    [0.70, 0.74, 0.60],
    [0.72, 0.76, 0.65],
    [0.74, 0.78, 0.70],
    [0.72, 0.20, 0.06],  # outlier — low clouds, moderate humidity
    [0.48, 0.75, 0.10],  # outlier — high clouds, low humidity
]


# =============================================
# SIGMOID FUNCTION
# =============================================

def sigmoid(x):
    x = max(-500.0, min(500.0, x))
    return 1 / (1 + math.exp(-x))


# =============================================
# XAVIER WEIGHT INITIALISATION
# =============================================

def xavier(num_inputs):
    limit = math.sqrt(1.0 / num_inputs)
    return random.uniform(-limit, limit)


# =============================================
# NETWORK SETUP
# 2 inputs → 4 hidden neurons → 1 output
# =============================================

def fresh_network():
    """Initialise a brand-new set of random weights and biases."""
    hidden_layer  = [[xavier(2), xavier(2)] for _ in range(4)]
    output_neuron = [xavier(4) for _ in range(4)]
    bias_hidden   = [0.0] * 4
    bias_output   = 0.0
    return hidden_layer, output_neuron, bias_hidden, bias_output


# =============================================
# HYPERPARAMETERS
# =============================================

initial_learning_rate = 0.1      # starting step size
lr_decay              = 0.95     # gentle decay applied every 1000 epochs
stop_loss             = 0.0001    # viable convergence target for this dataset
patience              = 8000     # epochs without improvement before restart


# =============================================
# STATE
# =============================================

hidden_layer, output_neuron, bias_hidden, bias_output = fresh_network()

best_loss          = float('inf')
best_hidden_layer  = None
best_output_neuron = None
best_bias_hidden   = None
best_bias_output   = None

learning_rate     = initial_learning_rate
epochs_no_improve = 0
last_best_loss    = float('inf')
restart_count     = 0
epoch             = 0


# =============================================
# TRAINING LOOP — runs until convergence
# =============================================

print("Training started (runs until convergence)...\n")

while True:

    random.shuffle(training_data)
    total_loss = 0

    for row in training_data:

        humidity, cloud_cover, target = row
        inputs = [humidity, cloud_cover]

        # --- Forward pass ---
        hidden_outputs = []
        for i, neuron_weights in enumerate(hidden_layer):
            neuron_sum    = sum(inputs[j] * neuron_weights[j] for j in range(2)) + bias_hidden[i]
            hidden_outputs.append(sigmoid(neuron_sum))

        output_sum = sum(hidden_outputs[i] * output_neuron[i] for i in range(4)) + bias_output
        output     = sigmoid(output_sum)

        # --- Error ---
        error       = target - output
        total_loss += error ** 2

        # --- Backprop: output layer ---
        output_gradient   = error * output * (1 - output)
        old_output_weights = output_neuron[:]

        for i in range(4):
            output_neuron[i] += learning_rate * output_gradient * hidden_outputs[i]
        bias_output += learning_rate * output_gradient

        # --- Backprop: hidden layer ---
        for i, neuron_weights in enumerate(hidden_layer):
            hidden_error    = output_gradient * old_output_weights[i]
            hidden_gradient = hidden_error * hidden_outputs[i] * (1 - hidden_outputs[i])
            for j in range(2):
                neuron_weights[j] += learning_rate * hidden_gradient * inputs[j]
            bias_hidden[i] += learning_rate * hidden_gradient

    average_loss = total_loss / len(training_data)

    # --- Track all-time best ---
    if average_loss < best_loss:
        best_loss          = average_loss
        best_hidden_layer  = [row[:] for row in hidden_layer]
        best_output_neuron = output_neuron[:]
        best_bias_hidden   = bias_hidden[:]
        best_bias_output   = bias_output

    # --- Convergence check ---
    if best_loss <= stop_loss:
        print(f"\nEpoch {epoch} | Loss: {average_loss:.6f} | Best: {best_loss:.6f}")
        print("Converged! Target loss reached.")
        break

    # --- Patience / restart logic ---
    if average_loss < last_best_loss - 0.000001:
        last_best_loss    = average_loss
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1

    if epochs_no_improve >= patience:
        restart_count    += 1
        epochs_no_improve = 0
        last_best_loss    = float('inf')

        # Fresh weights + randomised learning rate for new trajectory
        hidden_layer, output_neuron, bias_hidden, bias_output = fresh_network()
        learning_rate = random.uniform(0.05, 0.3)

        print(f"\n--- Stuck for {patience} epochs. Restart #{restart_count} | Best loss so far: {best_loss:.6f} ---\n")

    # --- Progress + gentle LR decay ---
    if epoch % 1000 == 0:
        print(f"Epoch {epoch:>8} | Loss: {average_loss:.6f} | Best: {best_loss:.6f} | LR: {learning_rate:.5f} | Restarts: {restart_count}")
        learning_rate *= lr_decay

    epoch += 1


# =============================================
# RESTORE BEST WEIGHTS
# =============================================

hidden_layer  = best_hidden_layer
output_neuron = best_output_neuron
bias_hidden   = best_bias_hidden
bias_output   = best_bias_output

print(f"\nRestored best weights (loss: {best_loss:.6f})")


# =============================================
# SHOW FINAL WEIGHTS
# =============================================

print("\nFinal Weights and Biases:")
for i, neuron_weights in enumerate(hidden_layer):
    print(f"  hidden_layer[{i}] weights = {neuron_weights[0]:.5f}, {neuron_weights[1]:.5f}  |  bias = {bias_hidden[i]:.5f}")
print(f"  output_neuron weights  = {[f'{w:.5f}' for w in output_neuron]}  |  bias = {bias_output:.5f}")


# =============================================
# SAVE THE MODEL
# =============================================

print("\nA window will open. Choose where to save your model.")

root = tk.Tk()
root.withdraw()

save_path = filedialog.asksaveasfilename(
    title="Save your trained model",
    defaultextension=".pkl",
    filetypes=[("Model file", "*.pkl")]
)

if save_path == "":
    print("No file chosen. Model was NOT saved.")
else:
    model_data = {
        "hidden_layer":  hidden_layer,
        "output_neuron": output_neuron,
        "bias_hidden":   bias_hidden,
        "bias_output":   bias_output,
    }
    with open(save_path, "wb") as f:
        pickle.dump(model_data, f)

    print(f"Model saved to: {save_path}")