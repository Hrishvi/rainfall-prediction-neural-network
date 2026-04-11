import random    # Used to initialise weights with random numbers and shuffle training data
import math      # Needed for sigmoid math (math.exp and math.sqrt)
import pickle    # Used to save the trained model to a file
import tkinter as tk                # Creates the file picker window
from tkinter import filedialog      # The part that opens the "save file" dialog


# =============================================
# TRAINING DATA
# =============================================
# This is what the network learns from.
# Each row is one example: [humidity, cloud_cover, target_rain_probability]
#
# All values are between 0.0 and 1.0:
#   humidity    — how much moisture is in the air (0 = dry, 1 = soaking)
#   cloud_cover — how overcast the sky is       (0 = clear, 1 = fully covered)
#   target      — the "correct answer" we want the network to learn to predict
#
# The last two rows are outliers — unusual combinations that exist in the
# real world (e.g. heavy clouds but dry air). Including them makes the
# network more robust and less likely to over-simplify.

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
    [0.72, 0.20, 0.06],  # outlier — moderate humidity, low clouds
    [0.48, 0.75, 0.10],  # outlier — high clouds, low humidity
]


# =============================================
# SIGMOID FUNCTION
# =============================================
# After a neuron adds up all its weighted inputs, we pass the total
# through this function. It squashes any number — no matter how large
# or small — into a value between 0.0 and 1.0.
#
# Why? Because we want every neuron's output to feel like a probability:
#   close to 0.0 = "I don't think so"
#   close to 1.0 = "I'm quite confident"
#
# The clamp (max/min) prevents a rare crash caused by extremely
# large or small numbers overflowing Python's math.

def sigmoid(x):
    x = max(-500.0, min(500.0, x))
    return 1 / (1 + math.exp(-x))


# =============================================
# XAVIER WEIGHT INITIALISATION
# =============================================
# When a network starts training, its weights need to be random —
# but not TOO random. If weights start too large, neurons get
# "stuck" early. If too small, they barely do anything.
#
# Xavier initialisation picks a smart range based on the number
# of inputs, giving the network the best chance of learning quickly.

def xavier(num_inputs):
    limit = math.sqrt(1.0 / num_inputs)
    return random.uniform(-limit, limit)


# =============================================
# NETWORK STRUCTURE
# =============================================
# Our network has three layers:
#
#   INPUT LAYER  — 2 neurons  (humidity, cloud_cover)
#        ↓
#   HIDDEN LAYER — 4 neurons  (these learn internal patterns we can't see)
#        ↓
#   OUTPUT LAYER — 1 neuron   (the rain probability prediction)
#
# Each connection between neurons has a "weight" — a number that controls
# how much one neuron influences the next.
# Each neuron also has a "bias" — a nudge that shifts its output up or down,
# independent of the inputs.
#
# fresh_network() creates a brand new set of random weights and biases.
# The network knows absolutely nothing at this point.

def fresh_network():
    hidden_layer  = [[xavier(2), xavier(2)] for _ in range(4)]  # 4 hidden neurons, each with 2 input weights
    output_neuron = [xavier(4) for _ in range(4)]               # 1 output neuron with 4 weights (one per hidden neuron)
    bias_hidden   = [0.0] * 4                                    # One bias per hidden neuron, starting at zero
    bias_output   = 0.0                                          # One bias for the output neuron
    return hidden_layer, output_neuron, bias_hidden, bias_output


# =============================================
# HYPERPARAMETERS
# =============================================
# These control HOW the network learns — not what it learns.
# Think of them as the settings you tune before training begins.

initial_learning_rate = 0.1     # How big each weight adjustment is.
                                 # Too high = overshoots the answer.
                                 # Too low  = learns painfully slowly.

lr_decay  = 0.95                 # Every 1000 epochs, multiply the learning rate by this.
                                 # Gradually slows down learning so the network settles
                                 # into a precise answer rather than bouncing around it.

stop_loss = 0.0001               # The loss value we're aiming for.
                                 # Once the average error drops below this, training stops.
                                 # Lower = more precise, but harder to reach.

patience  = 8000                 # If the network makes no progress for this many epochs,
                                 # we restart with fresh random weights. This helps escape
                                 # "dead ends" where the network gets stuck.


# =============================================
# INITIAL STATE
# =============================================
# Set up a fresh untrained network and all the tracking variables
# we'll use to monitor and improve training.

hidden_layer, output_neuron, bias_hidden, bias_output = fresh_network()

# We'll track the best result ever seen across all restarts,
# so we can restore it at the end even if a later restart was worse.
best_loss          = float('inf')   # Start at infinity — any real loss will be better
best_hidden_layer  = None
best_output_neuron = None
best_bias_hidden   = None
best_bias_output   = None

learning_rate     = initial_learning_rate
epochs_no_improve = 0               # Counter: how many epochs since we last improved
last_best_loss    = float('inf')    # Tracks the best loss in the current run (resets on restart)
restart_count     = 0               # How many times we've restarted from scratch
epoch             = 0               # Total epoch counter across all restarts


# =============================================
# TRAINING LOOP
# =============================================
# This loop repeats until the network's error drops below stop_loss.
# Each full pass through all training data = one "epoch".

print("Training started (runs until convergence)...\n")

while True:

    # Shuffle the data each epoch so the network doesn't memorise
    # the order of examples — it should learn the pattern, not the sequence.
    random.shuffle(training_data)

    total_loss = 0  # We'll accumulate the error across all examples this epoch

    for row in training_data:

        humidity, cloud_cover, target = row
        inputs = [humidity, cloud_cover]


        # ---- FORWARD PASS ----
        # We feed the inputs through the network to get a prediction.
        # This is the network "making a guess."

        # Step 1: Hidden layer
        # Each of the 4 hidden neurons computes a weighted sum of the inputs,
        # adds its bias, then passes the result through sigmoid.
        hidden_outputs = []
        for i, neuron_weights in enumerate(hidden_layer):
            neuron_sum = sum(inputs[j] * neuron_weights[j] for j in range(2)) + bias_hidden[i]
            hidden_outputs.append(sigmoid(neuron_sum))

        # Step 2: Output neuron
        # Takes all 4 hidden outputs, does the same weighted sum + sigmoid,
        # and produces the final prediction (a number between 0.0 and 1.0).
        output_sum = sum(hidden_outputs[i] * output_neuron[i] for i in range(4)) + bias_output
        output     = sigmoid(output_sum)


        # ---- ERROR ----
        # How wrong were we? A positive error means we guessed too low,
        # negative means we guessed too high.
        error       = target - output
        total_loss += error ** 2   # Square it so negatives don't cancel out positives


        # ---- BACKPROPAGATION: OUTPUT LAYER ----
        # Now we work backwards to figure out how to adjust each weight.
        #
        # output_gradient tells us which direction and how much to shift
        # the output neuron's weights. It combines:
        #   - the error (how wrong we were)
        #   - the sigmoid derivative (output * (1 - output)) — how sensitive
        #     the output is to a change in the weighted sum at this exact point.

        output_gradient    = error * output * (1 - output)
        old_output_weights = output_neuron[:]   # Save a copy before updating (needed for hidden layer step)

        # Nudge each output weight in the direction that reduces the error
        for i in range(4):
            output_neuron[i] += learning_rate * output_gradient * hidden_outputs[i]
        bias_output += learning_rate * output_gradient


        # ---- BACKPROPAGATION: HIDDEN LAYER ----
        # Now push the error signal one layer further back.
        # Each hidden neuron gets a share of the blame proportional to
        # how much its weight contributed to the output error.

        for i, neuron_weights in enumerate(hidden_layer):
            # How much did this hidden neuron contribute to the output error?
            hidden_error    = output_gradient * old_output_weights[i]
            # Apply the sigmoid derivative for this hidden neuron
            hidden_gradient = hidden_error * hidden_outputs[i] * (1 - hidden_outputs[i])

            # Adjust this hidden neuron's input weights
            for j in range(2):
                neuron_weights[j] += learning_rate * hidden_gradient * inputs[j]
            bias_hidden[i] += learning_rate * hidden_gradient


    # ---- AVERAGE LOSS THIS EPOCH ----
    # Divide total error by the number of training examples
    # to get a fair average regardless of dataset size.
    average_loss = total_loss / len(training_data)


    # ---- SAVE THE BEST RESULT SO FAR ----
    # If this epoch produced the lowest error we've ever seen,
    # save a snapshot of the weights. We'll restore these at the end.
    if average_loss < best_loss:
        best_loss          = average_loss
        best_hidden_layer  = [row[:] for row in hidden_layer]
        best_output_neuron = output_neuron[:]
        best_bias_hidden   = bias_hidden[:]
        best_bias_output   = bias_output


    # ---- CONVERGENCE CHECK ----
    # Has the error dropped low enough? If so, we're done.
    if best_loss <= stop_loss:
        print(f"\nEpoch {epoch} | Loss: {average_loss:.6f} | Best: {best_loss:.6f}")
        print("Converged! Target loss reached.")
        break


    # ---- PATIENCE / RESTART LOGIC ----
    # If the loss hasn't improved meaningfully in a long time,
    # the network is probably stuck in a "local minimum" — a dead end
    # where small adjustments don't help anymore.
    # Solution: wipe the weights and start fresh with a new random trajectory.

    if average_loss < last_best_loss - 0.000001:
        last_best_loss    = average_loss
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1

    if epochs_no_improve >= patience:
        restart_count    += 1
        epochs_no_improve = 0
        last_best_loss    = float('inf')

        # Reset everything to random starting weights
        hidden_layer, output_neuron, bias_hidden, bias_output = fresh_network()
        # Also randomise the learning rate to explore a different path
        learning_rate = random.uniform(0.05, 0.3)

        print(f"\n--- Stuck for {patience} epochs. Restart #{restart_count} | Best loss so far: {best_loss:.6f} ---\n")


    # ---- PROGRESS REPORT + LEARNING RATE DECAY ----
    # Every 1000 epochs, print a status update and gently reduce the learning rate.
    # Slowing down learning over time helps the network fine-tune rather than overshoot.
    if epoch % 1000 == 0:
        print(f"Epoch {epoch:>8} | Loss: {average_loss:.6f} | Best: {best_loss:.6f} | LR: {learning_rate:.5f} | Restarts: {restart_count}")
        learning_rate *= lr_decay

    epoch += 1


# =============================================
# RESTORE BEST WEIGHTS
# =============================================
# Training is over. We might have run multiple restarts, and the very
# last run isn't necessarily the best. So we restore the weights from
# whichever epoch produced the lowest loss across the entire session.

hidden_layer  = best_hidden_layer
output_neuron = best_output_neuron
bias_hidden   = best_bias_hidden
bias_output   = best_bias_output

print(f"\nRestored best weights (loss: {best_loss:.6f})")


# =============================================
# DISPLAY FINAL WEIGHTS
# =============================================
# Print every weight and bias so the user can inspect what the
# network actually learned. These numbers have no intuitive meaning
# on their own, but they encode everything the network knows.

print("\nFinal Weights and Biases:")
for i, neuron_weights in enumerate(hidden_layer):
    print(f"  hidden_layer[{i}] weights = {neuron_weights[0]:.5f}, {neuron_weights[1]:.5f}  |  bias = {bias_hidden[i]:.5f}")
print(f"  output_neuron weights  = {[f'{w:.5f}' for w in output_neuron]}  |  bias = {bias_output:.5f}")


# =============================================
# SAVE THE MODEL
# =============================================
# A "model" is just the weights and biases packed into a dictionary
# and written to a file. Once saved, you can load it any time in the
# testing script without retraining.

print("\nA window will open. Choose where to save your model.")

root = tk.Tk()
root.withdraw()  # Hide the blank Tkinter window — we only want the dialog

save_path = filedialog.asksaveasfilename(
    title="Save your trained model",
    defaultextension=".pkl",
    filetypes=[("Model file", "*.pkl")]
)

if save_path == "":
    print("No file chosen. Model was NOT saved.")
else:
    # Bundle all learned parameters into one dictionary
    model_data = {
        "hidden_layer":  hidden_layer,
        "output_neuron": output_neuron,
        "bias_hidden":   bias_hidden,
        "bias_output":   bias_output,
    }
    # Write it to disk in binary format using pickle
    with open(save_path, "wb") as f:   # "wb" = write in binary mode
        pickle.dump(model_data, f)

    print(f"Model saved to: {save_path}")
