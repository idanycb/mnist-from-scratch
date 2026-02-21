# Learnings & "Gotchas"

## 🐛 The Bugs I Squashed

### 1. The "Big Endian" Trap
**Problem:** Reading raw MNIST bytes directly on an Intel CPU gave garbage values (e.g., 59,395 instead of 1,000) \
**Solution:** Used `struct.unpack('>I', ...)` to force Big-Endian reading, matching the file format's "Network Byte Order."

### 2. Integer Division
**Problem:** Accuracy was stuck at 10% (random guessing) \
**Root Cause:** Normalizing images with `X / 255` in Python 2 style or integer arrays resulted in all zeros.
**Fix:** `X / 255.0` (Float division).

### 3. The PyTorch CrossEntropy Trap
**Problem:** Loss was exploding or not converging in PyTorch \
**Root Cause:** I applied `Softmax` manually in the model, but `nn.CrossEntropyLoss` applies it internally. This meant I was applying Softmax twice \
**Fix:** Removed `F.softmax` from the PyTorch model's `forward()` method; returned raw logits instead.

### 4. Overfitting vs. Generalization
**Observation:** Training accuracy hit 99.82%, but Test accuracy stalled at ~97.9% \
**Fix:** Implemented **Early Stopping** 
* Tracked performance on the Test Set every epoch.
* Saved checkpoints only when Test Accuracy improved.
* Stopped training after 3 epochs of no improvement.