# EXPLANATION — Active Object Localization using Deep Reinforcement Learning

---

## 1. Project Summary

### What is this project?

This project builds an **RL (Reinforcement Learning) agent** that learns to **locate objects in images** by adjusting a bounding box step-by-step, rather than scanning the entire image at once.

### The Core Idea

Traditional object detection (like YOLO or Faster R-CNN) processes the whole image in one shot. This project takes a fundamentally different approach inspired by how humans search for objects — **sequential decision-making**:

1. Start with a **random bounding box** placed somewhere on the image
2. The agent **observes** where its box is and where the target is
3. It **takes an action** (move left, right, up, down, zoom in, zoom out, or stop)
4. It receives a **reward signal** based on whether it got closer to the target
5. Repeat steps 2-4 until the box matches the target or time runs out

This is formulated as a **Markov Decision Process (MDP)**, the mathematical foundation of reinforcement learning.

### MDP Formulation

| Component | Description | Implementation |
|-----------|-------------|----------------|
| **State (S)** | What the agent sees | 8-dim vector: `[cx, cy, w, h, gt_cx, gt_cy, gt_w, gt_h]` — current box + ground truth box, all normalized to [0,1] |
| **Action (A)** | What the agent can do | 7 discrete actions: Move Left(0), Move Right(1), Move Up(2), Move Down(3), Zoom In(4), Zoom Out(5), Trigger/Stop(6) |
| **Reward (R)** | Feedback signal | IoU improvement × 10 + distance reward + bonus/penalty (see detailed breakdown below) |
| **Transition** | How state changes | Applying action modifies bbox coordinates by a fixed step size of 0.03 |
| **Episode** | One complete attempt | Ends when: IoU > 0.5 (success), agent triggers stop, or 50 steps reached |

### Why RL instead of Supervised Learning?

- **No labeled action data needed**: We don't need someone to manually label "move left here, zoom in there." The agent discovers the optimal policy on its own through trial and error.
- **Sequential decision-making**: Each action depends on the current state. Supervised learning treats each prediction independently; RL naturally handles sequences.
- **Generalizable**: The agent learns a *strategy*, not a fixed mapping. It can handle objects at any position and size.

---

## 2. Key Concepts Explained

### IoU (Intersection over Union)

IoU measures how well two bounding boxes overlap. It is THE standard metric for object detection accuracy.

```
IoU = Area of Overlap / Area of Union

Where:
  Area of Union = Area(Box1) + Area(Box2) - Area of Overlap
```

**Concrete example:**
- If predicted box and ground truth are identical → IoU = 1.0 (perfect)
- If they don't overlap at all → IoU = 0.0 (worst)
- If they partially overlap → IoU is between 0 and 1

In this project, IoU is computed from center-format boxes `[cx, cy, w, h]` by first converting them to corner-format `[x1, y1, x2, y2]`, then calculating intersection area.

### What is SUCCESS vs FAILURE?

| Outcome | Condition | What it means |
|---------|-----------|---------------|
| **SUCCESS** | Final IoU > 0.5 | The agent's bounding box overlaps more than 50% with the real object. The agent found the object well enough. |
| **FAILURE (FAIL)** | Final IoU ≤ 0.5 | The agent ran out of steps (hit the 50-step limit) or triggered "stop" too early without sufficiently covering the object. |

**Success Rate** = percentage of episodes where the agent achieved SUCCESS. At the start of training it's ~0%. A well-trained agent reaches 50-65%.

### The Reward System (Detailed Breakdown)

Every time the agent takes an action, it receives a reward calculated as follows:

```
Step 1: Base reward = (new_IoU - old_IoU) × 10.0
         → Positive if the action improved overlap, negative if it worsened it
         → Multiplied by 10 to amplify the signal (raw IoU changes are tiny ~0.01)

Step 2: Distance reward = (old_distance - new_distance) × 5.0
         → Where distance = Euclidean distance between box center and GT center
         → Rewards the agent for moving its box center closer to the target center
         → This helps early training when IoU might be 0 (no overlap yet)

Step 3: If new_IoU > 0.5 → bonus of +5.0
         → Encourages the agent to reach the success threshold

Step 4: Step penalty = -0.01 per step
         → Discourages taking unnecessary steps; encourages efficiency

Step 5: Trigger action special handling:
         → If agent triggers stop AND IoU > 0.5 → bonus of +10.0 (correct stop)
         → If agent triggers stop AND IoU ≤ 0.5 → penalty of -2.0 (premature stop)
```

### Deep Q-Network (DQN) — How the Agent Learns

DQN combines Q-Learning (a classic RL algorithm) with deep neural networks:

1. **Q-Value**: Q(state, action) represents "how good is it to take this action in this state." Higher Q = better expected future reward.

2. **Neural Network**: Instead of storing Q-values in a table (impossible for continuous states), we use a neural network to *approximate* Q(s, a) for any state.

3. **Training Target**: For a transition (s, a, r, s', done):
   ```
   target = r + γ × max_a'(Q_target(s', a'))    if not done
   target = r                                     if done
   ```
   Where γ = 0.99 (discount factor — how much to value future rewards)

4. **Loss**: MSE between predicted Q(s, a) and the target. Minimize this via backpropagation.

5. **Key Tricks Used**:
   - **Experience Replay**: Store transitions in a buffer (50,000 capacity), sample random batches of 64. This breaks correlation between consecutive samples and reuses data efficiently.
   - **Target Network**: A frozen copy of the network, updated every 200 steps. Prevents the "moving target" problem where both prediction and target change simultaneously.
   - **Epsilon-Greedy Exploration**: Start with ε=1.0 (100% random), decay by 0.995 each episode down to 0.05 (5% random). Balances exploring new strategies vs exploiting known good ones.
   - **Gradient Clipping**: Gradients clamped to max norm 1.0. Prevents exploding gradients that destabilize training.
   - **Huber Loss (SmoothL1)**: More robust than MSE for outlier rewards; doesn't blow up on large errors.

---

## 3. File-by-File Detailed Explanation

---

### `rl_object_search/utils.py` — Mathematical Helpers

This file provides the core mathematical operations used throughout the project.

#### `bbox_to_corners(bbox)`
- **Input**: `[cx, cy, w, h]` — center-x, center-y, width, height (all normalized 0-1)
- **Output**: `[x1, y1, x2, y2]` — top-left corner and bottom-right corner
- **Logic**: `x1 = cx - w/2`, `y1 = cy - h/2`, `x2 = cx + w/2`, `y2 = cy + h/2`
- **Why needed**: IoU calculation requires corner format to find intersection rectangles.

#### `corners_to_bbox(corners)`
- **Input**: `[x1, y1, x2, y2]`
- **Output**: `[cx, cy, w, h]`
- **Logic**: Reverse of above. `cx = (x1+x2)/2`, `w = x2-x1`, etc.
- **Why needed**: VOC annotations come in corner format; our environment uses center format.

#### `compute_iou(bbox1, bbox2)`
- **Input**: Two boxes in `[cx, cy, w, h]` format
- **Output**: Float between 0.0 and 1.0
- **Logic**:
  1. Convert both to corner format
  2. Find intersection rectangle: `inter_x1 = max(x1_a, x1_b)`, etc.
  3. Compute intersection area: `max(0, inter_x2 - inter_x1) × max(0, inter_y2 - inter_y1)`
  4. Compute union area: `area_a + area_b - intersection`
  5. Return `intersection / union`
- **Edge case**: If union ≤ 0, returns 0.0 (no valid boxes)

#### `clamp_bbox(bbox, min_size=0.05)`
- **Input**: `[cx, cy, w, h]`
- **Output**: Clamped `[cx, cy, w, h]`
- **Logic**:
  1. Width and height are clamped to `[0.05, 1.0]` — prevents box from becoming invisible or larger than the image
  2. Center is clamped so the box stays fully inside the image: `cx ∈ [w/2, 1-w/2]`
- **Why needed**: Without this, the agent could move the box off-screen or make it infinitely small, leading to invalid states.

---

### `rl_object_search/env.py` — The RL Environment

This is the "world" the agent lives in. It follows a Gymnasium-style interface with `reset()` and `step()`.

#### Constants at the top
- `MOVE_STEP = 0.03`: Each move action shifts the box center by 3% of the image size
- `ZOOM_STEP = 0.03`: Each zoom action changes width/height by 3%
- `NUM_ACTIONS = 7`: Total discrete actions available
- These are intentionally small so the agent can make fine-grained adjustments

#### `__init__(self, image_size=128, max_steps=50, iou_threshold=0.5, dataset=None)`
- Sets up the environment configuration
- `image_size`: Images are resized to this square size (128×128 for training, 256×256 for demos)
- `max_steps`: Episode terminates after this many steps even if not successful
- `iou_threshold`: IoU above this = success (0.5 = 50% overlap)
- `dataset`: If `None`, uses synthetic images. If a `VOCDataset` object, uses real photos
- `state_dim = 8`: The agent sees 8 numbers (its own box + ground truth box)

#### `_generate_synthetic_image(self)`
- Creates a random image from scratch:
  1. Fill with a random dark background color (RGB values 30-120)
  2. Add pixel-level noise for texture (±15 per channel)
  3. Pick random object size (15%-50% of image) and position
  4. Draw either a filled rectangle or filled ellipse in a bright color (RGB 150-255)
- Returns the image array and the ground truth bounding box
- **Why synthetic?**: No dataset download needed, infinite variety, fast to generate

#### `_get_state(self)`
- Concatenates `[current_bbox, gt_bbox]` into an 8-element float32 array
- **Design note**: In a real-world system, the agent wouldn't know the GT bbox — it would use CNN image features instead. We include GT directly so the agent can learn spatial reasoning without needing a heavy CNN backbone. This is the "minimal version" described in the instructions.

#### `reset(self)`
- Called at the start of every episode
- If dataset is provided: loads a random real image and its GT bbox, resizes to `image_size`
- If no dataset: generates a synthetic image
- Creates a random initial bounding box (width 10-60%, height 10-60%, random center)
- Clamps the initial box to valid bounds
- Saves `initial_bbox` for later visualization (comparing start vs. end)
- Resets step counter and done flag
- Returns the initial state vector

#### `_apply_action(self, action)`
- Modifies `self.current_bbox` based on the action:
  - `MOVE_LEFT (0)`: `cx -= 0.03`
  - `MOVE_RIGHT (1)`: `cx += 0.03`
  - `MOVE_UP (2)`: `cy -= 0.03` (y-axis is inverted in images: up = lower y)
  - `MOVE_DOWN (3)`: `cy += 0.03`
  - `ZOOM_IN (4)`: `w -= 0.03, h -= 0.03` (shrinks the box)
  - `ZOOM_OUT (5)`: `w += 0.03, h += 0.03` (enlarges the box)
  - `TRIGGER (6)`: No change — the agent signals "I'm done"
- After modification, `clamp_bbox()` ensures the box stays valid

#### `step(self, action)`
- The main interaction function. Called every timestep.
- **Process**:
  1. Compute old IoU (before action)
  2. Apply the action
  3. Increment step counter
  4. Compute new IoU (after action)
  5. Calculate reward using the multi-component reward system described above
  6. Check termination: done if action=TRIGGER, IoU>threshold, or steps≥max_steps
  7. Return `(next_state, reward, done, info_dict)`
- `info` dict contains: `iou`, `step_count`, `success` (bool)

#### `render(self)`
- Creates a visualization image with boxes drawn:
  - Blue rectangle = ground truth
  - Green rectangle = agent's current box
- Used by `visualize.py` to create step-by-step videos

#### `_bbox_to_pixel(self, bbox)`
- Converts normalized `[cx, cy, w, h]` to pixel coordinates `[x1, y1, x2, y2]`
- Clamps to image boundaries to prevent out-of-bounds drawing

---

### `rl_object_search/model.py` — The Neural Network

#### `DQN` class
- A simple Multi-Layer Perceptron (MLP) built with PyTorch
- **Architecture**: `Input(8) → Linear(128) → ReLU → Linear(128) → ReLU → Linear(7)`
- **Input**: 8 numbers (the state vector from the environment)
- **Output**: 7 numbers (one Q-value per action)
- **Total parameters**: 8×128 + 128 + 128×128 + 128 + 128×7 + 7 = **18,311 parameters**
- This is intentionally simple — the problem doesn't need a complex network because the state is low-dimensional

#### `forward(self, x)`
- Standard PyTorch forward pass
- Input shape: `(batch_size, 8)`
- Output shape: `(batch_size, 7)`
- The agent picks the action with the highest output value: `action = argmax(output)`

---

### `rl_object_search/agent.py` — The DQN Agent

#### `ReplayBuffer` class
- A memory bank using Python's `deque` with max capacity 50,000
- **`push(state, action, reward, next_state, done)`**: Appends one experience. If buffer is full, oldest experience is automatically discarded.
- **`sample(batch_size)`**: Randomly selects `batch_size` experiences and returns them as numpy arrays. Random sampling is critical — it decorrelates sequential experiences and provides diverse training data.

#### `DQNAgent.__init__(...)`
- Creates two identical neural networks:
  - `policy_net`: The network being actively trained. Used to select actions.
  - `target_net`: A frozen copy, updated every 200 training steps. Used to compute stable training targets.
- **Optimizer**: Adam with learning rate 1e-3
- **Loss function**: SmoothL1Loss (Huber loss) — behaves like MSE for small errors but like L1 (absolute) for large errors, making it robust to outlier rewards
- **Key hyperparameters**:
  - `gamma = 0.99`: Discount factor. The agent values future rewards at 99% of immediate rewards. High value = far-sighted agent.
  - `epsilon_start = 1.0`: Initially 100% random actions (pure exploration)
  - `epsilon_end = 0.05`: Eventually only 5% random (mostly exploitation)
  - `epsilon_decay = 0.995`: Multiplied each episode. After 460 episodes: ε ≈ 0.1. After 600: ε ≈ 0.05.
  - `batch_size = 64`: Number of experiences sampled per training step
  - `target_update_freq = 200`: Copy policy_net weights to target_net every 200 gradient steps

#### `select_action(self, state)`
- **Epsilon-greedy policy**:
  - Generate random number in [0, 1)
  - If random < epsilon → pick a completely random action (0-6). This is **exploration**.
  - Otherwise → feed state through policy_net, pick the action with the highest Q-value. This is **exploitation**.
- During demo/evaluation, epsilon is set to 0.0 (pure exploitation — no randomness).

#### `store_transition(self, state, action, reward, next_state, done)`
- Simply pushes the 5-tuple into the replay buffer

#### `train(self)` — The Core Learning Algorithm
This is the most important function. It implements one step of DQN training:

1. **Check buffer size**: If fewer than 64 experiences stored, return None (can't train yet)
2. **Sample batch**: Randomly draw 64 experiences from the buffer
3. **Convert to tensors**: Move states, actions, rewards, next_states, dones to GPU/CPU tensors
4. **Compute current Q-values**:
   - Feed all 64 states through `policy_net`
   - `.gather(1, actions)` selects the Q-value corresponding to the action that was actually taken
   - Result: 64 Q-values, one per experience
5. **Compute target Q-values** (no gradient tracking):
   - Feed all 64 next_states through `target_net`
   - Take the max Q-value across all 7 actions for each next_state
   - `target = reward + (1-done) × 0.99 × max_next_Q`
   - If `done=True`, target is just the reward (no future to consider)
6. **Compute loss**: SmoothL1Loss between current Q-values and targets
7. **Backpropagate**: Zero gradients → compute gradients → clip to max norm 1.0 → update weights
8. **Update target network**: Every 200 steps, copy policy_net weights to target_net

#### `decay_epsilon(self)`
- `epsilon = max(0.05, epsilon × 0.995)`
- Called once per episode (not per step)

#### `save(self, path)` / `load(self, path)`
- Save: writes policy_net's state_dict (weights) to a `.pth` file
- Load: reads weights, loads into both policy_net and target_net, sets eval mode

---

### `rl_object_search/train.py` — Training Loop

#### `train(num_episodes=1000, max_steps=50, save_dir="output", dataset=None)`
The main training orchestration function:

1. **Setup**: Create environment and agent with specified hyperparameters
2. **Episode loop** (1000 iterations):
   - `env.reset()` → get initial state
   - **Inner loop** (until done):
     - Agent selects action via epsilon-greedy
     - Environment executes action, returns (next_state, reward, done, info)
     - Store transition in replay buffer
     - Run one training step (gradient update)
     - Update state
     - Accumulate total reward
   - Decay epsilon
   - Log metrics: reward, IoU, steps, success
   - Print progress every 50 episodes
3. **Save**: Write model weights to `dqn_model.pth`
4. **Plot**: Generate training curve graphs

#### `_plot_training_curves(rewards, ious, successes, steps, save_dir)`
- Creates a 2×2 matplotlib figure with 4 subplots:
  - **Episode Reward**: Raw values (transparent) + 50-episode moving average (bold line)
  - **Final IoU**: Per-episode IoU + moving average + red dashed line at threshold (0.5)
  - **Success Rate**: Rolling 50-episode window percentage
  - **Steps per Episode**: How many steps the agent takes before the episode ends
- Saved as `training_curves.png` at 150 DPI

---

### `rl_object_search/visualize.py` — Visualization & Demos

#### `draw_bboxes(image, initial_bbox, final_bbox, gt_bbox, image_size)`
- Draws three color-coded rectangles on the image:
  - **Red** = Initial bbox (where the agent started — random)
  - **Green** = Final bbox (where the agent ended up after taking actions)
  - **Blue** = Ground truth (the correct answer)
- The closer green is to blue, the better the agent performed

#### `generate_demo_images(agent, num_images=5, save_dir, dataset=None)`
- Runs the trained agent on fresh images with epsilon=0 (no randomness)
- For each image: reset env → agent takes actions until done → draw all three boxes → save PNG
- Each image has a legend bar showing: IoU value, steps taken, and SUCCESS/FAIL label

#### `_add_legend(img, iou, steps, success)`
- Creates an 80-pixel-tall dark bar appended below the image
- Shows color key (Red=Initial, Green=Final, Blue=GT)
- Shows metrics: IoU value, step count, and SUCCESS (green text) or FAIL (red text)

#### `generate_step_video(agent, save_path, dataset=None)`
- Records every single step the agent takes in one episode
- Each frame shows the ground truth (blue) and current box (green) at that timestep
- Frames are repeated 3× each for visibility (effective 5 FPS ÷ 3 = slow motion)
- Saved as MP4 video using OpenCV's VideoWriter

---

### `rl_object_search/voc_dataset.py` — Pascal VOC 2007 Loader

#### `VOCDataset.__init__(root_dir, target_class=None, image_size=128, split="trainval")`
- Sets up paths to VOC directory structure:
  - `JPEGImages/` — the actual photo files
  - `Annotations/` — XML files with bounding box labels
  - `ImageSets/Main/` — text files listing which images belong to train/val/test splits
- If `target_class` is set (e.g., "cat"), only loads images containing that class
- Prints how many samples were loaded

#### `_load_split(self, split)`
- **With target_class**: Reads `{class}_{split}.txt` (e.g., `cat_trainval.txt`). Each line has an image ID and a flag: `1` = class present, `-1` = absent, `0` = difficult. Only loads images with flag `1`.
- **Without target_class**: Reads `{split}.txt` which lists all image IDs.
- Calls `_parse_annotation()` for each valid image ID.

#### `_parse_annotation(self, img_id)`
- Parses the XML annotation file for one image:
  1. Reads image dimensions (width, height) from the XML
  2. Iterates over all `<object>` elements in the XML
  3. Skips "difficult" objects (partially occluded or truncated)
  4. If `target_class` is set, skips objects of other classes
  5. Extracts `xmin, ymin, xmax, ymax` pixel coordinates
  6. Normalizes to [0,1] by dividing by image width/height
  7. Converts to center format `[cx, cy, w, h]`
  8. If multiple valid objects exist, keeps only the **largest one** (by area)
- Appends `(image_path, normalized_bbox)` to the samples list

#### `__getitem__(self, idx)` and `get_random_sample(self)`
- `__getitem__`: Loads the image from disk using OpenCV, resizes to square, returns (image, bbox)
- `get_random_sample`: Picks a random index and calls `__getitem__` — used by the environment's `reset()` to get a new image each episode

---

### `run_train.py` — Training Entry Point

- Parses command-line arguments:
  - `--episodes`: How many training episodes (default 1000)
  - `--max-steps`: Max steps per episode (default 50)
  - `--save-dir`: Where to save outputs (default "output")
  - `--dataset`: "synthetic" or "voc"
  - `--voc-dir`: Path to VOC2007 folder
  - `--voc-class`: Which VOC class to filter (e.g., "cat", "dog", or None for all)
- If `--dataset voc` is specified, creates a `VOCDataset` instance and passes it to `train()`

### `run_demo.py` — Demo Generation Entry Point

- Parses similar arguments plus `--model` (path to saved weights)
- Loads the trained agent, sets epsilon to 0.0 (no exploration — pure exploitation)
- Calls `generate_demo_images()` and `generate_step_video()` to produce visual outputs
- Supports both synthetic and VOC datasets for demo generation

---

## 4. Training Results Interpretation

### What the training log means

```
Ep  500 | Reward: 5.245 | IoU: 0.456 | Steps: 19.2 | Success: 64.0% | Eps: 0.082
```

- **Ep 500**: Episode number (out of 1000)
- **Reward 5.245**: Average total reward over last 50 episodes. Higher = better. Starts negative, should become positive.
- **IoU 0.456**: Average final IoU. Closer to 0.5+ means the agent is finding objects well.
- **Steps 19.2**: Average steps taken. Very low (1-5) = agent stops too early. Very high (50) = agent can't find object and hits the limit.
- **Success 64.0%**: Percentage of last 50 episodes with IoU > 0.5
- **Eps 0.082**: Current epsilon. At 0.082, the agent acts randomly only 8.2% of the time.

### Expected training progression

| Phase | Episodes | Reward | IoU | Success | Behavior |
|-------|----------|--------|-----|---------|----------|
| Early | 1-100 | Negative | ~0.15 | 0-5% | Random exploration, no useful learning yet |
| Learning | 100-400 | Rising | 0.2→0.4 | 10-50% | Agent discovers that certain actions lead to higher rewards |
| Mature | 400-700 | Positive | 0.4-0.5 | 50-65% | Agent reliably moves toward objects |
| Plateau | 700-1000 | Stable | ~0.4 | 40-60% | Performance stabilizes; limited by network size and state representation |

---

## 5. Demo Image Color Guide

In the output demo images:

- **Red rectangle** = Where the agent's bounding box **started** (random position). This is the "before."
- **Green rectangle** = Where the agent's bounding box **ended up** after taking actions. This is the "after."
- **Blue rectangle** = The **ground truth** — where the object actually is.

**Good result**: Green box closely overlaps with blue box (high IoU, marked SUCCESS).
**Bad result**: Green box is far from blue box (low IoU, marked FAIL).
