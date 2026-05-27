# MonoRace: Winning Champion-Level Drone Racing with Robust Monocular AI

**arXiv:** https://arxiv.org/html/2601.15222v1

## Authors
Stavrow A. Bahnam†, Robin Ferede∗,†, Till M. Blaha, Anton E. Lang, Erin Lucassen, Quentin Missinne, Aderik E.C. Verraest, Christophe De Wagter, Guido C.H.E. de Croon

**Affiliation:** Control & Operation, Delft University of Technology, Delft & 2629 HS, The Netherlands

**Corresponding author:** R.Ferede@tudelft.nl

†These authors contributed equally to this work.

---

## Abstract

This work presents an onboard autonomous drone racing system utilizing only a monocular rolling-shutter camera and IMU. The approach integrates neural-network-based gate segmentation with state estimation and employs an offline optimization procedure for parameter refinement. A small guidance-and-control network directly generates motor commands at 500 Hz, eliminating traditional inner-loop controllers. The system won the 2025 Abu Dhabi Autonomous Drone Racing Competition, defeating all competing AI teams and three human world champion pilots while achieving speeds up to 100 km/h.

---

## 1. Introduction

### Context and Significance

Autonomous drone racing represents a major research frontier combining high-speed perception, state estimation, planning, and control. The field faces substantial challenges including aerodynamic modeling at extreme speeds, optical flow complications from rapid motion, and the necessity for real-time onboard processing.

### Historical Progression

The evolution of autonomous drone racing demonstrates rapid advancement:

- **Early IROS competitions (2016-2019):** Peak speeds grew from 0.6 to 2.5 m/s
- **AlphaPilot/AIRR series (2019):** TU Delft achieved 6.8 m/s average, 9.2 m/s peak
- **Swift approach (2022):** First autonomous system to beat champion-level human pilots, reaching ~22 m/s indoors using stereo vision and deep reinforcement learning

### Key Challenges Addressed

The research tackles critical gaps in autonomous racing technology:

> "The AI for autonomous drone racing should not rely on external infrastructure such as a motion tracking system" (implying cost reduction and broader environmental applicability)

Prior systems depended on external motion capture and multiple sensors. This work demonstrates a monocular-only approach requiring no external tracking infrastructure.

### Competition Context

The 2025 Abu Dhabi Autonomous Racing League (A2RL) competition established constraints that shaped this research:

- Single rolling-shutter CMOS camera requirement
- No external motion tracking systems permitted
- Indoor 100 × 30 m hall with 11 square gates (1.5 m openings)
- Two-lap race format with complex maneuvers including a split-S sequence

---

## 2. Results

### Competition Format and Events

The A2RL competition comprised four challenges:

1. **Grand Challenge** – 15-minute time trial for individual AI teams
2. **AI vs Human** – Three knockout rounds (AI teams vs FPV pilots)
3. **Multi-Drone Race** – Four simultaneous AI drones
4. **Drag Race** – 83 m straight track with gate selection

This work focuses on the first two events, in which the system excelled.

### Performance Metrics

**Fastest Completion Time:** 16.56 seconds for the full two-lap track

The system outperformed three world champion-level FPV pilots in direct knockout tournament competition. Multiple neural network controllers were developed, showing a clear trade-off between aggressiveness and robustness:

- **M16 (fastest):** Most aggressive controller
- **M23 (most reliable):** Achieved 88.4% success rate across 43 flights

### Robustness Analysis

Simulation testing with 30% domain randomization maintained approximately 90% success rates across all trained networks. Real-world trajectory analysis revealed measured forces and moments consistently remained within or exceeded the 30% randomization bounds used during training.

### Simulation-to-Reality Transfer

Comparison of simulated versus real completion times showed close alignment, confirming domain randomization's effectiveness. However, simulated crash predictions proved less accurate than timing predictions, as the simulator doesn't fully capture vision-based state estimation errors occurring in practice.

---

## 3. Evaluation and Optimization with Gate Reprojections

### Methodology: Prediction Error Minimization

Without external ground truth positioning, the system employs an innovative approach combining onboard imagery with known gate geometry:

> "A perfect state estimate will result in a perfect correspondence between the expected observation of the world with the actual observation"

The method uses Intersection over Union (IoU) metrics comparing re-projected gate masks against actual observed segmentations.

### Self-Supervised Parameter Refinement

An offline optimization procedure leverages gate geometry for parameter tuning. After crashes or hardware repairs necessitating camera recalibration, the system:

1. Executes safe flights through the track
2. Optimizes camera extrinsic angles using Bayesian optimization
3. Achieves sub-degree accuracy (0.14° pitch, 0.49° roll, 0.71° yaw mean errors)

**Example Results:** Initial Kalibr calibration at (−1.4°, 51.9°, −2.5°) was refined through 40 optimization iterations to match measurements with IoU improvement from 0.64 to 0.78.

---

## 4. IMU Saturation Management

### Problem Identification

Aggressive RL-generated control producing up to 7g thrust, combined with structural vibrations, caused accelerometer saturation at the 16g measurement limit. Saturated accelerometer readings led to Kalman filter divergence and crashes, particularly during the split-S maneuver.

### Solution: Model-Based Prediction

When discrepancy between measured and model-predicted accelerations exceeded 22 m/s², the system substituted model predictions for sensor readings:

The implementation included:
- First-order low-pass filtering of both measured and predicted accelerations
- Increased Kalman filter uncertainty during saturation events
- Reliance on visual measurements for state correction

**Effectiveness:** The fastest competition controller (M17) improved from 50% success (IMU-only prediction) to 100% (with model correction) across comparable flight sequences.

---

## 5. Camera Interference Management

### Problem Description

Long MIPI cables prone to bending under high thrust loads contacted other hardware components (notably the SSD), causing electromagnetic interference. This resulted in substantial image corruption:

- 8-75% of frames corrupted across different flights
- Corruption manifested as purple horizontal bars, pixel shifts, and outdated frame segments
- High-acceleration z-axis maneuvers exhibited highest corruption rates

### Robustness Strategy

The system implemented multi-layered failsafe mechanisms:

1. **Gate Segmentation Network:** Avoids detecting gates in corrupted image regions
2. **RANSAC Outlier Rejection:** Filters erroneous corner matches through affine transformation consistency
3. **Kalman Filter Gating:** Rejects measurements deviating significantly from predicted state

**Result:** The drone successfully completed full track sequences with 50% image corruption and progressed through one complete gate despite 75% corruption.

---

## 6. Materials and Methods

### 6.1 System Overview

**Hardware Configuration:**
- Custom carbon fiber frame (966 g total mass)
- Monocular rolling-shutter camera (155° H × 115° V field of view)
- Integrated IMU (1000 Hz accelerometer, 2000 Hz gyroscope)
- NVIDIA Jetson Orin NX companion computer
- STM32H743 flight controller (480 MHz, 500 Hz control loop)

**Processing Pipeline:**
1. Image capture at 90 Hz (820×616 resolution)
2. Adaptive cropping to 384×384 based on predicted gate locations
3. Gate segmentation via GateNet
4. Corner detection through QuAdGate algorithm
5. Pose estimation using Perspective-n-Point (PnP)
6. EKF state fusion with IMU data
7. Motor command generation via G&CNet neural network

### 6.2 Perception: Adaptive Cropping

To reduce computational load while maintaining pixel accuracy, the system predicts expected gate corner locations and selectively crops relevant image regions. This strategy:

- Processes 29.2% of original image data
- Detects 36% more corners than full-image resizing
- Yields 25% more valid PnP frames compared to simple resizing
- Enables detection of distant gates (which become too small when full images are downscaled)

### 6.3 GateNet: Gate Segmentation

**Architecture:** U-Net style encoder-decoder with skip connections

**Structure:**
- Initial double convolutional blocks
- Four downsampling levels (max pooling + convolution)
- Four upsampling levels (transposed convolution + skip connection concatenation)
- Five output maps at progressive resolutions
- Final sigmoid activation for binary segmentation

**Training Configuration:**
- Resolution: 384×384 with scaling factor f=4
- Duration: 100 epochs
- Learning rate: 1×10⁻³ (reduced by √0.1 at epochs 10, 33, 66, 90)
- Optimizer: AdamW with batch size 16
- Loss: Combination of Dice loss and binary cross-entropy

**Data Strategy:**
- Synthetic data with randomized gate transformations (scaling, rotation, perspective warping)
- Background compositing from representative environments
- HSV-based color augmentation (hue, saturation, value shifts)
- Gaussian noise injection simulating sensor imperfections
- 3500:500 synthetic-to-real data ratio during training

**Augmentations Applied:**
- Affine transformations (rotation, translation, scaling)
- Motion blur using square averaging kernels (5-15 pixels)
- Thermal noise and lens-induced degradation

### 6.4 QuAdGate: Precise Corner Detection

The QuAdGate algorithm extracts sub-pixel corners from segmentation masks despite imperfections:

**Process:**
1. Derotate segmentation mask using estimated attitude
2. Apply Line Segment Detector (LSD) to identify gate edges
3. Extend detected lines by factor of 5/3
4. Compute intersections to identify corner candidates

**Descriptor-Based Matching:**
- Extract handcrafted 4-pixel descriptors from mask neighborhoods
- Compare candidates to prior corner projections
- Estimate 2D affine transformation (translation, rotation, uniform scaling) via RANSAC
- Apply strict filters: <100 pixel distance from prior, <150 pixel translation threshold

### 6.5 Perspective-n-Point (PnP) Pose Estimation

The system solves PnP using multiple gates when available:

**Advantages of Multi-Gate Approach:**
- Non-coplanar gate configurations improve translation/rotation distinction
- Partial detections from multiple gates exceed individual gate performance
- Single corner from second gate improves heading estimation by ~2°

**Distance-Based Fallback Strategy:**
- Gates 2-5 m away with ≥6 detected corners: Use full PnP solution
- Other distances: Use PnP relative translation + EKF attitude estimate

**Attitude Update Conditions:**
Strict scenarios permitted for attitude updates:
1. Gate distance 2-5 m with >6 corners detected
2. Two or more gates visible simultaneously
3. Stationary drone (ground-based calibration)

### 6.6 State Estimation: Extended Kalman Filter

**State Vector (16-dimensional):**
- Position: (x, y, z)
- Velocity: (vx, vy, vz)
- Orientation: Quaternion (qw, qx, qy, qz)
- Accelerometer bias: (bx, by, bz)
- Gyroscope bias: (bp, bq, br)

**Measurement Model:**
Position and orientation from PnP solutions, with noise covariance dependent on gate distance and corner count:

```
σ²_pos  = 0.02 · d²_gate / (N²c · Ng)
σ²_quat = 0.01 · d²_gate / (N²c · Ng)
```

Where d_gate is gate distance, Nc is corner count, Ng is gate count.

**Outlier Rejection Criterion:**
Measurements accepted if:
```
‖x_pos − x_pnp‖² < 16 · N²c · trace(P_pos)
```

**Temporal Synchronization:**
- Camera delay: 17 ms
- IMU delay: 0.5 ms
- Forward propagation of delayed state using subsequent IMU measurements
- Software-in-the-loop simulation validation: 0.103 m RMS error vs. 0.289 m baseline

### 6.7 Control: Guidance & Control Network (G&CNet)

**Architecture:**
- Three fully connected layers
- 64 neurons per layer
- ReLU activations
- Input: 24-dimensional observation vector
- Output: Four motor commands

**Observation Vector (24-dim):**
- Current gate frame position (3-dim)
- Velocity in gate frame (3-dim)
- Euler angles (3-dim)
- Angular velocity world frame (3-dim)
- Motor speeds (4-dim)
- Next gate relative position (3-dim)
- Next gate relative yaw (1-dim)

**Execution Speed:** 500 Hz on STM32H743 flight controller

### 6.8 Quadcopter Dynamics Model

**Specialized Model Equations:**

The system employs an advanced quadcopter model capturing aerodynamic effects relevant at high speeds:

**Thrust and Drag Forces:**
```
F = [−kx·vxB·Σωi − kx2·vxB|vxB|,
     −ky·vyB·Σωi − ky2·vyB|vyB|,
     −kω(1+kα·α+khor·μ)·Σω²i]
```

Where:
- vB denotes body-frame velocity
- α represents propeller blade angle of attack
- μ indicates blade advance ratio
- kx, ky, kω, kα, khor are aerodynamic coefficients

**Motor Response Model:**
```
ωc,i = (ωmax−ωmin)·√(k·u²i+(1−k)·ui) + ωmin
```

### 6.9 Reinforcement Learning Training

**Algorithm:** Proximal Policy Optimization (PPO)

**Simulation Environment:**
- Custom Gym environment implementation
- Forward Euler discretization (Δt = 0.01 s)
- Randomized gate sizes and thicknesses

**Initialization Strategies:**
1. **Ground initialization:** Near first gate (8, −22, 0) with horizontal noise
2. **Uniform initialization:** Random position/velocity throughout flight arena

**Domain Randomization:**
Each parameter randomized independently around nominal values by specified percentages:
- Aerodynamic coefficients: 40-50% randomization
- Inertia terms: 40-50% randomization
- Motor parameters: 15-55% randomization

### 6.10 Reward Function

**Components:**

**Progress Reward:**
```
r_prog = λ_prog · min(‖p_{k-1}−p_gk‖ − ‖p_k−p_gk‖, v_max·Δt)
```

**Gate Completion Reward:**
```
r_gate = λ_gate  (if gate passed)
```

**Penalties:**
- **Angular rate:** λ_rate · ‖Ω‖²
- **Gate offset:** λ_offset · ‖p_k−p_gk‖ (upon passage)
- **Perception:** λ_perc · θ_cam (when next gate >π/3 from optical axis)
- **Motor commands:** λ_Δu · Σmax(|ui[k]−ui[k−1]|−Δu_thresh, 0)
- **Low action:** λ_u · Σmax(0.5−ui, 0)
- **Crash:** λ_crash (upon collision)

**Collision Detection:**
- Gate collisions: Intersection with gate collision box or crossing outside inner opening
- Ground collisions: z < −h_ground while speed > v_ground
- Out-of-bounds: Position or angular velocity exceeds arena limits

### 6.11 Competition Policy Development

**Six Policies Trained:**

| Policy | Speed | Success Rate | Key Characteristics |
|--------|-------|--------------|---------------------|
| M16    | Fastest | 55/77      | Gate offset penalty = 0 |
| M17    | Fast    | High        | Selected for championship |
| M18    | Moderate | 88.4%     | Offset penalty = 1 |
| M19    | Conservative | High  | Balanced rewards |
| M22    | Slower  | Very High   | No progress reward |
| M23    | Safest  | 88.4% (43 flights) | All penalties enabled |

Trade-off: faster controllers sacrificed robustness for speed; conservative policies improved reliability.

---

## 7. Discussion

### Achievements and Milestones

This work achieved several firsts:

> "The vehicle reached a maximum speed of 28.23 m/s, which, to our knowledge, is the fastest fully onboard, autonomous flight reported to date"

The 16.56-second completion time represents champion-level performance, beating three world-class human FPV pilots in head-to-head tournament races.

### Technical Innovations

**Key Contributions:**
- Monocular rolling-shutter perception eliminating stereo requirements
- Direct motor command neural network bypassing traditional control hierarchy
- Gate-geometry-based self-supervised parameter optimization without external ground truth
- Model-based acceleration prediction handling IMU saturation
- Multi-layered robustness to sensor failures and environmental interference

### Robustness Demonstrations

The system demonstrated resilience to significant real-world challenges:
- 50% image corruption tolerance
- IMU saturation recovery via model prediction
- Hardware interference mitigation through multi-level filtering

### Remaining Challenges

**Future Research Directions:**
1. End-to-end learning decoupling vision and control
2. Generalization to arbitrary gate shapes
3. Multi-drone detection and collision avoidance
4. Expansion beyond racing-specific applications

### Broader Applications

> "Currently, fully autonomous drones are typically still rather slow... Slight changes to the reward functions can enable smooth and swift flight"

Potential applications include longer-range missions, energy-efficient autonomous navigation, and adaptive speed control based on environmental constraints.

---

## 8. Acknowledgments

The authors acknowledge contributions from previous autonomous racing competition participants whose foundational work enabled this research. Special recognition is given to ADR and AIRR for advancing the field, and to A2RL and DCL for providing the 2025 competition opportunity.

---

## 9. Funding

Portions of RL-based control development were supported by the 'SPEAR' project (nr 101119774) under HORIZON-CL4-2022-DIGITAL-EMERGING-02-06.
