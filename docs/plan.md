# Tactile-Guided Adaptive Grasping via Imitation Learning

**Research Project Plan | Tactile Robotics**

## 1. Project Background

Traditional robotic grasping systems without tactile feedback may damage deformable or fragile objects due to excessive gripping force, or cause objects to slip due to insufficient force.

This project aims to integrate tactile sensing and imitation learning to enable adaptive grasping based on real-time contact feedback, improving grasping stability and reducing object damage while laying the foundation for more complex robotic manipulation tasks.

## 2. Research Objectives

- Develop a tactile-based adaptive grasping policy through imitation learning.
- Enable autonomous gripper control using real-time tactile feedback.
- Improve grasping stability while minimizing object deformation and damage.
- Evaluate the effectiveness of tactile feedback through comparative experiments.
- Explore the generalization ability of the learned policy on unseen objects.

## 3. Related Work

### 3.1 Visuotactile Sensing

Visuotactile sensors capture physical contact information, including surface deformation, contact patterns, and slip, providing feedback beyond conventional visual perception.

### 3.2 Tactile-Based Grasping

Tactile feedback enables robots to adjust grasping actions based on contact conditions, improving grasping stability and reducing object damage.

### 3.3 Imitation Learning

Imitation learning enables robots to learn control policies from human demonstrations without explicitly designing complex control rules.

### 3.4 Universal Manipulation Interface (UMI)

UMI provides an efficient approach to collecting human manipulation demonstrations, enabling policy learning and subsequent deployment on robotic hardware.

## 4. Methodology

### 4.1 Hardware Platform

Use the Xense XTac UMI G1 leader gripper for human demonstration collection and the motorized follower gripper for autonomous grasping.

### 4.2 Data Collection and Preprocessing

- Utilize the public TacVerse dataset for preliminary development and model pretraining.
- Collect human demonstrations of grasping objects with different stiffness levels.
- Record bilateral tactile images, gripper aperture, and timestamps.
- Extract grasping segments and generate action labels.

### 4.3 Policy Learning

Develop a CNN + MLP model through behavior cloning. The model takes tactile images and gripper states as inputs and predicts the next gripper aperture increment.

A GRU-based temporal module may be introduced to capture dynamic tactile features and improve slip recovery.

### 4.4 Closed-Loop Grasping Control

Deploy the learned policy on the follower gripper using the Xense SDK. Continuously adjust the gripper aperture based on real-time tactile feedback.

### 4.5 Policy Transfer

Transfer the policy learned from human demonstrations to the motorized gripper through sensor calibration, action mapping, and model fine-tuning.

## 5. Experimental Design

- Test grasping performance on objects with different stiffness and fragility.
- Compare grasping policies with and without tactile feedback.
- Evaluate grasping stability, object damage, and slip recovery.
- Test the generalization ability of the learned policy on unseen objects.

## 6. Implementation Plan

- Phase 1: Public dataset analysis and SDK exploration.
- Phase 2: Human demonstration collection and data preprocessing.
- Phase 3: Model development, training, and offline evaluation.
- Phase 4: Hardware deployment and closed-loop grasping control.
- Phase 5: Comparative experiments and result analysis.

## 7. Expected Outcomes

- A tactile-based autonomous adaptive grasping system.
- A tactile grasping demonstration dataset.
- A trained and reusable grasping policy.
- Experimental results demonstrating the effectiveness of tactile feedback.
- A modular codebase for future robotic manipulation research.

## 8. Future Work

- Tactile-based object recognition during stable grasping.
- Integration with robotic arms for complex manipulation tasks.
- Tactile-based action refinement for VLA models.

## 9. References

- [Xense XTac UMI G1 Documentation](https://xenserobotics-ai.github.io/xtac-umi-g1-docs/v0.5.0/)
- [TacVerse Dataset](https://huggingface.co/datasets/TacVerse/TacVerse)
- [TacCap-Gripper SDK](https://github.com/XenseRobotics-AI/TacCap-Gripper)
- [Universal Manipulation Interface (UMI)](https://umi-gripper.github.io/)
- [Tactile-Conditioned Diffusion Policy for Force-Aware Robotic Manipulation (FARM)](https://arxiv.org/abs/2510.13324)
- [Learning Force-Regulated Manipulation with a Low-Cost Tactile-Force-Controlled Gripper](https://arxiv.org/abs/2602.10013)