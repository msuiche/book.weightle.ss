# When the Next Token Moves a Robot

A humanoid starts a few steps from a table. Change its whole-body controller, give it the same starting pose and replay a demonstration. By the time it reaches the table, its hand can be in the wrong place. Where would you put the breakpoint?

NVIDIA’s [SuperSONIC](https://nvlabs.github.io/SuperSONIC/) team drew the two paths in Figure 28 of its [December 18, 2026 report](https://nvlabs.github.io/SuperSONIC/SuperSONIC_v0.pdf). The two paths are from a simulated replay. Small differences in heading and foot placement accumulate. Before debugging the hand, follow the command that told the robot how to walk.

## Which system owns the decision?

![Skill selection supplies a visual target to the perceptive policy. The policy sends motion and intention tokens to whole-body control and gripper commands along a separate path. Body state feeds back to the plan and the controller.](figures/supersonic-control-boundaries.svg)

*Figure E.1. SuperSONIC's logical data flow during a visual task, redrawn from
the NVIDIA system description. A human may supply goals instead of System 2.
The gripper commands have their own interface. The arrows show who consumes
each value, not a common sampling clock.*

For a drawer, a point in the image can identify the handle. It cannot say whether the robot should push or pull. The instruction supplies that distinction. System 1 predicts an action sequence. In the report’s grouped autoregressive variant, an adapted Qwen3.5-9B predicts 20 steps per pass. Four passes cover 80 steps. System 0 uses current sensor feedback to produce new joint targets every 20 milliseconds. The report also describes a flow-matching alternative; the four-pass schedule belongs to the autoregressive policy.

**Trace exercise.** At 50 Hz, a plan spans `80 / 50 = 1.6` seconds.
In the report's deployment dispatcher, manipulation and navigation replan
at 1 Hz, so one second, or 50 control steps, separates scheduled plans.
Terrain traversal and joystick control use 2.5 Hz, a 20-step interval.
A trace of 80 predicted steps does not establish that all 80 were executed.
To reconstruct a missed grasp, match the plan version and executed prefix
to timestamps, measured state, joint targets and gripper commands.

The motion token describes how the body should move; the intention token
also carries targets related to the environment, such as future foot
placements expressed relative to the robot's current pose. Follow one
leg joint. System 0 requests a **position** $a$. At joint position $q$
and velocity $v$, the report's controller gains $K_p$ and $K_d$ give a
**torque command**:

$$
\tau = K_p(a-q)-K_d v.
$$

Two controllers can request the same angle at the same state and command
different torques if their gains differ. Neither the target angle nor the
command tells you where the foot landed. For that, read the **observed
motion** from subsequent frames.

## What did the controller upgrade invalidate?

The team collected approximately 90% of its real-world teleoperation data with earlier controllers. Directly encoding recorded operator motions with the target encoder changed the resulting trajectories.

**Fit at a recorded state.** In *motion retokenization*, the team recovered the source joint targets from the source decoder when its inputs were available, otherwise from the recorded commands. They computed the corresponding torque commands and adjusted the target controller's motion tokens to match them. Both controllers stayed fixed.

**Now move slightly off that state.** Suppose the torques agree at one frame. If the knee bends a little farther than recorded, will both controllers correct by the same amount? The team applied the same perturbations to both controllers' body-state histories. Holding each controller's tokens fixed for the comparison, they measured the change in commanded torque relative to that controller's own unperturbed prediction. The fit included agreement on these changes as well as on the original commands.

**Replay with feedback.** During fitting, both controllers can be given the same recorded state. In the simulated replay that opened this chapter, each step helps determine the state the controller sees next. A small difference in a correction can therefore change the next foot placement and, several steps later, the reach. The perceptive policy learned from the translated demonstrations. Its pickup test asks whether the task succeeded, not whether every correction matched.

| Training condition in Table 11 | Tabletop pickup success |
|---|---:|
| Source controller | 86.7% |
| Target controller, direct re-encoding | 63.3% |
| Target controller 1, fitted tokens | 86.7% |
| Target controller 2, fitted tokens | 96.7% |

These are NVIDIA’s results on a reduced **30-object** set, not a local reproduction or a guarantee about a new environment. The table does not give each target its own direct-re-encoding baseline or the paired success outcomes needed to tell which objects changed. Equal success rates do not establish equal trajectories. In the [DeepSeek case](part-03-model-families/10-deepseek-v4-v41/README.md), a tensor’s meaning depended on the next operation. Here, the consumer is a particular version of a controller.

## The safety question

Suppose the camera loses sight of the handle or a person enters the workspace. Which component can refuse a stale plan, and which one can stop movement independently of the planner? Those are design-review questions. The performance table does not answer them. For a real deployment, ask for the independent stop mechanism, its deadline, evidence that it works under failure, and a way to reconstruct which commands actually reached the hardware.

**Source trail:** Luo et al., [*SuperSONIC: Scaling and Unifying Perceptive Skills for Humanoid Loco-manipulation*](https://nvlabs.github.io/SuperSONIC/SuperSONIC_v0.pdf), §§4–6, particularly §§5.2 and 5.4.1, Figures 23, 28 and 32, Appendix B.1.1 for the torque and feedback comparisons, Table 11, and Appendix F, Figure 65 for the deployed replanning schedule. The training stages distinguish System 0’s PPO from System 1’s later policy refinement with System 0 fixed. No local language-model training run or physical robot experiment is implied.

[Preface](PREFACE.md) · [Contents](README.md)
