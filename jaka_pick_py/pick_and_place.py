"""JAKA MiniCobot 的抓取—搬运—放置运动流程。

本文件只负责动作顺序和流程级错误处理。模型参数来自 variables.py，
所有底层执行操作来自 control.py；运行入口位于 run_motion.py。
"""

import numpy as np

from isaacsim.core.prims import SingleArticulation
from isaacsim.robot_motion.motion_generation import ArticulationKinematicsSolver

try:
    from .variables import *
    from .control import *
except ImportError:
    # 允许 run_motion.py 作为 Script Editor 的独立入口从同目录导入。
    from variables import *
    from control import *


# ======================================================================
# 抓取控制流程（动作顺序集中在这里，方便后续单独增删或调整步骤）
# ======================================================================

async def execute_pick_sequence(
    robot: SingleArticulation,
    ik_solver: ArticulationKinematicsSolver,
    arm_indices: np.ndarray,
    gripper_indices: np.ndarray,
) -> bool:
    """抓起方块、搬运至目标点、释放方块，最后恢复初始关节姿态。

    流程：
    1. 保存机械臂初始关节姿态。
    2. 移动到源方块上方，张开夹爪并竖直下降。
    3. 闭合夹爪抓住方块，再沿原路径竖直抬起。
    4. 在安全高度把方块搬运到放置点正上方。
    5. 竖直下降到放置高度，张开夹爪释放方块。
    6. 竖直抬起夹爪，最后恢复初始关节姿态。

    所有笛卡尔路径都会在抓取前预先求解。任一路径不可达时不开始抓取，
    避免机械臂抓住方块后才发现放置位置不可达。
    """
    initial_arm_positions = np.asarray(
        robot.get_joint_positions(), dtype=np.float64
    )[arm_indices].copy()

    log("\n========== Pick-and-place sequence started ==========")
    log(
        f"Pick center: {CUBE_CENTER}; place center: {PLACE_CENTER}; "
        f"cube top Z: {CUBE_TOP_Z:.3f}"
    )
    log(
        f"Pregrasp TCP: {PREGRASP_POSITION}; commanded grasp TCP: "
        f"{GRASP_POSITION} (depth compensation={GRASP_DEPTH_COMPENSATION:.3f} m)"
    )
    log(
        f"Preplace TCP: {PLACE_PREGRASP_POSITION}; commanded place TCP: "
        f"{PLACE_POSITION}"
    )

    # -------------------------- 全流程运动学预规划 --------------------------
    # 先求预抓取姿态以及后续所有笛卡尔路径；全部成功后才发送第一条关节
    # 命令。这里验证的是运动学可达性和 IK 连续性，不代表 PhysX 中的关节
    # 一定能零误差跟踪，所以执行阶段仍保留终点收敛检查。
    log("[PLAN] Solving the complete pick-and-place IK before any motion")
    pregrasp_command, pregrasp_success = solve_ik(
        ik_solver,
        PREGRASP_POSITION,
        DOWNWARD_ORIENTATION,
        initial_arm_positions,
    )
    if not pregrasp_success:
        log(
            f"Planning failed: pregrasp pose is unreachable: {PREGRASP_POSITION}",
            "error",
        )
        return False
    pregrasp_command = np.clip(pregrasp_command, ARM_LOWER, ARM_UPPER)

    # 初始姿态到预抓取姿态采用关节空间插值；目标 IK 在此处已经求出，执行
    # 阶段不会再次调用 IK，也不会因为真实关节略有滞后而切换解支。
    approach_delta = pregrasp_command - initial_arm_positions
    approach_steps = max(
        1, int(np.ceil(np.max(np.abs(approach_delta)) / MAX_JOINT_STEP))
    )
    approach_joint_path = np.asarray(
        [
            initial_arm_positions + ratio * approach_delta
            for ratio in np.linspace(0.0, 1.0, approach_steps + 1)
        ],
        dtype=np.float64,
    )

    pick_descent_path = solve_cartesian_joint_path(
        ik_solver,
        PREGRASP_POSITION,
        GRASP_POSITION,
        DOWNWARD_ORIENTATION,
        pregrasp_command,
        label="pick descent path",
    )
    if pick_descent_path is None:
        log("Cannot solve the vertical pick path", "error")
        return False

    transport_path = solve_cartesian_joint_path(
        ik_solver,
        PREGRASP_POSITION,
        PLACE_PREGRASP_POSITION,
        DOWNWARD_ORIENTATION,
        pick_descent_path[0],
        label="transport path",
    )
    if transport_path is None:
        log("Cannot solve the safe-height transport path", "error")
        return False

    place_descent_path = solve_cartesian_joint_path(
        ik_solver,
        PLACE_PREGRASP_POSITION,
        PLACE_POSITION,
        DOWNWARD_ORIENTATION,
        transport_path[-1],
        label="place descent path",
    )
    if place_descent_path is None:
        log("Cannot solve the vertical place path", "error")
        return False

    log(
        "[PLAN] Complete IK plan succeeded; motion starts now: "
        f"approach points={len(approach_joint_path)}, "
        f"pick points={len(pick_descent_path)}, "
        f"transport points={len(transport_path)}, "
        f"place points={len(place_descent_path)}"
    )

    # 步骤 1：所有路径已经规划成功，现在才开始移动到方块正上方。
    log("[1/10] Moving above the source cube with downward orientation")
    if not await execute_joint_path(
        robot,
        arm_indices,
        approach_joint_path,
        ik_solver=ik_solver,
        target_position=PREGRASP_POSITION,
    ):
        log(
            "Step 1 failed: IK plan was valid, but the simulated joints did not "
            "converge to the pregrasp target. Inspect joint/TCP errors above.",
            "error",
        )
        return False
    report_tcp_error(ik_solver, PREGRASP_POSITION, "Pregrasp target")

    # 步骤 2：在源点安全高度张开夹爪。
    log("[2/10] Opening gripper above the source cube")
    await move_gripper(robot, gripper_indices, GRIPPER_OPEN)
    await wait_frames(GRIPPER_HOLD_FRAMES)

    # 步骤 3：竖直下降到带补偿的抓取高度。
    log("[3/10] Descending vertically to the grasp height")
    if not await execute_joint_path(
        robot,
        arm_indices,
        pick_descent_path,
        ik_solver=ik_solver,
        target_position=GRASP_POSITION,
    ):
        log("Step 3 stopped: grasp target did not converge", "error")
        return False
    report_tcp_error(ik_solver, GRASP_POSITION, "Grasp target")
    report_grasp_height(ik_solver, CUBE_CENTER)

    # 步骤 4：闭合夹爪，等待接触稳定。
    log("[4/10] Closing gripper around the cube")
    await move_gripper(robot, gripper_indices, GRIPPER_CLOSED)
    await wait_frames(GRASP_SETTLE_FRAMES)

    # 步骤 5：倒放源点下降轨迹，竖直抬起方块。
    log("[5/10] Lifting the cube vertically")
    if not await execute_joint_path(
        robot,
        arm_indices,
        pick_descent_path[::-1].copy(),
        ik_solver=ik_solver,
        target_position=PREGRASP_POSITION,
    ):
        log("Step 5 stopped: loaded lift target did not converge", "error")
        return False
    report_tcp_error(ik_solver, PREGRASP_POSITION, "Lift target")

    # 步骤 6：在固定安全高度水平搬运；全程保持夹爪垂直向下和闭合。
    log("[6/10] Transporting the cube to the destination")
    if not await execute_joint_path(
        robot,
        arm_indices,
        transport_path,
        ik_solver=ik_solver,
        target_position=PLACE_PREGRASP_POSITION,
    ):
        log("Step 6 stopped: transport target did not converge", "error")
        return False
    report_tcp_error(ik_solver, PLACE_PREGRASP_POSITION, "Transport target")

    # 步骤 7：从目标点上方竖直下降到放置高度。
    log("[7/10] Descending vertically to the place height")
    if not await execute_joint_path(
        robot,
        arm_indices,
        place_descent_path,
        ik_solver=ik_solver,
        target_position=PLACE_POSITION,
    ):
        log("Step 7 stopped: place target did not converge", "error")
        return False
    report_tcp_error(ik_solver, PLACE_POSITION, "Place target")
    report_grasp_height(ik_solver, PLACE_CENTER)

    # 步骤 8：张开夹爪释放方块，并等待方块落稳。
    log("[8/10] Opening gripper to release the cube")
    await move_gripper(robot, gripper_indices, GRIPPER_OPEN)
    await wait_frames(RELEASE_SETTLE_FRAMES)

    # 步骤 9：释放后倒放目标点下降轨迹，避免抬升时碰到方块。
    log("[9/10] Lifting the empty gripper vertically")
    empty_lift_reached = await execute_joint_path(
        robot,
        arm_indices,
        place_descent_path[::-1].copy(),
        ik_solver=ik_solver,
        target_position=PLACE_PREGRASP_POSITION,
    )
    if not empty_lift_reached:
        # 方块已经释放，此时继续回初始关节姿态比停在放置区更合理。这里只
        # 忽略“终点未完全收敛”，轨迹执行期间真正的异常仍由 task 回调捕获。
        log(
            "Step 9 warning: empty lift did not fully converge; "
            "continuing with return-to-initial recovery",
            "warning",
        )

    # 步骤 10：恢复运行脚本前的机械臂关节姿态，然后闭合夹爪。
    log("[10/10] Returning arm to its initial joint configuration")
    returned_to_initial = await move_arm_joints(
        robot, arm_indices, initial_arm_positions
    )
    if not returned_to_initial:
        log(
            "Step 10 warning: initial joint configuration did not fully converge",
            "warning",
        )
    await move_gripper(robot, gripper_indices, GRIPPER_CLOSED)
    await wait_frames(SETTLE_FRAMES)
    success = empty_lift_reached and returned_to_initial
    status = "SUCCESS" if success else "FINISHED WITH CONVERGENCE WARNINGS"
    log(f"========== Pick-and-place sequence {status} ==========\n")
    return success

