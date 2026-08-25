"""JAKA MiniCobot 的通用控制函数。

包含统一日志、Stage Prim 查找、关节索引解析、控制器配置、机械臂重力补偿、
夹爪插值、Lula IK、笛卡尔路径预求解、关节轨迹执行和终点误差诊断。
本文件不规定抓放动作顺序，因此这些函数可被其他任务流程直接复用。
"""

import builtins

import carb
import numpy as np
import omni.kit.app  # type: ignore[import-not-found]
from pxr import Gf, Sdf, UsdGeom  # type: ignore[import-not-found]

from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot_motion.motion_generation import ArticulationKinematicsSolver

try:
    from .variables import *
except ImportError:
    # Isaac Sim Script Editor 直接运行文件时没有包上下文，回退到同目录导入。
    from variables import *


def log(message: object, level: str = "info") -> None:
    """同时写入标准输出和 Kit Console，保证异步阶段的日志可见。

    Code Editor 的“输出”面板通常只捕获脚本提交时的同步输出，而本脚本的
    主流程运行在后台 asyncio task 中。因此运行进度还要写入 carb 日志；
    可在 Isaac Sim 的 Window > Console 中查看完整信息。
    """
    text = str(message)
    builtins.print(text, flush=True)
    kit_message = f"{LOG_PREFIX} {text}"
    if level == "error":
        carb.log_error(kit_message)
    elif level == "warning":
        carb.log_warn(kit_message)
    else:
        carb.log_info(kit_message)


def find_robot_path(stage) -> str:
    """在当前 Stage 中查找 JAKA 根 Prim。

    新模型位于 ``/World/jaka_lula``，旧模型可能位于 ``/jaka_lula``。
    如果两个路径都不存在，则尽早抛出易于理解的错误。
    """
    for path in ROBOT_PATHS:
        if stage.GetPrimAtPath(path).IsValid():
            return path
    raise RuntimeError(f"Cannot find JAKA robot at {ROBOT_PATHS}")


def place_cube_for_validation(stage) -> str | None:
    """把场景中的方块移动到抓取任务配置位置。

    该操作在 ``world.reset()`` 之前执行，因此带 RigidBody 的方块也会从新的
    初始位置开始仿真。函数只修改平移，不改变方块尺寸、旋转或物理属性。

    Returns:
        找到并移动方块时返回其 Prim 路径；未找到时返回 None。
    """
    for path in CUBE_PRIM_PATHS:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            continue

        xform = UsdGeom.Xformable(prim)
        translate_op = next(
            (
                op
                for op in xform.GetOrderedXformOps()
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate
            ),
            None,
        )
        if translate_op is None:
            translate_op = xform.AddTranslateOp()

        # 大多数 Kit Prim 使用 double3 translate；同时兼容 float3 属性。
        vector_type = (
            Gf.Vec3f
            if translate_op.GetAttr().GetTypeName() == Sdf.ValueTypeNames.Float3
            else Gf.Vec3d
        )
        translate_op.Set(vector_type(*CUBE_CENTER.tolist()))
        log(f"Cube moved to {CUBE_CENTER} at {path}")
        return path

    log(
        f"Cube not found at {CUBE_PRIM_PATHS}; place it manually at {CUBE_CENTER}",
        "warning",
    )
    return None


def joint_indices(robot: SingleArticulation, names: tuple[str, ...]) -> np.ndarray:
    """把关节名称转换为 Articulation 内的 DOF 索引。

    新增夹爪后机器人共有 8 个 DOF。按名称映射能保证后续动作只发送给
    JAKA 的 6 个关节，即使 USD 中的 DOF 排序以后发生变化也仍然有效。
    """
    missing = [name for name in names if name not in robot.dof_names]
    if missing:
        raise RuntimeError(f"Missing robot joints: {missing}; available: {robot.dof_names}")
    return np.array([robot.dof_names.index(name) for name in names], dtype=np.int64)


def configure_arm_controller(robot: SingleArticulation, arm_indices: np.ndarray) -> None:
    """设置机械臂 PD 增益和最大力矩，同时保留夹爪控制参数。

    ``controller.set_gains`` 要求数组长度等于整个 Articulation 的 DOF 数。
    因此先读取完整的 8 维增益，再仅替换机械臂对应的 6 个位置。这样可以
    避免原代码中 6 维数组写入 8 DOF 模型所造成的 shape mismatch。
    """
    controller = robot.get_articulation_controller()

    # copy() 防止直接修改控制器返回数组所共享的底层数据。
    kps, kds = (np.asarray(values).copy() for values in controller.get_gains())
    kps[arm_indices], kds[arm_indices] = ARM_KP, ARM_KD
    controller.set_gains(kps=kps, kds=kds)
    controller.set_max_efforts(values=ARM_MAX_EFFORTS, joint_indices=arm_indices)
    log(f"Configured arm max efforts: {controller.get_max_efforts()[arm_indices]}")


def get_arm_gravity_compensation(
    robot: SingleArticulation,
    arm_indices: np.ndarray,
) -> np.ndarray:
    """返回当前姿态下六个机械臂关节的重力补偿力矩，单位为 N·m。

    Isaac Sim 6.0.1 的 SingleArticulation 尚未直接转发该查询函数，因此从
    其底层 ArticulationView 读取。PhysX 返回值已经是“抵消重力”的方向，
    不需要再次取负号。只查询 arm_indices，不向两个夹爪 DOF 下发力矩。
    """
    gravity = robot._articulation_view.get_generalized_gravity_forces(  # noqa: SLF001
        joint_indices=arm_indices
    )
    if gravity is None:
        raise RuntimeError(
            "Cannot read gravity compensation forces; the PhysX articulation "
            "view may not be initialized"
        )

    gravity = np.asarray(gravity, dtype=np.float64)
    # 单机器人 ArticulationView 返回形状 (1, 6)，转换为 ArticulationAction
    # 需要的 (6,)；同时兼容未来接口直接返回一维数组的情况。
    if gravity.ndim == 2:
        gravity = gravity[0]
    gravity = gravity.reshape(-1)
    if gravity.shape != (len(arm_indices),):
        raise RuntimeError(
            f"Unexpected gravity compensation shape: {gravity.shape}; "
            f"expected ({len(arm_indices)},)"
        )

    gravity *= GRAVITY_COMPENSATION_SCALE
    return gravity


def apply_arm_position_with_gravity(
    robot: SingleArticulation,
    arm_indices: np.ndarray,
    target_positions: np.ndarray,
) -> None:
    """同时下发位置目标和当前姿态对应的机器人本体重力前馈力矩。"""
    gravity_efforts = get_arm_gravity_compensation(robot, arm_indices)
    robot.apply_action(
        ArticulationAction(
            joint_positions=np.asarray(target_positions, dtype=np.float64),
            joint_efforts=gravity_efforts,
            joint_indices=arm_indices,
        )
    )


async def wait_frames(frames: int) -> None:
    """异步等待指定数量的 Kit 更新帧，同时保持界面和物理仿真响应。"""
    app = omni.kit.app.get_app()
    for _ in range(frames):
        await app.next_update_async()


async def move_gripper(
    robot: SingleArticulation,
    gripper_indices: np.ndarray,
    target_position: float,
    move_frames: int = GRIPPER_MOVE_FRAMES,
) -> None:
    """平滑地张开或闭合 Franka 两指夹爪。

    Args:
        robot: 已初始化的 JAKA+夹爪 Articulation。
        gripper_indices: 两个夹爪关节在 8-DOF Articulation 中的索引。
        target_position: 每根手指的目标位移，单位为米；有效范围 0～0.04。
        move_frames: 从当前位置移动到目标位置所使用的仿真帧数。

    这里同时控制两个手指关节，以便在 PhysX 模式下也能稳定、对称地运动，
    不依赖特定物理后端是否启用了 URDF mimic joint 功能。
    """
    if move_frames < 1:
        raise ValueError("move_frames must be at least 1")
    
    # 防止输入值超出 URDF 中定义的夹爪关节范围 [0.0, 0.04] m。
    target_value = float(np.clip(target_position, GRIPPER_CLOSED, GRIPPER_OPEN))
    current = np.asarray(robot.get_joint_positions(), dtype=np.float64)[gripper_indices]
    target = np.full(len(gripper_indices), target_value, dtype=np.float64)
    delta = target - current

    state = "opening" if target_value > np.mean(current) else "closing"
    log(f"Gripper {state}: {current} -> {target}")

    # 只向 gripper_indices 下发动作，因此机械臂的 6 个关节保持当前位置。
    for ratio in np.linspace(1.0 / move_frames, 1.0, move_frames):
        robot.apply_action(
            ArticulationAction(
                joint_positions=current + ratio * delta,
                joint_indices=gripper_indices,
            )
        )
        await wait_frames(1)


def solve_ik(
    ik_solver: ArticulationKinematicsSolver,
    position: np.ndarray,
    orientation: np.ndarray,
    warm_start: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """使用显式 warm start 求解 6 维 IK，便于连续路径保持同一解支。"""
    lula = ik_solver.get_kinematics_solver()
    joints, success = lula.compute_inverse_kinematics(
        END_EFFECTOR_FRAME,
        np.asarray(position, dtype=np.float64),
        np.asarray(orientation, dtype=np.float64),
        np.asarray(warm_start, dtype=np.float64),
        0.002,
        0.03,
    )
    return np.asarray(joints, dtype=np.float64), bool(success)


def solve_cartesian_joint_path(
    ik_solver: ArticulationKinematicsSolver,
    start: np.ndarray,
    end: np.ndarray,
    orientation: np.ndarray,
    initial_joints: np.ndarray,
    label: str = "Cartesian path",
) -> np.ndarray | None:
    """预先求解整条笛卡尔直线对应的连续关节轨迹。

    每个路径点都以上一个路径点的 IK 解作为 warm start，而不是使用尚未追上
    命令的真实关节位置。这可以避免接近奇异区时在不同 IK 解支之间跳变。
    """
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    distance = float(np.linalg.norm(end - start))
    waypoint_count = max(1, int(np.ceil(distance / CARTESIAN_WAYPOINT_STEP)))
    log(
        f"Planning {label}: start={start}, end={end}, "
        f"distance={distance:.3f} m, waypoints={waypoint_count}"
    )

    previous = np.asarray(initial_joints, dtype=np.float64).copy()
    joint_path = [previous.copy()]

    for index, ratio in enumerate(
        np.linspace(1.0 / waypoint_count, 1.0, waypoint_count), start=1
    ):
        waypoint = start + ratio * (end - start)
        joints, success = solve_ik(ik_solver, waypoint, orientation, previous)
        if not success:
            log(
                f"{label} IK failed at waypoint {index}/{waypoint_count}: "
                f"{waypoint}",
                "error",
            )
            return None

        jump = float(np.max(np.abs(joints - previous)))
        if jump > MAX_IK_JOINT_JUMP:
            log(
                f"{label} unsafe IK branch jump at waypoint "
                f"{index}/{waypoint_count}: {jump:.3f} rad; "
                "trajectory aborted",
                "error",
            )
            return None

        joint_path.append(np.clip(joints, ARM_LOWER, ARM_UPPER))
        previous = joints

    log(f"Planning {label} succeeded")
    return np.asarray(joint_path, dtype=np.float64)


async def hold_arm_target(
    robot: SingleArticulation,
    arm_indices: np.ndarray,
    target: np.ndarray,
    ik_solver: ArticulationKinematicsSolver | None = None,
    target_position: np.ndarray | None = None,
) -> bool:
    """重复保持最终目标，直到关节误差和可选 TCP 误差都稳定收敛。"""
    target = np.asarray(target, dtype=np.float64)
    stable_frames = 0
    last_joint_error = float("inf")
    last_tcp_error = float("inf")

    for frame in range(JOINT_HOLD_TIMEOUT_FRAMES):
        apply_arm_position_with_gravity(robot, arm_indices, target)
        await wait_frames(1)

        actual = np.asarray(robot.get_joint_positions(), dtype=np.float64)[arm_indices]
        last_joint_error = float(np.max(np.abs(target - actual)))

        tcp_reached = True
        if ik_solver is not None and target_position is not None:
            actual_tcp, _ = ik_solver.compute_end_effector_pose(position_only=True)
            last_tcp_error = float(np.linalg.norm(actual_tcp - target_position))
            tcp_reached = last_tcp_error <= TCP_POSITION_TOLERANCE

        reached = last_joint_error <= JOINT_REACHED_TOLERANCE and tcp_reached
        stable_frames = stable_frames + 1 if reached else 0
        if stable_frames >= JOINT_STABLE_FRAMES:
            return True

        if (frame + 1) % 60 == 0:
            log(
                "Waiting for target convergence: "
                f"frame={frame + 1}/{JOINT_HOLD_TIMEOUT_FRAMES}, "
                f"joint error={last_joint_error:.5f} rad, "
                f"TCP error={last_tcp_error:.5f} m"
            )

    log(
        "Target did not fully converge; "
        f"joint error={last_joint_error:.5f} rad, TCP error={last_tcp_error:.5f} m",
        "warning",
    )
    return False


async def execute_joint_path(
    robot: SingleArticulation,
    arm_indices: np.ndarray,
    joint_path: np.ndarray,
    ik_solver: ArticulationKinematicsSolver | None = None,
    target_position: np.ndarray | None = None,
) -> bool:
    """按固定节拍执行预求解轨迹，并在终点等待实际关节收敛。"""
    previous_command = np.asarray(joint_path[0], dtype=np.float64)

    for target in joint_path[1:]:
        target = np.asarray(target, dtype=np.float64)
        for ratio in np.linspace(
            1.0 / FRAMES_PER_WAYPOINT, 1.0, FRAMES_PER_WAYPOINT
        ):
            command = previous_command + ratio * (target - previous_command)
            apply_arm_position_with_gravity(robot, arm_indices, command)
            await wait_frames(1)
        previous_command = target

    return await hold_arm_target(
        robot,
        arm_indices,
        joint_path[-1],
        ik_solver=ik_solver,
        target_position=target_position,
    )


def report_tcp_error(
    ik_solver: ArticulationKinematicsSolver,
    target_position: np.ndarray,
    label: str,
) -> float:
    """输出真实 TCP 与目标位置之间的距离，避免只看命令值判断是否到达。"""
    actual_position, _ = ik_solver.compute_end_effector_pose(position_only=True)
    error = float(np.linalg.norm(actual_position - target_position))
    status = "OK" if error <= TCP_POSITION_TOLERANCE else "TOO LARGE"
    log(f"{label} actual TCP={actual_position}, error={error:.4f} m [{status}]")
    return error


def report_grasp_height(
    ik_solver: ArticulationKinematicsSolver,
    cube_center: np.ndarray,
) -> None:
    """报告真实 TCP、估算物理指尖与方块中心之间的竖直关系。

    负值表示对应位置已经低于方块中心，正值表示仍在方块中心上方。这里
    使用真实关节状态计算 TCP，而不是使用 IK 命令值，所以可直接用于调整
    ``GRASP_DEPTH_COMPENSATION``。
    """
    actual_tcp, _ = ik_solver.compute_end_effector_pose(position_only=True)
    tcp_relative_z = float(actual_tcp[2] - cube_center[2])
    fingertip_z = float(actual_tcp[2] - FINGERTIP_BELOW_TCP)
    fingertip_relative_z = fingertip_z - float(cube_center[2])

    log(
        "Grasp height check: "
        f"cube center Z={cube_center[2]:.4f} m, "
        f"actual TCP Z={actual_tcp[2]:.4f} m "
        f"(relative {tcp_relative_z:+.4f} m), "
        f"estimated fingertip Z={fingertip_z:.4f} m "
        f"(relative {fingertip_relative_z:+.4f} m)"
    )


async def move_to(
    robot: SingleArticulation,
    ik_solver: ArticulationKinematicsSolver,
    arm_indices: np.ndarray,
    position: np.ndarray,
    orientation: np.ndarray,
    max_step: float = MAX_JOINT_STEP,
) -> bool:
    """求解单个目标姿态，平滑移动，并等待真实关节到达目标。"""
    current = np.asarray(robot.get_joint_positions(), dtype=np.float64)[arm_indices]
    target, success = solve_ik(ik_solver, position, orientation, current)
    if not success:
        log(f"IK failed for target {position}", "error")
        return False

    target = np.clip(target, ARM_LOWER, ARM_UPPER)
    delta = target - current
    steps = max(1, int(np.ceil(np.max(np.abs(delta)) / max_step)))
    path = np.asarray(
        [current + ratio * delta for ratio in np.linspace(0.0, 1.0, steps + 1)]
    )
    reached = await execute_joint_path(
        robot,
        arm_indices,
        path,
        ik_solver=ik_solver,
        target_position=np.asarray(position, dtype=np.float64),
    )
    report_tcp_error(ik_solver, np.asarray(position), "Pose target")
    return reached


async def move_arm_joints(
    robot: SingleArticulation,
    arm_indices: np.ndarray,
    target_positions: np.ndarray,
    max_step: float = MAX_JOINT_STEP,
) -> bool:
    """平滑恢复给定关节姿态，并等待真实关节收敛。"""
    current = np.asarray(robot.get_joint_positions(), dtype=np.float64)[arm_indices]
    target = np.clip(np.asarray(target_positions, dtype=np.float64), ARM_LOWER, ARM_UPPER)
    delta = target - current
    steps = max(1, int(np.ceil(np.max(np.abs(delta)) / max_step)))
    path = np.asarray(
        [current + ratio * delta for ratio in np.linspace(0.0, 1.0, steps + 1)]
    )
    return await execute_joint_path(robot, arm_indices, path)

