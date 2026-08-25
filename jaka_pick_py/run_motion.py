"""JAKA MiniCobot 抓取任务的唯一运行入口。

在 Isaac Sim Script Editor 或 Isaac Sim VS Code 扩展中运行本文件即可。
入口负责把拆分目录加入模块搜索路径、初始化 Stage/Articulation/Lula，
然后启动 pick_and_place.py 中定义的完整抓放流程。
"""

import asyncio
import importlib
import sys
import traceback

import omni.usd  # type: ignore[import-not-found]

from pathlib import Path
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.robot_motion.motion_generation import (
    ArticulationKinematicsSolver,
    LulaKinematicsSolver,
)


# Script Editor 的当前工作目录不一定是本文件目录；显式加入搜索路径，确保
# variables.py、control.py 和 pick_and_place.py 可以被稳定导入。

#MODULE_DIR = Path(__file__).parent
MODULE_DIR = str(Path(__file__).resolve().parent)  #自动获取路径
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

# Isaac Sim 的 Python 解释器会在整个应用运行期间保持不退出。模块第一次
# import 后会缓存在 sys.modules 中；如果只修改 variables.py 再重新运行本
# 文件，普通 import 会继续使用旧变量。这里必须按依赖顺序重新加载：
#
# 1. variables：读取最新参数和派生目标位置；
# 2. control：重新执行 ``from variables import *``，更新控制函数使用的参数；
# 3. pick_and_place：重新导入最新的变量和控制函数。
#
# 这样修改 CUBE_CENTER、PLACE_CENTER、控制增益或容差后，无需重启
# Isaac Sim，下一次运行 run_motion.py 就会采用新值。
import variables as _variables_module  # noqa: E402
import control as _control_module  # noqa: E402
import pick_and_place as _pick_and_place_module  # noqa: E402

_variables_module = importlib.reload(_variables_module)
_control_module = importlib.reload(_control_module)
_pick_and_place_module = importlib.reload(_pick_and_place_module)

from variables import (  # noqa: E402
    ARM_JOINTS,
    END_EFFECTOR_FRAME,
    GRAVITY_COMPENSATION_SCALE,
    GRIPPER_JOINTS,
    ROBOT_DESCRIPTION,
    URDF_PATH,
)
from control import (  # noqa: E402
    configure_arm_controller,
    find_robot_path,
    get_arm_gravity_compensation,
    joint_indices,
    log,
    place_cube_for_validation,
)
from pick_and_place import execute_pick_sequence  # noqa: E402


async def run_motion() -> bool:
    """完成 Stage 检查和机器人初始化，然后启动独立的抓取流程。"""

    log("Background motion task started")

    # Script Editor 在当前已打开的 Stage 上执行代码，不在脚本里重复打开 USD。
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No USD stage is open")

    # 复用已有 World；如果当前场景还没有 World 实例则创建一个。
    world = World.instance() or World()
    robot = SingleArticulation(find_robot_path(stage), name="jaka_lula")

    # 在物理 reset 前把方块放入已验证的抓取位置。若未找到方块，脚本仍可
    # 执行动作流程，但需要用户确保场景中的方块位置与 CUBE_CENTER 一致。
    place_cube_for_validation(stage)

    # reset 后初始化 Articulation，确保 DOF、控制器和物理句柄均可用。
    world.reset()
    robot.initialize()

    # 分别解析机械臂和夹爪关节索引。后续每个动作只控制对应的关节子集。
    arm_indices = joint_indices(robot, ARM_JOINTS)
    gripper_indices = joint_indices(robot, GRIPPER_JOINTS)
    configure_arm_controller(robot, arm_indices)
    initial_gravity_efforts = get_arm_gravity_compensation(robot, arm_indices)
    log(
        "Gravity compensation enabled for arm joints only: "
        f"scale={GRAVITY_COMPENSATION_SCALE:.2f}, "
        f"initial efforts={initial_gravity_efforts} N*m"
    )

    # Lula 负责纯运动学计算；ArticulationKinematicsSolver 负责把 Lula 的
    # 6 维关节结果转换成可直接发送给 Isaac Sim Articulation 的动作。
    lula = LulaKinematicsSolver(ROBOT_DESCRIPTION, URDF_PATH)

    # 重要：Lula 默认认为机器人基座位于世界原点，并不会从 Articulation
    # 自动读取基座位姿。下面两行的同步操作确保 Lula 的世界坐标系与 Articulation 一致，否则 IK 结果会偏离实际位置。
    base_position, base_orientation = robot.get_world_pose()
    lula.set_robot_base_pose(base_position, base_orientation)

    ik_solver = ArticulationKinematicsSolver(robot, lula, END_EFFECTOR_FRAME)

    log(f"Robot DOFs ({robot.num_dof}): {robot.dof_names}")
    log(
        f"Lula base pose synchronized: position={base_position}, "
        f"orientation={base_orientation}"
    )
    log(f"Arm indices: {arm_indices.tolist()}; end effector: {END_EFFECTOR_FRAME}")
    log(f"Gripper indices: {gripper_indices.tolist()}")

    return await execute_pick_sequence(
        robot,
        ik_solver,
        arm_indices,
        gripper_indices,
    )


def report_task_result(task: asyncio.Task) -> None:
    """读取后台任务结果，避免异常被 asyncio 静默保存而没有可见输出。"""
    if task.cancelled():
        log("Background motion task was cancelled", "warning")
        return

    try:
        success = bool(task.result())
    except Exception:
        # traceback 会包含具体文件行号；同时写入标准输出和 Kit Console。
        log(
            "Background motion task crashed:\n" + traceback.format_exc(),
            "error",
        )
        return

    if success:
        log("Background motion task completed successfully")
    else:
        log(
            "Background motion task ended early or completed with warnings. "
            "Check the last step message above.",
            "warning",
        )


# Isaac Sim Script Editor 已经管理 asyncio 事件循环，不能使用 asyncio.run()。
# 保存 task 并注册完成回调：后台异常、主动中止和正常结束都会产生明确日志。
log("Script accepted; asynchronous progress is also available in Window > Console")
MOTION_TASK = asyncio.ensure_future(run_motion())
MOTION_TASK.add_done_callback(report_task_result)
