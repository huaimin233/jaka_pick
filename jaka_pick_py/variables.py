"""JAKA MiniCobot 的模型、控制和抓取任务参数。

本文件只存放常量及由常量推导出的目标位置，不包含场景操作或运动控制。
后续调整模型路径、控制增益、重力补偿比例、抓取点或运动容差时集中修改此处。
"""

import numpy as np


LOG_PREFIX = "[JAKA_PICK]"


# ----------------------------- 模型配置 -----------------------------

# 路径配置。单元素元组必须保留逗号；同时兼容旧模型路径。
ROBOT_PATHS = ("/World/jaka_lula", "/jaka_lula")

# Lula 使用 YAML 描述运动关节，并从 URDF 中读取连杆、关节和末端 frame。
ROBOT_DESCRIPTION = r"D:\ISAAC\jaka_minicobot\jaka_lula.yaml"
URDF_PATH = r"D:\ISAAC\jaka_minicobot\jaka_lula.urdf"

# 新夹爪两指之间的工具中心点（TCP）
END_EFFECTOR_FRAME = "jaka_gripper_center"

# Lula YAML 中的 cspace 只包含这 6 个机械臂关节。通过名称获取索引，避免假设它们永远排在 Articulation 的前六位。
ARM_JOINTS = tuple(f"joint_{i}" for i in range(1, 7))

# Franka 夹爪由两个直线关节驱动。两个关节使用相同的正位置值，但由于它们在 URDF 中的运动轴方向相反，视觉上会向左右两侧对称移动。
GRIPPER_JOINTS = ("panda_finger_joint1", "panda_finger_joint2")

# 六个机械臂关节的位置控制 PD 增益，顺序与 ARM_JOINTS 一致。Kp 越大，位置跟踪越强；Kd 用于抑制振荡。这里不会覆盖夹爪自身的增益。
ARM_KP = np.array([1200.0, 1000.0, 840.0, 560.0, 400.0, 280.0])
ARM_KD = np.array([130.0, 115.0, 100.0, 75.0, 58.0, 42.0])

# 原 URDF 的最大力矩只有 5～20 N·m，安装约 0.59 kg 的夹爪后容易
# 在重力作用下饱和，造成明显稳态位置误差。下面的值仅用于仿真抓取验证。
ARM_MAX_EFFORTS = np.array([40,40, 30, 20, 20, 10])

# 机器人本体重力补偿比例。1.0 表示使用 PhysX 根据当前 Articulation 姿态、
# 连杆及夹爪惯性参数计算出的完整补偿力矩。
GRAVITY_COMPENSATION_SCALE = 1.0

# 机械臂关节上下限，单位为弧度，用于对 IK 结果做最后一道安全裁剪。
ARM_LOWER = np.array([-6.28, -2.094, -2.1816, -6.28, -2.094, -6.28])
ARM_UPPER = np.array([6.28, 2.094, 2.1816, 6.28, 2.094, 6.28])

# ----------------------------- 通用运动参数 -----------------------------

# 每个仿真帧允许的最大关节角增量（弧度）。值越小，运动越平滑但耗时越长。
MAX_JOINT_STEP = 0.03

# 到达目标后继续等待的帧数，让机械臂在 PD 控制下稳定下来。
SETTLE_FRAMES = 60

# Franka 手指关节的单位是米：0.0 表示完全闭合，0.04 表示完全张开。
GRIPPER_CLOSED = 0.0
GRIPPER_OPEN = 0.04

# 张开/闭合各使用 30 帧平滑插值；张开后保持 60 帧（约 1 秒，具体时间
# 取决于当前仿真帧率），然后再执行闭合动作。
GRIPPER_MOVE_FRAMES = 30
GRIPPER_HOLD_FRAMES = 60


# ======================================================================
# 抓取任务参数（后续修改方块位置、尺寸和抓取高度时，主要编辑这一部分）
# ======================================================================

# 方块初始中心与最终放置中心，单位为米。
CUBE_CENTER = np.array([0.3, 0.1, 0.02], dtype=np.float64)
PLACE_CENTER = np.array([0.0, 0.3, 0.02], dtype=np.float64)

# 脚本会尝试在这些路径中查找方块，并在仿真 reset 前把它移动到 CUBE_CENTER。
# 如果你的方块名称不同，只需把实际 Prim 路径添加到这个元组。
CUBE_PRIM_PATHS = ("/World/Cube", "/Cube")

# 方块边长为 0.04 m，因此顶部表面的世界 Z 坐标为 0.04 m。
CUBE_SIZE = 0.04
CUBE_TOP_Z = CUBE_CENTER[2] + CUBE_SIZE / 2.0
PLACE_TOP_Z = PLACE_CENTER[2] + CUBE_SIZE / 2.0

# 预抓取位置的 TCP 位于方块顶面上方 0.10 m。
# jaka_gripper_center 位于两指夹取中心附近；夹爪最下端比该 frame 低约 9 mm。
# 0.10 m 的间隙已包含夹爪尺寸和额外安全裕量，能避免上方定位时碰到方块。
APPROACH_CLEARANCE = 0.10
PREGRASP_POSITION = np.array(
    [CUBE_CENTER[0], CUBE_CENTER[1], CUBE_TOP_Z + APPROACH_CLEARANCE],
    dtype=np.float64,
)

# 搬运时始终保持与源点预抓取位置相同的安全高度。这样先竖直抬起方块，
# 再水平搬运，避免方块或夹爪扫过地面上的障碍物。
PLACE_PREGRASP_POSITION = np.array(
    [PLACE_CENTER[0], PLACE_CENTER[1], PLACE_TOP_Z + APPROACH_CLEARANCE],
    dtype=np.float64,
)

# 理论夹取中心仍是方块中心。但机械臂采用纯 PD 位置控制，安装夹爪后会因
# 重力产生数毫米的稳态误差：IK 命令已经到位时，真实 TCP 往往仍偏高。
# 因此把“下探命令”额外降低 1mm，使真实夹持区域能够可靠包住方块。
# 若指尖碰到地面，则减小。建议每次只调整 0.002～0.005 m。
GRASP_DEPTH_COMPENSATION = 0.001
GRASP_POSITION = CUBE_CENTER - np.array(
    [0.0, 0.0, GRASP_DEPTH_COMPENSATION], dtype=np.float64
)

# 放置下降采用与抓取相同的深度补偿，使松开夹爪前方块中心回到目标高度。
PLACE_POSITION = PLACE_CENTER - np.array(
    [0.0, 0.0, GRASP_DEPTH_COMPENSATION], dtype=np.float64
)

# 根据官方 Franka finger.stl 实测：指爪关节坐标系到碰撞网格末端为
# 53.879 mm，而 jaka_gripper_center 到同一关节为 45 mm。因此在夹爪
# 垂直向下时，物理指尖末端约位于 TCP 下方 8.879 mm。该值只用于日志
# 诊断，不参与 IK；调整 GRASP_DEPTH_COMPENSATION 即可改变实际下探深度。
FINGERTIP_BELOW_TCP = 0.008879

# Isaac Sim/Lula 使用 [w, x, y, z] 四元数。绕世界 Y 轴旋转 180° 后，
# 夹爪局部 +Z（手指伸出方向）指向世界 -Z，从而保持夹爪垂直向下。
DOWNWARD_ORIENTATION = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)

# 竖直路径的笛卡尔路径点间距。5 mm 间距可让轨迹更接近直线，同时不会
# 因路径点过密而反复调用过多次 IK。
CARTESIAN_WAYPOINT_STEP = 0.005

# 每两个连续 IK 关节解之间使用的控制帧数。增加该值会减慢运动，但可以
# 给物理关节更多时间跟随目标，降低高速切换目标引起的抖动。
FRAMES_PER_WAYPOINT = 3

# 连续 IK 路径中允许的最大相邻关节跳变。如果超过该值，通常意味着 IK
# 切换到了另一解支；此时停止运动比执行突变轨迹更安全。
MAX_IK_JOINT_JUMP = 0.35

# 每段运动结束后，持续重复下发最终目标，直到实际关节误差连续多帧满足
# 条件。原来的 0.012 rad 会把 0.01367 rad 这种仅超出约 0.1° 的稳定误差
# 判为致命失败；放宽到 0.015 rad 仍然是较严格的位置判定。
JOINT_REACHED_TOLERANCE = 0.015
JOINT_STABLE_FRAMES = 8
JOINT_HOLD_TIMEOUT_FRAMES = 240

# TCP 容差设置为 7 mm。当超出容差后停止运动
TCP_POSITION_TOLERANCE = 0.007

# 闭合后等待一小段时间，让接触力和摩擦稳定，再抬起物体。
GRASP_SETTLE_FRAMES = 60

# 放置后保持夹爪张开一段时间，让方块稳定落在地面上再抬起夹爪。
RELEASE_SETTLE_FRAMES = 60

