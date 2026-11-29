"""Spawn the robot and start its Gazebo-backed joint controllers."""

from pathlib import Path
from shlex import quote

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription, logging
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    EmitEvent,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


WORLDS = {
    "rmuc2027": ("rmuc2027", ("-9.6", "1.62435", "0.02", "0.0")),
    "lab": ("heavy_v4_lab", ("0.0", "0.0", "0.003", "0.0")),
}
SPAWN_COORDINATES = (("x", "-x"), ("y", "-y"), ("z", "-z"), ("yaw", "-Y"))


def generate_launch_description():
    share = Path(get_package_share_directory("heavy_v4_sim"))
    gazebo_share = Path(get_package_share_directory("ros_gz_sim"))
    description = xacro.process_file(
        str(share / "urdf" / "heavy_v4.urdf.xacro"),
        mappings={
            "simulation": "true",
            "controllers_file": str(share / "config" / "controllers.yaml"),
        },
    ).toxml()
    state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"robot_description": description, "use_sim_time": True}],
        output="screen",
    )
    clock = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"],
        output="screen",
    )
    controllers = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "--controller-manager", "/controller_manager",
            "--controller-manager-timeout", "45", "--activate-as-group",
            "joint_state_broadcaster", "steer_controller", "wheel_controller",
            "arm_controller", "gripper_controller",
        ],
        output="screen",
    )
    swerve = Node(
        package="heavy_v4_sim",
        executable="swerve_drive",
        parameters=[str(share / "config" / "swerve.yaml"), {"use_sim_time": True}],
        output="screen",
    )

    def after_success(next_action, description):
        def on_exit(event, _context):
            if event.returncode == 0:
                return [next_action]
            reason = f"{description} failed with exit code {event.returncode}"
            logging.get_logger("heavy_v4_sim").error(reason)
            return [EmitEvent(event=Shutdown(reason=reason))]
        return on_exit

    def start_world(context):
        world_name, default_pose = WORLDS[LaunchConfiguration("world").perform(context)]
        world_path = share / "worlds" / f"{world_name}.sdf"
        gui = LaunchConfiguration("gui").perform(context) == "true"
        flags = "-r" if gui else "-r -s"
        gazebo = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(gazebo_share / "launch" / "gz_sim.launch.py")),
            launch_arguments={
                "gz_args": f"{flags} {quote(str(world_path))}",
                "on_exit_shutdown": "true",
            }.items(),
        )
        pose_args = []
        for (coordinate, flag), default in zip(SPAWN_COORDINATES, default_pose):
            override = LaunchConfiguration(f"spawn_{coordinate}").perform(context)
            pose_args.extend([flag, override or default])
        spawn = Node(
            package="ros_gz_sim",
            executable="create",
            arguments=[
                "-world", world_name, "-name", "heavy_v4",
                "-topic", "/robot_description", *pose_args,
            ],
            output="screen",
        )
        return [
            RegisterEventHandler(OnProcessExit(
                target_action=spawn, on_exit=after_success(controllers, "Robot spawn"),
            )),
            gazebo,
            spawn,
        ]

    return LaunchDescription([
        DeclareLaunchArgument(
            "gui", default_value="true", choices=["true", "false"], description="Start the Gazebo GUI",
        ),
        DeclareLaunchArgument(
            "world", default_value="rmuc2027", choices=list(WORLDS),
            description="Gazebo world to load",
        ),
        *[
            DeclareLaunchArgument(
                f"spawn_{coordinate}", default_value="",
                description=f"Override the world's default spawn {coordinate} (meters or radians)",
            )
            for coordinate, _ in SPAWN_COORDINATES
        ],
        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", str(share.parent)),
        RegisterEventHandler(OnProcessExit(
            target_action=controllers, on_exit=after_success(swerve, "Controller activation"),
        )),
        state_publisher, clock, OpaqueFunction(function=start_world),
    ])
