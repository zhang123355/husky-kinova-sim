#!/usr/bin/env bash
# 项目统一入口。
#
# 常用任务：
#   ./launch.sh mapping      启动 2D 激光 SLAM 建图和 RViz
#   ./launch.sh save_map X   把当前 SLAM 地图保存为 maps/X.yaml + X.pgm
#   ./launch.sh navigate X   载入已保存地图，启动 AMCL + Nav2
#   ./launch.sh full         新建 Gazebo，执行绿箱/黄块完整抓放并返回起点
#   ./launch.sh room_search  寻物、边走边抓、边退边收臂，并携物返回起点
#
# 脚本只负责选择启动组合；建图/导航节点在 *.launch.py，
# 抓放任务分别在 pick_carton.py 和 room_search.py。
set -eo pipefail

workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
setup_path="$workspace/clearpath"
mode="${1:-sim}"

if [[ "$mode" == install ]]; then
    exec sudo apt-get install ros-humble-clearpath-simulator ros-humble-cv-bridge python3-opencv
fi
if [[ "$mode" == install_mapping ]]; then
    exec sudo apt-get install ros-humble-slam-toolbox ros-humble-nav2-map-server
fi
if [[ "$mode" == install_navigation ]]; then
    exec sudo apt-get install ros-humble-navigation2 ros-humble-nav2-bringup
fi

source /opt/ros/humble/setup.bash
if ! ros2 pkg prefix clearpath_gz >/dev/null 2>&1; then
    printf '请先在 VS Code 运行「安装 Clearpath 官方仿真依赖」。\n' >&2
    exit 1
fi

export ROS_DOMAIN_ID=45
export IGN_PARTITION=husky_kinova_training
export GZ_PARTITION="$IGN_PARTITION"
export IGN_GAZEBO_RESOURCE_PATH="$workspace/worlds${IGN_GAZEBO_RESOURCE_PATH:+:$IGN_GAZEBO_RESOURCE_PATH}"
export GZ_SIM_RESOURCE_PATH="$workspace/worlds${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
export ROS_LOG_DIR="$workspace/log"
mkdir -p "$ROS_LOG_DIR"

case "$mode" in
    # 安装项只安装 ROS 依赖，不启动任务。
    sim)
        # 仅启动基础 Gazebo 抓放场景，便于手动调试。
        cd "$workspace/worlds"
        exec flock -n -E 75 --close "$workspace/log/sim-session.lock" \
            ros2 launch "$workspace/pick_scene.launch.py" "setup_path:=$setup_path"
        ;;
    moveit)
        exec ros2 launch "$workspace/pick_moveit.launch.py"
        ;;
    rviz)
        exec ros2 launch clearpath_viz view_moveit.launch.py \
            namespace:=a200_0000 use_sim_time:=true
        ;;
    pick|sense_pick)
        exec flock -n -E 75 "$workspace/log/pick.lock" /usr/bin/python3 "$workspace/pick_carton.py" "$mode"
        ;;
    mapping|cloud)
        # mapping 连接 slam_toolbox；cloud 只看雷达和深度点云。
        mapping_enabled=false
        if [[ "$mode" == mapping ]]; then
            if ! ros2 pkg prefix slam_toolbox >/dev/null 2>&1; then
                printf '请先运行 VS Code 任务「安装 SLAM 建图依赖」。也可以先运行「查看深度点云」。\n' >&2
                exit 1
            fi
            mapping_enabled=true
        fi
        exec flock -n -E 75 "$workspace/log/mapping.lock" ros2 launch "$workspace/mapping.launch.py" "mapping:=$mapping_enabled"
        ;;
    navigate|map_pick|full|room_search)
        # navigate: 单独导航；map_pick: 在已运行场景抓放；
        # full/room_search: 由监督器为本轮分配独立 ROS 域并统一清理子进程。
        if ! ros2 pkg prefix nav2_bringup >/dev/null 2>&1 || ! ros2 pkg prefix nav2_amcl >/dev/null 2>&1; then
            printf '请先运行 VS Code 任务「安装 Nav2 导航依赖」。\n' >&2
            exit 1
        fi
        navigation_args=()
        if [[ "$mode" == room_search ]]; then
            cd "$workspace/worlds"
            navigation_args+=("search_room:=true" "full_sim:=true" "auto_localize:=true")
        elif [[ "$mode" == full ]]; then
            cd "$workspace/worlds"
            navigation_args+=("run_pick:=true" "full_sim:=true")
        else
            exec 8>"$workspace/log/mapping.lock"
            exec 9>"$workspace/log/pick.lock"
            if ! flock -n 8 || ! flock -n 9; then
                printf '请先结束建图、独立点云或自动抓放任务，再启动地图导航。\n' >&2
                exit 1
            fi
        fi
        if [[ "$mode" == map_pick ]]; then
            navigation_args+=("run_pick:=true")
        fi
        if [[ -n "${2:-}" ]]; then
            navigation_args+=("map:=$2")
        fi
        if [[ "$mode" == full || "$mode" == room_search ]]; then
            exec /usr/bin/python3 "$workspace/run_full_sim.py" \
                ros2 launch "$workspace/navigation.launch.py" "${navigation_args[@]}"
        fi
        exec ros2 launch "$workspace/navigation.launch.py" "${navigation_args[@]}"
        ;;
    save_map)
        # map_saver 会同时写 YAML 元数据和 PGM 占据图。
        if ! ros2 pkg prefix nav2_map_server >/dev/null 2>&1; then
            printf '请先运行 VS Code 任务「安装 SLAM 建图依赖」。\n' >&2
            exit 1
        fi
        map_name="${2:-husky_$(date +%Y%m%d_%H%M%S)}"
        if [[ ! "$map_name" =~ ^[[:alnum:]_-]+$ ]]; then
            printf '地图文件名可以使用字母、数字、下划线和连字符。\n' >&2
            exit 1
        fi
        mkdir -p "$workspace/maps"
        map_file="$workspace/maps/$map_name"
        if [[ -e "$map_file.yaml" || -e "$map_file.pgm" ]]; then
            printf '地图 %s 已存在，请使用新的文件名。\n' "$map_name" >&2
            exit 1
        fi
        exec ros2 run nav2_map_server map_saver_cli -t /map -f "$map_file" --fmt pgm --ros-args -p use_sim_time:=true
        ;;
    *)
        printf '用法：bash launch.sh {install|sim|moveit|rviz|pick|sense_pick|install_mapping|mapping|cloud|save_map|install_navigation|navigate|map_pick|full|room_search}\n' >&2
        exit 2
        ;;
esac
