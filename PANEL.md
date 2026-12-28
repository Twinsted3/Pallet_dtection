# 栈板检测实时调参

独立版可配合正在运行的 pallet_detection 使用，不需要关闭相机或重新编译。请保持检测器与面板使用同一个 ROS_DOMAIN_ID 和相同的 ROS 环境。请在静止、无自动动作的条件下调整并验证参数。

## 独立版

在 Ubuntu 服务器另开终端，在压缩包所在目录执行以下命令。

```bash
tar -xzf pallet_panel.tar.gz
source /opt/ros/jazzy/setup.bash
source /home/amr/Detection/install/setup.bash
python3 pallet_panel/pallet_panel.py
```

脚本依赖 ROS 2 的 rclpy、rcl_interfaces 和 python3-yaml。若缺少 yaml，可执行 sudo apt install python3-yaml。不要单独打开 HTML 文件。

## 完整工程版

按现场指令重新编译并加载环境后，可以用以下命令替代上述 Python 命令。面板与检测器分别启动。

```bash
ros2 run multi_pallet_detection pallet_panel.py
```

默认节点 /pallet_detection，端口 8765。可在命令后追加 --target /pallet_detection --port 8765。Ctrl+C 仅结束面板，已经生效的参数保留至检测器关闭。

## 连接

面板只监听服务器回环地址。服务器桌面可直接打开 http://127.0.0.1:8765 。如果使用远程电脑，在电脑上执行以下命令并保持连接，将 HOST 替换为服务器地址，用户名按实际修改。

```bash
ssh -N -L 8765:127.0.0.1:8765 amr@HOST
```

在电脑浏览器打开 http://127.0.0.1:8765 。若连接不上，请检查检测器是否运行，并在启动面板的终端环境用 ros2 param list /pallet_detection 检查参数服务。

## 操作

- 默认实时应用。停止拖动约 0.26 秒后提交，输入数值后回车或移开焦点。滑条只覆盖常用范围，数值框可以精确输入。三个模板尺度限定为大于 0 且不超过 100。
- 修改关联上下限时先关闭实时应用，改完再点应用修改。节点会整批接受或拒绝。拒绝后保留草稿，可改正或撤销。断线重连后先核对草稿，避免提交旧值。
- 恢复初始值会把全部参数写回本页面首次成功读取时的值。刷新页面会重新建立快照。导出 YAML 仅保存节点已生效值。下载后复制到检测机，下次启动可指定 params_file:=/home/amr/Detection/pallet_site.yaml。实时启动默认 opencv_show:=false 会覆盖 YAML 的同名项。
- 预留法线页的六项仅保存，不影响当前算法。地面、分割、手动尺度等子参数需要对应开关启用。OpenCV 窗口在检测机显示，需桌面环境及匹配成功。参考位姿不会修改检测结果。
- 旧版检测器自动尺度搜索会覆盖内部手动尺度，切换到手动后请再设置一次 scale_par，可能受平滑限制。完整工程版已修正这一问题。
