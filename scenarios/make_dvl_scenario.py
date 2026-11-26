"""从 girona500auv_ros.scn 生成带 DVL 和海底的场景。

改动只有三处，方便和原场景 diff：
  1. 在 <looks> 之后加一块海底（z=+30 m（Stonefish 世界系 z 向下为正）），DVL 需要底跟踪回波，否则 altitude 无效；
  2. 在 pressure 传感器之后加一个 DVL（Stonefish 1.6 的 <water_layer minimum_layer_thickness=...>）；
  3. 把初始深度挪到 z=+10 m，离海底 20 m（DVL 的 altitude_max 之内）。

用法：
    python3 scenarios/make_dvl_scenario.py
"""
from pathlib import Path

SRC = Path.home() / "ros2_sf/scenarios/girona500auv_ros.scn"
DST = Path(__file__).with_name("girona500auv_dvl.scn")

src = SRC.read_text(encoding="utf-8")

SEABED = """
	<static name="seabed" type="box">
		<dimensions xyz="400.0 400.0 1.0"/>
		<material name="Fiberglass"/>
		<look name="gray"/>
		<world_transform xyz="0.0 0.0 30.0" rpy="0.0 0.0 0.0"/>
	</static>
"""

DVL = """
		<sensor name="dvl" type="dvl" rate="8.0">
			<history samples="1000"/>
			<link name="Vehicle"/>
			<origin rpy="0.0 0.0 0.0" xyz="-0.70 0.0 0.15"/>
			<specs beam_angle="30.0" beam_positive_z="true"/>
			<range velocity="9.0 9.0 9.0" altitude_min="0.5" altitude_max="80.0"/>
			<water_layer minimum_layer_thickness="5.0" boundary_near="10.0" boundary_far="30.0"/>
			<noise velocity="0.002" velocity_percent="0.005" altitude="0.01"/>
			<ros_publisher topic="/girona500/dvl"/>
		</sensor>
"""

PRESSURE_END = '<ros_publisher topic="/girona500/pressure"/>\n\t\t</sensor>'

assert "</looks>" in src and PRESSURE_END in src, "原场景格式变了，请检查"

src = src.replace("</looks>", "</looks>\n" + SEABED, 1)
src = src.replace(PRESSURE_END, PRESSURE_END + DVL, 1)
src = src.replace('<world_transform rpy="0.0 0.0 0.0" xyz="0.0 0.0 -5.0"/>',
                  '<world_transform rpy="0.0 0.0 0.0" xyz="0.0 0.0 10.0"/>')

DST.write_text(src, encoding="utf-8")
print(f"wrote {DST}")
