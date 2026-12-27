"""Unit tests for isolated EV9 M-CAN Read-Only bridge and CarrotServ ATC TBT merge."""
from __future__ import annotations

import ast
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from openpilot.selfdrive.carrot import ev9_mcan_bridge as bridge

ROOT = Path(__file__).resolve().parents[4]


def _load_carrot_serv_tbt_methods():
  """Load CarrotServ._merge_ev9_mcan_tbt and _apply_vehicle_navi_tbt without cereal/numpy deps."""
  path = ROOT / "openpilot/selfdrive/carrot/carrot_serv.py"
  tree = ast.parse(path.read_text(encoding="utf-8"))
  cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CarrotServ")
  selected_names = {"_merge_ev9_mcan_tbt", "_apply_vehicle_navi_tbt", "_vehicle_navi_tbt_label"}
  methods = [
    n for n in cls_node.body
    if isinstance(n, ast.FunctionDef) and n.name in selected_names
  ]
  const_assign = next(
    n for n in cls_node.body
    if isinstance(n, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "EV9_MCAN_IPC_PATH" for t in n.targets)
  )
  stub_cls = ast.ClassDef(
    name="StubCarrotServ",
    bases=[],
    keywords=[],
    body=[const_assign, *methods],
    decorator_list=[],
  )
  ns = {
    "json": json,
    "time": time,
    "STOCK_ROUNDABOUT_GUIDANCE": (),
    "ROUNDABOUT_GUIDANCE": {},
  }
  mod = ast.fix_missing_locations(ast.Module(body=[stub_cls], type_ignores=[]))
  exec(compile(mod, str(path), "exec"), ns)
  return ns["StubCarrotServ"]


def _make_serv(ipc_path: Path):
  cls = _load_carrot_serv_tbt_methods()
  serv = cls()
  serv.EV9_MCAN_IPC_PATH = str(ipc_path)
  serv.vehicleNaviRouteDrive = True
  serv.external_navigation_active = False
  serv.mapbox_nav_active = False
  serv.xTurnInfo = -1
  serv.xDistToTurn = 0.0
  serv.xTurnInfoNext = -1
  serv.xDistToTurnNext = 0.0
  serv.nGoPosDist = 0
  serv.szTBTMainText = ""
  serv.vehicle_navi_tbt_active = False
  serv.vehicle_navi_tbt_display_type = 0
  serv.vehicle_navi_tbt_hold = None
  serv.vehicle_navi_guidance = None
  serv.lang = "ko"
  return serv


def _make_cs(turn_info=-1, turn_dist=0.0, display_type=0, turn_source=0):
  return SimpleNamespace(
    vehicleNaviTurnInfo=turn_info,
    vehicleNaviTurnDistance=turn_dist,
    vehicleNaviTurnDisplayType=display_type,
    vehicleNaviTurnSource=turn_source,
  )


def _write_ipc(path: Path, **overrides):
  payload = {
    "alive": True,
    "ql_verified": True,
    "gate_active": True,
    "tbt_ready": True,
    "sync_ok": True,
    "ts_mono": time.monotonic(),
    "turn_info": 4,
    "turn_dist_m": 280.0,
    "display_type": 0x42,
    "next_turn_info": 2,
    "next_turn_dist_m": 150.0,
  }
  payload.update(overrides)
  path.write_text(json.dumps(payload), encoding="utf-8")


def test_bridge_icon_and_distance_mapping():
  assert bridge.map_icon_to_turn_info(0x46) == 1
  assert bridge.map_icon_to_turn_info(0x43) == 2
  assert bridge.map_icon_to_turn_info(0x42) == 4
  assert bridge.map_icon_to_turn_info(0x48) == 7
  assert bridge.map_icon_to_turn_info(0x70) == 8
  assert bridge.map_icon_to_turn_info(0x41) == 9
  assert bridge.map_icon_to_turn_info(0x02) == -1
  assert bridge.map_icon_to_turn_info(0x2E) == -1
  assert bridge.dist_to_meters(320, 0, 0) == 320.0
  assert bridge.dist_to_meters(2, 1, 5) == 2500.0
  assert bridge.dist_to_meters(0xFFFF, 0, 0) is None
  assert bridge.parse_slcan_std_frame(b"t4CC84600001020010000") == (
    0x4CC,
    bytes.fromhex("4600001020010000"),
  )
  assert bridge.parse_slcan_std_frame(b"T1234567880011223344556677") is None


def test_bridge_decoder_recovery_guard_and_continuous_transition():
  dec = bridge.MCanDecoder()
  gate_on = bytes.fromhex("0000ffffffff0000")
  frame_4cc_right_300m = bytes([0x43, 0x00, 0x00, 0x00, 0x2C, 0x01, 0x00, 0x00])
  frame_63e_300m_next_150m = bytes([0x00, 0x00, 0x2C, 0x01, 0x96, 0x00, 0x00, 0x00])

  dec.feed(0x642, gate_on, now=10.0)
  dec.feed(0x4CC, frame_4cc_right_300m, now=10.05)
  # Before 0x63E arrives after OFF->ON rising edge, recovery_pending holds turn_info at -1.
  snap_before_sync = dec.snapshot(now=10.08, ql_verified=True)
  assert snap_before_sync["tbt_ready"] is False
  assert snap_before_sync["turn_info"] == -1

  dec.feed(0x63E, frame_63e_300m_next_150m, now=10.18)
  snap_synced = dec.snapshot(now=10.20, ql_verified=True)
  assert snap_synced["tbt_ready"] is True
  assert snap_synced["sync_ok"] is True
  assert snap_synced["turn_info"] == 2
  assert snap_synced["turn_dist_m"] == 300.0

  # Continuous ON maneuver switch: 0x4CC updates before 0x63E -> keep 1st turn active (no -1 drop).
  frame_4cc_uturn_120m = bytes([0x48, 0x00, 0x00, 0x00, 0x78, 0x00, 0x00, 0x00])
  dec.feed(0x4CC, frame_4cc_uturn_120m, now=10.40)
  snap_transition = dec.snapshot(now=10.45, ql_verified=True)
  assert snap_transition["tbt_ready"] is True
  assert snap_transition["sync_ok"] is False
  assert snap_transition["turn_info"] == 7
  assert snap_transition["turn_dist_m"] == 120.0


def test_carrot_serv_mcan_fallback_and_next_turn(tmp_path):
  ipc = tmp_path / "ev9_mcan_tbt.json"
  _write_ipc(ipc, turn_info=4, turn_dist_m=280.0, display_type=0x42, next_turn_info=2, next_turn_dist_m=150.0)
  serv = _make_serv(ipc)
  serv._apply_vehicle_navi_tbt(_make_cs(turn_info=-1, turn_dist=0.0))

  assert serv.vehicle_navi_tbt_active is True
  assert serv.xTurnInfo == 4
  assert serv.xDistToTurn == pytest.approx(280.0)
  assert serv.xTurnInfoNext == 2
  assert serv.xDistToTurnNext == pytest.approx(430.0)


def test_carrot_serv_near_mcan_preempts_far_ccan_only(tmp_path):
  ipc = tmp_path / "ev9_mcan_tbt.json"
  _write_ipc(ipc, turn_info=7, turn_dist_m=300.0, display_type=0x48, next_turn_info=-1, next_turn_dist_m=0.0)

  # Far C-CAN (1900 m > 300 + 200 m) -> near M-CAN U-turn wins.
  serv_far = _make_serv(ipc)
  serv_far._apply_vehicle_navi_tbt(_make_cs(turn_info=2, turn_dist=1900.0, display_type=0x43))
  assert serv_far.xTurnInfo == 7
  assert serv_far.xDistToTurn == pytest.approx(300.0)

  # Near C-CAN (450 m <= 300 + 200 m) -> C-CAN stays in charge.
  serv_near = _make_serv(ipc)
  serv_near._apply_vehicle_navi_tbt(_make_cs(turn_info=2, turn_dist=450.0, display_type=0x43))
  assert serv_near.xTurnInfo == 2
  assert serv_near.xDistToTurn == pytest.approx(450.0)


@pytest.mark.parametrize("bad_override", [
  {"alive": False},
  {"ql_verified": False},
  {"gate_active": False},
  {"tbt_ready": False},
  {"ts_mono": -999.0},
])
def test_carrot_serv_rejects_unverified_or_stale_mcan(tmp_path, bad_override):
  ipc = tmp_path / "ev9_mcan_tbt.json"
  _write_ipc(ipc, **bad_override)
  serv = _make_serv(ipc)
  serv._apply_vehicle_navi_tbt(_make_cs(turn_info=-1, turn_dist=0.0))

  assert serv.vehicle_navi_tbt_active is False
  assert serv.xTurnInfo == -1


def test_carrot_serv_external_nav_or_disabled_route_drive_blocks_mcan(tmp_path):
  ipc = tmp_path / "ev9_mcan_tbt.json"
  _write_ipc(ipc)

  for attr, val in (("external_navigation_active", True), ("mapbox_nav_active", True), ("vehicleNaviRouteDrive", False)):
    serv = _make_serv(ipc)
    setattr(serv, attr, val)
    serv._apply_vehicle_navi_tbt(_make_cs(turn_info=-1, turn_dist=0.0))
    assert serv.xTurnInfo == -1
    assert serv.vehicle_navi_tbt_active is False


def test_process_config_registers_ev9_mcan_bridge():
  path = ROOT / "openpilot/system/manager/process_config.py"
  tree = ast.parse(path.read_text(encoding="utf-8"))
  calls = [
    n for n in ast.walk(tree)
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "PythonProcess"
    and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == "ev9_mcan_bridge"
  ]
  assert len(calls) == 1
  call = calls[0]
  assert call.args[1].value == "openpilot.selfdrive.carrot.ev9_mcan_bridge"
  kw = {k.arg: ast.unparse(k.value) for k in call.keywords}
  assert kw["enabled"] == "TICI"
  assert kw["restart_if_crash"] == "True"
  assert kw["spawn"] == "True"
