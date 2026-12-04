# Hướng dẫn chạy & đọc kết quả đánh giá MuJoCo (Stage 16 — Safe-GS)

Tài liệu tổng hợp lệnh chạy, ý nghĩa các file đầu ra, thông số đánh giá vật lý MuJoCo và kết quả thực đo cho **Stage 16 (`src/tools_physics/`)**.

---

## 1. Cấu trúc pipeline Stage 16

| Bước | Script | Nhiệm vụ chính |
|---|---|---|
| **16.1 (Prepare Assets + VLM)** | `src/tools_physics/prepare_assets.py` + `vlm_physics.py` | Chuẩn hóa hệ trục Z-up ($z=0$ tại mặt bàn), bake texture từ 3DGS, (tùy chọn `--vlm-physics`) ước lượng thuộc tính vật lý Bayesian đa góc nhìn từ VLM + thể tích lưới kín nước, tạo collider thích ứng (`articulated` 8 đốt khớp nối / `rigid` CoACD convex hulls / `flex`), đặt robot **AIRBOT Play** sát rìa bàn không vật cản và sinh MJCF (`scene_simulation.xml`). |
| **16.2 (MuJoCo Manipulation)** | `src/tools_physics/run_sim.py` | Giải động học ngược (DLS IK) và mô phỏng vật lý trong MuJoCo (`6.9 s`, `dt = 2 ms`, `208 frames @ 30 fps`) qua các pha *SETTLE → APPROACH → DESCEND → GRASP → LIFT → CARRY → HOLD*, xuất quỹ đạo và báo cáo vật lý. |
| **16.3 (Synced 3DGS Render)** | `src/tools_physics/render_3dgs.py` | Ánh xạ ngược quỹ đạo vật lý từ MuJoCo lên hạt 3DGS của vật thể, ghép lớp cánh tay robot theo chiều sâu (*depth compositing*) lên nền 3DGS đã inpaint, xuất video 3DGS chân thực đồng bộ. |
| **Xem & chuẩn hóa MP4** | `tools/view_mp4.py` | Tự động chuyển video `FMP4` (OpenCV) sang chuẩn **H.264 (`avc1`, `yuv420p`)** và tạo trang `mp4_viewer.html` xem được trên mọi trình duyệt/PowerPoint. |

---

## 2. Lệnh chạy nhanh (PowerShell)

### Cấu hình API key cho VLM (trong `D:\outputs\outputs\Safe-GS\.env`)
```env
# Dùng OpenRouter miễn phí (đã kiểm chứng chạy ổn định)
OPENROUTER_API_KEY=sk-or-v1-YOUR_KEY
VLM_MODEL=nvidia/nemotron-3.5-super-vl:free

# Hoặc Google AI Studio Free Tier (nhanh ~2s/góc)
# GEMINI_API_KEY=AIza...
# VLM_MODEL=gemini-2.5-flash
```

### Chạy riêng bước ước lượng vật lý VLM (Bayesian 3 góc nhìn)
```powershell
$py = "C:\Users\Admin\anaconda3\envs\gsurf\python.exe"

& $py D:\outputs\outputs\Safe-GS\src\tools_physics\vlm_physics.py --run D:\outputs\outputs\outputs\LERF\ours\teatime_cafe_box
& $py D:\outputs\outputs\Safe-GS\src\tools_physics\vlm_physics.py --run D:\outputs\outputs\outputs\LERF\ours\teatime_napkin
```

### Chạy trọn bộ Stage 16 có gắn VLM (`16.1 -> 16.2 -> 16.3` + H.264 Viewer)
```powershell
$py  = "C:\Users\Admin\anaconda3\envs\gsurf\python.exe"
$run = "D:\outputs\outputs\outputs\LERF\ours\teatime_cafe_box"   # hoặc teatime_napkin

& $py D:\outputs\outputs\Safe-GS\src\tools_physics\prepare_assets.py --run $run --vlm-physics --force
& $py D:\outputs\outputs\Safe-GS\src\tools_physics\run_sim.py        --run $run
& $py D:\outputs\outputs\Safe-GS\src\tools_physics\render_3dgs.py    --run $run
& $py D:\outputs\outputs\Safe-GS\tools\view_mp4.py "$run\step16_physics_engine\videos"
```

---

## 3. Các file đầu ra & ý nghĩa từng thông số

Toàn bộ kết quả của mỗi cảnh nằm trong `<run>\step16_physics_engine\`:

| File | Mục đích & thông số quan trọng cần đọc |
|---|---|
| **`vlm_physics.json`** | Kết quả ước lượng vật lý Bayesian đa góc nhìn: `object_name`, `material`, `mode` + xác suất `mode_probs`, mật độ `density_kg_m3 ± density_std`, `fill_ratio ± fill_std`, khối lượng `object_mass ± object_mass_std` (kg), ma sát `friction ± friction_std`, tách rõ `std_aleatoric` (bất định nội tại từng góc) và `std_epistemic` (bất đồng giữa các góc nhìn) cùng `per_view_predictions`. |
| **`final_physics_report.json`** | Báo cáo kiểm định mô phỏng MuJoCo:<br>- `stable_no_nan`: `true` nếu mô phỏng ổn định, không nổ vật lý (`0 NaN`).<br>- `grasp_success`: `true` nếu robot nhấc được vật lên khỏi bàn.<br>- `final_object_lift`: độ cao vật được nhấc lên (sim units / mét) so với `commanded_lift`.<br>- `max_table_penetration`: độ xuyên tối đa của vật xuống mặt bàn (càng gần `0` càng tốt).<br>- `settle_drift` / `settle_drop`: độ trượt ngang và độ lún trong pha ổn định tĩnh ban đầu (`SETTLE`).<br>- `max_fold_angle_deg`: góc gập tối đa của vật mềm (`articulated`, `null` với vật rắn `rigid`).<br>- `ik_errors_cm`: sai số vị trí đầu kẹp (cm) tại các mốc `HOME`, `HOVER`, `GRASP`, `LIFT`, `CARRY`.<br>- `grasp_mode` & `friction_trial_lift`: chế độ kẹp thực tế (`friction` hoặc fallback `weld`). |
| **`sim_transform.json`** | Hệ trục tọa độ mô phỏng Z-up (`R_sim_from_world`, `origin_world`, `sim_scale`), kích thước bounding box vật thể, và toàn bộ `config` thực tế đã dùng (gồm cả `vlm_prediction` nếu bật `--vlm-physics`). |
| **`robot.json`** | Tọa độ đặt đế robot `base`, các waypoint (`HOME → CARRY`), nghiệm góc khớp IK (`ik`) và tham số 4 camera (`cam_side`, `cam_robot`, `cam_top`, `cam_gs`). |
| **`mjcf/scene_simulation.xml`** | File cấu hình MuJoCo hoàn chỉnh (có thể mở kiểm tra trực tiếp thẻ `mass="..."`, `friction="..."`, collider `object_hull*.obj` hoặc `object_seg*.obj`). |
| **`trajectory.npz` / `trajectory.json`** | Quỹ đạo đầy đủ 208 frames (`qpos`, `t`, `phase`, pose của vật thể) dùng cho bước 16.3. |
| **`videos/`** | Video và ảnh trực quan:<br>- `pick_place_mujoco.mp4`: góc nhìn chính `cam_side` trong MuJoCo.<br>- `pick_place_dualview.mp4`: 2 góc nhìn song song (`cam_side` + `cam_robot`).<br>- `render_3dgs_synced.mp4`: video 3DGS đồng bộ + ghép chiều sâu tay robot.<br>- `comparison_mujoco_vs_3dgs.mp4`: so sánh trực tiếp MuJoCo vs 3DGS cùng 1 camera `cam_gs`.<br>- `keyframe_1_settle.png` .. `keyframe_7_hold.png`, `frame_3dgs_first.png`, `frame_3dgs_lift.png` (và thư mục `clean_for_slide/` đã xóa HUD để chèn báo cáo/slide). |

---

## 4. Kết quả thực đo hiện tại trên `LERF / teatime`

### 4.1. Kết quả mô phỏng MuJoCo (`final_physics_report.json`)

| Cảnh (`LERF`) | `mode` | `stable_no_nan` | `grasp_success` | `final_object_lift` | `max_table_penetration` | `max_fold_angle_deg` |
|---|---|---|---|---|---|---|
| **`teatime_napkin`** | `articulated` (8 đốt) | `true` | `true` | `+0.2585` | `0.001036` | `54.87°` |
| **`teatime_cafe_box`** | `rigid` (CoACD 10 hulls) | `true` | `true` | `+0.3155` | `0.000254` | `null` |

### 4.2. Kết quả ước lượng vật lý Bayesian VLM (`vlm_physics.json`, model `nvidia/nemotron-3.5-super-vl:free`, 3 góc nhìn)

| Cảnh (`LERF`) | VLM nhận diện | `mode` tự chọn (`p`) | Thể tích lưới $V$ | Khối lượng ($m \pm \sigma_m$) | Ma sát ($\mu \pm \sigma_\mu$) |
|---|---|---|---|---|---|
| **`teatime_napkin`** | *crumpled / folded paper napkin* | `articulated` (`1.00`) | `1,513.84 cm³` | `0.079 ± 0.038 kg` | `0.43 ± 0.09` |
| **`teatime_cafe_box`** | *kraft cookie / coffee bag* | `rigid` (`1.00`) | `5,041.42 cm³` | `0.547 ± 0.468 kg` | `0.50 ± 0.11` |

---

## 5. Tóm tắt cơ sở khoa học (dùng khi trả lời hội đồng)

- **Sự khác biệt giữa Step 16.2 và Step 16.3:**
  - **Step 16.2 (MuJoCo):** chạy trên **3D Mesh** để tính toán vật lý (trọng lực, va chạm, ma sát, độ gập) vì MuJoCo không tính va chạm trực tiếp trên hạt 3DGS.
  - **Step 16.3 (Synced 3DGS):** không tính lại vật lý mà áp đúng quỹ đạo từ 16.2 lên **3DGS** và ghép chiều sâu (*depth compositing*) lớp tay robot để tạo luồng ảnh RGB chân thực, thu hẹp *Visual Sim-to-Real Gap* cho Digital Twin và huấn luyện robot (RL / VLA).
- **Cơ sở tham khảo của module VLM Bayesian (`vlm_physics.py`):**
  - **NeRF2Physics** (CVPR 2024, [arXiv:2404.04330](https://arxiv.org/abs/2404.04330)): tính khối lượng từ tích phân mật độ VLM theo thể tích 3D.
  - **GaussianProperty** ([arXiv:2412.11258](https://arxiv.org/abs/2412.11258)): suy luận vật liệu đa góc nhìn bằng LMM (training-free) cho 3DGS và robot grasping.
  - **PhysGS** (CVPR 2026, [arXiv:2511.18570](https://arxiv.org/abs/2511.18570)): tổng hợp prior VLM đa góc nhìn bằng suy luận Bayes kèm ước lượng độ bất định (*aleatoric & epistemic uncertainty*).

---

## 6. Cách xem chi tiết từng thông số vật lý (khối lượng, ma sát, vị trí, vận tốc, năng lượng)

| Thông số cần xem | Xem ở file nào? | Trường dữ liệu cụ thể |
|---|---|---|
| **Khối lượng $m$ (kg)** | `sim_transform.json`, `mjcf/scene_simulation.xml`, `vlm_physics.json` | `config.object_mass`, thẻ `mass="..."`, `object_mass ± object_mass_std` |
| **Mật độ $\rho$, `fill_ratio`, vật liệu** | `vlm_physics.json` | `material`, `density_kg_m3`, `fill_ratio`, `volume_cm3` |
| **Hệ số ma sát $\mu$ & Trọng lực $g$** | `mjcf/scene_simulation.xml`, `vlm_physics.json` | `gravity="0 0 -9.81"`, `friction="μ 0.02 0.005"` |
| **Vị trí tâm khối (CoM), độ nâng, số tiếp xúc theo từng frame** | `trajectory.json` (208 frames @ 30 FPS) | `frames[i]`: `t`, `phase`, `object_com` (`[x,y,z]`), `grip_pos`, `lift`, `contacts` |
| **Góc khớp robot (`qpos`), hướng xoay vật (`body_quat`)** | `trajectory.npz` | `t (208,)`, `qpos (208, N)`, `body_pos (208, B, 3)`, `body_quat (208, B, 4)` |
| **Vận tốc $v$ (m/s), gia tốc $a$ (m/s²), động năng $E_k$, thế năng $E_p$** | Tính trực tiếp từ `trajectory.npz` (`body_pos`, `t`) + `object_mass` | Dùng lệnh PowerShell bên dưới (chạy 1 giây) |

### Lệnh PowerShell xem nhanh khối lượng, vận tốc, gia tốc & năng lượng của một lần chạy
```powershell
$py = "C:\Users\Admin\anaconda3\envs\gsurf\python.exe"
$run = "D:\outputs\outputs\outputs\LERF\ours\teatime_cafe_box\step16_physics_engine"
& $py -c "import json, numpy as np; from pathlib import Path
out = Path(r'$run')
st = json.loads((out / 'sim_transform.json').read_text(encoding='utf-8'))
tz = np.load(out / 'trajectory.npz', allow_pickle=False)
m = float(st['object']['mass']); t = tz['t']; pos = tz['body_pos'].mean(axis=1)
v = np.gradient(pos, t, axis=0); speed = np.linalg.norm(v, axis=1)
a = np.gradient(v, t, axis=0); acc = np.linalg.norm(a, axis=1)
h = np.maximum(pos[:, 2] - pos[0, 2], 0.0)
print(f'Run: {out.parent.name} | mode={st[\"object\"][\"mode\"]} | mass={m:.4f} kg')
print(f'Speed (m/s): max={speed.max():.3f}, mean={speed.mean():.3f}')
print(f'Accel (m/s^2): max={acc.max():.3f}')
print(f'Max lift: {h.max():.4f} m | Max Ep={m*9.81*h.max():.4f} J | Max Ek={0.5*m*(speed.max()**2):.5f} J')
"
```

---

## 7. Link mở nhanh toàn bộ file kết quả *(Click trực tiếp trong Markdown Preview hoặc `Ctrl + Click` trong editor VS Code)*

### Cảnh `teatime_cafe_box` (Rigid / CoACD)
- [vlm_physics.json](../../../outputs/LERF/ours/teatime_cafe_box/step16_physics_engine/vlm_physics.json) — thông số vật lý VLM (khối lượng, mật độ, ma sát, độ bất định)
- [final_physics_report.json](../../../outputs/LERF/ours/teatime_cafe_box/step16_physics_engine/final_physics_report.json) — báo cáo đánh giá MuJoCo
- [trajectory.json](../../../outputs/LERF/ours/teatime_cafe_box/step16_physics_engine/trajectory.json) — tọa độ tâm khối, đầu kẹp, độ nâng & tiếp xúc 208 frames
- [sim_transform.json](../../../outputs/LERF/ours/teatime_cafe_box/step16_physics_engine/sim_transform.json) — cấu hình vật lý & hệ trục đã nạp
- [robot.json](../../../outputs/LERF/ours/teatime_cafe_box/step16_physics_engine/robot.json) — tọa độ robot, waypoints, nghiệm IK & 4 camera
- [scene_simulation.xml](../../../outputs/LERF/ours/teatime_cafe_box/step16_physics_engine/mjcf/scene_simulation.xml) — file MuJoCo XML (`mass`, `friction`, `gravity`)
- [keyframe_6_carry_clean.png](../../../outputs/LERF/ours/teatime_cafe_box/step16_physics_engine/videos/clean_for_slide/keyframe_6_carry_clean.png) | [frame_3dgs_lift_clean.png](../../../outputs/LERF/ours/teatime_cafe_box/step16_physics_engine/videos/clean_for_slide/frame_3dgs_lift_clean.png)

### Cảnh `teatime_napkin` (Articulated / 8 đốt khăn mềm)
- [vlm_physics.json](../../../outputs/LERF/ours/teatime_napkin/step16_physics_engine/vlm_physics.json) — thông số vật lý VLM
- [final_physics_report.json](../../../outputs/LERF/ours/teatime_napkin/step16_physics_engine/final_physics_report.json) — báo cáo đánh giá MuJoCo
- [trajectory.json](../../../outputs/LERF/ours/teatime_napkin/step16_physics_engine/trajectory.json) — tọa độ tâm khối, đầu kẹp, độ nâng & tiếp xúc 208 frames
- [sim_transform.json](../../../outputs/LERF/ours/teatime_napkin/step16_physics_engine/sim_transform.json) — cấu hình vật lý & hệ trục đã nạp
- [robot.json](../../../outputs/LERF/ours/teatime_napkin/step16_physics_engine/robot.json) — tọa độ robot, waypoints, nghiệm IK & 4 camera
- [scene_simulation.xml](../../../outputs/LERF/ours/teatime_napkin/step16_physics_engine/mjcf/scene_simulation.xml) — file MuJoCo XML
- [keyframe_6_carry_clean.png](../../../outputs/LERF/ours/teatime_napkin/step16_physics_engine/videos/clean_for_slide/keyframe_6_carry_clean.png) | [frame_3dgs_lift_clean.png](../../../outputs/LERF/ours/teatime_napkin/step16_physics_engine/videos/clean_for_slide/frame_3dgs_lift_clean.png)

### Trình xem Video H.264 tổng hợp & Code chính
- [mp4_viewer.html](../../../outputs/mp4_viewer.html) — xem tất cả video MP4 (H.264) trong trình duyệt
- [vlm_physics.py](./vlm_physics.py) | [prepare_assets.py](./prepare_assets.py) | [run_sim.py](./run_sim.py) | [render_3dgs.py](./render_3dgs.py) | [physics_io.py](./physics_io.py) | [robot_airbot.py](./robot_airbot.py)

---

## 8. Giải thích chi tiết từng thông số thực đo của `teatime_napkin`

### 8.1. Mô phỏng & ổn định vật lý ([final_physics_report.json](../../../outputs/LERF/ours/teatime_napkin/step16_physics_engine/final_physics_report.json))

| Thông số | Giá trị thực đo | Ý nghĩa & đánh giá |
|---|---|---|
| `mode` | `"articulated"` | Khăn giấy là vật mềm gập được → chia thành **8 đốt nối khớp bản lề** + lớp da `<skin>` liên tục. |
| `sim_scale` | `0.385` | Hệ số đổi đơn vị tọa độ COLMAP sang mét thật (`1 đơn vị cảnh = 0.385 m`, bàn cao ~0.75 m). |
| `duration_s` / `timestep` / `frames` | `6.9 s` / `0.002 s` / `208` | Thời lượng mô phỏng 6.9 giây, bước tính vật lý **2 ms** (`500 Hz`), xuất video `30 FPS` (`208` frames). |
| `wall_time_s` / `realtime_factor` | `15.42 s` / `0.448` | Thời gian chạy thực tế trên CPU là 15.42 giây (~45% tốc độ thời gian thực). |
| `stable_no_nan` | `true` | Mô phỏng ổn định hoàn toàn, không nổ vật lý (`0 NaN`). |
| `settle_drift` | `0.00081` *(~0.81 mm)* | Độ trượt ngang trong pha ổn định tĩnh (`SETTLE`) chỉ **0.81 mm** → vật nằm yên chắc trên mặt bàn. |
| `settle_drop` | `0.00669` *(~6.69 mm)* | Khăn hạ nhẹ 6.69 mm để áp sát mặt bàn dưới trọng lực. |
| `max_table_penetration` | `0.001036` *(~1.04 mm)* | Độ xuyên mặt bàn tối đa chỉ **1.04 mm** (bằng `0.288%` chiều rộng khăn — `max_table_penetration_rel_object_width = 0.002881`), không bị lún xuyên bàn. |

### 8.2. Gắp & điều khiển cánh tay robot AIRBOT Play

| Thông số | Giá trị thực đo | Ý nghĩa & đánh giá |
|---|---|---|
| `grasp_success` | `true` | Robot gắp, giữ và nhấc được khăn giấy lên khỏi bàn thành công. |
| `commanded_lift` → `final_object_lift` | `0.3648 m` → `0.2585 m` | Lệnh nâng đầu kẹp `36.5 cm`; tâm khối cả chiếc khăn nâng lên `25.85 cm` (thấp hơn đầu kẹp ~10 cm do khăn mềm **rủ thõng xuống** theo trọng lực). |
| `max_fold_angle_deg` | `54.87°` | Góc gập tối đa giữa các đốt khăn khi nhấc lên đạt **54.87°** → chứng minh biến dạng gập mềm tự nhiên. |
| `pinch_widths` vs `gripper_max_pinch` | `x = 4.37 cm`, `y = 2.31 cm` vs `7.0 cm` | Mép khăn dày `2.31 cm < 7.0 cm` (độ mở kẹp tối đa), độ dốc thành `wall_angle_deg = 10.4°` → kẹp vừa khít. |
| `grasp_mode` & `friction_trial_lift` | `"weld"` (`0.00329 m`) | Đã thử gắp ma sát thuần trước nhưng collider đốt cứng trơn (chỉ nâng `3.3 mm < 10.9 cm`) → tự kích hoạt khóa giữ `weld` ở 70% pha `GRASP`. |
| `robot_reachable` & `ik_errors_cm` | `true` (`HOVER = 0.0`, `GRASP = 0.0`, `LIFT = 2.49`, `CARRY = 1.63`, `HOME = 5.43` cm) | Tay robot với tới hoàn toàn; tại 2 điểm quan trọng nhất (`HOVER`, `GRASP`) sai số IK bằng **`0.0 cm` tuyệt đối**. |

### 8.3. Ước lượng vật lý Bayesian VLM ([vlm_physics.json](../../../outputs/LERF/ours/teatime_napkin/step16_physics_engine/vlm_physics.json))

| Thông số | Giá trị thực đo | Ý nghĩa & đánh giá |
|---|---|---|
| `volume_cm3` & `bbox_cm` | `1,513.84 cm³` (`30.3 × 18.5 × 32.0 cm`) | Thể tích thực đo từ lưới 3D kín nước của khăn giấy (theo `sim_scale = 0.385`). |
| `object_name` / `material` | `"crumpled paper napkin"` / `"folded paper napkin"` | 3/3 góc nhìn VLM nhận diện đúng khăn giấy gấp/nhăn. |
| `mode` & `mode_probs` | `"articulated"` (`1.00`) | 100% đồng thuận chọn chế độ vật mềm khớp nối (`rigid = 0.0`, `flex = 0.0`). |
| `density_kg_m3` | `807.2 ± 188.3 kg/m³` | Khối lượng riêng của giấy (thực tế ~700–900 kg/m³). |
| `fill_ratio` | `0.065 ± 0.027` *(6.5%)* | VLM nhận biết khăn giấy gấp chứa chủ yếu không khí (~93.5% rỗng, ~6.5% giấy đặc). |
| `object_mass ± object_mass_std` | **`0.0793 ± 0.0381 kg`** *(~79 g)* | Tự tính $m = \rho \times \text{fill\_ratio} \times V \approx 79.3\text{ g}$ (sát với `65 g` cấu hình thủ công). |
| `friction ± friction_std` | `0.435 ± 0.090` | Hệ số ma sát trượt giữa giấy và mặt bàn gỗ. |
| `std_aleatoric` vs `std_epistemic` | `density`: `136.2` vs `130.0`; `fill_ratio`: `0.0267` vs `0.0051` | Tách độ bất định nội tại từng ảnh (`aleatoric`) và mức bất đồng giữa 3 góc nhìn (`epistemic`) theo hướng **PhysGS**. |



