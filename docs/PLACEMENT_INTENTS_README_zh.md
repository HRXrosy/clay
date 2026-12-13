# Clay 参数化模拟电路放置意图体系说明（`feat/placement-intent-refinement`）

本文档说明本分支在 Clay 模拟电路自动放置流程中新增与完善的参数化设计意图集（共 18 条已注册关系，定义于 `clay/learning/relations.py`）、确定性两阶段求解改进、跨工艺保护环与阱接触生成，以及本地验证边界。

---

## 1. 设计原则

1. **零硬编码坐标与零器件/网名写死**：所有意图仅操作相对几何关系、网表连通拓扑与端口方向，不依赖绝对 `(x, y)` 坐标、器件实例命名或固定电源/地网名（`VDD`/`VSS`/`avdd`/`agnd` 均由网表拓扑与体端自动推导）。
2. **全参数化、跨开放 PDK 可迁移**：接触孔填充比例、镜面对间距裕量、保护环边距/孔距、布线通道轨数、极性行间距等全部以目标 PDK 规则包（`sky130_1v8`、`gf180mcu_3v3` 等）中的设计规则为基准动态计算，并严格通过 `tests/test_no_hardcoded_pdk.py` 与 `tests/test_oss_nda_hygiene.py`。
3. **拓扑驱动自适应退化与冲突自动协调**：无哑元时 `edge_dummies` 自动无操作；平坦网表时 `isolate_subcircuits` 自动无操作；无外围大无源器件时 `passive_envelope` 自动无操作；单极性电路时 `cmos_row_stack` 自动无操作；当 `cmos_row_stack` 与水平外围电容包络同时启用时，核心同极性 MOS 镜像对自动转为同行左右配对（`row_aligned_pairs`）与左右镜像翻转，消除轴向冲突。
4. **严格无参考生成（Reference-Free）**：放置生成阶段绝不读取参考版图 GDS；所有测试与诊断均将生成阶段与参考对照严格隔离。

---

## 2. 完整意图集目录（18 条已注册关系）

全部关系注册于 `clay/learning/relations.py`（`RELATIONS`），通过 `relation_effects(library)` 统一校验并转换为不可变 `RelationEffects`。

### A. 器件与扩散链级意图（4 条）

| 意图键 | 可选 `decision` | 参数化旋钮 | 作用 |
| :--- | :--- | :--- | :--- |
| `contact_density` | `learned` \| `full_capacity`（默认 `learned`） | `fill_fraction`（`0 < f <= 1.0`，默认 `1.0`） | 按目标 PDK 的 `cut`/`cut_space`/`cut_to_active` 计算扩散段容量并按比例填充 S/D 接触孔 |
| `edge_dummies` | `enforce` \| `off`（默认 `enforce`） | — | 按电学拓扑（`cls == "mos" and S == D`）识别哑元管，按栅极亲和度对称挂在有效扩散链最外侧两端 |
| `diff_pair_pattern` | `grouped` \| `interdigitated` \| `common_centroid`（默认 `grouped`） | — | 控制自对称多指差分对在共享扩散链内的偶极子指序（`common_centroid` 实现精确 `0.0` 一阶质心偏移） |
| `isolate_subcircuits` | `enforce` \| `off`（默认 `off`） | — | 按 SPICE 层次前缀隔离不同子电路实例的扩散链与变容管 N-well 域 |

### B. 对称性、朝向与共单元意图（7 条）

| 意图键 | 可选 `decision` | 参数化旋钮 | 作用 |
| :--- | :--- | :--- | :--- |
| `mirror_pairs` | `enforce` \| `off` | — | 基于无名称 VF2 图同构（`netlist_symmetry`）构建镜像块并约束关于公共对称轴对称 |
| `mirror_axis` | `parallel` \| `perpendicular` \| `free` | — | 控制对称轴相对于栅极方向的候选集合 |
| `centre_fixed_devices` | `hard` \| `soft` \| `soft_all` \| `off`（默认 `soft`） | — | 控制自对称/非配对器件的对称轴居中策略（`soft_all` 允许 NMOS/PMOS 纵向分层） |
| `uniform_gate_orientation` | `enforce` \| `off`（默认 `off`） | — | 约束有源 MOS 栅极保持同一方向（0°/180° 及镜像） |
| `passive_orientation` | `locked_with_gates` \| `free`（默认 `locked_with_gates`） | — | 允许 `cap_var` 变容管脱离 MOS 栅极方向独立旋转 90° |
| `co_cell_stack` | `enforce` \| `off`（默认 `off`） | — | 同一子电路的多平面块（如 `device` 变容管与 `mim` 电容）自动对齐长轴方向与中心（`co_cell_aspect` + `co_cell_align`） |
| `mirror_pair_proximity` | `off` \| `soft` \| `tight`（默认 `off`） | `margin_active_spaces`（默认 `4.0`） | Stage-2 软拉近 MOS 镜像对；`tight` 额外施加按 PDK `active_space` 倍数计算的中心距上限 |

### C. 宏观楼层规划、体接触与布线预留意图（7 条）

| 意图键 | 可选 `decision` | 参数化旋钮 | 作用 |
| :--- | :--- | :--- | :--- |
| `net_proximity` | `off` \| `hpwl`（默认 `off`） | `max_net_fanout`（默认 `6`）、`weight`（默认 `1`）、`subcircuit_weight`（默认 `2`） | 按扇出自动区分局部信号网，纯线性最小化信号 HPWL 与同叶级子电路聚集跨度 |
| `passive_envelope` | `off` \| `sandwich`（默认 `off`） | `overhang_ratio`（默认 `0.15`） | 将有源 MOS 核心夹在大型外围无源镜像对之间，自动校验可行下界 |
| `aspect_ratio` | `off` \| `bounded`（默认 `off`） | `min_ratio`（默认 `0.5`）、`max_ratio`（默认 `2.0`） | 纯整数线性约束整体版图纵横比 `width / height` |
| `cmos_row_stack` | `off` \| `pmos_top` \| `nmos_top`（默认 `off`） | `row_gap_tracks`（默认 `0.0`） | 将 PMOS 与 NMOS 分为上下两带，并与水平外围电容轴向自动解耦协调 |
| `signal_flow` | `off` \| `left_to_right` \| `right_to_left` \| `bottom_to_top` \| `top_to_bottom`（默认 `off`） | `weight`（默认 `2`）、`hard_gap`（默认 `2`） | 从纯栅极输入端口做 SPICE 有向 BFS 推导拓扑级数，约束信号流单调推进 |
| `routing_channel` | `off` \| `reserve`（默认 `off`） | `tracks`（默认 `1.0`）、`passive_gap_tracks`（默认 `2.0`） | 按 PDK `metal_width + metal_space` 在块间与电容走廊预留无遮挡走线轨 |
| `guard_ring` | `off` \| `ptap_ring` \| `full`（默认 `off`） | `margin_factor`（默认 `1.0`）、`contact_pitch_factor`（默认 `2.0`） | 跨 PDK（SKY130 独立 `tap` 层 / GF180MCU `active` 共层）自动生成外圈 `ptap` 保护环与 PMOS 阱内 `ntap` 条，体网名直接读 SPICE `b` 端 |

---

## 3. 核心求解与物理后处理改进

- **纯线性约束与确定性 Stage-2 求解**（`clay/layout/synth/placement_constraints.py`、`clay/layout/synth/area_placement.py`）：
  - `co_cell_align`、`pair_proximity`、`net_hpwl`、`passive_sandwich`、`polarity_bands`、`row_aligned_pairs`、`signal_flow_order` 全部采用纯线性不等式（无冗余 `AddAbsEquality`/`AddMinEquality`/`AddMaxEquality` 辅助布尔变量）；
  - Stage-2 软目标改为词典序求解，补充紧 `width`/`height` 推导上界、与 Stage-1 线程数无关的确定性可行打包初始化，以及 Stage-1 单线程 `UNKNOWN` 时的确定性 `no-LP`（`linearization_level=0`）回退；支持 `soft_area_slack_pct` 参数化面积松弛换取更优连线。
- **闭运算 DRC 修复**（`clay/learning/contact_primitives.py`）：
  - 修复 `materialize(..., merge='close')` 中对角注入间距违例（`nplus_space`/`pplus_space`）与 `npc_width` 细颈问题，全部保持网格对齐且避开反向有源区与反向注入层。
- **Tap 感知本地验证**（`clay/learning/circuit_verify.py`）：
  - 区分 MOSFET 有源区与 `ptap`/`ntap` 体接触（兼容 SKY130 与 GF180MCU），新增 `ptap_to_well`、`ptap_no_poly`、`ntap_in_well` 检查，并避免空心保护环外框干扰沟道 S/D 提取。

---

## 4. 使用示例

```python
from pathlib import Path
from clay.learning.netlist import parse_spice
from clay.learning.symmetry import netlist_symmetry
from clay.learning.circuit_generate import assemble
from clay.learning.circuit_construct import place_blocks
from clay.learning.action_space import chosen
from clay.learning.contact_primitives import materialize
from clay.learning.guard_ring import add_guard_ring
from clay.learning.circuit_verify import verify_circuit_layout
from clay.pdk import semantic

pack = semantic.get_pack("sky130_1v8")  # 或 "gf180mcu_3v3"
circuit = parse_spice(Path("path/to/circuit.sch.spice").read_text(), pack)
sym = netlist_symmetry(circuit)

library["relations"].update({
    "edge_dummies": {"decision": "enforce"},
    "contact_density": {"decision": "full_capacity", "fill_fraction": 1.0},
    "isolate_subcircuits": {"decision": "enforce"},
    "co_cell_stack": {"decision": "enforce"},
    "passive_orientation": {"decision": "free"},
    "mirror_pair_proximity": {"decision": "soft", "margin_active_spaces": 4.0},
    "diff_pair_pattern": {"decision": "grouped"},
    "net_proximity": {"decision": "hpwl", "max_net_fanout": 6, "weight": 2, "subcircuit_weight": 4},
    "passive_envelope": {"decision": "sandwich", "overhang_ratio": 0.25},
    "aspect_ratio": {"decision": "bounded", "min_ratio": 0.75, "max_ratio": 1.4},
    "routing_channel": {"decision": "reserve", "tracks": 1.0, "passive_gap_tracks": 2.0},
    "cmos_row_stack": {"decision": "pmos_top", "row_gap_tracks": 1.0},
    "signal_flow": {"decision": "left_to_right", "weight": 3, "hard_gap": 2},
    "guard_ring": {"decision": "full", "margin_factor": 1.5, "contact_pitch_factor": 3.0},
})

a = assemble(circuit, library, pack, fold_target=None, axis="horizontal", symmetry=sym, orient=False)
pl = place_blocks(a["spaces"], a["intents"], pack=pack, axis="horizontal",
                  seconds=30.0, canonical_seconds=30.0, workers=4, soft_area_slack_pct=10.0)
rows = {n: v.row for n, v in chosen(a["spaces"], pl.variant_index).items()}
layout = materialize(rows, pl.origins_nm, pack=pack, cell_name=circuit.name, merge="close")
add_guard_ring(layout, circuit, pack, mode="full", margin_factor=1.5,
               contact_pitch_factor=3.0, wells_nm=pl.wells_nm)
ver = verify_circuit_layout(layout, circuit, pack, wells_nm=pl.wells_nm)
assert ver["passed"], ver["failed"]
```

---

### 护环与面积判定

当 PMOS 分属多个体端网络时，生成器用 `pl.wells_nm` 确定每个 N 阱所属的网络，回读时通过接触孔检查金属标签。`ntap_nets` 与 `ntap_boxes_nm` 一一对应。缺少多体端阱归属信息、归属有歧义或单个衬底环对应多个 NMOS 体端网络时，生成器拒绝该候选。

护环可能扩展 N 阱并改变候选的面积排序。启用护环后，生成器逐个生成候选，比较通过验证的成品包围盒面积 `area_nm2`。求解器的 `OPTIMAL` 和 `solver.area_nm2` 仅针对护环插入前的核心区，最终面积的最优性标志保持为假。可运行 `pytest tests/test_guard_ring.py -q` 复测两个工艺的阱归属和面积选择。

## 5. 验证结果与明确边界

### 已实测通过
1. **自动化单元测试**（9 个聚焦测试套件）：
   ```bash
   pytest tests/test_placement_intents.py tests/test_circuit_construct.py \
          tests/test_circuit_primitives.py tests/test_pdk_semantic.py \
          tests/test_primitive_classification.py tests/test_coordinator.py \
          tests/test_determinism.py tests/test_oss_nda_hygiene.py \
          tests/test_no_hardcoded_pdk.py -q
   ```
   - 实测 **`96 passed, 7 skipped, 0 failed`**，覆盖全部新增意图、跨线程确定性、NDA/PDK 卫生、原语分类静态约束，以及 **GF180MCU 两级 CMOS 运放（Two-Stage OTA）** 与 **GF180MCU 层次差分电路** 跨工艺/跨电路端到端生成与验证。
2. **SKY130 JKU `adc_comp_latch`（59 叶器件，开发/诊断样本）**：
   - 原开发样本的核心区求解状态为 **`OPTIMAL`**，回读 GDS **53/53 项本地检查全通过**；
   - 有效尺寸 `21.76 × 24.82 µm`（`539.97 µm²`，纵横比 `0.877`）；
   - `20/20` 扩散岛分布与 `295/295` S/D 接触孔、`12/12` 外侧边缘哑元、`0 nm` MIM-Varactor 对齐；
   - PMOS 全带严格位于 NMOS 上方（净间距 `545 nm`）且顶边生成 `10.78 µm` 横向 `ntap` 条（16 孔）+ 外圈 `ptap` 保护环（132 孔）；
   - 按拓扑信号流级数平均 X 坐标严格单调递增（`rank 0: 4.96 µm → rank 1: 5.85 µm → rank 2: 11.83 µm → rank 4: 16.80 µm`），局部信号 HPWL 为 `182.73 µm`。

### 未运行范围与说明
- **范围限于放置阶段**：尚未运行跨器件金属布线、官方 Magic / KLayout 全量 foundry DRC、Netgen 完整 LVS、寄生提取（PEX）及后仿；
- **C++20 完整验证脚本**：本分支仅改动 Python 放置与验证模块，未修改 `cpp/` 目录；Windows MinGW 下原有 C++ 自测问题未在本分支处理，提交 PR 后将由 GitHub Actions `Clay OSS CI`（Linux/MSVC）完整执行 C++20 编译与全量检查；
- **样本定位**：JKU `adc_comp_latch` 在本分支迭代中用于诊断对照，已由 held-out 测试样本转为开发/诊断样本，后续如需宣称未见比较器泛化须引入新的独立比较器测试电路。
