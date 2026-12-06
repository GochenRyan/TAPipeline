# TAPipeline Maya 2026 角色工具菜单功能指南

本文档仅介绍 **Maya 2026 顶栏 `TAPipeline` 多级菜单** 下新增的 **Character** 角色资产检查、修复与导出功能。菜单回调与纯 Python Service 同源（无 UI 耦合），支持美术交互点击、离线 `mayapy` 批处理以及后续 Maya MCP 调用。

---

## 一、顶栏菜单总览

启动 Maya 2026（通过仓库根目录 [launch.bat](../launch.bat)）后，顶栏自动加载如下多级菜单（均支持 `tearOff` 独立撕下停靠）：

```text
TAPipeline
├── Geometry
│   └── Level LOD...
├── Character
│   ├── Check (Selected)                             # 只读体检：检查当前选中节点
│   │   ├── Inspect Selected Meshes                  # 拓扑 / UV / ColorSet / 75骨 / MaxInf<=4 / BS / Hash
│   │   ├── Check Seam & Normals (Select 2 Meshes)   # 选中2个网格的共享接缝缝隙与逐面法线夹角
│   │   ├── Check Triangle Intersections (Selected)  # 选中网格自交 + 两两精确三角面穿插
│   │   ├── Check UV2 & colorSet_npr (Selected)      # 3套UV + colorSet_npr + 跨网格UV2接缝连续性
│   │   └── Check Hierarchy Under Selected Root      # 选中根组下 rig_grp 骨骼规范与 S=(1,1,1)
│   ├── Fix / Setup (Selected)                       # 通用写操作：支持单步 Undo (Ctrl+Z)
│   │   ├── Lock Seam Verts & Normals (2 Selected)   # 第1选中网格接缝吸附锁定到第2选中(母版)
│   │   ├── Init 3 UV Sets & colorSet_npr            # 无损写入 map1/uvSet_line/uvSet_semantic + colorSet_npr
│   │   └── Prune Skin Weights (>=1e-3, Top-4)       # 两轮剪枝归一，消除 MA/FBX 权重漂移
│   └── Export
│       └── Export Clean USD & FBX (with Contracts)... # 无损剥离辅助组并导出 OpenUSD 0.32 + FBX
├── Project Settings...
└── Reload Bootstrap
```

---

## 二、Check (Selected) · 只读体检功能

所有 Check 菜单项均**不修改场景数据**。支持直接选中单个/多个网格，或直接选中父级组（如 `geo_grp`、`guide_grp`，自动递归展开其下所有非中间态网格）。

- **交互反馈**：执行后弹出 PASS/FAIL 摘要弹窗并在 Script Editor 输出完整明细；若检测到异常（非流形点/边、超 4 影响顶点、接缝超差顶点、穿插三角面、越界/非单位缩放骨骼），**自动在视口高亮选中问题组件**。

| 菜单项 | 选择要求 | 检查内容与红线标准 | 同源 Python API |
| :--- | :--- | :--- | :--- |
| **Inspect Selected Meshes** | 选中 1 个或多个网格/父级组 | 检查 N-gon=`0`、非流形点/边=`0`、退化三角面=`0`、UV 绝对值 `<=16.0`、单部件活跃蒙皮骨 `<=75`、单点影响骨 `<=4`（超限=`0`）、直接绑定 BlendShape 数与 `topo_edge_hash` | `tapipeline_char_check.inspect_selected_meshes()` |
| **Check Seam & Normals (Select 2 Meshes)** | 恰好选中 **2** 个网格（如 `geo_female_top` + `geo_female_bottom`，或服装 + 素体） | 仅对两网格 `1.0 mm` 内的共享接缝边界做评估（自动忽略其他不相邻开放边界），检查边端点缝隙 `<=0.001 mm` 与双侧逐面顶点法线最大夹角 `<=1.0°` | `tapipeline_char_check.check_selected_seam_pair()` |
| **Check Triangle Intersections (Selected)** | 选中 1 个或多个网格/父级组（如 `guide_grp` 或 服装 + 素体） | 使用空间网格 AABB + 向量化 Möller-Trumbore 精确边穿面检测，逐项检查每个网格**自身非共享顶点自交**以及所有**两两网格间穿插**，穿插面对数必须为 `0` | `tapipeline_char_check.check_mesh_intersections()` |
| **Check UV2 & colorSet_npr (Selected)** | 选中 1 个或多个网格/父级组 | 检查是否存在 `map1`、`uvSet_line`、`uvSet_semantic` 三套 UV 且范围 `<=16.0`、是否存在 `colorSet_npr`；选中多个相邻网格时自动校验跨接缝 `uvSet_semantic` 差值 `<=1e-4` | `tapipeline_char_check.check_uv2_and_colorset()` |
| **Check Hierarchy Under Selected Root** | 选中角色顶层根组（如 `\|female_base_m1`） | 检查全场景所有骨骼是否均位于 `\|<root>\|rig_grp\|<root_joint>` 之下（无游离 `\|Armature` / 外溢骨骼），并校验全骨缩放严格为 `S=(1,1,1)` | `tapipeline_char_check.check_hierarchy_for_root()` |

---

## 三、Fix / Setup (Selected) · 通用写操作功能

所有写操作均封装在独立 Maya Undo Chunk 中，执行后可通过 **`Ctrl+Z` 一键撤销**。

| 菜单项 | 选择要求 | 执行效果 | 同源 Python API |
| :--- | :--- | :--- | :--- |
| **Lock Seam Verts & Normals (2 Selected)** | 按顺序选 **2** 个网格：**第 1 个为待修复网格**，**第 2 个为参考母版网格** | 在 `0.5 mm` 容差内将第 1 个网格的边界顶点精确吸附到参考母版边界，并把双侧逐面顶点法线统一锁定（操作 `ShapeOrig`，不破坏变形栈） | `tapipeline_char_ops.lock_seam_verts_and_normals(src, ref)` |
| **Init 3 UV Sets & colorSet_npr** | 选中 1 个或多个网格/父级组 | 直接在 `ShapeOrig` 上无损执行：① 保留主 UV 为 `UV0 (map1)`；② 初始化 `UV1 (uvSet_line)`；③ 按冻结跨角色语义公式（`X_max=69.4477 cm, Y_max=158.3545 cm`）生成 `UV2 (uvSet_semantic)`；④ 创建并初始化 `colorSet_npr`（`R=0.5, G=0.0, B=0.5, A=0.0`，脸部自动按材质槽对口腔/眼/眉睫置 `B=0.0`） | `tapipeline_char_ops.init_three_uv_sets_and_colorset()` |
| **Prune Skin Weights (>=1e-3, Top-4)** | 选中 1 个或多个带蒙皮的网格/父级组 | 裁剪所有 `<1e-3` 的极小权重、限制每顶点最多 4 根影响骨并做两轮重归一，彻底消除 Maya `.ma` 与 `.fbx` 之间的蒙皮权重截断漂移（无 `skinCluster` 的网格自动跳过） | `tapipeline_char_ops.prune_skin_weights()` |

---

## 四、Export · 中立交换包无损导出

| 菜单项 | 交互流程 | 执行效果 | 同源 Python API |
| :--- | :--- | :--- | :--- |
| **Export Clean USD & FBX (with Contracts)...** | 可选先选中角色顶层根组（未选时默认自动识别场景根组）→ 弹窗选择输出目录 | **对当前打开的 Maya 场景完全无损**：导出期间临时移出 `proxy_normals_grp`（如蛋形法线代理）并临时解耦跨网格 BlendShape 驱动连线，分别输出保留自定义法线的 `.fbx` 与 OpenUSD 0.32 `.usd`（自动打标 `purpose="guide"`、`tapipeline:*` 契约与统一规范同名 `skel:blendShapes`），导出完成后自动将当前场景还原至导出前状态 | `tapipeline_char_ops.export_clean_usd_and_fbx(out_dir, basename)` |

---

## 五、命令行 / `mayapy` 无头调用与测试

所有菜单功能均可在 `mayapy` 无头环境直接导入调用（例如 CI 或批处理脚本）：

```python
from tapipeline_char_check import inspect_selected_meshes, check_mesh_intersections
from tapipeline_char_ops import init_three_uv_sets_and_colorset, prune_skin_weights, export_clean_usd_and_fbx
```

运行角色体检、公共写操作、菜单回调与模板全量回归测试：

```powershell
& "$env:MAYA_LOCATION\bin\mayapy.exe" -m unittest discover -s toolkit/Maya2026/tests -p "test_char_*.py" -v
```
