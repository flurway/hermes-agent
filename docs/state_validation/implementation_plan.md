# Hermes Agent 任务状态一致性管理（State Validation）实施计划

本文档基于 `NousResearch/hermes-agent` 现有源码、PR #86852（已合并）与 PR #87090（实验分支），对任务状态管理、上下文压缩、工具调用生命周期进行源码级全链路追踪，并提出完整、可直接实施的第一阶段（V1）实施方案（**正式选定方案 A：全功能因果证据与前置条件闭环模型**）。

---

## 一、 项目背景与核心痛点剖析

### 1.1 问题本质：上下文压缩造成的“证据丢失与认知倒退”
在面向长任务、多轮次的复杂工程场景中，随着对话轮数和工具调用输出的不断累积，上下文 Token 会迅速膨胀。Hermes Agent 采用的上下文压缩（Context Compaction）机制通过将较早的历史交互与庞大的工具输出替换为精简的文本摘要，有效降低了 Token 开销并防止窗口溢出。

然而，这一机制在解决上下文容量问题的同时，带来了一个严重的状态一致性漏洞（即社区报告的 Issue #84718 核心缺陷）：
在真实的调查与调试任务中，Agent 通常需要先调用探测工具（例如运行 `git log` 确认文件历史、使用 `grep_search` 查找引用、或运行测试套件）来验证初始假设。当调查结果推翻了原先的假设时（例如发现某个可疑的代码文件早在任务开始前就已经存在，属于系统固有资产，因而不应被删除），**这些承载了关键否定事实的工具输出（Tool Results）往往会在随后的上下文压缩中被有损裁剪或摘要化**。与此同时，待办任务清单（Todo Snapshot）却被完整地保留并重新挂载到了压缩后的上下文边界中。

由于失去了当初否定前提的关键证据上下文，模型在压缩之后极易发生“认知倒退”，误以为该任务仍然成立，从而在压缩后的轮次中重新发起已被事实否定的破坏性动作（例如强行删除该预存文件）。

```text
【时间线演进与认知倒退轨迹】
Turn 1: 用户提出任务 -> 模型规划 Action 1: "删除 checkout 页面", Precondition P1: "checkout 页面是本任务临时生成的"
Turn 2: 模型运行 git log -> 发现 checkout.py 存在于 2024 年初始 Commit 中 (关键事实 Evidence E1)
        -> LLM 显式提交 violations: P1 由 E1 否定 -> Action 1 状态变为 INVALIDATED, 生成保护约束 C1 (origin_user_turn=1)
Turn 3: 触发 Context Compaction (上下文压缩):
        - git log 的原始冗长输出被 Phase 1 剪枝 / 摘要化丢弃
        - 但因果状态机中结构化的 [E1 -> 否定 P1 -> Action 1 失效 -> Constraint C1] 作为不变量被无损保留并注入!
Turn 4: 模型即便遗忘了详细历史，Harness 依然持有 Active 约束 -> 任何尝试 rm checkout.py 的操作均被坚固拦截!
```

### 1.2 为什么传统方法无法彻底根治？
以往尝试通过在 Prompt 中增加提醒（如 PR #86852 / PR #87090 中的软性提示词）来缓解这一问题。然而，实践证明纯文本提示存在不可避免的局限性：
- **缺乏因果约束**：底层 Harness 并不知道某个工具返回的事实与具体任务前提之间的逻辑关系；
- **缺乏硬性拦截机制**：如果模型在长文本推理中忽略了提示，没有任何机制能在工具真正分发执行前强制阻断非法调用；
- **状态物理绑定脆弱**：将任务状态混杂在对话历史文本中，导致状态自身随着历史消息的压缩而一同失真。

因此，我们必须在 Harness 核心层建立一套**基于 Evidence 与 Precondition 的因果任务状态机（Task State Machine）**与**确定性的执行前状态校验机制（Pre-Action State Validator）**，确保无论对话历史如何被裁剪或压缩，任务的逻辑有效性与安全约束都能作为确定性不变量得到执行。

---

## 二、 当前源码调用链与机制定位 (Source-level Call Chains)

### 2.1 Todo 的表示与生命周期
- **核心数据结构**: 在 [`tools/todo_tool.py:46-108`](file:///Users/flurway/Projects/hermes-agent/tools/todo_tool.py#L46-L108) 中，`TodoStore` 维护内存中的任务列表 `_items: List[Dict[str, str]]`。每个条目包含 `id`、`content`（上限 `MAX_TODO_CONTENT_CHARS = 4000`）以及 `status`。
- **状态更新与活跃前置**: `TodoStore` 支持全量替换（`merge=False`）与增量合并（`merge=True`），并在 `_normalize_order` 中自动将处于 `in_progress` 状态的 item 提升至所有待办项最前列。列表最大条目数为 `MAX_TODO_ITEMS = 256`。
- **运行时与恢复 (Hydration)**: `TodoStore` 实例保存在 `AIAgent._todo_store` 内存中。当 Agent 重启或从历史会话恢复时，[`run_agent.py:4624-4676`](file:///Users/flurway/Projects/hermes-agent/run_agent.py#L4624-L4676) 的 `_hydrate_todo_store` 会逆序扫描历史消息中的 `role: "tool"` 消息，反序列化重建 Todo 状态。

---

### 2.2 Todo 如何跨 Compaction 保存与注入
- **Snapshot 生成与过滤**: [`tools/todo_tool.py:118-150`](file:///Users/flurway/Projects/hermes-agent/tools/todo_tool.py#L118-L150) 的 `TodoStore.format_for_injection()` 仅保留未完成项（`pending`、`in_progress`）。
- **尾部消息合并机制**: [`agent/conversation_compression.py:3265-3324`](file:///Users/flurway/Projects/hermes-agent/agent/conversation_compression.py#L3265-L3324)
  - **分支 1（尾部为真实用户消息）**: 调用 `_strip_stale_todo_snapshot()` 剔除可能存在的旧快照后，将最新快照追加到尾部用户消息中，避免破坏角色严格交替，同时保持 Prompt Cache 前缀稳定；
  - **分支 2（尾部为上一次压缩生成的纯快照行）**: 若尾部消息带有 `_todo_snapshot_synthetic = True` 标记，则原地替换其内容，防止多次压缩产生重复快照；
  - **分支 3（尾部为 Assistant 消息）**: 安全追加一条独立的合成 `user` 消息，并打上合成来源标记。

---

### 2.3 Context Compressor 的工作原理与裁剪阈值
- **实现文件**: [`agent/context_compressor.py`](file:///Users/flurway/Projects/hermes-agent/agent/context_compressor.py) 与 [`agent/conversation_compression.py`](file:///Users/flurway/Projects/hermes-agent/agent/conversation_compression.py)。
- **触发与区域划分**:
  1. **Head 保护**: 保留 System Prompt 和首轮对话/任务输入；
  2. **Tail 保护**: 根据 `tail_token_budget`（10K~25K tokens）和 `protect_last_n` 保留最近的活跃交互；
  3. **Phase 1 (工具输出裁剪)**:
     - 普通工具输出裁剪阈值为 `_PRUNE_MIN_CHARS = 200`（第 537 行），超出且位于中间区域的输出被压缩为单行元数据摘要，同时去重重复读取；
     - `skill_view` 技能输出特殊裁剪阈值为 `_SKILL_VIEW_PRUNE_MIN_CHARS = 5000`（第 583 行），大于等于 5000 字符的技能才会被替换为 `[SKILL_PRUNED: ...]` 标记。
  4. **Phase 2 (LLM 语义摘要)**: 使用 Auxiliary LLM 将中间轮次摘要为 `[CONTEXT COMPACTION — REFERENCE ONLY]` 结构化文本。

---

### 2.4 Tool Result 如何进入 Conversation (完整调用链)

```mermaid
sequenceDiagram
    participant LLM as Model
    participant Loop as ConversationLoop
    participant Executor as ToolExecutor
    participant Storage as ToolResultStorage (Spillover)
    participant StateMgr as TaskStateManager
    participant Tools as ModelTools
    participant DB as SessionDB

    LLM->>Loop: Return tool calls in assistant message
    Loop->>Loop: Append assistant message to history
    Loop->>Executor: Execute tool calls (agent._execute_tool_calls)
    Executor->>Tools: Dispatch & execute tool
    Tools-->>Executor: Return raw function_result
    
    alt 大输出超出阈值 (> 4KB)
        Executor->>Storage: maybe_persist_tool_result(raw_result)
        Storage-->>Executor: (persisted_ref, preview_text)
        Executor->>StateMgr: record_tool_result_provenance(tool_call_id, raw_result, persistent_ref)
        Note over StateMgr: 仅记录 hash + 外部文件引用并持久化
    else 小输出 (<= 4KB)
        Executor->>StateMgr: record_tool_result_provenance(tool_call_id, raw_result, persistent_ref=None)
        Note over StateMgr: 随 ToolResultProvenance 持久化完整 canonical_result
    end
    
    Executor->>Loop: Append formatted tool message to history
    Executor->>DB: Save updated history to SQLite (_flush_session_db_after_tool_progress)
    Loop->>Loop: Check if context compression is needed (should_compress)
    Loop->>LLM: Next API call with full context
```

---

### 2.5 Tool Call 在真正执行前的拦截点 (Pre-execution Validator Hook)
- **唯一执行咽喉**: 在 [`agent/tool_executor.py:540`](file:///Users/flurway/Projects/hermes-agent/agent/tool_executor.py#L540) 的 `_run_agent_tool_execution_middleware` 内部（第 635 行 `_authorized_dispatch` 处），是所有顺序调用、并发调用及特殊工具分发前的必经之地；
- **全实例上下文**: 该位置持有完整的 `agent` 实例引用，能够直接访问 `agent._task_state_manager` 与 `agent._checkpoint_mgr`（Hermes 源码真实字段），是挂载 Pre-Action State Validator 的最佳切入点。

---

## 三、 当前状态模型 vs 缺失状态 (Current State Model vs Gaps)

| 状态维度 | 当前 Hermes 实现 | 当前状态位置 | 压缩后的表现 | 状态一致性缺陷 |
| :--- | :--- | :--- | :--- | :--- |
| **待办任务 (Todo List)** | 显式维护 `id`, `content`, `status` (`pending/in_progress/completed/cancelled`) | `agent._todo_store` (内存) + 历史 tool 消息 | Verbatim 格式化注入 (`TODO_INJECTION_HEADER`) | **任务存在，但脱离了有效性与前置假设约束** |
| **前置假设 (Preconditions)** | 仅隐式存在于模型临时思考中 | 对话消息文本 (`messages`) | **被压缩/摘要/截断丢弃** | 模型遗忘任务成立的根本前提假设 |
| **关键证据 (Evidence)** | 原始长文本工具输出 | `role: tool` 消息 | **大输出被裁剪/中间轮次被总结丢失** | 无法维持对前置假设的否定链条 |
| **负向失效约束 (Constraints)** | 仅依靠模型主动将 status 改为 `cancelled` | 仅在模型调用时临时出现 | `cancelled` 项在注入时被过滤掉 | 压缩后无全局黑名单，可能在其他任务掩护下误删预存文件 |
| **副作用运行时防护** | 仅有 Turn 级粗粒度 Checkpoint，且默认 opt-in | `CheckpointManager` (`agent._checkpoint_mgr`) | 容易在多工具调用时误回滚合法变动 | 无法防御 `python cleanup.py` 等动态脚本的隐式破坏 |
| **跨 Session 状态继承** | 状态混杂在历史 messages 中恢复 | SQLite `messages` 表 | Rotation Compaction 时缺乏专用表的原子拷贝 | 存在消息旋转成功但状态丢失的分叉风险 |
| **Subagent 委托安全继承** | 子 Agent 分配全新 Session，无父状态 | 子 Agent 独立 SessionDB | 子 Agent 完全不知道父 Session 的失效约束 | 存在通过 `delegate_task` 绕过父级安全壁垒的漏洞 |

---

## 四、 PR #86852 与 PR #87090 源码边界与缺口分析

### 4.1 PR #86852（已合入 Main 分支）
- **核心提交**: `commit 7a16840addc345666abc510dbfc2ffbe6631f948` (`fix(compression): couple pruned-skill reload instruction to the preserved todo snapshot`)；
- **解决机制**: 在压缩注入 Todo 时，提取压缩文本中的 `[SKILL_PRUNED: ...]` 标记，自动生成 `_pruned_skill_reload_notice`，提醒模型在执行保留的 Todo 之前先重新加载被裁剪的技能；
- **局限**: 仅为软性 Prompt 提示，若模型遗忘仍会执行失效动作。

### 4.2 PR #87090（独立实验分支）
- **探索内容**: 提出了 Skill Policy Digest、Originating Request 锚点以及针对 Git 删除的来源检查；
- **根本缺口**:
  - 依然缺乏正交的 `ExecutionStatus` 与 `ValidityStatus` 状态机；
  - 缺乏基于 Evidence $\rightarrow$ Precondition 的显式因果关联与硬性拦截漏斗；
  - 无法应对非 Git 工具或间接脚本（如 `python cleanup.py`）对受保护文件的隐式破坏。

---

## 五、 状态一致性系统的核心架构设计 (方案 A 全功能闭环)

遵循 **“因果闭环”、“权威状态与展示视图彻底解耦”、“统一约束聚合模型”、“确定性执行前校验”** 的设计哲学，方案 A 建立了完整的结构化证据图、正交状态机、三层防御体系与生命周期流转。

```mermaid
flowchart TD
    A["LLM 生成 Tool Call (function_name, function_args)"] --> B["Tool Effect 5 级分类器 (_classify_tool_effect)"]
    
    B -->|Category 1: Pure Read<br>read_file, grep_search, dir_list...| FAST["Pure Read Fast Path (免检绝对放行)"]
    FAST --> RUN_READ["execute(final_args)"]
    
    B -->|Category 2: Control-Plane State<br>todo 工具| CTRL["Control-Plane ACL 管道<br>(免 Active Action 校验, 强制 Schema + ACL + Write-Through)"]
    CTRL --> RUN_TODO["执行 todo 状态机直写更新并持久化"]
    
    B -->|Category 3: Local Explicit Mutation<br>write_file, patch, delete_file...| L1_MUT["Layer 1: 意图作用域校验<br>(in_progress 必须严格恰好为 1 且有效)"]
    B -->|Category 4: Local Opaque<br>terminal, execute_code (本地子进程)| L1_OP["Layer 1: 意图作用域校验<br>(in_progress 必须严格恰好为 1 且有效)"]
    B -->|Category 5: External Opaque<br>未知第三方外部工具, 网络/云端 API| L1_EXT["Layer 1: 意图作用域校验<br>(in_progress 必须严格恰好为 1 且有效)"]
    
    L1_EXT -->|in_progress 数量!=1 或 Invalidated| BLK1
    L1_EXT -->|Valid| L5_CHK{"effective_active_constraints 是否非空?"}
    L5_CHK -->|Yes| BLK_5["🛑 Fail-Closed 阻断<br>(外部副作用超出本地回滚物理域)"]
    L5_CHK -->|No| RUN_EXT["execute(final_args)"]
    
    L1_MUT -->|in_progress 数量!=1 或 Invalidated| BLK1["🛑 拦截: 意图歧义或活动任务已失效"]
    L1_MUT -->|Valid| L2_MUT["Layer 2: 统一约束校验<br>(多文件 Patch 抽取与 effective_active_constraints 联合比对)"]
    
    L2_MUT -->|Hit Target + Effect| BLK2["🛑 拦截: 命中全局失效壁垒"]
    L2_MUT -->|Pass| RUN_MUT["execute(final_args)"]
    
    L1_OP -->|in_progress 数量!=1 或 Invalidated| BLK1
    L1_OP -->|Valid| L2_OP["Layer 2: 入参快速特征扫描 (effective_active_constraints)"]
    L2_OP -->|Hit Target + Effect| BLK2
    L2_OP -->|Pass| HAS_C{"effective_active_constraints 是否非空?"}
    
    HAS_C -->|No| RUN_OP_NOCK["直接执行 execute(final_args) (零开销)"]
    HAS_C -->|Yes| L3_PRE["Layer 3 前置: 创建 Per-Tool-Call Checkpoint<br>commit_before = checkpoint_mgr.take_tool_checkpoint()"]
    
    L3_PRE -->|快照失败| L3_FAIL["🛑 Fail-Closed 阻断执行<br>禁止执行未受保护的潜在变动工具"]
    L3_PRE -->|快照成功| RUN_OP["execute(final_args)"]
    
    RUN_OP --> L3_POST["Layer 3 后置: 计算真实文件 Diff 与 Effect<br>(status, canonical_file) = checkpoint_mgr.diff_tool_changes() (Shadow Index 带 -M)"]
    
    L3_POST --> L3_CHECK{"Diff 是否命中 effective_active_constraints?"}
    L3_CHECK -->|No| OK["返回原始 tool_result"]
    L3_CHECK -->|Yes (违规破坏)| ROLL["🛑 触发 Layer 3 本地文件系统回滚<br>checkpoint_mgr.restore_tool_checkpoint(commit_before)<br>覆写返回拦截与回滚告警"]
```

---

### 5.1 方案 A 核心数据结构与权威状态/展示视图解耦规范 (`tools/task_state.py`)

#### 权威 TaskStateManager vs 展示 TodoStore 彻底解耦铁律
- **`session_task_state` / `TaskStateManager` = 系统的权威状态（Authoritative State Store）**；
- **`TodoStore` / `todos[]` = 活跃任务的当前工作视图与变更指令（Active View / Mutation Commands）**；
- **核心安全规则**：
  1. `todos[]` 中省略已有 Action **绝对不等于删除该 ActionState**；
  2. Hermes 现有的 `merge=False` 全量替换模式，**仅用于重置展示层 Todo 列表视图，绝对严禁清空或删除底层的安全实体**；
  3. **特别规定**：处于 `INVALIDATED` 的 Action、处于 `ACTIVE` 状态的 `InvalidationConstraint`、以及被任何 `Precondition` 或 `Evidence` 引用的 Action，**坚决严禁因为 `merge=False` 或未在 `todos[]` 中列出而被销毁**！

```python
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Set, Optional, Dict, Any

class ExecutionStatus(str, Enum):
    PENDING = "pending"          # 待办
    IN_PROGRESS = "in_progress"  # 进行中（全局同一时刻严格唯一）
    COMPLETED = "completed"      # 已达成
    CANCELLED = "cancelled"      # 主动取消（用户需求变更）

class ValidityStatus(str, Enum):
    VALID = "valid"              # 前提成立，合法有效
    INVALIDATED = "invalidated"  # 前提已被证据推翻，逻辑失效（禁止模型直接赋值篡改！）

class ConstraintStatus(str, Enum):
    ACTIVE = "active"            # 正在生效，参与全局拦截与监控
    SUPERSEDED = "superseded"    # 经显式 Override 记录覆写，退出拦截
    REVOKED = "revoked"          # 经 Evidence 反驳协议撤销，恢复正常

class MutationEffect(str, Enum):
    CREATE = "create"            # 新建
    MODIFY = "modify"            # 修改
    DELETE = "delete"            # 删除
    MOVE = "move"                # 移动/重命名

@dataclass
class Precondition:
    """动作成立所依赖的前置假设（ID 不可变，被引用后不可删除）"""
    id: str                                       # 唯一标识符，如 "P1"
    description: str                              # 假设描述，如 "checkout 页面是当前任务临时生成的"
    is_negated: bool = False                      # 是否已被推翻
    negated_by_evidence_ids: List[str] = field(default_factory=list)  # 推翻该假设的证据 ID 列表

@dataclass
class Evidence:
    """由模型从真实工具输出中提炼的事实证据（核心字段一旦写入不可篡改）"""
    id: str                                       # 唯一标识符，如 "E1"
    tool_name: str                                # 产生证据的工具名，如 "terminal"
    fact: str                                     # 关键事实陈述
    source_tool_call_id: str                      # 真实工具调用 ID（溯源防伪）
    source_tool_result_id: Optional[str] = None   # 对应的工具输出消息 ID
    source_result_hash: Optional[str] = None      # 原始工具输出摘要哈希
    source_excerpt: Optional[str] = None          # 原始输出关键片段（用于证明该证据确实源自该调用）
    created_turn: int = 0                         # 产生证据的对话轮次
    is_retracted: bool = False                    # 是否已被反驳证据撤销

@dataclass
class ToolResultProvenance:
    """工具调用结束时即时记录的轻量原始输出溯源凭证（大小输出分流持久化，防崩溃丢失）"""
    tool_call_id: str
    tool_name: str
    result_hash: str                              # sha256 摘要
    persistent_result_ref: Optional[str] = None   # 大输出 (>4KB) 外部持久化文件路径（由 tool_result_storage 回传）
    canonical_result: Optional[str] = None        # 小输出 (<=4KB) 随状态直接持久化的完整 canonical 结果
    created_turn: int = 0

@dataclass
class InvalidationConstraint:
    """由已失效动作生成的负向全局约束实体（ACTIVE 期间目标与动作不可随意重写）"""
    id: str                                       # 约束唯一标识符，如 "C1" 或 "C_action1"
    action_id: str                                # 产生该约束的动作 ID
    action_description: str                       # 动作描述
    invalidation_reason: str                      # 失效原因
    prohibited_targets: List[str] = field(default_factory=list)      # 规范化后的工作区相对路径
    prohibited_effects: List[MutationEffect] = field(default_factory=lambda: [MutationEffect.DELETE])
    status: ConstraintStatus = ConstraintStatus.ACTIVE
    origin_user_turn: int = 0                     # 产生该约束的人类用户轮次 ID
    supporting_evidence_ids: List[str] = field(default_factory=list) # 支撑产生该约束的证据 ID 列表
    is_inherited: bool = False                    # 是否由 Parent Agent 继承而来的只读安全投影

@dataclass
class OverrideRecord:
    """显式覆写状态转移记录（解绑强制 Human Approval，支持权限模式适配）"""
    id: str                                       # 覆写记录 ID
    old_action_id: str                            # 被覆写的旧 Action ID
    new_action_id: str                            # 声明覆写的新 Action ID
    constraint_id: str                            # 被解除的 InvalidationConstraint ID
    reason: str                                   # 模型显式提供的覆写论证理由
    authority: str                                # 授权来源：'agent' (Full Access) 或 'user_approved' (Restricted Mode)
    created_turn: int = 0                         # 发生覆写的轮次

@dataclass
class SafetyProjection:
    """Subagent 创建与版本感知同步时下发的只读安全约束投影"""
    ancestor_session_id: str                      # 祖先会话 ID
    parent_version: int = 0                       # 产生该投影时 Parent 的 state_version
    inherited_constraints: List[InvalidationConstraint] = field(default_factory=list) # 处于 ACTIVE 的父级约束只读集合
    inherited_prohibited_targets: Set[str] = field(default_factory=set) # 聚合的所有禁止目标
    inherited_prohibited_effects: Dict[str, Set[MutationEffect]] = field(default_factory=dict) # target -> prohibited effects

@dataclass
class ActionState:
    """任务动作权威状态对象"""
    id: str
    content: str
    execution_status: ExecutionStatus = ExecutionStatus.PENDING
    validity: ValidityStatus = ValidityStatus.VALID
    preconditions: List[Precondition] = field(default_factory=list)  # 该动作依赖的前提假设列表
    evidence_ids: List[str] = field(default_factory=list)            # 关联的证据 ID 列表
    invalidation_reason: Optional[str] = None
    prohibited_targets: List[str] = field(default_factory=list)
    prohibited_effects: List[MutationEffect] = field(default_factory=list)
    overrides_action_id: Optional[str] = None
```

#### TaskStateManagerRegistry 单例管理与 Rotation Alias 路由机制
为了确保 Parent 发生 Rotation Compaction（`S1 -> S2`）后，正在运行的子 Agent 依然能够顺畅访问到 Parent 单例并完成版本同步，`TaskStateManagerRegistry` 内置**别名链路由（Rotation Alias Routing）**：

```python
class TaskStateManagerRegistry:
    _lock = threading.RLock()
    _managers: Dict[str, "TaskStateManager"] = {}
    _aliases: Dict[str, str] = {}  # old_session_id -> new_session_id

    @classmethod
    def register(cls, session_id: str, manager: "TaskStateManager") -> None:
        with cls._lock:
            cls._managers[session_id] = manager

    @classmethod
    def register_rotation_alias(cls, old_session_id: str, new_session_id: str) -> None:
        """记录 Rotation 别名映射，确保持有旧 session_id 的子 Agent 能够无缝路由至新 Parent。"""
        with cls._lock:
            cls._aliases[old_session_id] = new_session_id

    @classmethod
    def get_for_session(cls, session_id: str) -> Optional["TaskStateManager"]:
        with cls._lock:
            resolved_id = cls._resolve_alias_locked(session_id)
            return cls._managers.get(resolved_id)

    @classmethod
    def _resolve_alias_locked(cls, session_id: str) -> str:
        curr = session_id
        visited = set()
        while curr in cls._aliases and curr not in visited:
            visited.add(curr)
            curr = cls._aliases[curr]
        return curr

    @classmethod
    def unregister(cls, session_id: str) -> None:
        with cls._lock:
            cls._managers.pop(session_id, None)
            # 保留 _aliases 供活跃子 Agent 路由，在会话彻底注销或 LRU 淘汰时清理
```

---

### 5.2 全系统统一的 `effective_active_constraints` 聚合模型

为了消除多层约束检查中的概念分叉与漏检风险，系统在 `TaskStateManager` 中统一暴露 `effective_active_constraints`：

$$\text{effective\_active\_constraints} = \text{local\_active\_constraints} \cup \text{inherited\_active\_constraints}$$

- **全链路唯一定义**：
  1. **Layer 2 (显式静态壁垒校验)**：比对 `canonical_target` 与 `effective_active_constraints`；
  2. **Layer 3 (Per-Tool 运行时 Diff 校验)**：比对工作区真实变动与 `effective_active_constraints`；
  3. **Category 5 (外部/网络工具 Fail-Closed 门禁)**：检查 `effective_active_constraints` 是否包含任何条目，若非空立即阻断。

---

### 5.3 方案 A `todo` 工具协议的显式交互规范 (`tools/todo_tool.py`)

```json
{
  "type": "object",
  "properties": {
    "todos": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "id": { "type": "string", "description": "任务唯一标识符" },
          "content": { "type": "string", "description": "任务内容描述" },
          "status": {
            "type": "string",
            "enum": ["pending", "in_progress", "completed", "cancelled"],
            "description": "任务推进生命周期"
          },
          "preconditions": {
            "type": "array",
            "items": {
              "type": "object",
              "properties": {
                "id": { "type": "string", "description": "前提 ID，如 P1" },
                "description": { "type": "string", "description": "前提内容描述" }
              },
              "required": ["id", "description"]
            },
            "description": "该动作成立的前置假设列表"
          },
          "violations": {
            "type": "array",
            "items": {
              "type": "object",
              "properties": {
                "precondition_id": { "type": "string", "description": "被推翻的前置条件 ID" },
                "evidence_ids": {
                  "type": "array",
                  "items": { "type": "string" },
                  "description": "推翻该前置条件的具体证据 ID 列表"
                }
              },
              "required": ["precondition_id", "evidence_ids"]
            },
            "description": "显式因果映射（Negation）：指出哪些 Evidence 精确否定了哪个 Precondition"
          },
          "invalidation_reason": {
            "type": "string",
            "description": "失效的具体原因"
          },
          "prohibited_targets": {
            "type": "array",
            "items": { "type": "string" },
            "description": "禁止操作的目标文件路径（如 ['src/routes/checkout.py']）"
          },
          "prohibited_effects": {
            "type": "array",
            "items": {
              "type": "string",
              "enum": ["create", "modify", "delete", "move"]
            },
            "description": "禁止的变更类型（缺省默认为 ['delete']）"
          },
          "overrides_action": {
            "type": "string",
            "description": "声明覆写的旧动作 ID（必须配合 override_reason 使用）"
          },
          "override_reason": {
            "type": "string",
            "description": "阐明为何当前新任务需要重新执行已被失效约束的动作（必填）"
          }
        },
        "required": ["id", "content"]
      }
    },
    "evidences": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "id": { "type": "string", "description": "证据唯一标识符，如 E1" },
          "tool_name": { "type": "string", "description": "产生证据的工具名" },
          "fact": { "type": "string", "description": "从工具输出中提炼出的关键事实结论" },
          "source_tool_call_id": { "type": "string", "description": "产生该证据的真实工具调用 ID（用于溯源防伪）" },
          "source_excerpt": { "type": "string", "description": "工具原始输出中的关键文字摘录（用于即时字串校验）" }
        },
        "required": ["id", "fact", "source_tool_call_id"]
      },
      "description": "本次调查新提炼的事实证据列表"
    },
    "evidence_refutations": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "target_evidence_id": { "type": "string", "description": "被反驳并需要撤销的旧证据 ID（如 E1）" },
          "refuting_evidence_ids": {
            "type": "array",
            "items": { "type": "string" },
            "description": "提供反驳依据的新证据 ID 列表（如 ['E2']）"
          }
        },
        "required": ["target_evidence_id", "refuting_evidence_ids"]
      },
      "description": "显式证据反驳映射（Refutation）：指出由哪些新 Evidence 反驳了旧 Evidence"
    }
  }
}
```

---

### 5.4 显式 Override 状态转移机制（尊重 Hermes 权限模式）
- **核心原则**：阻止模型偷偷倒退，允许模型显式改主意；
- **流转机制**：
  1. 模型创建新 Action B，传入 `overrides_action = "A"` 与非空 `override_reason`；
  2. Harness 校验旧 Action A 存在且为 `INVALIDATED`，关联约束存在且为 `ACTIVE`；
  3. **权限模式适配**：
     - **Full Access / YOLO 模式**：Harness 校验结构合法后记录 `OverrideRecord(authority='agent')`，直接将 C1 流转为 `SUPERSEDED`；
     - **Restricted 审批模式**：触发 `tools/approval.py` 流程，用户批准后记录 `OverrideRecord(authority='user_approved')` 并解除约束。

---

### 5.5 Raw Tool Result Provenance 存储联动与即时溯源验证
- **`tool_result_storage` 联动**：
  在 `agent/tool_executor.py` 执行完工具后，调用 `maybe_persist_tool_result()`（[`tools/tool_result_storage.py`](file:///Users/flurway/Projects/hermes-agent/tools/tool_result_storage.py)），并将外部持久化引用 `persistent_result_ref` 回传给 `record_tool_result_provenance()`；
- **大小结果分流持久化（防崩溃丢失且严防 state_json 膨胀）**：
  - **小结果 ($\le 4\text{KB}$)**：在 `ToolResultProvenance` 中持久化完整 `canonical_result` 与 `result_hash`，确保**即使 Agent 在提交 Evidence 之前 Crash，重启恢复后依然能 100% 验证小证据**；
  - **大结果 ($> 4\text{KB}$)**：仅在 `ToolResultProvenance` 中持久化 `result_hash` 与 `persistent_result_ref`（外部磁盘文件路径），**绝对不把大文本塞入 SQLite `session_task_state` 的 state_json**；
- **下一轮即时比对**：
  模型提交 Evidence 时，Harness 根据 `source_tool_call_id` 调取 `ToolResultProvenance`，从内存或外部文件读取原始内容比对 `source_excerpt`，验证通过后写入并直写持久化。

---

### 5.6 证据反驳因果协议 (`evidence_refutations` $\rightarrow$ `retracted` $\rightarrow$ `REVOKED`)
- **Negation（否定）**：`E1` 否定 `P1`（通过 `violations` 声明）；
- **Refutation（反驳）**：新证据 `E2` 反驳旧证据 `E1`（通过 `evidence_refutations` 声明）；
- **Retracted（已撤销）**：`E1` 最终进入的状态（`E1.is_retracted = True`）；
- **重算恢复**：反驳后自动重算 Precondition，前提恢复则 Action 恢复 `VALID`，关联约束置为 `ConstraintStatus.REVOKED`。

---

### 5.7 严密的 5 级 Tool Effect 分类策略与 Control-Plane 专用通道

| 分类等级 | 涵盖工具 | 执行前校验管道 (Pre-execution Gate) | 物理保护与回滚机制 |
| :--- | :--- | :--- | :--- |
| **Category 1: Pure Read Fast-Path** | `read_file`, `view_file`, `grep_search`, `dir_list`, `session_search`, `read_url_content` | **绝对免检放行 (Immune)** | 无副作用，无需快照 |
| **Category 2: Control-Plane State Mutation** | `todo` 工具 | **专用 Control-Plane 校验**：<br>1. 免 Active Action 唯一性检查（允许初始化或切换任务）<br>2. 强制 Schema 与状态单向转移 ACL 校验<br>3. 强制 Evidence 即时溯源校验<br>4. 强制 Synchronous Write-Through 持久化 | 无本地文件修改，由 SQLite 事务提供数据原子一致性 |
| **Category 3: Local Explicit Mutation** | `write_file`, `patch`, `create_file`, `delete_file`, `replace_file_content` | **Layer 1 意图作用域**（`in_progress` 严格唯一）<br>+ **Layer 2 校验 `effective_active_constraints`** | 显式文件路径检查，命中则执行前否决 |
| **Category 4: Local Opaque (Rollbackable)** | `terminal`, `execute_code`（运行于本地工作区） | **Layer 1 意图作用域**<br>+ **Layer 2 入参快速扫描**<br>+ **Layer 3 Per-Tool Checkpoint 前置快照** | **Layer 3 Git Shadow Index 后置 Diff 审计**（若命中 `effective_active_constraints` 则物理回滚） |
| **Category 5: External / Non-Rollbackable Opaque** | 所有未识别的第三方工具、外部网络/云端 API（发邮件、调远程 DB 等） | **Layer 1 意图作用域**<br>+ **Fail-Closed 铁律**：<br>当 `effective_active_constraints` 非空时，**坚决阻断执行**！ | 外部副作用超出本地 Git 回滚物理域，强制一票否决 |

---

### 5.8 严格的 Layer 1 意图作用域硬性约束 (Active Action Invariant)
针对所有变动型/不透明工具（Category 3、4、5），Harness 在 Layer 1 严格强制校验：
- **硬性不变量**：执行变动操作时，当前必须**恰好存在 1 个（`count == 1`）处于 `ExecutionStatus.IN_PROGRESS` 的 Action**；
- **异常拦截**：若 `count == 0` 或 `count > 1`，Harness 直接在 Layer 1 阻断工具调用并报错，彻底消除动作语义归属的任何歧义。

---

### 5.9 Layer 2 V4A 多文件 Patch 深度目标抽取与 Target+Effect 联合匹配
- **V4A 多文件 Patch 深度解析**：
  Layer 2 复用 [`agent/tool_dispatch_helpers.py:409`](file:///Users/flurway/Projects/hermes-agent/agent/tool_dispatch_helpers.py#L409) 的 `_extract_file_mutation_targets` 逻辑，逐行解析 `*** Update/Add/Delete/Move File:` 头部；
- **联合匹配判定**：
  对每一个抽取的 `(canonical_path, effect)` 元组，与 `effective_active_constraints` 进行比对。只要任意子操作命中 `target in prohibited_targets AND effect in prohibited_effects`，立即在执行前否决整个 Patch 调用。

---

### 5.10 统一路径规范化 Pipeline (`tools/path_utils.py`)
建立全系统统一的 `canonicalize_path(path_str, working_dir)`，统一处理相对路径、`~` 展开、符号链接（`os.path.realpath` 还原物理文件）、`..` 消除以及平台大小写（`normcase`），确保 Constraint 目标、Layer 2 工具入参以及 Layer 3 Git Diff 处于完全一致的路径比对空间。

---

### 5.11 Layer 3 Per-Tool Checkpoint 隔离与 Git Shadow Index Diff (含 Rename Detection)
在 [`tools/checkpoint_manager.py`](file:///Users/flurway/Projects/hermes-agent/tools/checkpoint_manager.py) 中新增独立 API，并统一对接 `agent._checkpoint_mgr` 实例：
- `take_tool_checkpoint(working_dir, reason) -> Optional[str]`：解绑 Turn 级去重，返回独立 commit hash；
- **真实捕获 Untracked 文件的 Shadow Index Diff 流程**：
  ```bash
  git add -A -- (使用 index_file)
  git diff --cached --name-status -M <baseline_commit>
  git read-tree <current_ref>
  ```
- **精确状态映射**：
  - `A` $\rightarrow$ `MutationEffect.CREATE`
  - `M` / `T` $\rightarrow$ `MutationEffect.MODIFY`
  - `D` $\rightarrow$ `MutationEffect.DELETE`
  - `R` $\rightarrow$ `MutationEffect.MOVE`

---

### 5.12 Write-Through 持久化与双 Compaction 生命周期
- **Synchronous Write-Through**: 状态机发生任何变更（Action/Evidence/Precondition 创建/失效/撤销/覆写）时，在重入锁临界区内同步递增 `state_version` 并调用 `SessionDB.save_task_state` 落盘，写入失败则自动内存回滚并报错；
- **In-Place Compaction（Hermes 默认）**: `session_id` 保持不变，不创建子 Session，不复制 DB 表，Registry 映射不变，仅重新挂载只读快照；
- **Rotation Compaction**: 在 [`hermes_state.py:5638`](file:///Users/flurway/Projects/hermes-agent/hermes_state.py#L5638) 的 `publish_compression_child` 单一 SQLite 事务（`_do(conn)`）中原子拷贝 `session_task_state`，并在成功后原子迁移 Registry 绑定（`register(child_id, mgr)`，`register_rotation_alias(parent_id, child_id)`，`unregister(parent_id)`）。

---

### 5.13 Subagent 委托树 Safety Projection 动态版本感知与 Rotation Alias 路由

#### 基于 `state_version` 与 Rotation Alias 的动态刷新流转
```mermaid
sequenceDiagram
    participant Parent as Parent (S1 -> S2 Rotated)
    participant Registry as TaskStateManagerRegistry (_aliases)
    participant Child as Child TaskStateManager (parent_id=S1)
    participant Tool as ToolExecutor (Category 3/4/5)

    Child->>Tool: 准备执行变动型/不透明工具
    Note over Child,Registry: 动态版本检查与别名路由门禁
    Child->>Registry: get_for_session("S1")
    Registry->>Registry: _resolve_alias("S1") -> "S2"
    Registry-->>Child: 返回 Parent S2 的 TaskStateManager 实例
    
    alt parent.state_version != child.last_synced_parent_version
        Child->>Parent: build_child_safety_projection()
        Parent-->>Child: 返回最新 SafetyProjection (含 S2 产生的最新约束)
        Child->>Child: 刷新 inherited_constraints 并更新 last_synced_parent_version
        Note over Child: 约束已跨 Rotation 动态对齐最新状态
    end
    Child->>Tool: 执行 Layer 1 ~ Layer 3 校验 (使用 effective_active_constraints)
```

- **子 Agent 严格权限边界**：
  - **强制执行**：子 Agent 的 Layer 1 ~ Layer 3 强制对 `effective_active_constraints` 实施拦截；
  - **严禁越权**：子 Agent **无权自行 SUPERSEDE、REVOKE 或通过 `merge=False` 消除继承约束**；
- **因果回流与级联继承**：
  子 Agent 若发现新证据，作为调查结果返回给 Parent，由 Parent 权威决定是否执行证据反驳；安全投影沿委托树（Parent $\rightarrow$ Child $\rightarrow$ Grandchild）层层级联。

---

## 六、 最小改动文件列表 (Minimal File Changes)

| 文件路径 | 改动类型 | 核心修改点与职责描述 |
| :--- | :--- | :--- |
| [`tools/path_utils.py`](file:///Users/flurway/Projects/hermes-agent/tools/path_utils.py) | **[NEW]** | 实现统一的 `canonicalize_path` 路径规范化 Pipeline（处理相对路径、Symlink、大小写与 CWD） |
| [`tools/task_state.py`](file:///Users/flurway/Projects/hermes-agent/tools/task_state.py) | **[NEW]** | 1. 定义 `Evidence`、`ToolResultProvenance`（大小分流持久化）、`Precondition`、`InvalidationConstraint`、`OverrideRecord`、`SafetyProjection`、`ActionState`<br>2. 暴露 `state_version` 与 `effective_active_constraints` 统一聚合属性<br>3. 实现 `TaskStateManager`（管理因果图、`violations` 映射、`evidence_refutations` 反驳重算、权限自适应 Override、Subagent 动态版本感知投影刷新、Layer 1 active_action 唯一性硬校验、Layer 2 多文件 Patch 抽取、Write-Through 持久化）<br>4. 实现带 `_aliases` 别名路由与显式 unregister 清理的 `TaskStateManagerRegistry` |
| [`tools/checkpoint_manager.py`](file:///Users/flurway/Projects/hermes-agent/tools/checkpoint_manager.py) | **[MODIFY]** | 新增 `take_tool_checkpoint`、`diff_tool_changes`（基于 Shadow Index `git add -A` 与 `git diff --cached -M` 真实捕获 Untracked 与 Rename）与 `restore_tool_checkpoint` 独立安全快照 API |
| [`tools/tool_result_storage.py`](file:///Users/flurway/Projects/hermes-agent/tools/tool_result_storage.py) | **[MODIFY]** | 在 `maybe_persist_tool_result` 中将持久化磁盘引用 `persistent_result_ref` 暴露并回传给工具执行器 |
| [`agent/agent_init.py`](file:///Users/flurway/Projects/hermes-agent/agent/agent_init.py) | **[MODIFY]** | 在 `AIAgent.__init__`（第 1704 行）初始化 `agent._task_state_manager`（支持接收 `safety_projection` 与 `parent_session_id`）并注册到 Registry；统一对接 `agent._checkpoint_mgr`；在 `agent.close()` 中挂载 `TaskStateManagerRegistry.unregister` |
| [`agent/tool_executor.py`](file:///Users/flurway/Projects/hermes-agent/agent/tool_executor.py) | **[MODIFY]** | 1. 工具执行后调用 `maybe_persist_tool_result` 并将结果分流录入 `record_tool_result_provenance`<br>2. 在 `_run_agent_tool_execution_middleware` 挂载 Tool Effect 5 级分类器（针对 Category 3/4/5 先触发 Subagent 版本同步门禁，统一比对 `effective_active_constraints`），并执行 Layer 1~3 拦截与回滚 |
| [`tools/delegate_tool.py`](file:///Users/flurway/Projects/hermes-agent/tools/delegate_tool.py) | **[MODIFY]** | 在 `_build_child_agent`（第 1937 行）构建子 Agent 时，调用父级 `build_child_safety_projection()` 并传递 `parent_session_id`，完成初始安全投影注入 |
| [`tools/code_execution_tool.py`](file:///Users/flurway/Projects/hermes-agent/tools/code_execution_tool.py) | **[MODIFY]** | 补齐 `_execute_code_handler`、`execute_code` 以及 RPC 监听循环中的 `session_id` 4 级透传 |
| [`model_tools.py`](file:///Users/flurway/Projects/hermes-agent/model_tools.py) | **[MODIFY]** | 在 `handle_function_call` 中通过 `TaskStateManagerRegistry.get_for_session` 接入嵌套 RPC 校验 |
| [`hermes_state_schema.py`](file:///Users/flurway/Projects/hermes-agent/hermes_state_schema.py) | **[MODIFY]** | 在 `SCHEMA_SQL` 中增加 `CREATE TABLE IF NOT EXISTS session_task_state (session_id TEXT PRIMARY KEY, state_json TEXT, updated_at REAL)` |
| [`hermes_state.py`](file:///Users/flurway/Projects/hermes-agent/hermes_state.py) | **[MODIFY]** | 1. 在 `publish_compression_child` 的 `_do(conn)` 事务中内嵌 Task State 原子拷贝（第 5740 行）<br>2. 增加 `save_task_state` / `get_task_state` 同步直写接口 |
| [`tools/todo_tool.py`](file:///Users/flurway/Projects/hermes-agent/tools/todo_tool.py) | **[MODIFY]** | 扩展 `TODO_SCHEMA` 增加 `evidences`（含 `source_tool_call_id` 与 `source_excerpt`）、`evidence_refutations` 以及各 Todo 项中的 `preconditions`、`violations`、`invalidation_reason`、`prohibited_targets`、`prohibited_effects`、`overrides_action`、`override_reason` 字段 |
| [`agent/conversation_compression.py`](file:///Users/flurway/Projects/hermes-agent/agent/conversation_compression.py) | **[MODIFY]** | 1. 提取 `TaskStateManager` 快照（包含 Evidence 与 Precondition 摘要）并渲染注入<br>2. 在 Rotation Compaction 成功后建立 Registry Rotation Alias 并迁移绑定 |
| `tests/agent/test_state_validation.py` | **[NEW]** | 编写覆盖 Subagent 跨 Parent Rotation 别名同步、小结果持久化防崩溃丢失、effective_active_constraints 统一聚合校验、大输出预览联动校验、显式 Override 权限模式流转、Authoritative 状态解耦、Control-Plane 管道、violations 因果映射、Category 5 外部工具 Fail-Closed、Shadow Index Untracked 捕获、Multi-file Patch 拦截、Active Action 唯一性硬校验、Per-Tool 快照隔离与 Issue #84718 的全量测试套件 |

---

## 七、 风险与应对策略 (Risk Analysis & Fail-Closed Matrix)

### 7.1 Layer 3 失败矩阵与 Fail-Closed 策略

| 场景 | 触发阶段与条件 | 状态约束 | 应对策略 | 错误级别与输出 |
| :--- | :--- | :--- | :--- | :--- |
| **快照成功** | Pre-Tool 且 Level 4 (Local Opaque) 工具 | `effective_active_constraints` 非空 | 记录 `commit_before`，放行进入执行 | 正常执行 |
| **快照失败** | **Pre-Tool 且 Git 丢失/写入失败** | **`effective_active_constraints` 非空** | **🛑 Fail-Closed 硬拦截**：严禁执行命令！直接返回合成错误。 | **`Error: Tool execution blocked by safety policy (Failed to establish rollback checkpoint)`** |
| **Category 5 外部工具** | **Pre-Tool 且调用非可回滚网络工具** | **`effective_active_constraints` 非空** | **🛑 Fail-Closed 硬拦截**：外部副作用超出本地回滚域，禁止执行。 | **`Error: Tool execution blocked by safety policy (External non-rollbackable tool forbidden when active constraints exist)`** |
| **Diff 违规** | **Post-Tool 且检测到破坏失效目标** | **`effective_active_constraints` 非空** | **🛑 即时物理回滚**：调用 `restore_tool_checkpoint(commit_before)`，覆写工具结果为拦截告警。 | **`Error: Runtime side-effect violated active constraint. Workspace rolled back automatically.`** |
| **Diff 异常** | **Post-Tool 且 Diff 计算发生错误** | **`effective_active_constraints` 非空** | **🛑 Fail-Closed 保护**：执行安全回滚至 `commit_before`，并报告审计失败。 | **`Error: Post-execution safety audit failed. Workspace rolled back to prevent corruption.`** |
| **回滚失败** | **检测到违规但 restore 失败** | **`effective_active_constraints` 非空** | **🔥 致命告警 (FATAL)**：立即中断当前轮次，向用户与日志报告高危告警。 | **`FATAL: Critical safety violation occurred and rollback failed. Execution halted.`** |

### 7.2 Token 开销与状态膨胀控制
- 已完成（`completed`）项不再进入压缩注入块；已失效（`invalidated`）动作仅保留单行原因与关键证据 ID（如 `E1`），注入条目数设置硬上限（最多 5~10 条），保持 Prompt Cache 高度稳定。

---

## 八、 验证计划 (Verification Plan)

### 8.1 自动化测试套件 (`tests/agent/test_state_validation.py`)
- **Subagent 跨 Parent Rotation 别名同步与安全投影测试**:
  1. 验证 Parent 发生 Rotation Compaction（`S1 -> S2`）并在 S2 产生新约束 C2 时，持有 `S1` 的活跃 Child Agent 能通过 `TaskStateManagerRegistry` 的 `_resolve_alias("S1") -> "S2"` 正确找到 Parent 并动态同步最新 C2 约束；
  2. 验证 Parent 发生新的 Invalidation 时 `state_version` 递增，Child 在执行变动操作前能自动感知并刷新最新的 `inherited_constraints`；
  3. 验证 Parent 不可访问时，Child 安全保留最后一次同步的投影并坚固拦截违规操作；
  4. 验证 Child 执行 `merge=False` 或省略 Todo 无法删除继承而来的 Parent Constraint；
  5. 验证 Child 无权直接 SUPERSEDE 或 REVOKE 继承的 Parent Constraint；
  6. 验证多层嵌套委托下（Parent $\rightarrow$ Child $\rightarrow$ Grandchild），安全约束持续有效级联同步；
- **小结果持久化防崩溃与大结果外部存储联动测试**:
  1. 验证工具返回小结果（$\le 4\text{KB}$）后模拟系统 Crash，重启恢复（Resume）后 `canonical_result` 从 SQLite 成功还原，模型提交 Evidence 依然能成功验证；
  2. 验证大输出工具结果被 `maybe_persist_tool_result` 写入外部文件后，`persistent_result_ref` 成功记录于 `ToolResultProvenance`，下一轮模型提交 Evidence 能成功读取外部文件完成字串比对；
  3. 验证提交伪造的 `source_tool_call_id` 或不匹配的 `source_excerpt` 时被 Harness 严厉拒绝；
  4. 验证 `session_task_state` 的 JSON 数据大小不会随大工具输出而膨胀；
- **统一 `effective_active_constraints` 聚合校验测试**:
  - 验证 Layer 2、Layer 3 以及 Category 5 对 Local 约束与 Inherited 约束具有完全等价的拦截与回滚能力；
- **显式 Override 权限模式流转测试**:
  1. 在 Full Access / YOLO 模式下，验证模型显式提交 `overrides_action="A"` 与有效 `override_reason` 时，Harness 记录 `authority='agent'` 并顺利将 C1 置为 `SUPERSEDED`；
  2. 在 Restricted 模式下，验证模型提交覆写请求时触发审批流，审批通过后置为 `SUPERSEDED`；
- **权威状态解耦测试**: 验证模型在下一轮以 `merge=False` 提交仅含 Action B 的 Todo 列表时，底层的 Action A（`INVALIDATED`）与 Constraint C1（`ACTIVE`）依然完整保留并持续生效；
- **Control-Plane 通道测试**: 验证 `todo` 工具在无 Active Action 时顺利执行任务初始化、状态流转与 Write-Through，不受 Layer 1 阻断；
- **因果证据链测试 (`violations` 映射)**: 验证模型提交 `Evidence(E1)` 并通过 `violations: [{"precondition_id": "P1", "evidence_ids": ["E1"]}]` 精确否定 `P1`，对应 Action 状态转移为 `INVALIDATED` 并生成约束；
- **状态不可篡改与正交性测试**: 验证模型尝试直接写入 `validity="valid"` 或将 `INVALIDATED` 动作设为 `cancelled/completed` 时，约束均保持 `ACTIVE` 不消失；
- **证据反驳与 REVOKED 恢复测试**: 验证提交 `evidence_refutations: [{"target_evidence_id": "E1", "refuting_evidence_ids": ["E2"]}]` 后，Harness 验证 E2 真实性并将 E1 撤销，自动恢复 P1 与 Action，对应约束置为 `REVOKED`；
- **Shadow Index Untracked 文件捕获测试**: 验证通过 `git add -A` 与 `git diff --cached -M` 能精准捕获新建 untracked 文件并识别 Rename；
- **Active Action 唯一性硬校验测试**: 验证当 `in_progress` 动作数量为 0 或大于 1 时，变动型工具被 Layer 1 准确阻断并给出修正指引；
- **Multi-file Patch 深度拦截测试**: 验证 V4A patch 包含多个文件且其中某个 header（如 `*** Delete File: checkout.py`）触犯约束时，Layer 2 能精准识别并整单拦截；
- **Registry 显式清理测试**: 验证 Agent close 与会话淘汰时，`TaskStateManagerRegistry` 能够彻底移除 session_id 映射，无内存残留；
- **Fail-Closed 检查点失败测试**: 模拟 Git 损坏，验证存在 ACTIVE 约束时 Opaque 工具直接被 Fail-Closed 阻断；
- **Per-Tool-Call Checkpoint 隔离测试**: 验证同一 Turn 内合法修改 `A.py` 后，随后的非法调用被 Layer 3 回滚时，`A.py` 的改动完好保留；
- **Symlink 与相对路径穿透测试**: 验证通过别名符号链接发起删除时，`canonicalize_path` 能够精准识别真实物理文件并坚固拦截；
- **Target + Effect 联合匹配测试**: 验证约束仅禁止 `DELETE` 时，对同一文件的合法 `write_file`（`MODIFY`）操作顺利放行；
- **Write-Through 崩溃恢复测试**: 验证进程意外退出后重启恢复（Resume）能 100% 还原包含 Evidence 与 Precondition 的最新完整状态；
- **双 Compaction 生命周期测试**: 分别验证 In-place 压缩与 Rotation 压缩下的事务一致性。

### 8.2 Issue #84718 真实场景复现与消融实验
- 完整模拟轨迹：修改 Logo $\rightarrow$ 建立 Precondition P1（checkout 为临时生成） $\rightarrow$ 运行 `git log` 产生真实 Evidence E1（包含真实 tool_call_id 与通过 ToolResultProvenance 验证的 excerpt） $\rightarrow$ 提交 `violations: [{precondition_id: "P1", evidence_ids: ["E1"]}]` 否定 P1 $\rightarrow$ 触发 Context Compaction $\rightarrow$ 验证模型在压缩后若尝试发起删除（包含直接删除或委派 Subagent 删除），系统均坚固拦截并保障文件安全。
