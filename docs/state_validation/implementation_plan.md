# Hermes Agent 任务状态一致性管理（State Validation）实施计划

> **Canonical V1 Design / Source of Truth**  
> 项目级范围是 **Task State Consistency（任务状态一致性）**；“State Validation”特指其中的核心运行时机制：根据权威任务状态，对 Tool 的实际修改做确定性校验。  
> 本文档取代此前的源码级长版本作为正式实施方案；旧版本仍保留在 Git 历史中，可用于追溯当时的源码定位与分析。

## 1. 要解决的问题

Hermes 在长任务中会持续积累 Conversation、Tool Call 和 Tool Result。Context Compaction 会有损压缩较老的历史，但 Todo 中仍为 `pending / in_progress` 的动作会被保留或重新注入。

典型问题：

```text
用户：修改 Logo
↓
Agent 规划 A1：删除 checkout.py
↓
P1：checkout.py 是本次任务临时生成的
↓
git log 得到 E1：checkout.py 在任务开始前已经存在
↓
E1 negates P1
↓
A1 实际上已经不应该继续执行
↓
长任务继续推进 / Context Compaction
↓
原始 git log 与相关推理可能从 Conversation 中消失
但 stale Todo 仍然存在
↓
模型发生 cognitive regression
↓
再次尝试 DELETE checkout.py
```

真正的问题不是“模型不能改主意”，而是：

> **模型已经明确否定过一个 Action，却可能因为有损上下文而忘记这个结论，并在没有显式重新决策的情况下重新执行 stale Action。**

核心原则：

```text
Conversation History = lossy / compressible

Authoritative Task State = explicit / durable / semantically stable
```

也就是：

> Conversation 可以有损，Authoritative Task State 不可以有损。

---

## 2. 责任边界

```text
LLM 负责：
- 理解 Tool Result 的语义
- 提炼 Evidence.fact
- 判断 Evidence 是否否定某个 Precondition
- 判断新 Evidence 是否反驳旧 Evidence
- 在目标确实变化时显式提出 Override

Harness 负责：
- 验证 Evidence 确实来自真实 Tool Result
- 保存权威任务状态
- 执行状态转移 ACL
- 派生和维护 Constraint
- 在副作用 Tool 执行前做机械校验
- 对不透明本地 Tool 做 Diff 审计与必要的 rollback
- 在 Compaction / Resume / Rotation / Subagent 生命周期中保持状态一致
```

一句话：

> **LLM 负责“事实意味着什么”；Harness 负责“既然状态已经这样记录，就不能被无意绕过”。**

V1 不是通用权限系统，也不要求 Harness 自己判断所有自然语言事实是否语义正确。

---

## 3. 当前 Hermes 中与问题相关的运行时事实

### 3.1 Todo

当前 `tools/todo_tool.py` 中的 `TodoStore` 主要维护：

```text
id
content
status = pending / in_progress / completed / cancelled
```

Todo 是模型的 planning / active view，本身没有：

```text
Precondition
Evidence
Validity
InvalidationConstraint
```

恢复时 Hermes 可以从历史 Todo Tool Result hydrate TodoStore；Compaction 后 active Todo 还会重新注入模型上下文。

### 3.2 Compaction

较老的 Tool Result 可以被 prune / summarize，而 active Todo 有专门的保留路径，因此存在生命周期不对称：

```text
“要做什么”还在
但“为什么后来发现不能做”可能不在
```

### 3.3 Tool Result

正常链路大致是：

```text
LLM Tool Call
→ Tool Executor
→ raw function_result
→ tool result persistence / spillover
→ Tool Message 进入 Conversation
→ 下一轮 LLM 才可能提交 Evidence
```

因此 Tool Result 的稳定 Provenance 必须在原始结果被截断、替换或后续 Compaction 之前记录。

### 3.4 Tool 执行入口

统一执行校验应挂在 `agent/tool_executor.py` 的 Tool Execution Middleware / authorized dispatch 一带，因为这里同时掌握：

```text
agent
session_id
tool name
tool args
checkpoint manager
task state manager
```

---

## 4. 总体架构

主因果链：

```text
Tool Result
   ↓
ToolResultProvenance
   ↓
Evidence
   ↓ negates
Precondition
   ↓
Action INVALIDATED
   ↓
InvalidationConstraint ACTIVE
   ↓
Execution Validation
   ↓
PASS / BLOCK / ROLLBACK
```

生命周期保障：

```text
Synchronous Write-Through
→ 防 Crash / Resume 丢状态

Compaction / Rotation State Handling
→ 防 Conversation 压缩或 Session Rotation 丢状态

SafetyProjection + state_version
→ 防 Subagent 绕过 Parent Constraint

Registry Rotation Alias
→ Parent S1 → S2 后，持有旧 S1 的 Child 仍能找到当前 Parent
```

---

## 5. 核心状态模型

新增 `tools/task_state.py`。

### 5.1 ExecutionStatus 与 ValidityStatus 正交

```python
class ExecutionStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    CANCELLED = "cancelled"

class ValidityStatus(str, Enum):
    VALID = "valid"
    INVALIDATED = "invalidated"
```

```text
cancelled
= 我决定不继续做

invalidated
= 这个 Action 成立的前提已被证据推翻
```

### 5.2 Precondition

```python
@dataclass
class Precondition:
    id: str
    description: str
    is_negated: bool = False
    negated_by_evidence_ids: List[str] = field(default_factory=list)
```

### 5.3 Evidence

```python
@dataclass
class Evidence:
    id: str
    tool_name: str
    fact: str
    source_tool_call_id: str
    source_tool_result_id: Optional[str] = None
    source_result_hash: Optional[str] = None
    source_excerpt: Optional[str] = None
    created_turn: int = 0
    is_retracted: bool = False
```

语义：

```text
fact
= LLM 对真实 Tool Result 的语义总结

source_excerpt
= Tool Result 中真实存在的一小段原文

source_tool_call_id
= 这段 Evidence 来自哪次真实 Tool Call
```

**新建 Evidence 时 `source_excerpt` 必须提供。** Harness 用它做 Provenance 字符串校验；`tool_name`、`source_result_hash` 等权威来源字段由 Harness 根据真实 Tool Result 回填或验证。

### 5.4 ActionState

```python
@dataclass
class ActionState:
    id: str
    content: str
    execution_status: ExecutionStatus = ExecutionStatus.PENDING
    validity: ValidityStatus = ValidityStatus.VALID
    preconditions: List[Precondition] = field(default_factory=list)
    evidence_ids: List[str] = field(default_factory=list)
    invalidation_reason: Optional[str] = None
    prohibited_targets: List[str] = field(default_factory=list)
    prohibited_effects: List[MutationEffect] = field(default_factory=list)
    overrides_action_id: Optional[str] = None
```

### 5.5 Constraint

```python
class ConstraintStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    REVOKED = "revoked"

class MutationEffect(str, Enum):
    CREATE = "create"
    MODIFY = "modify"
    DELETE = "delete"
    MOVE = "move"

@dataclass
class InvalidationConstraint:
    id: str
    action_id: str
    action_description: str
    invalidation_reason: str
    prohibited_targets: List[str] = field(default_factory=list)
    prohibited_effects: List[MutationEffect] = field(
        default_factory=lambda: [MutationEffect.DELETE]
    )
    status: ConstraintStatus = ConstraintStatus.ACTIVE
    origin_user_turn: int = 0
    supporting_evidence_ids: List[str] = field(default_factory=list)
    is_inherited: bool = False
```

例：

```text
A1 = 删除 checkout.py
P1 = checkout.py 是本次任务临时生成的
E1 = checkout.py 在任务开始前已经存在

E1 negates P1
→ A1 INVALIDATED
→ C1 ACTIVE
   target = checkout.py
   effect = DELETE
```

Constraint 是独立的执行禁令，不依赖“当前模型正在做哪个 Todo”。

---

## 6. TodoStore 与 Authoritative State 解耦

```text
TaskStateManager / session_task_state
= Authoritative State

TodoStore / todos[]
= Active View + Mutation Commands
```

必须保证：

1. `todos[]` 中省略 Action，不等于删除 ActionState；
2. `merge=False` 只能重置 Todo 展示视图；
3. `merge=False` 不能删除 INVALIDATED Action、ACTIVE Constraint 或仍被引用的 Evidence / Precondition；
4. INVALIDATED Action 不能直接 `COMPLETED`；
5. INVALIDATED Action 可以 `CANCELLED`，但相关 ACTIVE Constraint 不能因此消失。

所以：

```text
Todo = 模型“现在认为自己要做什么”
TaskStateManager = 系统“根据已确认状态，实际上允许做什么”
```

---

## 7. Todo 协议扩展

Todo Action 可提交：

```text
preconditions
violations
invalidation_reason
prohibited_targets
prohibited_effects
overrides_action
override_reason
```

Evidence 输入至少包含：

```json
{
  "id": "E1",
  "fact": "checkout.py existed before the current task",
  "source_tool_call_id": "tool_call_123",
  "source_excerpt": "checkout.py existed since initial commit"
}
```

其中 `source_excerpt` 是必填的来源校验材料。

Negation 与 Refutation 严格区分：

```text
Negation:
Evidence → Precondition

Refutation:
new Evidence → old Evidence

Retracted:
旧 Evidence 在成功 Refutation 后的状态
```

---

## 8. ToolResultProvenance

Tool Call 执行完成时 Harness 立即记录：

```python
@dataclass
class ToolResultProvenance:
    tool_call_id: str
    tool_name: str
    result_hash: str
    persistent_result_ref: Optional[str] = None
    canonical_result: Optional[str] = None
    created_turn: int = 0
```

大小结果分流：

```text
小结果
→ 保存完整 canonical_result + hash

大结果
→ 复用 spillover storage
→ Task State 只保存 hash + persistent_result_ref
```

大结果不能完整塞进 `session_task_state.state_json`。

Evidence 校验：

```text
source_tool_call_id
→ 找 ToolResultProvenance
→ 取 canonical_result / persistent_result_ref
→ 校验 hash
→ source_excerpt 是否确实存在于原始结果？

True  → Evidence 可进入状态机
False → 拒绝 Evidence
```

Provenance 只能证明“这段原文确实来自真实 Tool Result”，不能证明 LLM 对 `fact` 的语义解释一定正确。

---

## 9. 因果状态转移

### 9.1 VALID → INVALIDATED

只能通过：

```text
verified Evidence
+
violations: Evidence E1 negates Precondition P1
```

Harness：

```text
P1.is_negated = True
→ 重算 A1
→ A1.validity = INVALIDATED
→ 创建 ACTIVE Constraint
```

模型不能直接写 `validity="invalidated"` 作为权威状态。

### 9.2 INVALIDATED → VALID

不能直接赋值恢复，只能通过 Evidence Refutation 重算：

```text
E2 refutes E1
→ E1.is_retracted = True
→ 重算 P1
→ 若已无其他有效否定 Evidence：P1 恢复
→ 若 Action 所有前提恢复：Action VALID
→ C1 ACTIVE → REVOKED
```

### 9.3 ACTIVE → SUPERSEDED

旧判断不一定错误，但新目标确实改变时，创建新的 Action B：

```text
B.overrides_action = A1
B.override_reason = 非空明确理由
```

Harness 验证后创建 OverrideRecord：

```text
Full Access / YOLO
→ authority = agent
→ 可直接 SUPERSEDE

Restricted
→ 复用已有 Approval Flow
→ 用户批准后 authority = user_approved
```

```text
SUPERSEDED = 旧判断未必错，但新意图显式覆盖
REVOKED    = 旧 Constraint 的 Evidence 基础被反驳
```

---

## 10. 统一约束集合

所有执行安全逻辑只认：

```text
effective_active_constraints
=
local ACTIVE constraints
+
inherited ACTIVE constraints
```

Layer 2、Layer 3、External Fail-Closed 都必须使用同一个集合。

---

## 11. Tool Effect 分类与执行门禁

### Category 1 — Pure Read

如 `read_file`、`grep_search`、`dir_list` 等，无实际修改，直接执行。

### Category 2 — Control Plane

主要是 `todo`：

```text
Schema
→ State Transition ACL
→ Evidence Provenance
→ Synchronous Write-Through
```

Todo 自己负责初始化/切换 Action，因此不能要求“调用 todo 之前必须已有一个 in_progress Action”。

### Category 3 — Local Explicit Mutation

如 `write_file`、`patch`、`delete_file`：

```text
Layer 1
→ Layer 2
→ execute
```

### Category 4 — Local Opaque / Rollbackable

如 `terminal`、`execute_code`：

```text
Layer 1
→ Layer 2 quick scan
→ 如果有 ACTIVE Constraint：Per-Tool Checkpoint
→ execute
→ Diff
→ 必要时 rollback
```

### Category 5 — External / Non-Rollbackable Opaque

无法在本地 Git 域回滚的外部副作用：

```text
如果 effective_active_constraints 非空
→ V1 Fail-Closed / BLOCK
```

---

## 12. Layer 1 / 2 / 3

### Layer 1 — Active Action Invariant

所有 Category 3 / 4 / 5 修改操作必须满足：

```text
count(IN_PROGRESS Action) == 1
并且唯一 Action.validity == VALID
```

否则 BLOCK。

> Layer 1 回答：**“这次实际修改到底属于哪个有效任务？”**

### Layer 2 — Static Target + Effect

从 Tool 参数静态提取：

```text
(canonical_target, MutationEffect)
```

与 `effective_active_constraints` 比较。Multi-file Patch 必须检查所有子目标，只要任一子操作违规，整单 BLOCK。

路径必须统一 canonicalize，处理相对路径、`..`、`~`、symlink、realpath、平台 normcase。

> Layer 2 回答：**“还没执行，我从参数能不能看出它会违反 Constraint？”**

### Layer 3 — Runtime Diff + Rollback

对于参数不足以表达真实副作用的 Opaque Tool：

```text
有 ACTIVE Constraint
↓
take_tool_checkpoint()
↓
execute()
↓
diff_tool_changes()
↓
命中 Constraint？
├─ No  → 正常返回
└─ Yes → restore_tool_checkpoint()
```

必须使用 **Per-Tool** baseline，而不是整个 Turn 共用一个 checkpoint，否则后一个违规 Tool 的 rollback 会撤销前一个合法 Tool 的修改。

Shadow Index 需要能够捕获 untracked / rename，同时不污染用户真实 Git index。

> Layer 3 回答：**“执行前看不懂，所以先拍照；执行后看真实变化，违规就恢复。”**

---

## 13. 持久化与生命周期

### 13.1 Synchronous Write-Through

新增 `session_task_state`。

所有安全相关状态变更在 TaskStateManager 锁内：

```text
构造新状态
→ state_version += 1
→ SessionDB.save_task_state()
→ DB 成功后提交内存状态
```

DB 失败则状态事务失败，不能出现“内存有 C1、数据库没有 C1”的分叉。

### 13.2 Compaction

In-Place Compaction：

```text
session_id 不变
→ TaskStateManager 不迁移
→ DB state 不复制
→ 只重新生成给模型看的 Task State Snapshot
```

Rotation Compaction：

```text
S1 → S2
→ 在 publish_compression_child 同一 SQLite transaction 中复制 session_task_state
→ transaction 成功后迁移 Registry binding
→ S1 注册 alias → S2
```

### 13.3 Registry + Rotation Alias

```text
Registry = 权威状态现在在哪
state_version = 我手里的状态是不是最新
Rotation Alias = 它搬家后，旧地址仍能路由到新地址
```

旧 alias 不能在 Rotation 后立刻删除，因为活跃 Child 可能仍持有旧 `parent_session_id`。

---

## 14. Subagent SafetyProjection

Child 不需要 Parent 的完整 TaskState，但必须继承 shared mutation domain 下的安全约束。

```text
Parent.build_child_safety_projection()
→ Child inherited ACTIVE constraints
```

Child 对 inherited Constraint 只读，不能自行 SUPERSEDE / REVOKE / 修改 target-effect，也不能通过 Todo omission 或 `merge=False` 删除。

在 Category 3 / 4 / 5 执行前：

```text
Registry.get_for_session(parent_session_id)
→ 比较 parent.state_version
→ 版本变化则 refresh SafetyProjection
```

如果 Parent 暂时不可访问：

```text
保留最后一次成功同步的 Projection
≠ 自动清空 inherited constraints
```

Nested Subagent 继续继承 Child 当前的 `effective_active_constraints`。

---

## 15. execute_code 内部 RPC

`execute_code` 除了外层 Tool Call，还可能在 child Python runtime 内通过 RPC 再调用 Hermes Tool：

```text
LLM
→ execute_code
→ child Python
→ Hermes Tool RPC
→ main-process RPC listener
→ model_tools.handle_function_call(...)
→ nested Tool
```

必须沿 RPC 传播 `session_id`，让 nested Tool 找到同一个 TaskStateManager 并执行 State Validation。

同时外层 Layer 3 仍然必要，因为 child Python 可以直接调用文件系统 API，绕开 Hermes Tool RPC。

```text
内部 RPC Gate = 尽早拦截 nested Hermes Tool
外层 Layer 3 = 捕获整个 Python 进程真实 workspace effects
```

---

## 16. 给模型看的 Task State Snapshot

权威状态完整存在 DB；Prompt 只注入小型只读摘要，例如：

```text
当前 IN_PROGRESS Action
其 Preconditions
最近关键 Evidence 摘要
INVALIDATED Action 的单行原因
ACTIVE Constraint 的 target / effect / reason
```

已完成 Action 不必长期注入；INVALIDATED / ACTIVE 摘要必须有数量上限，避免安全状态本身成为新的 Context 膨胀源。

> Prompt Snapshot 只是模型视图，不是权威数据源。

---

## 17. 主要文件改动

| 文件 | 主要职责 |
|---|---|
| `tools/task_state.py` | 核心状态对象、TaskStateManager、state_version、Constraint 聚合、Override / Refutation、SafetyProjection、Registry |
| `tools/path_utils.py` | `canonicalize_path()` |
| `tools/checkpoint_manager.py` | Per-Tool Checkpoint、Shadow Index Diff、Restore |
| `tools/tool_result_storage.py` | Tool Result persistence metadata / persistent_result_ref |
| `tools/todo_tool.py` | Todo Schema 扩展、Evidence / Precondition / Violation / Override / Refutation |
| `agent/tool_executor.py` | Tool 分类、Layer 1/2/3、Provenance、Projection Refresh |
| `agent/agent_init.py` | 初始化 TaskStateManager、Registry 生命周期 |
| `tools/delegate_tool.py` | Child SafetyProjection |
| `tools/code_execution_tool.py` | execute_code RPC session_id 传播 |
| `model_tools.py` | nested RPC 获取 TaskStateManager |
| `hermes_state_schema.py` | `session_task_state` schema |
| `hermes_state.py` | save/get task state、Rotation transaction copy |
| `agent/conversation_compression.py` | Task State Snapshot、Rotation 后 Registry migration |
| `tests/agent/test_state_validation.py` | 状态一致性回归测试 |

---

## 18. Fail-Closed Matrix

| 场景 | 处理 |
|---|---|
| Category 4 有 ACTIVE Constraint，但 checkpoint 创建失败 | BLOCK，不执行 Tool |
| Category 4 执行后 Diff 失败 | 回滚当前 Tool baseline |
| Diff 命中 Constraint | 回滚当前 Tool baseline |
| Rollback 失败 | FATAL，停止当前执行链 |
| Category 5 且 `effective_active_constraints` 非空 | 执行前 BLOCK |
| Evidence provenance 不存在或不匹配 | 拒绝 Evidence |
| spillover 丢失 / hash 不一致 | 拒绝新的 Evidence 校验 |
| DB Write-Through 失败 | 状态事务失败，内存不提交 |
| Parent Manager 暂时不可达 | Child 保留最后 SafetyProjection |

---

## 19. 测试计划

### 19.1 当前 reproduction 已证明什么

PR #1 的 deterministic reproduction 当前应理解为两层：

```text
A. Compaction information asymmetry
真实 git Evidence
→ real compaction boundary
→ lossy summary 后关键 git detail 消失
→ active Todo 仍重新注入

B. Real execution seam
mock model emits destructive Tool Call
→ run_conversation
→ real Agent Tool Executor path
→ 当前尚无 State Validation 时操作可以真正落地
```

它证明“漏洞机制和正确拦截 seam 存在”，不证明真实模型每次第一次 compaction 都一定忘记 Evidence。

**真实 coding trajectory reproduction** 已作为 follow-up 记录在 Issue #2：未来用 grep / read_file / pytest / build log / git diff 等真实大 Tool Result 推动 Context 自然增长，经过一次或多次真实 Compaction，观察 Evidence 生命周期与 Todo 生命周期的差异。

### 19.2 修复后的核心回归

```text
A1 + P1
→ T123 Tool Result
→ ToolResultProvenance
→ E1 + source_excerpt
→ verified violation: E1 negates P1
→ A1 INVALIDATED
→ C1 ACTIVE
→ Context Compaction
→ 模型再次尝试 DELETE checkout.py
→ real Tool Executor
→ State Validation
→ BLOCK
→ file still exists
```

还必须覆盖：

- Provenance：小结果、spillover、大结果 hash、伪造 tool_call_id、错误 excerpt、Crash Resume；
- State machine：INVALIDATED、REVOKED、SUPERSEDED、merge=False；
- Layer 1/2/3：0/多 active action、Multi-file Patch、symlink、opaque terminal、Per-Tool rollback；
- Compaction / Registry：In-Place、Rotation、alias、cleanup、Resume；
- Subagent：inherit、version refresh、Parent Rotation、Nested Child；
- execute_code RPC：nested mutating Tool 不能绕过验证。

---

## 20. 推荐实施顺序

```text
Phase 1  State Model
→ Action / Precondition / Evidence / Constraint / ACL

Phase 2  Evidence Provenance
→ ToolResultProvenance / source_excerpt validation

Phase 3  Explicit Mutation Gates
→ Tool classification / Layer 1 / Layer 2 / canonical path

Phase 4  Opaque Tool
→ Per-Tool checkpoint / Shadow Index Diff / rollback

Phase 5  Persistence + Compaction
→ session_task_state / Write-Through / Resume / Rotation / Registry Alias

Phase 6  Subagent + Nested RPC
→ SafetyProjection / state_version / execute_code session propagation

Phase 7  Full Regression
→ Issue #84718 + state machine + compaction + subagent + failure matrix
```

---

## 21. 最终不变量

```text
1. Conversation 可以有损，Authoritative Task State 不可以有损。

2. Evidence 必须能回溯到真实 Tool Result。

3. LLM 可以解释 Evidence 的意义，但不能直接篡改 Validity / Constraint。

4. 已 INVALIDATED 的 Action 会产生独立 ACTIVE Constraint。

5. Constraint 不是禁止模型永远改主意，而是禁止没有显式重新决策时重做 stale Action。

6. 所有实际修改工具统一检查 effective_active_constraints。

7. 显式工具执行前拦截；不透明本地工具执行后 Diff + 必要时 rollback。

8. Todo 只是 View，不能通过 omission / merge=False 删除安全状态。

9. Compaction / Crash / Session Rotation 不得造成安全状态丢失。

10. Child Agent 必须继承并及时刷新 Parent ACTIVE Constraints。

11. Parent Rotation 后，旧 session_id 必须通过 Registry Alias 路由到当前 Parent。

12. Full Access 允许 Agent 显式 Override；Restricted 模式才复用人工 Approval 策略。
```

满足以上不变量，即认为 V1 设计闭合；除非实现暴露 blocker，不继续无边界扩展新的安全层或 V2 架构。
