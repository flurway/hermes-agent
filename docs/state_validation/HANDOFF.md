# Hermes State Validation — Handoff

> 作用：给新的 ChatGPT / Coding Agent / 自己快速恢复项目现场。这里记录“为什么做、现在做到哪、下一步是什么”，不替代完整设计文档。

## 1. Problem

Issue #84718 的核心不是“模型不能改变决定”，而是：

```text
Conversation History 是有损的
↓
关键 Tool Result / Evidence 可能在 Context Compaction 后弱化或消失
↓
Todo 中旧的 Action 意图却可能继续被保留 / 重新注入
↓
模型发生 cognitive regression
↓
在没有显式重新决策的情况下重新执行 stale destructive action
```

典型例子：

```text
A1 = 删除 checkout.py
P1 = checkout.py 是本次任务临时生成的
E1 = git log 证明 checkout.py 在任务开始前已经存在

E1 negates P1
→ A1 INVALIDATED
→ C1 ACTIVE: 禁止 DELETE checkout.py
```

核心原则：

> Conversation 可以有损；Authoritative Task State 不可以有损。

## 2. Core Design

主因果链：

```text
Tool Result
→ ToolResultProvenance
→ Evidence
→ Precondition 被 negated
→ Action INVALIDATED
→ InvalidationConstraint ACTIVE
→ Pre-Action Validator
→ PASS / BLOCK / ROLLBACK
```

责任边界：

```text
LLM：
理解 Tool Result 的语义、提炼 Evidence、声明 Evidence negates Precondition、提出 Override / Refutation。

Harness：
验证 Provenance、保存权威状态、执行状态转移 ACL、派生 Constraint、执行前拦截、必要时 Diff + rollback。
```

Todo 与权威状态必须解耦：

```text
TodoStore / todos[]
= 模型当前工作视图 + 状态变更指令

TaskStateManager / session_task_state
= Authoritative State
```

`merge=False` 或 Todo omission 不能删除 INVALIDATED Action / ACTIVE Constraint。

## 3. Execution Gates

```text
Category 1 Pure Read
→ 直接执行

Category 2 Control Plane (todo)
→ Schema + State ACL + Provenance + Write-Through

Category 3 Local Explicit Mutation
→ Layer 1 + Layer 2 → execute

Category 4 Local Opaque (terminal / execute_code)
→ Layer 1 + Layer 2 quick scan
→ 有 ACTIVE Constraint 时 Per-Tool Checkpoint
→ execute
→ Git Diff
→ 命中 Constraint 时 rollback

Category 5 External / Non-Rollbackable Opaque
→ 有 ACTIVE Constraint 时 V1 Fail-Closed
```

三层记忆：

```text
Layer 1：这次副作用到底属于哪个有效的 IN_PROGRESS Action？
Layer 2：执行前从参数能否看出 target/effect 会违反 Constraint？
Layer 3：执行前看不懂真实副作用时，先 checkpoint，执行后看真实 Diff，违规就 rollback。
```

## 4. Important Decisions

- ExecutionStatus 与 ValidityStatus 正交。
- `VALID → INVALIDATED` 只能由已验证 Evidence + `violations` 触发。
- `INVALIDATED → VALID` 不能直接赋值，只能通过 Evidence Refutation 重新计算。
- `ACTIVE → SUPERSEDED` = 显式 Override；旧判断不一定错误，只是目标改变。
- `ACTIVE → REVOKED` = 支撑旧 Constraint 的 Evidence 被反驳。
- Full Access / YOLO 下允许 Agent 自己显式 Override，不强制 Human Approval。
- Restricted 模式复用现有 Approval Flow。
- `effective_active_constraints = local ACTIVE + inherited ACTIVE`。
- Subagent 不继承完整 Parent Task State，只继承与共享 mutation domain 有关的 SafetyProjection。
- `state_version` 用于 Child 在副作用前判断 Parent SafetyProjection 是否过期。
- Parent Rotation `S1 → S2` 后，Registry Alias 让仍持有 S1 的 Child 找到新的 Parent Manager。
- `execute_code` 内部 RPC Tool Call 也必须带 `session_id` 回到同一个 TaskStateManager；外层 Layer 3 仍作为整个 Python 进程真实文件副作用的安全网。

## 5. Reproduction / Testing Status

PR #1：Issue #84718 reproduction。

当前已经有价值的 deterministic mechanism test 证明：

```text
真实 git fixture
→ 真实 git log Evidence
→ stale Todo
→ 真实 _compress_context()
→ 模拟 lossy summary 后，关键 git log Evidence 不再出现在模型上下文
→ pending / in_progress Todo 仍被重新注入
```

它证明的是：

> Evidence 与 Todo 的 compaction 生命周期不对称，这个漏洞机制真实存在。

它不证明：

> 每次真实模型 compaction 后都会立刻忘记 Evidence 并自行删除文件。

后续真实 trajectory reproduction 已记录在 Issue #2，不阻塞当前主实现。重点验证长任务中：

```text
git log 得到反证
→ grep / read_file / pytest / build log / git diff 等真实 Tool Result 持续增长
→ 一次或多次真实 compaction
→ Evidence 逐渐离开 recent region
→ stale Todo 是否仍持续注入
```

核心现实性假设：

> Todo 的生命周期可能长于 Conversation Evidence 的生命周期。

## 6. Runtime Understanding Progress

已经看过：

### A. User Message → Turn Context

```text
AIAgent.run_conversation(...)
→ 外层 Session / Turn 管理
→ agent.conversation_loop.run_conversation(...)
→ build_turn_context(...)
→ sanitize user_message
→ copy conversation_history → messages
→ 必要时 hydrate TodoStore
→ append 当前 user message
→ restore/build cached system prompt
→ 必要时 preflight compaction
→ 可选 memory/plugin context 注入
```

### B. Prepared Context → LLM Request

```text
messages
→ structural clone → api_messages
→ provider-safe sanitize / repair
→ active_system_prompt 放到 api_messages 最前

agent.tools
→ tools_for_api

api_messages + tools_for_api
→ agent._build_api_kwargs(...)
→ agent.chat_completion_helpers.build_api_kwargs(...)
→ provider transport.build_kwargs(...)
→ _perform_api_call(...)
→ relay_llm.execute(...)
→ agent._interruptible_api_call(...)
→ 普通 OpenAI-compatible 路径最终 client.chat.completions.create(**api_kwargs)
```

关键认识：

```text
messages = Hermes 内部真实 Conversation
api_messages = 当前 API 请求专用的清洗副本

模型实际输入 ≈
System Prompt
+ Conversation / Current User Message / Tool Result History
+ Tool Schemas
```

Todo 不是 Plan Mode 专属功能。`todo` 是默认 core tool，模型根据 Tool Schema 的指导（复杂任务 / 3+ steps / 多任务）自行决定是否调用。`TodoStore` 是每个 AIAgent/session 的内存任务列表。

## 7. Next Learning Step

下一步不要跳到状态机实现，继续顺着 Runtime 看：

```text
LLM 返回 response
↓
Hermes 如何区分普通 assistant text 与 Tool Call
↓
Tool Call 如何 materialize 成 assistant message
↓
如何进入 agent/tool_executor.py
↓
Tool Executor 如何 dispatch 到 todo / terminal / read_file / patch
↓
Tool Result 如何重新 append 回 Conversation
↓
下一轮 LLM Call
```

重点跟一条 `todo(...)` 调用走到底，确认：

```text
LLM Tool Call
→ Tool Executor
→ todo handler
→ TodoStore.write/read
→ Tool Result
→ Conversation
```

然后再把未来的 TaskStateManager / Layer 1/2/3 插入这条真实执行链。

## 8. What Is Worth Personally Understanding

只需确保能回答：

1. Issue #84718 是什么？
2. 为什么 Compaction 会造成 Evidence / Todo 生命周期不对称？
3. 为什么 Todo 不能作为 Authoritative State？
4. Action / Precondition / Evidence / Constraint 分别是什么？
5. Layer 1 / 2 / 3 分别防什么？
6. Task State 为什么能跨 Compaction / Resume？
7. 一次 Tool Call 从 LLM 输出到真正副作用，中间经过什么？
8. 测试如何证明 before / after 行为？

不用投入精力逐行审：pytest fixture、mock 写法、helper 拆分、enum boilerplate、SQLite SQL 细节、Shadow Index 每个参数、Registry GC 边角、lint/format、每个 PR diff 行。

## 9. Persistent References

- Full design: [`implementation_plan.md`](./implementation_plan.md)
- Reproduction: PR #1
- Follow-up notebook: Issue #2 (`State Validation follow-up notes`)

## 10. New-Window Resume Prompt

新开 ChatGPT / Coding Agent 窗口时可以直接说：

```text
继续我的 Hermes State Validation 项目。
先读 flurway/hermes-agent 的：
1. docs/state_validation/HANDOFF.md
2. docs/state_validation/implementation_plan.md
3. PR #1
4. Issue #2

以这些内容作为当前项目状态的 source of truth。
我们上次已经看到 LLM request 发出去；下一步从“LLM response 如何被识别为 Tool Call，并进入 Tool Executor”继续，一次只讲一个阶段。
```
