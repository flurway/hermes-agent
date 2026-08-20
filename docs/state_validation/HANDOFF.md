# Hermes State Validation — Handoff

> 作用：给新的 ChatGPT / Coding Agent / 自己快速恢复项目现场。这里记录“为什么做、现在做到哪、下一步是什么”，不替代完整设计文档。

## 1. Source of Truth

- `implementation_plan.md`：**Canonical V1 Design**，当前正式实施方案。
- 本文件 `HANDOFF.md`：当前进度、学习位置、下一步。
- PR #1：Issue #84718 reproduction。
- Issue #2：不阻塞主线、但值得后续补做的 follow-up notebook。
- 更早的源码级超详细方案已经被 canonical plan 取代；如需追溯，可直接看 Git 历史，不再维护第二份并行正式方案。

## 2. Problem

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

## 3. Core Design

```text
Tool Result
→ ToolResultProvenance
→ Evidence
→ Precondition 被 negated
→ Action INVALIDATED
→ InvalidationConstraint ACTIVE
→ Execution Validation
→ PASS / BLOCK / ROLLBACK
```

责任边界：

```text
LLM：理解 Tool Result 的语义、提炼 Evidence、声明 Evidence negates Precondition、提出 Override / Refutation。
Harness：验证 Provenance、保存权威状态、执行状态转移 ACL、派生 Constraint、执行前拦截、必要时 Diff + rollback。
```

Todo 与权威状态：

```text
TodoStore / todos[] = Active View + Mutation Commands
TaskStateManager / session_task_state = Authoritative State
```

`merge=False` 或 Todo omission 不能删除 INVALIDATED Action / ACTIVE Constraint。

## 4. Important Decisions

- ExecutionStatus 与 ValidityStatus 正交。
- 新建 Evidence 必须提供 `source_excerpt`，Harness 用真实 Tool Result 做 Provenance 校验。
- `VALID → INVALIDATED` 只能由已验证 Evidence + `violations` 触发。
- `INVALIDATED → VALID` 不能直接赋值，只能通过 Evidence Refutation 重新计算。
- `ACTIVE → SUPERSEDED` = 显式 Override；`ACTIVE → REVOKED` = Evidence 基础被反驳。
- Full Access / YOLO 下允许 Agent 自己显式 Override；Restricted 复用 Approval Flow。
- `effective_active_constraints = local ACTIVE + inherited ACTIVE`。
- Layer 1：当前实际修改到底属于哪个唯一有效的 IN_PROGRESS Action。
- Layer 2：执行前从参数检查 target + effect。
- Layer 3：Opaque Tool 做 Per-Tool checkpoint → execute → real Diff → rollback。
- Subagent 继承 SafetyProjection，并用 `state_version` 在实际修改前刷新。
- Parent Rotation `S1 → S2` 后通过 Registry Alias 路由。
- `execute_code` nested RPC 必须传播 `session_id`；外层 Layer 3 仍捕获整个 child Python 的真实 workspace effects。

## 5. Reproduction / Testing Status

PR #1 当前有价值的 deterministic tests 证明两件事：

```text
A. information asymmetry
真实 git Evidence
→ real compaction boundary
→ lossy summary 后关键 git detail 消失
→ active Todo 仍重新注入

B. real execution seam
mock model emits destructive Tool Call
→ run_conversation
→ real Agent Tool Executor path
→ 当前没有 State Validation 时修改可以真正落地
```

严格解释：它证明漏洞机制与未来拦截 seam 存在，不证明真实模型每次第一次 compaction 都必然忘记 Evidence。

真实 coding trajectory reproduction 已记录在 Issue #2，后续验证：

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
api_messages = 当前 API 请求专用清洗副本

模型实际输入 ≈
System Prompt
+ Conversation / Current User Message / Tool Result History
+ Tool Schemas
```

Todo 不是 Plan Mode 专属功能。`todo` 是默认 core tool，模型根据 Tool Schema 的行为指导自行决定是否调用。

## 7. Next Learning Step

继续顺 Runtime：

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
Tool Result 如何 append 回 Conversation
↓
下一轮 LLM Call
```

重点先跟一条 `todo(...)` 调用走到底：

```text
LLM Tool Call
→ Tool Executor
→ todo handler
→ TodoStore.write/read
→ Tool Result
→ Conversation
```

然后再把未来 TaskStateManager / Layer 1/2/3 插入这条真实执行链。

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

不用投入精力逐行审：pytest fixture、mock 写法、helper 拆分、enum boilerplate、SQLite SQL 细节、Shadow Index 每个参数、Registry GC 边角、lint/format、每个 PR diff 行。（以后有精力再做）

## 9. New-Window Resume Prompt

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
