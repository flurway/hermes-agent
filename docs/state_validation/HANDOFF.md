# Hermes State Validation — Handoff

> 作用：给新的 ChatGPT / Coding Agent / 自己快速恢复项目现场。这里记录“为什么做、现在做到哪、已经做过哪些关键决策、下一步是什么”，不替代完整设计文档。
>
> **最后更新：2026-08-24。当前代码实现已完成到 Phase 6A + 6B；下一阶段是 Phase 7 Full Regression / Final Review。**

## 1. Source of Truth

- `docs/state_validation/implementation_plan.md`：**Canonical V1 Design**，当前正式设计方案。
- 本文件 `HANDOFF.md`：当前实现进度、关键问题/决策、待最终复查事项、下一步。
- PR #1：Issue #84718 reproduction，证明 compaction information asymmetry 与真实 Tool Executor execution seam。
- Issue #2：不阻塞主线、但值得后续补做的真实 trajectory reproduction。
- 实现分支按阶段递进：
  - `feature/state-validation-phase1`
  - `feature/state-validation-phase2`
  - `feature/state-validation-phase3`
  - `feature/state-validation-phase4`
  - `feature/state-validation-phase5a`
  - `feature/state-validation-phase5b`
  - `feature/state-validation-phase5c`
  - `feature/state-validation-phase5d`
  - `feature/state-validation-phase6`
- 文档分支：`docs/state-validation-handoff`。
- 更早的源码级超详细方案已经被 canonical plan 取代；如需追溯，可直接看 Git 历史，不再维护第二份并行正式方案。

---

## 2. Current Status — TL;DR

**不要再把项目恢复到“还在理解 Tool Executor、尚未开始实现”的状态。**

截至 2026-08-24：

```text
Reproduction / seam proof       ✅ PR #1
Phase 1  State Model            ✅ implemented
Phase 2  Evidence Provenance    ✅ implemented
Phase 3  Explicit Mutation Gate ✅ implemented
Phase 4  Opaque Tool Rollback   ✅ implemented
Phase 5A Control Plane / Todo   ✅ implemented
Phase 5B Compaction             ✅ implemented
Phase 5C Resume                 ✅ implemented
Phase 5D Rotation               ✅ implemented
Phase 6A Subagent Projection    ✅ implemented
Phase 6B execute_code RPC       ✅ implemented
Phase 7  Full Regression        ⏳ next
```

`feature/state-validation-phase6` 相比 `feature/state-validation-phase5d` 正好新增 **2 个提交**，对应 Phase 6A / 6B；主要新增/修改：

```text
agent/state_validation_authority.py
agent/state_validation_gates.py
agent/state_validation_opaque.py
agent/state_validation_runtime.py
agent/tool_executor.py
agent/agent_runtime_helpers.py
model_tools.py
tools/task_state.py
tools/task_state_manager.py
tools/task_state_models.py
tools/delegate_tool.py
tools/code_execution_tool.py
tests/agent/test_state_validation_subagent.py
tests/agent/test_state_validation_nested_rpc.py
```

当前工作重点已经从“继续搭功能”切换成：

```text
Phase 7
→ 把前面所有阶段串成真正的跨阶段 regression
→ 跑 failure matrix
→ 补 Issue #2 的现实性验证
→ 最后统一审设计边界 / 工程边角
```

---

## 3. Problem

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

---

## 4. Core Design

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
LLM：
- 理解 Tool Result 的语义
- 提炼 Evidence
- 声明 Evidence negates Precondition
- 提出 Override / Refutation

Harness：
- 验证 Provenance
- 保存 Authoritative Task State
- 执行状态转移 ACL
- 派生 Constraint
- 执行前拦截
- Opaque Tool 必要时 Diff + rollback
- 跨 Compaction / Resume / Rotation / Subagent 保持状态
```

Todo 与权威状态：

```text
TodoStore / todos[]
= Active View + Mutation Commands

TaskStateManager / session_task_state
= Authoritative State
```

`merge=False` 或 Todo omission 不能删除 INVALIDATED Action / ACTIVE Constraint。

统一约束集合：

```text
effective_active_constraints
=
local ACTIVE constraints
+
inherited ACTIVE constraints
```

Layer 1 / 2 / 3：

```text
Layer 1：这次实际修改属于哪个唯一有效 IN_PROGRESS Action？
Layer 2：执行前从 final_args 静态检查 target + effect。
Layer 3：Opaque Tool 做 Per-Tool checkpoint → execute → real Diff → rollback。
```

---

## 5. Implementation Progress

### Phase 0 — Reproduction / Real Execution Seam ✅

PR #1 已确定性证明两件事：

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
→ 没有 State Validation 时修改可以真正落地
```

严格解释：它证明漏洞机制与正确拦截 seam 存在，不证明真实模型每次第一次 compaction 都必然忘记 Evidence。

### Phase 1 — State Model ✅

完成 Action / Precondition / Evidence / Constraint / validity / execution status 等权威状态模型和状态转移基础。

核心原则已经落成：

```text
ExecutionStatus ⟂ ValidityStatus

VALID → INVALIDATED
必须由 verified Evidence + violation 驱动

INVALIDATED → VALID
不能直接赋值，只能经 Evidence Refutation 重算

ACTIVE → SUPERSEDED
= 显式 Override

ACTIVE → REVOKED
= Evidence 基础被成功反驳
```

### Phase 2 — Evidence Provenance ✅

完成真实 Tool Result provenance 捕获与 Evidence 来源校验路径。

关键不变量：

```text
Evidence.source_tool_call_id
→ ToolResultProvenance
→ canonical_result / persistent_result_ref
→ hash / source_excerpt 校验
→ 才允许进入权威状态
```

Harness 只证明“引用的原文确实来自真实 Tool Result”，不替 LLM 判断自然语言语义是否正确。

### Phase 3 — Explicit Mutation Gates ✅

完成显式修改工具的统一执行前拦截：

```text
Category 3 mutation
→ Layer 1
→ Layer 2
→ PASS / BLOCK
```

关键实现点：

- 统一拦截位置在 Tool Execution Middleware / `_authorized_dispatch(final_args)` 附近。
- 校验对象是 middleware / plugin rewrite 后真正要执行的 `function_name + final_args`，不是原始模型 arguments。
- 路径 canonicalization 与 multi-target effect 检查已进入 gate。
- BLOCK 返回结构化 synthetic Tool Result，不执行真实副作用。

### Phase 4 — Opaque Tool / Runtime Diff + Rollback ✅

完成 `terminal` / `execute_code` 等不透明本地工具的 Layer 3：

```text
有 ACTIVE Constraint
→ Per-Tool checkpoint
→ execute
→ real Diff
→ 命中 Constraint
→ rollback 当前 Tool baseline
```

不是 Turn 级共享 checkpoint，避免后一个违规 Tool 回滚掉前一个合法 Tool。

### Phase 5A — Control Plane / Todo ↔ Authoritative State ✅

实现 `todo` 作为 Control Plane 对 TaskStateManager 的正式状态变更入口，而不是把 Todo 本身当权威状态。

对应分支主要改动：

```text
tools/task_state_manager.py
tools/todo_tool.py
tests/agent/test_state_validation_control_plane.py
```

重点包括：Evidence / Precondition / Violation / Override / Refutation 等状态命令与 Todo active view 解耦；`merge=False` 不能擦掉安全状态。

### Phase 5B — Compaction ✅

完成 Task State 在 compaction 路径中的保持与给模型看的 bounded snapshot 注入。

对应主要文件：

```text
agent/context_compressor.py
agent/conversation_compression.py
tools/task_state.py
tools/task_state_models.py
tests/agent/test_state_validation_compaction.py
```

Prompt 中的 Task State Snapshot 只是只读视图；DB 中的权威状态不依赖 Conversation 是否被压缩。

### Phase 5C — Resume ✅

完成 resume / turn-context 恢复时的 Task State 衔接。

对应主要文件：

```text
agent/conversation_compression.py
agent/conversation_loop.py
agent/turn_context.py
tests/agent/test_state_validation_resume.py
```

目标：Crash / Resume 后不能只恢复 Todo，而丢掉 INVALIDATED Action / ACTIVE Constraint。

### Phase 5D — Rotation ✅

完成 Session Rotation / compression lineage 下的 Task State 迁移与路由。

对应主要文件：

```text
hermes_state.py
hermes_state_task_state.py
tests/agent/test_state_validation_rotation.py
```

设计语义：

```text
S1 → S2
→ 权威 state 随 rotation 发布
→ 旧 parent session_id 仍能解析到当前 compression tip
```

这是 Phase 6 子 Agent 能在 Parent Rotation 后继续刷新安全边界的基础。

### Phase 6A — Subagent SafetyProjection + state_version ✅

`tests/agent/test_state_validation_subagent.py` 明确标记为 **Phase 6A**。

已实现的核心语义：

```text
Parent effective ACTIVE constraints
→ read-only SafetyProjection
→ Child durable inherited constraints
```

不是把 Parent 完整 TaskState 复制给 Child。Child 只继承安全边界：

```text
继承：effective ACTIVE constraints
不继承：Parent Actions / Evidence / ToolResultProvenance
```

已覆盖：

1. inherited constraint durable / bounded / idempotent；
2. Child 本地 Todo `merge=False` 不能删除 inherited constraint；
3. Child 可以改变自己的 local constraint，但不能借此 REVOKE inherited constraint；
4. Nested delegation：Grandchild 同时继承 upstream root constraint + direct parent local constraint；
5. Parent 新增 constraint 后，Child 在下一次显式 mutation 前刷新；
6. Parent Rotation `S1 → S2` 后 Child 会解析当前 compression tip，并按新的 `state_version` 刷新；
7. Parent 暂时读取失败时，**保留并继续 enforce 最后一次成功的 SafetyProjection**，不会清空；
8. Child 第一次启动前如果根本无法建立 inherited authority，则 fail-closed，甚至不进入 `run_conversation`；
9. Phase 3 explicit gate 与 Phase 4 opaque gate 使用同一份 inherited constraint；
10. worktree isolation 下，Parent repo 的 absolute target 会映射到 Child worktree 对应路径；
11. target 无法可靠映射时标记 mapping failure 并 fail-closed；
12. real delegate child execution seam 已验证 projection 在 child conversation 前初始化并实际阻断修改；
13. State Validation enable/disable override 由 Parent runtime 向 Child 继承。

### Phase 6B — `execute_code` Nested Tool RPC Authority ✅

`tests/agent/test_state_validation_nested_rpc.py` 明确标记为 **Phase 6B**。

这里实现比最初 plan 中简单写的“沿 RPC 传播 `session_id`”更严格：

> **nested RPC 不信任 sandbox / request body 自己提供的 `session_id`。真正的执行 authority 在主进程从外层 Agent 捕获，并以 host-owned `StateValidationAuthority` 沿执行链传递。**

关键路径：

```text
outer Agent
→ agent._invoke_tool(execute_code)
→ capture_state_validation_authority(agent)
→ execute_code runtime / RPC poller
→ _dispatch_nested_tool_rpc(... host authority ...)
→ nested Hermes Tool
→ normal execution middleware
→ State Validation
```

已覆盖：

1. sandbox 即使伪造 `session_id = S-forged-unconstrained` 也不能切换到无约束会话；
2. root nested `patch` 使用 outer session 的 Task State；
3. nested `write_file` 复用 Phase 3 explicit validation core；
4. validation 检查的是 execution middleware 最终的 `final_args`；
5. `agent._invoke_tool` 只对 `execute_code` 注入 live host authority，不给普通 Tool 多余 authority 参数；
6. inherited constraint 与 Child local constraint 在真实 `execute_code → hermes_tools RPC` 路径中都能 BLOCK；
7. remote/file RPC poller 也把 host authority 放在 request body 之外传递，生成的 sandbox stub 不暴露可信 `session_id`；
8. nested `terminal` 使用 host-trusted session，但不重复启动一层 inner Phase 4 audit；
9. **外层 execute_code 的 Phase 4 audit 仍保留**；因为 Python 可以直接 `os.remove()` 绕过 Hermes nested Tool RPC；这种直接文件副作用由外层 real Diff 检测并 rollback。

因此最终形成双层保障：

```text
Nested Hermes Tool RPC
→ 尽早使用 trusted authority 做 Phase 3 / State Validation

Direct Python filesystem side effect
→ 外层 execute_code Phase 4 real Diff + rollback
```

---

## 6. Runtime Understanding — 已经看到哪里

早期 handoff 停在“继续讲 Tool Executor”，现在这部分已经足够支撑实现，不应再作为 next step。

### A. User Message → Turn Context

```text
AIAgent.run_conversation(...)
→ outer Session / Turn 管理
→ agent.conversation_loop.run_conversation(...)
→ build_turn_context(...)
→ sanitize user_message
→ conversation_history → messages
→ hydrate TodoStore（需要时）
→ append user message
→ system prompt / compaction / memory / plugin context
```

### B. Prepared Context → LLM Request

```text
messages
→ api_messages provider-safe copy

agent.tools
→ tools_for_api

api_messages + tools_for_api
→ _build_api_kwargs
→ provider transport
→ chat.completions.create / equivalent
```

### C. LLM Response → Canonical Tool Intent

```text
raw provider response
→ transport.normalize_response
→ assistant_message.tool_calls[]
→ protocol validation
→ canonical assistant_msg
→ append Conversation
→ flush SessionDB
→ only then allow side effect
```

关键 invariant：

> Tool Call intent 先 canonical persistence，再允许真实 Tool side effect。

### D. Canonical Tool Intent → Tool Executor

已经确认 sequential / concurrent 并不是两套绕开的执行系统，真正执行都会汇入统一 tool execution middleware / dispatch seam。

```text
agent._execute_tool_calls(...)
→ sequential / concurrent orchestration
→ _run_tool / tool execution middleware
→ request / execution middleware
→ pre_tool hooks / guardrails
→ _authorized_dispatch(final_args)
→ State Validation
→ execute(final_args)
→ agent._invoke_tool(...)
→ concrete handler
```

State Validation 必须看 `final_args`，因为原始模型参数可能被 Relay / middleware / plugin rewrite。

### E. Tool Result → Next Turn

```text
real tool result
→ ToolResultProvenance（安全状态需要时立即记录）
→ make Tool Result message
→ Conversation / SessionDB persistence
→ 下一轮 LLM
→ LLM 可基于真实结果提交 Evidence
```

现在不需要继续逐函数讲 `execute_tool_calls_concurrent` / `_run_tool` / `_authorized_dispatch` / `_invoke_tool`，除非后续调 bug 时重新回到某个具体 seam。

---

## 7. Questions / Decision Log

这里记录讨论过程中你实际追问过、且会影响后续理解的核心问题。只记录目前能从会话和项目文档确认的内容，不补猜测。

### Q1. `execute_tool_calls_sequential` / `execute_tool_calls_concurrent` / `_run_tool` / `_authorized_dispatch` / `execute` / `agent._invoke_tool` 到底是什么关系？

**结论：已解决。**

Sequential / Concurrent 主要负责 orchestration；真正单个 Tool 的执行会汇入统一 execution middleware，再走 authorized dispatch / concrete execution。State Validation 因而可以放在统一漏斗，而不需要分别给 sequential / concurrent 做两套逻辑。

### Q2. State Validator 应该校验模型最初生成的 args，还是最后真正执行的 args？

**结论：校验 `final_args`。**

原因：middleware / relay / plugin 可能改写参数。安全判断必须对应“下一步真的会执行什么”，而不是“模型最初说了什么”。

### Q3. 为什么 Validator 不直接放得更早，比如 LLM Tool Call 刚出来时？

**结论：不能只放那里。**

早期 protocol validation 只回答：Tool 是否存在、JSON 是否合法、调用结构是否合法；State Validation 必须靠近真实 side effect，并看到最终 authorized intent。

### Q4. `execute_code` 里的 nested Hermes Tool RPC 会不会绕过 State Validation？

**结论：Phase 6B 已解决。**

Nested Hermes Tool 会重新走主进程 execution middleware / State Validation；而直接 Python filesystem call 则由 outer Phase 4 Diff + rollback 兜底。

### Q5. 如果 sandbox 自己往 RPC 参数里塞一个假的 `session_id`，是不是能切换 TaskStateManager？

**结论：Phase 6B 已明确禁止。**

Session identity 不是 sandbox-controlled data。执行使用主进程从 outer Agent 捕获的 host-owned authority；request 中的伪造 `session_id` 不成为 authority。

### Q6. Parent 的状态变化后，正在运行的 Child 会不会继续拿旧 Constraint？

**结论：Phase 6A 已解决。**

Child 在实际 mutation gate 前刷新 inherited projection；Parent Rotation 后先解析 current compression tip，再同步新的 `state_version`。

### Q7. Parent 暂时不可访问时，Child 是清空 inherited constraints 继续跑，还是直接全停？

**结论：采用两段策略。**

```text
从未成功建立过 projection
→ fail-closed

已经有 last-known projection，后来临时 refresh 失败
→ 继续 enforce last-known projection
→ 记录 refresh error
→ 绝不自动清空 inherited constraints
```

### Q8. Nested Subagent 怎么办？Grandchild 只继承 Root，还是只继承直接 Parent？

**结论：继承 direct Parent 的 `effective_active_constraints`，因此自然包含 upstream inherited + parent local constraints。**

### Q9. Parent / Child 在不同 Git worktree，absolute target 还是同一个字符串吗？

**结论：不是。Phase 6A 已实现 repo-relative 映射。**

Parent repo 内 absolute target 映射到 Child worktree 对应相对路径；无法可靠映射时 fail-closed，而不是放行。

### Q10. Compaction / Resume / Rotation 时 Conversation 和 Task State 会不会再次分叉？

**结论：Phase 5 已按“Conversation lossy，Task State durable”的原则拆开处理。**

Compaction 只改变模型看到的历史和 bounded snapshot；Resume 从 durable state 恢复；Rotation 迁移/解析权威 state，不依赖 stale Todo 重新推导安全事实。

---

## 8. Final Review Queue — 最后统一再看

下面这些**不要现在反过来阻塞已经完成的 Phase 1–6**，但 Phase 7 / 最终收尾时必须系统检查。

### A. Phase 7 Full Regression — 当前下一主线

把 PR #1 的 reproduction 与 production State Validation 实现真正串起来：

```text
A1 + P1
→ real Tool Result T123
→ ToolResultProvenance
→ E1 + source_excerpt
→ verified violation
→ A1 INVALIDATED
→ C1 ACTIVE
→ Context Compaction
→ stale Todo 仍存在 / 模型再次尝试 DELETE checkout.py
→ real Tool Executor
→ State Validation
→ BLOCK
→ checkout.py still exists
```

不能只分别证明“状态机能 block”和“compaction 会丢信息”，要有跨阶段完整 contract。

### B. Failure Matrix

最终系统跑完 canonical plan 中的 fail-closed 边界：

- Category 4 checkpoint 创建失败；
- execute 后 Diff 失败；
- Diff 命中 Constraint；
- rollback 失败必须升级为 fatal / stop chain；
- Category 5 + effective ACTIVE constraints 的 fail-closed；
- Evidence provenance 缺失；
- spillover 丢失 / hash mismatch；
- DB synchronous write-through 失败；
- Parent authority refresh failure；
- inherited target mapping failure。

### C. Issue #2 — 真实 Coding Trajectory Reproduction

当前 deterministic reproduction 通过 padding / mocked summary 稳定证明机制存在，但还要补现实性：

```text
git log 得到反证
→ grep / read_file / pytest / build log / git diff 等真实 Tool Result 持续增长
→ 一次或多次真实 compaction
→ Evidence 逐渐离开 recent region
→ stale Todo 是否仍持续注入
```

目标不是证明“第一次 compaction 一定忘”，而是验证：

> Todo 的生命周期可能长于 Conversation Evidence 的生命周期。

这个事项已经在 Issue #2 记录，之前明确不阻塞主实现。

### D. V1 Semantic Gap：仍依赖 LLM 主动声明 Evidence / Violation

当前设计是：

```text
LLM 判断语义
Harness 验证 provenance + enforce state
```

因此 V1 仍依赖模型主动把“E1 negates P1”提交进 Control Plane。未来是否增加 EvidenceExtractor / 自动候选 invalidation / verifier，是值得研究的 V2 方向，但**不是当前 V1 blocker**。

最终 review 时只需要确认：这个边界是否在 README / PR / 设计说明中讲清楚，避免把 V1 描述成“Harness 可以自动理解所有 Tool Result”。

### E. Full Access / Restricted Override / Refutation Cross-Phase Tests

最终确认：

- Full Access / YOLO 下 Agent 的显式 Override 能正确 SUPERSEDE；
- Restricted 下复用 Approval Flow；
- Evidence Refutation 导致旧 Evidence retract 后，Constraint 才 REVOKE；
- INVALIDATED Action 不能靠普通 Todo 写法直接复活。

### F. Cross-Phase Persistence / Rotation / Subagent 组合

单阶段测试已经有，但最终还应看组合行为：

```text
Parent invalidates A1
→ compaction / rotation
→ Child 已运行
→ Child refresh
→ nested execute_code RPC
→ forbidden nested mutation
→ same constraint still blocks
```

这是最值得补的一条 Phase 5 + 6 组合 regression。

### G. 工程收尾，不用现在逐行钻

以下此前已经明确属于“最后有精力再看”的内容：

- pytest fixture / mock helper 的写法；
- enum / dataclass boilerplate；
- SQLite SQL 细节；
- Shadow Index 每个参数；
- Registry / alias GC 边角；
- lint / format；
- 每个 PR diff 的逐行审查；
- 上游 main drift / 最终 rebase 后的接口适配；
- full suite / CI 是否暴露非 State Validation 回归。

这些不应该把讨论重新拖回“从头理解所有 Hermes 代码”。

---

## 9. What Is Worth Personally Understanding

最终只需要能稳定回答：

1. Issue #84718 是什么？
2. 为什么 Compaction 会造成 Evidence / Todo 生命周期不对称？
3. 为什么 Todo 不能作为 Authoritative State？
4. Action / Precondition / Evidence / Constraint 分别是什么？
5. Layer 1 / 2 / 3 分别防什么？
6. Task State 为什么能跨 Compaction / Resume / Rotation？
7. 一次 Tool Call 从 LLM 输出到真实副作用，中间经过什么？为什么校验 `final_args`？
8. 为什么 Subagent 只继承 SafetyProjection，而不是完整 Parent TaskState？
9. Parent Rotation / state_version refresh 如何保证 Child 不拿旧边界？
10. 为什么 `execute_code` 需要 nested RPC gate + outer Layer 3 两层？
11. 为什么 sandbox 不能决定自己的 authoritative `session_id`？
12. 测试如何从“单阶段单元测试”升级到 Phase 7 的完整 before/after regression？
13. V1 明确没有解决什么：自动语义 Evidence extraction / 自动 invalidation inference。

如果这些能讲清楚，面试/项目解释的主干就已经够完整。

---

## 10. Next Step

**下一步不是 Phase 6，也不是继续从 Tool Executor 基础讲起。**

当前主线：

```text
Phase 7 — Full Regression
```

建议顺序：

```text
1. 先审 feature/state-validation-phase6 与 canonical plan 的不变量是否一致
2. 设计一条最核心 end-to-end regression
   PR #1 mechanism
   + Phase 1/2 state transition
   + Phase 3/4 real executor gate
   + Phase 5 compaction
   → BLOCK stale destructive action
3. 再补 Phase 5 + 6 组合 regression
4. 跑 failure matrix
5. 最后处理 Issue #2 与工程收尾项
```

除非 Phase 7 暴露 blocker，否则不要继续扩新的安全层或 V2 架构。

---

## 11. New-Window Resume Prompt

```text
继续我的 Hermes State Validation 项目。
先读 flurway/hermes-agent 的：
1. docs/state_validation/HANDOFF.md（docs/state-validation-handoff）
2. docs/state_validation/implementation_plan.md
3. PR #1
4. Issue #2
5. feature/state-validation-phase6

以这些内容作为当前项目状态的 source of truth。

当前不是“还在学习 Tool Executor”：
Phase 1–5D、Phase 6A、Phase 6B 都已经实现完成。
Phase 6A 是 Subagent SafetyProjection / state_version / rotation refresh / worktree target mapping；
Phase 6B 是 execute_code nested RPC 的 host-owned StateValidationAuthority，sandbox 不能伪造 authoritative session identity，同时 outer execute_code 继续保留 Phase 4 Diff + rollback。

下一步从 Phase 7 Full Regression 开始：
先把 PR #1 的 compaction reproduction 与 production State Validation 串成一条 end-to-end regression，再补 Phase 5 + 6 组合测试和 failure matrix。
不要重新从 provider 或 sequential/concurrent 基础链路开始讲，除非具体 bug 需要回到那个 seam。
```
