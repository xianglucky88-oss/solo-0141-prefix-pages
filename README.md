# Prefix Pages

推理前缀缓存与分页 KV。供推理运行时工程师检查共享上下文、适配器隔离和驻留预算。内置小型单层注意力模型，输出为最后位置的完整词表 logits。

## 构建与样例

使用 Linux 和 Python 3.11.2。库只依赖 Python 标准库，从仓库根目录可直接导入 `prefixpages`。

```bash
python3 --version
python3 -m compileall -q prefixpages scripts
python3 -B -m scripts.verify
```

容器构建会确认 Python 补丁版本并编译字节码。容器默认执行五个可重放的工作流并输出 JSON。

```bash
docker build -t prefix-pages .
docker run --rm --network none prefix-pages
```

## 嵌入 Python 程序

```python
from prefixpages import PrefixEngine, Scope
from prefixpages.fixtures import small_model

engine = PrefixEngine(block_size=2, capacity_pages=8)
scope = Scope('reference')
engine.register(scope, small_model())
engine.run(scope, (0, 1, 2, 3, 4))
request = (0, 1, 2, 5, 4)
result = engine.run(scope, request)
print(result.stats)
assert result.logits == engine.cold(scope, request)
```

## 工作流

| 入口 | 结果 | 边界 |
| --- | --- | --- |
| `PrefixEngine.run` | 共有 token 前缀少算且输出与冷路径一致 | 分叉末块在分歧位置重新计算 |
| `PrefixEngine.register` | 不同身份进入独立索引且执行各自参数 | 已登记作用域更换参数时拒绝覆盖 |
| `PrefixEngine.run` | 淘汰后块数在预算内且冷前缀可重算 | 占用全额度时返回可重试错误并释放临时租约 |
| `PrefixEngine.reserve` | 热路径持有的键值页在其他请求分配时保持有效 | 关闭租约后拒绝访问并释放引用 |
| `PrefixEngine.run` | 尾部只参与当前请求且长短请求均保留结果 | 非法 token 和空输入在计算前拒绝 |

`python3 -B -m scripts.verify <workflow>` 可独立运行一个工作流。完整接口、数据契约和验证边界见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。独立测试套件暂缓，仓库提供生产接口的有界工作流检查。

### 受限的推理解码调度

```python
from prefixpages import DecodeScheduler, PrefixEngine, Scope
from prefixpages.fixtures import small_model

engine = PrefixEngine(block_size=2, capacity_pages=16)
target, draft = Scope("target"), Scope("draft")
engine.register(target, small_model())
engine.register(draft, small_model(adapter_strength=0.05))
scheduler = DecodeScheduler(engine, max_context=64, max_requests=4, max_span=4)
scheduler.submit("request-1", target, (0, 1, 2), max_new_tokens=4, draft=draft)
while scheduler.status("request-1").state == "ready":
    for event in scheduler.tick(token_budget=2):
        print(event.request_id, event.offset, event.span.tokens)
status = scheduler.collect("request-1")
```

目标模型以一次前缀轨迹核对草稿跨度。首个分歧位置以目标 token 纠正，从该位置停止验证后缀。每次 `tick` 在就绪队列间轮转，预算按发出的目标位置扣除。暂停保留已生成上下文，取消后可回收会话。页全部被租约固定时可冷算。

### 带截止承诺的轮次调度

`DeadlineScheduler` 面向“调用方公布逐轮计算额度、请求在轮之间到达”的场景。`round_budgets` 接受固定整数、1-based 序列、`{轮次: 额度}` 映射或 `round -> budget` 回调；`deadline` 是绝对轮次。准入用 EDF 回放所有在途请求在 `max_new_tokens` 全部跑满、无 EOS 提前结束时的最坏工作包，并按冷路径计费单位检查逐轮容量。

```python
from prefixpages import DeadlineScheduler, PrefixEngine, Scope
from prefixpages.fixtures import small_model

engine = PrefixEngine(block_size=2, capacity_pages=16)
target = Scope("target")
engine.register(target, small_model())

scheduler = DeadlineScheduler(
    engine,
    round_budgets=(2, 2, 2, 2),  # 第 1..4 轮各自的计算额度
    max_context=64,
    max_requests=4,
)
decision = scheduler.submit(
    "cross-round", target, (0, 1, 2),
    max_new_tokens=2,
    deadline=4,
)
assert decision.accepted, decision.reason

for _ in range(4):
    report = scheduler.run_round()
    assert report.used <= report.budget

status = scheduler.status("cross-round")
print(status.tokens, decision.plan)
```

目标路径按“一个 KV 计算 + 一次目标评分 = 2 个计费单位”记账；已驻留的完整前缀页通过 `PrefixEngine.reusable_tokens`/`pin_reusable_prefix` 抵扣，缺失提示 KV 可逐 token 跨轮推进。每个 `RoundReport` 同时返回 `prefill` 与 `target` 事件，轮次实际计费不会超过公布额度。准入被拒时返回 `AdmissionDecision(accepted=False)`，不创建会话，也不改变已有承诺；`cancel`、EOS 或生成上限提前终止后，该会话的剩余工作立即从后续准入计算中移除。

若提交 `draft=`，截止调度器使用宽度为 1 的目标验证事件；其保守准入成本按草稿与目标两条轨迹的全冷上下文上界计算，实际费用取自 `DecodeSpan.charge`。原有多位置推测调度仍由 `DecodeScheduler` 提供；`DecodeSpan.charge` 现在逐次记录草稿、目标轨迹的 KV 与评分操作，首处分歧后被废弃的草稿和验证计算也计入账单。运行 `python3 -B -m scripts.verify deadline` 可检查跨轮交付、拒单隔离、取消释放、EOS 释放和推测计费。
