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

### 绝对位置滑动窗口

除完整前缀模式外，引擎提供绝对位置不变的滑动窗口推理：每次只对当前词元及最近 `window` 个绝对位置（含当前位置）做因果注意力。位置编码始终使用请求中的绝对索引，因此同一模型与适配作用域内，不同请求只要在相同绝对位置携带相同词元且对应 KV 页仍驻留，就按位置计为命中（`stats.reused_tokens`），且这些位置不再投影（`stats.projected_tokens` 不增加）。窗口页与前缀页共用受 `capacity_pages` 约束的分页竞技场与 LRU；切换 `Scope`（模型名/适配名或权重身份）后旧作用域的键值不会成为新作用域的命中。窗口跨页、工作集超过驻留预算时，未驻留位置按请求即时投影，结果仍与窗口冷参考逐分量一致。

```python
from prefixpages import PrefixEngine, Scope
from prefixpages.fixtures import small_model

engine = PrefixEngine(block_size=2, capacity_pages=8)
scope = Scope('reference')
engine.register(scope, small_model())

prompt = (0, 1, 2, 3, 4, 5)
first = engine.run_window(scope, prompt, window=4)
assert first.logits == engine.cold_window(scope, prompt, window=4)

# 早先分歧 (位置 0,1) 不影响窗口内 (位置 2..5) 的绝对位置复用
twin = (5, 0, 2, 3, 4, 5)
shared = engine.run_window(scope, twin, window=4)
assert shared.stats.reused_tokens == 4
assert shared.stats.projected_tokens == 0
assert shared.logits == engine.cold_window(scope, twin, window=4)
```

`window` 也可以作为关键字传给 `engine.run(scope, tokens, window=4)` 或 `engine.cold(...)`；构造引擎时传入 `window_size`（或 `window`）可设置默认窗口宽度。`python3 -B -m scripts.verify window` 运行覆盖复用、作用域隔离、两页预算跨页、逐词追加与顺序/交错不变性的工作流。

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
