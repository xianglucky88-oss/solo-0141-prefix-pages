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

### 温度采样与精确投机核验

不传 `temperature` 时，调度器保持原有确定性贪心核验（上面的五个 `decode` 工作流不变）。传入正的 `temperature` 与整数 `seed` 后，目标位置按 `softmax(target_logits / temperature)` 采样，并由标准投机核验内核交付：

```python
scheduler.submit("sampled", target, (0, 1, 2), max_new_tokens=12,
                 eos=5, draft=draft, temperature=0.8, seed=20261209)
while scheduler.status("sampled").state == "ready":
    for event in scheduler.tick(token_budget=2):
        print(event.offset, event.span.tokens, event.span.accepted, event.span.rejected)
status = scheduler.collect("sampled")
```

- 一次核验可交付多个被目标承认的草稿词元；首处分歧时只发布“已接受草稿前缀 + 一个残差纠正词元”，失效草稿尾段绝不写入历史。
- 接受率 `min(1, p(d)/q(d))` 与纠正分布 `max(0, p-q)` 对任意草稿分布成立；贪心多词草稿对应退化分布 `q=δ_d`，草稿对部分目标词元零概率也不会除零。
- 输出序列与停止位置的联合分布等价于从已生成前缀按目标温度分布逐步自回归采样；`python3 -B -m scripts.verify sampling` 用独立枚举参考逐序列比对，最大绝对误差约 `3e-16`（阈值 `1e-10`）。
- 随机数由 `(seed, 绝对生成步, 通道)` 的确定性 splitmix64 流派生，因此同一请求种子下，请求交错、暂停恢复以及每次 `tick` 预算变化只改变分批方式，不改变逐词结果；`python3 -B -m scripts.verify replay` 重放完整脚本并核验预算上限、EOS 仅交付一次且终止。
- 也可使用一次性入口 `prefixpages.sample_request(engine, scope, prompt, max_new_tokens=..., temperature=..., seed=..., eos=..., draft=...)`，或 `SamplingConfig(temperature=..., seed=..., draft_temperature=...)` 经 `submit(..., sampling=config)` 传入；`temperature=0` 等价于贪心。
- 需要非退化草稿分布时设置 `draft_temperature`：草稿词元按草稿温度分布逐位采样，完整 `q` 向量进入通用接受/残差公式。
