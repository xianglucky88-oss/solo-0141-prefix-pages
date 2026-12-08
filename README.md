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

### 可重放的词表分片概率采样

`prefixpages.sampling` 提供完整词表参考路径：先按 `prompt + 已发布 token` 的计数扣除逐次出现的 `frequency_penalty`（以及可选的一次 `presence_penalty`），再除以调用方温度并做稳定 softmax。排序固定为权重降序、权重相同时全局编号升序；`top_p` 取达到全词表概率质量的最短前缀。种子抽取值使用 `random.Random(seed).random()`，累计区间按左闭右开搜索，累计端点恰等于抽取值时进入下一段。

```python
from prefixpages import SamplingConfig, SamplingCoordinator, VocabShard, reference_sample

scores = [float(i % 17) / 17 for i in range(1024)]
shards = [
    VocabShard(worker_id, tuple(range(start, start + 256)), scores)
    for worker_id, start in enumerate((0, 256, 512, 768))
]
coordinator = SamplingCoordinator(shards, vocab_size=1024)
result = coordinator.sample(
    prompt=(1, 2, 3),
    published=(10, 20),
    temperature=0.8,
    top_p=0.9,
    frequency_penalty=0.1,
    seed=20261208,
)
reference = reference_sample(
    scores,
    prompt=(1, 2, 3),
    published=(10, 20),
    temperature=0.8,
    top_p=0.9,
    frequency_penalty=0.1,
    seed=20261208,
)
assert result.token == reference.token
```

分片可以是连续区间，也可以是非连续全局编号；协调端用摘要归约全局最大值和指数和，再以每分片一个堆头的流式合并做两遍选择：第一遍确定最短质量前缀及其总质量，第二遍用同一个抽取值定位 token。协调端不驻留完整词表，峰值只保留少量堆头和当前记录。1024 词表由四端均分时，前缀不超过三项的步骤实测每步收到至多 12 条逐词元记录（契约上限 32 条），峰值分数/权重条目远小于 1024；即使 `top_p=0.999` 覆盖约 700 项，协调端峰值驻留仍为 4 条记录。

多会话可使用 `DistributedGenerationCoordinator` 轮转交错；每个会话维护独立种子 RNG、可见历史和 EOS/配额终态。乱序的分片回复按全局 `(权重, 编号)` 归并，暂停后恢复不消耗或改变规范序列，EOS 只追加并交付一次。

```bash
python3 -m compileall -q prefixpages scripts
python3 -B -m scripts.verify_sampling
```

该检查覆盖边界等值、惩罚计数、64 组随机配置与连续/非连续四分片的参考一致性、32 条记录与 `<1024` 驻留约束，以及 EOS、暂停续取、交错和重放序列。
