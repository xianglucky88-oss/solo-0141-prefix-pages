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
| `DecodeScheduler.claim` | 生成期间按序领取已完成记录且与整段一致 | 无映射或稀疏映射的请求在提交与领取时拒绝 |
| `ArrayExtractor.feed` | 任意分块的交付内容、顺序与最终状态同整段 | 非法结构、截断与超限可区分 |
| `DecodeScheduler.claim` | 待领达上限的请求暂停、领取后恢复且他请求继续 | 取消等待中的请求可收取且记录仍可领取 |
| `DecodeScheduler.tick` | 记录超字节上限即终止该请求且他请求继续 | 超限与截断、正常结束状态可区分 |
| `DecodeScheduler.record_status` | 数组未闭合结束标记截断且已交付记录可领取 | 截断与正常结束可区分 |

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

### 生成期间领取 JSON 数组记录

```python
mapping = {0: b'{"id": 3}]', 1: b'', 2: b'[{"id": 1}, {"id": 2}, ', 3: b'', 4: b'', 5: b''}
scheduler.submit("json", target, (4, 5), max_new_tokens=4, eos=0,
                 token_bytes=mapping, max_record_bytes=1024, max_unclaimed=2)
for event in scheduler.tick(1):
    print(event.request_id, event.state)
for record in scheduler.claim("json"):
    print(record.index, record.raw, record.value)
print(scheduler.record_status("json").state)
```

按请求提交词元字节映射后，已生成 token 的字节即时送入该请求的 JSON 数组提取器，数组中已完成的记录在生成期间即可按序领取。同一 UTF-8 文本即使分块落在字符、转义或记录中途，交付的内容、顺序与最终状态与整段一次到达一致。`max_record_bytes` 限制单条记录字节数，`max_unclaimed` 限制未领取记录数量：待领达到上限时该请求暂停生成（状态为 `blocked`），领走后恢复，其他请求不受影响。`record_status` 的最终状态区分 `ok`（正常结束）、`truncated`（输入截断）、`overflow`（记录超长）与 `invalid`（非法结构）。
