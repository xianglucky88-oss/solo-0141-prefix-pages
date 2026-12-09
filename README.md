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

### 投影权重分端部署

现场设备放不下同一模型的完整投影权重时，可把每个投影矩阵按输出行切分，各计算端（`ComputeEndpoint`）在装载与服务期间只持有分给自己的 `ProjectionShard`。编排端把各端的部分投影按规范行序拼回，再执行与完整部署相同的因果注意力；每个词表分数都由持有对应行的端点用同一套 `fsum` 点积算出，因此成功请求在每个生成位置的词表分数与完整部署逐项一致（观测最大绝对误差为 `0.0`，远低于 `1e-9`）。

```python
from prefixpages import ComputeFleet, DeploymentUnavailable
from prefixpages.cold import evaluate
from prefixpages.fixtures import small_model

model = small_model()
fleet = ComputeFleet()
fleet.add_device('edge-0')
fleet.add_device('edge-1')
fleet.add_device('edge-2')   # 迁移用的空闲设备
deployment = fleet.deploy('split-model', model, ('edge-0', 'edge-1'),
                          block_size=2, capacity_pages=16)

result = deployment.run((0, 1, 2, 3, 4))   # 长短提示同一入口
print(result.logits, result.stats)
generated = deployment.generate((0, 1, 2), max_new_tokens=6)  # 后续逐词推理，含每位置 logits

# 热门前缀已缓存后，把 edge-1 的分片迁到 edge-2；缓存页与模型身份不变
hot = deployment.run((0, 1, 2, 3, 4))
fleet.migrate('split-model', 'edge-1', 'edge-2')
again = deployment.run((0, 1, 2, 3, 4))
assert again.stats.projected_tokens == hot.stats.projected_tokens  # 1 == 1

# 任一依赖端离线：部署明确报告暂不可用；放在其他设备上的部署照常交付
fleet.add_device('other-0')
fleet.add_device('other-1')
other = fleet.deploy('other-model', model, ('other-0', 'other-1'))
fleet.offline('edge-0')
try:
    deployment.run((0, 1, 2))
except DeploymentUnavailable as exc:
    print(exc.offline_endpoints)   # ('edge-0',)
assert other.run((0, 1, 2)).logits == evaluate(model, (0, 1, 2))
```

不使用集群时也可直接 `deploy_split(model, devices=2)` 或 `SplitProjectionEngine(model, 2)`。`SplitPrefixEngine` 提供与 `PrefixEngine` 相同的 `check_request`/`greedy_trace` 表面，可直接交给 `DecodeScheduler` 跑草稿验证与纠错。有界检查覆盖分片持有审计、1/2/3 端与多种长度、逐生成位置 `1e-9` 核对、迁移前后 `projected_tokens` 一致、离线报错与其他部署可用：

```bash
python3 -B -m scripts.verify split
python3 -B -m scripts.verify_split
```
