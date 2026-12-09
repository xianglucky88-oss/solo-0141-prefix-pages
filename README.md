# Prefix Pages

推理前缀缓存与分页 KV。供推理运行时工程师检查共享上下文、适配器隔离和驻留预算。内置小型单层注意力模型，输出为最后位置的完整词表 logits。

## 连续提示槽校准与部署

在同一个 `Model` 基座上，可为不同输出偏好校准一组固定键的连续向量（虚拟槽）。校准只依赖标准库；槽值通过现有 `query/key/value` 投影、因果注意力和词表输出参与计算，普通词元仍使用原绝对位置。

### 离线请求

```json
{
  "adapter_id": "style-prefer-3",
  "base_name": "small-base",
  "slots": [{"key": "tone"}, {"key": "safety"}],
  "conditions": [
    {
      "label": "prefer-3-over-4",
      "prompt": [0, 1, 2],
      "pair": [3, 4],
      "lower_bound": 0.1
    },
    {
      "label": "protect-second-prompt",
      "prompt": [0, 1, 4, 3],
      "pair": [2, 5],
      "max_change": 0.25
    }
  ],
  "norm_budget": 20.0,
  "encoding": "raw",
  "random_starts": 16,
  "max_kkt_solves": 240
}
```

- `lower_bound` 条件要求 `logits[pair[0]] - logits[pair[1]] >= lower_bound`。
- `max_change` 保护条件要求 `|(adapted_pair_gap - base_pair_gap)| <= max_change`。
- `norm_budget` 是所有槽向量拼接后的总欧氏范数上限；省略表示不设预算。
- 成功时返回全部条件成立的最小总范数解；超预算返回 `over_budget`，找不到可行解返回 `infeasible`，两种情况均不写制品。

也可以直接使用 Python API：

```python
from prefixpages import Scope, PrefixEngine
from prefixpages.continuous import CalibrationSpec, CalibrationCondition, SlotSpec, calibrate, load_adapter

model = small_model()
spec = CalibrationSpec(
    slots=(SlotSpec("tone"), SlotSpec("safety")),
    conditions=(
        CalibrationCondition((0, 1, 2), (3, 4), "margin", 0.1),
        CalibrationCondition((0, 1, 4, 3), (2, 5), "protection", 0.25),
    ),
    norm_budget=20.0,
)
report = calibrate(model, spec)
assert report.publishable, report.reason
report.write_artifact("build/style-adapter.json")
```

### 命令行

先导出本地基座（也可直接在 Python 中传入 `Model`）：

```bash
python3 -B -m prefixpages.calibration export-base \
  --base-fixture small --name small-base --output build/base.json

python3 -B -m prefixpages.calibration calibrate \
  --request calibration.json --base-model build/base.json \
  --output build/style-adapter.json --report build/report.json
```

校准命令在不可发布时输出结构化报告并以退出码 `2` 结束；请求或基座错误以退出码 `3` 结束。

### 部署

部署时只需要适配器制品和本地基座：

```python
from prefixpages import PrefixEngine, Scope
from prefixpages.continuous import load_adapter, AdaptedRuntime

engine = PrefixEngine(block_size=2, capacity_pages=16)
base_scope = Scope("small-base")
engine.register(base_scope, model)

adapter = load_adapter("build/style-adapter.json", model)  # 校验精确权重身份
runtime = AdaptedRuntime(engine, adapter, Scope("style-prefer-3"))

result = runtime.run((0, 1, 2, 5, 4))
reference = adapter.logits((0, 1, 2, 5, 4))
assert result.logits == reference or all(abs(a - b) <= 1e-12 for a, b in zip(result.logits, reference))
```

制品记录基座的完整规范权重 SHA-256、词表/宽度形状、固定槽顺序和校准元数据。名称和形状相同但权重不同的基座会抛出 `BaseIdentityMismatch`。适配器作用域可直接通过 `engine.register_adapter(scope, adapter)` 绑定到 `PrefixEngine`；缓存仍按作用域和基座身份隔离，普通完整页可在同一基座的不同适配器调用间安全复用。槽条目作为注意力前缀加入，不改变普通 token 的位置编号；基座/适配交错、前缀复用、跨页追加和冷路径的分数在 `1e-8` 容差内一致，唯一 `argmax` 一致。

专用有界检查：

```bash
python3 -B -m scripts.verify_adapter
python3 -B -m scripts.verify adapter   # 已集成到统一 verify 工作流
```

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
