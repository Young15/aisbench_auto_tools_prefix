# aisbench_auto_tools_prefix

# 最新更新（2026/8/14）
1、并发获取vllm metrics信息
2、优化prefix cache命中率计算和日志存储
3、优化前缀数据集测试逻辑

# 适用场景

1、模型性能测试

2、prefix cache性能测试

3、指定gsm8k格式数据集的性能测试，如medium2

4、指定gsm8k格式数据集的精度测试

5、利用本工具生成数据集

6、[多轮对话性能测试](#多轮对话性能测试)，可生成会话、回放自有对话或预热首轮公共前缀

# 使用方法

进入带[aisbench](https://github.com/AISBench/benchmark)的环境，下载本工具（mindie/vllm镜像均已打包aisbench） -> 修改本工具的config.py -> 运行python命令

## 一、修改config.py

**注：脚本会自动生成数据集，需先创建存放生成数据集的文件夹，eg：mkdir /mnt/path_to_store_dataset**

```
# 数据集文件夹路径，需可访问(请使用绝对路径)
DATASET_PATH = "/home/dataset"

# aisbench 工作路径, 为 git clone aisbench 后得到的 benchmark 目录的绝对路径
# 可通过命令 `pip show ais-bench-benchmark` 查询location
WORK_PATH = "/home/benchmark"

# 服务化配置的模型名称
MODEL_NAME = "ds"
# 模型权重路径, 用于读取 tokenizer
MODEL_PATH = "/home/weights/model_weights"
# 请求目的 IP
HOST_IP = "141.xx.xx.xx"
# 请求目的端口
HOST_PORT = "8004"

# 鉴权信息
API_KEY = ""

# 如果使用稳态测试请将该字段设置为 "stable_stage"
DEFAULT_PERFORMANCE_TEST = "default_perf"

# aisbench输出日志保存路径
OUTPUT_DIR = "./outputs/default"

# 各节点信息，格式为 ["{ip}:{port}"]
# 用于查询vllm metrics计算各个dp域的prefix cache命中率，不配置默认为HOST_IP:HOST_PORT
# PD分离场景请填写各个P节点的IP和对应dp域的port
# POD_INFO = ["141.xx.xx.11:8000","141.xx.xx.12:8000"]
POD_INFO = []
```

缓存计数按 `MODEL_NAME` 精确匹配 `/metrics` 中的 `model_name` 标签；两者应保持一致。
每个节点的一次采样只发送一次请求，同时读取 normal/external 的 queries 和 hits。
缺失的指标保持空值，由现有命中率统计跳过，不会补成零命中。
单独调用 `get_prefix_queries_total` 或 `get_prefix_hits_total` 时仍可省略模型名，
但仅接受单模型响应；多模型响应需显式传入 `model_name`。

## 二、参数详解

`python3 aisbench_test.py --help`可查看所有参数

| 参数名| type |释义 |
| --- | --- | --- |
| --input_len | int|输入长度|
| --output_len | int|输出长度 |
| --data_num | int | 数据集条数 |
| --concurrency | int |系统最大并发数 |
| --request_rate | float |请求频率，默认0  |
| --test_type | str |text or stream，测试流式or非流式，默认流式即stream |
| --dataset | str | 单轮使用 GSM8K。多轮支持 MTBench、ShareGPT 和纯文本 messages |
| --repeat | int | 单条命令的测试次数，默认值1，注：数据采集功能只能采集最后一次测试数据 |
| --enable_think | bool | 默认显式设置 `enable_thinking=False`。添加该参数后传入 True，需模型模板支持 |
| --test_accuracy | bool | 测试精度，仅支持gsm8k数据集，默认值false |
| --npu_num | int | npu卡数，用于计算单卡吞吐，默认值1 |
| --dataset_type| str | normal、prefix_cache 或 multiturn，默认 normal |
| --turns | int | 生成的每个会话轮数，至少 2。指定后开启多轮，multiturn 默认 3 轮 |
| --turn_input_len | int | 多轮中第二轮起每轮新增用户正文的目标 token 数，默认等于 input_len |
| --strict_token_length | bool | 多轮 every 模式按完整 prompt 控制长度，并核验服务端 token 数和逐轮历史 ID。默认关闭 |
| --history_mode | str | `text`（默认）回填回答文本，`token_ids` 回填原始 ID 并自动启用严格校验 |
| --turn_interval | float | 同一会话两轮之间额外等待的秒数，默认 0。支持小数，例如 0.5 |
| --infer_mode | str | 多轮推理模式，支持 every（默认）、every_with_gt 和 last |
| --prefix_num | int | 前缀个数，默认值1 |
| --repeat_rate| str | 数据集前缀重复率，默认值0.5，支持格式：百分比如 "50%" 或小数如 "0.5" |
| --prefix_test| bool | 是否在全量数据集测试前，先测试一遍前缀，默认值false|
| --prefix_metrics | bool | 开启命中率统计，不触发预热。多轮测试和带预热的单轮前缀测试默认开启 |
| --no_prefix_metrics | bool | 关闭命中率统计，跳过对 /metrics 的请求，保留已配置的预热 |
| --seed| int | 随机种子，仅适用生成带前缀数据集，不同seed生成的随机token不重复，默认值1 |
| --dp| int | dp域数量，默认值1 ，保证模型推理时前缀会预热到每个dp域上|
| --reverse_dataset | bool | 按 prefix_num 分块生成回文全量数据集，默认 false |
| --length_mean | int|输入长度均值|
| --length_std | int|输入长度标准差|
| --length_min | int|输入长度最小值|
| --length_max | int|输入长度最大值|
| --reset_corpus | bool | 压测前清理数据集已使用记录（picked_ids.txt），默认 false |

### 多轮对话性能测试

按上文配置 `config.py`。多轮路径使用 AISBench 的 `--config-dir` 和内置 `mtbench_gen`，无需改动 AISBench 安装目录。
已用 `ais-bench-benchmark==3.1.20260630` 验证。文本回填使用 `/v1/chat/completions`，原始 ID 回填使用 `/v1/completions`。支持 `--test_type stream` 和 `text`，不支持 `--test_accuracy`。
参见 [AISBench 多轮测评指南](https://ais-bench-benchmark.readthedocs.io/en/latest/advanced_tutorials/multiturn_benchmark.html)。

**生成 2 个会话，每个 3 轮。** 首问 2048 token，后续每轮新增 128 token，每轮最多生成 64 token。

```bash
python3 aisbench_test.py --dataset_type multiturn --data_num 2 --turns 3 \
    --input_len 2048 --turn_input_len 128 --output_len 64 --concurrency 2
```

| `--infer_mode` | 后续轮次的历史回答 | 上例预期请求数 |
| --- | --- | --- |
| `every` | 使用本次服务实际生成的回答，逐轮发送 | 6 |
| `every_with_gt` | 使用数据集预设回答，逐轮发送 | 6 |
| `last` | 携带全部预设历史，只发送最后一个问题 | 2 |

**轮间等待。** `--turn_interval 1` 表示上一轮响应结束后，下一轮请求额外等待 1 秒。3 轮会话共等待 2 次。各会话独立等待，首轮、末轮结束后、前缀预热和 `last` 模式均不等待。
等待时间计入整场耗时，会影响整体吞吐，不计入单次请求的 TTFT 和 E2EL。`aisbench_result.csv` 的 `turn_interval` 列记录配置生效的秒数。

例如，固定 3073 个输出 token 测试 Decode KV 的跨轮复用。将 `--turn_interval 1` 改为 `--turn_interval 0` 即可进行无等待对照。

```bash
python3 aisbench_test.py --dataset_type multiturn --data_num 1 --turns 3 \
    --input_len 4096 --turn_input_len 4095 --output_len 3073 \
    --concurrency 1 --request_rate 0 --test_type stream --infer_mode every \
    --history_mode token_ids --turn_interval 1
```

多轮测试默认在正式测试前后各采集一次 `/metrics`，控制台显示 **Prefix cache hit summary**。
直接运行上面的命令即可统计多轮历史复用，无需指定 `--prefix_test`。指定 `--repeat` 时，汇总覆盖全部重复执行。
若开启前缀预热，预热与正式测试各自采样、分别展示。只想预热时可同时指定 `--prefix_test --no_prefix_metrics`。

**逐轮缓存命中率。** 多轮正式测试默认还会在控制台、`aisbench.log` 和 `aisbench_all.log` 展示下表。示例为 2 个会话，每个会话 3 轮。

```text
Prefix cache hit summary by turn (API usage)
turn      valid/requests      hit_rate        cached/prompt tokens
1         2/2                 0.00%           0/64
2         2/2                 50.00%          96/192
3         2/2                 80.00%          256/320
```

- `turn` 从 1 开始。每轮合并所有会话和所有 `--repeat` 的同轮请求，不含预热。`last` 按各会话实际末轮编号归类。
- `valid/requests` 表示有有效计数的成功请求数与本轮实际记录数。命中率为有效请求的 `sum(cached_tokens) / sum(prompt_tokens)`。未上报、计数异常或失败的请求不参与分子和分母。整轮均无有效计数时显示 `N/A`。
- 请确认服务及中间代理返回 `usage.prompt_tokens_details.cached_tokens` 和 `usage.prompt_tokens`。vLLM 可在服务启动时设置 [`--enable-prompt-tokens-details`](https://docs.vllm.ai/en/stable/cli/serve/#--enable-prompt-tokens-details)。原始计数保存在 `mtbench_details.jsonl` 的 `extra_perf_data` 中。
- 逐轮表展示 API 上报的总缓存命中率。并发会话的不同轮次可能重叠，服务端 `/metrics` 的 HBM 和 External 计数仅在整场汇总中分开展示。`--no_prefix_metrics` 同时关闭两种统计。

会话内串行，`--concurrency` 控制并发会话数。`--repeat` 每次重跑整批会话。
生成的 JSONL 保存在 `DATASET_PATH`，具体文件见日志。合成预设回答使用 GSM8K 语料截取或填充，仅用于性能测试。
变长参数 `--length_*` 作用于首问。按固定长度估算，末轮含输出的正文预算约为
`input_len + (turns - 1) * turn_input_len + turns * output_len`，还需为聊天模板预留上下文空间。

#### 严格控制完整输入长度

以下命令发送 1 个会话，每轮新增 4096 个输入 token（含模板开销），每轮生成 4096 个 token。服务上下文需至少容纳 24576 个 token。

```bash
python3 aisbench_test.py --dataset_type multiturn --data_num 1 --turns 3 \
    --input_len 4096 --turn_input_len 4096 --output_len 4096 \
    --concurrency 1 --request_rate 0 --test_type stream --infer_mode every \
    --strict_token_length
```

| 轮次 | 服务端完整输入 | 输出 | 需与上一轮逐个匹配的历史 ID 数 |
| --- | ---: | ---: | ---: |
| 1 | 4096 | 4096 | 无历史 |
| 2 | 12288 | 4096 | 8192 |
| 3 | 20480 | 4096 | 16384 |

启用后，第 n 轮完整输入目标为 `input_len + (n - 1) * (turn_input_len + output_len)`。
发送前使用 `MODEL_PATH` 的 tokenizer 和聊天模板渲染完整历史，只截短或补齐当前用户正文。下一轮沿用实际发出的正文和服务返回的回答。
本地与服务端需使用相同的 tokenizer、模板和思考设置。若无法达到目标长度，工具停止该测试。

服务和中间代理需支持 [vLLM 的 return_token_ids](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/openai/chat_completion/protocol.py#L416-L424)，并透传 `usage`、`prompt_token_ids` 和 `choices[0].token_ids`。
工具同时核验服务端输入、输出计数与 ID 数量。第二轮起，逐个对比上一轮输入 ID 拼接生成 ID 与本轮输入前缀。文本回填后若分词变化，检查会报告首个差异位置（从 0 开始）。长度对齐本身不保证前缀一致或缓存命中。

控制台和日志搜索 `Strict token check`，逐请求结果见 `mtbench_details.jsonl` 中的 `extra_perf_data.strict_tokens`。
缺少原始 ID、计数不符、历史不一致或请求缺失时，脚本以非零状态退出，不把该批正式测试写入结果 CSV。
严格模式支持 stream 和 text，仅用于固定长度的 `every` 正式测试，不校验预热。禁止与 `--length_*` 混用。
回放 `--dataset` 时也会调整当前问题，可显式指定两种输入长度，源文件保持不变。
严格模式每个请求只尝试一次，避免混合重试前后的流式 ID。逐轮分词与额外的 ID 传输会增加开销，比较性能时请保持此开关一致。

#### 原始 Token ID 回填与 Decode KV 复用测试

每轮新增 4096 个输入 token（含模板），回答 3072 个 token，单会话 3 轮。

```bash
python3 aisbench_test.py --dataset_type multiturn --data_num 1 --turns 3 \
    --input_len 4096 --turn_input_len 4096 --output_len 3072 \
    --concurrency 1 --request_rate 0 --test_type stream --infer_mode every \
    --history_mode token_ids
```

服务和 PD Proxy 必须支持 [vLLM Completions](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/openai/completion/protocol.py) 的整数数组 `prompt`、`return_token_ids=true` 和 `add_special_tokens=false`。
请透传 `usage`、`choices[0].prompt_token_ids`（流式首包）和各包的 `choices[0].token_ids`。缓存统计需额外透传 `usage.prompt_tokens_details.cached_tokens`。

首轮在本地按模型聊天模板分词。后续请求依次拼接上一轮服务端输入 ID、完整生成 ID 和新一轮的分隔符、问题及生成提示 ID。历史回答不经过文本解码再分词。
思考开关作用于本地模板。请确保 `MODEL_PATH` 与服务使用同一分词器和聊天模板。每次请求都逐项校验服务端回传的完整输入 ID。缺失或不一致时停止该会话，测试失败，不回退到文本模式。

| 轮次 | 完整输入 | 需逐项匹配的历史 | 仅复用完整历史时的理论命中率 |
| --- | ---: | ---: | ---: |
| 1 | 4096 | 0 | 0% |
| 2 | 11264 | 7168 | 63.64% |
| 3 | 18432 | 14336 | 77.78% |

逐轮命中表下的 `Decode KV prefix coverage` 估算缓存前缀覆盖上一轮生成区间的比例。对有效请求，命中部分为
`max(0, min(cached_tokens, 历史长度) - 上轮输入长度)`，按总命中量除以上轮总输出量汇总。只统计通过严格校验且有有效缓存计数的请求。
该数值无法区分 KV 来源，也不能单独证明 D 写回的 KV 由 P 读取。实际命中受末 token 是否计算、chunk 对齐和缓存驱逐影响。
例如上轮 3072 个生成 token 中只有 3071 个已有 KV，且仅存储完整 256-token chunk，若输入已对齐，最多覆盖 2816 个（91.67%）。

该模式仅支持定长 `every`，默认不预热。`--prefix_test` 仍通过聊天接口单独预热。与文本模式对比时，改用 `--history_mode text --strict_token_length`，并隔离两次测试的缓存，避免相同请求预热后干扰结果。
CSV 的 `history_mode` 区分两种回填方式。保留原始生成 ID 可能保留普通聊天模板会移除的内容，适合测试前缀复用上限。

**回放已有会话。** 将下例保存为 `dialogues.jsonl`，每行一个会话。各会话轮数可以不同。

```json
{"question_id":1,"prompt":["记住数字 42。","刚才的数字加 1 是多少？"],"reference":["好的，42。","43。"]}
{"question_id":2,"prompt":["北京在哪个国家？","这个国家的首都是哪里？"],"reference":["中国。","北京。"]}
```

```bash
python3 aisbench_test.py --dataset_type multiturn --dataset dialogues.jsonl \
    --infer_mode every_with_gt --output_len 64 --concurrency 2
```

- 支持 JSON 数组或 JSONL。MTBench 的问题字段可为 `prompt` 或 `turns`。`every` 可省略 `reference`。提供时应与问题数组等长，末轮回答可填空字符串。
- 也可用 ShareGPT 的 `conversations`（`from/value`，human、gpt 交替）或 `messages`（`role/content`，user、assistant 交替）。只接收纯文本，允许以用户问题结尾。
- 工具临时转为 MTBench，保持 `--output_len` 生效。读取文件全部会话，忽略 `--data_num`，不接受 `--turns`。仅在严格模式下接受 `--turn_input_len`。

**多轮首问共享前缀。** 使用原有 `prefix_cache` 加 `--turns`。预热仅发送公共前缀，正式测试从首问开始。逆序操作以完整会话为单位。

```bash
python3 aisbench_test.py --dataset_type prefix_cache --turns 3 --data_num 8 \
    --input_len 2048 --turn_input_len 128 --output_len 64 --concurrency 2 \
    --prefix_num 2 --repeat_rate 50% --prefix_test
```

`aisbench_result.csv` 增加 `infer_mode`、`sessions`（会话数）、`turns`（所有会话总轮数）、`expected_requests`（整批预期请求数）和 `failed_req`（失败请求数）。
`total_req` 为 AISBench 实际统计的请求数，稳态模式只统计稳态阶段。`input_len` 是含历史的平均输入长度。可在输出目录的 `*_details.jsonl` 中检查实际请求内容。

### 多轮 TTFT 离线统计

已有实验无需重跑。使用安装了 NumPy 和 requests 的 Python 环境，指定包含 `performances/` 的正式实验目录。一次 `--experiment` 对应一个 repeat，按参数顺序编号。报告目录使用独立路径，同名 CSV 会被覆盖。

```bash
python3 ttft_analysis.py --run-id chat-01 \
    --experiment outputs/default/20261224_202940 \
    --experiment outputs/default/20261224_202955 \
    --out reports/chat-01
```

工具只读加载 `performances/<model_abbr>/mtbench_details.jsonl` 及 `db_data/*.db`，也接受直接存储的时间数组。自动识别唯一的多轮明细和本项目生成的 `configs/*.py` 字面量，不执行配置。多个模型时传 `--model-abbr`。没有快照时，传 `--infer-mode every`、`every_with_gt` 或 `last`，并确认传入的都是正式流式目录。识别到 `warmup.jsonl`、非流式或重复目录会跳过。

可补充 `--history-mode token_ids`、`--turn-interval 1`、`--concurrency 4`、`--turns 3`、`--topology serial`、`--cache-config skip_l1` 等实验条件。参数作用于本次所有目录，与快照冲突时会报错。未记录的信息留空。不同的缓存策略、预热条件或数据集如无法从快照区分，请分开运行。变长会话不要指定固定轮数。

新压测可在原命令追加 `--ttft_out`。仅在多轮流式正式测试结束后分析，默认关闭。预热目录不会传给统计脚本。

```bash
python3 aisbench_test.py --turns 3 --data_num 2 --input_len 2048 \
    --turn_input_len 128 --output_len 64 --concurrency 2 --repeat 2 \
    --test_type stream --infer_mode every --ttft_out reports/chat-02
```

| 文件 | 阅读方式 |
|---|---|
| `ttft_requests.csv` | 每条请求按 repeat、uuid 和原始 turn_id 关联。turn 展示从 1 开始的实际轮次。delta_ttft_ms 只比较同一会话连续有效的两轮。失败、时间损坏、重复冲突保留状态，耗时留空。 |
| `ttft_by_turn.csv` | 同配置、同轮次分别按 repeat 及 ALL 汇总。ALL 从原始请求重算均值、P90、P99。固定轮数时 missing_turn_n 统计已观察会话中未发出的轮次。 |
| `ttft_slow_requests.csv` | 取同配置、同轮次 ALL 中 TTFT 不低于 P90 的请求，保留并列，ge_p99 标记尾部。单样本也会入选，不能据此判断性能异常。 |

TTFT 从 POST 前计至第一条有效 SSE，可能是空内容的 role 消息。TPOT 按 AISBench 的末事件到首事件间隔除以输出 Token 数减一，输出不超过一个 Token 时记 0，`has_decode` 标记是否有效。终端输出每次实验跨轮的官方舍入口径，CSV 保留毫秒原始精度。仅与 `default_perf` 全量流式结果对账。

`api_hit_rate` 使用有效服务端命中量之和除以对应输入量之和。`prev_answer_coverage` 只统计严格校验通过的连续原始 ID 回填。旧明细缺少上一轮输入长度时，核对历史长度后推导并标记 `derived`。两项均为 0 到 1 的比率。严格校验失败的成功请求保留耗时，排除缓存对照。未采集的值留空，`stage_status=client_only` 表示没有关联服务端，不能从 API 命中量推断 Yuanrong 实际读取量。

### 单机 1P1D 逐请求 TTFT 时间线

适用于 Qwen3-30B 的单机串行部署，P、D 各 TP4，普通 `load_balance_proxy_server_example.py`，`MultiConnector` 组合 MooncakeConnectorV1 和 LMCacheMPConnector。代理、两个引擎和两个 LMCache Server 应使用同一主机、同一单调时钟域。保持进程独立日志，不能把跨机或多次重启后的日志随意混合。以下命令使用部署指南的相对目录，按实际位置调整。

1. 使用包含 TTFT 埋点的 vLLM-Ascend v0.30.0 分支和 LMCache，确认运行时加载的是这两份源码。保持原部署的模型、TP、APC 和缓存策略不变。启动**两个 LMCache Server 和两个 vLLM 实例之前**，在每个启动环境设置下列变量。INFO 日志需保留。
2. 按原参数启动普通代理并追加 `--ttft-trace`。为本轮测试保留干净的服务日志。诊断信息含请求 ID，日志和 HTML 仅供受控环境分析。
3. 在客户端沿用多轮命令，设置 `--test_type stream --ttft_out reports/client`。默认缓存统计、严格长度、原始 ID 回填、轮间等待适配器都会从响应中提取 ID。关闭前缀统计时也建议显式带上 `--ttft_out`。重试按成功尝试的 ID 关联。无需修改 AISBench 安装包。

```bash
export VLLM_ASCEND_TTFT_TRACE=1
export LMCACHE_TTFT_TRACE=1
```

等所有请求完成、设备回调和日志写完后，在能读取实验目录及服务日志的环境执行：

```bash
python3 ttft_analysis.py --run-id qwen-1p1d \
    --experiment "$EXP" --topology serial --tp-size 4 \
    --logs proxylog/proxy_l1.log \
    --logs vllmlog/vllm_p_store.log --logs vllmlog/vllm_d_store.log \
    --logs lmlog/lmc_p_l1.log --logs lmlog/lmc_d_l1.log \
    --out reports/serial
```

`EXP` 是一次正式测试的实验目录，里面有 `performances/`。多次重复可多次传入 `--experiment`。日志可以传单文件或含 .log、.out、.jsonl、.txt 的目录。除了三张 CSV，浏览器打开本地 `ttft_timeline.html` 可按请求选择时间线。省略 `--logs` 仍可复算旧数据。关闭诊断时去掉代理开关，取消上述两个环境变量并重启对应进程。

**关联链。** 一轮由 run、repeat、uuid、turn_id 标识。响应顶层 id 保存到 extra_perf_data.server_request_id。以代理实际转发的 id 匹配 proxy 事件，用 P 返回的 remote_request_id 找到 P 内部 ID；D 分配接收槽时的 bind 同时持有 P、D 内部 ID。随后用两端的完整 ID 匹配 Forward、传输、Lookup、Retrieve 和 Store。Server 内部按进程实例、prefetch、adapter、op、task 连接。无需改变请求头、随机后缀或缓存 Key。Chat 和整数 prompt 均使用原始响应 id，不截后缀。

| 请求字段 | 解释 |
|---|---|
| edge_ms、proxy_self_ms、p_ms、d_first_ms | 仅这四项相加还原 AISBench TTFT。依次是客户端及链路余量、代理自身、P 调用、D 调用到首条有效 SSE。代理重试等待可包含在 HTTP 调用内。 |
| p_forward_host_ms、d_first_forward_host_ms | 模型调用的 Host 区间并集。P 保留多步，D 每 Rank 仅取首个实际计算批次。before_forward_ms、after_forward_ms 是该端调用两侧余量。 |
| p_forward_device_max_ms、d_first_forward_device_max_ms | NPU Event 计时，同一 Rank 的多次调用求和后取最大值。共享 batch 的成员共享此时间。不能定位成 CPU 时间轴上的精确执行区间。 |
| pd_read_union_ms、pd_read_work_ms、pd_read_bytes | Mooncake 同步读的 Host 区间并集、各 Rank 读调用耗时之和、成功读取字节。pd_ready_ms 为 D 授权至全部必要接收任务完成，pd_to_forward_gap_ms 为最后就绪至 D 首次调用。 |
| p_* / d_* | 分别给出 Lookup、预取五阶段、Yuanrong SDK 与 Host Copy 累计时间、成功复制字节、是否实际选择 LMCache 恢复，以及 Worker 观察到的恢复时间。未加 P/D 前缀的 Get、Copy、H2D 和字节列沿用 P 端口径。 |
| store_submit_ms、d2h_ms、p_d2h_pd_read_overlap_ms | 前两项带 p_ 或 d_ 前缀。分别为提交并集和设备事件最大 Rank 时间。最后一项表示 P 写回提交至回调窗口与 PD 读取的交叠上界，不能证明设备争用。后续 Decode Store 不计入首次输出。 |
| observed_ms、unobserved_ms、overlap_ms | 各端主机活动区间并集、端内未覆盖余量、重复覆盖量。可见活动不一定阻塞首包。不要再加上设备、Adapter 子阶段或后台任务。 |
| stage_status | ok 表示三个核心点的 Rank 覆盖齐全。partial、missing_id、missing_proxy、missing_p_id、missing_bind、ambiguous、retried、boundary_error、malformed_trace 表示缺测或不能安全归因。单项缺失留空。优先检查日志是否齐全、是否同机以及 TP 数。 |

现有历史 CSV 和聚合日志无法还原缺失的单请求 ID。跨请求合批的 L2 后台写入不能仅凭时间顺序分摊给某一轮。建议按同轮 P90/P99 样本比较，开启诊断后与关闭诊断的同负载基线核对开销。

### ※ 数据集生成逻辑

前缀：随机挑选一条未使用的GSM8K数据，重复/截取到输入长度input_len

后缀：随机挑选一条GSM8K数据（可能重复），重复/截取到固定长度

完整数据集 = 前缀 + 3个随机token（--seed控制） + 后缀

### ※ 前缀数据集结构说明

1、前缀重复率50%：指每条请求的前50%能在kv cache中命中

```
# 数据集示例
abc123
abc456
abc789
...
```

2、前缀个数：指前缀种类

```
# 前缀重复率50%，2个前缀数据集示例
abc123
def456
abc789
def!@#
...
```

3、随机种子seed：seed不同则生成的随机token不同

```
# 前缀重复率50%，前缀个数1，不同seed的数据集示例

# seed=1
${prefix_data1}qwe${suffix_data1}
${prefix_data1}rty${suffix_data2}
...

# seed=2
${prefix_data2}!@#${suffix_data1}
${prefix_data2}%^&${suffix_data2}
...
```

4、回文数据集

假设前缀为a b c，全量数据集默认顺序是

```
a1 b1 c1 a2 b2 c2 a3 b3 c3
```
相同前缀的请求间有间隔，不利于"预热→命中"。

`--prefix_test` 的预热阶段按**正序** `a → b → c` 把前缀写进缓存，加 `--reverse_dataset` 后会将全量数据集做成回文顺序，再发送请求：

```
c1 b1 a1 a2 b2 c2 c3 b3 a3
```
这能有效避免连续驱逐导致命中率为0的极端情况


## 三、命令示例

**注：测试prefix cache功能需先预热前缀，保证跑完整数据集时存在命中**

1、测试2k/2k不带前缀的gsm8k数据集性能

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10
`

2、测试2k/2k不带前缀的gsm8k数据集性能，开启**思考模式**

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10 --enable_think
`

3、测试2k/2k带前缀的gsm8k数据集性能，前缀个数1，数据集前缀重复率50%，dp 2，**先预热前缀**

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10 --dataset_type prefix_cache --repeat_rate 0.5 --prefix_test --dp 2
`

4、测试2k/2k带前缀的gsm8k数据集性能，前缀个数3，数据集前缀重复率73%，不预热前缀直接跑完整数据集

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10 --dataset_type prefix_cache --repeat_rate 73% --seed 200 --prefix_num 3
`

5、测试8k~128k**不定长**，平均32k，带前缀的gsm8k数据集性能，数据集前缀重复率90%，dp 2，**先预热前缀**

`
python3 aisbench_test.py --input_len 32768 --output_len 300 --data_num 32 --concurrency 8 --request_rate 0 --dataset_type prefix_cache --repeat_rate 90% --prefix_test --dp 2 --length_mean 32768 --length_std 49152 --length_min 8192 --length_max 131072
`

6、测试指定数据集性能（仅限**gsm8k**格式）

`
python3 aisbench_test.py --dataset "/mnt/path_to_dataset/medium2.jsonl" --output_len 20 --concurrency 1024
`

7、测试指定数据集精度（仅限**gsm8k**格式）

`
python3 aisbench_test.py --dataset "/mnt/path_to_dataset/precision_dataset.jsonl" --output_len 1024 --concurrency 64 --request_rate 4 --test_accuracy
`

8、测试2k/2k带前缀的gsm8k数据集性能，前缀个数3，数据集前缀重复率90%，**先预热前缀**（仅限**gsm8k**格式），使用回文顺序的数据集，在压测前清理语料池

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --dataset_type prefix_cache --prefix_num 3 --repeat_rate 0.9  --prefix_test --reverse_dataset --reset_corpus
`

## 四、结果获取

1、性能结果获取（暂未支持精度结果获取，需在日志中查看）：
`aisbench_result.csv`

2、当前命令aisbench日志：
`aisbench.log`

3、已运行命令的aisbench日志：
`aisbench_all.log` 或者 `outputs/default/时间戳/aisbench.log`

4、命中率获取：
控制台的 `Prefix cache hit summary` 汇总有效节点的 HBM 和 External Cache 命中率。
`aisbench.log` 和 `aisbench_all.log` 中的 `Prefix cache hit detail` 按节点和 engine 展示明细。
指标来自服务端累计计数，同一模型的其他并发流量也会计入。

## 五、语料池清理

生成数据集时，工具会从 `GSM8K.jsonl` 里逐条取**未使用**的文本作为前缀，已用行号记录在 `picked_ids.txt` 中。这个记录只增不减，而内置语料只有 1319 行，所以：

| prefix_num | 大约能跑多少次 |
| --- | --- |
| 1 | 1319 |
| 3 | 439 |
| 6 | 219 |

**记录用完时任务会直接失败**，所以请及时清理语料池。

清理方式：在压测命令中加：--reset_corpus 


# FAQ（常见问题）

## 1、出现ERROR日志：前缀池生成失败/生成数据集失败（语料已耗尽）

解决方案：清理语料池使用记录后重试

```
python3 aisbench_test.py --reset_corpus <其余参数保持不变>
```

或直接删除 `picked_ids.txt`。

## 2、加载tokenizer报错

解决方案：检查当前transformers版本是否适配模型，如GLM5需更新mindie/vllm镜像内transformers版本

## 3、ais_bench: error: unrecognized arguments: --num-warmups

解决方案：修改aisbench_test.py，搜索并删除 `--num-warmups 0`

※ `--num-warmups`参数为aisbench最新版本功能，使用时需配置为0，详情参考[aisbench github](https://github.com/AISBench/benchmark)官网，文档路径：docs/source_zh_cn/base_tutorials/all_params/cli_args.md

## 4、常用shell固定并发测试脚本

```
bs=(1 8 16 24 32 40 48 56)
for i in ${bs[@]}
do
        python3 aisbench_test.py --input_len 8192 --output_len 1 --data_num $(($i * 4)) --concurrency $i --request_rate 0 --dataset_type prefix_cache --repeat_rate 0.5  --seed $i --prefix_num 1 --prefix_test
done
```

## 5、打屏不显示prefix cache命中率信息

多轮测试默认展示汇总。单轮测试沿用原默认行为，带前缀预热时自动展示，其他场景可加 `--prefix_metrics` 单独开启。
若指定了 `--no_prefix_metrics`，请移除该参数。若所有节点的指标均不可用，汇总显示 `N/A`，请检查节点、模型名和指标是否齐全。
可参考下方 curl 命令，在测试前后分别获取指标，按以下公式核对命中率。

hit rate = (第二次查询prefix_cache_hits - 第一次查询prefix_cache_hits) / (第二次查询prefix_cache_queries - 第一次查询prefix_cache_queries)

------------解决方案分界线------------

1）检查config.py里的POD_INFO是否配置正确。

PD混部：配置主节点的IP和PORT。

PD分离：配置P节点的IP和对应DP域的PORT

2）按照以下步骤手动验证是否能正确获取vllm metrics信息

a. 关闭proxy代理
```
unset http_proxy
unset https_proxy
```
b. 发送curl命令
```
curl -s http://{ip_address}:{port}/metrics | grep prefix
```
正常情况返回vllm:prefix_cache_queries和vllm:prefix_cache_hits信息
