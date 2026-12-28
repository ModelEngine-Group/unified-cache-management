input 的格式：

单 key 格式：
- get / put: optype ns key offset length value
- exist / delete: optype ns key

batch 格式：
- 头行: optype batch ns=x、ns x、nsid=x 或者是 nsid x（nsid 关键字值必须纯数字；数字值均按 nsid 走置换表）；exist 批可额外指定 prefix=true / prefix true（前缀匹配，返回最长存在前缀块数），缺省或 prefix=false 为精确匹配，prefix 仅 exist 批合法，其他 op 写 prefix 启动报错
- get / put 批内行: key offset length value
- exist / delete 批内行: key
- 结束行: /batch

value 可省略：
value 是固定字段（op ns key offset length）之后的剩余全部内容，允许包含空格。
- 当 testmode=1 时，由系统生成，用户写了也不生效。生成规则：使用 input 原文 key 或生成式 batch 的完整十进制 key，依次以空格拼接 offset、length、当前时间（%Y-%m-%d %H:%M:%S.mmm，毫秒固定 3 位数字、不足补 0，0 毫秒为 .000）。种子串只写一次不补齐（超length截断），后面是'A'或上次残留；同一个batch共用同一时间戳
- 当 testmode=2 时，由 value 文件中的 value 指定。程序启动时，缓冲区会全部初始化为A，每次只写value前缀，不补齐，后面是啥就是啥
- `perf=on_high` 时，复用注册缓冲直接下发 PUT/GET，跳过上述 value 前缀生成和写入、GET 哨兵预填与读回回显。

生成式 batch（批量随机 key，key 由参数生成、批内不写 entry 行）：
- get / put 头行: optype batch ns=x num=N offset=o length=l key_random_id=seed（ns 也可写 nsid=数字，与手工批头同规则）
- exist / delete 头行: optype batch ns=x num=N key_random_id=seed（不带 offset/length，多写启动报错；ns 同上可写 nsid=数字；exist 批可额外指定 prefix=true|false，语义与手工批头一致）
- 结束行: /batch
- key 生成规则：以 key_random_id 为种子初始化 mt19937_64（C++ 标准随机数引擎，跨平台结果一致），每条 key 顺序取两次随机数：第一次低 16 位作 bit64-79、第二次作低 64 位（80 位全宽随机）——同 seed 必得同一 key 序列（可复现），key 天然非连续
- num 为正整数、不设上限，规模由使用者自行权衡（put/get 每条 entry 独占一块 value 缓冲，条数超过 buffercount 的任务按 build failed 跳过）
- offset/length 为本批全部 entry 共用值
- value 走缺省规则（同上：testmode=1 系统生成种子串）
- 生成式 batch 头与手工 batch 头不可混用：头行出现 num= / key_random_id= 即按生成式解析（未知键、重复键、缺必填键均启动报错），批内出现任何手工 entry 行启动报错

ns 字段的 nsid 置换（数字 nsid → ns_name）：
- 适用场景：上游产出的 input 中 ns 位置写的是数字 nsid（如 1542551），而链路按 ns 名字哈希派生 kvnsid——工具读入 input 时查 test config 的置换表，把数字换成 ns_name 再进链路，保证与对端命名空间对齐
- 配置：test config 增加一行 `ns_id_to_name = [{1542551,ns_1},{18544135,ns_2}]`，支持配置多对（对间逗号可省略；`[]` 为显式空表）；id 必须纯数字，name 须非空且不含 {}[], 字符；重复 id 启动报错
- 置换规则：ns 字段为纯数字时视为 nsid，命中映射后立即置换为对应 ns_name——单 key 行、手工 batch 头、生成式 batch 头三处均生效；nsid=/nsid 关键字（仅 batch 头）是数字 nsid 的显式写法，值必须纯数字，置换规则与 ns=<数字> 完全一致；表未配置或该 nsid 无对应项，input 解析直接报错（打印行号与原文行）
- 非数字的 ns 名（如 tenant）不做置换，直通用
- 示例：input 写 `exist 1542551 9999999999999991`、conf 配 `ns_id_to_name = [{1542551,ns_1}]`，实际请求的 ns 为 ns_1（明细日志 ns (ns_1) 字段可核对）

通用规则：
- optype: get put exist delete，操作符只认这几个，大小写敏感
- ns 是请求级 namespace 名，须写对端实际 namespace 名；为纯数字时视为 nsid 按置换表处理（见上文"ns 字段的 nsid 置换"）
- key 为 80 位内十进制正整数（上限 2^80-1 = 1208925819614629174706175），完整 key 参与哈希；全 0 与超 80 位启动报错，生成式 batch 随机 key 同为 80 位全宽
- offset 须 512 字节对齐（协议硬约束，违反启动报错，单 key 与 batch/生成式批同校验）；length 支持非 512 整数倍下发，是否接受由对端协议层按版本裁决
- 命令与命令之间可插入 sleep x 模拟脉冲，所有线程同步暂停 X 秒
- 任何非法输入数据都不会跳过或静默继续，直接返回启动错误，由管理员修正后重新启动
- 不支持注释

请求明细日志：
目录与文件名在 test config 文件的 log 参数段配置。
get 任务明细写入 log.get_dir 目录下 log.get_file_name 文件，每个entry一行，形如 id(任务号), (get), ns (tenant), return batch code (0), key code (0), inputkey (原文key), key+offset (原文key offset，空格分隔), offset (块内偏移), len (=key位数+offset位数，纯显示用途), tail (尾8字节), value (接口返回的缓冲实际内容，长度为读回块长；超过 detail_value_bytes 字节时截断显示，尾部标记 ...+未显示字节数，conf 缺省 1024、0 不截断), key_high2_low8 (高2字节 低8字节)：
- id 为该请求在 input 中的顺序编号（0 起算、不含 sleep；与主日志 task N 失败记录同源，可用于对账），同一任务每行重复
- return batch code 为任务级状态码（单值）；该 entry 自身状态看行内 key code 字段
- key code 为该entry自身返回码
- get 无论entry成败都读回缓冲实际内容——IO前缓冲预填哨兵串unknownvaluebeforegetrequest,,,（未命中时value显示哨兵串即为"没读到数据"标记）
- value 为接口返回的缓冲实际内容（长度为读回块长：mode1为种子串头+底色填充，mode2为写入value+填充）
- key_high2_low8 按原文 key 的整数值计算 `high = uint16_t(key >> 64)`、`low = uint64_t(key)`，以无符号十进制数按高 2 字节、低 8 字节的顺序输出，作为独立日志字段

put/exist/delete 任务明细写入 log.other_dir 目录下 log.other_file_name 文件：put每个entry一行、格式与get同款（opcode位置为put；value仅成功entry读回，失败以-占位）；exist与delete每任务一行聚合格式，形如 id(任务号), (exist), ns (tenant), prefix (true|false，前缀/精确匹配开关，缺省为false), all_block_ids[key1,key2] key_high[原文key 高16位,原文key 高16位] prefix_hit_len (前缀命中key数)，prefix=false 精确模式时追加 exist_result [逐key命中结果，1=存在/0=不存在，逗号分隔、与all_block_ids位置一一对应] 与 exist_count_from_tool (命中key总数，该值为工具侧从exist_result位图数出的派生值、非接口透传，_from_tool 即此标记，数数在延迟采样之后不影响延迟统计)（prefix=true 前缀模式接口仅返回前缀长度，无逐key位图、不输出exist_result），delete为 delete_result [逐key删除结果，1=删除成功/0=未删除（key不存在或删除失败），逗号分隔、与all_block_ids位置一一对应] delete_count_from_tool (成功删除key数，工具侧数出的派生值、非接口透传)（注：FAKE backend的删除为幂等语义，key不存在也返回成功，故FAKE链路上delete_result恒为1；0仅出现在后端区分存在性或删除真实失败时）。exist/delete 行末统一追加 key_high2_low8[高2字节 低8字节,高2字节 低8字节]，与 all_block_ids 位置一一对应。
perf=off（缺省）全量记录；perf=on 或 on_high 时仅打印失败请求的明细与主日志每 batch 汇总行（get/put 为任务级或该 entry 返回码非 0 含未命中，exist 为任一 key 未存在，delete 为任一 key 未命中或失败）。on 保留 value 的拼接和失败明细回显，on_high 的 PUT/GET 失败明细 value/tail 为 `-`。明细日志文件仍创建，主日志的窗口/P99/总计行与错误告警仍按 log.level 输出。

get 读回不自动比对：读回内容以明细日志 value 字段为准人工核对（首段超过 detail_value_bytes 截断显示）；put 与 get 的 offset 不对称时读回为块中段、与 put 明细显示的块起始内容不对应属正常现象。
