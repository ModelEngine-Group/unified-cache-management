input的格式：

单key格式:
get / put: optype ns key offset length value
exist / delete: optype ns key（只按 key 提交，不带 offset/length/value，多写启动报错）

batch格式:
optype batch ns=x 或者是 ns x （ns 必填，不可省略，不能为空）
get / put 批内行: key offset length value
exist / delete 批内行: key
/batch

生成式batch（批量随机 key，key 由参数生成、批内不写 entry 行）:
get / put: optype batch ns=x num=N offset=o length=l key_random_id=seed
/batch
exist / delete: optype batch ns=x num=N key_random_id=seed（不带 offset/length，多写启动报错）
/batch
key 生成规则：以 key_random_id 为种子初始化 mt19937_64（C++ 标准随机数引擎，跨平台结果一致），连续取 N 个 64 位随机数作为 N 条 key 的低 64 位（高 16 位为 0）——同 seed 必得同一 key 序列（可复现），key 天然非连续。num 为正整数、不设上限，规模由使用者自行权衡（put/get 每条 entry 独占一块 value 缓冲，条数超过 buffercount 的任务按 build failed 跳过）；offset/length 为本批全部 entry 共用值（offset 须 512 字节对齐；length 须非 0 且不超 0xFFFFFF，不再要求 512 对齐）；value 走缺省规则（同上：testmode=1 系统生成种子串）。生成式 batch 头与手工 batch 头不可混用：头行出现 num= / key_random_id= 即按生成式解析（未知键、重复键、缺必填键均启动报错），批内出现任何手工 entry 行启动报错。

其中value可省略：
value是固定字段（op ns key offset length）之后的剩余全部内容，允许包含空格。
当testmode=1时，由系统生成，用户写了也不生效。 生成规则：key 转成128位整数，选低64位，拼接高16位，拼接offset，拼接length，拼接当前时间（%Y-%m-%d %H:%M:%S），中间用空格隔开。 种子串只写一次不补齐（超length截断），后面是'A'或上次残留；同一个batch共用同一时间戳
当testmode=2时，由value文件中的value指定。   程序启动时，缓冲区会全部初始化为A，每次只写value前缀，不补齐，后面是啥就是啥。




optype: get put exist delete

ns 是请求级 namespace 名（字符串，可与数字形式的名字）：经 IoOptions.kvns 传给 kv client，由 kv client 哈希派生协议帧 namespace id（XXH32，种子 5381）——须与对端存储的 namespace 名一致（M800 为 Ceph pool 名），同一名字对端即同一 namespace。**ns 必填且不能为空**（单 key 行必须四字段、batch 头必带 ns）：空串也会哈希派生出一个独立的 namespace id（即"空名字的 namespace"），并非对端缺省 namespace；缺 ns 或空 ns 的输入在程序启动时报错退出（fail-fast），须写对端实际 namespace 名。

命令与命令之间可插入sleep x 模拟脉冲。所有线程同步暂停X秒。

其他规则：
get/put 单 key 行必须四字段（ns key offset length），缺 ns（仅三字段 key offset length）启动报错退出；exist/delete 单 key 行必须两字段（ns key），多写 offset/length/value 启动报错退出（exist/delete 无数据面，这些字段没有语义）
字段须满足 kv 协议约束：key 低 64 位不能为全 0（key=0 非法，对全部操作生效）、offset 须 512 字节对齐、length 不能为 0 且上限 0xFFFFFF（24 位）——后两条仅对 get/put 校验（exist/delete 无这些字段）。length 不再要求 512 字节对齐（支持非 512 整数倍数据下发）：非对齐 length 启动期放行；注意当前版本协议层编码校验（BatchStore/BatchRetrieve）仍按 512 对齐拒绝非对齐值，真实链路下会以运行期错误码暴露，协议侧放开后即可全链路生效。违反前置校验的约束在程序启动时报错退出（fail-fast），不会等到运行期以任务失败暴露
对文件逐行读取，去掉尾部\n，如果最后一个字符是\r去掉，行首尾trim，trim字符集是空格和\t
trim后为空，跳过该行。trim后以sleep开头，按sleep处理
提取行首操作符，提取失败则启动报错退出
如果以batch开头，开始batch。如果完全等于/batch batch结束。 文件结束时batch未闭合（无/batch）：启动报错退出，提示管理员补全
否则按照单行请求解析：get/put 必须四字段（ns key offset length，ns 非空），exist/delete 必须两字段（ns key）。失败则启动报错退出
任何非法输入数据都不会跳过或静默继续，直接返回启动错误，由管理员修正后重新启动
不支持注释

操作符只认上面几个，大小写敏感

请求明细日志：目录与文件名在 test_config.conf 的 log 参数段配置。get 任务明细写入 log.get_dir 目录下 log.get_file_name 文件（缺省 log/request/get_*.log），每个entry一行，形如 (get), ns (tenant), return batch code (0,0,259), key code (0), inputkey (原文key), key+offset (原文key 高16位 offset，三数空格分隔), offset (块内偏移), len (=key位数+offset位数，纯显示用途), tail (尾8字节), value (接口返回的缓冲实际内容，置于行末——长度为读回块长，长块不挡前序短字段；超过 detail_value_bytes 字节时截断显示，尾部标记 ...+未显示字节数，conf 缺省 1024、0 不截断)，字段间", "分隔；return batch code为整批全部entry状态码逗号拼接（每行重复整批码），key code为该entry自身返回码；get无论entry成败都读回缓冲实际内容——IO前缓冲预填哨兵串unknownvaluebeforegetrequest,,,（未命中时value显示哨兵串即为"没读到数据"标记）；value为接口返回的缓冲实际内容（长度为读回块长：mode1为种子串头+底色填充，mode2为写入value+填充）。put/exist/delete任务明细写入 log.other_dir 目录下 log.other_file_name 文件（缺省 log/request/other_*.log）：put每个entry一行、格式与get同款（opcode位置为put；value仅成功entry读回，失败以-占位）；exist与delete每任务一行聚合格式，形如 (exist), ns (tenant), all_block_ids[key1,key2] key_high[原文key 高16位,原文key 高16位] prefix_hit_len (前缀命中key数)，delete无前缀命中信息、prefix_hit_len以-占位。perf=off（缺省）全量记录；perf=on时仅打印失败请求的明细与主日志每batch汇总行（成功批次不打印：get/put为任务级或该entry返回码非0含未命中，exist为任一key未存在，delete为任一key未命中或失败），明细日志文件仍创建，主日志的窗口/P99/总计行与错误告警不受perf影响仍按log.level输出

get 读回不自动比对：读回内容以明细日志 value 字段为准人工核对（首段超过 detail_value_bytes 截断显示）；put 与 get 的 offset 不对称时读回为块中段、与 put 明细显示的块起始内容不对应属正常现象。
