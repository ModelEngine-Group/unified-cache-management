# 单机 Soft-RoCE 与模拟盘框联调

[English](README.md) · [模块测试](../README-zn.md)

从 `kv_semantics/` 目录执行下列命令，在一台 x86-64 Linux 主机上运行两个无盘 QEMU 客体。
[客户端](../rxe_client.cc)从 KVClient SDK 调用 CPU-RoCE，
[模拟盘框](../rxe_appliance.cc)用内存保存数据，复用 TCP 控制报文定义，独立解析 SQE。
两端各自运行 Linux RXE、libibverbs 和一个 RC QP。无需物理 RDMA 网卡、KVM 或宿主机 RXE。
如已有两个独立的 Linux 测试节点，可直接[手工运行两端](../README-zn.md#soft-roce-双进程联调)。

## 准备工具和客体内核

以下命令适用于 Ubuntu amd64。需要 CMake 3.18 以上、支持 C++17 的编译器、
Python 3.8 以上和能同时运行两台 768 MiB 客体的可用内存。

```sh
sudo apt-get update
sudo apt-get install -y g++ cmake ninja-build python3 qemu-system-x86 busybox-static \
    cpio kmod iproute2 util-linux libibverbs-dev ibverbs-providers ibverbs-utils \
    zstd xz-utils gzip libfmt-dev libspdlog-dev zlib1g-dev
cmake --version
```

客体内核须支持 initramfs、devtmpfs、串口、e1000、ib_uverbs 和 rdma_rxe。
若当前内核镜像可读且配套模块完整，可直接用默认设置。下面的检查只列出依赖。

```sh
for mod in e1000 ib_uverbs rdma_rxe; do
    modprobe --show-depends "$mod"
done
```

如果镜像不可读、缺少模块，或宿主环境没有对应的 Linux 内核包，可以在普通用户目录解包
Ubuntu 通用内核。以下步骤从软件源选择同一版本的镜像与模块，无需安装或切换宿主机内核。
在同一个终端继续构建。自备内核时也可以直接设置这两个环境变量。

```bash
export KERNEL_ROOT="$(mktemp -d)"
export KERNEL_RELEASE="$(LC_ALL=C apt-cache depends linux-image-generic |
    sed -nE 's/.*Depends: linux-image-([0-9][^ ]*-generic)$/\1/p' | head -n 1)"
(
    set -eu
    test -n "$KERNEL_RELEASE"
    cd "$KERNEL_ROOT"
    apt download "linux-image-$KERNEL_RELEASE" "linux-modules-$KERNEL_RELEASE" \
        "linux-modules-extra-$KERNEL_RELEASE"
    for package in ./*.deb; do dpkg-deb -x "$package" .; done
    depmod -b "$KERNEL_ROOT" "$KERNEL_RELEASE"
    modprobe -d "$KERNEL_ROOT" -S "$KERNEL_RELEASE" --show-depends rdma_rxe
)
```

## 编译和打包

在 `kv_semantics/` 目录运行，以下步骤使用 `kv_semantics` 的独立构建目录。

```bash
src=.
build=build/kvclient-roce
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_UNIT_TESTS=ON -DKVCLIENT_MODULE=all -DKVCLIENT_ENABLE_CPU_ROCE=ON
bash "$src/tests/rxe/build.sh" "$build"
```

[build.sh](build.sh) 编译两个测试目标，把可执行文件、动态库（含 `libkv_client.so` 和 `libkv_metrics.so`）、RXE 驱动、
配套内核模块和[客体启动脚本](guest-init.sh)打包到 `$build/rxe/ramfs`，
并复制内核为 `$build/rxe/vmlinuz`。默认从系统的 libibverbs 驱动目录选择
`librxe-rdmav*.so`。如有多份，设置 `RXE_PROVIDER` 指向与 libibverbs 配套的文件。
**修改 C++、内核或客体启动脚本后，重新执行打包命令**，以免复跑旧镜像。
普通 CTest 不会启动虚拟机。

## 运行与复跑

```bash
python3 -B "$src/tests/rxe/run.py" "$build"
# 也可以分别验证小包、跨 MTU 非对齐尾段和较大值
for n in 64 8195 65536; do
    python3 -B "$src/tests/rxe/run.py" "$build" --bytes "$n" || break
done
```

[run.py](run.py) 默认每条 value 为 8195 字节，可指定 1 至 1048560 字节。
每轮重新启动两个客体，盘框就绪后才启动客户端。QEMU 使用 TCG 和私有 socket pair，
两张虚拟网卡仅彼此互通。示例地址为客户端 `192.0.2.10`、盘框 `192.0.2.20`。
客体内自动创建 RXE，等待端口 ACTIVE，按 IPv4 选择 GID。宿主机不创建网桥、
不监听 TCP 端口、不加载 RDMA 模块。测试仅使用 `rxe-test` 和固定测试键。

对大于 65536 字节的 value，客体使用 9000 字节以太网 MTU。较小的用例使用默认 MTU，
可以验证跨 MTU 的拆包。加载 e1000 模块时扩大收发描述符环，降低虚拟网卡在集中回包时的丢包风险。

### 写入后丢失响应

```sh
python3 -B "$src/tests/rxe/run.py" "$build" --recover --bytes 8195
```

此模式中，盘框完成首次 Store 的四次 RDMA READ，保存数据并扣住响应。客户端必须在响应超时后
逐项报告连接错误。盘框保留数据，用新 QP 接受第二次握手。客户端沿用原来的业务 MR，
通过 Query 与 Load 核对上次写入，不重放 Store。两次建链合计 136 条命令、135 条响应、
4 次 READ 和 276 次 WRITE。校验器同时检查重连后的 CID 和回读字节。
该用例仅注入一次响应丢失。物理链路故障、在途 DMA 可见性仍需真机验证。

### 复查单次抓包

脚本打印本轮目录 `$build/rxe/run-*`。每轮独立保存 `peer.log`、`client.log` 和
`rxe.pcap`。复查某一轮时将下列路径替换为脚本输出的目录，字节数与当轮保持一致。

```sh
python3 -B "$src/tests/rxe/trace_check.py" --bytes 8195 "$build/rxe/run-EXAMPLE/rxe.pcap"
```

复查故障用例时，给 `trace_check.py` 同样传入 `--recover`。

## 判断结果

运行脚本以 0 退出表示两端正常结束且抓包校验通过。下表给出正常用例的判定标准。

| 检查位置 | 预期结果 |
| --- | --- |
| 客户端 | `RXE client PASS`，验证四个 8 字节 Key（各占一个 16 字节协议槽位）、16 字节远端偏移、回读、部分命中、未命中区不改写、删除、SQ 环回和 MR 注销 |
| 盘框 | `commands=136 replies=136`，4 次 RDMA READ、278 次 RDMA WRITE |
| 抓包 | 136 条 SEND 下发 SQE，均置 `rflag`。Store 触发 4 次 READ，Load 触发 6 次数据 WRITE。每条响应先 WRITE 正文，再单独 WRITE 四字节 DWORD3 发布 CID |

[抓包校验器](trace_check.py) 使用 Python 标准库，针对本例每次连接单 QP、固定请求顺序的
小端经典 Ethernet PCAP。它按方向、QP、操作码和 PSN 去重，重组分段数据，核对
SQE、远端地址、rkey、长度、读写字节、逐项结果与 CID。分段和重传会改变帧数。
278 次 WRITE 包含 6 次数据写入、136 次正文写入和 136 次 DWORD3 写入。

若未出现 `READY`，先查盘框日志里的模块加载、端口和 GID。若已连接但业务失败，
对照两端日志和同轮抓包定位失败的命令。镜像、日志和抓包留在构建目录，不随源码提交。

本例覆盖单连接串行功能和软件协议互通。模拟盘框在退出时清空数据。
真实盘框的 DMA 可见性、断链时的在途操作及硬件性能仍需在对应设备上验证。
