#!/bin/bash
# =============================================================================
# change_conf.sh —— 单机多进程多份同名配置文件批量修改脚本
#
# 用途：多进程压测/联调场景下，按实例编号批量修改 test_config_x.conf 这类
#       同名配置文件（文件名中的 x 为编号占位符），每个实例文件的同一配置
#       项可取不同值（如各进程绑不同核 / 用不同 deviceid）。
#
# 用法：
#   bash scripts/change_conf.sh                       # 读固定文件 scripts/change_conf.txt
#   bash scripts/change_conf.sh -n                    # dry-run：只校验并打印计划，不改文件
#   bash scripts/change_conf.sh -b                    # 修改前为每个目标文件生成 .bak 备份
#
# 变更描述文件固定为脚本同目录的 change_conf.txt（不接受其他路径传参），
# 目标文件路径相对执行脚本时的工作目录，语法：
#   file:<含 x 占位符的文件名> <编号范围>
#   item:<配置项名>
#   <值行>
#
#   - 值行每行一个值，顺序对应编号范围展开后的顺序，行数必须等于编号个数；
#   - 一个 file 块内可写多个 item 段（每段值行数同样须与编号个数一致），
#     多组变更以新的 file: 行开始；
#   - # 开头为注释行，空行忽略；值本身不能以 # 开头；
#   - 编号范围为 a-b 连续形式（如 0-3），只改单个文件写 a-a（如 2-2），
#     端点带前导零时保持宽度（00-03 -> 00 01 02 03）。
#
# 示例（test_config_0/1/2/3.conf 的 deviceid 分别改 0/1/2/3）：
#   file:test_config_x.conf 0-3
#   item:deviceid
#   0
#   1
#   2
#   3
#
# 修改行为：匹配行首（可带缩进）"配置项 = 旧值" 形式的行，仅替换 = 之后的
#          值并保留原行空格风格；配置项在文件中应只出现一次，多行匹配会全部
#          修改并输出 WARN；未找到匹配项输出 WARN，脚本最终以非零码退出。
# =============================================================================

set -u

# ------------------------------------------------------------------------------
# 参数解析与入口校验（变更描述文件固定为脚本同目录 change_conf.txt）
# ------------------------------------------------------------------------------
DRY_RUN=0
BACKUP=0
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
CHANGE_FILE="$SCRIPT_DIR/change_conf.txt"

usage() {
    cat <<'EOF'
用法: bash scripts/change_conf.sh [-n] [-b]
  -n / --dry-run   只校验语法与打印修改计划，不写文件
  -b / --backup    修改前为每个目标文件生成 <文件名>.bak 备份
变更描述固定读脚本同目录 change_conf.txt；目标文件路径相对执行时的工作目录。
语法见脚本头部注释与 change_conf.txt 内示例。
EOF
}

fail() {
    echo "错误: $*" >&2
    exit 1
}

while [ $# -gt 0 ]; do
    case "$1" in
        -n|--dry-run) DRY_RUN=1 ;;
        -b|--backup) BACKUP=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "错误: 不支持参数 $1（变更描述文件固定为 $CHANGE_FILE）" >&2; usage; exit 2 ;;
    esac
    shift
done
[ -f "$CHANGE_FILE" ] || { echo "错误: 变更描述文件不存在: $CHANGE_FILE" >&2; exit 2; }

# ------------------------------------------------------------------------------
# 解析阶段：把变更描述文件读入内存结构
#   B_PATTERN[b] / B_RANGE[b] / B_ITEMS[b]：每块的文件名模式 / 展开后编号 / item 名列表
#   VAL["b:i:j"] / V_CNT["b:i"]：第 b 块第 i 个 item 第 j 个编号对应的值 / 已收集值行数
# ------------------------------------------------------------------------------
declare -a B_PATTERN=() B_RANGE=() B_ITEMS=()
declare -A VAL=() V_CNT=()

# 展开编号范围串（a-b 连续范围），输出空格分隔编号序列
expand_range() {
    local spec="$1" out="" a b w i
    if [[ "$spec" =~ ^([0-9]+)-([0-9]+)$ ]]; then
        a="${BASH_REMATCH[1]}"
        b="${BASH_REMATCH[2]}"
        [ "$((10#$a))" -le "$((10#$b))" ] || fail "非法编号范围: '$spec'（终点须不小于起点）"
        w=${#a}
        for ((i = 10#$a; i <= 10#$b; i++)); do
            # 端点带前导零时保持宽度（00-03 -> 00 01 02 03）
            if [ "$w" -gt 1 ] && [[ "$a" == 0* ]]; then
                out+=" $(printf '%0*d' "$w" "$i")"
            else
                out+=" $i"
            fi
        done
        printf '%s' "${out# }"
    else
        fail "非法编号范围: '$spec'（格式为 a-b 连续范围，如 0-3；单个文件写 a-a）"
    fi
}

cur_block=-1
cur_item=-1
line_no=0
while IFS= read -r raw || [ -n "$raw" ]; do
    line_no=$((line_no + 1))
    line="${raw%$'\r'}"
    # 去行首尾空白
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    [ -z "$line" ] && continue
    case "$line" in
        '#'*) continue ;;
        file:*)
            rest="${line#file:}"
            read -r pattern range_str extra <<< "$rest"
            [[ "$pattern" == *x* ]] || fail "第 ${line_no} 行: 文件名 '$pattern' 不含编号占位符 x"
            [ -n "$range_str" ] || fail "第 ${line_no} 行: file: 行缺少编号范围"
            [ -z "$extra" ] || fail "第 ${line_no} 行: file: 行多余内容 '$extra'"
            cur_block=$((cur_block + 1))
            cur_item=-1
            B_PATTERN[$cur_block]="$pattern"
            B_RANGE[$cur_block]=$(expand_range "$range_str")
            B_ITEMS[$cur_block]=""
            ;;
        item:*)
            [ "$cur_block" -ge 0 ] || fail "第 ${line_no} 行: item: 出现在任何 file: 之前"
            name="${line#item:}"
            name="${name#"${name%%[![:space:]]*}"}"
            [[ "$name" =~ ^[A-Za-z0-9._-]+$ ]] || fail "第 ${line_no} 行: 配置项名 '$name' 含非常规字符"
            cur_item=$((cur_item + 1))
            B_ITEMS[$cur_block]+=" $name"
            key="$cur_block:$cur_item"
            V_CNT[$key]=0
            ;;
        *)
            if [ "$cur_block" -lt 0 ] || [ "$cur_item" -lt 0 ]; then
                fail "第 ${line_no} 行: 值行出现在 file:/item: 之外"
            fi
            key="$cur_block:$cur_item"
            VAL["$key:${V_CNT[$key]}"]="$line"
            V_CNT[$key]=$(( ${V_CNT[$key]} + 1 ))
            ;;
    esac
done < "$CHANGE_FILE"

[ "$cur_block" -ge 0 ] || fail "变更描述文件中没有任何 file: 块"

# ------------------------------------------------------------------------------
# 校验阶段：全部通过后才动文件——每块每 item 值行数须等于编号个数，目标文件须存在
# ------------------------------------------------------------------------------
for ((b = 0; b <= cur_block; b++)); do
    read -r -a item_names <<< "${B_ITEMS[$b]}"
    read -r -a nums <<< "${B_RANGE[$b]}"
    [ "${#item_names[@]}" -gt 0 ] || fail "file:${B_PATTERN[$b]} 块内没有任何 item: 段"
    for ((i = 0; i < ${#item_names[@]}; i++)); do
        key="$b:$i"
        cnt=${V_CNT[$key]:-0}
        want=${#nums[@]}
        [ "$cnt" -eq "$want" ] || fail "file:${B_PATTERN[$b]} (${B_RANGE[$b]}) item:${item_names[$i]} 需要 $want 个值行，实际 $cnt 个"
    done
    for ((j = 0; j < ${#nums[@]}; j++)); do
        target="${B_PATTERN[$b]//x/${nums[$j]}}"
        [ -f "$target" ] || fail "目标文件不存在: $target（相对当前目录 $(pwd)）"
    done
done

# ------------------------------------------------------------------------------
# 执行阶段：逐文件逐 item 替换；输出每文件变更摘要（旧值 -> 新值）
# ------------------------------------------------------------------------------
error_count=0
changed_files=0
changed_items=0

for ((b = 0; b <= cur_block; b++)); do
    read -r -a item_names <<< "${B_ITEMS[$b]}"
    read -r -a nums <<< "${B_RANGE[$b]}"
    for ((j = 0; j < ${#nums[@]}; j++)); do
        target="${B_PATTERN[$b]//x/${nums[$j]}}"
        if [ "$DRY_RUN" -eq 0 ] && [ "$BACKUP" -eq 1 ]; then
            cp -p "$target" "$target.bak"
        fi
        plan=""
        for ((i = 0; i < ${#item_names[@]}; i++)); do
            item=${item_names[$i]}
            new=${VAL["$b:$i:$j"]}
            match_cnt=$(grep -cE "^[[:space:]]*${item}[[:space:]]*=" "$target" 2>/dev/null || true)
            if [ "${match_cnt:-0}" -eq 0 ]; then
                echo "WARN: $target 中未找到配置项 $item，该文件此项未修改" >&2
                error_count=$((error_count + 1))
                continue
            elif [ "$match_cnt" -gt 1 ]; then
                echo "WARN: $target 中配置项 $item 匹配 ${match_cnt} 行，将全部修改" >&2
            fi
            old=$(grep -E "^[[:space:]]*${item}[[:space:]]*=" "$target" | head -1 |
                sed -E "s/^[[:space:]]*${item}[[:space:]]*=[[:space:]]*//")
            plan+="${item}: ${old:-<空>} -> ${new}; "
            if [ "$DRY_RUN" -eq 0 ]; then
                # 替换串转义 sed 特义字符（& 与分隔符 | 与反斜杠），保留 = 后原空格风格
                esc=$(printf '%s' "$new" | sed -e 's/[&|\\]/\\&/g')
                sed -i -E "s|^([[:space:]]*${item}[[:space:]]*=[[:space:]]*).*$|\1${esc}|" "$target"
            fi
            changed_items=$((changed_items + 1))
        done
        prefix=""
        [ "$DRY_RUN" -eq 1 ] && prefix="[dry-run] "
        echo "${prefix}${target}: ${plan%; }"
        changed_files=$((changed_files + 1))
    done
done

# ------------------------------------------------------------------------------
# 汇总与退出码：有 WARN（未找到项）时非零退出，便于脚本化场景感知
# ------------------------------------------------------------------------------
if [ "$DRY_RUN" -eq 1 ]; then
    echo "dry-run 完成: 计划修改 $changed_files 个文件 / $changed_items 处配置项，未实际写文件"
else
    echo "完成: 修改 $changed_files 个文件 / $changed_items 处配置项"
fi
if [ "$error_count" -gt 0 ]; then
    echo "共 $error_count 处 WARN（未找到的配置项未修改）" >&2
    exit 1
fi
exit 0
