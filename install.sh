#!/usr/bin/env bash
#
# Lumina-Proxy Linux 一键安装脚本
#
# 两种模式（按是否 root 自动选择，无需指定）:
#
#   用户级安装（推荐，无需 sudo，装在 ~/.local / ~/.config 下）:
#     curl -fsSL https://raw.githubusercontent.com/dovics/lumina-proxy/main/install.sh | bash
#     指定版本:  curl -fsSL ... | VERSION=v0.1.0 bash
#     卸载:      curl -fsSL ... | bash -s uninstall [--purge]
#
#   系统级安装（需要 sudo，装在 /usr/local /etc /var/lib 下，服务以 lumina 用户运行）:
#     curl -fsSL https://raw.githubusercontent.com/dovics/lumina-proxy/main/install.sh | sudo bash
#     卸载:      curl -fsSL ... | sudo bash -s uninstall [--purge]
#
# 安装内容（用户级 / 系统级）:
#   ~/.local/bin/lumina              /usr/local/bin/lumina
#   ~/.config/lumina/config.yaml     /etc/lumina/config.yaml        （升级保留，不覆盖）
#   ~/.local/share/lumina/           /var/lib/lumina/               （lumina.log、stats.jsonl）
#   ~/.config/systemd/user/          /etc/systemd/system/           lumina.service（开机自启）

set -euo pipefail

REPO="dovics/lumina-proxy"
SERVICE_NAME="lumina"

# ---------- 模式与路径 ----------

if [ "$(id -u)" -eq 0 ]; then
    MODE="system"
    BIN_PATH="/usr/local/bin/lumina"
    CONFIG_DIR="/etc/lumina"
    STATE_DIR="/var/lib/lumina"
    SERVICE_PATH="/etc/systemd/system/lumina.service"
    SCTL=(systemctl)
else
    MODE="user"
    BIN_PATH="${HOME}/.local/bin/lumina"
    CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/lumina"
    STATE_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/lumina"
    SERVICE_PATH="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/lumina.service"
    SCTL=(systemctl --user)
fi
CONFIG_PATH="$CONFIG_DIR/config.yaml"

# ---------- 输出辅助 ----------

if [ -t 1 ]; then
    C_GREEN=$'\033[32m'; C_YELLOW=$'\033[33m'; C_RED=$'\033[31m'; C_BOLD=$'\033[1m'; C_RESET=$'\033[0m'
else
    C_GREEN=""; C_YELLOW=""; C_RED=""; C_BOLD=""; C_RESET=""
fi

info()  { echo "${C_GREEN}[INFO]${C_RESET} $*"; }
warn()  { echo "${C_YELLOW}[WARN]${C_RESET} $*" >&2; }
die()   { echo "${C_RED}[ERROR]${C_RESET} $*" >&2; exit 1; }

# ---------- 前置检查 ----------

command -v systemctl >/dev/null 2>&1 || die "未找到 systemd，本脚本仅支持 systemd 系发行版"
[ -d /etc/systemd ] || die "未检测到 systemd，本脚本仅支持 systemd 系发行版"
command -v tar >/dev/null 2>&1 || die "未找到 tar，请先安装 tar"

if [ "$MODE" = "user" ]; then
    # 用户模式需要 systemd 用户实例（登录会话由 pam_systemd 自动拉起）
    if ! systemctl --user list-units >/dev/null 2>&1; then
        die "无法连接 systemd 用户实例。请在正常登录会话（SSH/桌面）中运行本脚本；
若在 cron/容器等环境中，可尝试:
  sudo loginctl enable-linger $USER   # 然后重新登录再运行"
    fi
fi

# ---------- 架构与发行版识别 ----------

detect_platform() {
    case "$(uname -m)" in
        x86_64|amd64) ;;
        *)
            die "暂未提供 $(uname -m) 的预编译二进制。可从源码构建无托盘版本:
  git clone https://github.com/$REPO.git && cd lumina-proxy
  cargo build --release --no-default-features
  # 再参考 install.sh 中 write_service 生成的 unit 手动配置服务"
            ;;
    esac

    [ -r /etc/os-release ] || die "无法识别发行版（缺少 /etc/os-release）"
    # shellcheck disable=SC1091
    . /etc/os-release
    local os_id="${ID:-}" os_like="${ID_LIKE:-}"

    case "$os_id" in
        arch|manjaro|endeavouros|cachyos|garuda|artix|hyperbola|archarm)
            ASSET="lumina-arch-x86_64.tar.gz"; DISTRO="pacman" ;;
        debian|ubuntu|pop|linuxmint|elementary|zorin|kali|raspbian|deepin|uos)
            ASSET="lumina-linux-x86_64.tar.gz"; DISTRO="apt" ;;
        fedora|rhel|rocky|almalinux|centos|ol|amzn|nobara)
            ASSET="lumina-linux-x86_64.tar.gz"; DISTRO="dnf" ;;
        opensuse*|sles|suse)
            ASSET="lumina-linux-x86_64.tar.gz"; DISTRO="zypper" ;;
        *)
            case " $os_like " in
                *" arch "*)                          ASSET="lumina-arch-x86_64.tar.gz";  DISTRO="pacman" ;;
                *" debian "*|*" ubuntu "*)           ASSET="lumina-linux-x86_64.tar.gz"; DISTRO="apt" ;;
                *" fedora "*|*" rhel "*|*" centos "*) ASSET="lumina-linux-x86_64.tar.gz"; DISTRO="dnf" ;;
                *" suse "*|*" opensuse "*)           ASSET="lumina-linux-x86_64.tar.gz"; DISTRO="zypper" ;;
                *) die "不支持的发行版: $os_id。可手动安装依赖后从源码构建。" ;;
            esac
            ;;
    esac

    info "发行版: ${PRETTY_NAME:-$os_id}，安装模式: $MODE，安装包: $ASSET"
}

# ---------- 运行时依赖 ----------
# 预编译二进制带 tray feature，动态链接 GTK3 / appindicator / libxdo / libxcb。
# 无显示器的机器上程序会自动跳过托盘（headless 检测），但这些 .so 仍需存在，
# 否则动态链接器直接拒绝启动。

install_system_deps() {
    case "$DISTRO" in
        apt)
            command -v apt-get >/dev/null || die "未找到 apt-get"
            info "通过 apt 安装运行时依赖..."
            apt-get update -y -qq
            DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
                libgtk-3-0 libayatana-appindicator3-1 libxdo3 libxcb1 ca-certificates
            ;;
        dnf)
            command -v dnf >/dev/null || command -v yum >/dev/null || die "未找到 dnf/yum"
            local pm; pm="$(command -v dnf || command -v yum)"
            info "通过 $pm 安装运行时依赖..."
            # Fedora 39+ 为 libayatana-appindicator-gtk3，旧版/RHEL 系为 libappindicator-gtk3
            if ! $pm install -y -q gtk3 libxcb libxdo libayatana-appindicator-gtk3 ca-certificates; then
                warn "libayatana-appindicator-gtk3 不可用，尝试 libappindicator-gtk3..."
                $pm install -y -q gtk3 libxcb libxdo libappindicator-gtk3 ca-certificates
            fi
            ;;
        pacman)
            command -v pacman >/dev/null || die "未找到 pacman"
            info "通过 pacman 安装运行时依赖..."
            pacman -Sy --noconfirm --needed --quiet gtk3 libxcb libayatana-appindicator xdotool ca-certificates
            ;;
        zypper)
            command -v zypper >/dev/null || die "未找到 zypper"
            info "通过 zypper 安装运行时依赖..."
            if ! zypper --non-interactive --quiet install \
                libgtk-3-0 libxcb1 libxdo3 libayatana-appindicator3-1 ca-certificates; then
                warn "libayatana-appindicator3-1 不可用，尝试 libappindicator3-1..."
                zypper --non-interactive --quiet install \
                    libgtk-3-0 libxcb1 libxdo3 libappindicator3-1 ca-certificates
            fi
            ;;
    esac
}

# 用户模式无 root 权限，不能装系统包；检查库是否齐全，缺了就给出安装命令
check_user_runtime_libs() {
    # 注意：不要用 `echo "$out" | grep -q` —— pipefail 下 grep -q 提前关闭管道，
    # echo 写大数据时收到 SIGPIPE 会让整条管道误判为失败。
    local ldconfig_out
    ldconfig_out="$(ldconfig -p 2>/dev/null || true)"
    local missing=0

    [[ "$ldconfig_out" == *"libgtk-3.so.0"* ]]  || { missing=1; warn "缺少 GTK3 运行库"; }
    [[ "$ldconfig_out" == *"libxcb.so.1"* ]]    || { missing=1; warn "缺少 libxcb"; }
    [[ "$ldconfig_out" == *"libxdo.so"* ]]      || { missing=1; warn "缺少 libxdo (xdotool)"; }
    [[ "$ldconfig_out" == *"appindicator"* ]]   || { missing=1; warn "缺少 appindicator 运行库"; }

    if [ "$missing" -ne 0 ]; then
        local cmd
        case "$DISTRO" in
            apt)     cmd="sudo apt-get install -y libgtk-3-0 libayatana-appindicator3-1 libxdo3 libxcb1" ;;
            dnf)     cmd="sudo dnf install -y gtk3 libxcb libxdo libayatana-appindicator-gtk3" ;;
            pacman)  cmd="sudo pacman -S --needed gtk3 libxcb libayatana-appindicator xdotool" ;;
            zypper)  cmd="sudo zypper install libgtk-3-0 libxcb1 libxdo3 libayatana-appindicator3-1" ;;
        esac
        die "运行时依赖不完整（用户模式无法自动安装系统包）。请先执行:

  $cmd

然后重新运行本安装脚本。"
    fi
    info "运行时依赖检查通过"
}

# ---------- 下载 ----------

download() {
    local url="$1" dest="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fSL --retry 3 --connect-timeout 20 -o "$dest" "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget -q --tries=3 -O "$dest" "$url"
    else
        die "需要 curl 或 wget 来下载安装包"
    fi
}

# ---------- systemd 服务 ----------

write_service() {
    mkdir -p "$(dirname "$SERVICE_PATH")"
    if [ "$MODE" = "system" ]; then
        cat > "$SERVICE_PATH" <<UNIT
[Unit]
Description=Lumina Proxy - LLM routing proxy
Documentation=https://github.com/$REPO
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=lumina
Group=lumina
WorkingDirectory=$STATE_DIR
ExecStart=$BIN_PATH $CONFIG_PATH
Restart=on-failure
RestartSec=5
# 程序监听 SIGINT (Ctrl+C) 做优雅关闭，systemd 默认发 SIGTERM
KillSignal=SIGINT
TimeoutStopSec=20
LimitNOFILE=65535
# 基础安全加固：日志与统计只写 $STATE_DIR，其余目录只读
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=full
ProtectHome=true
ReadWritePaths=$STATE_DIR

[Install]
WantedBy=multi-user.target
UNIT
    else
        cat > "$SERVICE_PATH" <<UNIT
[Unit]
Description=Lumina Proxy - LLM routing proxy
Documentation=https://github.com/$REPO
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=$STATE_DIR
ExecStart=$BIN_PATH $CONFIG_PATH
Restart=on-failure
RestartSec=5
KillSignal=SIGINT
TimeoutStopSec=20
LimitNOFILE=65535
NoNewPrivileges=true
PrivateTmp=true

[Install]
WantedBy=default.target
UNIT
    fi
}

# ---------- 安装 / 升级 ----------

do_install() {
    detect_platform

    if [ "$MODE" = "system" ]; then
        install_system_deps
    else
        check_user_runtime_libs
    fi

    # 不用 local：EXIT trap 在函数返回后才触发，局部变量已失效（set -u 会报错）
    tmp="$(mktemp -d)"
    trap 'rm -rf "$tmp"' EXIT

    if [ -n "${LOCAL_TARBALL:-}" ]; then
        [ -f "$LOCAL_TARBALL" ] || die "指定的本地安装包不存在: $LOCAL_TARBALL"
        info "使用本地安装包: $LOCAL_TARBALL"
        cp "$LOCAL_TARBALL" "$tmp/lumina.tar.gz"
    else
        local url
        if [ -n "${VERSION:-}" ]; then
            url="https://github.com/$REPO/releases/download/${VERSION}/$ASSET"
            info "使用指定版本: $VERSION"
        else
            url="https://github.com/$REPO/releases/latest/download/$ASSET"
            info "使用最新 release 版本"
        fi
        info "下载 $url"
        download "$url" "$tmp/lumina.tar.gz"
    fi
    tar -xzf "$tmp/lumina.tar.gz" -C "$tmp"
    [ -f "$tmp/lumina" ] || die "安装包中未找到 lumina 二进制"

    if [ "$MODE" = "system" ]; then
        # 系统用户
        if ! id lumina >/dev/null 2>&1; then
            info "创建系统用户 lumina"
            useradd --system --no-create-home \
                --home-dir "$STATE_DIR" \
                --shell "$(command -v nologin || echo /sbin/nologin)" \
                --user-group lumina
        fi
        install -d -m 750 -o lumina -g lumina "$STATE_DIR"
        install -d -m 755 "$CONFIG_DIR"
        install -m 755 "$tmp/lumina" "$BIN_PATH"
    else
        mkdir -p "$(dirname "$BIN_PATH")" "$CONFIG_DIR"
        mkdir -m 700 -p "$STATE_DIR"
        install -m 755 "$tmp/lumina" "$BIN_PATH"
        case ":$PATH:" in
            *":$HOME/.local/bin:"*) ;;
            *) warn "$HOME/.local/bin 不在 PATH 中，可在 ~/.bashrc 加入: export PATH=\"\$HOME/.local/bin:\$PATH\"" ;;
        esac
    fi
    info "已安装二进制: $BIN_PATH"

    # 配置：仅在首次安装时写入，升级时保留用户配置
    if [ -f "$CONFIG_PATH" ]; then
        info "保留已有配置: $CONFIG_PATH（升级不会覆盖）"
    else
        [ -f "$tmp/config.yaml" ] || die "安装包缺少 config.yaml 且本机无现存配置 $CONFIG_PATH"
        if [ "$MODE" = "system" ]; then
            install -m 640 -o root -g lumina "$tmp/config.yaml" "$CONFIG_PATH"
        else
            install -m 600 "$tmp/config.yaml" "$CONFIG_PATH"
        fi
        # 服务模式下打开控制台日志，输出到 journal，可用 journalctl 查看
        sed -i 's/^console: false/console: true/' "$CONFIG_PATH"
        info "已写入默认配置: $CONFIG_PATH"
    fi

    # systemd 服务
    write_service
    "${SCTL[@]}" daemon-reload
    "${SCTL[@]}" enable "$SERVICE_NAME.service" >/dev/null 2>&1
    "${SCTL[@]}" restart "$SERVICE_NAME.service"
    sleep 1

    # 用户模式：启用 linger 后，未登录也能开机自启
    if [ "$MODE" = "user" ]; then
        if loginctl enable-linger "$USER" 2>/dev/null; then
            info "已启用 linger（未登录状态下也会开机自启）"
        else
            warn "未能自动启用 linger。如需关机重启后、未登录时也自动运行，请执行:
  sudo loginctl enable-linger $USER"
        fi
    fi

    if "${SCTL[@]}" is-active --quiet "$SERVICE_NAME.service"; then
        echo
        echo "${C_GREEN}${C_BOLD}✔ Lumina Proxy 安装成功并已启动（开机自启已启用）${C_RESET}"
        echo
        echo "  配置文件:   $CONFIG_PATH"
        echo "  运行数据:   $STATE_DIR/ (lumina.log, stats.jsonl)"
        if [ "$MODE" = "user" ]; then
            echo "  服务管理:   systemctl --user {status|restart|stop} $SERVICE_NAME"
            echo "  查看日志:   journalctl --user -u $SERVICE_NAME -f"
        else
            echo "  服务管理:   systemctl {status|restart|stop} $SERVICE_NAME"
            echo "  查看日志:   journalctl -u $SERVICE_NAME -f"
        fi
        echo
        echo "  下一步: 编辑 $CONFIG_PATH 填入上游 API key，然后重启服务"
        echo "  （也可 POST /v1/admin/reload-config 热重载，无需重启）"
        echo
    else
        echo
        warn "服务未成功启动，最近日志如下:"
        # SCTL=(systemctl --user) → 取后半截标志位传给 journalctl
        journalctl "${SCTL[@]:1}" -u "$SERVICE_NAME.service" --no-pager -n 30 >&2 || true
        die "安装完成但服务启动失败，请根据上方日志排查（常见原因: 配置文件格式错误）"
    fi
}

# ---------- 卸载 ----------

do_uninstall() {
    local purge=false
    [ "${1:-}" = "--purge" ] && purge=true

    info "停止并移除服务..."
    "${SCTL[@]}" disable --now "$SERVICE_NAME.service" >/dev/null 2>&1 || true
    rm -f "$SERVICE_PATH"
    "${SCTL[@]}" daemon-reload >/dev/null 2>&1 || true
    "${SCTL[@]}" reset-failed "$SERVICE_NAME.service" >/dev/null 2>&1 || true

    rm -f "$BIN_PATH"
    info "已删除二进制: $BIN_PATH"

    if $purge; then
        rm -rf "$CONFIG_DIR" "$STATE_DIR"
        info "已删除配置和数据: $CONFIG_DIR, $STATE_DIR"
        if [ "$MODE" = "system" ] && id lumina >/dev/null 2>&1; then
            userdel lumina >/dev/null 2>&1 || true
            info "已删除系统用户 lumina"
        fi
    else
        echo "  保留配置: $CONFIG_DIR（如需彻底删除请加 --purge）"
        echo "  保留数据: $STATE_DIR"
    fi

    info "卸载完成"
}

# ---------- 入口 ----------

case "${1:-install}" in
    install)   do_install ;;
    uninstall) do_uninstall "${2:-}" ;;
    -h|--help|help)
        if [ -f "$0" ]; then
            grep '^#' "$0" | sed 's/^# \{0,1\}//'
        else
            echo "用法:
  用户级: curl -fsSL https://raw.githubusercontent.com/$REPO/main/install.sh | bash
  系统级: curl -fsSL https://raw.githubusercontent.com/$REPO/main/install.sh | sudo bash"
        fi
        ;;
    *)
        die "未知参数: $1（支持: install, uninstall [--purge]）"
        ;;
esac
