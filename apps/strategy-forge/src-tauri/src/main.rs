#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

use std::process::{Child, Command};
use std::sync::Mutex;
use std::time::Duration;
use tauri::Manager;

static BACKEND_CHILD: Mutex<Option<Child>> = Mutex::new(None);

// ── 修复（F5）：Windows Job Object 句柄（KILL_ON_JOB_CLOSE）──
// 句柄必须常驻进程生命周期（存于 static、正常路径绝不关闭）：Tauri 主进程
// 以任何方式退出（正常退出/panic/taskkill/崩溃）时句柄随之关闭，OS 自动回收
// job 内全部进程（后端及其子进程），杜绝孤儿后端占着 8000 端口 + Kuzu 写锁
// 导致"越崩越糟"。
#[cfg(target_os = "windows")]
static BACKEND_JOB: Mutex<Option<isize>> = Mutex::new(None);

// ── 修复（F3）：启动器诊断日志 ──
// release 模式 windows_subsystem="windows" 下没有控制台，eprintln 无处可去；
// spawn 失败/端口冲突等若只写 stderr 就完全静默，用户只看到"无会话"的空窗口。
// 关键事件一律落盘 %LOCALAPPDATA%\StrategyForge\logs\launcher.log。
fn launcher_log(line: &str) {
    eprintln!("[StrategyForge] {}", line);
    let local = match std::env::var("LOCALAPPDATA") {
        Ok(v) if !v.is_empty() => v,
        _ => return,
    };
    let dir = std::path::PathBuf::from(local)
        .join("StrategyForge")
        .join("logs");
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("launcher.log"))
    {
        let _ = writeln!(f, "[{}] {}", utc_stamp(), line);
    }
}

fn utc_stamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}Z",
        y, m, d, rem / 3600, (rem % 3600) / 60, rem % 60
    )
}

/// Howard Hinnant 的 civil_from_days 算法：天数 → (年, 月, 日)，UTC。
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

// ── 修复（F4）：端口 8000 占用探测 ──
// 启动后端前先探测 8000 是否已有健康的 StrategyForge 后端在听：
// 同版本 → 直接复用（不再 spawn 注定绑定失败的副本）；
// 版本不符 → 尽力清理旧进程后重启（自愈"越崩越糟"的旧版残留）。
struct HealthInfo {
    service: String,
    version: String,
}

fn probe_backend_health() -> Option<HealthInfo> {
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let addr_str = "127.0.0.1:8000";
    let Ok(ip) = addr_str.parse::<std::net::SocketAddr>() else {
        return None;
    };
    let mut stream = TcpStream::connect_timeout(&ip, Duration::from_millis(400)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(1000)));
    let req = format!(
        "GET /health HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
        addr_str
    );
    if stream.write_all(req.as_bytes()).and_then(|_| stream.flush()).is_err() {
        return None;
    }
    // /health 响应极小（<200B），localhost 单包可达；读超时/截断时宁可返回
    // None 走正常 spawn 路径（与修复前行为一致），不做更脆弱的分片重组。
    let mut buf = [0u8; 4096];
    let n = stream.read(&mut buf).unwrap_or(0);
    if n == 0 {
        return None;
    }
    let resp = String::from_utf8_lossy(&buf[..n]).into_owned();
    if !resp.starts_with("HTTP/1.1 200") && !resp.starts_with("HTTP/1.0 200") {
        return None;
    }
    let body = resp.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
    // 最小 JSON 字符串字段提取（避免为一个探测字段引入 serde_json）
    let get_str = |key: &str| -> Option<String> {
        let pat = format!("\"{}\":", key);
        let idx = body.find(&pat)?;
        let rest = body[idx + pat.len()..].trim_start();
        let rest = rest.strip_prefix('"')?;
        let end = rest.find('"')?;
        Some(rest[..end].to_string())
    };
    Some(HealthInfo {
        service: get_str("service").unwrap_or_default(),
        version: get_str("version").unwrap_or_default(),
    })
}

/// 版本不符时尽力清理旧后端进程（仅当占用者确认是 StrategyForge）。
/// 按映像名清理：dev 手动起的后端映像名是 python.exe，不会被误杀。
fn kill_stale_backend() -> bool {
    let mut cmd = Command::new("taskkill");
    cmd.args(["/IM", "strategy-forge-backend.exe", "/F"]);
    apply_no_window(&mut cmd);
    match cmd.output() {
        Ok(out) => out.status.success(),
        Err(_) => false,
    }
}

#[cfg(target_os = "windows")]
fn apply_no_window(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(target_os = "windows"))]
fn apply_no_window(_cmd: &mut Command) {}

// ── 修复（F5）：Windows Job Object FFI（零外部依赖，避免新增 crate）──
#[cfg(target_os = "windows")]
mod job_object {
    #![allow(dead_code)]
    use std::mem;

    const JOBOBJECT_EXTENDED_LIMIT_INFORMATION: u32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
    const PROCESS_SET_QUOTA: u32 = 0x0100;
    const PROCESS_TERMINATE: u32 = 0x0001;

    #[repr(C)]
    #[derive(Default)]
    struct BasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ExtendedLimitInformation {
        basic_limit_information: BasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[link(name = "Kernel32")]
    extern "system" {
        fn CreateJobObjectW(
            job_attributes: *const std::ffi::c_void,
            name: *const u16,
        ) -> isize;
        fn SetInformationJobObject(
            job: isize,
            job_object_information_class: u32,
            job_information: *const std::ffi::c_void,
            job_information_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(job: isize, process: isize) -> i32;
        fn OpenProcess(desired_access: u32, inherit_handle: i32, process_id: u32) -> isize;
        fn CloseHandle(handle: isize) -> i32;
    }

    /// 创建带 KILL_ON_JOB_CLOSE 标记的 Job Object。返回的句柄必须被持有到
    /// 进程退出（存 static）；进程以任何原因终止时句柄关闭，OS 回收 job 内
    /// 全部进程。
    pub fn create_kill_on_close_job() -> Option<isize> {
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job == 0 {
                return None;
            }
            let mut info = ExtendedLimitInformation::default();
            info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
                &info as *const ExtendedLimitInformation as *const std::ffi::c_void,
                mem::size_of::<ExtendedLimitInformation>() as u32,
            );
            if ok == 0 {
                CloseHandle(job);
                return None;
            }
            Some(job)
        }
    }

    /// 把进程（按 PID）并入 job。AssignProcessToJobObject 要求对目标进程有
    /// SET_QUOTA | TERMINATE 访问权，故用 OpenProcess 取句柄。
    pub fn assign_pid(job: isize, pid: u32) -> bool {
        unsafe {
            let proc = OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, 0, pid);
            if proc == 0 {
                return false;
            }
            let ok = AssignProcessToJobObject(job, proc) != 0;
            CloseHandle(proc);
            ok
        }
    }
}

/// 把刚 spawn 的后端进程绑入 Job Object（懒创建、只建一次）。
#[cfg(target_os = "windows")]
fn attach_child_to_job(child: &Child) {
    let job = {
        let mut guard = BACKEND_JOB.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = job_object::create_kill_on_close_job();
        }
        *guard
    };
    match job {
        Some(j) => {
            if job_object::assign_pid(j, child.id()) {
                launcher_log(&format!(
                    "后端进程 (PID {}) 已绑定 Job Object：本程序异常退出时 OS 将自动回收",
                    child.id()
                ));
            } else {
                launcher_log(&format!(
                    "警告: 后端进程 (PID {}) 绑定 Job Object 失败",
                    child.id()
                ));
            }
        }
        None => launcher_log("警告: Job Object 不可用，异常退出后无法自动回收孤儿子进程"),
    }
}

#[cfg(not(target_os = "windows"))]
fn attach_child_to_job(_child: &Child) {}

fn launch_backend() {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()))
        .unwrap_or_default();

    let backend_paths = [
        exe_dir.join("strategy-forge-backend/strategy-forge-backend.exe"),
        exe_dir.join("strategy-forge-backend.exe"),
    ];

    // 修复（F4）：8000 已有健康后端 → 复用，避免双后端端口冲突静默失败
    if let Some(h) = probe_backend_health() {
        if h.service == "StrategyForge" {
            let expected = env!("CARGO_PKG_VERSION");
            if h.version == expected {
                launcher_log(&format!(
                    "端口 8000 已有同版本 (v{}) 健康后端在听，复用并跳过启动",
                    h.version
                ));
                return;
            }
            // 版本不符：旧版残留（如升级前崩溃遗留的孤儿）。尽力清理后重启。
            launcher_log(&format!(
                "警告: 端口 8000 被旧版本 StrategyForge 后端占用 (v{}，当前 v{})，尝试清理",
                h.version, expected
            ));
            if kill_stale_backend() {
                launcher_log("旧后端进程已清理");
                std::thread::sleep(Duration::from_millis(800));
            } else {
                launcher_log("警告: 旧后端进程清理失败（可能被占用或权限不足）");
            }
        } else {
            launcher_log(&format!(
                "警告: 端口 8000 被非 StrategyForge 服务占用 (service={})，仍尝试启动后端",
                h.service
            ));
        }
    }

    let mut child_opt: Option<Child> = None;
    for path in &backend_paths {
        if path.exists() {
            let mut cmd = Command::new(path);
            cmd.arg("serve");
            // 固定后端工作目录与数据目录到后端 exe 同级，避免 cwd 漂移
            // 导致 forge_config.json 与 Kuzu/sqlite-vec 数据分散到不同位置。
            if let Some(backend_dir) = path.parent() {
                cmd.current_dir(backend_dir);
                // 运行期数据：%LOCALAPPDATA%\StrategyForge\data（卸载不丢、无 UAC 虚拟化）
                let local_data = std::env::var("LOCALAPPDATA").unwrap_or_default();
                if !local_data.is_empty() {
                    let data_path = std::path::PathBuf::from(&local_data)
                        .join("StrategyForge").join("data");
                    cmd.env("FORGE_DATA_DIR", data_path.to_string_lossy().to_string());
                }
                // 内置规则包：安装目录下的 data/rule（只读，随版本更新）
                cmd.env("FORGE_RULE_DIR", backend_dir.join("data").join("rule"));
            }
            apply_no_window(&mut cmd);
            // 修复（F3）：spawn 失败不再 .ok() 吞掉——错误详情落盘诊断日志
            match cmd.spawn() {
                Ok(child) => {
                    launcher_log(&format!(
                        "后端启动成功: {} (PID {})",
                        path.display(),
                        child.id()
                    ));
                    attach_child_to_job(&child);
                    child_opt = Some(child);
                }
                Err(e) => {
                    launcher_log(&format!(
                        "后端启动失败: {} (路径: {})",
                        e,
                        path.display()
                    ));
                }
            }
            break;
        }
    }
    if child_opt.is_none() {
        launcher_log("后端 exe 未找到，已尝试以下路径:");
        for path in &backend_paths {
            launcher_log(&format!("  - {}", path.display()));
        }
    }
    if let Ok(mut guard) = BACKEND_CHILD.lock() {
        *guard = child_opt;
    }
}

fn kill_backend() {
    if let Ok(mut guard) = BACKEND_CHILD.lock() {
        if let Some(ref mut child) = *guard {
            let _ = child.kill();
            let _ = child.wait();
        }
        *guard = None;
    }
}

fn setup_tray(app: &tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    use tauri::menu::{Menu, MenuItem};
    use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};

    let show = MenuItem::with_id(app, "show", "显示窗口", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "退出", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&show, &quit])?;

    // 修复（容错）：图标缺失时降级为无自定义图标构建托盘，而不是让
    // setup_tray 返回 Err 拖垮整个应用启动（图标本就不该是致命依赖）。
    let icon = app.default_window_icon().cloned();
    if icon.is_none() {
        launcher_log("警告: 窗口图标缺失，托盘将使用默认图标");
    }

    let mut builder = TrayIconBuilder::with_id("main_tray")
        .tooltip("StrategyForge — 战略决策推演")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(|app_handle, event| match event.id.as_ref() {
            "quit" => {
                kill_backend();
                app_handle.exit(0);
            }
            "show" => {
                if let Some(w) = app_handle.get_webview_window("main") {
                    let _ = w.show();
                    let _ = w.unminimize();
                    let _ = w.set_focus();
                }
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                let app = tray.app_handle();
                if let Some(w) = app.get_webview_window("main") {
                    let _ = w.show();
                    let _ = w.unminimize();
                    let _ = w.set_focus();
                }
            }
        });

    if let Some(img) = icon {
        builder = builder.icon(img);
    }
    builder.build(app)?;

    Ok(())
}

fn main() {
    launcher_log(&format!(
        "StrategyForge 启动器启动 (v{})",
        env!("CARGO_PKG_VERSION")
    ));
    launch_backend();

    let app = tauri::Builder::default()
        // 修复（F4）：单实例约束——重复启动的实例由插件关闭，回调在存留
        // 实例上触发（聚焦主窗口）。插件须最先注册。
        .plugin(tauri_plugin_single_instance::init(|app_handle, _args, _cwd| {
            launcher_log("检测到重复启动：新实例已被单实例插件关闭，聚焦现有窗口");
            if let Some(w) = app_handle.get_webview_window("main") {
                let _ = w.show();
                let _ = w.unminimize();
                let _ = w.set_focus();
            }
        }))
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                let _ = window.hide();
            }
        })
        .setup(|app| {
            // 修复（容错）：托盘初始化失败只记日志，不再中断应用启动
            // （旧版 setup_tray 的 Err 经 ? 上传会让整个应用起不来）。
            if let Err(e) = setup_tray(app) {
                launcher_log(&format!("警告: 托盘初始化失败（不影响主功能）: {}", e));
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while running StrategyForge");

    app.run(|_handle, event| {
        if let tauri::RunEvent::Exit = event {
            kill_backend();
        }
    });
}
