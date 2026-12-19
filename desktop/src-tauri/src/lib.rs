use std::env;
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;

use tauri::{Manager, RunEvent, State, WindowEvent};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

struct BackendUrl(String);

struct BackendProcess(Mutex<Option<Child>>);

impl BackendProcess {
    fn shutdown(&self) {
        if let Ok(mut guard) = self.0.lock() {
            if let Some(mut child) = guard.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

#[tauri::command]
fn get_backend_url(url: State<'_, BackendUrl>) -> String {
    url.0.clone()
}

fn pick_free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .map(|addr| addr.port())
        .unwrap_or(8765)
}

fn find_kasif_config() -> PathBuf {
    if let Ok(explicit) = env::var("KASIF_CONFIG") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }

    // Çalışma dizininden yukarı doğru kasif.toml ara (desktop/ içinden başlatıldığında kökü bulur)
    if let Ok(cwd) = env::current_dir() {
        for ancestor in cwd.ancestors().take(5) {
            let candidate = ancestor.join("kasif.toml");
            if candidate.exists() {
                return candidate;
            }
        }
    }

    // Çalıştırılabilir dosya konumundan yukarı doğru ara
    if let Ok(exe) = env::current_exe() {
        if let Some(parent) = exe.parent() {
            for ancestor in parent.ancestors().take(6) {
                let candidate = ancestor.join("kasif.toml");
                if candidate.exists() {
                    return candidate;
                }
            }
        }
    }

    // Son çare: kullanıcı dizini altında ~/.kasif/kasif.toml
    if let Ok(home) = env::var("USERPROFILE").or_else(|_| env::var("HOME")) {
        return PathBuf::from(home).join(".kasif").join("kasif.toml");
    }

    PathBuf::from("kasif.toml")
}

fn resolve_python_executable() -> String {
    if let Ok(explicit) = env::var("KASIF_PYTHON") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    #[cfg(target_os = "windows")]
    {
        "python".to_string()
    }
    #[cfg(not(target_os = "windows"))]
    {
        "python3".to_string()
    }
}

fn spawn_python_backend(port: u16, config_path: &PathBuf) -> Option<Child> {
    let python_exe = resolve_python_executable();
    let mut cmd = Command::new(&python_exe);
    cmd.args([
        "-m",
        "kasif.api",
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "--config",
        &config_path.to_string_lossy(),
    ]);
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::null());
    cmd.stderr(Stdio::null());

    if let Some(parent) = config_path.parent() {
        if parent.exists() {
            cmd.current_dir(parent);
        }
    }

    #[cfg(target_os = "windows")]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    match cmd.spawn() {
        Ok(child) => Some(child),
        Err(err) => {
            eprintln!("Kâşif Python arka ucu başlatılamadı ({python_exe}): {err}");
            None
        }
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let port = pick_free_port();
    let config_path = find_kasif_config();
    let base_url = format!("http://127.0.0.1:{port}");
    let child = spawn_python_backend(port, &config_path);

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(BackendUrl(base_url))
        .manage(BackendProcess(Mutex::new(child)))
        .invoke_handler(tauri::generate_handler![get_backend_url])
        .on_window_event(|window, event| {
            if matches!(event, WindowEvent::Destroyed) {
                let state = window.state::<BackendProcess>();
                state.shutdown();
            }
        })
        .build(tauri::generate_context!())
        .expect("Kâşif masaüstü uygulaması oluşturulamadı");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit | RunEvent::ExitRequested { .. }) {
            let state = app_handle.state::<BackendProcess>();
            state.shutdown();
        }
    });
}
