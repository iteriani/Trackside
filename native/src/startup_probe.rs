//! Heaven — active Unity scene probe.
//!
//! Publishes whether the active scene is the title screen (`is_title`), which the overlay
//! uses to gate the intro player (stop it on Title → Home) and to mute the original title
//! BGM. Reads `UnityEngine.SceneManagement.SceneManager.GetActiveScene().name` directly via
//! the compiled method pointers.

#![allow(dead_code)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::il2cpp;

/// True while the active Unity scene is the title screen ("Title") — where the original
/// intro movie plays. The overlay reads this to auto-start the native intro player.
static IS_TITLE: AtomicBool = AtomicBool::new(false);
static ARMED: AtomicBool = AtomicBool::new(false);
static DONE: AtomicBool = AtomicBool::new(false);
static SEEN_TITLE: AtomicBool = AtomicBool::new(false);
static TICKS: AtomicU64 = AtomicU64::new(0);
static LAST_POLL_MS: AtomicU64 = AtomicU64::new(0);
static GAS_MI: AtomicUsize = AtomicUsize::new(0);
static GNAME_MI: AtomicUsize = AtomicUsize::new(0);
static GAS_FN: AtomicUsize = AtomicUsize::new(0);
static GNAME_FN: AtomicUsize = AtomicUsize::new(0);
static LAST_NAME: Mutex<String> = Mutex::new(String::new());

pub fn is_title() -> bool {
    IS_TITLE.load(Ordering::Relaxed)
}

fn log(msg: &str) {
    crate::tools::log(msg);
}

/// Resolve `SceneManager.GetActiveScene` and `Scene.get_name` ONCE during boot (already
/// IL2CPP-attached). Actual polling runs on the Unity main thread via `poll()` inside
/// `ui_tempo::update_hook` — NEVER on a background worker thread, avoiding Boehm GC
/// attach/detach races and main-thread-only Unity API exceptions (`0xe06d7363` / `0x80000003`).
pub fn spawn() {
    let sm = il2cpp::class("UnityEngine.SceneManagement.SceneManager");
    let sc = il2cpp::class("UnityEngine.SceneManagement.Scene");
    if sm.is_null() || sc.is_null() {
        log("[scene] SceneManager/Scene class not found — probe off");
        DONE.store(true, Ordering::Relaxed);
        return;
    }
    let gas = il2cpp::method(sm, "GetActiveScene", 0); // static -> Scene(i32 handle)
    let gname = il2cpp::method(sc, "get_name", 0); // instance(Scene) -> Il2CppString
    let gas_p = il2cpp::method_pointer(gas);
    let gname_p = il2cpp::method_pointer(gname);
    if gas_p.is_null() || gname_p.is_null() {
        log("[scene] GetActiveScene/get_name not resolvable — probe off");
        DONE.store(true, Ordering::Relaxed);
        return;
    }
    GAS_MI.store(gas as usize, Ordering::Relaxed);
    GNAME_MI.store(gname as usize, Ordering::Relaxed);
    GAS_FN.store(gas_p as usize, Ordering::Relaxed);
    GNAME_FN.store(gname_p as usize, Ordering::Relaxed);
    ARMED.store(true, Ordering::Release);
    log("[scene] probe armed (main-thread)");
}

/// Sample active Unity scene name safely on the Unity main thread (called from `ui_tempo::update_hook`).
/// Throttled to ~120ms and becomes a single relaxed atomic check once Title has been entered and left
/// (or after ~6 min).
pub fn poll() {
    if DONE.load(Ordering::Relaxed) || !ARMED.load(Ordering::Acquire) {
        return;
    }
    let now = crate::tools::now_ms();
    let prev = LAST_POLL_MS.load(Ordering::Relaxed);
    if prev != 0 && now.saturating_sub(prev) < 120 {
        return;
    }
    LAST_POLL_MS.store(now, Ordering::Relaxed);

    let gas_p = GAS_FN.load(Ordering::Relaxed);
    let gname_p = GNAME_FN.load(Ordering::Relaxed);
    let gas = GAS_MI.load(Ordering::Relaxed) as *const c_void;
    let gname = GNAME_MI.load(Ordering::Relaxed) as *const c_void;
    if gas_p == 0 || gname_p == 0 || gas.is_null() || gname.is_null() {
        DONE.store(true, Ordering::Relaxed);
        return;
    }

    let (handle, name) = unsafe {
        let f_gas: extern "C" fn(*const c_void) -> i32 = std::mem::transmute(gas_p);
        let f_gname: extern "C" fn(*const i32, *const c_void) -> il2cpp::Object =
            std::mem::transmute(gname_p);
        let handle = f_gas(gas);
        let sptr = f_gname(&handle as *const i32, gname);
        let name = if sptr.is_null() { String::new() } else { il2cpp::read_string(sptr) };
        (handle, name)
    };

    let is_title_now = name == "Title";
    IS_TITLE.store(is_title_now, Ordering::Relaxed);
    if let Ok(mut last) = LAST_NAME.lock() {
        if *last != name {
            log(&format!("[scene] -> '{name}' (handle {handle})"));
            *last = name.clone();
        }
    }
    if is_title_now {
        SEEN_TITLE.store(true, Ordering::Relaxed);
    }

    let ticks = TICKS.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    let left_title = SEEN_TITLE.load(Ordering::Relaxed) && !is_title_now && !name.is_empty();
    if left_title || ticks > 3000 {
        IS_TITLE.store(false, Ordering::Relaxed);
        DONE.store(true, Ordering::Relaxed);
        log(&format!(
            "[scene] probe done ({})",
            if left_title { "left title" } else { "timeout" }
        ));
    }
}
